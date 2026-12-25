"""E1: Scale up deduped datasets (PAD-UFES-20, HAM10000, BCN20000, MILK10k, SCIN) with retry/backoff,
SHA-256 deduplication across all sources, and patient/lesion-independent split manifests.
"""

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

COLLECTIONS = {
    "pad_ufes_20": {"collection_id": 406, "target": 1000, "license": "CC-BY-4.0"},
    "ham10000": {"collection_id": 212, "target": 1000, "license": "CC-BY-NC-4.0"},
    "bcn20000": {"collection_id": 249, "target": 1000, "license": "CC-BY-NC-4.0"},
    "milk10k": {"collection_id": 425, "target": 1000, "license": "CC-BY-NC-4.0"},
}


def _fetch_json(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DermaFair-AI-Research/0.1"})
            with urllib.request.urlopen(req, timeout=25) as resp:  # nosec B310
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return {}


def _download_with_retry(task: tuple[str, str, str | None, Path]) -> tuple[str, str | None]:
    isic_id, thumb_url, full_url, out_dir = task
    out_path = out_dir / f"{isic_id}.jpg"
    if not out_path.exists():
        for url in [u for u in (thumb_url, full_url) if u]:
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "DermaFair-AI-Research/0.1"})
                    with urllib.request.urlopen(req, timeout=20) as resp:  # nosec B310
                        out_path.write_bytes(resp.read())
                    break
                except Exception:
                    if attempt < 2:
                        time.sleep(0.75 * (attempt + 1))
            if out_path.exists():
                break
    if not out_path.exists():
        return isic_id, None
    try:
        with Image.open(out_path) as im:
            im.verify()
        return isic_id, hashlib.sha256(out_path.read_bytes()).hexdigest()
    except Exception:
        out_path.unlink(missing_ok=True)
        return isic_id, None


def scale_collection(ds_id: str, cfg: dict, target_override: int | None, seen_hashes: set[str]) -> dict:
    cid = cfg["collection_id"]
    target = target_override or cfg["target"]
    img_dir = Path("datasets/raw") / ds_id / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    next_url: str | None = f"https://api.isic-archive.com/api/v2/images/search/?collections={cid}&limit=100"
    while next_url and len(rows) < target:
        payload = _fetch_json(next_url)
        for item in payload.get("results", []):
            if len(rows) >= target:
                break
            files = item.get("files", {})
            thumb = files.get("thumbnail_256", {}).get("url")
            full = files.get("full", {}).get("url")
            if not (thumb or full):
                continue
            clin = item.get("metadata", {}).get("clinical", {})
            acq = item.get("metadata", {}).get("acquisition", {})
            lesion_id = str(clin.get("lesion_id") or item.get("isic_id"))
            patient_id = str(clin.get("patient_id") or lesion_id)
            rows.append({
                "isic_id": item["isic_id"],
                "dataset_id": ds_id,
                "collection_id": cid,
                "lesion_id": lesion_id,
                "patient_id": patient_id,
                "diagnosis_1": str(clin.get("diagnosis_1") or "Unknown"),
                "diagnosis_3": str(clin.get("diagnosis_3") or clin.get("diagnosis_1") or "Unknown"),
                "skin_tone": str(clin.get("fitzpatrick_skin_type") or "UNANNOTATED"),
                "image_type": str(acq.get("image_type") or "unknown"),
                "license": str(item.get("copyright_license") or cfg["license"]),
                "thumb_url": thumb or full,
                "full_url": full,
            })
        next_url = payload.get("next")

    tasks = [(r["isic_id"], r["thumb_url"], r["full_url"], img_dir) for r in rows]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = dict(pool.map(_download_with_retry, tasks))

    clean_rows, dups = [], 0
    for r in rows:
        sha = results.get(r["isic_id"])
        if not sha:
            continue
        if sha in seen_hashes:
            dups += 1
            continue
        seen_hashes.add(sha)
        r["sha256"] = sha
        clean_rows.append(r)

    df = pd.DataFrame(clean_rows)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _tr, te = next(splitter.split(df, groups=df["patient_id"]))
    df["split"] = "train"
    df.loc[te, "split"] = "test"
    assert len(set(df[df["split"] == "train"]["patient_id"]) & set(df[df["split"] == "test"]["patient_id"])) == 0
    assert len(set(df[df["split"] == "train"]["lesion_id"]) & set(df[df["split"] == "test"]["lesion_id"])) == 0

    manifest_path = Path("data") / f"{ds_id}_split_manifest.csv"
    df.drop(columns=["thumb_url", "full_url"]).to_csv(manifest_path, index=False)
    return {
        "dataset_id": ds_id,
        "collection_id": cid,
        "downloaded_verified": len(df),
        "duplicates_removed": dups,
        "train_count": int((df["split"] == "train").sum()),
        "test_count": int((df["split"] == "test").sum()),
        "unique_lesions": int(df["lesion_id"].nunique()),
        "manifest": str(manifest_path),
    }


def dedup_scin_manifest(seen_hashes: set[str]) -> dict:
    scin_csv = Path("data/scin_split_manifest.csv")
    img_dir = Path("datasets/raw/scin/images")
    cases_p = Path("datasets/raw/scin/scin_cases.csv")
    if not scin_csv.exists():
        return {"status": "missing"}
    if not cases_p.exists():
        cases_p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://storage.googleapis.com/dx-scin-public-data/dataset/scin_cases.csv", cases_p)  # nosec B310
    df = pd.read_csv(scin_csv)
    cases = pd.read_csv(cases_p)[["case_id", "image_1_path"]]
    merged = df.merge(cases, on="case_id", how="left")
    hashes = []
    dups = 0
    keep_mask = []
    for _, row in merged.iterrows():
        img_rel = row.get("image_1_path") or row.get("image_1_path_x") or row.get("image_1_path_y") or ""
        p = img_dir / Path(str(img_rel)).name
        if not p.exists():
            hashes.append("")
            keep_mask.append(False)
            continue
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if sha in seen_hashes:
            dups += 1
            hashes.append(sha)
            keep_mask.append(False)
        else:
            seen_hashes.add(sha)
            hashes.append(sha)
            keep_mask.append(True)
    merged["sha256"] = hashes
    deduped = merged[keep_mask].drop(columns=["image_1_path", "image_1_path_x", "image_1_path_y"], errors="ignore").reset_index(drop=True)
    deduped.to_csv(scin_csv, index=False)
    return {
        "dataset_id": "scin",
        "deduped_count": len(deduped),
        "duplicates_removed": dups,
        "train_count": int((deduped["split"] == "train").sum()) if "split" in deduped.columns else 0,
        "test_count": int((deduped["split"] == "test").sum()) if "split" in deduped.columns else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=500, help="Target images per ISIC collection (e.g., 500 or 2298)")
    args = parser.parse_args()

    seen_hashes: set[str] = set()
    summary = {"scin": dedup_scin_manifest(seen_hashes)}
    for ds_id, cfg in COLLECTIONS.items():
        summary[ds_id] = scale_collection(ds_id, cfg, args.target, seen_hashes)
        print(ds_id, summary[ds_id], flush=True)

    Path("data/multi_dataset_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
