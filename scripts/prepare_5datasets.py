"""Download and verify reproducible subsets of 4 ISIC Archive collections (HAM10000, BCN20000, PAD-UFES-20, MILK10k)
to bring DermaFair AI to 6 active real public datasets with SHA-256 deduplication and lesion-level splits.
"""

import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

COLLECTIONS = {
    "ham10000": {"collection_id": 212, "target": 200, "license": "CC-BY-NC-4.0"},
    "bcn20000": {"collection_id": 249, "target": 200, "license": "CC-BY-NC-4.0"},
    "pad_ufes_20": {"collection_id": 406, "target": 200, "license": "CC-BY-4.0"},
    "milk10k": {"collection_id": 425, "target": 200, "license": "CC-BY-NC-4.0"},
}


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "DermaFair-AI-Research/0.1"})
    with urllib.request.urlopen(req, timeout=20) as resp:  # nosec B310
        return json.loads(resp.read().decode("utf-8"))


def _download_thumb(task: tuple[str, str, Path]) -> tuple[str, str | None]:
    isic_id, url, out_dir = task
    out_path = out_dir / f"{isic_id}.jpg"
    if not out_path.exists():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DermaFair-AI-Research/0.1"})
            with urllib.request.urlopen(req, timeout=15) as resp:  # nosec B310
                out_path.write_bytes(resp.read())
        except Exception:
            return isic_id, None
    try:
        with Image.open(out_path) as im:
            im.verify()
        sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
        return isic_id, sha256
    except Exception:
        out_path.unlink(missing_ok=True)
        return isic_id, None


def prepare_collection(ds_id: str, cfg: dict, seen_hashes: set[str]) -> dict:
    cid = cfg["collection_id"]
    target = cfg["target"]
    raw_dir = Path("datasets/raw") / ds_id
    img_dir = raw_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    next_url: str | None = f"https://api.isic-archive.com/api/v2/images/search/?collections={cid}&limit=100"
    while next_url and len(rows) < target:
        payload = _fetch_json(next_url)
        for item in payload.get("results", []):
            if len(rows) >= target:
                break
            thumb = item.get("files", {}).get("thumbnail_256", {}).get("url")
            if not thumb:
                continue
            clin = item.get("metadata", {}).get("clinical", {})
            acq = item.get("metadata", {}).get("acquisition", {})
            diag1 = str(clin.get("diagnosis_1") or "Unknown")
            diag3 = str(clin.get("diagnosis_3") or diag1)
            lesion_id = str(clin.get("lesion_id") or item.get("isic_id"))
            patient_id = str(clin.get("patient_id") or lesion_id)
            fst = str(clin.get("fitzpatrick_skin_type") or "UNANNOTATED")
            rows.append({
                "isic_id": item["isic_id"],
                "dataset_id": ds_id,
                "collection_id": cid,
                "lesion_id": lesion_id,
                "patient_id": patient_id,
                "diagnosis_1": diag1,
                "diagnosis_3": diag3,
                "skin_tone": fst,
                "image_type": str(acq.get("image_type") or "unknown"),
                "license": str(item.get("copyright_license") or cfg["license"]),
                "thumb_url": thumb,
            })
        next_url = payload.get("next")

    tasks = [(r["isic_id"], r["thumb_url"], img_dir) for r in rows]
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = dict(pool.map(_download_thumb, tasks))

    clean_rows = []
    dups = 0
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
    _tr, te = next(splitter.split(df, groups=df["lesion_id"]))
    df["split"] = "train"
    df.loc[te, "split"] = "test"

    # Assert zero lesion_id and sha256 overlap
    tr_lesions = set(df[df["split"] == "train"]["lesion_id"])
    te_lesions = set(df[df["split"] == "test"]["lesion_id"])
    assert len(tr_lesions & te_lesions) == 0, f"Lesion leakage in {ds_id}"

    manifest_path = Path("data") / f"{ds_id}_split_manifest.csv"
    df.drop(columns=["thumb_url"]).to_csv(manifest_path, index=False)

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


def main() -> None:
    Path("data").mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()
    summary = {}
    for ds_id, cfg in COLLECTIONS.items():
        summary[ds_id] = prepare_collection(ds_id, cfg, seen_hashes)
        print(ds_id, summary[ds_id])

    Path("data/multi_dataset_prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
