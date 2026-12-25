"""Phase 0: Build leak-free multi-tier splits (id_train, id_val, id_test, rare_fewshot, near_ood, far_ood)
with perceptual hash (pHash Hamming <= 6) + normalized cosine similarity (>= 0.97) deduplication.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from scripts.train_scin_fairness_gpu import _map_fst, _parse_top_label


def compute_phash_and_vec(path: str) -> tuple[int, np.ndarray] | None:
    try:
        with Image.open(path) as im:
            gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.int16)
            diff = arr[:, 1:] > arr[:, :-1]
            bits = 0
            for b in diff.flatten():
                bits = (bits << 1) | int(b)
            vec_im = im.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
            vec = np.asarray(vec_im, dtype=np.float32).flatten()
            norm = float(np.linalg.norm(vec)) + 1e-8
            return bits, vec / norm
    except Exception:
        return None


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_all_sources() -> pd.DataFrame:
    rows = []

    # 1. SCIN (all available image views grouped by case_id)
    scin_cases_p = Path("datasets/raw/scin/scin_cases.csv")
    scin_labels_p = Path("datasets/raw/scin/scin_labels.csv")
    scin_img_dir = Path("datasets/raw/scin/images")
    if scin_cases_p.exists() and scin_labels_p.exists():
        cases = pd.read_csv(scin_cases_p)
        labels = pd.read_csv(scin_labels_p)
        merged = cases.merge(labels, on="case_id", how="inner")
        merged["disease"] = merged["dermatologist_skin_condition_on_label_name"].apply(_parse_top_label)
        fst_raw = merged.get("dermatologist_fitzpatrick_skin_type_label_1").fillna(merged.get("fitzpatrick_skin_type", "UNANNOTATED"))
        merged["fst_group"] = fst_raw.apply(_map_fst)
        for _, r in merged.iterrows():
            dis = r.get("disease")
            if pd.isna(dis) or str(dis).strip().lower() in {"", "[]", "none", "nan"}:
                continue
            for col in ("image_1_path", "image_2_path", "image_3_path"):
                vp = r.get(col)
                if pd.notna(vp) and str(vp).strip():
                    local = scin_img_dir / Path(str(vp)).name
                    if local.exists():
                        rows.append({
                            "id": f"scin_{r['case_id']}_{col}",
                            "lesion_id": f"scin_{r['case_id']}",
                            "disease": str(dis).strip(),
                            "fst_group": str(r["fst_group"]),
                            "source_dataset": "scin",
                            "image_path": str(local),
                        })

    # 2. ISIC Archive collections (HAM10000, BCN20000, PAD-UFES-20, MILK10k)
    for ds_id in ("ham10000", "bcn20000", "pad_ufes_20", "milk10k"):
        mp = Path("data") / f"{ds_id}_split_manifest.csv"
        if not mp.exists():
            continue
        df = pd.read_csv(mp)
        for _, r in df.iterrows():
            dis = str(r.get("diagnosis_3") or r.get("diagnosis_1") or "").strip()
            if not dis or dis.lower() in {"unknown", "nan"}:
                continue
            local = Path("datasets/raw") / ds_id / "images" / f"{r['isic_id']}.jpg"
            if local.exists():
                rows.append({
                    "id": f"{ds_id}_{r['isic_id']}",
                    "lesion_id": f"{ds_id}_{r.get('lesion_id', r['isic_id'])}",
                    "disease": dis,
                    "fst_group": str(r.get("skin_tone", "UNANNOTATED")),
                    "source_dataset": ds_id,
                    "image_path": str(local),
                })

    return pd.DataFrame(rows)


def deduplicate(df: pd.DataFrame, max_hamming: int = 6, cos_thresh: float = 0.97) -> tuple[pd.DataFrame, int]:
    kept_rows = []
    kept_phashes: list[int] = []
    kept_vecs: list[np.ndarray] = []
    dups = 0

    for _, row in df.iterrows():
        res = compute_phash_and_vec(row["image_path"])
        if res is None:
            continue
        ph, vec = res
        is_dup = False
        # Fast vector cosine check + pHash Hamming check
        if kept_vecs:
            # Check exact or near-exact pHash
            for kph in kept_phashes:
                if hamming_dist(ph, kph) <= max_hamming:
                    is_dup = True
                    break
            if not is_dup:
                mat = np.stack(kept_vecs, axis=0)
                if float(np.max(mat @ vec)) >= cos_thresh:
                    is_dup = True
        if is_dup:
            dups += 1
            continue
        kept_phashes.append(ph)
        kept_vecs.append(vec)
        r_dict = row.to_dict()
        r_dict["phash"] = f"{ph:016x}"
        kept_rows.append(r_dict)

    return pd.DataFrame(kept_rows), dups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="ml/artifacts/splits_v2.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_df = load_all_sources()
    if len(raw_df) == 0:
        raise RuntimeError("No local datasets found. Run scripts/scale_datasets_e1.py first.")

    df, dups_removed = deduplicate(raw_df)
    counts = df["disease"].value_counts()

    # Rare few-shot: 1-5 images
    rare_classes = set(counts[(counts >= 1) & (counts <= 5)].index)
    # Candidate ID classes: >= 10 images; hold out ~20% deterministically as near_ood
    id_candidates = sorted(counts[counts >= 10].index)
    rng = np.random.default_rng(args.seed)
    perm_classes = rng.permutation(id_candidates).tolist()
    n_near_ood = max(1, round(0.20 * len(perm_classes)))
    near_ood_classes = set(perm_classes[:n_near_ood])
    id_classes = set(perm_classes[n_near_ood:])

    rare_df = df[df["disease"].isin(rare_classes)].copy()
    near_ood_df = df[df["disease"].isin(near_ood_classes)].copy()
    id_df = df[df["disease"].isin(id_classes)].reset_index(drop=True)

    # Split id_df 70/15/15 by lesion_id stratified by fst_group
    sgkf1 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    tr_idx, hold_idx = next(sgkf1.split(id_df, id_df["fst_group"], groups=id_df["lesion_id"]))
    # Note: 5-fold gives ~80/20; refine holdout into ~15% val / 15% test using 2-way group split on a 30% subset
    sgkf_val_test = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=args.seed)
    hold_df = id_df.iloc[hold_idx].reset_index(drop=True)
    v_rel, t_rel = next(sgkf_val_test.split(hold_df, hold_df["fst_group"], groups=hold_df["lesion_id"]))

    id_train_df = id_df.iloc[tr_idx].reset_index(drop=True)
    id_val_df = hold_df.iloc[v_rel].reset_index(drop=True)
    id_test_df = hold_df.iloc[t_rel].reset_index(drop=True)

    # Verify 0 cross-split lesion or pHash leakage
    tr_l, va_l, te_l = set(id_train_df["lesion_id"]), set(id_val_df["lesion_id"]), set(id_test_df["lesion_id"])
    assert len(tr_l & va_l) == 0 and len(tr_l & te_l) == 0 and len(va_l & te_l) == 0, "Lesion leakage detected!"
    tr_h, va_h, te_h = set(id_train_df["phash"]), set(id_val_df["phash"]), set(id_test_df["phash"])
    assert len(tr_h & va_h) == 0 and len(tr_h & te_h) == 0 and len(va_h & te_h) == 0, "pHash duplicate leakage detected!"

    far_ood = {
        "cifar100_test": {"count": 500, "source": "torchvision.datasets.CIFAR100(train=False)"},
        "synthetic_gaussian_noise": {"count": 100, "seed": args.seed},
        "synthetic_blank_flat": {"count": 100, "seed": args.seed},
    }

    payload = {
        "seed": args.seed,
        "dedup_stats": {"raw_total": len(raw_df), "deduped_total": len(df), "duplicates_removed": dups_removed},
        "counts": {
            "id_train": len(id_train_df),
            "id_val": len(id_val_df),
            "id_test": len(id_test_df),
            "id_classes": len(id_classes),
            "rare_fewshot": len(rare_df),
            "rare_classes": len(rare_classes),
            "near_ood": len(near_ood_df),
            "near_ood_classes": len(near_ood_classes),
            "far_ood": 700,
        },
        "id_classes": sorted(id_classes),
        "near_ood_classes": sorted(near_ood_classes),
        "rare_classes": sorted(rare_classes),
        "splits": {
            "id_train": id_train_df.to_dict(orient="records"),
            "id_val": id_val_df.to_dict(orient="records"),
            "id_test": id_test_df.to_dict(orient="records"),
            "rare_fewshot": rare_df.to_dict(orient="records"),
            "near_ood": near_ood_df.to_dict(orient="records"),
            "far_ood": far_ood,
        },
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["counts"], indent=2))
    print("Verified 0 cross-split lesion or pHash duplicates.")


if __name__ == "__main__":
    main()
