"""Phase 1: Build L2-normalized FAISS IndexFlatIP(6144) from google/derm-foundation embeddings
for id_train + rare_fewshot (1-5 shot rare diseases) + metadata JSON, and support incremental <1s updates.
"""

import argparse
import json
from pathlib import Path

import faiss
import numpy as np


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def build_index(emb_dir: Path, out_dir: Path) -> dict:
    vectors_list = []
    metadata: list[dict] = []

    for split_name in ("id_train", "rare_fewshot"):
        emb_p = emb_dir / f"{split_name}_derm_foundation.npy"
        if not emb_p.exists():
            emb_p = emb_dir / f"{split_name}_dermlip.npy"
        meta_p = emb_dir / f"{split_name}_meta.json"
        if not emb_p.exists() or not meta_p.exists():
            continue
        vecs = _l2_normalize(np.load(emb_p))
        recs = json.loads(meta_p.read_text(encoding="utf-8"))
        assert len(vecs) == len(recs), f"Length mismatch in {split_name}"
        vectors_list.append(vecs)
        for r in recs:
            metadata.append({
                "id": r["id"],
                "disease": r["disease"],
                "fst_group": r.get("fst_group", "UNANNOTATED"),
                "source_dataset": r.get("source_dataset", "unknown"),
                "verified": True,
                "split": split_name,
            })

    if not vectors_list:
        raise RuntimeError(f"No cached derm_foundation embeddings found in {emb_dir}")

    all_vecs = np.concatenate(vectors_list, axis=0)
    index = faiss.IndexFlatIP(all_vecs.shape[1])
    index.add(all_vecs)

    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "index.faiss"))
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"total_indexed": int(index.ntotal), "dim": int(all_vecs.shape[1]), "out_dir": str(out_dir)}


def add_reference_embeddings(new_vecs: np.ndarray, new_meta: list[dict], index_dir: Path) -> int:
    """Instant verified continual learning (< 1s): append L2-normalized vectors to existing FAISS index."""
    idx_path = index_dir / "index.faiss"
    meta_path = index_dir / "metadata.json"
    vecs = _l2_normalize(new_vecs)
    if idx_path.exists():
        index = faiss.read_index(str(idx_path))
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        index = faiss.IndexFlatIP(vecs.shape[1])
        metadata = []

    index.add(vecs)
    metadata.extend(new_meta)
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(idx_path))
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return int(index.ntotal)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-dir", default="ml/artifacts/embeddings")
    parser.add_argument("--out-dir", default="models/faiss_index")
    args = parser.parse_args()
    res = build_index(Path(args.emb_dir), Path(args.out_dir))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
