"""Phase 4.2: Human-verified upload -> embedding -> instant (<1s) FAISS append."""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

from backend.services.review_queue import QUEUE_DB_PATH, _init_queue_db
from ml.scripts.build_faiss_index import add_reference_embeddings


def index_verified_items(
    embed_fn,
    db_path: Path = QUEUE_DB_PATH,
    index_dir: Path = Path("models/faiss_index"),
) -> dict:
    """Embed verified queue items and append them to FAISS index without retraining."""
    conn = _init_queue_db(db_path)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, image_path, true_disease_label, fst_optional FROM review_queue WHERE status = 'verified' AND true_disease_label IS NOT NULL"
        ).fetchall()
        if not rows:
            return {"indexed": 0, "total": 0}

        vecs = np.stack([embed_fn(r["image_path"]) for r in rows], axis=0)
        meta = [
            {
                "id": f"verified_{r['id']}",
                "disease": r["true_disease_label"],
                "fst_group": r["fst_optional"] or "UNANNOTATED",
                "source_dataset": "verified_review_queue",
                "verified": True,
                "split": "continual_verified",
            }
            for r in rows
        ]
        total = add_reference_embeddings(vecs, meta, index_dir=index_dir)
        for r in rows:
            conn.execute("UPDATE review_queue SET status = 'indexed' WHERE id = ?", (r["id"],))
        conn.commit()
        return {"indexed": len(rows), "total": total}
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(QUEUE_DB_PATH))
    parser.add_argument("--index-dir", default="models/faiss_index")
    args = parser.parse_args()

    import tempfile

    from ml.scripts.extract_embeddings_v2 import extract_derm_foundation

    def _embed_one(img_path: str) -> np.ndarray:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "verify_one_emb.npy"
            extract_derm_foundation([{"image_path": img_path}], tmp, batch_size=1)
            return np.load(tmp)[0]

    print(json.dumps(index_verified_items(_embed_one, db_path=Path(args.db), index_dir=Path(args.index_dir)), indent=2))


if __name__ == "__main__":
    main()
