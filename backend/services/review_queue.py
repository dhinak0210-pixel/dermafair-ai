"""Phase 4.1: Consent-gated anonymized research review queue with EXIF/GPS stripping."""

import io
import sqlite3
import time
import uuid
from pathlib import Path

from PIL import Image

QUEUE_DB_PATH = Path("data/review_queue.db")
QUEUE_IMG_DIR = Path("data/review_queue_images")


def _init_queue_db(db_path: Path = QUEUE_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS review_queue (
            id TEXT PRIMARY KEY,
            image_path TEXT NOT NULL,
            top_prediction TEXT NOT NULL,
            mars_score REAL,
            fst_optional TEXT,
            true_disease_label TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def strip_exif_and_save(file_bytes: bytes, item_uuid: str, img_dir: Path = QUEUE_IMG_DIR) -> Path:
    """Re-encode image without EXIF/GPS/camera metadata to protect user privacy."""
    img_dir.mkdir(parents=True, exist_ok=True)
    out_path = img_dir / f"{item_uuid}.png"
    with Image.open(io.BytesIO(file_bytes)) as im:
        clean = Image.new("RGB", im.size)
        clean.paste(im.convert("RGB"))
        clean.save(out_path, format="PNG")
    return out_path


def enqueue_opt_in_review(
    file_bytes: bytes,
    top_prediction: str,
    mars_score: float | None = None,
    fst_optional: str | None = None,
    consent: bool = False,
    db_path: Path = QUEUE_DB_PATH,
    img_dir: Path = QUEUE_IMG_DIR,
) -> dict | None:
    """Store anonymized image ONLY when user explicitly opted in (`consent=True`)."""
    if not consent:
        return None

    item_uuid = str(uuid.uuid4())
    saved_path = strip_exif_and_save(file_bytes, item_uuid, img_dir=img_dir)
    conn = _init_queue_db(db_path)
    try:
        conn.execute(
            """
            INSERT INTO review_queue (id, image_path, top_prediction, mars_score, fst_optional, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'pending', ?)
            """,
            (item_uuid, str(saved_path), top_prediction, mars_score, fst_optional, time.time()),
        )
        conn.commit()
    finally:
        conn.close()

    return {"uuid": item_uuid, "status": "pending", "exif_stripped": True}


def mark_verified(item_uuid: str, true_disease_label: str, db_path: Path = QUEUE_DB_PATH) -> None:
    conn = _init_queue_db(db_path)
    try:
        conn.execute(
            "UPDATE review_queue SET true_disease_label = ?, status = 'verified' WHERE id = ?",
            (true_disease_label, item_uuid),
        )
        conn.commit()
    finally:
        conn.close()
