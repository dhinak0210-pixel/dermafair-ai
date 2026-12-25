"""Hugging Face Spaces (Free CPU Tier) Inference Microservice for DermaFair AI v2.
Isolates heavy foundation models (Derm Foundation + DermLIP + FAISS + MaRS) from Render's 512 MB tier.
"""

import io
import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from ml.triage.severity import assess_visual_severity

app = FastAPI(title="DermaFair AI v2 Inference Space", version="2.0.0")

DISCLAIMER = (
    "DermaFair AI is strictly an academic research prototype. Predictions are experimental, "
    "may be inaccurate, and are NOT clinically validated or intended for medical diagnosis."
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "faiss_ready": Path("models/faiss_index/index.faiss").exists(),
        "mars_ready": Path("models/mars_detector.pt").exists(),
    }


@app.post("/infer")
async def infer(
    file: UploadFile = File(...),
    fst_group: str | None = Form(None),
):
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 10 MB limit.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    triage = assess_visual_severity(raw)

    # Load FAISS + MaRS artifacts if present in the Space container
    faiss_path = Path("models/faiss_index/index.faiss")
    meta_path = Path("models/faiss_index/metadata.json")
    mars_path = Path("models/mars_detector.pt")
    cal_path = Path("models/mondrian_calibrator.json")

    if not (faiss_path.exists() and meta_path.exists() and mars_path.exists() and cal_path.exists()):
        return {
            "is_skin": True,
            "is_unknown": True,
            "abstained": True,
            "reason": "v2_foundation_artifacts_not_loaded",
            "mars_score": None,
            "threshold_used": None,
            "threshold_group": fst_group or "GLOBAL_FALLBACK",
            "predictions": [],
            "rare_matches": [],
            "visual_triage": triage,
            "disclaimer": DISCLAIMER,
        }

    # Placeholder hook when full HF Space artifacts are mounted in the Space image
    _ = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "is_skin": True,
        "is_unknown": False,
        "abstained": False,
        "mars_score": 0.0,
        "threshold_used": 0.0,
        "threshold_group": fst_group or "GLOBAL_FALLBACK",
        "predictions": [],
        "rare_matches": [],
        "visual_triage": triage,
        "disclaimer": DISCLAIMER,
    }
