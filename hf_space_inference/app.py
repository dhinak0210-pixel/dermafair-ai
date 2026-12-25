"""Hugging Face Spaces (Free CPU Tier) Inference Microservice for DermaFair AI v2.
Isolates BiomedCLIP / open_clip + Stage 1 Skin Gate + FAISS kNN + Visual Triage from Render's 512 MB tier.
"""

import io
import json
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from ml.ood.skin_gate import load_dermlip_gate, score_skin_gate_from_embeddings
from ml.triage.severity import assess_visual_severity

app = FastAPI(title="DermaFair AI v2 Inference Space", version="2.0.0")

DISCLAIMER = (
    "DermaFair AI is strictly an academic research prototype. Predictions are experimental, "
    "may be inaccurate, and are NOT clinically validated or intended for medical diagnosis."
)

_STATE: dict = {}


def _get_runtime():
    if "loaded" not in _STATE:
        model, preprocess, s_emb, n_emb, device = load_dermlip_gate()
        idx_p = Path("models/faiss_index/index.faiss")
        meta_p = Path("models/faiss_index/metadata.json")
        index = faiss.read_index(str(idx_p)) if idx_p.exists() else None
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else []
        _STATE["loaded"] = (model, preprocess, s_emb, n_emb, device, index, meta)
    return _STATE["loaded"]


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "dermafair-ai-v2-space",
        "faiss_ready": Path("models/faiss_index/index.faiss").exists(),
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
        rgb_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    triage = assess_visual_severity(raw)
    model, preprocess, s_emb, n_emb, device, index, meta = _get_runtime()

    with torch.no_grad():
        inp = preprocess(rgb_img).unsqueeze(0).to(device)
        feat = model.encode_image(inp)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        vec = feat.cpu().numpy().astype(np.float32)

    gate = score_skin_gate_from_embeddings(vec[0], s_emb, n_emb, margin_threshold=0.0)
    if not gate["is_skin"]:
        return {
            "is_skin": False,
            "is_unknown": True,
            "abstained": True,
            "abstention_reason": "non_skin_input",
            "predicted_class": "Unknown / Out-of-Distribution",
            "confidence": 0.0,
            "uncertainty_entropy": 1.0,
            "ood_score": gate["margin"],
            "threshold_group": fst_group or "GLOBAL_FALLBACK",
            "predictions": [],
            "rare_matches": [],
            "visual_triage": triage,
            "quality": {"valid": True, "width": rgb_img.width, "height": rgb_img.height, "quality_ok": True, "warnings": []},
            "disclaimer": DISCLAIMER,
        }

    predictions = []
    class_probs = {}
    if index is not None and meta and index.d == vec.shape[1]:
        sims, idxs = index.search(vec, k=15)
        votes = Counter()
        for sim, i in zip(sims[0], idxs[0]):
            if 0 <= i < len(meta):
                votes[meta[i]["disease"]] += max(float(sim), 0.0)
        total = sum(votes.values()) or 1.0
        for dis, sc in votes.most_common(5):
            prob = round(sc / total, 4)
            predictions.append({"disease": dis, "confidence": prob, "source": "biomedclip+faiss"})
            class_probs[dis] = prob

    top_dis = predictions[0]["disease"] if predictions else "Unknown / Out-of-Distribution"
    top_conf = predictions[0]["confidence"] if predictions else 0.0
    abstained = len(predictions) == 0 or top_conf < 0.20

    return {
        "model_name": "dermafair_v2_biomedclip_faiss",
        "known_classes_count": len({m["disease"] for m in meta}) if meta else 0,
        "is_skin": True,
        "is_unknown": abstained,
        "abstained": abstained,
        "abstention_reason": "low_faiss_consensus" if abstained else None,
        "predicted_class": "Unknown / Out-of-Distribution" if abstained else top_dis,
        "top_candidate": top_dis,
        "confidence": top_conf,
        "uncertainty_entropy": round(1.0 - top_conf, 4),
        "ood_score": gate["margin"],
        "threshold_group": fst_group or "GLOBAL_FALLBACK",
        "predictions": predictions,
        "class_probabilities": class_probs,
        "rare_matches": [p for p in predictions if p["confidence"] < 0.25],
        "visual_triage": triage,
        "quality": {"valid": True, "width": rgb_img.width, "height": rgb_img.height, "quality_ok": True, "warnings": []},
        "disclaimer": DISCLAIMER,
    }
