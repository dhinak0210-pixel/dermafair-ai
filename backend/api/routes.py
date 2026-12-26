import json
import time
import urllib.request
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.core.metrics import metrics_store
from backend.core.rate_limit import predict_rate_limiter
from backend.database.models import PredictionLog, ResearchReference
from backend.database.session import get_db
from backend.services.medical_info import lookup_medical_info
from backend.services.review_queue import enqueue_opt_in_review
from ml.inference.predictor import DISCLAIMER, run_inference
from ml.triage.severity import assess_visual_severity

router = APIRouter(prefix="/api/v1", tags=["dermafair"])


def _try_hf_space_infer(file_bytes: bytes, filename: str, fst_group: str | None) -> dict | None:
    """Call optional Hugging Face Space v2 inference microservice; return None on cold-start/failure."""
    base = settings.HF_SPACE_INFER_URL.strip().rstrip("/")
    if not base:
        return None
    boundary = f"----DermaFair{uuid.uuid4().hex}"
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename or 'upload.png'}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode(),
        file_bytes,
        b"\r\n",
    ]
    if fst_group:
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"fst_group\"\r\n\r\n{fst_group}\r\n".encode())
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(
        f"{base}/infer",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}", "User-Agent": "DermaFair-Render/0.2"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:  # nosec B310
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and data.get("predictions"):
            return data
    except Exception:
        return None
    return None


def _load_eval_summary() -> dict:
    summary_path = Path(settings.MODEL_ARTIFACTS_DIR) / "evaluation_summary.json"
    if not summary_path.exists():
        return {"models": [], "classes": []}
    return json.loads(summary_path.read_text())


@router.get("/overview")
def get_overview():
    summary = _load_eval_summary()
    return {
        "platform": settings.APP_NAME,
        "disclaimer": DISCLAIMER,
        "models_trained": len(summary.get("models", [])),
        "models": summary.get("models", []),
        "classes": summary.get("classes", []),
    }


@router.post("/predict")
async def predict_skin_lesion(
    request: Request,
    file: UploadFile = File(...),
    model_name: str = Form("dermafair_master_v1"),
    fst_group: str | None = Form(None),
    consent_research_review: bool = Form(False),
    db: Session = Depends(get_db),
):
    predict_rate_limiter.check(request)
    ext = (file.filename or "").rsplit(".", 1)[-1].lower() if "." in (file.filename or "") else ""
    allowed = settings.allowed_extensions_set
    if "*" not in allowed and ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '.{ext}'. Allowed: {', '.join(sorted(allowed))}.",
        )

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
            )
        chunks.append(chunk)
    file_bytes = b"".join(chunks)

    t0 = time.perf_counter()
    hf_result = _try_hf_space_infer(file_bytes, file.filename or "upload.png", fst_group)
    if hf_result is not None:
        hf_result["valid"] = True
        hf_result["model_available"] = True
        result = hf_result
    else:
        result = run_inference(
            file_bytes=file_bytes,
            model_name=model_name,
            artifacts_dir=settings.MODEL_ARTIFACTS_DIR,
            max_size_mb=settings.MAX_UPLOAD_SIZE_MB,
        )
    if not result["valid"]:
        raise HTTPException(status_code=400, detail=result["error"])

    # Enrich with lightweight CPU visual triage & cached NIH/PubMed/Wikipedia medical info
    result["visual_triage"] = assess_visual_severity(file_bytes)
    target_disease = result.get("top_candidate") if result.get("is_unknown") else result.get("predicted_class")
    if target_disease and target_disease != "Unknown / Out-of-Distribution":
        result["medical_info"] = lookup_medical_info(str(target_disease), allow_network=(settings.APP_ENV == "production"))
    if consent_research_review:
        result["review_queue"] = enqueue_opt_in_review(
            file_bytes=file_bytes,
            top_prediction=str(target_disease or result.get("predicted_class", "Unknown")),
            mars_score=result.get("ood_score"),
            fst_optional=fst_group,
            consent=True,
        )

    if result.get("model_available"):
        metrics_store.record_inference(bool(result.get("abstained")), time.perf_counter() - t0)
        log = PredictionLog(
            model_version=result.get("model_name", model_name),
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            uncertainty_entropy=result["uncertainty_entropy"],
            abstained=result["abstained"],
            ood_score=result.get("ood_score", 0.0),
            image_quality_ok=result["quality"]["quality_ok"],
        )
        db.add(log)
        db.commit()

    return result


@router.get("/medical-info/{disease}")
def get_medical_info(disease: str):
    return lookup_medical_info(disease, allow_network=True)


@router.get("/fairness")
def get_fairness_report():
    summary = _load_eval_summary()
    models_out = [
        {
            "architecture": m["architecture"],
            "dataset": m["dataset"],
            "is_synthetic": m["is_synthetic"],
            "fairness": m["fairness"],
        }
        for m in summary.get("models", [])
    ]
    return {"disclaimer": DISCLAIMER, "models": models_out}


@router.get("/master-model")
def get_master_model():
    summary = _load_eval_summary()
    benchmarks: list[dict] = []
    for fname in ("track_ac_scin_multimodal_report.json", "track_b_dermoscopy_7class_report.json"):
        bp = Path(settings.MODEL_ARTIFACTS_DIR) / fname
        if bp.exists():
            benchmarks.append(json.loads(bp.read_text(encoding="utf-8")))
    return {
        "disclaimer": DISCLAIMER,
        "master_model": summary.get("master_model"),
        "ensemble": summary.get("ensemble"),
        "distilled": summary.get("distilled"),
        "baselines_count": len(summary.get("baselines", [])),
        "finetuned_count": len(summary.get("finetuned", [])),
        "benchmarks": benchmarks,
    }


@router.get("/datasets")
def get_datasets_info():
    import csv

    registry_path = Path("data/dataset_registry.csv")
    datasets = []
    if registry_path.exists():
        with registry_path.open(encoding="utf-8") as f:
            datasets = list(csv.DictReader(f))
    stats_path = Path("data/dataset_statistics.json")
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    return {"datasets": datasets, "active_statistics": stats}


@router.get("/isic-public")
def get_isic_public_evaluation():
    p = Path(settings.MODEL_ARTIFACTS_DIR) / "isic_public_evaluation.json"
    if not p.exists():
        return {"available": False, "models": []}
    return {"available": True, **json.loads(p.read_text(encoding="utf-8"))}


async def _read_upload_bounded(file: UploadFile, max_mb: int) -> bytes:
    max_bytes = max_mb * 1024 * 1024
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        chunk = await file.read(65536)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds {max_mb} MB limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("/route-mode")
async def route_acquisition_mode(file: UploadFile = File(...)):
    """Heuristic Dual-Mode router (dermoscopy_7class vs. scin_5class)."""
    from ml.inference.dual_router import classify_acquisition_mode

    raw = await _read_upload_bounded(file, settings.MAX_UPLOAD_SIZE_MB)
    try:
        return classify_acquisition_mode(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc


@router.get("/analytics")
def get_analytics_dashboard():
    """Consolidated DL, Fairness, Calibration & Benchmark comparison analytics."""
    summary = _load_eval_summary()
    mm = summary.get("master_model") or {}
    comparison = []
    if mm:
        comparison.append({
            "name": "Master v2 (SCIN 5-cls)",
            "top1": round(float(mm.get("test_accuracy") or 0.0) * 100, 2),
            "top2": None,
            "top3": None,
            "balanced_acc": round(float(mm.get("test_balanced_accuracy") or 0.0) * 100, 2),
            "macro_f1": round(float(mm.get("test_macro_f1") or 0.0) * 100, 2),
            "ece": mm.get("test_ece"),
        })
    for fname, label in (
        ("track_ac_scin_multimodal_report.json", "Track A+C (BiomedCLIP)"),
        ("track_b_dermoscopy_7class_report.json", "Track B (ISIC Dermoscopy)"),
    ):
        bp = Path(settings.MODEL_ARTIFACTS_DIR) / fname
        if bp.exists():
            d = json.loads(bp.read_text(encoding="utf-8"))
            comparison.append({
                "name": label,
                "top1": round(float(d.get("top1_accuracy") or 0.0) * 100, 2),
                "top2": round(float(d.get("top2_accuracy") or 0.0) * 100, 2) if d.get("top2_accuracy") is not None else None,
                "top3": round(float(d.get("top3_accuracy") or 0.0) * 100, 2) if d.get("top3_accuracy") is not None else None,
                "balanced_acc": round(float(d.get("balanced_accuracy") or 0.0) * 100, 2),
                "macro_f1": round(float(d.get("macro_f1") or 0.0) * 100, 2),
                "ece": d.get("ece"),
            })

    subgroups = mm.get("fairness", {}).get("subgroups", {})
    calibration = [
        {
            "subgroup": g,
            "ece": v.get("ece", 0.0),
            "sample_count": v.get("sample_count", 0),
            "low_power": v.get("sample_count", 0) < 30,
        }
        for g, v in subgroups.items()
    ]
    return {
        "disclaimer": DISCLAIMER,
        "comparison": comparison,
        "calibration": calibration,
        "max_min_recall_gap": mm.get("fairness", {}).get("max_min_recall_gap"),
    }


@router.get("/research")
def list_research_references(db: Session = Depends(get_db)):
    refs = db.query(ResearchReference).all()
    return {
        "references": [
            {
                "id": r.id,
                "title": r.title,
                "authors": r.authors,
                "year": r.year,
                "doi": r.doi,
                "url": r.url,
                "notes": r.notes,
            }
            for r in refs
        ]
    }
