import gc
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision import transforms

from ml.explainability.gradcam import generate_gradcam_base64
from ml.models.architectures import build_model
from ml.preprocessing.quality import validate_and_inspect_image

torch.set_num_threads(1)

DISCLAIMER = (
    "DermaFair AI is an academic research and educational platform. Its predictions are experimental, "
    "may be inaccurate, and are not intended for diagnosis, treatment, or medical decision-making. "
    "Consult a qualified healthcare professional for medical concerns."
)

_TRANSFORM_CACHE: dict[int, transforms.Compose] = {}


def _get_transform(img_size: int) -> transforms.Compose:
    if img_size not in _TRANSFORM_CACHE:
        _TRANSFORM_CACHE[img_size] = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    return _TRANSFORM_CACHE[img_size]


_MODEL_CACHE: dict[str, tuple[torch.nn.Module, list[str], float, str, int]] = {}


def _verify_master_checksum(ckpt_path: Path) -> None:
    import hashlib
    import json

    cfg_path = ckpt_path.parent / "model_config.json"
    if ckpt_path.name == "model_weights.pt" and cfg_path.exists():
        expected = json.loads(cfg_path.read_text(encoding="utf-8")).get("sha256")
        if expected:
            actual = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError("Model checkpoint SHA-256 verification failed.")


def _get_cached_model(ckpt_path: Path, default_ood_thresh: float) -> tuple[torch.nn.Module, list[str], float, str, int]:
    key = str(ckpt_path.resolve())
    if key not in _MODEL_CACHE:
        _verify_master_checksum(ckpt_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        classes: list[str] = ckpt["classes"]
        model = build_model(ckpt["architecture"], num_classes=len(classes), pretrained=False)
        raw_sd = ckpt.get("model_state_dict") or ckpt["state_dict"]
        clean_sd = {k: v for k, v in raw_sd.items() if not k.startswith("_target.")}
        model.load_state_dict(clean_sd, strict=False)
        model.eval()
        ood_thresh = float(ckpt.get("ood_energy_threshold", default_ood_thresh))
        name = str(ckpt.get("master_model_name", ckpt["architecture"]))
        img_size = int(ckpt.get("img_size", 224 if len(classes) > 10 else 128))
        _MODEL_CACHE[key] = (model, classes, ood_thresh, name, img_size)
    return _MODEL_CACHE[key]


def run_inference(
    file_bytes: bytes,
    model_name: str = "dermafair_master_v1",
    artifacts_dir: str = "ml/artifacts",
    max_size_mb: int = 10,
    abstention_threshold: float = 0.55,
    entropy_threshold: float = 0.85,
    ood_energy_threshold: float = -1.0,
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", model_name) or ".." in model_name or Path(model_name).name != model_name:
        return {"valid": False, "error": "Invalid model name.", "disclaimer": DISCLAIMER}

    quality = validate_and_inspect_image(file_bytes, max_size_mb=max_size_mb)
    if not quality["valid"]:
        return {"valid": False, "error": quality["error"], "disclaimer": DISCLAIMER}

    master_ckpt = Path("models/master_model/model_weights.pt")
    if master_ckpt.exists():
        ckpt_path = master_ckpt
    elif (Path(artifacts_dir) / f"{model_name}.pt").exists():
        ckpt_path = Path(artifacts_dir) / f"{model_name}.pt"
    else:
        return {
            "valid": True,
            "model_available": False,
            "message": f"Master Model '{model_name}' is not trained or loaded yet. Run training first.",
            "quality": {k: v for k, v in quality.items() if k != "image"},
            "disclaimer": DISCLAIMER,
        }

    model, classes, ood_energy_threshold, cached_name, img_size = _get_cached_model(ckpt_path, ood_energy_threshold)

    img = quality["image"]
    tensor = _get_transform(img_size)(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
        # Energy-based OOD score: higher energy = less confident / more likely unknown disease
        ood_energy = float(-torch.logsumexp(logits, dim=1).item())

    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    max_entropy = math.log(len(classes))
    norm_entropy = round(entropy / max_entropy, 4) if max_entropy > 0 else 0.0

    effective_conf_thresh = min(abstention_threshold, 0.20) if len(classes) > 10 else abstention_threshold
    low_quality = not quality["quality_ok"]
    low_conf = confidence < effective_conf_thresh
    high_entropy = norm_entropy > entropy_threshold
    high_energy = ood_energy > ood_energy_threshold
    is_unknown = low_quality or low_conf or high_entropy or high_energy
    abstained = is_unknown

    reasons = []
    if low_quality:
        reasons.extend(quality["warnings"])
    if low_conf:
        reasons.append(f"low confidence ({confidence:.1%} < {effective_conf_thresh:.0%})")
    if high_entropy:
        reasons.append(f"high uncertainty entropy ({norm_entropy:.2f})")
    if high_energy:
        reasons.append(f"out-of-distribution energy ({ood_energy:.2f})")

    if os.getenv("DISABLE_GRADCAM", "").lower() in {"1", "true", "yes"}:
        gradcam_b64 = None
    else:
        gradcam_b64 = generate_gradcam_base64(model, tensor, img, target_class=pred_idx)
    gc.collect()

    from ml.ood.conformal import MondrianConformalCalibrator

    cfg_path = ckpt_path.parent / "model_config.json"
    conformal_cfg = None
    if cfg_path.exists():
        conformal_cfg = json.loads(cfg_path.read_text(encoding="utf-8")).get("conformal")
    if isinstance(conformal_cfg, dict) and "global_q_hat" in conformal_cfg:
        calibrator = MondrianConformalCalibrator(
            alpha=float(conformal_cfg.get("alpha", 0.10)),
            global_q_hat=float(conformal_cfg["global_q_hat"]),
            group_q_hats={k: float(v) for k, v in (conformal_cfg.get("group_q_hats") or {}).items()},
            group_counts={k: int(v) for k, v in (conformal_cfg.get("group_counts") or {}).items()},
        )
        conformal_calibrated = True
    else:
        calibrator = MondrianConformalCalibrator(alpha=0.10, global_q_hat=0.85)
        conformal_calibrated = False
    pred_set, q_hat_used, q_source = calibrator.predict_set(np.asarray(probs), classes, group=None)

    return {
        "valid": True,
        "model_available": True,
        "model_name": cached_name or model_name,
        "known_classes_count": len(classes),
        "predicted_class": "Unknown / Out-of-Distribution" if is_unknown else classes[pred_idx],
        "top_candidate": classes[pred_idx],
        "prediction_set": pred_set,
        "conformal_meta": {
            "calibrated": conformal_calibrated,
            "target_coverage": round(1.0 - calibrator.alpha, 4),
            "q_hat": q_hat_used,
            "source": q_source,
        },
        "is_unknown": is_unknown,
        "ood_score": round(ood_energy, 4),
        "confidence": round(confidence, 4),
        "uncertainty_entropy": norm_entropy,
        "abstained": abstained,
        "abstention_reason": "; ".join(reasons) if reasons else None,
        "class_probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, probs)},
        "gradcam_base64": gradcam_b64,
        "quality": {k: v for k, v in quality.items() if k != "image"},
        "disclaimer": DISCLAIMER,
    }
