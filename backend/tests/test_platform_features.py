"""Tests for DL Dual-Mode Router, Analytics API, and Weekly Drift Digest."""

from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app
from ml.inference.dual_router import classify_acquisition_mode
from scripts.generate_drift_digest import build_digest

client = TestClient(app)


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_dual_router_detects_clinical_vs_vignetted_dermoscopic():
    # Flat warm image -> clinical smartphone route
    flat = np.full((224, 224, 3), [190, 150, 130], dtype=np.uint8)
    r_clin = classify_acquisition_mode(_png_bytes(flat))
    assert r_clin["recommended_route"] == "scin_5class"

    # Dark corners + bright warm center -> dermoscopic vignette heuristic route
    yy, xx = np.ogrid[:224, :224]
    dist = np.sqrt((yy - 112) ** 2 + (xx - 112) ** 2)
    derm = np.zeros((224, 224, 3), dtype=np.uint8)
    mask = dist < 95
    derm[mask] = [200, 140, 120]
    r_derm = classify_acquisition_mode(_png_bytes(derm))
    assert r_derm["recommended_route"] == "dermoscopy_7class"


def test_route_mode_endpoint():
    flat = np.full((128, 128, 3), [180, 140, 120], dtype=np.uint8)
    res = client.post("/api/v1/route-mode", files={"file": ("skin.png", _png_bytes(flat), "image/png")})
    assert res.status_code == 200
    assert res.json()["recommended_route"] in ("scin_5class", "dermoscopy_7class")


def test_analytics_endpoint():
    res = client.get("/api/v1/analytics")
    assert res.status_code == 200
    data = res.json()
    assert len(data["comparison"]) >= 1
    assert "calibration" in data


def test_drift_digest_generator():
    md = build_digest()
    assert "Active Master Model" in md
    assert "dermafair_master_5class_distilled_v2" in md
