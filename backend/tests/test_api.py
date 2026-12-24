from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.main import app
from backend.database.session import Base, engine

Base.metadata.create_all(bind=engine)
client = TestClient(app)


def _make_png_bytes(width: int = 128, height: int = 128, with_ellipse: bool = False) -> bytes:
    img = Image.new("RGB", (width, height), color=(225, 190, 170))
    if with_ellipse:
        draw = ImageDraw.Draw(img)
        draw.ellipse([32, 32, 96, 96], fill=(110, 65, 45))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"
    assert res.headers.get("X-Content-Type-Options") == "nosniff"
    assert res.headers.get("X-Frame-Options") == "DENY"


def test_cors_blocks_evil_origin():
    res = client.get("/api/v1/overview", headers={"Origin": "https://evil-attacker.example.com"})
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") != "https://evil-attacker.example.com"


def test_overview_endpoint():
    res = client.get("/api/v1/overview")
    assert res.status_code == 200
    data = res.json()
    assert "disclaimer" in data
    assert data["models_trained"] >= 1


def test_fairness_endpoint():
    res = client.get("/api/v1/fairness")
    assert res.status_code == 200
    data = res.json()
    assert "models" in data


def test_predict_rejects_corrupted_non_image():
    res = client.post(
        "/api/v1/predict",
        files={"file": ("test.txt", b"not an image", "text/plain")},
        data={"model_name": "dermafair_master_v1"},
    )
    assert res.status_code == 400


def test_predict_rejects_corrupted_image_without_stack_leak():
    res = client.post(
        "/api/v1/predict",
        files={"file": ("corrupt.png", b"not-a-real-png-header", "image/png")},
        data={"model_name": "dermafair_master_v1"},
    )
    assert res.status_code == 400
    assert "BytesIO" not in res.json()["detail"]
    assert res.json()["detail"] == "Invalid or corrupted image file."


def test_predict_rejects_path_traversal_model_name():
    img_bytes = _make_png_bytes()
    res = client.post(
        "/api/v1/predict",
        files={"file": ("lesion.png", img_bytes, "image/png")},
        data={"model_name": "../../etc/passwd"},
    )
    assert res.status_code == 400


def test_predict_rejects_oversized_upload_413():
    oversized = b"\x89PNG\r\n\x1a\n" + b"0" * (10 * 1024 * 1024 + 1024)
    res = client.post(
        "/api/v1/predict",
        files={"file": ("huge.png", oversized, "image/png")},
        data={"model_name": "dermafair_master_v1"},
    )
    assert res.status_code == 413


def test_predict_supports_webp_format():
    img = Image.new("RGB", (128, 128), color=(180, 130, 110))
    buf = BytesIO()
    img.save(buf, format="WEBP")
    res = client.post(
        "/api/v1/predict",
        files={"file": ("lesion.webp", buf.getvalue(), "image/webp")},
        data={"model_name": "dermafair_master_v1"},
    )
    assert res.status_code == 200
    assert res.json()["valid"] is True


def test_predict_valid_png_with_gradcam():
    img_bytes = _make_png_bytes(with_ellipse=True)
    res = client.post(
        "/api/v1/predict",
        files={"file": ("lesion.png", img_bytes, "image/png")},
        data={"model_name": "dermafair_master_v1"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["valid"] is True
    assert data["model_available"] is True
    assert "predicted_class" in data
    assert "is_unknown" in data
    assert "ood_score" in data
    assert "gradcam_base64" in data
    assert "disclaimer" in data


def test_predict_synthetic_flat_ellipse_abstains_as_ood():
    img_bytes = _make_png_bytes(width=224, height=224, with_ellipse=True)
    res = client.post(
        "/api/v1/predict",
        files={"file": ("synth_ellipse.png", img_bytes, "image/png")},
        data={"model_name": "dermafair_master_v1"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["is_unknown"] is True
    assert data["abstained"] is True


def test_master_model_endpoint():
    res = client.get("/api/v1/master-model")
    assert res.status_code == 200
    data = res.json()
    assert data["master_model"]["master_model_name"].startswith("dermafair_master_")


def test_datasets_endpoint():
    res = client.get("/api/v1/datasets")
    assert res.status_code == 200
    data = res.json()
    assert len(data["datasets"]) >= 5


def test_auth_and_non_admin_registration():
    import uuid

    uname = f"user_{uuid.uuid4().hex[:8]}"
    email = f"{uname}@example.org"
    reg = client.post(
        "/api/v1/auth/register",
        json={"username": uname, "email": email, "password": "StrongPassword123!", "role": "admin"},
    )
    assert reg.status_code == 201
    # Must never self-register as admin
    assert reg.json()["role"] == "researcher"

    login = client.post("/api/v1/auth/login", json={"username": uname, "password": "StrongPassword123!"})
    assert login.status_code == 200
    token = login.json()["access_token"]

    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["username"] == uname

    admin_res = client.get("/api/v1/admin/users", headers={"Authorization": f"Bearer {token}"})
    assert admin_res.status_code == 403

    unauth = client.get("/api/v1/auth/me")
    assert unauth.status_code == 401


def test_metrics_endpoint_reports_counters():
    res = client.get("/metrics")
    assert res.status_code == 200
    assert "dermafair_requests_total" in res.text
    assert "dermafair_inference_total" in res.text
    assert "dermafair_abstentions_total" in res.text


def test_request_id_header_is_propagated():
    res = client.get("/health", headers={"X-Request-ID": "trace-check-123"})
    assert res.status_code == 200
    assert res.headers.get("X-Request-ID") == "trace-check-123"


def test_multimodal_ensemble_components():
    import numpy as np
    import pandas as pd
    import torch

    from ml.models.multimodal_ensemble import (
        ModelEMA,
        MultimodalFusionHead,
        encode_scin_metadata,
        mixup_batch,
        soft_vote_ensemble,
    )

    df = pd.DataFrame([{"textures_raised_or_bumpy": "YES", "sex_at_birth": "FEMALE", "age_group": "AGE_30_TO_39"}])
    meta, vocab = encode_scin_metadata(df)
    assert meta.shape[0] == 1 and meta.shape[1] > 20 and "sex_at_birth" in vocab

    head = MultimodalFusionHead(img_dim=16, meta_dim=meta.shape[1], num_classes=5)
    ema = ModelEMA(head)
    ema.update(head)
    out = head(torch.randn(2, 16), torch.randn(2, meta.shape[1]))
    assert out.shape == (2, 5)

    mx, my = mixup_batch(torch.randn(4, 16), torch.tensor([0, 1, 2, 3]), num_classes=5, alpha=0.2)
    assert mx.shape == (4, 16) and my.shape == (4, 5)

    ens = soft_vote_ensemble([np.array([[0.8, 0.2]]), np.array([[0.4, 0.6]])], weights=[0.5, 0.5])
    assert np.allclose(ens, np.array([[0.6, 0.4]]))
