from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app
from backend.database.session import Base, engine

Base.metadata.create_all(bind=engine)
client = TestClient(app)


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    img = Image.new("RGB", (width, height), color=(180, 130, 110))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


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
        data={"model_name": "mobilenet_v3_small"},
    )
    assert res.status_code == 400


def test_predict_supports_webp_format():
    img = Image.new("RGB", (128, 128), color=(180, 130, 110))
    buf = BytesIO()
    img.save(buf, format="WEBP")
    res = client.post(
        "/api/v1/predict",
        files={"file": ("lesion.webp", buf.getvalue(), "image/webp")},
        data={"model_name": "mobilenet_v3_small"},
    )
    assert res.status_code == 200
    assert res.json()["valid"] is True


def test_predict_valid_png_with_gradcam():
    img_bytes = _make_png_bytes()
    res = client.post(
        "/api/v1/predict",
        files={"file": ("lesion.png", img_bytes, "image/png")},
        data={"model_name": "mobilenet_v3_small"},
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


def test_master_model_endpoint():
    res = client.get("/api/v1/master-model")
    assert res.status_code == 200
    data = res.json()
    assert data["master_model"]["master_model_name"] == "dermafair_master_real_isic_v1"
    assert data["master_model"]["is_synthetic"] is False


def test_datasets_endpoint():
    res = client.get("/api/v1/datasets")
    assert res.status_code == 200
    data = res.json()
    assert len(data["datasets"]) >= 5


def test_auth_and_rbac_flow():
    import uuid

    uname = f"user_{uuid.uuid4().hex[:8]}"
    email = f"{uname}@example.org"
    reg = client.post(
        "/api/v1/auth/register",
        json={"username": uname, "email": email, "password": "StrongPassword123!", "role": "researcher"},
    )
    assert reg.status_code == 201
    assigned_role = reg.json()["role"]

    login = client.post("/api/v1/auth/login", json={"username": uname, "password": "StrongPassword123!"})
    assert login.status_code == 200
    token = login.json()["access_token"]

    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["username"] == uname

    # Admin endpoint requires admin role
    admin_res = client.get("/api/v1/admin/users", headers={"Authorization": f"Bearer {token}"})
    if assigned_role == "admin":
        assert admin_res.status_code == 200
    else:
        assert admin_res.status_code == 403

    # Unauthenticated access must be rejected
    unauth = client.get("/api/v1/auth/me")
    assert unauth.status_code == 401
