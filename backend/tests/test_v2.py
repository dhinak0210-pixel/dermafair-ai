"""End-to-end unit and integration tests for DermaFair AI v2 modules (Phases 1.5 - 6)."""

import io
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.main import app
from backend.services.medical_info import lookup_medical_info
from backend.services.review_queue import enqueue_opt_in_review, mark_verified
from ml.ood.mars_detector import MaRSDetector
from ml.ood.mondrian_calibrator import MondrianCalibrator
from ml.ood.skin_gate import score_skin_gate_from_embeddings
from ml.scripts.build_faiss_index import add_reference_embeddings
from ml.scripts.train_fusion_head_3seed import fuse_probabilities
from ml.triage.severity import TRIAGE_DISCLAIMER, assess_visual_severity
from scripts.check_fairness_gate import compute_ood_fairness_gap
from scripts.verify_and_index import index_verified_items

client = TestClient(app)


def _sample_skin_png() -> bytes:
    rng = np.random.default_rng(7)
    arr = rng.integers(110, 210, size=(224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    draw.ellipse([60, 60, 160, 160], fill=(165, 95, 85))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_mars_and_mondrian_ood_pipeline(tmp_path: Path):
    rng = np.random.default_rng(42)
    x_tr = rng.normal(0.0, 0.2, size=(60, 32)).astype(np.float32)
    x_val = rng.normal(0.0, 0.2, size=(40, 32)).astype(np.float32)
    x_ood = rng.normal(3.5, 0.5, size=(10, 32)).astype(np.float32)

    mars = MaRSDetector(in_dim=32, shrinkage=1e-2)
    mars.fit(x_tr, x_val, epochs=5, batch_size=16)
    s_val = mars.score(x_val)
    s_ood = mars.score(x_ood)
    assert float(np.mean(s_ood)) > float(np.mean(s_val))

    cal = MondrianCalibrator(quantile=0.95, min_group_n=30).fit(s_val, ["FST_I_II"] * 32 + ["FST_V_VI"] * 8)
    thresh_12, grp_12 = cal.threshold_for("FST_I_II")
    thresh_56, grp_56 = cal.threshold_for("FST_V_VI")
    assert grp_12 == "FST_I_II" and thresh_12 > 0
    assert grp_56 == "GLOBAL_FALLBACK" and thresh_56 == cal.global_threshold

    save_p = tmp_path / "mars.pt"
    mars.save(str(save_p))
    loaded = MaRSDetector.load(str(save_p))
    assert np.allclose(loaded.score(x_ood[:2]), s_ood[:2], atol=1e-5)


def test_skin_gate_and_ood_fairness_gap():
    skin_t = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    non_skin_t = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    ok = score_skin_gate_from_embeddings(np.array([0.9, 0.1, 0.0]), skin_t, non_skin_t)
    rej = score_skin_gate_from_embeddings(np.array([0.1, 0.9, 0.0]), skin_t, non_skin_t)
    assert ok["is_skin"] is True and ok["is_unknown"] is False
    assert rej["is_skin"] is False and rej["reason"] == "non_skin_input"
    assert compute_ood_fairness_gap(0.04, 0.09) == 0.05


def test_visual_triage_and_medical_cache(tmp_path: Path):
    triage = assess_visual_severity(_sample_skin_png())
    assert triage["band"] in {"Mild", "Moderate", "Severe (Seek Prompt Dermatologist Review)"}
    assert "Stage" not in triage["band"]
    assert triage["disclaimer"] == TRIAGE_DISCLAIMER

    db_p = tmp_path / "med.db"
    info = lookup_medical_info("Eczema", db_path=db_p, allow_network=False)
    assert info["disease"] == "Eczema" and "medlineplus.gov" in info["source_url"]
    # Second call hits SQLite cache
    cached = lookup_medical_info("Eczema", db_path=db_p, allow_network=False)
    assert cached == info


def test_verified_continual_learning_faiss_loop(tmp_path: Path):
    raw_png = _sample_skin_png()
    # Unchecked consent -> None
    assert enqueue_opt_in_review(raw_png, "Unknown", consent=False, db_path=tmp_path / "q.db", img_dir=tmp_path / "imgs") is None

    # Opt-in consent -> EXIF stripped + queued
    q_item = enqueue_opt_in_review(
        raw_png,
        "Unknown",
        mars_score=21.5,
        fst_optional="FST_V_VI",
        consent=True,
        db_path=tmp_path / "q.db",
        img_dir=tmp_path / "imgs",
    )
    assert q_item is not None and q_item["exif_stripped"] is True

    # Seed an initial FAISS index
    idx_dir = tmp_path / "faiss_index"
    rng = np.random.default_rng(1)
    base_vecs = rng.normal(size=(5, 16)).astype(np.float32)
    base_meta = [{"id": f"b_{i}", "disease": "Eczema", "fst_group": "FST_I_II", "source_dataset": "scin", "verified": True} for i in range(5)]
    add_reference_embeddings(base_vecs, base_meta, idx_dir)

    # Mark rare disease verified and index (<1s)
    rare_vec = np.ones((16,), dtype=np.float32)
    mark_verified(q_item["uuid"], "Rare_Pemphigus_Vulgaris", db_path=tmp_path / "q.db")
    res = index_verified_items(lambda _p: rare_vec, db_path=tmp_path / "q.db", index_dir=idx_dir)
    assert res["indexed"] == 1 and res["total"] == 6

    import faiss

    idx = faiss.read_index(str(idx_dir / "index.faiss"))
    meta = json.loads((idx_dir / "metadata.json").read_text(encoding="utf-8"))
    q_norm = (rare_vec / np.linalg.norm(rare_vec)).reshape(1, -1).astype(np.float32)
    _sims, nn = idx.search(q_norm, 1)
    assert meta[int(nn[0][0])]["disease"] == "Rare_Pemphigus_Vulgaris"


def test_fusion_probabilities_and_predict_v2_enrichment():
    p = fuse_probabilities(np.array([[0.8, 0.2]]), np.array([[0.4, 0.6]]), np.array([[0.5, 0.5]]))
    assert np.allclose(p.sum(axis=1), 1.0)

    res = client.post(
        "/api/v1/predict",
        files={"file": ("skin.png", _sample_skin_png(), "image/png")},
        data={"consent_research_review": "false"},
    )
    assert res.status_code == 200
    body = res.json()
    assert "visual_triage" in body
    assert "review_queue" not in body


def test_hf_space_infer_fallback_when_unset():
    from backend.api.routes import _try_hf_space_infer

    assert _try_hf_space_infer(b"png", "test.png", "FST_V_VI") is None
