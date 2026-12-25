"""Execute the complete DermaFair AI v2 open-set, FAISS rare-disease, MaRS OOD, and Mondrian calibration
benchmark on ml/artifacts/splits_v2.json using locally cached dinov2_vits14 (384-d).
(google/derm-foundation 6144-d can be substituted seamlessly via extract_embeddings_v2.py on Colab T4.)
"""

import json
import time
import warnings
from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR100

from ml.ood.mars_detector import MaRSDetector
from ml.ood.mondrian_calibrator import MondrianCalibrator
from ml.scripts.build_faiss_index import _l2_normalize
from ml.scripts.eval_v2_open_set import evaluate_rare_faiss
from ml.scripts.train_fusion_head_3seed import SEEDS, train_single_seed
from scripts.check_fairness_gate import compute_ood_fairness_gap

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(8)

TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class _RecordsDS(Dataset):
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        return TF(Image.open(self.records[idx]["image_path"]).convert("RGB"))


@torch.no_grad()
def _extract_records(backbone: torch.nn.Module, records: list[dict]) -> np.ndarray:
    loader = DataLoader(_RecordsDS(records), batch_size=32, shuffle=False)
    return torch.cat([backbone(x).cpu() for x in loader], dim=0).numpy().astype(np.float32)


@torch.no_grad()
def _extract_far_ood(backbone: torch.nn.Module) -> dict[str, np.ndarray]:
    ds = CIFAR100(root="datasets/raw/cifar100", train=False, download=False)
    cif_imgs = torch.stack([TF(ds[i][0]) for i in range(500)])
    cif_feats = torch.cat([backbone(cif_imgs[i : i + 32]).cpu() for i in range(0, len(cif_imgs), 32)], dim=0).numpy().astype(np.float32)

    rng = np.random.default_rng(42)
    noise_imgs = torch.stack([TF(Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))) for _ in range(100)])
    noise_feats = torch.cat([backbone(noise_imgs[i : i + 32]).cpu() for i in range(0, len(noise_imgs), 32)], dim=0).numpy().astype(np.float32)

    flat_imgs = torch.stack([TF(Image.fromarray(np.full((224, 224, 3), 180, dtype=np.uint8))) for _ in range(100)])
    flat_feats = torch.cat([backbone(flat_imgs[i : i + 32]).cpu() for i in range(0, len(flat_imgs), 32)], dim=0).numpy().astype(np.float32)
    return {"cifar100": cif_feats, "gaussian_noise": noise_feats, "blank_flat": flat_feats}


def _fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    thresh = np.percentile(id_scores, 95.0)
    return round(float(np.mean(ood_scores <= thresh)), 4)


def main() -> None:
    t0 = time.perf_counter()
    splits = json.loads(Path("ml/artifacts/splits_v2.json").read_text(encoding="utf-8"))
    id_classes = splits["id_classes"]
    cls_to_idx = {c: i for i, c in enumerate(id_classes)}

    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True).eval()

    r_tr = splits["splits"]["id_train"]
    r_val = splits["splits"]["id_val"]
    r_te = splits["splits"]["id_test"]
    r_rare = splits["splits"]["rare_fewshot"]
    r_near = splits["splits"]["near_ood"]

    x_tr = _extract_records(backbone, r_tr)
    x_val = _extract_records(backbone, r_val)
    x_te = _extract_records(backbone, r_te)
    x_rare = _extract_records(backbone, r_rare)
    x_near = _extract_records(backbone, r_near)
    far_ood = _extract_far_ood(backbone)

    # Build FAISS index on id_train + rare_fewshot
    all_vecs = _l2_normalize(np.concatenate([x_tr, x_rare], axis=0))
    index = faiss.IndexFlatIP(all_vecs.shape[1])
    index.add(all_vecs)
    faiss_dir = Path("models/faiss_index")
    faiss_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(faiss_dir / "index.faiss"))
    meta = [
        {"id": r["id"], "disease": r["disease"], "fst_group": r.get("fst_group", "UNANNOTATED"), "source_dataset": r.get("source_dataset", "unknown"), "verified": True}
        for r in (r_tr + r_rare)
    ]
    (faiss_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 3-seed Group DRO Fusion Head
    y_tr = np.array([cls_to_idx[r["disease"]] for r in r_tr], dtype=np.int64)
    y_val = np.array([cls_to_idx[r["disease"]] for r in r_val], dtype=np.int64)
    y_te = np.array([cls_to_idx[r["disease"]] for r in r_te], dtype=np.int64)
    g_tr = [r.get("fst_group", "UNANNOTATED") for r in r_tr]
    g_val = [r.get("fst_group", "UNANNOTATED") for r in r_val]
    g_te = [r.get("fst_group", "UNANNOTATED") for r in r_te]

    seed_runs = [
        {k: v for k, v in train_single_seed(x_tr, y_tr, g_tr, x_val, y_val, x_te, y_te, g_te, len(id_classes), s).items() if k != "state_dict"}
        for s in SEEDS
    ]

    # MaRS Stage 2 OOD Detector + Mondrian Calibrator
    mars = MaRSDetector(in_dim=x_tr.shape[1], shrinkage=1e-2)
    mars.fit(x_tr, x_val, epochs=20, batch_size=64)
    s_val = mars.score(x_val)
    s_te = mars.score(x_te)
    s_near = mars.score(x_near)

    near_auroc = float(roc_auc_score(np.concatenate([np.zeros(len(s_te)), np.ones(len(s_near))]), np.concatenate([s_te, s_near])))
    far_metrics = {}
    for name, fx in far_ood.items():
        s_far = mars.score(fx)
        auroc = float(roc_auc_score(np.concatenate([np.zeros(len(s_te)), np.ones(len(s_far))]), np.concatenate([s_te, s_far])))
        far_metrics[name] = {"n": len(fx), "auroc": round(auroc, 4), "fpr95": _fpr95(s_te, s_far)}

    cal = MondrianCalibrator(quantile=0.95, min_group_n=30).fit(s_val, g_val)
    far_by_group = {}
    for g in ("FST_I_II", "FST_III_IV", "FST_V_VI"):
        mask = np.array(g_te) == g
        if np.any(mask):
            abstain = [cal.predict_ood(float(sc), g)["is_unknown"] for sc in s_te[mask]]
            far_by_group[g] = round(float(np.mean(abstain)), 4)

    delta_ood = compute_ood_fairness_gap(far_by_group.get("FST_I_II", 0.0), far_by_group.get("FST_V_VI", 0.0))
    rare_metrics = evaluate_rare_faiss(x_tr, x_rare, [r["disease"] for r in r_rare], [r["disease"] for r in r_tr])

    report = {
        "backbone": "dinov2_vits14 (local cached; google/derm-foundation awaits gated HF terms)",
        "embedding_dim": int(x_tr.shape[1]),
        "faiss_total_indexed": int(index.ntotal),
        "id_3seed_group_dro": seed_runs,
        "rare_fewshot_faiss": rare_metrics,
        "near_ood_mars": {"n": len(x_near), "auroc": round(near_auroc, 4), "fpr95": _fpr95(s_te, s_near)},
        "far_ood_mars": far_metrics,
        "mondrian_thresholds": cal.group_thresholds,
        "ood_fairness": {"far_by_group": far_by_group, "delta_ood": delta_ood},
        "eval_duration_s": round(time.perf_counter() - t0, 2),
    }
    Path("ml/artifacts/v2_open_set_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
