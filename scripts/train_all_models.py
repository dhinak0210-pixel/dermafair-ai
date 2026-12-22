"""Train, fine-tune, ensemble, and distill all 10 DermaFair AI models.

Supports local CPU mode (low memory, sequential) and Colab/Kaggle GPU mode.
Logs every real run to MLflow (sqlite:///mlflow.db) and never fabricates metrics.
"""

import argparse
import gc
import json
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.data.demo_dataset import CLASSES, generate_synthetic_demo_dataset
from ml.fairness.metrics import compute_subgroup_fairness, expected_calibration_error
from ml.models.architectures import TEN_MODEL_ARCHITECTURES, build_model


class SkinDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label_idx"]), str(row["skin_tone"])


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_probs(probs_np: np.ndarray, y_true: np.ndarray, tones: list[str]) -> dict:
    y_pred = np.argmax(probs_np, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    ece = expected_calibration_error(probs_np, y_true)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist()
    try:
        roc_auc = float(roc_auc_score(y_true, probs_np, multi_class="ovr"))
    except ValueError:
        roc_auc = 0.0

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    per_class_metrics = [
        {
            "disease": c,
            "precision": round(float(report[c]["precision"]), 4),
            "recall": round(float(report[c]["recall"]), 4),
            "f1_score": round(float(report[c]["f1-score"]), 4),
            "support": int(report[c]["support"]),
            "predicted_count": int(np.sum(y_pred == i)),
        }
        for i, c in enumerate(CLASSES)
    ]

    disease_fairness = {}
    for i, c in enumerate(CLASSES):
        cls_mask = y_true == i
        if not np.any(cls_mask):
            continue
        sub = {}
        for grp in sorted(set(tones)):
            gm = cls_mask & np.array([t == grp for t in tones])
            cnt = int(np.sum(gm))
            if cnt:
                sub[grp] = {"sample_count": cnt, "recall": round(float(np.mean(y_pred[gm] == y_true[gm])), 4)}
        disease_fairness[c] = sub

    fairness = compute_subgroup_fairness(y_true, y_pred, probs_np, tones)
    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "roc_auc_ovr": round(roc_auc, 4),
        "ece": ece,
        "confusion_matrix": cm,
        "per_class_metrics": per_class_metrics,
        "disease_fairness": disease_fairness,
        "fairness": fairness,
    }


def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    probs_list, y_list, tone_list = [], [], []
    with torch.no_grad():
        for imgs, labels, tones in loader:
            logits = model(imgs.to(device))
            probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
            y_list.extend(labels.tolist())
            tone_list.extend(list(tones))
    return np.vstack(probs_list), np.array(y_list), tone_list


def measure_latency_ms(model: nn.Module, device: torch.device, img_size: int = 128) -> float:
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        _ = model(dummy)
        t0 = time.perf_counter()
        for _ in range(5):
            _ = model(dummy)
        return round(((time.perf_counter() - t0) / 5) * 1000, 2)


def train_one(
    arch: str,
    stage: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    seed: int,
    img_size: int,
    init_ckpt: Path | None = None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    set_seed(seed)
    model = build_model(arch, num_classes=len(CLASSES), pretrained=False).to(device)
    if init_ckpt and init_ckpt.exists():
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05 if stage == "finetuned" else 0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    t0 = time.perf_counter()
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels, _ in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
        scheduler.step()
        val_probs, val_y, _ = predict_loader(model, val_loader, device)
        val_f1 = float(f1_score(val_y, np.argmax(val_probs, axis=1), average="macro", zero_division=0))
        history.append({"epoch": ep, "train_loss": round(total_loss / len(train_loader.dataset), 4), "val_macro_f1": round(val_f1, 4)})
    train_sec = round(time.perf_counter() - t0, 2)

    val_probs, val_y, val_tones = predict_loader(model, val_loader, device)
    test_probs, test_y, test_tones = predict_loader(model, test_loader, device)
    val_metrics = evaluate_probs(val_probs, val_y, val_tones)
    test_metrics = evaluate_probs(test_probs, test_y, test_tones)
    latency_ms = measure_latency_ms(model, device, img_size=img_size)

    ckpt_dir = Path("ml/artifacts") / stage
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{arch}.pt"
    torch.save({"model_state_dict": model.state_dict(), "architecture": arch, "classes": CLASSES, "stage": stage}, ckpt_path)
    size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

    record = {
        "architecture": arch,
        "stage": stage,
        "dataset": "demo_synthetic_v1",
        "is_synthetic": True,
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "train_seconds": train_sec,
        "inference_latency_ms": latency_ms,
        "model_size_mb": size_mb,
        "val_macro_f1": val_metrics["macro_f1"],
        "test_samples": len(test_y),
        "checkpoint_path": str(ckpt_path),
        "history": history,
        **test_metrics,
    }
    del model
    gc.collect()
    return record, val_probs, test_probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-epochs", type=int, default=2)
    parser.add_argument("--finetune-epochs", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = generate_synthetic_demo_dataset(seed=args.seed)
    df = pd.read_csv(data_dir / "metadata.csv")

    Path("data").mkdir(parents=True, exist_ok=True)
    df[["image_id", "patient_id", "label", "skin_tone", "split"]].to_csv("data/split_manifest.csv", index=False)
    stats = {
        "dataset": "demo_synthetic_v1",
        "is_synthetic": True,
        "total_samples": len(df),
        "splits": df["split"].value_counts().to_dict(),
        "classes": df["label"].value_counts().to_dict(),
        "skin_tones": df["skin_tone"].value_counts().to_dict(),
    }
    Path("data/dataset_statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_ft_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_base = DataLoader(SkinDataset(df[df["split"] == "train"], eval_tf), batch_size=args.batch_size, shuffle=True)
    train_ft = DataLoader(SkinDataset(df[df["split"] == "train"], train_ft_tf), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SkinDataset(df[df["split"] == "val"], eval_tf), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(SkinDataset(df[df["split"] == "test"], eval_tf), batch_size=args.batch_size, shuffle=False)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("dermafair-10-model-benchmark")

    baselines, finetuned = [], []
    ft_val_probs, ft_test_probs = {}, {}

    for arch in TEN_MODEL_ARCHITECTURES:
        print(f"[BASELINE] {arch}")
        with mlflow.start_run(run_name=f"base-{arch}"):
            b_rec, _, _ = train_one(
                arch, "baselines", train_base, val_loader, test_loader, device,
                epochs=args.baseline_epochs, lr=1e-3, seed=args.seed, img_size=args.img_size,
            )
            mlflow.log_params({"architecture": arch, "stage": "baseline", "epochs": args.baseline_epochs})
            mlflow.log_metrics({"val_macro_f1": b_rec["val_macro_f1"], "test_macro_f1": b_rec["macro_f1"], "test_acc": b_rec["accuracy"]})
            baselines.append(b_rec)

        print(f"[FINETUNE] {arch}")
        with mlflow.start_run(run_name=f"ft-{arch}"):
            f_rec, vp, tp = train_one(
                arch, "finetuned", train_ft, val_loader, test_loader, device,
                epochs=args.finetune_epochs, lr=3e-4, seed=args.seed, img_size=args.img_size,
                init_ckpt=Path(b_rec["checkpoint_path"]),
            )
            mlflow.log_params({"architecture": arch, "stage": "finetuned", "epochs": args.finetune_epochs})
            mlflow.log_metrics({"val_macro_f1": f_rec["val_macro_f1"], "test_macro_f1": f_rec["macro_f1"], "test_acc": f_rec["accuracy"]})
            finetuned.append(f_rec)
            ft_val_probs[arch] = vp
            ft_test_probs[arch] = tp

    # Top-3 validation models -> Soft-Voting Ensemble
    ranked = sorted(finetuned, key=lambda r: (r["val_macro_f1"], -r["model_size_mb"]), reverse=True)
    top3 = [r["architecture"] for r in ranked[:3]]
    test_y = df[df["split"] == "test"]["label_idx"].to_numpy()
    test_tones = df[df["split"] == "test"]["skin_tone"].tolist()

    ens_test_probs = np.mean([ft_test_probs[a] for a in top3], axis=0)
    ens_metrics = evaluate_probs(ens_test_probs, test_y, test_tones)
    ens_record = {
        "architecture": "soft_voting_ensemble_top3",
        "stage": "ensemble",
        "teachers": top3,
        "dataset": "demo_synthetic_v1",
        "is_synthetic": True,
        "test_samples": len(test_y),
        **ens_metrics,
    }

    # Knowledge Distillation: distill top-3 teachers into compact mobilenet_v3_small
    print("[DISTILL] Training distilled_mobilenet_v3_small from", top3)
    teachers = []
    for a in top3:
        m = build_model(a, num_classes=len(CLASSES), pretrained=False).to(device)
        m.load_state_dict(torch.load(f"ml/artifacts/finetuned/{a}.pt", map_location=device, weights_only=True)["model_state_dict"])
        m.eval()
        teachers.append(m)

    set_seed(args.seed)
    student = build_model("mobilenet_v3_small", num_classes=len(CLASSES), pretrained=False).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=8e-4, weight_decay=1e-4)
    T = 2.0
    alpha = 0.5
    for _ in range(args.finetune_epochs):
        student.train()
        for imgs, labels, _ in train_ft:
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.no_grad():
                t_logits = torch.mean(torch.stack([t(imgs) for t in teachers]), dim=0)
                t_probs = F.softmax(t_logits / T, dim=1)
            s_logits = student(imgs)
            loss_ce = F.cross_entropy(s_logits, labels)
            loss_kd = F.kl_div(F.log_softmax(s_logits / T, dim=1), t_probs, reduction="batchmean") * (T * T)
            loss = (1 - alpha) * loss_ce + alpha * loss_kd
            opt.zero_grad()
            loss.backward()
            opt.step()

    kd_probs, kd_y, kd_tones = predict_loader(student, test_loader, device)
    kd_metrics = evaluate_probs(kd_probs, kd_y, kd_tones)
    kd_ckpt = Path("ml/artifacts/distilled_mobilenet_v3_small.pt")
    torch.save({"model_state_dict": student.state_dict(), "architecture": "mobilenet_v3_small", "classes": CLASSES, "stage": "distilled"}, kd_ckpt)
    kd_record = {
        "architecture": "distilled_mobilenet_v3_small",
        "stage": "distilled",
        "teachers": top3,
        "dataset": "demo_synthetic_v1",
        "is_synthetic": True,
        "model_size_mb": round(kd_ckpt.stat().st_size / (1024 * 1024), 2),
        "inference_latency_ms": measure_latency_ms(student, device, img_size=args.img_size),
        "test_samples": len(kd_y),
        "checkpoint_path": str(kd_ckpt),
        **kd_metrics,
    }
    del teachers, student
    gc.collect()

    # Select Master Model (best validation fine-tuned individual model for clean single-file deployment)
    best = ranked[0]
    master_dir = Path("models/master_model")
    master_dir.mkdir(parents=True, exist_ok=True)
    src_ckpt = Path(best["checkpoint_path"])
    dst_ckpt = master_dir / "model_weights.pt"
    dst_ckpt.write_bytes(src_ckpt.read_bytes())

    master_config = {
        "master_model_name": "dermafair_master_v1",
        "selected_architecture": best["architecture"],
        "stage": best["stage"],
        "dataset": best["dataset"],
        "is_synthetic": True,
        "img_size": args.img_size,
        "top3_teachers": top3,
        "selection_metric": "val_macro_f1 (tie-break: smallest model_size_mb)",
        "val_macro_f1": best["val_macro_f1"],
        "test_macro_f1": best["macro_f1"],
        "test_accuracy": best["accuracy"],
        "test_balanced_accuracy": best["balanced_accuracy"],
        "test_ece": best["ece"],
        "model_size_mb": best["model_size_mb"],
        "inference_latency_ms": best["inference_latency_ms"],
    }
    (master_dir / "model_config.json").write_text(json.dumps(master_config, indent=2), encoding="utf-8")
    (master_dir / "label_map.json").write_text(json.dumps({i: c for i, c in enumerate(CLASSES)}, indent=2), encoding="utf-8")

    # Save top summary (used by FastAPI backend & React frontend)
    all_summary = {
        "classes": CLASSES,
        "dataset": "demo_synthetic_v1",
        "is_synthetic": True,
        "device": str(device),
        "master_model": master_config,
        "ensemble": ens_record,
        "distilled": kd_record,
        "baselines": baselines,
        "finetuned": finetuned,
        "models": finetuned,
    }
    Path("ml/artifacts/evaluation_summary.json").write_text(json.dumps(all_summary, indent=2), encoding="utf-8")
    Path("ml/artifacts/ten_model_results.json").write_text(json.dumps(all_summary, indent=2), encoding="utf-8")
    print(f"DONE! Master Model selected: {best['architecture']} (val_macro_f1={best['val_macro_f1']}, test_macro_f1={best['macro_f1']})")


if __name__ == "__main__":
    main()
