"""Reproducible CPU-friendly training & evaluation pipeline on the synthetic demo dataset."""

import json
import random
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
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
from ml.models.architectures import build_model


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


def train_and_evaluate(
    arch: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int = 4,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    device = torch.device("cpu")
    model = build_model(arch, num_classes=len(CLASSES), pretrained=False).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels, _ in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
        train_loss = total_loss / max(1, len(train_loader.dataset))

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for imgs, labels, _ in val_loader:
                out = model(imgs.to(device))
                val_preds.extend(torch.argmax(out, dim=1).cpu().tolist())
                val_true.extend(labels.tolist())
        val_acc = float(accuracy_score(val_true, val_preds)) if val_true else 0.0
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_accuracy": round(val_acc, 4)})

    # Test evaluation
    model.eval()
    all_probs, all_preds, all_true, all_tones = [], [], [], []
    with torch.no_grad():
        for imgs, labels, tones in test_loader:
            logits = model(imgs.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_preds.extend(np.argmax(probs, axis=1).tolist())
            all_true.extend(labels.tolist())
            all_tones.extend(list(tones))

    probs_np = np.vstack(all_probs)
    y_true = np.array(all_true)
    y_pred = np.array(all_preds)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    ece = expected_calibration_error(probs_np, y_true)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist()
    try:
        roc_auc = float(roc_auc_score(y_true, probs_np, multi_class="ovr"))
    except ValueError:
        roc_auc = 0.0

    fairness = compute_subgroup_fairness(y_true, y_pred, probs_np, all_tones)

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
            "disease": cls_name,
            "precision": round(float(report[cls_name]["precision"]), 4),
            "recall": round(float(report[cls_name]["recall"]), 4),
            "f1_score": round(float(report[cls_name]["f1-score"]), 4),
            "support": int(report[cls_name]["support"]),
            "predicted_count": int(np.sum(y_pred == idx)),
        }
        for idx, cls_name in enumerate(CLASSES)
    ]

    disease_fairness = {}
    for idx, cls_name in enumerate(CLASSES):
        cls_mask = y_true == idx
        if not np.any(cls_mask):
            continue
        cls_subgroups = {}
        for grp in sorted(set(all_tones)):
            grp_mask = cls_mask & np.array([t == grp for t in all_tones])
            cnt = int(np.sum(grp_mask))
            if cnt == 0:
                continue
            cls_acc = float(np.mean(y_pred[grp_mask] == y_true[grp_mask]))
            cls_subgroups[grp] = {"sample_count": cnt, "recall": round(cls_acc, 4)}
        disease_fairness[cls_name] = cls_subgroups

    artifacts_dir = Path("ml/artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = artifacts_dir / f"{arch}.pt"
    torch.save({"model_state_dict": model.state_dict(), "architecture": arch, "classes": CLASSES}, ckpt_path)

    return {
        "architecture": arch,
        "dataset": "demo_synthetic_v1",
        "is_synthetic": True,
        "test_samples": len(y_true),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(f1, 4),
        "roc_auc_ovr": round(roc_auc, 4),
        "ece": ece,
        "confusion_matrix": cm,
        "per_class_metrics": per_class_metrics,
        "disease_fairness": disease_fairness,
        "history": history,
        "fairness": fairness,
        "checkpoint_path": str(ckpt_path),
    }


def main() -> None:
    data_dir = generate_synthetic_demo_dataset()
    df = pd.read_csv(data_dir / "metadata.csv")

    tf = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_loader = DataLoader(SkinDataset(df[df["split"] == "train"], tf), batch_size=16, shuffle=True)
    val_loader = DataLoader(SkinDataset(df[df["split"] == "val"], tf), batch_size=16, shuffle=False)
    test_loader = DataLoader(SkinDataset(df[df["split"] == "test"], tf), batch_size=16, shuffle=False)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("dermafair-skin-classification")

    results = []
    for arch in ["mobilenet_v3_small", "resnet18"]:
        with mlflow.start_run(run_name=f"demo-{arch}"):
            res = train_and_evaluate(arch, train_loader, val_loader, test_loader, epochs=4, seed=42)
            mlflow.log_params({"architecture": arch, "epochs": 4, "seed": 42, "dataset": "demo_synthetic_v1"})
            mlflow.log_metrics(
                {
                    "test_accuracy": res["accuracy"],
                    "test_balanced_accuracy": res["balanced_accuracy"],
                    "test_macro_f1": res["macro_f1"],
                    "test_roc_auc_ovr": res["roc_auc_ovr"],
                    "test_ece": res["ece"],
                }
            )
            results.append(res)

    summary_path = Path("ml/artifacts/evaluation_summary.json")
    summary_path.write_text(json.dumps({"models": results, "classes": CLASSES}, indent=2))
    print(f"Saved evaluation summary to {summary_path}")


if __name__ == "__main__":
    main()
