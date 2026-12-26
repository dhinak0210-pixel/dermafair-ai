"""Download real public CC-0/CC-BY-NC images from ISIC Archive API v2 and train on CPU.

Uses 256x256 public thumbnails and clinical metadata from https://api.isic-archive.com/api/v2/images/
without bypassing any access restrictions. Clearly labels dataset provenance and limitations.
"""

import argparse
import json
import random
import time
import urllib.request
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

from ml.fairness.metrics import compute_subgroup_fairness, expected_calibration_error
from ml.models.architectures import build_model

ISIC_CLASSES = ["Benign", "Malignant"]


class ISICDataset(Dataset):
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


def fetch_isic_public_subset(max_per_class: int = 45, out_dir: Path = Path("datasets/processed/isic_public")) -> pd.DataFrame:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    counts = {c: 0 for c in ISIC_CLASSES}
    records = []
    next_url: str | None = "https://api.isic-archive.com/api/v2/images/?limit=100"
    pages = 0

    while next_url and any(v < max_per_class for v in counts.values()) and pages < 6:
        pages += 1
        if not next_url.startswith(("https://", "http://")):
            raise ValueError(f"Unsupported URL scheme: {next_url}")
        req = urllib.request.Request(next_url, headers={"User-Agent": "DermaFair-AI-Research/0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:  # nosec B310
            payload = json.loads(resp.read().decode("utf-8"))
        next_url = payload.get("next")

        for item in payload.get("results", []):
            lic = item.get("copyright_license", "")
            if lic not in {"CC-0", "CC-BY", "CC-BY-NC"}:
                continue
            clinical = item.get("metadata", {}).get("clinical", {})
            diag1 = clinical.get("diagnosis_1")
            if diag1 not in counts or counts[diag1] >= max_per_class:
                continue
            thumb_url = item.get("files", {}).get("thumbnail_256", {}).get("url")
            if not isinstance(thumb_url, str) or not thumb_url.startswith(("https://", "http://")):
                continue

            isic_id = item["isic_id"]
            local_img = img_dir / f"{isic_id}.jpg"
            if not local_img.exists():
                for attempt in range(3):
                    try:
                        req_img = urllib.request.Request(thumb_url, headers={"User-Agent": "DermaFair-AI-Research/0.1"})
                        with urllib.request.urlopen(req_img, timeout=15) as r_img:  # nosec B310
                            local_img.write_bytes(r_img.read())
                        break
                    except Exception:
                        if attempt == 2:
                            local_img = None
                        else:
                            time.sleep(1)
                if local_img is None:
                    continue

            lesion_id = clinical.get("lesion_id") or isic_id
            fst = clinical.get("fitzpatrick_skin_type") or "UNANNOTATED"
            records.append(
                {
                    "image_id": isic_id,
                    "patient_id": lesion_id,
                    "image_path": str(local_img),
                    "label": diag1,
                    "label_idx": ISIC_CLASSES.index(diag1),
                    "diagnosis_3": clinical.get("diagnosis_3", "Unknown"),
                    "skin_tone": fst,
                    "license": lic,
                    "is_synthetic": False,
                }
            )
            counts[diag1] += 1

    df = pd.DataFrame(records)
    rng = random.Random(42)
    lesions = sorted(df["patient_id"].unique())
    rng.shuffle(lesions)
    n_tr = int(0.70 * len(lesions))
    n_va = int(0.15 * len(lesions))
    tr_set = set(lesions[:n_tr])
    va_set = set(lesions[n_tr : n_tr + n_va])

    df["split"] = df["patient_id"].apply(lambda p: "train" if p in tr_set else ("val" if p in va_set else "test"))
    df.to_csv(out_dir / "metadata.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-class", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    meta_path = Path("datasets/processed/isic_public/metadata.csv")
    if args.skip_download and meta_path.exists():
        df = pd.read_csv(meta_path)
    else:
        df = fetch_isic_public_subset(max_per_class=args.max_per_class)
    print(f"Downloaded/loaded {len(df)} real ISIC images. Splits:", df["split"].value_counts().to_dict())

    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_df = df[df["split"] == "train"]
    tr_loader = DataLoader(ISICDataset(train_df, train_tf), batch_size=16, shuffle=True)
    te_loader = DataLoader(ISICDataset(df[df["split"] == "test"], eval_tf), batch_size=16, shuffle=False)

    # Inverse-frequency class weights for balanced training
    cls_counts = train_df["label_idx"].value_counts().to_dict()
    total_tr = len(train_df)
    weights = torch.tensor([total_tr / (len(ISIC_CLASSES) * max(1, cls_counts.get(i, 1))) for i in range(len(ISIC_CLASSES))], dtype=torch.float32)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("dermafair-isic-public-cpu")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ISIC public models on {device}")

    results = []
    for arch in ["mobilenet_v3_small", "resnet18", "densenet121"]:
        torch.manual_seed(42)
        model = build_model(arch, num_classes=len(ISIC_CLASSES), pretrained=args.pretrained).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4 if args.pretrained else 5e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
        crit = nn.CrossEntropyLoss(weight=weights.to(device))

        t0 = time.perf_counter()
        for _ in range(args.epochs):
            model.train()
            for imgs, labels, _ in tr_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                opt.zero_grad()
                loss = crit(model(imgs), labels)
                loss.backward()
                opt.step()
            scheduler.step()
        train_sec = round(time.perf_counter() - t0, 2)

        model.eval()
        probs_list, y_true, tones = [], [], []
        with torch.no_grad():
            for imgs, labels, tn in te_loader:
                probs_list.append(torch.softmax(model(imgs.to(device)), dim=1).cpu().numpy())
                y_true.extend(labels.tolist())
                tones.extend(list(tn))

        probs_np = np.vstack(probs_list)
        y_true_np = np.array(y_true)
        y_pred_np = np.argmax(probs_np, axis=1)

        acc = round(float(accuracy_score(y_true_np, y_pred_np)), 4)
        bal_acc = round(float(balanced_accuracy_score(y_true_np, y_pred_np)), 4)
        macro_f1 = round(float(f1_score(y_true_np, y_pred_np, average="macro", zero_division=0)), 4)
        ece = expected_calibration_error(probs_np, y_true_np)
        try:
            roc_auc = round(float(roc_auc_score(y_true_np, probs_np[:, 1])), 4)
        except ValueError:
            roc_auc = 0.0

        rep = classification_report(y_true_np, y_pred_np, target_names=ISIC_CLASSES, output_dict=True, zero_division=0)
        per_class = [
            {
                "disease": c,
                "precision": round(float(rep[c]["precision"]), 4),
                "recall": round(float(rep[c]["recall"]), 4),
                "f1_score": round(float(rep[c]["f1-score"]), 4),
                "support": int(rep[c]["support"]),
                "predicted_count": int(np.sum(y_pred_np == i)),
            }
            for i, c in enumerate(ISIC_CLASSES)
        ]

        ckpt_dir = Path("ml/artifacts/isic_public")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{arch}.pt"
        torch.save({"model_state_dict": model.state_dict(), "architecture": arch, "classes": ISIC_CLASSES}, ckpt_path)

        with mlflow.start_run(run_name=f"isic-public-{arch}"):
            mlflow.log_params({"architecture": arch, "dataset": "isic_public_v2", "epochs": args.epochs, "samples": len(df)})
            mlflow.log_metrics({"test_acc": acc, "test_macro_f1": macro_f1, "test_roc_auc": roc_auc, "test_ece": ece})

        results.append({
            "architecture": arch,
            "dataset": "isic_public_v2 (real CC-0/CC-BY-NC)",
            "is_synthetic": False,
            "train_seconds": train_sec,
            "test_samples": len(y_true_np),
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "roc_auc": roc_auc,
            "ece": ece,
            "confusion_matrix": confusion_matrix(y_true_np, y_pred_np).tolist(),
            "per_class_metrics": per_class,
            "fairness": compute_subgroup_fairness(y_true_np, y_pred_np, probs_np, tones),
            "checkpoint_path": str(ckpt_path),
        })

    out_json = Path("ml/artifacts/isic_public_evaluation.json")
    out_json.write_text(json.dumps({"classes": ISIC_CLASSES, "total_samples": len(df), "models": results}, indent=2), encoding="utf-8")
    print(f"Saved real ISIC public evaluation to {out_json}")


if __name__ == "__main__":
    main()
