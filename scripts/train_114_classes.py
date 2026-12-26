"""Train a 114-class skin disease classifier on Fitzpatrick17k with Open-Set OOD threshold calibration.

Designed for GPU runtimes (e.g., Google Colab T4 or Kaggle GPU).
Respects Fitzpatrick17k CC-BY-NC-4.0 license and never fabricates missing labels.
"""

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.fairness.metrics import expected_calibration_error
from ml.models.architectures import build_model

FITZ17K_CSV_URL = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"


class FitzpatrickDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["local_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label_idx"])


def _download_one(args: tuple[str, str, Path]) -> str | None:
    md5, url, img_dir = args
    if not isinstance(url, str) or not url.startswith(("https://", "http://")):
        return None
    out = img_dir / f"{md5}.jpg"
    if out.exists() and out.stat().st_size > 1000:
        return str(out)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DermaFair-AI-Research/0.1"})
        with urllib.request.urlopen(req, timeout=10) as resp:  # nosec B310
            data = resp.read()
        out.write_bytes(data)
        with Image.open(out) as im:
            im.verify()
        return str(out)
    except Exception:
        if out.exists():
            out.unlink()
        return None


def prepare_fitzpatrick17k(
    data_dir: Path,
    max_samples: int | None = None,
    local_images_dir: Path | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "fitzpatrick17k.csv"
    if not csv_path.exists():
        if not FITZ17K_CSV_URL.startswith(("https://", "http://")):
            raise ValueError(f"Unsupported URL scheme: {FITZ17K_CSV_URL}")
        urllib.request.urlretrieve(FITZ17K_CSV_URL, csv_path)  # nosec B310

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["md5hash", "label"]).drop_duplicates(subset=["md5hash"])
    if max_samples:
        df = df.head(max_samples).copy()

    if local_images_dir and local_images_dir.exists():
        paths = []
        for _, r in df.iterrows():
            md5 = str(r["md5hash"])
            cand = next((p for p in [local_images_dir / f"{md5}.jpg", local_images_dir / f"{md5}.png"] if p.exists()), None)
            paths.append(str(cand) if cand else None)
    else:
        img_dir = data_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        tasks = [(str(r["md5hash"]), str(r.get("url", "")), img_dir) for _, r in df.iterrows()]
        with ThreadPoolExecutor(max_workers=16) as pool:
            paths = list(pool.map(_download_one, tasks))

    df["local_path"] = paths
    df = df.dropna(subset=["local_path"]).reset_index(drop=True)

    # Keep classes with >= 2 samples so stratified train/test split is valid
    counts = df["label"].value_counts()
    valid_labels = counts[counts >= 2].index
    df = df[df["label"].isin(valid_labels)].reset_index(drop=True)

    classes = sorted(df["label"].unique().tolist())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    df["label_idx"] = df["label"].map(cls_to_idx)
    return df, classes


def prepare_scin_multiclass(data_dir: Path, min_samples: int = 2, max_samples: int | None = None) -> tuple[pd.DataFrame, list[str]]:
    from scripts.train_scin_fairness_gpu import SCIN_BASE, _download_one, _parse_top_label

    data_dir.mkdir(parents=True, exist_ok=True)
    cases_p = data_dir / "scin_cases.csv"
    labels_p = data_dir / "scin_labels.csv"
    for name, p in [("dataset/scin_cases.csv", cases_p), ("dataset/scin_labels.csv", labels_p)]:
        if not p.exists():
            scin_url = f"{SCIN_BASE}/{name}"
            if not scin_url.startswith(("https://", "http://")):
                raise ValueError(f"Unsupported URL scheme: {scin_url}")
            urllib.request.urlretrieve(scin_url, p)  # nosec B310

    df = pd.read_csv(cases_p).merge(pd.read_csv(labels_p), on="case_id", how="inner")
    df["label"] = df["dermatologist_skin_condition_on_label_name"].apply(_parse_top_label)
    df = df.dropna(subset=["label", "image_1_path"]).copy()
    df = df[~df["label"].isin(["[]", "{}", "None", ""])].copy()
    if max_samples:
        df = df.head(max_samples).copy()

    counts = df["label"].value_counts()
    df = df[df["label"].isin(counts[counts >= min_samples].index)].reset_index(drop=True)

    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        df["local_path"] = list(pool.map(_download_one, [(str(p), img_dir) for p in df["image_1_path"]]))

    df = df.dropna(subset=["local_path"]).reset_index(drop=True)
    counts = df["label"].value_counts()
    df = df[df["label"].isin(counts[counts >= 2].index)].reset_index(drop=True)

    classes = sorted(df["label"].unique().tolist())
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(classes)})
    return df, classes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="scin", choices=["scin", "fitzpatrick17k"])
    parser.add_argument("--arch", type=str, default="densenet121")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--local-images-dir", type=str, default=None, help="Path to pre-downloaded mirror images (<md5>.jpg)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 100+ class ({args.dataset}) training on {device}")

    if args.dataset == "fitzpatrick17k" or args.local_images_dir:
        local_dir = Path(args.local_images_dir) if args.local_images_dir else None
        df, classes = prepare_fitzpatrick17k(Path("datasets/raw/fitzpatrick17k"), max_samples=args.max_samples, local_images_dir=local_dir)
    else:
        df, classes = prepare_scin_multiclass(Path("datasets/raw/scin"), min_samples=2, max_samples=args.max_samples)
    print(f"Verified {len(df)} readable images across {len(classes)} skin disease classes.")

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(splitter.split(df, df["label_idx"]))
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    test_df = df.iloc[te_idx].reset_index(drop=True)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    tr_loader = DataLoader(FitzpatrickDataset(train_df, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=2)
    te_loader = DataLoader(FitzpatrickDataset(test_df, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Sqrt-inverse class weights for long-tail 100+ class balance
    cls_counts = train_df["label_idx"].value_counts().to_dict()
    max_c = max(cls_counts.values())
    weights = torch.tensor([(max_c / max(1, cls_counts.get(i, 1))) ** 0.5 for i in range(len(classes))], dtype=torch.float32, device=device)

    model = build_model(args.arch, num_classes=len(classes), pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in tr_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = crit(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item()) * len(labels)
        scheduler.step()
        print(f"Epoch {ep}/{args.epochs} | loss={total_loss / len(train_df):.4f}")

    model.eval()
    all_probs, all_preds, all_labels, energies = [], [], [], []
    top5_correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in te_loader:
            logits = model(imgs.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            top5 = torch.topk(logits, k=min(5, len(classes)), dim=1).indices.cpu()
            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            top5_correct += int(sum(int(labels[i]) in top5[i].tolist() for i in range(len(labels))))
            total += len(labels)
            energies.extend((-torch.logsumexp(logits, dim=1)).cpu().tolist())

    probs_np = np.vstack(all_probs)
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    acc = round(float(np.mean(y_true == y_pred)), 4)
    top5_acc = round(top5_correct / max(1, total), 4)
    bal_acc = round(float(balanced_accuracy_score(y_true, y_pred)), 4)
    macro_f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    ece = expected_calibration_error(probs_np, y_true)
    ood_thresh = round(float(np.percentile(energies, 95)), 4)

    master_dir = Path("models/master_model")
    master_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": args.arch,
            "master_model_name": "dermafair_master_114_v1",
            "classes": classes,
            "img_size": args.img_size,
            "ood_energy_threshold": ood_thresh,
        },
        master_dir / "model_weights.pt",
    )
    (master_dir / "label_map.json").write_text(json.dumps({i: c for i, c in enumerate(classes)}, indent=2), encoding="utf-8")
    (master_dir / "model_config.json").write_text(
        json.dumps(
            {
                "master_model_name": "dermafair_master_114_v1",
                "selected_architecture": args.arch,
                "is_ensemble": False,
                "num_classes": len(classes),
                "dataset": args.dataset,
                "img_size": args.img_size,
                "test_accuracy": acc,
                "test_top5_accuracy": top5_acc,
                "test_balanced_accuracy": bal_acc,
                "test_macro_f1": macro_f1,
                "test_ece": ece,
                "ood_energy_threshold_p95": ood_thresh,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {len(classes)}-class Master Model | test_acc={acc} | top5_acc={top5_acc} | ood_energy_threshold={ood_thresh}")


if __name__ == "__main__":
    main()
