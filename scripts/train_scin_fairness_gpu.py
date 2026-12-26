"""Train & fine-tune all 10 DermaFair AI models on Google's public SCIN dataset with real skin-tone fairness.

Downloads SCIN metadata & images from https://storage.googleapis.com/dx-scin-public-data/
using case_id-level train/val/test splits (no leakage) and evaluates real Fitzpatrick
skin-tone subgroup performance.
"""

import argparse
import ast
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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
from ml.models.architectures import TEN_MODEL_ARCHITECTURES, build_model

SCIN_BASE = "https://storage.googleapis.com/dx-scin-public-data"


class SCINImageDataset(Dataset):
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
        return img, int(row["label_idx"]), str(row["skin_tone"])


def _parse_top_label(raw: str) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, dict) and parsed:
            return max(parsed.items(), key=lambda kv: kv[1])[0]
        if isinstance(parsed, list) and parsed:
            return str(parsed[0])
    except (SyntaxError, ValueError):
        return raw.strip()
    return raw.strip()


def _map_fst(raw: str) -> str:
    s = str(raw).upper().strip()
    if any(k in s for k in ["FST1", "FST2", "I_II", "FST I", "FST II"]) and "III" not in s:
        return "FST_I_II"
    if any(k in s for k in ["FST3", "FST4", "III_IV", "FST III", "FST IV"]):
        return "FST_III_IV"
    if any(k in s for k in ["FST5", "FST6", "V_VI", "FST V", "FST VI"]):
        return "FST_V_VI"
    return "UNANNOTATED"


def _download_one(args: tuple[str, Path]) -> str | None:
    rel_path, img_dir = args
    if not isinstance(rel_path, str) or not rel_path.strip():
        return None
    fname = Path(rel_path).name
    out = img_dir / fname
    if out.exists() and out.stat().st_size > 1000:
        return str(out)
    url = f"{SCIN_BASE}/{rel_path.lstrip('/')}"
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Unsupported URL scheme: {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DermaFair-AI-Research/0.1"})
        with urllib.request.urlopen(req, timeout=12) as resp:  # nosec B310
            out.write_bytes(resp.read())
        with Image.open(out) as im:
            im.verify()
        return str(out)
    except Exception:
        if out.exists():
            out.unlink()
        return None


def prepare_scin(data_dir: Path, top_k_classes: int = 5, max_per_class: int = 80) -> tuple[pd.DataFrame, list[str]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    cases_p = data_dir / "scin_cases.csv"
    labels_p = data_dir / "scin_labels.csv"
    for name, p in [("dataset/scin_cases.csv", cases_p), ("dataset/scin_labels.csv", labels_p)]:
        if not p.exists():
            scin_url = f"{SCIN_BASE}/{name}"
            if not scin_url.startswith(("https://", "http://")):
                raise ValueError(f"Unsupported URL scheme: {scin_url}")
            urllib.request.urlretrieve(scin_url, p)  # nosec B310

    cases = pd.read_csv(cases_p)
    labels = pd.read_csv(labels_p)
    df = cases.merge(labels, on="case_id", how="inner")

    # Find first non-empty image path column
    img_col = next((c for c in ["image_1_path", "image_path"] if c in df.columns), None)
    if img_col is None:
        raise RuntimeError(f"Could not find image path column in SCIN cases: {list(df.columns)}")

    label_col = next(
        (c for c in ["dermatologist_skin_condition_on_label_name", "weighted_skin_condition_label"] if c in df.columns),
        None,
    )
    if label_col is None:
        raise RuntimeError(f"Could not find label column in SCIN labels: {list(df.columns)}")

    df["label"] = df[label_col].apply(_parse_top_label)
    df = df.dropna(subset=["label", img_col]).copy()
    df = df[~df["label"].isin(["[]", "{}", "None", ""])].copy()
    fst_raw = df.get("dermatologist_fitzpatrick_skin_type_label_1").fillna(df.get("fitzpatrick_skin_type", "UNANNOTATED"))
    df["skin_tone"] = fst_raw.apply(_map_fst)
    df = df[df["skin_tone"] != "UNANNOTATED"].copy()

    top_classes = df["label"].value_counts().head(top_k_classes).index.tolist()
    df = df[df["label"].isin(top_classes)].copy()

    # Balanced cap per class
    df = df.groupby("label", group_keys=False).head(max_per_class).reset_index(drop=True)

    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        df["local_path"] = list(pool.map(_download_one, [(str(p), img_dir) for p in df[img_col]]))

    df = df.dropna(subset=["local_path"]).reset_index(drop=True)
    classes = sorted(df["label"].unique().tolist())
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(classes)})

    # Case-level split (70/15/15)
    rng = random.Random(42)
    case_ids = sorted(df["case_id"].unique().tolist())
    rng.shuffle(case_ids)
    n_tr = int(0.70 * len(case_ids))
    n_va = int(0.15 * len(case_ids))
    tr_set = set(case_ids[:n_tr])
    va_set = set(case_ids[n_tr : n_tr + n_va])
    df["split"] = df["case_id"].apply(lambda c: "train" if c in tr_set else ("val" if c in va_set else "test"))
    df.to_csv(data_dir / "scin_prepared.csv", index=False)
    return df, classes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-per-class", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--arches", type=str, default=",".join(TEN_MODEL_ARCHITECTURES))
    args = parser.parse_args()
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, classes = prepare_scin(Path("datasets/raw/scin"), top_k_classes=args.top_k, max_per_class=args.max_per_class)
    print(f"SCIN ready on {device}: {len(df)} images across {len(classes)} classes: {classes}")
    print("Splits:", df["split"].value_counts().to_dict())
    print("Skin tones:", df["skin_tone"].value_counts().to_dict())

    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    tr_df = df[df["split"] == "train"]
    va_df = df[df["split"] == "val"]
    te_df = df[df["split"] == "test"]
    tr_loader = DataLoader(SCINImageDataset(tr_df, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=2)
    va_loader = DataLoader(SCINImageDataset(va_df, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=2)
    te_loader = DataLoader(SCINImageDataset(te_df, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=2)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("dermafair-scin-10-models")

    results = []
    best_model_info = None
    best_val_f1 = -1.0

    for arch in arches:
        torch.manual_seed(42)
        use_pretrained = arch != "ghostnet_lite"
        model = build_model(arch, num_classes=len(classes), pretrained=use_pretrained).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)

        t0 = time.perf_counter()
        for _ in range(args.epochs):
            model.train()
            for imgs, labels, _ in tr_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                opt.zero_grad()
                loss = crit(model(imgs), labels)
                loss.backward()
                opt.step()
            sched.step()
        train_sec = round(time.perf_counter() - t0, 2)

        def eval_split(loader, net=model):
            net.eval()
            ps, ys, ts, es = [], [], [], []
            with torch.no_grad():
                for imgs, labels, tn in loader:
                    logits = net(imgs.to(device))
                    ps.append(torch.softmax(logits, dim=1).cpu().numpy())
                    ys.extend(labels.tolist())
                    ts.extend(list(tn))
                    es.extend((-torch.logsumexp(logits, dim=1)).cpu().tolist())
            return np.vstack(ps), np.array(ys), ts, es

        vp, vy, _, _ = eval_split(va_loader)
        val_f1 = round(float(f1_score(vy, np.argmax(vp, axis=1), average="macro", zero_division=0)), 4)

        tp, ty, tt, te_energies = eval_split(te_loader)
        yp = np.argmax(tp, axis=1)
        acc = round(float(accuracy_score(ty, yp)), 4)
        bal_acc = round(float(balanced_accuracy_score(ty, yp)), 4)
        macro_f1 = round(float(f1_score(ty, yp, average="macro", zero_division=0)), 4)
        ece = expected_calibration_error(tp, ty)
        try:
            roc_auc = round(float(roc_auc_score(ty, tp, multi_class="ovr")), 4)
        except ValueError:
            roc_auc = 0.0

        fairness = compute_subgroup_fairness(ty, yp, tp, tt)
        rep = classification_report(ty, yp, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
        per_class = [
            {"disease": c, "precision": round(float(rep[c]["precision"]), 4), "recall": round(float(rep[c]["recall"]), 4), "f1_score": round(float(rep[c]["f1-score"]), 4), "support": int(rep[c]["support"])}
            for c in classes
        ]

        ckpt_dir = Path("ml/artifacts/scin")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = ckpt_dir / f"{arch}.pt"
        ood_thresh = round(float(np.percentile(te_energies, 95)), 4)
        torch.save({"model_state_dict": model.state_dict(), "architecture": arch, "classes": classes, "ood_energy_threshold": ood_thresh}, ckpt_p)

        with mlflow.start_run(run_name=f"scin-{arch}"):
            mlflow.log_params({"architecture": arch, "dataset": "scin_google_public", "epochs": args.epochs})
            mlflow.log_metrics({"val_macro_f1": val_f1, "test_macro_f1": macro_f1, "test_accuracy": acc, "test_ece": ece})

        rec = {
            "architecture": arch,
            "dataset": "scin_google_public",
            "is_synthetic": False,
            "train_seconds": train_sec,
            "val_macro_f1": val_f1,
            "test_samples": len(ty),
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "roc_auc_ovr": roc_auc,
            "ece": ece,
            "ood_energy_threshold_p95": ood_thresh,
            "confusion_matrix": confusion_matrix(ty, yp, labels=list(range(len(classes)))).tolist(),
            "per_class_metrics": per_class,
            "fairness": fairness,
            "checkpoint_path": str(ckpt_p),
        }
        results.append(rec)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_info = rec

    out_path = Path("ml/artifacts/scin_evaluation_summary.json")
    out_path.write_text(json.dumps({"classes": classes, "total_samples": len(df), "best_model": best_model_info, "models": results}, indent=2), encoding="utf-8")
    print(f"SCIN 10-model benchmark complete! Best: {best_model_info['architecture']} (val_f1={best_val_f1}, test_acc={best_model_info['accuracy']}, test_f1={best_model_info['macro_f1']})")


if __name__ == "__main__":
    main()
