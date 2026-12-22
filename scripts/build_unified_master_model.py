"""Combine all 10 fine-tuned models via 10-teacher knowledge distillation into one unified Master Model."""

import json
import shutil
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from ml.data.demo_dataset import CLASSES
from ml.models.architectures import TEN_MODEL_ARCHITECTURES, build_model
from scripts.train_all_models import (
    SkinDataset,
    evaluate_probs,
    measure_latency_ms,
    predict_loader,
    set_seed,
)


def main() -> None:
    set_seed(42)
    device = torch.device("cpu")
    img_size = 128

    df = pd.read_csv("datasets/processed/demo_synthetic/metadata.csv")
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(SkinDataset(df[df["split"] == "train"], train_tf), batch_size=16, shuffle=True)
    val_loader = DataLoader(SkinDataset(df[df["split"] == "val"], eval_tf), batch_size=16, shuffle=False)
    test_loader = DataLoader(SkinDataset(df[df["split"] == "test"], eval_tf), batch_size=16, shuffle=False)

    # Load all 10 fine-tuned models as teachers
    teachers = []
    for arch in TEN_MODEL_ARCHITECTURES:
        ckpt_path = Path(f"ml/artifacts/finetuned/{arch}.pt")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing fine-tuned checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        m = build_model(arch, num_classes=len(CLASSES), pretrained=False).to(device)
        clean_sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("_target.")}
        m.load_state_dict(clean_sd, strict=True)
        m.eval()
        teachers.append(m)

    print(f"Loaded all {len(teachers)} fine-tuned models as teachers.")

    # Distill all 10 teachers into one unified ResNet18-based Master Model
    student_arch = "resnet18"
    student = build_model(student_arch, num_classes=len(CLASSES), pretrained=False).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=5e-4, weight_decay=1e-4)
    epochs = 4
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    T = 2.0
    alpha = 0.5

    t0 = time.perf_counter()
    history = []
    for ep in range(1, epochs + 1):
        student.train()
        total_loss = 0.0
        for imgs, labels, _ in train_loader:
            with torch.no_grad():
                t_logits = torch.mean(torch.stack([t(imgs) for t in teachers]), dim=0)
                t_probs = F.softmax(t_logits / T, dim=1)
            s_logits = student(imgs)
            loss_ce = F.cross_entropy(s_logits, labels, label_smoothing=0.05)
            loss_kd = F.kl_div(F.log_softmax(s_logits / T, dim=1), t_probs, reduction="batchmean") * (T * T)
            loss = (1 - alpha) * loss_ce + alpha * loss_kd
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
        scheduler.step()
        val_probs, val_y, _ = predict_loader(student, val_loader, device)
        val_acc = float(np.mean(np.argmax(val_probs, axis=1) == val_y))
        history.append({"epoch": ep, "train_loss": round(total_loss / len(train_loader.dataset), 4), "val_accuracy": round(val_acc, 4)})
    train_sec = round(time.perf_counter() - t0, 2)

    test_probs, test_y, test_tones = predict_loader(student, test_loader, device)
    metrics = evaluate_probs(test_probs, test_y, test_tones)
    latency_ms = measure_latency_ms(student, device, img_size=img_size)

    master_dir = Path("models/master_model")
    master_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = master_dir / "model_weights.pt"
    torch.save(
        {
            "model_state_dict": student.state_dict(),
            "architecture": student_arch,
            "master_model_name": "dermafair_master_v1",
            "combined_teachers": TEN_MODEL_ARCHITECTURES,
            "classes": CLASSES,
            "stage": "unified_10_model_distilled",
        },
        ckpt_out,
    )
    size_mb = round(ckpt_out.stat().st_size / (1024 * 1024), 2)

    master_config = {
        "master_model_name": "dermafair_master_v1",
        "selected_architecture": "dermafair_master_v1",
        "backbone_architecture": student_arch,
        "stage": "unified_10_model_distilled",
        "combined_teachers": TEN_MODEL_ARCHITECTURES,
        "dataset": "demo_synthetic_v1",
        "is_synthetic": True,
        "img_size": img_size,
        "train_seconds": train_sec,
        "test_samples": len(test_y),
        "model_size_mb": size_mb,
        "inference_latency_ms": latency_ms,
        "test_accuracy": metrics["accuracy"],
        "test_balanced_accuracy": metrics["balanced_accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_ece": metrics["ece"],
    }
    (master_dir / "model_config.json").write_text(json.dumps(master_config, indent=2), encoding="utf-8")
    (master_dir / "label_map.json").write_text(json.dumps({i: c for i, c in enumerate(CLASSES)}, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("dermafair-unified-master")
    with mlflow.start_run(run_name="dermafair_master_v1_10model_distilled"):
        mlflow.log_params({"backbone": student_arch, "teachers": len(TEN_MODEL_ARCHITECTURES), "epochs": epochs, "T": T, "alpha": alpha})
        mlflow.log_metrics({"test_accuracy": metrics["accuracy"], "test_macro_f1": metrics["macro_f1"], "test_ece": metrics["ece"]})

    # Replace evaluation_summary.json with ONLY the single unified Master Model
    unified_entry = {
        "architecture": "dermafair_master_v1",
        "backbone_architecture": student_arch,
        "combined_from": TEN_MODEL_ARCHITECTURES,
        "dataset": "demo_synthetic_v1",
        "is_synthetic": True,
        "test_samples": len(test_y),
        "model_size_mb": size_mb,
        "inference_latency_ms": latency_ms,
        "history": history,
        "checkpoint_path": str(ckpt_out),
        **metrics,
    }
    Path("ml/artifacts/evaluation_summary.json").write_text(
        json.dumps({"classes": CLASSES, "master_model": master_config, "models": [unified_entry]}, indent=2),
        encoding="utf-8",
    )

    # Remove redundant individual baseline/finetuned checkpoints
    for folder in ["ml/artifacts/baselines", "ml/artifacts/finetuned"]:
        if Path(folder).exists():
            shutil.rmtree(folder)
    for extra_pt in ["ml/artifacts/mobilenet_v3_small.pt", "ml/artifacts/resnet18.pt", "ml/artifacts/distilled_mobilenet_v3_small.pt"]:
        if Path(extra_pt).exists():
            Path(extra_pt).unlink()

    print(f"Unified Master Model ready: dermafair_master_v1 ({student_arch} distilled from 10 models) | Acc={metrics['accuracy']} F1={metrics['macro_f1']} ECE={metrics['ece']}")


if __name__ == "__main__":
    main()
