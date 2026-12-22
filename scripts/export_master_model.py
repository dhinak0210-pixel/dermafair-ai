"""Export and dynamically quantize (INT8 CPU) the selected DermaFair Master Model."""

import json
import time
from pathlib import Path

import torch

from ml.models.architectures import build_model


def main() -> None:
    master_dir = Path("models/master_model")
    cfg_path = master_dir / "model_config.json"
    ckpt_path = master_dir / "model_weights.pt"
    if not (cfg_path.exists() and ckpt_path.exists()):
        print("Master model not found. Run scripts/train_all_models.py first.")
        return

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["architecture"], num_classes=len(ckpt["classes"]), pretrained=False)
    clean_sd = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("_target.")}
    model.load_state_dict(clean_sd, strict=True)
    model.eval()

    dummy = torch.randn(1, 3, cfg.get("img_size", 128), cfg.get("img_size", 128))
    t0 = time.perf_counter()
    for _ in range(5):
        with torch.no_grad():
            _ = model(dummy)
    fp32_ms = round(((time.perf_counter() - t0) / 5) * 1000, 2)

    q_model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    q_path = master_dir / "model_weights_int8.pt"
    torch.save(q_model.state_dict(), q_path)

    t0 = time.perf_counter()
    for _ in range(5):
        with torch.no_grad():
            _ = q_model(dummy)
    int8_ms = round(((time.perf_counter() - t0) / 5) * 1000, 2)

    onnx_path = master_dir / "model_weights.onnx"
    onnx_status = "FAILED"
    onnx_size_mb = None
    try:
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
        )
        onnx_size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
        onnx_status = f"EXPORTED ({onnx_path})"
    except Exception as exc:
        onnx_status = f"FAILED ({exc})"

    report = {
        "architecture": ckpt["architecture"],
        "fp32_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
        "int8_size_mb": round(q_path.stat().st_size / (1024 * 1024), 2),
        "onnx_size_mb": onnx_size_mb,
        "fp32_latency_ms": fp32_ms,
        "int8_latency_ms": int8_ms,
        "onnx_export": onnx_status,
    }
    (master_dir / "optimization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
