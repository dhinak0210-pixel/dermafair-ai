"""Detect available CPU, RAM, disk, GPU, and key ML libraries."""

import json
import os
import platform
import shutil
import sys
from pathlib import Path

import torch


def get_ram_gb() -> dict[str, float]:
    try:
        meminfo = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    meminfo[parts[0].strip()] = int(parts[1].strip().split()[0])
        return {
            "total_gb": round(meminfo.get("MemTotal", 0) / (1024**2), 2),
            "available_gb": round(meminfo.get("MemAvailable", 0) / (1024**2), 2),
        }
    except OSError:
        return {"total_gb": 0.0, "available_gb": 0.0}


def check_package(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def main() -> None:
    disk = shutil.disk_usage(".")
    cuda_available = torch.cuda.is_available()
    mps_available = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()

    report = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "ram": get_ram_gb(),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "cuda_available": cuda_available,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "mps_available": mps_available,
        "recommended_device": "cuda" if cuda_available else ("mps" if mps_available else "cpu"),
        "recommended_batch_size": 32 if cuda_available else 16,
        "torch_version": torch.__version__,
        "packages": {
            pkg: check_package(pkg)
            for pkg in ["torchvision", "sklearn", "cv2", "mlflow", "timm", "onnx", "onnxruntime"]
        },
    }

    out_path = Path("data/hardware_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
