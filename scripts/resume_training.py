"""Resume training for any architectures missing a saved checkpoint."""

import json
from pathlib import Path

from ml.models.architectures import TEN_MODEL_ARCHITECTURES


def main() -> None:
    missing = []
    for arch in TEN_MODEL_ARCHITECTURES:
        b = Path(f"ml/artifacts/baselines/{arch}.pt").exists()
        f = Path(f"ml/artifacts/finetuned/{arch}.pt").exists()
        if not (b and f):
            missing.append({"architecture": arch, "baseline_done": b, "finetuned_done": f})
    print(json.dumps({"total": len(TEN_MODEL_ARCHITECTURES), "missing": missing}, indent=2))


if __name__ == "__main__":
    main()
