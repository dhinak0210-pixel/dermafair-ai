"""Synthetic demonstration dataset generator for CPU-only verification.

Clearly labeled as synthetic/demo data. Real clinical research should use
publicly licensed datasets such as HAM10000 or ISIC Archive.
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

CLASSES = ["melanocytic_nevus", "benign_keratosis", "melanoma_like"]
SKIN_TONES = ["FST_I_II", "FST_III_IV", "FST_V_VI"]
SITES = ["torso", "upper_extremity", "lower_extremity", "head_neck"]

SKIN_BG_RGB = {
    "FST_I_II": (235, 200, 180),
    "FST_III_IV": (195, 145, 110),
    "FST_V_VI": (115, 75, 55),
}

LESION_RGB = {
    "melanocytic_nevus": (110, 70, 50),
    "benign_keratosis": (145, 105, 70),
    "melanoma_like": (45, 30, 35),
}


def generate_synthetic_demo_dataset(
    output_dir: str | Path = "datasets/processed/demo_synthetic",
    num_samples: int = 180,
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    out_path = Path(output_dir)
    img_dir = out_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    records = []
    # Assign patient IDs so patient-level splitting is demonstrated
    num_patients = max(30, num_samples // 2)

    for idx in range(num_samples):
        patient_id = f"SYNTH_PAT_{idx % num_patients:04d}"
        label = CLASSES[idx % len(CLASSES)]
        skin_tone = SKIN_TONES[idx % len(SKIN_TONES)]
        site = rng.choice(SITES)
        age = int(np.clip(np_rng.normal(50, 15), 18, 85))

        bg = SKIN_BG_RGB[skin_tone]
        lesion = LESION_RGB[label]

        img = Image.new("RGB", (128, 128), color=bg)
        draw = ImageDraw.Draw(img)

        cx = rng.randint(44, 84)
        cy = rng.randint(44, 84)
        rx = rng.randint(14, 28)
        ry = rng.randint(14, 28)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=lesion)

        # Add subtle texture noise
        arr = np.array(img, dtype=np.int16)
        noise = np_rng.integers(-8, 9, size=arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

        fname = f"synth_{idx:04d}.png"
        img.save(img_dir / fname)

        records.append(
            {
                "image_id": f"synth_{idx:04d}",
                "patient_id": patient_id,
                "image_path": str(img_dir / fname),
                "label": label,
                "label_idx": CLASSES.index(label),
                "skin_tone": skin_tone,
                "age": age,
                "anatomical_site": site,
                "is_synthetic": True,
            }
        )

    df = pd.DataFrame(records)
    # Patient-level deterministic split (70% train, 15% val, 15% test)
    unique_patients = sorted(df["patient_id"].unique())
    rng.shuffle(unique_patients)
    n_train = int(0.70 * len(unique_patients))
    n_val = int(0.15 * len(unique_patients))

    train_pats = set(unique_patients[:n_train])
    val_pats = set(unique_patients[n_train : n_train + n_val])

    def assign_split(pid: str) -> str:
        if pid in train_pats:
            return "train"
        if pid in val_pats:
            return "val"
        return "test"

    df["split"] = df["patient_id"].apply(assign_split)
    df.to_csv(out_path / "metadata.csv", index=False)
    return out_path
