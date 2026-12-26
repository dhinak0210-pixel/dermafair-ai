"""Lightweight heuristic Dual-Mode Acquisition Router (CPU, zero cost).

Routes uploaded images between:
  - 'dermoscopy_7class' (close-up circular/vignetted dermoscopic frames)
  - 'scin_5class'       (general smartphone clinical photographs)

Note: This is a transparent image-statistics heuristic (corner darkening / vignette
and skin-tone saturation variance), NOT a clinically validated classifier.
"""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image


def classify_acquisition_mode(file_bytes: bytes) -> dict[str, Any]:
    """Return heuristic route ('dermoscopy_7class' or 'scin_5class') and supporting signals."""
    img = Image.open(BytesIO(file_bytes)).convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Measure center vs. corner luminance (dermoscopes commonly show dark circular vignettes)
    center = gray[56:168, 56:168]
    c_size = 24
    corners = np.concatenate([
        gray[:c_size, :c_size].ravel(),
        gray[:c_size, -c_size:].ravel(),
        gray[-c_size:, :c_size].ravel(),
        gray[-c_size:, -c_size:].ravel(),
    ])
    center_mean = float(center.mean())
    corner_mean = float(corners.mean())
    vignette_ratio = float(center_mean - corner_mean)

    # Color warmth (red-minus-blue channel dominance typical of skin/lesion close-ups)
    rb_diff = float((arr[:, :, 0] - arr[:, :, 2]).mean())

    # Heuristic scoring (transparent threshold)
    is_derm = vignette_ratio >= 0.18 and center_mean >= 0.25 and rb_diff >= 0.04
    route = "dermoscopy_7class" if is_derm else "scin_5class"
    return {
        "recommended_route": route,
        "confidence_type": "heuristic_image_stats",
        "signals": {
            "center_luminance": round(center_mean, 4),
            "corner_luminance": round(corner_mean, 4),
            "vignette_ratio": round(vignette_ratio, 4),
            "red_blue_diff": round(rb_diff, 4),
        },
        "note": "Heuristic routing aid only; not a clinically validated modality classifier.",
    }
