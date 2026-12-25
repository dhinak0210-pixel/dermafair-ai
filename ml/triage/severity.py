"""Phase 3.1: Zero-shot visual severity triage + OpenCV CPU red-flag checks.
Never outputs clinical staging (e.g., Stage I-IV); always includes non-staging disclaimer.
"""

import io

import cv2
import numpy as np
from PIL import Image

TRIAGE_DISCLAIMER = (
    "Visual triage only; clinical staging (e.g., Stage I-IV) requires an in-person exam and biopsy."
)


def compute_opencv_red_flags(file_bytes: bytes) -> dict:
    """Compute lightweight CPU visual features: lesion area ratio, border irregularity, color variegation, exudate."""
    with Image.open(io.BytesIO(file_bytes)) as im:
        rgb = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Adaptive foreground/lesion mask relative to median skin background
    med = np.median(gray)
    diff = np.abs(gray.astype(np.float32) - float(med))
    mask = (diff > 18.0).astype(np.uint8) * 255
    area_ratio = float(np.mean(mask > 0))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    border_irreg = 0.0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perim = cv2.arcLength(largest, True)
        if area > 50.0:
            border_irreg = float((perim**2) / (4.0 * np.pi * area))

    # Color variegation (normalized std across RGB channels inside mask)
    if np.sum(mask > 0) > 25:
        fg = rgb[mask > 0]
        color_variegation = float(np.mean(np.std(fg.astype(np.float32), axis=0)) / 64.0)
    else:
        color_variegation = float(np.mean(np.std(rgb.astype(np.float32), axis=(0, 1))) / 64.0)

    # Bright-red or dark hemorrhagic/exudate pixel fraction
    bright_red = ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168)) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 90)
    very_dark = hsv[:, :, 2] < 45
    exudate_ratio = float(np.mean(bright_red | very_dark))

    red_flags = []
    if exudate_ratio > 0.12:
        red_flags.append("Marked erythema or dark/hemorrhagic region detected")
    if border_irreg > 3.2:
        red_flags.append("Irregular lesion border geometry")
    if color_variegation > 0.65:
        red_flags.append("High multi-color variegation")
    if area_ratio > 0.45:
        red_flags.append("Large affected surface area ratio")

    return {
        "area_ratio": round(area_ratio, 4),
        "border_irregularity": round(border_irreg, 4),
        "color_variegation": round(color_variegation, 4),
        "exudate_ratio": round(exudate_ratio, 4),
        "red_flags": red_flags,
    }


def assess_visual_severity(file_bytes: bytes, dermlip_band_scores: dict[str, float] | None = None) -> dict:
    """Combine optional DermLIP prompt scores with OpenCV visual checks into Mild / Moderate / Severe band."""
    cv_metrics = compute_opencv_red_flags(file_bytes)
    n_flags = len(cv_metrics["red_flags"])

    if dermlip_band_scores:
        best_band = max(dermlip_band_scores, key=dermlip_band_scores.get)
    elif n_flags >= 2 or cv_metrics["exudate_ratio"] > 0.18:
        best_band = "Severe"
    elif n_flags == 1 or cv_metrics["area_ratio"] > 0.22:
        best_band = "Moderate"
    else:
        best_band = "Mild"

    display_band = "Severe (Seek Prompt Dermatologist Review)" if best_band == "Severe" else best_band
    return {
        "band": display_band,
        "red_flags": cv_metrics["red_flags"],
        "metrics": {k: v for k, v in cv_metrics.items() if k != "red_flags"},
        "disclaimer": TRIAGE_DISCLAIMER,
    }
