from io import BytesIO
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


def validate_and_inspect_image(file_bytes: bytes, max_size_mb: int = 10) -> dict[str, Any]:
    """Validate image bytes, format, dimensions, blur, and brightness."""
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > max_size_mb:
        return {"valid": False, "error": f"File size {size_mb:.2f} MB exceeds {max_size_mb} MB limit."}

    try:
        img = Image.open(BytesIO(file_bytes))
        img.verify()
        img = Image.open(BytesIO(file_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return {"valid": False, "error": "Invalid or corrupted image file."}

    width, height = img.size
    if width < 32 or height < 32:
        return {"valid": False, "error": f"Image resolution {width}x{height} is too small (min 32x32)."}

    np_img = np.array(img)
    gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    flat_ratio = float(np.mean(np.abs(np.diff(gray.astype(np.int16), axis=1)) <= 1))

    warnings = []
    if contrast < 5.0 or flat_ratio >= 0.92:
        warnings.append("Image has near-zero texture or uniform flat regions (likely synthetic or non-photographic).")
    if blur_score < 25.0:
        warnings.append("Image appears blurry (low Laplacian variance).")
    if brightness < 35.0:
        warnings.append("Image is very dark; lighting may affect predictions.")
    elif brightness > 225.0:
        warnings.append("Image is overexposed; lighting may affect predictions.")

    return {
        "valid": True,
        "width": width,
        "height": height,
        "size_mb": round(size_mb, 4),
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "quality_ok": len(warnings) == 0,
        "warnings": warnings,
        "image": img,
    }
