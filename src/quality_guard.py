import numpy as np
from PIL import Image


def assess_leaf_image(pil_img: Image.Image, strict_leaf_guard: bool = True) -> dict:
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    aspect_ratio = max(w / max(h, 1), h / max(w, 1))

    arr = np.asarray(rgb.resize((224, 224)), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    mean_brightness = float(gray.mean())

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    blur_score = float(np.var(gx[:, :-1]) + np.var(gy[:-1, :]))

    denom = r + g + b + 1e-6
    exg = (2.0 * g - r - b) / denom
    green_ratio = float((exg > 0.08).mean())

    warm_foliage = (
        (r > g)
        & (g > b)
        & ((r - b) > 25.0)
        & (mean_brightness > 45.0)
        & (mean_brightness < 230.0)
    )
    foliage_ratio = float(np.maximum(exg > 0.08, warm_foliage).mean())

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = (max_c - min_c) / (max_c + 1e-6)
    high_sat_non_green = float(((sat > 0.65) & (exg < 0.02)).mean())

    warnings = []
    block_inference = False
    is_valid_leaf = True

    if min(w, h) < 64:
        warnings.append("Image resolution is too small (< 64px).")
        block_inference = True
        is_valid_leaf = False

    if aspect_ratio > 3.0:
        warnings.append(f"Extreme aspect ratio ({aspect_ratio:.1f}:1); crop closer to the leaf.")

    if mean_brightness < 35:
        warnings.append("Image is too dark; retake in daylight.")
    elif mean_brightness > 235:
        warnings.append("Image is overexposed; avoid flash glare.")

    if blur_score < 40.0:
        warnings.append("Image is too blurry; refocus on the leaf.")

    if green_ratio < 0.05 and foliage_ratio < 0.12:
        is_valid_leaf = False
        warnings.append("Not a valid leaf image: low plant/foliage texture detected.")
        if strict_leaf_guard:
            block_inference = True
    elif high_sat_non_green > 0.35 and green_ratio < 0.15:
        is_valid_leaf = False
        warnings.append("Not a valid leaf image: non-leaf color distribution detected.")
        if strict_leaf_guard:
            block_inference = True

    return {
        "ok": not block_inference,
        "is_valid_leaf": is_valid_leaf,
        "warnings": warnings,
        "metrics": {
            "width": w,
            "height": h,
            "brightness": round(mean_brightness, 1),
            "blur_score": round(blur_score, 1),
            "green_ratio": round(green_ratio, 3),
            "foliage_ratio": round(foliage_ratio, 3),
        },
    }