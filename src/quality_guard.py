import numpy as np
from PIL import Image


def assess_leaf_image(pil_img: Image.Image) -> dict:
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    aspect_ratio = max(w / max(h, 1), h / max(w, 1))

    arr = np.asarray(rgb.resize((224, 224)), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    mean_brightness = float(gray.mean())

    # Variance of discrete Laplacian-like second difference for blur detection
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    blur_score = float(np.var(gx[:, :-1]) + np.var(gy[:-1, :]))

    # Simple excess-green heuristic for rough OOD / non-leaf flagging
    exg = (2.0 * g - r - b) / (r + g + b + 1e-6)
    foliage_ratio = float((exg > 0.08).mean())

    warnings = []
    block_inference = False

    if min(w, h) < 64:
        warnings.append("Image resolution is very small (< 64px).")
        block_inference = True
    if aspect_ratio > 3.0:
        warnings.append(f"Extreme aspect ratio ({aspect_ratio:.1f}:1); crop closer to the leaf.")
    if mean_brightness < 35:
        warnings.append("Image is very dark; retake in daylight or even lighting.")
    elif mean_brightness > 235:
        warnings.append("Image is overexposed; avoid direct flash glare.")
    if blur_score < 40.0:
        warnings.append("Image appears blurry; hold camera steady or refocus.")
    if foliage_ratio < 0.08:
        warnings.append("Low leaf/foliage color ratio detected (possible non-leaf / OOD photo).")

    return {
        "ok": not block_inference,
        "warnings": warnings,
        "metrics": {
            "width": w,
            "height": h,
            "brightness": round(mean_brightness, 1),
            "blur_score": round(blur_score, 1),
            "foliage_ratio": round(foliage_ratio, 3),
        },
    }