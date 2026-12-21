"""
quality_guard.py - "is this photo really a leaf?" (runs BEFORE the CNN).

The CNN always answers one of its 3 classes, even for a photo of a face or
the sky. So first we check the photo with simple colour rules (HSV colours):
  * green_ratio     - share of pixels that are leaf-green
  * foliage_ratio   - green + brown/amber (diseased leaf) pixels
  * water_sky_ratio - share of blue/cyan pixels
  * skin_ratio      - share of skin-coloured pixels
plus brightness, blur and size checks.

Blocking rules (photo is rejected):
  * skin  > 12% and green   < 5%   -> "human/skin detected"
  * sky   > 25% and foliage < 12%  -> "water/sky scene"
  * green < 6%  and foliage < 10%  -> "not enough leaf"
  * smaller than 64 px
Dark / bright / blurry photos only get a warning.
"""
import numpy as np
from PIL import Image


def assess_leaf_image(pil_img: Image.Image, strict_leaf_guard: bool = True) -> dict:
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    aspect_ratio = max(w / max(h, 1), h / max(w, 1))

    resized = rgb.resize((224, 224))   # fixed size for the colour checks (not the CNN size)
    arr = np.asarray(resized, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    mean_brightness = float(gray.mean())

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    blur_score = float(np.var(gx[:, :-1]) + np.var(gy[:-1, :]))

    hsv = np.asarray(resized.convert("HSV"), dtype=np.float32)
    hue_deg = hsv[:, :, 0] * (360.0 / 255.0)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0

    # 1) Foliage hues (green/olive + diseased amber/brown lesions)
    true_green_mask = (hue_deg >= 55.0) & (hue_deg <= 165.0) & (sat >= 0.16) & (val >= 0.15)
    lesion_mask = (hue_deg >= 20.0) & (hue_deg < 55.0) & (sat >= 0.22) & (val >= 0.15)

    # 2) Broad water / sky / pool mask (includes desaturated aqua/cyan/blue)
    cool_sky_water_mask = (hue_deg >= 155.0) & (hue_deg <= 265.0) & (sat >= 0.08)

    # 3) Approximate human skin-tone mask
    max_rgb = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    skin_mask = (
        (r > 95)
        & (g > 40)
        & (b > 20)
        & ((max_rgb - min_rgb) > 15)
        & (np.abs(r - g) > 15)
        & (r > g)
        & (r > b)
    )

    green_ratio = float(true_green_mask.mean())
    foliage_ratio = float((true_green_mask | lesion_mask).mean())
    water_sky_ratio = float(cool_sky_water_mask.mean())
    skin_ratio = float(skin_mask.mean())

    # ---------------- decide: warn only, or block the photo
    warnings = []
    block_inference = False
    is_valid_leaf = True
    reason = None          # the main reason a photo is rejected (shown to the user)

    if min(w, h) < 64:
        reason = "Image resolution is too small (< 64px)."
        warnings.append(reason)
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

    if skin_ratio > 0.12 and green_ratio < 0.05:
        is_valid_leaf = False
        warnings.append("Not a valid leaf image: human/skin region detected.")
        if strict_leaf_guard:
            block_inference = True
            reason = reason or "Not a valid leaf image: human/skin region detected."
    elif water_sky_ratio > 0.25 and foliage_ratio < 0.12:
        is_valid_leaf = False
        warnings.append("Not a valid leaf image: water/sky/non-foliage scene detected.")
        if strict_leaf_guard:
            block_inference = True
            reason = reason or "Not a valid leaf image: water/sky/non-foliage scene detected."
    elif green_ratio < 0.06 and foliage_ratio < 0.10:
        is_valid_leaf = False
        warnings.append("Not a valid leaf image: insufficient leaf/foliage coverage.")
        if strict_leaf_guard:
            block_inference = True
            reason = reason or "Not a valid leaf image: insufficient leaf/foliage coverage."

    return {
        "ok": not block_inference,
        "reason": reason,
        "is_valid_leaf": is_valid_leaf,
        "warnings": warnings,
        "metrics": {
            "width": w,
            "height": h,
            "brightness": round(mean_brightness, 1),
            "blur_score": round(blur_score, 1),
            "green_ratio": round(green_ratio, 3),
            "foliage_ratio": round(foliage_ratio, 3),
            "water_sky_ratio": round(water_sky_ratio, 3),
            "skin_ratio": round(skin_ratio, 3),
        },
    }
