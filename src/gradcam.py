import base64, io
import numpy as np
from matplotlib import cm
from PIL import Image
import torch.nn.functional as F


def generate_gradcam_overlay(model, target_layer, tensor, pil_img, class_idx: int) -> str:
    acts, grads = [], []
    h1 = target_layer.register_forward_hook(lambda _, __, out: acts.append(out.detach()))
    h2 = target_layer.register_full_backward_hook(lambda _, __, g: grads.append(g[0].detach()))
    try:
        model.zero_grad(set_to_none=True)
        model(tensor)[:, class_idx].sum().backward()
        weights = grads[0][0].mean(dim=(1, 2))
        cam = F.relu((weights[:, None, None] * acts[0][0]).sum(dim=0)).cpu().numpy()
        if cam.max() > 0:
            cam /= cam.max()
        heat = Image.fromarray((cam * 255).astype(np.uint8)).resize(pil_img.size, Image.BILINEAR)
        heat_rgb = (cm.jet(np.asarray(heat) / 255.0)[:, :, :3] * 255).astype(np.uint8)
        base_rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        overlay = (0.55 * base_rgb + 0.45 * heat_rgb).clip(0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    finally:
        h1.remove()
        h2.remove()