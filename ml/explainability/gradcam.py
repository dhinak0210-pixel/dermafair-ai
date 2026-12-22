import base64
from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn


def generate_gradcam_base64(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class: int | None = None,
) -> str:
    """Compute Grad-CAM heatmap on model.target_layer and return base64 PNG overlay."""
    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = model.target_layer

    def forward_hook(_module, _inp, out):
        activations.append(out.detach())

    def backward_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(forward_hook)
    h_bwd = target_layer.register_full_backward_hook(backward_hook)

    try:
        output = model(input_tensor)
        if target_class is None:
            target_class = int(torch.argmax(output, dim=1).item())
        model.zero_grad()
        score = output[0, target_class]
        score.backward()

        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]  # (C, H, W)
        weights = torch.mean(grad, dim=(1, 2))  # (C,)

        cam = torch.zeros(act.shape[1:], dtype=act.dtype, device=act.device)
        for i, w in enumerate(weights):
            cam += w * act[i]

        cam = torch.relu(cam).cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

        orig_rgb = np.array(original_image.resize((128, 128)).convert("RGB"))
        heatmap = cv2.resize(cam, (128, 128))
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay = np.uint8(0.55 * orig_rgb + 0.45 * heatmap_color)
        out_img = Image.fromarray(overlay)
        buf = BytesIO()
        out_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    finally:
        h_fwd.remove()
        h_bwd.remove()
