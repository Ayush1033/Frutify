import torch
import cv2
import numpy as np
from PIL import Image
import os

# ----------------------------
# Register hooks
# ----------------------------
gradients = None
activations = None

def register_hooks(model, target_layer):
    global gradients, activations

    def forward_hook(module, input, output):
        global activations
        activations = output.detach()

    def backward_hook(module, grad_in, grad_out):
        global gradients
        gradients = grad_out[0].detach()

    target_layer.register_forward_hook(forward_hook)
    target_layer.register_full_backward_hook(backward_hook)

# ----------------------------
# Generate Grad-CAM heatmap
# ----------------------------
def generate_gradcam(model, x, class_idx):
    global gradients, activations

    # Reset stored activations and gradients
    gradients = None
    activations = None

    # Forward pass
    out = model(x)
    # Select the score for the target class
    score = out[0, class_idx]

    # Backward pass
    model.zero_grad()
    score.backward(retain_graph=True)

    # Check if gradients were captured
    if gradients is None:
        raise RuntimeError("Gradients not captured! Make sure register_hooks() was called on the correct layer.")

    # Average gradients over spatial dimensions
    pooled_grad = torch.mean(gradients, dim=(2, 3), keepdim=True)
    cam = torch.sum(pooled_grad * activations, dim=1).squeeze().cpu().numpy()

    # Normalize and resize
    cam = np.maximum(cam, 0)
    cam = cam - np.min(cam)
    cam = cam / (np.max(cam) + 1e-8)
    cam = cv2.resize(cam, (224, 224))
    return cam

# ----------------------------
# Overlay CAM on original image
# ----------------------------
def overlay_cam(img: Image.Image, cam: np.ndarray, save_path=None):
    """
    img     : PIL Image
    cam     : Grad-CAM output (torch tensor or numpy array)
    save_path: path to save overlay image
    """

    # Convert to numpy if tensor
    if isinstance(cam, torch.Tensor):
        cam = cam.cpu().detach().numpy()

    # Remove all extra singleton dims
    cam = np.squeeze(cam)  # final shape should be (H, W)
    if cam.ndim != 2:
        raise ValueError(f"Grad-CAM output must be 2D, got shape {cam.shape}")

    # Normalize to 0-255
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam_uint8 = np.uint8(255 * cam)

    # Apply colormap
    heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)

    # Convert PIL image to numpy
    img_np = np.array(img)
    if img_np.shape[2] == 4:
        img_np = img_np[:, :, :3]  # remove alpha if present

    # Resize original image to match CAM
    img_np_resized = cv2.resize(img_np, (cam_uint8.shape[1], cam_uint8.shape[0]))

    # Overlay
    overlayed = cv2.addWeighted(img_np_resized, 0.6, heatmap, 0.4, 0)

    # Save
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        # OpenCV uses BGR, so convert RGB->BGR
        cv2.imwrite(save_path, cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR))

    return overlayed