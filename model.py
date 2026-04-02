import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from gradcam import register_hooks, generate_gradcam, overlay_cam
import os
import io, base64
import uuid


class FruitResNet18GradCAM(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()

        # Load pretrained ResNet18
        if pretrained:
            self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        else:
            self.model = models.resnet18(weights=None)

        # Replace final layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

        # Grad-CAM storage
        self.gradients = None
        self.activations = None

        # Target layer (last conv block)
        self.target_layer = self.model.layer4[-1]

        # Register hooks
        self.target_layer.register_forward_hook(self._save_activations)
        self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def forward(self, x):
        return self.model(x)

    # 🔥 Grad-CAM function
    def generate_gradcam(self, x, class_idx=None):
        self.eval()
        output = self.forward(x)

        if class_idx is None:
            class_idx = output.argmax(dim=1)

        self.zero_grad()
        output[:, class_idx].backward()

        gradients = self.gradients
        activations = self.activations

        # Compute weights
        weights = gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted sum
        cam = (weights * activations).sum(dim=1)

        cam = F.relu(cam)

        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam


# ✅ helper (matches your training style)
def get_model(num_classes, device):
    model = FruitResNet18GradCAM(num_classes=num_classes)
    return model.to(device)

def analyze_image(pil_img, device='cpu', model_path='fruit_model.pth'):
    """
    Input: PIL image
    Output: dict with predicted class and confidence
    """
    # Preprocess image
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
    ])

    img_tensor = preprocess(pil_img).unsqueeze(0).to(device)

    # Check if model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. " f"Please train the model and save it before prediction.")
    
    # Load model
    num_classes = 6
    model = get_model(num_classes=num_classes, device=device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = probs.argmax(dim=1).item()

    # Map index to class
    classes = ['freshapples', 'freshbanana', 'freshoranges',
            'rottenapples', 'rottenbanana', 'rottenoranges']

    # ---------------- Grad-CAM ----------------

    # Make sure gradcam results folder exists
    gradcam_dir = "gradcam_results" 
    os.makedirs(gradcam_dir, exist_ok=True)

    # Choose the target layer (last conv layer of your model)
    target_layer = model.model.layer4[-1]  # access the inner resnet18  # adjust depending on your model architecture
    register_hooks(model, target_layer)
    cam = generate_gradcam(model, img_tensor, class_idx=pred_idx)

    # Save Grad-CAM image
    gradcam_filename = f"{uuid.uuid4().hex}.png"
    gradcam_path = os.path.join(gradcam_dir, gradcam_filename)
    overlay_cam(pil_img, cam, save_path=gradcam_path)

    # Return results
    return {
        'class': classes[pred_idx],
        'confidence': float(probs[0, pred_idx]),
        # Extract only filename for frontend URL
        'gradcam_path': f"/gradcam_results/{os.path.basename(gradcam_path)}"
    }