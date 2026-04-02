import torch
from torchvision import transforms
from PIL import Image
from model import get_model
from gradcam import register_hooks, generate_gradcam, overlay_cam
import os
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Load trained model
# -------------------------
checkpoint = torch.load("fruit_resnet18_best.pth", map_location=device, weights_only=True)
num_classes = len(checkpoint["class_to_idx"])
model = get_model(num_classes=num_classes, device=device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

idx_to_class = {v: k for k, v in checkpoint["class_to_idx"].items()}
print("Classes:", idx_to_class)

# -------------------------
# Transform
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------------------------
# Find last Conv2d layer for Grad-CAM
# -------------------------
target_layer = None
for name, module in model.named_modules():
    if isinstance(module, nn.Conv2d):
        target_layer = module

if target_layer is None:
    raise ValueError("No Conv2d layer found in model for Grad-CAM!")
print("Target layer for Grad-CAM:", target_layer)

# Make sure gradcam_results folder exists
os.makedirs("gradcam_results", exist_ok=True)

# -------------------------
# Prediction + Grad-CAM
# -------------------------
def predict(image_path):
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return

    x = transform(img).unsqueeze(0).to(device)

    # -----------------------------
    # Register hooks BEFORE forward
    # -----------------------------
    register_hooks(model, target_layer)

    # -----------------------------
    # Forward pass (Grad-CAM requires gradients)
    # -----------------------------
    out = model(x)
    probs = torch.softmax(out, dim=1)
    pred = probs.argmax(dim=1).item()
    conf = probs.max().item()
    pred_class = idx_to_class[pred]
    print(f"Prediction: {pred_class} ({conf:.3f})")

    # -----------------------------
    # Generate Grad-CAM
    # -----------------------------
    cam = generate_gradcam(model, x, class_idx=pred)
    save_path = os.path.join("gradcam_results", pred_class, os.path.basename(image_path))
    overlay_cam(img, cam, save_path=save_path)
    print(f"Grad-CAM saved to {save_path}")
    
# -------------------------
# Run on test dataset
# -------------------------
test_folder = r"C:\Users\Asus\Documents\BasicJavaFiles\Fruitify\dataset\test"

for class_name in os.listdir(test_folder):
    class_path = os.path.join(test_folder, class_name)
    if not os.path.isdir(class_path):
        continue

    for img_name in os.listdir(class_path):
        if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(class_path, img_name)
        print(f"\nTesting: {class_name}/{img_name}")
        predict(img_path)