import os
import random
import shutil

random.seed(42)

DATASET_DIR = "dataset"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")

VAL_RATIO = 0.10  # 10%

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# create val folder if it doesn't exist
os.makedirs(VAL_DIR, exist_ok=True)

for class_name in os.listdir(TRAIN_DIR):
    class_path = os.path.join(TRAIN_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    val_class_path = os.path.join(VAL_DIR, class_name)
    os.makedirs(val_class_path, exist_ok=True)

    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ]

    if len(images) < 5:
        print(f"Skipping {class_name} (too few images)")
        continue

    random.shuffle(images)
    num_val = max(1, int(len(images) * VAL_RATIO))
    val_images = images[:num_val]

    for img in val_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(val_class_path, img)
        shutil.move(src, dst)

    print(f"{class_name}: moved {num_val} images to val")

print("✅ Train/Val split completed")
