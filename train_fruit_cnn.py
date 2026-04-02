import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import torch._dynamo
torch._dynamo.config.suppress_errors = True
torch._dynamo.disable()

def main():
    DATA_DIR = "dataset"
    BATCH_SIZE = 64
    EPOCHS = 50
    LR = 3e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print("Device:", device)

    train_tfms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_tfms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(f"{DATA_DIR}/train", transform=train_tfms)
    val_ds   = datasets.ImageFolder(f"{DATA_DIR}/val",   transform=val_tfms)
    test_ds  = datasets.ImageFolder(f"{DATA_DIR}/test",  transform=val_tfms)

    print("Classes:", train_ds.classes)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=6, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=6, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=6, pin_memory=True)
    num_classes = len(train_ds.classes)

    from model import get_model
    model = get_model(num_classes, device)
    model = model.to(device)
    print("Model device:", next(model.parameters()).device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    def run_epoch(loader, training=True):
        model.train() if training else model.eval()
        total_loss, total_correct, total = 0.0, 0, 0

        with torch.set_grad_enabled(training):
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                if training:
                    optimizer.zero_grad()

                if training:
                    with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                        logits = model(x)
                        loss = criterion(logits, y)

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                else:
                    logits = model(x)
                    loss = criterion(logits, y)

                total_loss += loss.item() * x.size(0)
                preds = logits.argmax(dim=1)
                total_correct += (preds == y).sum().item()
                total += x.size(0)

        return total_loss / total, total_correct / total

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(train_loader, training=True)
        va_loss, va_acc = run_epoch(val_loader, training=False)
        scheduler.step()

        print(f"Epoch {epoch:02d} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.3f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({
                "model_state": model.state_dict(),
                "class_to_idx": train_ds.class_to_idx
            }, "fruit_resnet18_best.pth")
            print("✅ Saved best model")

    test_loss, test_acc = run_epoch(test_loader, training=False)
    print(f"TEST  loss {test_loss:.4f} acc {test_acc:.3f}")
    print("✅ Done")

    torch.save(model.state_dict(), "fruit_model.pth")

if __name__ == "__main__":
    main()