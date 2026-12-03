import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights
from sklearn.utils.class_weight import compute_class_weight

# ==========================================
# CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "babol_dataset"
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)

BASELINE_MODEL_PATH = MODEL_DIR / "babol_resnet18.pth"
MODEL_PATH = MODEL_DIR / "babol_resnet18_finetuned.pth"
CLASSES_PATH = MODEL_DIR / "babol_finetuned_classes.json"
HISTORY_PATH = MODEL_DIR / "babol_finetune_history.csv"

SEED = 42
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 0.00001
PATIENCE = 6
IMAGE_SIZE = 224

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==========================================
# DATA TRANSFORMS
# ==========================================

weights = ResNet18_Weights.DEFAULT
mean = weights.transforms().mean
std = weights.transforms().std

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(degrees=5),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# ==========================================
# DATASETS
# ==========================================

train_ds = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

val_ds = datasets.ImageFolder(
    DATA_DIR / "val",
    transform=eval_transform
)

if train_ds.class_to_idx != val_ds.class_to_idx:
    raise RuntimeError("Train and validation class mappings differ.")

classes = train_ds.classes
num_classes = len(classes)

if num_classes != 11:
    raise RuntimeError(f"Expected 11 classes, found {num_classes}")

print("Classes:", classes)
print("Training images:", len(train_ds))
print("Validation images:", len(val_ds))

with CLASSES_PATH.open("w", encoding="utf-8") as f:
    json.dump(classes, f, indent=4)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# CLASS-WEIGHTED LOSS
# ==========================================

targets = np.array(train_ds.targets)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=targets
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device
)

print("Class weights:", class_weights.cpu().numpy())

# ==========================================
# MODEL
# ==========================================

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, num_classes)

checkpoint = torch.load(
    BASELINE_MODEL_PATH,
    map_location=device,
    weights_only=True
)
model.load_state_dict(checkpoint)

for param in model.parameters():
    param.requires_grad = True

model = model.to(device)

print("Starting checkpoint:", BASELINE_MODEL_PATH)
print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
print("Total parameters:", sum(p.numel() for p in model.parameters()))

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

# ==========================================
# TRAINING
# ==========================================

best_val_loss = float("inf")
epochs_without_improvement = 0

with HISTORY_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "epoch", "train_loss", "train_accuracy",
        "val_loss", "val_accuracy", "learning_rate"
    ])

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)
            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_accuracy = train_correct / train_total

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                predictions = outputs.argmax(dim=1)
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_accuracy = val_correct / val_total

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        writer.writerow([
            epoch + 1,
            round(train_loss, 6),
            round(train_accuracy, 6),
            round(val_loss, 6),
            round(val_accuracy, 6),
            current_lr
        ])
        f.flush()

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.4f} "
            f"LR: {current_lr:.7f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(model.state_dict(), MODEL_PATH)
            print("Best model saved.")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break

print("\nTraining finished.")
print("Best validation loss:", round(best_val_loss, 4))
print("Model:", MODEL_PATH)
print("Classes:", CLASSES_PATH)
print("History:", HISTORY_PATH)


