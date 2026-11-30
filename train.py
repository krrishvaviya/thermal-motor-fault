
import os
import json
import csv
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE = Path(__file__).resolve().parent

TRAIN_DIR = BASE / "dataset_reviewed" / "train"
VAL_DIR = BASE / "dataset_reviewed" / "val"

MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "resnet18_baseline.pth"
CLASSES_PATH = MODEL_DIR / "resnet18_classes.json"
HISTORY_PATH = MODEL_DIR / "resnet18_history.csv"

SEED = 42
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.0001
PATIENCE = 5

# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# ==========================================
# 3. CHECK DATASET PATHS
# ==========================================

if not TRAIN_DIR.exists():
    raise FileNotFoundError(f"Training folder missing: {TRAIN_DIR}")

if not VAL_DIR.exists():
    raise FileNotFoundError(f"Validation folder missing: {VAL_DIR}")

# ==========================================
# 4. IMAGE TRANSFORMATIONS
# ==========================================

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

# Keep augmentation mild because thermal image
# colours and spatial patterns carry information.
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    normalize
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize
])

# ==========================================
# 5. LOAD DATASET
# ==========================================

train_ds = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_ds = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)

if train_ds.classes != val_ds.classes:
    raise ValueError("Training and validation classes do not match.")

classes = train_ds.classes
num_classes = len(classes)

print("\nClasses:", classes)
print("Training images:", len(train_ds))
print("Validation images:", len(val_ds))

print("\nTraining class distribution:")

for class_name, class_index in train_ds.class_to_idx.items():
    count = sum(
        1 for _, label in train_ds.samples
        if label == class_index
    )
    print(f"{class_name}: {count}")

# ==========================================
# 6. DATA LOADERS
# ==========================================

train_dl = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_dl = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# 7. CLASS WEIGHTS
# ==========================================

class_counts = np.bincount(
    [label for _, label in train_ds.samples],
    minlength=num_classes
)

class_weights = len(train_ds) / (
    num_classes * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(device)

print("\nClass weights:", class_weights.cpu().numpy())

# ==========================================
# 8. LOAD PRETRAINED RESNET18
# ==========================================

print("\nLoading pretrained ResNet18...")

model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

model.fc = nn.Linear(
    model.fc.in_features,
    num_classes
)

model = model.to(device)

# ==========================================
# 9. LOSS AND OPTIMIZER
# ==========================================

loss_fn = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

# ==========================================
# 10. TRAINING
# ==========================================

best_f1 = -1.0
epochs_without_improvement = 0
history = []

print("\n========== TRAINING STARTED ==========\n")

for epoch in range(EPOCHS):

    # --------------------------
    # Training phase
    # --------------------------

    model.train()

    running_loss = 0.0
    train_predictions = []
    train_labels = []

    for images, labels in train_dl:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = loss_fn(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        train_predictions.extend(
            predictions.cpu().numpy()
        )

        train_labels.extend(
            labels.cpu().numpy()
        )

    train_loss = running_loss / len(train_ds)

    train_accuracy = accuracy_score(
        train_labels,
        train_predictions
    )

    # --------------------------
    # Validation phase
    # --------------------------

    model.eval()

    val_loss_total = 0.0
    val_predictions = []
    val_labels = []

    with torch.no_grad():

        for images, labels in val_dl:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            val_loss_total += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            val_predictions.extend(
                predictions.cpu().numpy()
            )

            val_labels.extend(
                labels.cpu().numpy()
            )

    val_loss = val_loss_total / len(val_ds)

    val_accuracy = accuracy_score(
        val_labels,
        val_predictions
    )

    val_precision = precision_score(
        val_labels,
        val_predictions,
        average="macro",
        zero_division=0
    )

    val_recall = recall_score(
        val_labels,
        val_predictions,
        average="macro",
        zero_division=0
    )

    val_f1 = f1_score(
        val_labels,
        val_predictions,
        average="macro",
        zero_division=0
    )

    # --------------------------
    # Print results
    # --------------------------

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Train Loss     : {train_loss:.4f}")
    print(f"Train Accuracy : {train_accuracy:.4f}")
    print(f"Val Loss       : {val_loss:.4f}")
    print(f"Val Accuracy   : {val_accuracy:.4f}")
    print(f"Val Precision  : {val_precision:.4f}")
    print(f"Val Recall     : {val_recall:.4f}")
    print(f"Val F1 Score   : {val_f1:.4f}")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_precision": val_precision,
        "val_recall": val_recall,
        "val_f1": val_f1
    })

    # --------------------------
    # Save best model
    # --------------------------

    if val_f1 > best_f1:

        best_f1 = val_f1
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        with open(CLASSES_PATH, "w") as file:
            json.dump(
                {
                    "classes": classes,
                    "class_to_idx": train_ds.class_to_idx,
                    "architecture": "resnet18"
                },
                file,
                indent=4
            )

        print("Best model saved.")

    else:
        epochs_without_improvement += 1

    # --------------------------
    # Early stopping
    # --------------------------

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping activated.")
        break

# ==========================================
# 11. SAVE TRAINING HISTORY
# ==========================================

with open(HISTORY_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=history[0].keys()
    )

    writer.writeheader()
    writer.writerows(history)

# ==========================================
# 12. FINAL VALIDATION REPORT
# ==========================================

print("\n========== BEST MODEL VALIDATION ==========")

best_model = models.resnet18(weights=None)

best_model.fc = nn.Linear(
    best_model.fc.in_features,
    num_classes
)

best_model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

best_model = best_model.to(device)
best_model.eval()

final_predictions = []
final_labels = []

with torch.no_grad():

    for images, labels in val_dl:

        images = images.to(device)

        outputs = best_model(images)

        predictions = outputs.argmax(dim=1)

        final_predictions.extend(
            predictions.cpu().numpy()
        )

        final_labels.extend(
            labels.numpy()
        )

print(
    classification_report(
        final_labels,
        final_predictions,
        labels=list(range(num_classes)),
        target_names=classes,
        zero_division=0
    )
)

print("Confusion Matrix:")
print(
    confusion_matrix(
        final_labels,
        final_predictions,
        labels=list(range(num_classes))
    )
)

print("\nBest validation macro F1:", round(best_f1, 4))
print("Model saved at:", MODEL_PATH)
print("Class information:", CLASSES_PATH)
print("Training history:", HISTORY_PATH)

print("\nRESNET18 BASELINE TRAINING COMPLETED.")