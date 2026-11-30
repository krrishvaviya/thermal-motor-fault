
import os
import json
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_V2_S_Weights

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

TRAIN_DIR = "dataset_reviewed/train"
VAL_DIR = "dataset_reviewed/val"

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR, "efficientnetv2_s.pth"
)

CLASSES_PATH = os.path.join(
    MODEL_DIR, "efficientnetv2_s_classes.json"
)

HISTORY_PATH = os.path.join(
    MODEL_DIR, "efficientnetv2_s_history.csv"
)

BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 0.0001
PATIENCE = 5

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# ==========================================
# 2. IMAGE TRANSFORMS
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ==========================================
# 3. LOAD DATASETS
# ==========================================

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)

classes = train_dataset.classes

if classes != val_dataset.classes:
    raise ValueError("Training and validation classes differ.")

print("Classes:", classes)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

if len(classes) != 2:
    raise ValueError("Expected exactly two classes.")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ==========================================
# 4. CLASS WEIGHTS
# ==========================================

class_counts = np.bincount(
    train_dataset.targets,
    minlength=len(classes)
)

class_weights = len(train_dataset) / (
    len(classes) * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(device)

print("Class counts:", class_counts)
print("Class weights:", class_weights.cpu().numpy())

# ==========================================
# 5. LOAD PRETRAINED EFFICIENTNETV2-S
# ==========================================

print("\nLoading pretrained EfficientNetV2-S...")

model = models.efficientnet_v2_s(
    weights=EfficientNet_V2_S_Weights.DEFAULT
)

input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    len(classes)
)

model = model.to(device)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

# ==========================================
# 6. TRAINING AND VALIDATION
# ==========================================

best_f1 = -1
best_model = None
patience_counter = 0
history = []

for epoch in range(EPOCHS):

    # ---------------- TRAIN ----------------

    model.train()

    running_loss = 0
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

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += labels.size(0)

    train_loss = running_loss / train_total
    train_accuracy = train_correct / train_total

    # ---------------- VALIDATE ----------------

    model.eval()

    val_loss_total = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss_total += (
                loss.item() * images.size(0)
            )

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    val_loss = val_loss_total / len(val_dataset)

    val_accuracy = accuracy_score(
        all_labels, all_predictions
    )

    val_precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    val_recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    val_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Precision: {val_precision:.4f}")
    print(f"Validation Recall: {val_recall:.4f}")
    print(f"Validation Macro F1: {val_f1:.4f}")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_precision": val_precision,
        "val_recall": val_recall,
        "val_macro_f1": val_f1
    })

    # ---------------- SAVE BEST MODEL ----------------

    if val_f1 > best_f1:

        best_f1 = val_f1
        best_model = copy.deepcopy(model.state_dict())

        patience_counter = 0

        torch.save(best_model, MODEL_PATH)

        print("Best model saved.")

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping activated.")
        break

# ==========================================
# 7. SAVE FINAL ARTIFACTS
# ==========================================

if best_model is None:
    raise RuntimeError("Training did not produce a model.")

model.load_state_dict(best_model)

with open(CLASSES_PATH, "w") as file:
    json.dump({
        "classes": classes,
        "class_to_idx": train_dataset.class_to_idx,
        "architecture": "efficientnet_v2_s"
    }, file, indent=4)

pd.DataFrame(history).to_csv(
    HISTORY_PATH,
    index=False
)

# ==========================================
# 8. FINAL VALIDATION REPORT
# ==========================================

model.eval()

final_predictions = []
final_labels = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        final_predictions.extend(
            predictions.cpu().numpy()
        )

        final_labels.extend(
            labels.numpy()
        )

print("\n========== BEST VALIDATION RESULTS ==========")

print(
    classification_report(
        final_labels,
        final_predictions,
        target_names=classes,
        zero_division=0
    )
)

print("Best validation macro F1:", round(best_f1, 4))

print("\nSaved files:")
print(MODEL_PATH)
print(CLASSES_PATH)
print(HISTORY_PATH)

print("\nEfficientNetV2-S training completed.")
