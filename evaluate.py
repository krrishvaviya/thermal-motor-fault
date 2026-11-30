
import csv
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

BASE = Path(__file__).resolve().parent

TEST_DIR = BASE / "dataset_reviewed" / "test"
MODEL_PATH = BASE / "models" / "resnet18_baseline.pth"
CLASSES_PATH = BASE / "models" / "resnet18_classes.json"
MANIFEST_PATH = BASE / "dataset_manifest.csv"

OUTPUT_PATH = BASE / "models" / "test_predictions.csv"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Evaluation device:", device)

# ==========================================
# 2. CHECK FILES
# ==========================================

for path in [TEST_DIR, MODEL_PATH, CLASSES_PATH, MANIFEST_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")

# ==========================================
# 3. LOAD CLASS INFORMATION
# ==========================================

with open(CLASSES_PATH, "r") as f:
    class_info = json.load(f)

classes = class_info["classes"]

print("Classes:", classes)

# ==========================================
# 4. LOAD TEST DATA
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

test_ds = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

if test_ds.classes != classes:
    raise ValueError(
        f"Class mismatch: {test_ds.classes} vs {classes}"
    )

test_dl = DataLoader(
    test_ds,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

print("Test images:", len(test_ds))

# ==========================================
# 5. LOAD ORIGINAL CONDITION INFORMATION
# ==========================================

def normalize_path(path):
    return os.path.normcase(os.path.abspath(path))

condition_map = {}

with open(MANIFEST_PATH, "r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        if row["split"] == "test":
            condition_map[
                normalize_path(row["output_path"])
            ] = row["condition"]

# ==========================================
# 6. LOAD TRAINED RESNET18
# ==========================================

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model = model.to(device)
model.eval()

# ==========================================
# 7. PREDICT TEST IMAGES
# ==========================================

actual = []
predicted = []
results = []

with torch.no_grad():

    for index, (images, labels) in enumerate(test_dl):

        images = images.to(device)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, prediction = probabilities.max(dim=1)

        true_label = labels.item()
        predicted_label = prediction.item()

        image_path = test_ds.samples[index][0]

        condition = condition_map.get(
            normalize_path(image_path),
            "UNKNOWN"
        )

        actual.append(true_label)
        predicted.append(predicted_label)

        results.append({
            "filename": os.path.basename(image_path),
            "condition": condition,
            "actual": classes[true_label],
            "predicted": classes[predicted_label],
            "confidence": round(confidence.item(), 4),
            "correct": true_label == predicted_label
        })

# ==========================================
# 8. OVERALL TEST RESULTS
# ==========================================

print("\n========== FINAL TEST RESULTS ==========")

accuracy = accuracy_score(actual, predicted)

precision = precision_score(
    actual, predicted, average="macro", zero_division=0
)

recall = recall_score(
    actual, predicted, average="macro", zero_division=0
)

f1 = f1_score(
    actual, predicted, average="macro", zero_division=0
)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"Macro F1 : {f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        actual,
        predicted,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )
)

print("Confusion Matrix:")
print(
    confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(classes)))
    )
)

# ==========================================
# 9. PERFORMANCE BY ORIGINAL CONDITION
# ==========================================

print("\n========== CONDITION-WISE RESULTS ==========")

for condition in ["CFL", "CML", "CNL", "HFL", "HML", "HNL"]:

    subset = [
        row for row in results
        if row["condition"] == condition
    ]

    if not subset:
        print(condition, ": No images found")
        continue

    correct = sum(row["correct"] for row in subset)

    condition_accuracy = correct / len(subset)

    print(
        f"{condition}: "
        f"{correct}/{len(subset)} correct "
        f"({condition_accuracy:.2%})"
    )

# ==========================================
# 10. SAVE INDIVIDUAL PREDICTIONS
# ==========================================

with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filename",
            "condition",
            "actual",
            "predicted",
            "confidence",
            "correct"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nPredictions saved to:", OUTPUT_PATH)
print("\nTEST EVALUATION COMPLETED.")
