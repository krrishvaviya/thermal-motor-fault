import json
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE = Path(__file__).resolve().parent
TEST_DIR = BASE / "babol_dataset" / "test"
MODEL_PATH = BASE / "models" / "babol_resnet18_finetuned.pth"
CLASSES_PATH = BASE / "models" / "babol_finetuned_classes.json"
OUTPUT_DIR = BASE / "models"

PREDICTIONS_PATH = OUTPUT_DIR / "babol_finetuned_test_predictions.csv"
REPORT_PATH = OUTPUT_DIR / "babol_finetuned_classification_report.csv"
CONFUSION_PATH = OUTPUT_DIR / "babol_finetuned_confusion_matrix.csv"

BATCH_SIZE = 8
IMAGE_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Evaluation device:", device)

with CLASSES_PATH.open("r", encoding="utf-8") as f:
    classes = json.load(f)

weights = ResNet18_Weights.DEFAULT
mean = weights.transforms().mean
std = weights.transforms().std

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

test_ds = datasets.ImageFolder(TEST_DIR, transform=test_transform)

if test_ds.classes != classes:
    raise RuntimeError(
        f"Class mismatch. Model: {classes}, Dataset: {test_ds.classes}"
    )

if len(test_ds) != 54:
    raise RuntimeError(f"Expected 54 test images, found {len(test_ds)}")

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))

state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)
model = model.to(device)
model.eval()

all_labels = []
all_predictions = []
all_confidences = []
all_paths = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)

        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)

        confidences, predictions = probabilities.max(dim=1)

        all_labels.extend(labels.numpy().tolist())
        all_predictions.extend(predictions.cpu().numpy().tolist())
        all_confidences.extend(confidences.cpu().numpy().tolist())

accuracy = accuracy_score(all_labels, all_predictions)

print("\n========== BABOL TEST RESULTS ==========")
print("Test images:", len(test_ds))
print("Number of classes:", len(classes))
print(f"Test accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\nCLASSIFICATION REPORT")
report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

print(classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
))

with REPORT_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["class", "precision", "recall", "f1-score", "support"])

    for class_name in classes:
        row = report[class_name]
        writer.writerow([
            class_name,
            row["precision"],
            row["recall"],
            row["f1-score"],
            row["support"]
        ])

matrix = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(classes)))
)

with CONFUSION_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Actual / Predicted"] + classes)

    for class_name, row in zip(classes, matrix):
        writer.writerow([class_name] + row.tolist())

with PREDICTIONS_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "image_path",
        "actual_class",
        "predicted_class",
        "confidence",
        "correct"
    ])

    for (path, actual), predicted, confidence in zip(
        test_ds.samples,
        all_predictions,
        all_confidences
    ):
        writer.writerow([
            str(Path(path).relative_to(BASE)),
            classes[actual],
            classes[predicted],
            round(confidence, 6),
            actual == predicted
        ])

print("\nEvaluation files saved:")
print(PREDICTIONS_PATH)
print(REPORT_PATH)
print(CONFUSION_PATH)
