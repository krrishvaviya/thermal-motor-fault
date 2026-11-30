
import os
import json
import time
import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

TEST_DIR = "dataset_reviewed/test"
MODEL_DIR = "models"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)

# ==========================================
# 2. LOAD CLASS INFORMATION
# ==========================================

with open(os.path.join(
    MODEL_DIR, "resnet18_classes.json"
)) as f:
    resnet_info = json.load(f)

with open(os.path.join(
    MODEL_DIR, "efficientnetv2_s_classes.json"
)) as f:
    efficientnet_info = json.load(f)

classes = resnet_info["classes"]

if classes != efficientnet_info["classes"]:
    raise ValueError("Model class names do not match.")

# ==========================================
# 3. TEST DATASET
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

if dataset.classes != classes:
    raise ValueError("Test dataset classes do not match models.")

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

print("Test images:", len(dataset))
print("Classes:", classes)

# ==========================================
# 4. LOAD RESNET18
# ==========================================

resnet = models.resnet18(weights=None)

resnet.fc = torch.nn.Linear(
    resnet.fc.in_features,
    len(classes)
)

resnet.load_state_dict(
    torch.load(
        os.path.join(MODEL_DIR, "resnet18_baseline.pth"),
        map_location=DEVICE,
        weights_only=True
    )
)

resnet = resnet.to(DEVICE)
resnet.eval()

# ==========================================
# 5. LOAD EFFICIENTNETV2-S
# ==========================================

efficientnet = models.efficientnet_v2_s(
    weights=None
)

efficientnet.classifier[1] = torch.nn.Linear(
    efficientnet.classifier[1].in_features,
    len(classes)
)

efficientnet.load_state_dict(
    torch.load(
        os.path.join(MODEL_DIR, "efficientnetv2_s.pth"),
        map_location=DEVICE,
        weights_only=True
    )
)

efficientnet = efficientnet.to(DEVICE)
efficientnet.eval()

print("\nBoth models loaded successfully.")

# ==========================================
# 6. EVALUATION FUNCTION
# ==========================================

def evaluate_model(model, model_name):

    predictions_all = []
    labels_all = []
    confidence_all = []

    total_time = 0
    total_images = 0

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)

            start = time.perf_counter()

            outputs = model(images)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            total_time += time.perf_counter() - start

            probabilities = torch.softmax(outputs, dim=1)

            confidence, predictions = probabilities.max(dim=1)

            predictions_all.extend(
                predictions.cpu().numpy()
            )

            confidence_all.extend(
                confidence.cpu().numpy()
            )

            labels_all.extend(labels.numpy())

            total_images += len(labels)

    accuracy = accuracy_score(
        labels_all, predictions_all
    )

    precision = precision_score(
        labels_all,
        predictions_all,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        labels_all,
        predictions_all,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        labels_all,
        predictions_all,
        average="macro",
        zero_division=0
    )

    print(f"\n========== {model_name} ==========")

    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"Macro F1:  {f1 * 100:.2f}%")

    print(
        "Average confidence:",
        f"{np.mean(confidence_all) * 100:.2f}%"
    )

    print(
        "Average inference time per image:",
        f"{(total_time / total_images) * 1000:.2f} ms"
    )

    print("\nClassification report:")

    print(classification_report(
        labels_all,
        predictions_all,
        target_names=classes,
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(
        labels_all,
        predictions_all
    ))

    return {
        "predictions": predictions_all,
        "labels": labels_all,
        "confidence": confidence_all,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "inference_ms": total_time / total_images * 1000
    }


# ==========================================
# 7. EVALUATE BOTH MODELS
# ==========================================

resnet_results = evaluate_model(
    resnet,
    "RESNET18"
)

efficientnet_results = evaluate_model(
    efficientnet,
    "EFFICIENTNETV2-S"
)

# ==========================================
# 8. CONDITION-WISE COMPARISON
# ==========================================

manifest = pd.read_csv("dataset_manifest.csv")

condition_map = dict(zip(
    manifest["original_filename"].astype(str),
    manifest["condition"].astype(str)
))

filenames = [
    os.path.basename(path)
    for path, label in dataset.samples
]

results_df = pd.DataFrame({
    "filename": filenames,
    "true_class": [
        classes[x] for x in resnet_results["labels"]
    ],
    "resnet_prediction": [
        classes[x] for x in resnet_results["predictions"]
    ],
    "resnet_confidence": resnet_results["confidence"],
    "efficientnet_prediction": [
        classes[x] for x in efficientnet_results["predictions"]
    ],
    "efficientnet_confidence": efficientnet_results["confidence"]
})

results_df["condition"] = results_df["filename"].map(
    condition_map
)

results_df["resnet_correct"] = (
    results_df["true_class"] ==
    results_df["resnet_prediction"]
)

results_df["efficientnet_correct"] = (
    results_df["true_class"] ==
    results_df["efficientnet_prediction"]
)

results_df.to_csv(
    "models/model_comparison_predictions.csv",
    index=False
)

print("\n========== CONDITION-WISE ACCURACY ==========")

for condition, group in results_df.groupby("condition"):

    print(f"\n{condition}")

    print(
        "ResNet18:",
        f"{group['resnet_correct'].mean() * 100:.2f}%"
    )

    print(
        "EfficientNetV2-S:",
        f"{group['efficientnet_correct'].mean() * 100:.2f}%"
    )

# ==========================================
# 9. FINAL COMPARISON TABLE
# ==========================================

comparison = pd.DataFrame([
    {
        "Model": "ResNet18",
        "Accuracy": resnet_results["accuracy"] * 100,
        "Precision": resnet_results["precision"] * 100,
        "Recall": resnet_results["recall"] * 100,
        "Macro F1": resnet_results["f1"] * 100,
        "Inference ms/image": resnet_results["inference_ms"]
    },
    {
        "Model": "EfficientNetV2-S",
        "Accuracy": efficientnet_results["accuracy"] * 100,
        "Precision": efficientnet_results["precision"] * 100,
        "Recall": efficientnet_results["recall"] * 100,
        "Macro F1": efficientnet_results["f1"] * 100,
        "Inference ms/image": efficientnet_results["inference_ms"]
    }
])

print("\n========== FINAL MODEL COMPARISON ==========")
print(comparison.round(2).to_string(index=False))

comparison.to_csv(
    "models/model_comparison_summary.csv",
    index=False
)

print("\nSaved:")
print("models/model_comparison_predictions.csv")
print("models/model_comparison_summary.csv")

print("\nModel comparison completed.")
