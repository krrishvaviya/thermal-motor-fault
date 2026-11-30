
import os
import numpy as np
import pandas as pd

from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# --------------------------------------------------
# 1. LOAD DATASET MANIFEST
# --------------------------------------------------

manifest_path = "dataset_manifest.csv"

if not os.path.exists(manifest_path):
    raise FileNotFoundError(
        "dataset_manifest.csv not found. "
        "Run this script from your motor_project folder."
    )

df = pd.read_csv(manifest_path)

required = ["original_filename", "condition", "class", "split"]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing column in manifest: {col}")

# --------------------------------------------------
# 2. FIND ORIGINAL IMAGE
# --------------------------------------------------

def find_image(row):
    # First try the path recorded in the manifest
    if "original_path" in row.index:
        path = str(row["original_path"])
        if os.path.isfile(path):
            return path

    # Otherwise search in the original dataset folder
    root = os.path.join(
        "raw_download",
        "Induction Motor-Thermal Images"
    )

    filename = str(row["original_filename"])
    condition = str(row["condition"])

    possible = os.path.join(root, condition, filename)

    if os.path.isfile(possible):
        return possible

    # Search recursively as a fallback
    for current_root, dirs, files in os.walk(root):
        if filename in files:
            return os.path.join(current_root, filename)

    raise FileNotFoundError(f"Image not found: {filename}")


# --------------------------------------------------
# 3. EXTRACT SIMPLE IMAGE STATISTICS
# --------------------------------------------------

def extract_features(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((96, 96))

    arr = np.asarray(image, dtype=np.float32) / 255.0

    features = []

    # Overall RGB mean and standard deviation
    for channel in range(3):
        channel_data = arr[:, :, channel]
        features.append(channel_data.mean())
        features.append(channel_data.std())

    # Average RGB values in a 3 x 3 grid
    for row in range(3):
        for col in range(3):
            region = arr[
                row * 32:(row + 1) * 32,
                col * 32:(col + 1) * 32
            ]

            for channel in range(3):
                features.append(region[:, :, channel].mean())

    return features


# --------------------------------------------------
# 4. EXTRACT FEATURES FROM ALL IMAGES
# --------------------------------------------------

print("\nExtracting image statistics...")

X = []
records = []

for _, row in df.iterrows():
    path = find_image(row)

    X.append(extract_features(path))

    records.append({
        "class": row["class"],
        "split": row["split"],
        "condition": row["condition"],
        "filename": row["original_filename"]
    })

X = np.array(X)
data = pd.DataFrame(records)

print("Images processed:", len(data))
print("Features per image:", X.shape[1])

# --------------------------------------------------
# 5. USE THE EXISTING TRAIN / TEST SPLIT
# --------------------------------------------------

train_mask = data["split"].astype(str).str.lower() == "train"
test_mask = data["split"].astype(str).str.lower() == "test"

X_train = X[train_mask]
X_test = X[test_mask]

y_train = data.loc[train_mask, "class"].astype(str)
y_test = data.loc[test_mask, "class"].astype(str)

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))

# --------------------------------------------------
# 6. MODEL A: LOGISTIC REGRESSION
# --------------------------------------------------

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=42)
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )
}

# --------------------------------------------------
# 7. TRAIN AND EVALUATE
# --------------------------------------------------

print("\n========== DATASET BIAS INVESTIGATION ==========")

for name, model in models.items():

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\n{name}")
    print("----------------------------------------")
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

print("\nInvestigation completed.")
