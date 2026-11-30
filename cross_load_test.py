
import os
import numpy as np
import pandas as pd

from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("dataset_manifest.csv")

load_mapping = {
    "CFL": "Full Load",
    "HFL": "Full Load",
    "CML": "Medium Load",
    "HML": "Medium Load",
    "CNL": "No Load",
    "HNL": "No Load"
}


def find_image(row):
    path = str(row["original_path"])

    if os.path.isfile(path):
        return path

    root = os.path.join(
        "raw_download",
        "Induction Motor-Thermal Images"
    )

    filename = str(row["original_filename"])

    for current_root, dirs, files in os.walk(root):
        if filename in files:
            return os.path.join(current_root, filename)

    raise FileNotFoundError(filename)


def extract_features(path):
    image = Image.open(path).convert("L")
    image = image.resize((96, 96))

    arr = np.asarray(image, dtype=np.float32) / 255.0

    features = [arr.mean(), arr.std()]

    for r in range(3):
        for c in range(3):
            region = arr[
                r * 32:(r + 1) * 32,
                c * 32:(c + 1) * 32
            ]

            features.extend([
                region.mean(),
                region.std()
            ])

    return features


print("Extracting grayscale features...")

X = []
records = []

for _, row in df.iterrows():
    condition = str(row["condition"])

    X.append(extract_features(find_image(row)))

    records.append({
        "class": str(row["class"]),
        "load": load_mapping[condition],
        "condition": condition
    })

X = np.array(X)
data = pd.DataFrame(records)

print("\n========== CROSS-LOAD GENERALIZATION ==========")

loads = ["Full Load", "Medium Load", "No Load"]

for held_out_load in loads:

    train_mask = data["load"] != held_out_load
    test_mask = data["load"] == held_out_load

    X_train = X[train_mask]
    X_test = X[test_mask]

    y_train = data.loc[train_mask, "class"]
    y_test = data.loc[test_mask, "class"]

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=42)
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\nHeld-out load: {held_out_load}")
    print("----------------------------------------")
    print("Training images:", len(X_train))
    print("Testing images:", len(X_test))
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

print("\nCross-load experiment completed.")
