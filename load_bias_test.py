
import os
import numpy as np
import pandas as pd

from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("dataset_manifest.csv")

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

            features.extend([region.mean(), region.std()])

    return features


load_mapping = {
    "CFL": "Full Load",
    "HFL": "Full Load",
    "CML": "Medium Load",
    "HML": "Medium Load",
    "CNL": "No Load",
    "HNL": "No Load"
}

X = []
records = []

print("Extracting features...")

for _, row in df.iterrows():
    condition = str(row["condition"])

    X.append(extract_features(find_image(row)))

    records.append({
        "class": str(row["class"]),
        "split": str(row["split"]).lower(),
        "condition": condition,
        "load": load_mapping.get(condition)
    })

X = np.array(X)
data = pd.DataFrame(records)

print("\n========== LOAD-WISE GRAYSCALE TEST ==========")

for load in ["Full Load", "Medium Load", "No Load"]:

    subset_indices = np.where(data["load"].values == load)[0]

    subset = data.iloc[subset_indices]
    subset_X = X[subset_indices]

    train = subset["split"].values == "train"
    test = subset["split"].values == "test"

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=42)
    )

    model.fit(subset_X[train], subset.loc[train, "class"])

    predictions = model.predict(subset_X[test])

    accuracy = accuracy_score(
        subset.loc[test, "class"],
        predictions
    )

    print(f"\n{load}")
    print("------------------------------")
    print("Test images:", test.sum())
    print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nLoad-wise test completed.")
