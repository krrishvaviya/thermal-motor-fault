
import os
import numpy as np
import pandas as pd

from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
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


def extract_grayscale_features(path):
    image = Image.open(path).convert("L")
    image = image.resize((96, 96))

    arr = np.asarray(image, dtype=np.float32) / 255.0

    features = [
        arr.mean(),
        arr.std(),
        arr.min(),
        arr.max()
    ]

    # Divide image into 3 x 3 regions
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
    X.append(extract_grayscale_features(find_image(row)))

    records.append({
        "class": row["class"],
        "split": row["split"]
    })

X = np.array(X)
data = pd.DataFrame(records)

train = data["split"].astype(str).str.lower() == "train"
test = data["split"].astype(str).str.lower() == "test"

X_train = X[train]
X_test = X[test]

y_train = data.loc[train, "class"].astype(str)
y_test = data.loc[test, "class"].astype(str)

models = {
    "Grayscale Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=42)
    ),
    "Grayscale Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )
}

print("\n========== GRAYSCALE BIAS TEST ==========")

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\n{name}")
    print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nGrayscale investigation completed.")
