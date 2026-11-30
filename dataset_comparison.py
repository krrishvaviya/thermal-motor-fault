
import os
import glob
import cv2
import numpy as np
import pandas as pd

base = "raw_download/Induction Motor-Thermal Images"

conditions = ["CFL", "CML", "CNL", "HFL", "HML", "HNL"]

results = []

for condition in conditions:

    folder = os.path.join(base, condition)

    files = glob.glob(
        os.path.join(folder, "**", "*.jpg"),
        recursive=True
    )

    files += glob.glob(
        os.path.join(folder, "**", "*.jpeg"),
        recursive=True
    )

    for path in files:

        image = cv2.imread(path)

        if image is None:
            continue

        height, width = image.shape[:2]

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        results.append({
            "condition": condition,
            "class": "corroded" if condition.startswith("C") else "healthy",
            "filename": os.path.basename(path),
            "width": width,
            "height": height,
            "mean_brightness": float(np.mean(gray)),
            "std_brightness": float(np.std(gray)),
            "min_brightness": int(np.min(gray)),
            "max_brightness": int(np.max(gray)),
            "mean_blue": float(np.mean(image[:, :, 0])),
            "mean_green": float(np.mean(image[:, :, 1])),
            "mean_red": float(np.mean(image[:, :, 2]))
        })

df = pd.DataFrame(results)

df.to_csv("dataset_comparison.csv", index=False)

print("\n========== DATASET COMPARISON ==========")

print("\nImage counts:")
print(df.groupby("condition").size())

print("\nAverage image statistics:")
print(
    df.groupby("condition")[
        ["width", "height", "mean_brightness",
         "std_brightness", "mean_blue",
         "mean_green", "mean_red"]
    ].mean().round(2)
)

print("\nClass comparison:")
print(
    df.groupby("class")[
        ["mean_brightness", "std_brightness",
         "mean_blue", "mean_green", "mean_red"]
    ].mean().round(2)
)

print("\nSaved: dataset_comparison.csv")
