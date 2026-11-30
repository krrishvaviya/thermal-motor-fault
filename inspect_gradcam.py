
import cv2
import os
import numpy as np

folder = "gradcam_results"

files = [
    "CFL_FLIR0598",
    "CML_FLIR0549",
    "CNL_FLIR0470",
    "HFL_FLIR0882",
    "HML_FLIR0770",
    "HNL_FLIR0688"
]

print("\n========== GRAD-CAM HEATMAP INSPECTION ==========\n")

for name in files:

    path = os.path.join(folder, name + "_heatmap.jpg")

    if not os.path.exists(path):
        print("Missing:", path)
        continue

    image = cv2.imread(path)

    if image is None:
        print("Could not read:", path)
        continue

    # Convert heatmap to grayscale intensity
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape

    # Divide image into 9 regions
    regions = {
        "Top-left": gray[:h//3, :w//3],
        "Top-center": gray[:h//3, w//3:2*w//3],
        "Top-right": gray[:h//3, 2*w//3:],
        "Middle-left": gray[h//3:2*h//3, :w//3],
        "Middle-center": gray[h//3:2*h//3, w//3:2*w//3],
        "Middle-right": gray[h//3:2*h//3, 2*w//3:],
        "Bottom-left": gray[2*h//3:, :w//3],
        "Bottom-center": gray[2*h//3:, w//3:2*w//3],
        "Bottom-right": gray[2*h//3:, 2*w//3:]
    }

    total = gray.sum()

    print("\nImage:", name)

    if total == 0:
        print("Heatmap has no activation.")
        continue

    scores = {}

    for region, pixels in regions.items():
        scores[region] = pixels.sum() / total * 100

    for region, score in sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{region:15s}: {score:.2f}%")

print("\n========== INSPECTION COMPLETED ==========")
