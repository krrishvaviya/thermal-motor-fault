
import os
import cv2

from detector import FaultDetector

detector = FaultDetector()

images = [
    "dataset_reviewed/test/corroded/CFL_FLIR0598.jpg",
    "dataset_reviewed/test/corroded/CML_FLIR0549.jpg",
    "dataset_reviewed/test/corroded/CNL_FLIR0470.jpg",
    "dataset_reviewed/test/healthy/HFL_FLIR0882.jpg",
    "dataset_reviewed/test/healthy/HML_FLIR0770.jpg",
    "dataset_reviewed/test/healthy/HNL_FLIR0688.jpg"
]

print("\n========== ORIGINAL vs FLIPPED IMAGE TEST ==========\n")

for path in images:

    if not os.path.exists(path):
        print("Missing:", path)
        continue

    image = cv2.imread(path)

    original_label, original_conf = detector.classify(image)

    flipped = cv2.flip(image, 1)

    flipped_label, flipped_conf = detector.classify(flipped)

    changed = original_label != flipped_label

    print("\nImage:", os.path.basename(path))

    print(
        f"Original: {original_label} "
        f"({original_conf:.2%})"
    )

    print(
        f"Flipped : {flipped_label} "
        f"({flipped_conf:.2%})"
    )

    print("Prediction changed:", changed)

print("\n========== TEST COMPLETED ==========")
