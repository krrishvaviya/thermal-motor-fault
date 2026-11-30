
import os
import cv2
import pandas as pd

from detector import FaultDetector

# Initialize trained model
detector = FaultDetector()

# Output folder
output_dir = "gradcam_results"
os.makedirs(output_dir, exist_ok=True)

# Test images to inspect
test_images = [
    "dataset_reviewed/test/corroded/CFL_FLIR0598.jpg",
    "dataset_reviewed/test/corroded/CML_FLIR0549.jpg",
    "dataset_reviewed/test/corroded/CNL_FLIR0470.jpg",
    "dataset_reviewed/test/healthy/HFL_FLIR0882.jpg",
    "dataset_reviewed/test/healthy/HML_FLIR0770.jpg",
    "dataset_reviewed/test/healthy/HNL_FLIR0688.jpg"
]

results = []

for image_path in test_images:

    if not os.path.exists(image_path):
        print("Image not found:", image_path)
        continue

    frame = cv2.imread(image_path)

    if frame is None:
        print("Could not read:", image_path)
        continue

    result = detector.generate_gradcam(frame)

    # Save original image
    filename = os.path.basename(image_path)

    cv2.imwrite(
        os.path.join(output_dir, filename),
        frame
    )

    # Save Grad-CAM overlay
    overlay_name = (
        os.path.splitext(filename)[0] + "_gradcam.jpg"
    )

    cv2.imwrite(
        os.path.join(output_dir, overlay_name),
        result["overlay"]
    )

    # Save heatmap
    heatmap_name = (
        os.path.splitext(filename)[0] + "_heatmap.jpg"
    )

    cv2.imwrite(
        os.path.join(output_dir, heatmap_name),
        result["heatmap"]
    )

    results.append({
        "image": filename,
        "prediction": result["label"],
        "confidence": result["confidence"]
    })

    print(
        filename,
        "->",
        result["label"],
        f"({result['confidence']:.2%})"
    )

# Save summary
pd.DataFrame(results).to_csv(
    os.path.join(output_dir, "gradcam_summary.csv"),
    index=False
)

print("\nGrad-CAM generation completed.")
print("Results saved in:", output_dir)
