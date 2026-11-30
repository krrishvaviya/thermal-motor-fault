
import os
import glob
import cv2
import matplotlib.pyplot as plt

base = "raw_download/Induction Motor-Thermal Images"

samples = {
    "CFL": ["FLIR0550", "FLIR0598"],
    "CML": ["FLIR0471", "FLIR0549"],
    "CNL": ["FLIR0395", "FLIR0470"],
    "HFL": ["FLIR0771", "FLIR0882"],
    "HML": ["FLIR0689", "FLIR0770"],
    "HNL": ["FLIR0599", "FLIR0688"]
}

if not os.path.isdir(base):
    print("Dataset folder not found:", os.path.abspath(base))
    raise SystemExit

fig, axes = plt.subplots(6, 2, figsize=(12, 20))

for row, (condition, image_ids) in enumerate(samples.items()):

    for col, image_id in enumerate(image_ids):

        folder = os.path.join(base, condition)

        # Search for the image with or without a condition prefix
        matches = glob.glob(
            os.path.join(folder, "**", "*" + image_id + "*.jpg"),
            recursive=True
        )

        if not matches:
            matches = glob.glob(
                os.path.join(folder, "**", "*" + image_id + "*.jpeg"),
                recursive=True
            )

        if not matches:
            axes[row, col].set_title("Missing: " + image_id)
            axes[row, col].axis("off")
            print("NOT FOUND:", condition, image_id)
            continue

        path = matches[0]

        image = cv2.imread(path)

        if image is None:
            axes[row, col].set_title("Cannot read: " + image_id)
            axes[row, col].axis("off")
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        axes[row, col].imshow(image)
        axes[row, col].set_title(condition + " - " + os.path.basename(path))
        axes[row, col].axis("off")

plt.tight_layout()

plt.savefig(
    "dataset_contact_sheet.png",
    dpi=150,
    bbox_inches="tight"
)

print("\nContact sheet saved: dataset_contact_sheet.png")

plt.show()
