
import os
import csv
import hashlib
import shutil
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE = Path(__file__).resolve().parent

RAW = BASE / "raw_download" / "Induction Motor-Thermal Images"

OUT = BASE / "dataset_reviewed"
MANIFEST = BASE / "dataset_manifest.csv"

# Original dataset conditions
CONDITIONS = {
    "CFL": {"class": "corroded", "load": "full"},
    "CML": {"class": "corroded", "load": "medium"},
    "CNL": {"class": "corroded", "load": "no"},
    "HFL": {"class": "healthy", "load": "full"},
    "HML": {"class": "healthy", "load": "medium"},
    "HNL": {"class": "healthy", "load": "no"},
}

EXPECTED_COUNTS = {
    "CFL": 49,
    "CML": 79,
    "CNL": 76,
    "HFL": 112,
    "HML": 82,
    "HNL": 90,
}

# ==========================================
# 2. SAFETY CHECKS
# ==========================================

if not RAW.exists():
    raise FileNotFoundError(
        f"Original dataset folder not found: {RAW}"
    )

if OUT.exists() or MANIFEST.exists():
    raise FileExistsError(
        "dataset_reviewed or dataset_manifest.csv already exists. "
        "Rename or back up these outputs before running again. "
        "Nothing has been overwritten."
    )

print("Starting dataset verification...\n")

# ==========================================
# 3. COLLECT AND VERIFY IMAGES
# ==========================================

records = []
hash_locations = {}
errors = []

for condition, info in CONDITIONS.items():

    folder = RAW / condition

    if not folder.exists():
        errors.append(f"Missing folder: {condition}")
        continue

    images = sorted(
        [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ".jpg"
        ],
        key=lambda p: int(
            ''.join(filter(str.isdigit, p.stem)) or 0
        )
    )

    print(f"{condition}: {len(images)} images")

    if len(images) != EXPECTED_COUNTS[condition]:
        errors.append(
            f"{condition}: expected {EXPECTED_COUNTS[condition]}, "
            f"found {len(images)}"
        )

    for image_path in images:

        # Verify image filename pattern
        if not image_path.stem.upper().startswith("FLIR"):
            errors.append(f"Unexpected filename: {image_path.name}")
            continue

        # Calculate SHA256 to detect exact duplicates
        sha = hashlib.sha256(image_path.read_bytes()).hexdigest()

        if sha in hash_locations:
            errors.append(
                f"Duplicate image detected: {image_path}\n"
                f"  Previously found: {hash_locations[sha]}"
            )
        else:
            hash_locations[sha] = image_path

        records.append({
            "path": image_path,
            "condition": condition,
            "class": info["class"],
            "load": info["load"],
            "sha256": sha
        })

if errors:
    print("\nDATASET VERIFICATION FAILED:")
    for error in errors:
        print("-", error)

    raise SystemExit(
        "\nCorrect the reported issue before creating the dataset."
    )

if len(records) != 488:
    raise SystemExit(
        f"Expected 488 images, found {len(records)}. Stopping."
    )

print("\nAll 488 images verified.")
print("No exact duplicate files detected.")

# ==========================================
# 4. CREATE CONTIGUOUS DATA SPLITS
# ==========================================

splits = {}

for condition in CONDITIONS:

    group = [
        r for r in records
        if r["condition"] == condition
    ]

    # Images remain in filename order.
    n = len(group)

    train_end = int(0.70 * n)
    val_end = int(0.85 * n)

    splits[condition] = {
        "train": group[:train_end],
        "val": group[train_end:val_end],
        "test": group[val_end:]
    }

# ==========================================
# 5. COPY IMAGES TO NEW DATASET
# ==========================================

manifest_rows = []

for condition, condition_splits in splits.items():

    for split, images in condition_splits.items():

        for record in images:

            destination_folder = (
                OUT / split / record["class"]
            )

            destination_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            output_name = (
                f"{condition}_{record['path'].name}"
            )

            destination = destination_folder / output_name

            shutil.copy2(record["path"], destination)

            manifest_rows.append({
                "original_filename": record["path"].name,
                "condition": record["condition"],
                "class": record["class"],
                "load": record["load"],
                "split": split,
                "original_path": str(record["path"]),
                "output_path": str(destination),
                "sha256": record["sha256"]
            })

# ==========================================
# 6. SAVE DATASET MANIFEST
# ==========================================

fields = [
    "original_filename",
    "condition",
    "class",
    "load",
    "split",
    "original_path",
    "output_path",
    "sha256"
]

with open(MANIFEST, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=fields)

    writer.writeheader()
    writer.writerows(manifest_rows)

# ==========================================
# 7. FINAL REPORT
# ==========================================

print("\n========== FINAL DATASET REPORT ==========")

for split in ["train", "val", "test"]:

    healthy = len(splits["HFL"][split]) + \
              len(splits["HML"][split]) + \
              len(splits["HNL"][split])

    corroded = len(splits["CFL"][split]) + \
               len(splits["CML"][split]) + \
               len(splits["CNL"][split])

    print(f"\n{split.upper()}")
    print(f"Healthy : {healthy}")
    print(f"Corroded: {corroded}")
    print(f"Total   : {healthy + corroded}")

print("\nOriginal condition breakdown:")

for condition in CONDITIONS:
    print(
        condition,
        "->",
        "train:", len(splits[condition]["train"]),
        "val:", len(splits[condition]["val"]),
        "test:", len(splits[condition]["test"])
    )

print("\nTotal images:", len(manifest_rows))
print("Manifest:", MANIFEST)
print("Dataset:", OUT)

print("\nDATASET PREPARATION COMPLETED SUCCESSFULLY.")