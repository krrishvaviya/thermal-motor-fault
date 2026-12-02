from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

main = Path("raw_download/Babol_Main_Extracted")
gt = Path("raw_download/Babol_GT_Extracted/Subset_40_Thermal_GT")
out = Path("review_images")
out.mkdir(exist_ok=True)

masks = sorted(gt.glob("*.tiff"))

if len(masks) != 40:
    raise ValueError(f"Expected 40 masks, found {len(masks)}")

thermal = []
grayscale = []
binary = []
overlays = []

for mf in masks:
    matches = list(main.rglob(mf.stem + ".bmp"))

    if len(matches) != 1:
        raise ValueError(f"Image matching problem: {mf.name}, matches={len(matches)}")

    image = Image.open(matches[0]).convert("RGB")
    mask = Image.open(mf).convert("L")

    im = np.array(image)
    m = np.array(mask)

    thermal.append((mf.stem, matches[0].parent.name, image))
    grayscale.append((mf.stem, matches[0].parent.name, mask))

    binary_mask = Image.fromarray(
        ((m > 127) * 255).astype(np.uint8)
    )
    binary.append((mf.stem, matches[0].parent.name, binary_mask))

    alpha = np.clip(m.astype(float) / 255, 0, 0.55)
    red = np.array([255, 0, 0])
    blended = (
        im * (1 - alpha[:, :, None]) +
        red * alpha[:, :, None]
    ).astype(np.uint8)

    overlays.append((
        mf.stem,
        matches[0].parent.name,
        Image.fromarray(blended)
    ))

def make_sheet(items, filename, title):
    cols = 5
    rows = 8
    tile_w = 240
    tile_h = 210
    header = 45

    sheet = Image.new(
        "RGB",
        (cols * tile_w, header + rows * tile_h),
        "white"
    )

    draw = ImageDraw.Draw(sheet)
    draw.text((15, 12), title, fill="black")

    for i, (name, folder, img) in enumerate(items):
        x = (i % cols) * tile_w
        y = header + (i // cols) * tile_h

        img = img.convert("RGB").resize((240, 180))
        sheet.paste(img, (x, y))

        draw.text(
            (x + 5, y + 183),
            f"{name} | {folder}",
            fill="black"
        )

    sheet.save(out / filename, quality=95)
    print("Created:", out / filename)

make_sheet(thermal, "01_thermal_images.jpg", "Original thermal images")
make_sheet(grayscale, "02_grayscale_masks.jpg", "Original grayscale masks")
make_sheet(binary, "03_binary_masks.jpg", "Binary masks - threshold 127")
make_sheet(overlays, "04_red_overlays.jpg", "Thermal images + ground-truth masks")

print("\nSUCCESS: All 40 samples processed.")
print("Review folder:", out.resolve())
