
import cv2
import glob
import random

random.seed(42)

healthy = sorted(glob.glob("dataset/test/healthy/*"))
corroded = sorted(glob.glob("dataset/test/corroded/*"))

healthy = healthy[:10]
corroded = corroded[:10]

images = [
    (p, "healthy") for p in healthy
] + [
    (p, "corroded") for p in corroded
]

random.shuffle(images)

out = cv2.VideoWriter(
    "mixed_demo_video.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    10,
    (640, 480)
)

for path, label in images:

    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.resize(img, (640, 480))

    for _ in range(15):
        out.write(img)

out.release()

print("Mixed-order demo video created.")
print("Healthy images:", len(healthy))
print("Corroded images:", len(corroded))
print("Total images:", len(images))
