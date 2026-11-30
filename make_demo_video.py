import cv2
import glob

out = None
for cls in ['healthy', 'corroded']:
    for p in sorted(glob.glob(f'dataset/test/{cls}/*'))[:10]:
        img = cv2.imread(p)
        if img is None:
            continue
        img = cv2.resize(img, (640, 480))
        if out is None:
            out = cv2.VideoWriter('demo_video.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
        for _ in range(15):
            out.write(img)
out.release()
print('saved demo_video.mp4')