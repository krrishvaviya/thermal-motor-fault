import json
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


class FaultDetector:
    def __init__(self, model_path='model.pth', classes_path='classes.json'):
        self.classes = json.load(open(classes_path))
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(self.classes))
        m.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model = m.to(self.device).eval()
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])

    def classify(self, frame_bgr):
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        x = self.tf(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            p = torch.softmax(self.model(x), dim=1)[0]
        i = int(p.argmax())
        return self.classes[i], float(p[i])

    def analyze(self, frame_bgr, tmin=20, tmax=120):
        label, conf = self.classify(frame_bgr)
        spot = find_hotspot(frame_bgr)
        zone, temp = 'unknown', float(tmin)
        if spot:
            zone = zone_name(spot['motor'], spot['hot'])
            temp = tmin + spot['peak'] / 255 * (tmax - tmin)
        return {'label': label, 'conf': conf, 'fault': label != 'healthy',
                'spot': spot, 'zone': zone, 'temp': temp}


def find_hotspot(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    mx, my, mw, mh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    roi = gray[my:my + mh, mx:mx + mw]
    peak = int(roi.max())
    hot = (roi >= 0.92 * peak).astype(np.uint8) * 255
    hc, _ = cv2.findContours(hot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not hc:
        return None
    hx, hy, hw, hh = cv2.boundingRect(max(hc, key=cv2.contourArea))
    return {'motor': (mx, my, mw, mh), 'hot': (hx + mx, hy + my, hw, hh), 'peak': peak}


def zone_name(motor, hot):
    mx, my, mw, mh = motor
    frac = (hot[0] + hot[2] / 2 - mx) / mw
    if frac < 0.25:
        return 'Left end bearing / end cover'
    if frac > 0.75:
        return 'Right end bearing / shaft side'
    return 'Stator winding / motor body'


def draw(frame_bgr, r):
    out = frame_bgr.copy()
    color = (0, 0, 255) if r['fault'] else (0, 200, 0)
    if r['spot']:
        x, y, w, h = r['spot']['motor']
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 1)
        x, y, w, h = r['spot']['hot']
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 2)
    label, conf, zone, temp = r['label'], r['conf'], r['zone'], r['temp']
    cv2.putText(out, f'{label.upper()} {conf:.0%}', (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    if r['fault']:
        cv2.putText(out, f'{zone} ~{temp:.0f} C', (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out