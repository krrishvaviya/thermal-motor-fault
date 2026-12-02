
import json

import cv2
import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms


class FaultDetector:

    def __init__(
        self,
        model_path='models/resnet18_baseline.pth',
        classes_path='models/resnet18_classes.json'
    ):

        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )

        # Load class names
        with open(classes_path, 'r') as f:
            class_data = json.load(f)

        if isinstance(class_data, dict):
            self.classes = class_data['classes']
        else:
            self.classes = class_data

        # Load ResNet18 architecture
        self.model = models.resnet18(weights=None)

        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            len(self.classes)
        )

        try:
            state_dict = torch.load(
                model_path,
                map_location=self.device,
                weights_only=True
            )
        except TypeError:
            state_dict = torch.load(
                model_path,
                map_location=self.device
            )

        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Image preprocessing used during model training
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

        print("Fault detector loaded successfully.")
        print("Classes:", self.classes)
        print("Device:", self.device)

    def prepare_image(self, frame_bgr):

        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input image is empty.")

        img = Image.fromarray(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        )

        return self.tf(img).unsqueeze(0).to(self.device)

    def classify(self, frame_bgr):
        """Classify an image as healthy or corroded."""

        x = self.prepare_image(frame_bgr)

        with torch.no_grad():
            output = self.model(x)
            probabilities = torch.softmax(output, dim=1)[0]

        index = int(probabilities.argmax())

        return (
            str(self.classes[index]).lower(),
            float(probabilities[index].detach().cpu().item())
        )

    def generate_gradcam(self, frame_bgr):
        """
        Generate Grad-CAM for the predicted class.

        Also calculate visual-attention measurements.

        These measurements describe model attention.
        They do not establish physical fault location,
        fault severity or actual temperature.
        """

        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input image is empty.")

        activations = {}
        gradients = {}

        target_layer = self.model.layer4[-1]

        def forward_hook(module, inputs, output):

            activations['value'] = output

            output.register_hook(
                lambda grad: gradients.update({
                    'value': grad
                })
            )

        handle = target_layer.register_forward_hook(
            forward_hook
        )

        try:

            x = self.prepare_image(frame_bgr)

            self.model.zero_grad()

            output = self.model(x)

            probabilities = torch.softmax(
                output,
                dim=1
            )[0]

            predicted_index = int(
                probabilities.argmax()
            )

            predicted_label = str(
                self.classes[predicted_index]
            ).lower()

            score = output[0, predicted_index]

            score.backward()

            feature_maps = activations['value']
            grads = gradients['value']

            # Calculate Grad-CAM channel weights
            weights = grads.mean(
                dim=(2, 3),
                keepdim=True
            )

            cam = (weights * feature_maps).sum(dim=1)

            cam = torch.relu(cam)

            cam = cam[0].detach().cpu().numpy()

            # Normalize CAM
            cam -= cam.min()

            if cam.max() > 0:
                cam /= cam.max()

            height, width = frame_bgr.shape[:2]

            heatmap = cv2.resize(
                cam,
                (width, height)
            )

            # --------------------------------------------------
            # VISUAL ATTENTION ANALYSIS
            # --------------------------------------------------

            # Project-defined visualization threshold
            attention_threshold = 0.60

            attention_mask = (
                heatmap >= attention_threshold
            )

            highlighted_area_percentage = float(
                attention_mask.mean() * 100
            )

            # Strongest attention location
            strongest_y, strongest_x = np.unravel_index(
                np.argmax(heatmap),
                heatmap.shape
            )

            mean_attention_intensity = float(
                heatmap.mean()
            )

            # Approximate attention bounding box
            mask_uint8 = (
                attention_mask.astype(np.uint8) * 255
            )

            contours, _ = cv2.findContours(
                mask_uint8,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            attention_box = None

            if contours:

                x_box, y_box, w_box, h_box = (
                    cv2.boundingRect(
                        max(
                            contours,
                            key=cv2.contourArea
                        )
                    )
                )

                attention_box = (
                    int(x_box),
                    int(y_box),
                    int(w_box),
                    int(h_box)
                )

            # --------------------------------------------------
            # HEATMAP GENERATION
            # --------------------------------------------------

            heatmap_uint8 = np.uint8(
                255 * heatmap
            )

            colored_heatmap = cv2.applyColorMap(
                heatmap_uint8,
                cv2.COLORMAP_JET
            )

            # --------------------------------------------------
            # OVERLAY GENERATION
            # --------------------------------------------------

            overlay = cv2.addWeighted(
                frame_bgr,
                0.55,
                colored_heatmap,
                0.45,
                0
            )

            # Mark strongest attention point
            cv2.circle(
                overlay,
                (
                    int(strongest_x),
                    int(strongest_y)
                ),
                7,
                (255, 255, 255),
                -1
            )

            # Draw attention bounding box
            if attention_box is not None:

                bx, by, bw, bh = attention_box

                cv2.rectangle(
                    overlay,
                    (bx, by),
                    (bx + bw, by + bh),
                    (255, 255, 255),
                    2
                )

            return {

                'label': predicted_label,

                'confidence': float(
                    probabilities[predicted_index]
                    .detach()
                    .cpu()
                    .item()
                ),

                'heatmap': colored_heatmap,

                'overlay': overlay,

                'highlighted_area_percentage': (
                    highlighted_area_percentage
                ),

                'strongest_attention_point': (
                    int(strongest_x),
                    int(strongest_y)
                ),

                'mean_attention_intensity': (
                    mean_attention_intensity
                ),

                'attention_box': attention_box

            }

        finally:

            handle.remove()

            self.model.zero_grad()

    def analyze(self, frame_bgr):
        """
        Analyse an image.

        The hotspot score is grayscale image intensity
        from 0 to 255.

        It is NOT an actual temperature measurement.
        """

        label, conf = self.classify(frame_bgr)

        spot = find_hotspot(frame_bgr)

        zone = 'Not identified'

        relative_intensity = None

        if spot:

            zone = zone_name(
                spot['motor'],
                spot['hot']
            )

            relative_intensity = spot['peak']

        return {

            'label': label,

            'conf': conf,

            'fault': label != 'healthy',

            'spot': spot,

            'zone': zone,

            'relative_intensity': relative_intensity

        }


def find_hotspot(frame_bgr):
    """
    Identify the brightest region in a thermal-looking image.

    This is image-based detection, not calibrated thermography.
    """

    if frame_bgr is None or frame_bgr.size == 0:
        return None

    gray = cv2.cvtColor(
        frame_bgr,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    _, mask = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    cnts, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not cnts:
        return None

    mx, my, mw, mh = cv2.boundingRect(
        max(cnts, key=cv2.contourArea)
    )

    if mw <= 0 or mh <= 0:
        return None

    roi = gray[
        my:my + mh,
        mx:mx + mw
    ]

    if roi.size == 0:
        return None

    peak = int(roi.max())

    hot = (
        (roi >= 0.92 * peak).astype(np.uint8) * 255
    )

    hc, _ = cv2.findContours(
        hot,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not hc:
        return None

    hx, hy, hw, hh = cv2.boundingRect(
        max(hc, key=cv2.contourArea)
    )

    return {

        'motor': (mx, my, mw, mh),

        'hot': (
            hx + mx,
            hy + my,
            hw,
            hh
        ),

        'peak': peak

    }


def zone_name(motor, hot):
    """
    Return an approximate image region.

    Never interpret this as a physical motor component.
    """

    mx, my, mw, mh = motor

    if mw <= 0:
        return 'Unknown image region'

    hot_center_x = hot[0] + hot[2] / 2

    frac = (hot_center_x - mx) / mw

    if frac < 0.25:
        return 'Left image region'

    if frac > 0.75:
        return 'Right image region'

    return 'Central image region'


def draw(frame_bgr, result):
    """Draw classification and approximate hotspot region."""

    out = frame_bgr.copy()

    color = (
        (0, 0, 255)
        if result['fault']
        else (0, 200, 0)
    )

    if result['spot']:

        x, y, w, h = result['spot']['motor']

        cv2.rectangle(
            out,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            1
        )

        x, y, w, h = result['spot']['hot']

        cv2.rectangle(
            out,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

    label = result['label']

    conf = result['conf']

    cv2.putText(
        out,
        f'{label.upper()} {conf:.0%}',
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    if result['fault']:

        cv2.putText(
            out,
            result['zone'],
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1
        )

    return out
