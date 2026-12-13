"""Detect people and vehicles, then read distance from the stereo depth map."""

import numpy as np

WATCH = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


class Detector:
    def __init__(self):
        self.model = None
        self.reason = ""
        try:
            from ultralytics import YOLO
            self.model = YOLO("yolov8n.pt")
        except Exception as exc:
            self.reason = f"detector unavailable ({exc})"

    def detect(self, image_bgr, depth):
        if self.model is None:
            return []
        result = self.model.predict(image_bgr, verbose=False, conf=0.4)[0]
        names = result.names
        found = []
        if result.boxes is None:
            return found
        for box in result.boxes:
            name = names[int(box.cls)]
            if name not in WATCH:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(depth.shape[1] - 1, x2)
            y2 = min(depth.shape[0] - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            patch = depth[y1:y2, x1:x2]
            good = patch[(patch > 0.4) & (patch < 80.0)]
            distance = float(np.median(good)) if good.size else None
            found.append({
                "name": name,
                "conf": float(box.conf),
                "box": (x1, y1, x2, y2),
                "distance_m": distance,
            })
        return found
