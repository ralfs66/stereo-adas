"""Draw the corridor, detections, and the drive command."""

import cv2
import numpy as np


COLORS = {
    "GO": (60, 180, 60),
    "SLOW": (0, 180, 255),
    "BRAKE": (0, 0, 220),
}


def render(image_bgr, disparity, detections, lane, decision, calibrated):
    view = image_bgr.copy()
    if lane is not None:
        overlay = view.copy()
        cv2.fillPoly(overlay, [lane["polygon"]], (70, 160, 70))
        view = cv2.addWeighted(overlay, 0.35, view, 0.65, 0)
        cv2.polylines(view, [lane["polygon"]], True, (80, 220, 80), 2)
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        distance = det["distance_m"]
        text = det["name"] if distance is None else f"{det['name']} {distance:.1f}m"
        color = (0, 0, 255) if decision["command"] == "BRAKE" else (0, 220, 0)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
        cv2.putText(view, text, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    banner = f"{decision['command']}  {decision['steer']}  {decision['reason']}"
    cv2.rectangle(view, (0, 0), (view.shape[1], 36), COLORS[decision["command"]], -1)
    cv2.putText(view, banner, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if not calibrated:
        cv2.putText(view, "depth approximate until calibrated", (10, view.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
    disp = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    disp = cv2.applyColorMap(disp, cv2.COLORMAP_MAGMA)
    return np.concatenate([view, disp], axis=1)
