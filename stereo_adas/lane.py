"""Find the two edges of the lane directly in front of the car."""

import cv2
import numpy as np


def find_ego_lane(image_bgr):
    """Return a corridor polygon and how far the image center sits from its middle.

    offset_fraction is negative when the car is left of the lane center.
    """
    height, width = image_bgr.shape[:2]
    y0, y1 = int(height * 0.56), int(height * 0.78)
    roi = image_bgr[y0:y1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(
        gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 5))
    )
    _, bright = cv2.threshold(tophat, 22, 255, cv2.THRESH_BINARY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (14, 80, 90), (38, 255, 255))
    mask = cv2.bitwise_or(bright, yellow)
    column = mask[int(mask.shape[0] * 0.65):, :].sum(axis=0).astype(np.float32)
    if column.max() < 255 * 4:
        return None
    thresh = max(column.max() * 0.35, 255 * 4)
    center = width // 2
    left = _nearest_peak(column, thresh, center, -1)
    right = _nearest_peak(column, thresh, center, 1)
    if left is None or right is None or right - left < width * 0.08:
        return None
    top = y0 + 8
    bottom = y1 - 4
    shrink = int((right - left) * 0.28)
    polygon = np.array([
        [left + shrink, top],
        [right - shrink, top],
        [right, bottom],
        [left, bottom],
    ], np.int32)
    lane_center = (left + right) / 2.0
    offset = (center - lane_center) / max(1.0, (right - left) / 2.0)
    return {"polygon": polygon, "offset_fraction": float(offset), "left": left, "right": right}


def _nearest_peak(column, thresh, center, direction):
    """First strong mark outward from the image center, so we take the ego lane edges."""
    step = 1 if direction > 0 else -1
    i = center + step * 20
    while 1 < i < len(column) - 1:
        if column[i] >= thresh and column[i] >= column[i - 1] and column[i] >= column[i + 1]:
            return i
        i += step
    return None


def point_in_lane(box, lane, width):
    if lane is None:
        x1, _, x2, _ = box
        return abs(((x1 + x2) / 2) - width / 2) < width * 0.22
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return cv2.pointPolygonTest(lane["polygon"], (cx, cy), False) >= 0
