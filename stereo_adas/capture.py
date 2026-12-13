"""Grab a left/right pair from two USB cameras as close together as OpenCV allows."""

import cv2

from .config import FRAME_SIZE, LEFT_CAMERA, RIGHT_CAMERA


def list_cameras(max_index=8):
    """Return device indexes that open. DirectShow is the Windows camera API."""
    found = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            found.append(index)
        cap.release()
    return found


class StereoCameras:
    def __init__(self, left_index=LEFT_CAMERA, right_index=RIGHT_CAMERA, size=FRAME_SIZE):
        if left_index == right_index:
            raise ValueError("Left and right cameras must be different devices.")
        self.size = size
        self.left = cv2.VideoCapture(left_index, cv2.CAP_DSHOW)
        self.right = cv2.VideoCapture(right_index, cv2.CAP_DSHOW)
        for cap in (self.left, self.right):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        if not self.left.isOpened():
            self.close()
            raise RuntimeError(f"Could not open left camera {left_index}.")
        if not self.right.isOpened():
            self.close()
            raise RuntimeError(f"Could not open right camera {right_index}.")

    def read(self):
        if not self.left.grab() or not self.right.grab():
            return None
        ok_l, left = self.left.retrieve()
        ok_r, right = self.right.retrieve()
        if not ok_l or not ok_r:
            return None
        left = cv2.resize(left, self.size)
        right = cv2.resize(right, self.size)
        return left, right

    def close(self):
        self.left.release()
        self.right.release()
