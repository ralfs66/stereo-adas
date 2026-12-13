"""Rectify a stereo pair and turn disparity into meters using the 120 cm baseline."""

import cv2
import numpy as np

from .config import ASSUMED_HFOV_DEG, BASELINE_M, CALIB_PATH


def _assumed_focal(width):
    return (width / 2.0) / np.tan(np.deg2rad(ASSUMED_HFOV_DEG / 2.0))


class StereoDepth:
    def __init__(self, calib_path=CALIB_PATH, baseline_m=BASELINE_M):
        self.baseline_m = baseline_m
        self.calibrated = False
        self.maps = None
        self.q = None
        self.focal = None
        if calib_path.exists():
            data = np.load(calib_path)
            self.maps = (
                data["left_map1"], data["left_map2"],
                data["right_map1"], data["right_map2"],
            )
            self.focal = float(data["focal"])
            self.calibrated = True
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=256,
            blockSize=5,
            P1=8 * 3 * 5 ** 2,
            P2=32 * 3 * 5 ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=8,
            speckleWindowSize=80,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def set_baseline(self, baseline_m):
        self.baseline_m = float(baseline_m)

    def process(self, left_bgr, right_bgr):
        if self.calibrated:
            left_bgr = cv2.remap(left_bgr, self.maps[0], self.maps[1], cv2.INTER_LINEAR)
            right_bgr = cv2.remap(right_bgr, self.maps[2], self.maps[3], cv2.INTER_LINEAR)
            focal = self.focal
        else:
            focal = _assumed_focal(left_bgr.shape[1])
        left_gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
        disparity = self.matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
        depth = np.zeros_like(disparity)
        valid = disparity > 1.0
        depth[valid] = (focal * self.baseline_m) / disparity[valid]
        return left_bgr, disparity, depth
