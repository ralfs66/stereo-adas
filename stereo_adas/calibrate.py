"""Calibrate the fixed 120 cm stereo pair with a checkerboard.

Hold a 9x6 inner-corner board so both cameras see it, then press space.
Press c to save once at least 15 pairs are stored. Press q to quit.
"""

import argparse

import cv2
import numpy as np

from .capture import StereoCameras
from .config import BASELINE_M, CALIB_PATH

BOARD = (9, 6)


def main():
    parser = argparse.ArgumentParser(description="Calibrate the stereo pair.")
    parser.add_argument("--left", type=int, default=0)
    parser.add_argument("--right", type=int, default=1)
    args = parser.parse_args()
    cams = StereoCameras(args.left, args.right)
    objp = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2)
    obj_points, left_points, right_points = [], [], []
    print("Space: capture a pair. C: calibrate. Q: quit.")
    try:
        while True:
            pair = cams.read()
            if pair is None:
                continue
            left, right = pair
            show = np.concatenate([left, right], axis=1)
            cv2.putText(show, f"pairs {len(obj_points)}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("calibrate", show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
                gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
                ok_l, corners_l = cv2.findChessboardCorners(gl, BOARD, None)
                ok_r, corners_r = cv2.findChessboardCorners(gr, BOARD, None)
                if ok_l and ok_r:
                    obj_points.append(objp)
                    left_points.append(corners_l)
                    right_points.append(corners_r)
                    print(f"captured {len(obj_points)}")
                else:
                    print("board not visible in both cameras")
            if key == ord("c"):
                if len(obj_points) < 10:
                    print("need at least 10 pairs")
                    continue
                _save(left.shape[:2][::-1], obj_points, left_points, right_points)
                break
    finally:
        cams.close()
        cv2.destroyAllWindows()


def _save(image_size, obj_points, left_points, right_points):
    rms_l, m1, d1, _, _ = cv2.calibrateCamera(obj_points, left_points, image_size, None, None)
    rms_r, m2, d2, _, _ = cv2.calibrateCamera(obj_points, right_points, image_size, None, None)
    rms, _, _, _, _, r, t, _, _ = cv2.stereoCalibrate(
        obj_points, left_points, right_points, m1, d1, m2, d2, image_size,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    r1, r2, p1, p2, _, _, _ = cv2.stereoRectify(m1, d1, m2, d2, image_size, r, t)
    left_map1, left_map2 = cv2.initUndistortRectifyMap(m1, d1, r1, p1, image_size, cv2.CV_16SC2)
    right_map1, right_map2 = cv2.initUndistortRectifyMap(m2, d2, r2, p2, image_size, cv2.CV_16SC2)
    np.savez(
        CALIB_PATH,
        left_map1=left_map1, left_map2=left_map2,
        right_map1=right_map1, right_map2=right_map2,
        focal=float(m1[0, 0]),
        baseline_m=BASELINE_M,
    )
    print(f"saved {CALIB_PATH}  mono rms {rms_l:.2f}/{rms_r:.2f}  stereo rms {rms:.2f}")


if __name__ == "__main__":
    main()
