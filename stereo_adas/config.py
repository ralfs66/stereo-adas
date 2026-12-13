"""Settings for a forward stereo pair with a fixed 120 cm baseline."""

from pathlib import Path

BASELINE_M = 1.20
LEFT_CAMERA = 0
RIGHT_CAMERA = 1
FRAME_SIZE = (960, 540)

# Rough horizontal field of view until a checkerboard calibration exists.
ASSUMED_HFOV_DEG = 70.0

CALIB_PATH = Path(__file__).with_name("calib.npz")

# Classes that must not be hit. COCO names from YOLOv8.
VULNERABLE = {"person", "bicycle", "motorcycle"}
VEHICLES = {"car", "bus", "truck"}

PERSON_BRAKE_M = 8.0
PERSON_SLOW_M = 15.0
VEHICLE_BRAKE_M = 6.0
VEHICLE_SLOW_M = 12.0

# How far the car may sit from the lane center before we ask to steer back.
LANE_OFFSET_FRACTION = 0.18
