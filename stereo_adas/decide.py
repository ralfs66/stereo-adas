"""Turn the lane corridor and nearby people or vehicles into one driving command."""

from .config import (
    LANE_OFFSET_FRACTION,
    PERSON_BRAKE_M,
    PERSON_SLOW_M,
    VEHICLE_BRAKE_M,
    VEHICLE_SLOW_M,
    VEHICLES,
    VULNERABLE,
)
from .lane import point_in_lane


def decide(detections, lane, image_shape):
    height, width = image_shape[:2]
    steer = "CENTER"
    if lane is not None:
        if lane["offset_fraction"] > LANE_OFFSET_FRACTION:
            steer = "STEER RIGHT"
        elif lane["offset_fraction"] < -LANE_OFFSET_FRACTION:
            steer = "STEER LEFT"

    command = "GO"
    reason = "path clear" if lane is not None else "lane not locked"
    worst = None
    for det in detections:
        distance = det["distance_m"]
        if distance is None:
            continue
        if not point_in_lane(det["box"], lane, width):
            continue
        brake_m, slow_m = (PERSON_BRAKE_M, PERSON_SLOW_M) if det["name"] in VULNERABLE else (
            VEHICLE_BRAKE_M, VEHICLE_SLOW_M
        )
        if det["name"] not in VULNERABLE and det["name"] not in VEHICLES:
            continue
        if distance < brake_m:
            level = 2
            label = "BRAKE"
        elif distance < slow_m:
            level = 1
            label = "SLOW"
        else:
            continue
        if worst is None or level > worst[0] or (level == worst[0] and distance < worst[1]):
            worst = (level, distance, label, det["name"])

    if worst is not None:
        command = worst[2]
        reason = f"{worst[3]} at {worst[1]:.1f} m"
    if lane is None and command == "GO":
        command = "SLOW"
        reason = "lane not locked"
    return {"command": command, "steer": steer, "reason": reason}
