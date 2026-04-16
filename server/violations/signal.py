"""
Signal-jump violation — vehicle crosses the stop line while the
traffic light is red.

Simplification for v0:
    We detect "traffic light" class but COCO doesn't distinguish
    red/green/yellow.  In production, add a small colour classifier
    on the cropped traffic-light region.  For now, we expose a
    pluggable `is_red()` helper.
"""

import numpy as np

from config import Settings

# Track IDs that already triggered a signal violation this session
_already_flagged: set[int] = set()


def check_signal_jump(
    tracks: list[dict],
    cfg: Settings,
) -> list[dict]:
    """
    For each vehicle track whose bottom edge crosses the stop line,
    check if a red light is detected in the scene.
    """
    violations: list[dict] = []
    stop_y = cfg.STOP_LINE_Y

    lights = [t for t in tracks if t["class_name"] == "traffic light"]
    red_present = any(_is_red(l) for l in lights)

    if not red_present:
        return violations

    vehicles = [
        t for t in tracks
        if t["class_name"] in ("car", "truck", "bus", "motorcycle")
    ]

    for v in vehicles:
        if v["track_id"] in _already_flagged:
            continue

        _, _, _, y2 = v["bbox"]
        if y2 >= stop_y:
            violations.append({
                "track_id": v["track_id"],
                "type": "signal",
                "confidence": v["confidence"],
                "bbox": v["bbox"],
            })
            _already_flagged.add(v["track_id"])

    return violations


def _is_red(light_track: dict) -> bool:
    """
    Placeholder — returns True for every detected traffic light.

    Replace with a colour-region classifier:
        1. Crop the light bbox from the frame.
        2. Split into top/mid/bottom thirds.
        3. Check which third has the highest red-channel intensity.
    """
    return True
