"""
Violation engine — orchestrates all violation checkers per frame.
"""

import time

import numpy as np

from config import Settings
from server.violations.helmet import check_helmet
from server.violations.signal import check_signal_jump
from server.violations.speed import SpeedEstimator


class ViolationEngine:
    """Run every violation check on the current set of tracked objects."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.speed_estimator = SpeedEstimator(cfg)

    def check(
        self,
        tracks: list[dict],
        frame: np.ndarray,
    ) -> list[dict]:
        """
        Returns a list of violation dicts:
            {
                "track_id": int,
                "type": "helmet" | "signal" | "speed",
                "confidence": float,
                "timestamp": int,       # epoch ms
                "bbox": [x1,y1,x2,y2],
                "speed_kmh": float | None,
            }
        """
        violations: list[dict] = []
        now = int(time.time() * 1000)

        for v in check_helmet(tracks):
            v["timestamp"] = now
            violations.append(v)

        for v in check_signal_jump(tracks, self.cfg):
            v["timestamp"] = now
            violations.append(v)

        for v in self.speed_estimator.check(tracks):
            v["timestamp"] = now
            violations.append(v)

        return violations
