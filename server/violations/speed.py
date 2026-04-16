"""
Speed estimation — track displacement between frames converted to km/h.

Method:
    For each tracked vehicle, store the bbox centre per frame.
    Every N frames, compute pixel displacement, convert to metres
    using a calibration factor, then to km/h using the known FPS.
"""

import time
from collections import defaultdict

from config import Settings

# Per-track history: track_id → list of (centre_x, centre_y, epoch_s)
_history: dict[int, list[tuple[float, float, float]]] = defaultdict(list)

# Track IDs already flagged (avoid duplicate alerts)
_flagged: set[int] = set()

SAMPLE_WINDOW = 10  # frames of history to keep


class SpeedEstimator:
    def __init__(self, cfg: Settings) -> None:
        self.px_per_m = cfg.PIXELS_PER_METER
        self.speed_limit = cfg.SPEED_LIMIT_KMH
        self.fps = cfg.STREAM_FPS

    def check(self, tracks: list[dict]) -> list[dict]:
        violations: list[dict] = []
        now = time.time()

        vehicles = [
            t for t in tracks
            if t["class_name"] in ("car", "truck", "bus", "motorcycle")
        ]

        for v in vehicles:
            tid = v["track_id"]
            x1, y1, x2, y2 = v["bbox"]
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            _history[tid].append((cx, cy, now))

            # Keep only the last N samples
            if len(_history[tid]) > SAMPLE_WINDOW:
                _history[tid] = _history[tid][-SAMPLE_WINDOW:]

            if len(_history[tid]) < 2:
                continue

            speed = self._estimate(tid)
            if speed is not None and speed > self.speed_limit and tid not in _flagged:
                violations.append({
                    "track_id": tid,
                    "type": "speed",
                    "confidence": v["confidence"],
                    "bbox": v["bbox"],
                    "speed_kmh": round(speed, 1),
                })
                _flagged.add(tid)

        return violations

    def _estimate(self, track_id: int) -> float | None:
        """Compute speed in km/h from stored position history."""
        pts = _history[track_id]
        if len(pts) < 2:
            return None

        first = pts[0]
        last = pts[-1]

        dx = last[0] - first[0]
        dy = last[1] - first[1]
        dist_px = (dx**2 + dy**2) ** 0.5

        dt = last[2] - first[2]
        if dt <= 0:
            return None

        dist_m = dist_px / self.px_per_m
        speed_ms = dist_m / dt
        speed_kmh = speed_ms * 3.6
        return speed_kmh
