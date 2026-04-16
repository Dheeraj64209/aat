"""
Violation detection — three rules, one file, zero module-global state.

Rules:
    1. NO HELMET    — motorcycle + rider detected, no helmet near rider's head
    2. OVER SPEED   — vehicle displacement across frames exceeds threshold
    3. LINE CROSSING — vehicle's bottom edge crosses a defined line

Adding a new rule:
    1. Subclass ``Rule``
    2. Implement ``check(tracks, frame) → list[Violation]``
    3. Append an instance in ``ViolationDetector.__init__``

Every rule owns its internal state (position history, flagged sets) on
the *instance*, not the module.  Multiple detectors can coexist.

Output per violation:
    {
        "vehicle_id":      int,        # track_id from DeepSORT
        "track_id":        int,        # alias (pipeline compat)
        "violation_type":  str,        # "helmet" | "speed" | "line_crossing"
        "type":            str,        # alias (pipeline compat)
        "confidence":      float,
        "bbox":            [x1,y1,x2,y2],
        "speed_kmh":       float|None, # only for speed violations
        "timestamp":       int,        # epoch milliseconds
    }
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections import defaultdict

import numpy as np

from config import Settings

logger = logging.getLogger(__name__)

# Classes that count as "vehicles" for speed and line-crossing
VEHICLE_CLASSES = frozenset({"car", "truck", "bus", "motorcycle", "bicycle"})


# ── Base rule ──────────────────────────────────────


class Rule(ABC):
    """
    Interface every violation rule must implement.

    Subclasses own their state in ``__init__`` — no module globals.
    """

    name: str  # set by each subclass

    @abstractmethod
    def check(
        self,
        tracks: list[dict],
        frame: np.ndarray,
    ) -> list[dict]:
        """Return a (possibly empty) list of violation dicts."""
        ...

    def reset(self) -> None:
        """Optional: clear internal state between video segments."""


# ── Rule 1: No Helmet ─────────────────────────────


class HelmetRule(Rule):
    """
    A motorcycle with a rider on it but no helmet detected near the
    rider's head region is a violation.

    NOTE: base COCO YOLOv5 has no "helmet" class.  When you add a
    custom-trained model that outputs "helmet", this rule starts
    working automatically — no code change needed.
    """

    name = "helmet"

    def check(self, tracks: list[dict], frame: np.ndarray) -> list[dict]:
        violations: list[dict] = []

        motorcycles = [t for t in tracks if t["class_name"] == "motorcycle"]
        persons     = [t for t in tracks if t["class_name"] == "person"]
        helmets     = [t for t in tracks if t["class_name"] == "helmet"]

        for mc in motorcycles:
            for person in persons:
                if not _boxes_overlap(mc["bbox"], person["bbox"]):
                    continue

                # Upper 35 % of the person bbox = head region
                px1, py1, px2, py2 = person["bbox"]
                head = [px1, py1, px2, py1 + (py2 - py1) * 0.35]

                has_helmet = any(
                    _boxes_overlap(head, h["bbox"]) for h in helmets
                )

                if not has_helmet:
                    violations.append(_make(
                        mc, self.name, speed_kmh=None,
                    ))
                    break  # one violation per motorcycle

        return violations


# ── Rule 2: Over Speed ─────────────────────────────


class SpeedRule(Rule):
    """
    Estimate speed from bbox-centre displacement over a sliding window,
    flag if above the configured limit.

    Speed = pixel_distance / time / pixels_per_metre × 3.6  →  km/h
    """

    name = "speed"

    def __init__(self, cfg: Settings) -> None:
        self._px_per_m: float = cfg.PIXELS_PER_METER
        self._limit: float = cfg.SPEED_LIMIT_KMH
        self._window: int = 10  # frames of history

        # Instance-level state — not module-global
        self._history: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
        self._flagged: set[int] = set()

    def check(self, tracks: list[dict], frame: np.ndarray) -> list[dict]:
        violations: list[dict] = []
        now = time.time()

        for t in tracks:
            if t["class_name"] not in VEHICLE_CLASSES:
                continue

            tid = t["track_id"]
            x1, y1, x2, y2 = t["bbox"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

            # Store position sample
            hist = self._history[tid]
            hist.append((cx, cy, now))
            if len(hist) > self._window:
                self._history[tid] = hist[-self._window:]

            if len(hist) < 2 or tid in self._flagged:
                continue

            # Compute speed: pixel displacement → metres → km/h
            first, last = hist[0], hist[-1]
            dt = last[2] - first[2]
            if dt <= 0:
                continue

            dx = last[0] - first[0]
            dy = last[1] - first[1]
            dist_m = (dx * dx + dy * dy) ** 0.5 / self._px_per_m
            speed_kmh = (dist_m / dt) * 3.6

            if speed_kmh > self._limit:
                violations.append(_make(
                    t, self.name, speed_kmh=round(speed_kmh, 1),
                ))
                self._flagged.add(tid)

        return violations

    def reset(self) -> None:
        self._history.clear()
        self._flagged.clear()


# ── Rule 3: Line Crossing ──────────────────────────


class LineCrossingRule(Rule):
    """
    A vehicle whose bottom-edge (y2) crosses from above to below a
    horizontal line is flagged — but only once per track.

    The line is defined as a y-pixel coordinate (``stop_line_y``).
    Extend to arbitrary angled lines by replacing the y-check with
    a point-side-of-line test.
    """

    name = "line_crossing"

    def __init__(self, cfg: Settings) -> None:
        self._line_y: int = cfg.STOP_LINE_Y

        # track_id → y2 from the *previous* frame
        self._prev_y2: dict[int, float] = {}
        self._flagged: set[int] = set()

    def check(self, tracks: list[dict], frame: np.ndarray) -> list[dict]:
        violations: list[dict] = []

        for t in tracks:
            if t["class_name"] not in VEHICLE_CLASSES:
                continue

            tid = t["track_id"]
            _, _, _, y2 = t["bbox"]
            prev = self._prev_y2.get(tid)
            self._prev_y2[tid] = y2

            if tid in self._flagged:
                continue

            # First frame for this track — no previous position yet
            if prev is None:
                continue

            # Crossed the line: was above (prev < line), now at or below
            if prev < self._line_y <= y2:
                violations.append(_make(
                    t, self.name, speed_kmh=None,
                ))
                self._flagged.add(tid)

        return violations

    def reset(self) -> None:
        self._prev_y2.clear()
        self._flagged.clear()


# ── Detector (engine) ──────────────────────────────


class ViolationDetector:
    """
    Orchestrates all violation rules.  Drop-in replacement for the
    old ``ViolationEngine`` — same ``check(tracks, frame)`` signature,
    same output dict shape.
    """

    def __init__(self, cfg: Settings) -> None:
        self.rules: list[Rule] = [
            HelmetRule(),
            SpeedRule(cfg),
            LineCrossingRule(cfg),
        ]
        logger.info(
            "ViolationDetector ready — rules: %s",
            ", ".join(r.name for r in self.rules),
        )

    def check(
        self,
        tracks: list[dict],
        frame: np.ndarray,
    ) -> list[dict]:
        """
        Run every registered rule on the current tracks.

        Returns a flat list of violation dicts — one per infraction.
        """
        now = int(time.time() * 1000)
        violations: list[dict] = []

        for rule in self.rules:
            for v in rule.check(tracks, frame):
                v["timestamp"] = now
                violations.append(v)

        return violations

    def reset(self) -> None:
        """Clear state in every rule — call between video segments."""
        for rule in self.rules:
            rule.reset()


# ── Helpers ────────────────────────────────────────


def _make(
    track: dict,
    violation_type: str,
    *,
    speed_kmh: float | None,
) -> dict:
    """Build a violation dict that satisfies every downstream consumer."""
    return {
        # Primary keys (new naming)
        "vehicle_id": track["track_id"],
        "violation_type": violation_type,

        # Aliases kept for pipeline.py / ws.py / crud.py compat
        "track_id": track["track_id"],
        "type": violation_type,

        "confidence": track["confidence"],
        "bbox": track["bbox"],
        "speed_kmh": speed_kmh,
    }


def _boxes_overlap(a: list, b: list) -> bool:
    """True if two [x1, y1, x2, y2] boxes share any area."""
    return not (
        a[2] < b[0] or b[2] < a[0] or
        a[3] < b[1] or b[3] < a[1]
    )
