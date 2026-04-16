"""
Unified detection pipeline — the single object that owns every model
and orchestrates the full frame-processing sequence.

    frame (BGR numpy)
      │
      ├─ Step 1: YOLO detection      → raw bounding boxes
      ├─ Step 2: DeepSORT tracking    → persistent vehicle IDs
      ├─ Step 3: Violation logic      → rule infractions
      ├─ Step 4: Plate OCR            → number plate text
      └─ Step 5: Build results        → list[VehicleResult]

Design principles:
    • **No I/O** — no database writes, no disk saves.  This module is
      pure detection logic.  Persistence lives in the server layer
      (server/processing/pipeline.py) so this class is testable
      without a running DB.
    • **Owns its models** — Detector, Tracker, ViolationDetector and
      PlateOCR are created once inside ``__init__`` and never leak out.
    • **Per-step timing** — every ``run()`` call returns wall-clock
      milliseconds per step so you can instantly see the bottleneck.
    • **Structured output** — each violation is a ``VehicleResult``
      dataclass with the exact shape the user requested.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from config import settings, Settings
from server.detection.detector import Detector
from server.detection.tracker import Tracker
from server.detection.violation import ViolationDetector
from server.detection.ocr import PlateOCR

logger = logging.getLogger(__name__)


# ── Output containers ──────────────────────────────


@dataclass(slots=True)
class VehicleResult:
    """One vehicle that committed a violation."""

    vehicle_id: int
    plate: str | None
    violation: str
    confidence: float
    bbox: list[float]
    speed_kmh: float | None = None
    plate_confidence: float | None = None

    def to_dict(self) -> dict:
        d: dict = {
            "vehicle_id": self.vehicle_id,
            "plate": self.plate,
            "violation": self.violation,
            "confidence": round(self.confidence, 3),
            "bbox": self.bbox,
        }
        if self.speed_kmh is not None:
            d["speed_kmh"] = self.speed_kmh
        if self.plate_confidence is not None:
            d["plate_confidence"] = self.plate_confidence
        return d


@dataclass(slots=True)
class Timing:
    """Wall-clock milliseconds per pipeline step."""

    detect_ms: float = 0.0
    track_ms: float = 0.0
    violation_ms: float = 0.0
    ocr_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "detect_ms": round(self.detect_ms, 1),
            "track_ms": round(self.track_ms, 1),
            "violation_ms": round(self.violation_ms, 1),
            "ocr_ms": round(self.ocr_ms, 1),
            "total_ms": round(self.total_ms, 1),
        }


@dataclass
class PipelineOutput:
    """Everything ``DetectionPipeline.run()`` returns."""

    results: list[VehicleResult] = field(default_factory=list)
    detections: list[dict] = field(default_factory=list)
    tracks: list[dict] = field(default_factory=list)
    raw_violations: list[dict] = field(default_factory=list)
    timing: Timing = field(default_factory=Timing)

    def to_dict(self) -> dict:
        return {
            "results": [r.to_dict() for r in self.results],
            "detections": len(self.detections),
            "tracks": len(self.tracks),
            "violations": len(self.results),
            "timing": self.timing.to_dict(),
        }


# ── Pipeline class ─────────────────────────────────


class DetectionPipeline:
    """
    Owns every model, exposes a single ``run(frame)`` method.

    Instantiated once at server startup, shared across all requests
    via ``app.state.pipeline``.
    """

    def __init__(self, cfg: Settings | None = None) -> None:
        cfg = cfg or settings

        logger.info("initialising detection pipeline …")
        self.detector = Detector()
        self.tracker = Tracker()
        self.violation_detector = ViolationDetector(cfg)
        self.plate_ocr = PlateOCR()
        logger.info("detection pipeline ready")

    # ── Public API ─────────────────────────────────

    def run(self, frame: np.ndarray) -> PipelineOutput:
        """
        Process a single BGR frame through the full pipeline.

        Parameters
        ----------
        frame : np.ndarray
            BGR image from OpenCV.

        Returns
        -------
        PipelineOutput
            Structured results, raw intermediates, and per-step timing.
        """
        timing = Timing()
        t_start = time.perf_counter()

        # ── Step 1: YOLO detection ─────────────────
        t0 = time.perf_counter()
        detections = self.detector.detect(frame)
        timing.detect_ms = _elapsed(t0)

        logger.debug(
            "step 1/5  detect: %d objects in %.1f ms",
            len(detections), timing.detect_ms,
        )

        # ── Step 2: DeepSORT tracking ──────────────
        t0 = time.perf_counter()
        tracks = self.tracker.update(detections, frame)
        timing.track_ms = _elapsed(t0)

        logger.debug(
            "step 2/5  track:  %d confirmed tracks in %.1f ms",
            len(tracks), timing.track_ms,
        )

        # ── Step 3: Violation logic ────────────────
        t0 = time.perf_counter()
        violations = self.violation_detector.check(tracks, frame)
        timing.violation_ms = _elapsed(t0)

        logger.debug(
            "step 3/5  rules:  %d violations in %.1f ms",
            len(violations), timing.violation_ms,
        )

        # ── Step 4: Plate OCR (only for violators) ─
        t0 = time.perf_counter()
        results = self._extract_plates(frame, violations)
        timing.ocr_ms = _elapsed(t0)

        logger.debug(
            "step 4/5  ocr:    %d plates read in %.1f ms",
            sum(1 for r in results if r.plate), timing.ocr_ms,
        )

        # ── Step 5: Assemble output ────────────────
        timing.total_ms = _elapsed(t_start)

        logger.debug(
            "step 5/5  done:   total %.1f ms", timing.total_ms,
        )

        return PipelineOutput(
            results=results,
            detections=detections,
            tracks=tracks,
            raw_violations=violations,
            timing=timing,
        )

    def reset(self) -> None:
        """Clear stateful components — call between video segments."""
        self.tracker.reset()
        self.violation_detector.reset()
        logger.info("pipeline state reset")

    # ── Internals ──────────────────────────────────

    def _extract_plates(
        self,
        frame: np.ndarray,
        violations: list[dict],
    ) -> list[VehicleResult]:
        """Run OCR per violation and build VehicleResult list."""
        results: list[VehicleResult] = []

        for v in violations:
            bbox = v.get("bbox")

            # OCR — returns {"plate_number": str, "confidence": float} | None
            ocr_result = self.plate_ocr.extract(frame, bbox)

            plate_text = None
            plate_conf = None
            if ocr_result:
                plate_text = ocr_result["plate_number"]
                plate_conf = ocr_result["confidence"]

            results.append(VehicleResult(
                vehicle_id=v["track_id"],
                plate=plate_text,
                violation=v["type"],
                confidence=v["confidence"],
                bbox=bbox or [],
                speed_kmh=v.get("speed_kmh"),
                plate_confidence=plate_conf,
            ))

        return results


# ── Helpers ────────────────────────────────────────


def _elapsed(t0: float) -> float:
    """Milliseconds since ``t0``."""
    return (time.perf_counter() - t0) * 1000
