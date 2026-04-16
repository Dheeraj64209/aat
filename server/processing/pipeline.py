"""
Async processing wrapper — bridges the pure-detection pipeline
(server/detection/pipeline.py) with the async server world
(database writes, snapshot saves).

The three route files import from HERE:
    • process_frame(frame, *, pipeline) → FrameResult
    • decode_frame(raw_bytes)           → np.ndarray | None
    • FrameResult                       (dataclass)

This module does NOT own any AI models.  It delegates to
``DetectionPipeline.run()`` and then persists results.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
import asyncio

import cv2
import numpy as np

from config import settings
from server.database.db import save_violation
from server.detection.pipeline import DetectionPipeline, PipelineOutput

logger = logging.getLogger(__name__)


# ── Result container (route-facing) ────────────────


@dataclass
class FrameResult:
    """What routes receive after processing one frame."""

    detections: list[dict] = field(default_factory=list)
    tracks: list[dict] = field(default_factory=list)
    violations: list[dict] = field(default_factory=list)
    timing: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "detections": len(self.detections),
            "tracks": len(self.tracks),
            "violations": len(self.violations),
            "violation_details": [
                {
                    "track_id": v["track_id"],
                    "type": v["type"],
                    "plate_text": v.get("plate_text"),
                    "confidence": round(v["confidence"], 3),
                    "speed_kmh": v.get("speed_kmh"),
                }
                for v in self.violations
            ],
            "timing": self.timing,
        }


# ── Decode helper ──────────────────────────────────


def decode_frame(raw_bytes: bytes) -> np.ndarray | None:
    """JPEG / PNG bytes → BGR numpy array, or None on failure."""
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


# ── Core async entry point ─────────────────────────


async def process_frame(
    frame: np.ndarray,
    *,
    pipeline: DetectionPipeline,
) -> FrameResult:
    """
    Run the detection pipeline, persist violations, return results.

    Parameters
    ----------
    frame :
        BGR image from OpenCV.
    pipeline :
        The ``DetectionPipeline`` instance from ``app.state.pipeline``.
    """
    # ── 1. Run pure detection (sync, CPU-bound) ────
    output: PipelineOutput = await asyncio.to_thread(pipeline.run, frame)

    # ── 2. Persist each violation (async DB writes) ─
    saved: list[dict] = []
    for result in output.results:
        raw_v = _find_raw(output.raw_violations, result.vehicle_id)

        # Save snapshot image
        timestamp = raw_v.get("timestamp", 0) if raw_v else 0
        snapshot_name = f"{result.vehicle_id}_{result.violation}_{timestamp}.jpg"
        await asyncio.to_thread(
            cv2.imwrite,
            str(settings.SNAPSHOTS_DIR / snapshot_name),
            frame,
        )

        await save_violation(
            track_id=result.vehicle_id,
            violation_type=result.violation,
            plate_text=result.plate,
            confidence=result.confidence,
            speed_kmh=result.speed_kmh,
            snapshot=snapshot_name,
        )

        # Build the dict shape that routes / FrameResult expect
        saved.append({
            "track_id": result.vehicle_id,
            "type": result.violation,
            "confidence": result.confidence,
            "bbox": result.bbox,
            "speed_kmh": result.speed_kmh,
            "plate_text": result.plate,
            "timestamp": timestamp,
        })

    logger.debug(
        "frame processed: %d detections, %d tracks, %d violations "
        "(total %.1f ms)",
        len(output.detections),
        len(output.tracks),
        len(saved),
        output.timing.total_ms,
    )

    return FrameResult(
        detections=output.detections,
        tracks=output.tracks,
        violations=saved,
        timing=output.timing.to_dict(),
    )


# ── Helpers ────────────────────────────────────────


def _find_raw(raw_violations: list[dict], track_id: int) -> dict | None:
    """Look up the raw violation dict by track_id."""
    for v in raw_violations:
        if v.get("track_id") == track_id:
            return v
    return None
