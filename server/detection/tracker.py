"""
DeepSORT multi-object tracker — assigns persistent IDs to YOLO
detections and maintains them across frames.

Responsibilities:
    1. Accept raw YOLO detections (list[dict] from detector.py)
    2. Feed them to DeepSORT with the current frame for appearance features
    3. Return only confirmed tracks in the dict format the pipeline expects
    4. Garbage-collect stale internal state when tracks are dropped

Output format per track:
    {
        "track_id":   int,          # persistent ID across frames
        "class_name": str,          # "car", "person", …
        "class_id":   int,          # COCO class index
        "confidence": float,        # last matched detection confidence
        "bbox":       [x1,y1,x2,y2] # pixel coordinates
    }

Integration:
    pipeline.py calls  tracker.update(detections, frame)
    violations/*  read  track["track_id"], track["bbox"], track["class_name"]
    ws.py         reads track["bbox"], track["track_id"], track["class_name"]
"""

from __future__ import annotations

import logging

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from config import settings

logger = logging.getLogger(__name__)

# ── Class-ID lookup built from yolo_model.TRAFFIC_CLASSES ──
# Avoids a circular import — this is just the reverse map.
_NAME_TO_ID: dict[str, int] = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
    "traffic light": 9,
}


class Tracker:
    """
    Wrap deep-sort-realtime so the rest of the codebase only deals
    with plain dicts whose shape never changes.

    Parameters come from config.settings and can be overridden in
    tests by monkey-patching settings before construction.
    """

    def __init__(self) -> None:
        self._ds = DeepSort(
            max_age=settings.MAX_AGE,
            n_init=settings.N_INIT,
            max_iou_distance=settings.MAX_IOU_DISTANCE,
        )

        # Per-track metadata that DeepSORT doesn't persist for us:
        #   track_id → {"class_name": str, "class_id": int, "confidence": float}
        self._meta: dict[int, dict] = {}

        # Counts for logging
        self._frame_count: int = 0
        self._total_assigned: int = 0

        logger.info(
            "DeepSORT ready — max_age=%d  n_init=%d  iou=%.2f",
            settings.MAX_AGE, settings.N_INIT, settings.MAX_IOU_DISTANCE,
        )

    # ── Public API ─────────────────────────────────

    def update(
        self,
        detections: list[dict],
        frame: np.ndarray,
    ) -> list[dict]:
        """
        Feed new YOLO detections + current frame → return confirmed tracks.

        Parameters
        ----------
        detections :
            Output of ``Detector.detect()``.  Each dict must have
            ``bbox``, ``confidence``, ``class_name``.
        frame :
            Current BGR frame (DeepSORT extracts appearance features from it).

        Returns
        -------
        list[dict]
            One dict per **confirmed** track.  Unconfirmed (tentative)
            tracks are withheld until they survive ``n_init`` frames.
        """
        self._frame_count += 1

        # ── Convert detections to DeepSORT format ──
        # DeepSORT expects: list of ([left, top, w, h], confidence, class_name)
        ds_input: list[tuple] = []
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            ds_input.append(
                ([x1, y1, x2 - x1, y2 - y1], d["confidence"], d["class_name"])
            )

        # ── Update tracker ─────────────────────────
        raw_tracks = self._ds.update_tracks(ds_input, frame=frame)

        # ── Build output + refresh metadata ────────
        active_ids: set[int] = set()
        results: list[dict] = []

        for t in raw_tracks:
            if not t.is_confirmed():
                continue

            tid = t.track_id
            active_ids.add(tid)

            # Update metadata from the latest matched detection
            if t.det_class is not None:
                self._meta[tid] = {
                    "class_name": t.det_class,
                    "class_id": _NAME_TO_ID.get(t.det_class, -1),
                    "confidence": float(t.det_conf) if t.det_conf else 0.0,
                }

            meta = self._meta.get(tid)
            if meta is None:
                # Track was confirmed but never matched a detection we stored.
                # Shouldn't happen in practice — skip it.
                continue

            # ltrb = [left, top, right, bottom]
            ltrb = t.to_ltrb()
            bbox = ltrb.tolist() if isinstance(ltrb, np.ndarray) else list(ltrb)

            results.append({
                "track_id": tid,
                "class_name": meta["class_name"],
                "class_id": meta["class_id"],
                "confidence": meta["confidence"],
                "bbox": bbox,
            })

        # ── Garbage-collect stale metadata ─────────
        self._gc(active_ids)

        if self._total_assigned < len(self._meta):
            new_count = len(self._meta) - self._total_assigned
            self._total_assigned = len(self._meta)
            logger.debug(
                "frame %d: %d active tracks, %d new IDs assigned",
                self._frame_count, len(results), new_count,
            )

        return results

    def reset(self) -> None:
        """Clear all tracking state — used between video segments or tests."""
        self._ds = DeepSort(
            max_age=settings.MAX_AGE,
            n_init=settings.N_INIT,
            max_iou_distance=settings.MAX_IOU_DISTANCE,
        )
        self._meta.clear()
        self._frame_count = 0
        self._total_assigned = 0
        logger.info("tracker reset")

    # ── Internals ──────────────────────────────────

    def _gc(self, active_ids: set[int]) -> None:
        """
        Remove metadata for tracks that DeepSORT has dropped.

        Without this, _meta grows unboundedly over long-running sessions.
        Runs every 30 frames to amortise the set-difference cost.
        """
        if self._frame_count % 30 != 0:
            return

        stale = set(self._meta.keys()) - active_ids
        for tid in stale:
            del self._meta[tid]

        if stale:
            logger.debug("GC: purged %d stale track IDs", len(stale))
