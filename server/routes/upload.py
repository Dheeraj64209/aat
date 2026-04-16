"""
POST /upload_frame — accepts a single image, runs the full detection
pipeline, and returns violation results as JSON.

Supports multipart/form-data with a file field named "frame".
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from server.processing.pipeline import decode_frame, process_frame

logger = logging.getLogger(__name__)

router = APIRouter(tags=["upload"])

# 10 MB — reject obviously oversized payloads before touching OpenCV
MAX_FRAME_BYTES = 10 * 1024 * 1024


@router.post("/upload_frame")
async def upload_frame(
    request: Request,
    frame: UploadFile = File(..., description="JPEG or PNG image frame"),
) -> JSONResponse:
    """
    Accept a single image frame, run detection → tracking → violation
    checks, and return a JSON summary of everything found.

    **Response schema**::

        {
            "status": "ok",
            "processing_time_ms": 128.4,
            "detections": 5,
            "tracks": 3,
            "violations": 1,
            "violation_details": [ ... ],
            "timing": { "detect_ms": ..., "track_ms": ..., ... }
        }
    """

    # ── 1. Read & validate upload ──────────────────
    raw = await frame.read()

    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Empty file received.")

    if len(raw) > MAX_FRAME_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Frame too large ({len(raw)} bytes). Max {MAX_FRAME_BYTES}.",
        )

    # ── 2. Decode to OpenCV image ──────────────────
    img = decode_frame(raw)

    if img is None:
        raise HTTPException(
            status_code=422,
            detail="Could not decode image. Send a valid JPEG or PNG.",
        )

    # ── 3. Run pipeline ───────────────────────────
    t0 = time.perf_counter()

    try:
        result = await process_frame(img, pipeline=request.app.state.pipeline)
    except Exception as exc:
        logger.exception("Pipeline failed on uploaded frame")
        raise HTTPException(
            status_code=500,
            detail=f"Processing error: {exc}",
        ) from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    # ── 4. Return results ─────────────────────────
    body = result.to_dict()
    body["status"] = "ok"
    body["processing_time_ms"] = elapsed_ms

    return JSONResponse(content=body)
