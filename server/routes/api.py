"""
REST API — query stored violations, aggregate stats, and receive
frames from the HTTP camera client (stream/camera_client.py).
"""

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from server.database.db import get_violations, get_stats
from server.processing.pipeline import decode_frame, process_frame

router = APIRouter(tags=["violations"])


# ── Violation queries ──────────────────────────────


@router.get("/violations")
async def list_violations(
    violation_type: str | None = Query(None, description="Filter by type"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Return a paginated list of recorded violations."""
    return await get_violations(
        violation_type=violation_type,
        limit=limit,
        offset=offset,
    )


@router.get("/stats")
async def violation_stats():
    """Return aggregate counts grouped by violation type."""
    return await get_stats()


# ── Frame ingestion (used by stream/camera_client.py) ──


@router.post("/frame")
async def receive_frame(request: Request, frame: UploadFile = File(...)):
    """
    Accept a single JPEG frame from the HTTP camera client.

    Runs the processing pipeline and returns a JSON summary.
    """
    raw = await frame.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty frame.")

    img = decode_frame(raw)
    if img is None:
        raise HTTPException(status_code=422, detail="Invalid image data.")

    result = await process_frame(img, pipeline=request.app.state.pipeline)
    return result.to_dict()
