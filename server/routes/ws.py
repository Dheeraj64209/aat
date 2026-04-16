"""
WebSocket endpoint — receives raw JPEG frames from the camera client,
runs the processing pipeline, and returns an annotated frame.
"""

import asyncio
import numpy as np
import cv2
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from config import settings
from server.processing.pipeline import decode_frame, process_frame

router = APIRouter()


@router.websocket("/ws/video")
async def video_feed(ws: WebSocket) -> None:
    await ws.accept()
    pipeline = ws.app.state.pipeline
    frame_counter = 0
    last_encoded: bytes | None = None
    batch_size = max(1, settings.PIPELINE_BATCH_SIZE)
    skip_every = max(1, settings.PIPELINE_FRAME_SKIP)

    try:
        while True:
            # 1. Receive raw JPEG bytes (first frame blocks)
            data = await ws.receive_bytes()

            # 1b. Micro-batch: drain pending frames quickly and keep latest.
            # This drops stale queued frames so low-end machines stay real-time.
            latest = data
            for _ in range(batch_size - 1):
                try:
                    latest = await asyncio.wait_for(ws.receive_bytes(), timeout=0.001)
                except asyncio.TimeoutError:
                    break

            frame_counter += 1

            # 1c. Skip heavy inference on some frames; return last annotation.
            if frame_counter % skip_every != 0:
                if last_encoded:
                    await ws.send_bytes(last_encoded)
                continue

            frame = decode_frame(latest)
            if frame is None:
                continue

            # 2. Run pipeline
            result = await process_frame(frame, pipeline=pipeline)

            # 3. Draw annotations on the frame
            annotated = _annotate(frame, result.tracks, result.violations)

            # 4. Send annotated frame back
            _, buffer = cv2.imencode(
                ".jpg",
                annotated,
                [cv2.IMWRITE_JPEG_QUALITY, settings.JPEG_QUALITY],
            )
            encoded = buffer.tobytes()
            last_encoded = encoded
            ws.app.state.latest_annotated_frame = encoded
            await ws.send_bytes(encoded)

    except WebSocketDisconnect:
        pass


@router.websocket("/ws/dashboard")
async def dashboard_feed(ws: WebSocket) -> None:
    """
    Push the latest annotated frame to dashboard viewers.

    This socket is one-way (server -> client). It does not receive
    camera frames; it only forwards the newest processed frame.
    """
    await ws.accept()
    last_sent: bytes | None = None

    try:
        while True:
            latest = ws.app.state.latest_annotated_frame
            if latest and latest != last_sent:
                await ws.send_bytes(latest)
                last_sent = latest
            await asyncio.sleep(0.03)
    except WebSocketDisconnect:
        pass


def _annotate(
    frame: np.ndarray,
    tracks: list[dict],
    violations: list[dict],
) -> np.ndarray:
    """Draw bounding boxes and violation labels onto the frame."""
    violation_ids = {v["track_id"] for v in violations}

    for t in tracks:
        x1, y1, x2, y2 = [int(c) for c in t["bbox"]]
        tid = t["track_id"]
        is_violator = tid in violation_ids

        color = (0, 0, 255) if is_violator else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"ID:{tid} {t['class_name']}"
        cv2.putText(
            frame, label, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
        )

    # Draw stop line
    h, w = frame.shape[:2]
    cv2.line(
        frame,
        (0, settings.STOP_LINE_Y),
        (w, settings.STOP_LINE_Y),
        (0, 255, 255),
        2,
    )

    return frame
