"""
Webcam capture client — grabs frames and streams them to the backend
over a WebSocket connection.

    python -m camera.client
"""

import asyncio
import signal
import sys

import cv2
import websockets

from config import settings


async def stream_camera() -> None:
    """Open webcam → encode each frame as JPEG → send via WebSocket."""
    cap = cv2.VideoCapture(settings.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.FRAME_HEIGHT)

    if not cap.isOpened():
        print("[camera] ERROR: cannot open webcam", file=sys.stderr)
        return

    uri = f"ws://{settings.HOST}:{settings.PORT}/ws/video"
    print(f"[camera] connecting to {uri}")

    try:
        async with websockets.connect(uri) as ws:
            print("[camera] streaming — press Ctrl+C to stop")
            delay = 1.0 / settings.STREAM_FPS
            skip_every = max(1, settings.CAMERA_SKIP_FRAMES)
            frame_counter = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[camera] WARNING: failed to read frame")
                    continue

                frame_counter += 1
                if frame_counter % skip_every != 0:
                    # keep preview responsive while reducing upstream load
                    cv2.imshow("Traffic Monitor", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    await asyncio.sleep(delay)
                    continue

                _, buffer = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, settings.JPEG_QUALITY],
                )
                await ws.send(buffer.tobytes())

                # receive annotated frame back (optional display)
                try:
                    data = await asyncio.wait_for(ws.recv(), timeout=0.5)
                    arr = cv2.imdecode(
                        __import__("numpy").frombuffer(data, dtype="uint8"),
                        cv2.IMREAD_COLOR,
                    )
                    if arr is not None:
                        cv2.imshow("Traffic Monitor", arr)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                except asyncio.TimeoutError:
                    pass

                await asyncio.sleep(delay)
    except (ConnectionRefusedError, OSError) as exc:
        print(f"[camera] connection failed: {exc}", file=sys.stderr)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    loop = asyncio.new_event_loop()
    signal.signal(signal.SIGINT, lambda *_: loop.stop())
    loop.run_until_complete(stream_camera())


if __name__ == "__main__":
    main()
