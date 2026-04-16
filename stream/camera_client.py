"""
HTTP camera client — captures webcam frames and POSTs them to the
FastAPI backend as compressed JPEGs.

    python -m stream.camera_client

Uses requests (synchronous HTTP) instead of WebSocket so it works
behind proxies, load balancers, and firewall rules that block WS.

Bandwidth optimisations:
    1. JPEG quality capped at 60 (configurable)
    2. Frame resized to 640×480 before encoding
    3. Frame-skip counter drops N frames between sends
    4. Exponential back-off on connection errors
"""

import sys
import time
import os

import cv2
import requests

from config import settings

# ── Tunables ───────────────────────────────────────
SERVER_URL = os.getenv(
    "SERVER_URL",
    f"http://127.0.0.1:{settings.PORT}/api/frame",
)
JPEG_QUALITY = 60          # 0-100, lower = smaller payload
RESIZE_W = settings.FRAME_WIDTH    # 640
RESIZE_H = settings.FRAME_HEIGHT   # 480
TARGET_FPS = settings.STREAM_FPS   # 15
SKIP_FRAMES = max(1, settings.CAMERA_SKIP_FRAMES)  # send every Nth frame

# Back-off on repeated failures
BACKOFF_INIT = 1.0         # first retry wait (seconds)
BACKOFF_MAX = 30.0         # ceiling
BACKOFF_FACTOR = 2.0       # multiplier per consecutive failure


def open_camera() -> cv2.VideoCapture:
    """Open the default webcam and configure resolution."""
    cap = cv2.VideoCapture(settings.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESIZE_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESIZE_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # drop stale buffered frames

    if not cap.isOpened():
        print("[camera] ERROR: cannot open webcam", file=sys.stderr)
        sys.exit(1)

    print(f"[camera] opened webcam {settings.CAMERA_INDEX}  "
          f"({RESIZE_W}x{RESIZE_H} @ ~{TARGET_FPS} fps)")
    return cap


def encode_frame(frame) -> bytes:
    """Resize + JPEG-compress a BGR frame → bytes."""
    small = cv2.resize(frame, (RESIZE_W, RESIZE_H))
    ok, buf = cv2.imencode(
        ".jpg",
        small,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
    )
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def send_frame(session: requests.Session, jpeg_bytes: bytes) -> dict | None:
    """
    POST a single JPEG frame to the backend.

    Returns the JSON response on success, None on failure.
    """
    resp = session.post(
        SERVER_URL,
        files={"frame": ("frame.jpg", jpeg_bytes, "image/jpeg")},
        timeout=5,
    )
    resp.raise_for_status()
    return resp.json()


def stream() -> None:
    """Main capture-and-send loop with frame skipping and back-off."""
    cap = open_camera()
    session = requests.Session()
    frame_delay = 1.0 / TARGET_FPS
    backoff = BACKOFF_INIT
    frame_count = 0
    sent = 0

    print(f"[camera] streaming to {SERVER_URL}")
    print(f"[camera] skip={SKIP_FRAMES}  quality={JPEG_QUALITY}  "
          f"press Ctrl+C to stop")

    try:
        while True:
            loop_start = time.monotonic()

            # ── Capture ────────────────────────────
            ret, frame = cap.read()
            if not ret:
                print("[camera] WARNING: dropped frame", file=sys.stderr)
                time.sleep(0.01)
                continue

            frame_count += 1

            # ── Skip logic ─────────────────────────
            if frame_count % SKIP_FRAMES != 0:
                # still show local preview so the window stays responsive
                cv2.imshow("Camera Preview", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            # ── Encode + Send ──────────────────────
            try:
                jpeg = encode_frame(frame)
                result = send_frame(session, jpeg)

                sent += 1
                backoff = BACKOFF_INIT  # reset on success

                if result:
                    det = result.get("detections", 0)
                    vio = result.get("violations", 0)
                    if vio > 0:
                        print(f"[camera] frame #{sent}  "
                              f"detections={det}  violations={vio}")

            except requests.ConnectionError:
                print(f"[camera] server unreachable — "
                      f"retrying in {backoff:.0f}s", file=sys.stderr)
                time.sleep(backoff)
                backoff = min(backoff * BACKOFF_FACTOR, BACKOFF_MAX)
                continue

            except requests.Timeout:
                print("[camera] request timed out — skipping frame",
                      file=sys.stderr)
                continue

            except requests.HTTPError as exc:
                print(f"[camera] HTTP {exc.response.status_code}",
                      file=sys.stderr)
                time.sleep(backoff)
                backoff = min(backoff * BACKOFF_FACTOR, BACKOFF_MAX)
                continue

            # ── Local preview ──────────────────────
            cv2.imshow("Camera Preview", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            # ── FPS throttle ───────────────────────
            elapsed = time.monotonic() - loop_start
            sleep_time = frame_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n[camera] stopped by user")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        session.close()
        print(f"[camera] sent {sent} frames total")


if __name__ == "__main__":
    stream()
