"""
Central configuration — every tunable lives here.
Import as: from config import settings
"""

import os
from pathlib import Path


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    # ── Paths ──────────────────────────────────────
    BASE_DIR: Path = Path(__file__).resolve().parent
    DATA_DIR: Path = BASE_DIR / "data"
    SNAPSHOTS_DIR: Path = DATA_DIR / "snapshots"
    DB_PATH: Path = DATA_DIR / "violations.db"
    MODEL_PATH: Path = BASE_DIR / "models" / "yolov5n.pt"

    # ── Camera / Stream ────────────────────────────
    CAMERA_INDEX: int = _env_int("CAMERA_INDEX", 0)           # 0 = default webcam
    FRAME_WIDTH: int = _env_int("FRAME_WIDTH", 512)
    FRAME_HEIGHT: int = _env_int("FRAME_HEIGHT", 384)
    STREAM_FPS: int = _env_int("STREAM_FPS", 10)
    JPEG_QUALITY: int = _env_int("JPEG_QUALITY", 60)          # lower bytes per frame on weak CPUs
    CAMERA_SKIP_FRAMES: int = _env_int("CAMERA_SKIP_FRAMES", 2)  # send every Nth frame from camera client

    # ── Runtime performance controls ────────────────
    PIPELINE_FRAME_SKIP: int = _env_int("PIPELINE_FRAME_SKIP", 2)  # process every Nth received frame
    PIPELINE_BATCH_SIZE: int = _env_int("PIPELINE_BATCH_SIZE", 3)  # micro-batch pull, process freshest frame

    # ── YOLOv5 ─────────────────────────────────────
    YOLO_MODEL: str = _env_str("YOLO_MODEL", "yolov5n")      # nano variant for low-end hw
    YOLO_CONF_THRESHOLD: float = _env_float("YOLO_CONF_THRESHOLD", 0.45)
    YOLO_IOU_THRESHOLD: float = _env_float("YOLO_IOU_THRESHOLD", 0.45)
    YOLO_IMG_SIZE: int = _env_int("YOLO_IMG_SIZE", 416)
    YOLO_MAX_DETECTIONS: int = _env_int("YOLO_MAX_DETECTIONS", 30)

    # ── DeepSORT ───────────────────────────────────
    MAX_AGE: int = 30               # frames before track is dropped
    N_INIT: int = 3                 # detections before track is confirmed
    MAX_IOU_DISTANCE: float = 0.7

    # ── Violation Rules ────────────────────────────
    SPEED_LIMIT_KMH: float = _env_float("SPEED_LIMIT_KMH", 60.0)
    PIXELS_PER_METER: float = _env_float("PIXELS_PER_METER", 8.0)   # calibrate per camera
    STOP_LINE_Y: int = _env_int("STOP_LINE_Y", 400)          # y-pixel of the stop line

    # ── EasyOCR ────────────────────────────────────
    OCR_LANGUAGES: list[str] = ["en"]
    OCR_GPU: bool = _env_bool("OCR_GPU", False)           # CPU-only for low-end PC

    # ── Server ─────────────────────────────────────
    HOST: str = _env_str("HOST", "0.0.0.0")
    PORT: int = _env_int("PORT", 8000)

    @property
    def database_url(self) -> str:
        return f"sqlite+aiosqlite:///{self.DB_PATH}"


settings = Settings()
