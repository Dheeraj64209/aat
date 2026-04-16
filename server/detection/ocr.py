"""
Number plate extraction — crop, preprocess, OCR, clean.

Two-stage approach:
    1. CROP   — extract the likely plate region from a vehicle bbox
    2. READ   — preprocess the crop for OCR, run EasyOCR, clean the text

The class exposes two public methods:
    • extract(frame, bbox)       → {"plate_number": str, "confidence": float} | None
    • read(frame, bbox)          → str | None   (pipeline-compat shortcut)

EasyOCR is loaded ONCE at construction (heavy init ~2-4 s).
All image work is OpenCV on CPU — no GPU required.
"""

from __future__ import annotations

import logging
import re

import cv2
import numpy as np
import easyocr

from config import settings

logger = logging.getLogger(__name__)

# Minimum confidence to accept an OCR result
_MIN_OCR_CONFIDENCE = 0.25

# Regex: at least 1 letter and at least 1 digit (any plate in the world)
_PLATE_PATTERN = re.compile(r"(?=.*[A-Z])(?=.*\d)")

# Characters that OCR commonly confuses — map wrong → right
_CHAR_FIXES: dict[str, str] = {
    "O": "0",  # in digit positions
    "I": "1",
    "S": "5",
    "B": "8",
    "G": "6",
    "Z": "2",
    "D": "0",
}


class PlateOCR:
    """
    Lazy-loaded EasyOCR reader with a preprocessing pipeline tuned for
    number plates.
    """

    def __init__(self) -> None:
        self._reader = easyocr.Reader(
            settings.OCR_LANGUAGES,
            gpu=settings.OCR_GPU,
        )
        logger.info(
            "PlateOCR ready — languages=%s  gpu=%s",
            settings.OCR_LANGUAGES,
            settings.OCR_GPU,
        )

    # ── Public API ─────────────────────────────────

    def extract(
        self,
        frame: np.ndarray,
        bbox: list[float] | None,
    ) -> dict | None:
        """
        Full extraction: crop → preprocess → OCR → clean → validate.

        Returns
        -------
        dict  {"plate_number": str, "confidence": float}
        None  if no readable plate was found
        """
        crop = self._crop_plate_region(frame, bbox)
        if crop is None:
            return None

        processed = self._preprocess(crop)

        results = self._reader.readtext(
            processed,
            detail=1,                   # returns (bbox, text, conf)
            paragraph=False,            # keep individual text blocks
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ",
        )

        if not results:
            return None

        # Pick the result with highest confidence
        best_box, best_text, best_conf = max(results, key=lambda r: r[2])

        if best_conf < _MIN_OCR_CONFIDENCE:
            logger.debug("OCR below threshold: '%s' (%.2f)", best_text, best_conf)
            return None

        cleaned = _clean(best_text)
        if not cleaned:
            return None

        return {
            "plate_number": cleaned,
            "confidence": round(float(best_conf), 3),
        }

    def read(
        self,
        frame: np.ndarray,
        bbox: list[float] | None,
    ) -> str | None:
        """
        Pipeline-compatible shortcut — same signature as the old
        PlateReader.read().  Returns the plate string or None.
        """
        result = self.extract(frame, bbox)
        return result["plate_number"] if result else None

    # ── Crop ───────────────────────────────────────

    @staticmethod
    def _crop_plate_region(
        frame: np.ndarray,
        bbox: list[float] | None,
    ) -> np.ndarray | None:
        """
        Extract the most likely plate sub-region from a vehicle bbox.

        Strategy (works for cars AND motorcycles):
            • Take the full vehicle bbox
            • Crop the bottom 40 % vertically (plates sit low)
            • Crop the centre 80 % horizontally (skip wing mirrors / edges)
            • Pad by 5 px so OCR has some border breathing room
        """
        if bbox is None:
            return None

        h_frame, w_frame = frame.shape[:2]
        x1, y1, x2, y2 = [int(c) for c in bbox]

        # Clamp to frame bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w_frame, x2)
        y2 = min(h_frame, y2)

        box_h = y2 - y1
        box_w = x2 - x1
        if box_h < 10 or box_w < 10:
            return None

        # Vertical: bottom 40 %
        crop_y1 = y1 + int(box_h * 0.60)
        crop_y2 = y2

        # Horizontal: centre 80 %
        margin_x = int(box_w * 0.10)
        crop_x1 = x1 + margin_x
        crop_x2 = x2 - margin_x

        # Pad outward by 5 px (clamped)
        pad = 5
        crop_y1 = max(0, crop_y1 - pad)
        crop_y2 = min(h_frame, crop_y2 + pad)
        crop_x1 = max(0, crop_x1 - pad)
        crop_x2 = min(w_frame, crop_x2 + pad)

        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
        if crop.size == 0:
            return None

        return crop

    # ── Preprocess ─────────────────────────────────

    @staticmethod
    def _preprocess(crop: np.ndarray) -> np.ndarray:
        """
        Prepare a plate crop for OCR.

        Pipeline:
            1. Resize to a standard height (64 px) — EasyOCR works best
               on reasonably sized text, not tiny 15 px crops
            2. Convert to grayscale
            3. CLAHE contrast enhancement — handles shadows, night footage
            4. Gaussian blur (3×3) — reduce JPEG noise
            5. Otsu threshold → binary — EasyOCR gets clean black-on-white
        """
        # 1. Scale to standard height, keep aspect ratio
        target_h = 64
        h, w = crop.shape[:2]
        if h == 0:
            return crop
        scale = target_h / h
        resized = cv2.resize(
            crop,
            (int(w * scale), target_h),
            interpolation=cv2.INTER_CUBIC,
        )

        # 2. Grayscale
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        # 3. CLAHE contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # 4. Light blur to reduce noise
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

        # 5. Otsu binarisation
        _, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return binary


# ── Text cleaning ──────────────────────────────────


def _clean(raw: str) -> str | None:
    """
    Normalise OCR output into a plate-like string.

    Steps:
        1. Uppercase, strip whitespace
        2. Remove any character that isn't A-Z, 0-9, or space
        3. Collapse multiple spaces
        4. Validate: must contain at least 1 letter AND 1 digit
    """
    text = raw.upper().strip()

    # Keep only alphanumeric + space
    text = re.sub(r"[^A-Z0-9 ]", "", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if len(text) < 4:
        return None

    # Must look like a plate: at least one letter and one digit
    if not _PLATE_PATTERN.search(text):
        return None

    return text
