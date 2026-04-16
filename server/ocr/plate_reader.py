"""
Number plate reader — crop a region and run EasyOCR.

Workflow:
    1. Receive the full frame + a bounding box (of the vehicle).
    2. Crop the lower third of the vehicle bbox (where plates usually are).
    3. Run EasyOCR on the crop.
    4. Return the best text result or None.
"""

import numpy as np
import easyocr

from config import settings


class PlateReader:
    """Lazy-loaded EasyOCR reader (heavy init, so do it once)."""

    def __init__(self) -> None:
        self.reader = easyocr.Reader(
            settings.OCR_LANGUAGES,
            gpu=settings.OCR_GPU,
        )
        print("[ocr] EasyOCR loaded")

    def read(
        self,
        frame: np.ndarray,
        bbox: list[float] | None,
    ) -> str | None:
        """
        Attempt to read a license plate from the vehicle region.

        Returns cleaned plate text or None.
        """
        if bbox is None:
            return None

        x1, y1, x2, y2 = [int(c) for c in bbox]
        h = y2 - y1

        # Crop the lower third — most plates sit here
        plate_region = frame[y1 + int(h * 0.65) : y2, x1:x2]

        if plate_region.size == 0:
            return None

        results = self.reader.readtext(plate_region, detail=1)
        if not results:
            return None

        # Pick the result with highest confidence
        best = max(results, key=lambda r: r[2])
        text = best[1].strip().upper()

        return _clean_plate(text) if text else None


def _clean_plate(raw: str) -> str:
    """Remove non-alphanumeric noise from OCR output."""
    return "".join(ch for ch in raw if ch.isalnum() or ch == " ")
