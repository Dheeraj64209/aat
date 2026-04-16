"""
Detector — public interface consumed by the processing pipeline.

Delegates all model work to YOLOModel (yolo_model.py) and converts
its Detection dataclasses into the plain dicts that tracker.py and
the rest of the system expect.
"""

import numpy as np

from server.detection.yolo_model import YOLOModel


class Detector:
    """Thin adapter: YOLOModel → list[dict] for the pipeline."""

    def __init__(self) -> None:
        self.model = YOLOModel()

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run inference on a single BGR frame.

        Returns
        -------
        list[dict]
            Each dict has:
            {
                "bbox": [x1, y1, x2, y2],
                "confidence": float,
                "class_id": int,
                "class_name": str,
            }
        """
        return [d.to_dict() for d in self.model.predict(frame)]
