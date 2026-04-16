"""
YOLOv5n model — loads from a local .pt file via torch.hub and runs
inference on single BGR frames.

    from server.detection.yolo_model import YOLOModel
    model = YOLOModel("models/yolov5n.pt")
    dets  = model.predict(frame)

CPU-specific optimisations applied at load time:
    1. torch.set_num_threads   — pin to physical cores, avoid hyper-thread thrash
    2. model.fuse()            — merge Conv+BN layers → fewer ops per forward pass
    3. torch.inference_mode    — disables autograd bookkeeping entirely (faster
                                 than torch.no_grad)
    4. float32 kept            — float16 is *slower* on CPU; stay full precision
    5. NMS conf / iou gates    — reject low-quality boxes before they hit Python
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from config import settings

logger = logging.getLogger(__name__)

# ── Pin CPU threads to physical cores ──────────────
# Hyper-threads share an ALU — using them for inference just adds
# context-switch overhead.  Half the logical count is a safe default.
_PHYSICAL_CORES = max(1, os.cpu_count() // 2)
torch.set_num_threads(_PHYSICAL_CORES)
torch.set_num_interop_threads(max(1, _PHYSICAL_CORES // 2))

# ── COCO class map (id → name) for traffic-relevant objects ──
TRAFFIC_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
}


@dataclass(slots=True)
class Detection:
    """One detected object — the structured format returned by predict()."""

    class_name: str
    class_id: int
    confidence: float
    bbox: list[float]          # [x1, y1, x2, y2]  pixel coords

    def to_dict(self) -> dict:
        return {
            "class_name": self.class_name,
            "class_id": self.class_id,
            "confidence": self.confidence,
            "bbox": self.bbox,
        }


class YOLOModel:
    """
    Low-level YOLOv5 wrapper — owns the PyTorch model and nothing else.

    Parameters
    ----------
    weights : str | Path
        Path to a local ``.pt`` file **or** a model name like ``"yolov5n"``
        (auto-downloaded on first use).
    img_size : int
        Inference resolution.  640 is the YOLOv5n sweet-spot.
    conf_thresh : float
        Minimum objectness × class confidence to keep a box.
    iou_thresh : float
        IoU threshold for non-max suppression.
    """

    def __init__(
        self,
        weights: str | Path = settings.MODEL_PATH,
        img_size: int = settings.YOLO_IMG_SIZE,
        conf_thresh: float = settings.YOLO_CONF_THRESHOLD,
        iou_thresh: float = settings.YOLO_IOU_THRESHOLD,
    ) -> None:
        self.img_size = img_size
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

        # ── Load model ─────────────────────────────
        weights_path = Path(weights)
        if weights_path.is_file():
            # Local .pt file
            logger.info("loading YOLOv5 weights from %s", weights_path)
            self.model = torch.hub.load(
                "ultralytics/yolov5",
                "custom",
                path=str(weights_path),
                force_reload=False,
            )
        else:
            # Fall back to named model (auto-download)
            name = weights_path.stem or "yolov5n"
            logger.info("downloading YOLOv5 model: %s", name)
            self.model = torch.hub.load(
                "ultralytics/yolov5",
                name,
                force_reload=False,
            )

        # ── CPU optimisations ──────────────────────
        self.model.cpu()
        self.model.eval()
        # Some torch.hub yolov5 builds return an AutoShape wrapper without fuse().
        if hasattr(self.model, "fuse"):
            self.model.fuse()                   # Conv+BN → single layer

        self.model.conf = self.conf_thresh      # pre-NMS confidence gate
        self.model.iou = self.iou_thresh        # NMS IoU threshold
        self.model.max_det = settings.YOLO_MAX_DETECTIONS
        self.model.classes = list(TRAFFIC_CLASSES.keys())  # filter at NMS

        # pre-warm: first inference is always slow (kernel alloc)
        dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        self._infer(dummy)

        logger.info(
            "YOLOv5 ready — threads=%d  img=%d  conf=%.2f  iou=%.2f",
            _PHYSICAL_CORES, self.img_size, self.conf_thresh, self.iou_thresh,
        )

    # ── Public API ─────────────────────────────────

    def predict(self, frame: np.ndarray) -> list[Detection]:
        """
        Run inference on a single BGR numpy frame.

        Returns
        -------
        list[Detection]
            Filtered, NMS-ed detections — only traffic-relevant classes.
        """
        raw = self._infer(frame)
        return self._parse(raw)

    # ── Internals ──────────────────────────────────

    def _infer(self, frame: np.ndarray):
        """Forward pass inside inference_mode (no autograd overhead)."""
        with torch.inference_mode():
            results = self.model(frame, size=self.img_size)
        return results

    def _parse(self, results) -> list[Detection]:
        """
        Convert the torch.hub result tensor into Detection objects.

        The results.xyxy[0] tensor has columns:
            [x1, y1, x2, y2, confidence, class_id]
        """
        detections: list[Detection] = []
        preds = results.xyxy[0].cpu().numpy()      # (N, 6)

        for row in preds:
            x1, y1, x2, y2, conf, cls_id = row
            cls_id = int(cls_id)

            class_name = TRAFFIC_CLASSES.get(cls_id)
            if class_name is None:
                continue                            # not traffic-relevant

            detections.append(Detection(
                class_name=class_name,
                class_id=cls_id,
                confidence=float(conf),
                bbox=[float(x1), float(y1), float(x2), float(y2)],
            ))

        return detections
