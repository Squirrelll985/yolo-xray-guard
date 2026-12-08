from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import CLASS_CN, CLASS_COLORS, FONT_CANDIDATES


@dataclass
class Detection:
    class_id: int
    class_name: str
    class_cn: str
    confidence: float
    bbox: list[float]

    def as_dict(self):
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "class_cn": self.class_cn,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 1) for v in self.bbox],
        }


@dataclass
class InferenceResult:
    annotated: np.ndarray
    detections: list[Detection] = field(default_factory=list)
    elapsed_ms: float = 0.0
    image_size: tuple[int, int] = (0, 0)

    @property
    def alarm(self):
        return bool(self.detections)

    def counts(self):
        result = {}
        for det in self.detections:
            result[det.class_cn] = result.get(det.class_cn, 0) + 1
        return result


def read_image(path: str | Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _font_path():
    for p in FONT_CANDIDATES:
        if p.exists():
            return str(p)
    return None


class Detector:
    def __init__(self, weights: str | Path, device: str = "auto", conf: float = 0.25, iou: float = 0.45, imgsz: int = 640, augment: bool = False):
        self.weights = str(weights)
        self.device = device
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.augment = bool(augment)
        self.model = None
        self.names = {}
        self._font_cache = {}
        self._loaded = False

    @property
    def loaded(self):
        return self._loaded

    def load(self):
        if self._loaded:
            return self
        from ultralytics import YOLO
        import torch

        from .models import cbam  # noqa: F401

        if not Path(self.weights).exists():
            raise FileNotFoundError(f"模型文件不存在：{self.weights}")
        if self.device == "auto":
            self.device = "0" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            self.augment = False
        self.model = YOLO(self.weights)
        self.names = self.model.names if isinstance(self.model.names, dict) else dict(enumerate(self.model.names))
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.model.predict(dummy, imgsz=self.imgsz, device=self.device, verbose=False)
        self._loaded = True
        return self

    def set_params(self, conf=None, iou=None):
        if conf is not None:
            self.conf = float(conf)
        if iou is not None:
            self.iou = float(iou)

    def infer(self, frame: np.ndarray, conf=None, iou=None) -> InferenceResult:
        if not self._loaded:
            self.load()
        import torch

        conf = self.conf if conf is None else float(conf)
        iou = self.iou if iou is None else float(iou)
        h, w = frame.shape[:2]
        if self.device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False,
            max_det=100,
            augment=self.augment,
        )
        if self.device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) * 1000.0
        r = results[0]
        dets: list[Detection] = []
        boxes = getattr(r, "boxes", None)
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.detach().cpu().numpy()
            scores = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            order = np.argsort(-scores)
            for i in order:
                cid = int(classes[i])
                en = str(self.names.get(cid, cid))
                dets.append(
                    Detection(
                        class_id=cid,
                        class_name=en,
                        class_cn=CLASS_CN.get(en, en),
                        confidence=float(scores[i]),
                        bbox=[float(xyxy[i][0]), float(xyxy[i][1]), float(xyxy[i][2]), float(xyxy[i][3])],
                    )
                )
        annotated = self.annotate(frame, dets)
        return InferenceResult(annotated=annotated, detections=dets, elapsed_ms=elapsed, image_size=(w, h))

    def _font(self, size):
        if size in self._font_cache:
            return self._font_cache[size]
        fp = _font_path()
        font = ImageFont.truetype(fp, size) if fp else ImageFont.load_default()
        self._font_cache[size] = font
        return font

    def annotate(self, frame: np.ndarray, detections: list[Detection]):
        if not detections:
            return frame.copy()
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image, "RGBA")
        width = max(2, round(min(w, h) / 300))
        font = self._font(max(15, round(min(w, h) / 34)))
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            x1 = max(0, min(w - 1, x1)); y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w - 1, x2)); y2 = max(0, min(h - 1, y2))
            color = CLASS_COLORS.get(det.class_name, (14, 116, 144))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            text = f"{det.class_cn} {det.confidence:.2f}"
            tb = draw.textbbox((0, 0), text, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = y1 - th - 10
            if ty < 0:
                ty = y1 + 2
            draw.rounded_rectangle([x1, ty, x1 + tw + 14, ty + th + 10], radius=4, fill=color + (235,))
            draw.text((x1 + 7, ty + 3), text, font=font, fill=(255, 255, 255, 255))
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
