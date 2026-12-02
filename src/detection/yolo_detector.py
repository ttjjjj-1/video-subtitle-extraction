from __future__ import annotations

import pathlib
from pathlib import Path

from src.core.device import resolve_device
from src.schemas.types import BBox


class YoloDetector:
    def __init__(
        self,
        model_path: Path,
        image_size: int,
        conf: float,
        iou: float,
        max_det: int,
        device: str = "auto",
    ) -> None:
        # Work around Windows environments where Path.exists() may raise OSError
        # on protected system folders during ultralytics import-time git probing.
        original_exists = pathlib.Path.exists

        def safe_exists(path_obj: pathlib.Path) -> bool:
            try:
                return original_exists(path_obj)
            except OSError:
                return False

        pathlib.Path.exists = safe_exists
        try:
            from ultralytics import YOLO  # local import to apply patch before module import side effects
        finally:
            pathlib.Path.exists = original_exists

        self._model = YOLO(str(model_path))
        self._image_size = image_size
        self._conf = conf
        self._iou = iou
        self._max_det = max_det
        self._device = resolve_device(device)

    def predict_one(self, frame_path: Path) -> list[BBox]:
        return self.predict_batch([frame_path])[0]

    def predict_batch(self, frame_paths: list[Path]) -> list[list[BBox]]:
        if not frame_paths:
            return []
        results = self._model.predict(
            source=[str(frame_path) for frame_path in frame_paths],
            imgsz=self._image_size,
            conf=self._conf,
            iou=self._iou,
            max_det=self._max_det,
            device=self._device,
            verbose=False,
        )
        if not results:
            return [[] for _ in frame_paths]

        outputs: list[list[BBox]] = []
        for res in results:
            boxes = res.boxes
            if boxes is None:
                outputs.append([])
                continue

            output: list[BBox] = []
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy()
            for idx in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[idx].tolist()
                output.append(
                    BBox(
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        conf=float(conf[idx]),
                        cls_id=int(cls[idx]),
                    )
                )
            outputs.append(output)

        if len(outputs) < len(frame_paths):
            outputs.extend([[] for _ in range(len(frame_paths) - len(outputs))])
        return outputs
