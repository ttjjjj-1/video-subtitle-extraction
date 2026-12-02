from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.config import GeometryFilterConfig
from src.schemas.types import BBox


@dataclass
class DynamicCenterBand:
    center_x: float
    center_y: float
    half_width: float
    half_height: float
    sample_count: int

    def contains(self, box: BBox) -> bool:
        box_center_x = (box.x1 + box.x2) / 2.0
        box_center_y = box.center_y
        return (
            abs(box_center_x - self.center_x) <= self.half_width
            and abs(box_center_y - self.center_y) <= self.half_height
        )


class GeometryFilter:
    def __init__(self, cfg: GeometryFilterConfig) -> None:
        self._cfg = cfg

    def apply(
        self,
        boxes: list[BBox],
        frame_w: int,
        frame_h: int,
        dynamic_band: DynamicCenterBand | None = None,
    ) -> list[BBox]:
        frame_area = float(frame_w * frame_h)
        kept: list[BBox] = []
        for box in boxes:
            area_ratio = box.area / frame_area if frame_area > 0 else 0.0
            aspect = box.width / box.height if box.height > 0 else 0.0
            center_x_ratio = ((box.x1 + box.x2) / 2.0) / frame_w if frame_w > 0 else 0.0
            center_y_ratio = box.center_y / frame_h if frame_h > 0 else 0.0

            if area_ratio < self._cfg.min_area_ratio:
                continue
            if area_ratio > self._cfg.max_area_ratio:
                continue
            if aspect < self._cfg.min_aspect_ratio or aspect > self._cfg.max_aspect_ratio:
                continue
            if center_x_ratio < self._cfg.min_center_x_ratio:
                continue
            if center_x_ratio > self._cfg.max_center_x_ratio:
                continue
            if center_y_ratio < self._cfg.min_center_y_ratio:
                continue
            if center_y_ratio > self._cfg.max_center_y_ratio:
                continue
            if dynamic_band is not None and not dynamic_band.contains(box):
                continue

            kept.append(box)
        return kept

    def build_dynamic_center_band(self, boxes: list[BBox]) -> DynamicCenterBand | None:
        if not self._cfg.dynamic_center_enabled:
            return None

        strong_boxes = [box for box in boxes if box.conf >= self._cfg.dynamic_center_min_conf]
        if len(strong_boxes) < max(3, self._cfg.dynamic_center_warmup_hits // 3):
            return None

        center_x = np.array([((box.x1 + box.x2) / 2.0) for box in strong_boxes], dtype=np.float32)
        center_y = np.array([box.center_y for box in strong_boxes], dtype=np.float32)
        widths = np.array([box.width for box in strong_boxes], dtype=np.float32)
        heights = np.array([box.height for box in strong_boxes], dtype=np.float32)

        mean_x = float(center_x.mean())
        mean_y = float(center_y.mean())
        std_x = float(center_x.std())
        std_y = float(center_y.std())
        mean_w = float(widths.mean()) if len(widths) else 0.0
        mean_h = float(heights.mean()) if len(heights) else 0.0
        scale = self._cfg.dynamic_center_band_scale

        half_width = max(mean_w * 0.6, std_x * scale, 12.0)
        half_height = max(mean_h * 0.6, std_y * scale, 8.0)
        return DynamicCenterBand(
            center_x=mean_x,
            center_y=mean_y,
            half_width=half_width,
            half_height=half_height,
            sample_count=len(strong_boxes),
        )
