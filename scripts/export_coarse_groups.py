from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.core.config import load_config
from src.data.dataset_index import build_episode_index
from src.detection.geometry_filter import DynamicCenterBand, GeometryFilter
from src.detection.yolo_detector import YoloDetector
from src.grouping.coarse_grouper import CoarseGrouper
from src.grouping.semantic_grouper import FrameHit
from src.pipeline.runner import FrameCache


def main() -> None:
    parser = argparse.ArgumentParser(description="Export conservative coarse groups for grouping-stage Siamese bootstrap.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--episode", type=str, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means all frames.")
    parser.add_argument("--coarse-min-iou", type=float, default=0.5)
    args = parser.parse_args()

    cfg = load_config(args.config.resolve())
    episode_dir = cfg.dataset_root / args.episode
    frame_items = build_episode_index(episode_dir, cfg.default_fps)
    if args.max_frames and args.max_frames > 0:
        frame_items = frame_items[: args.max_frames]

    detector = YoloDetector(
        model_path=cfg.model_path,
        image_size=cfg.image_size,
        conf=cfg.confidence_threshold,
        iou=cfg.iou_threshold,
        max_det=cfg.max_det,
    )
    geo_filter = GeometryFilter(cfg.geometry)
    frame_cache = FrameCache(cfg.frame_cache_size)

    hits: list[FrameHit] = []
    warmup_boxes: list[object] = []
    dynamic_band: DynamicCenterBand | None = None

    batch_size = max(1, cfg.detect_batch_size)
    for start in range(0, len(frame_items), batch_size):
        batch = frame_items[start : start + batch_size]
        batch_paths = [item.frame_path for item in batch]
        batch_boxes = detector.predict_batch(batch_paths)
        for item, boxes in zip(batch, batch_boxes, strict=False):
            image = frame_cache.get(item.frame_path)
            if image is None:
                continue
            h, w = image.shape[:2]
            boxes = geo_filter.apply(boxes, w, h, dynamic_band=dynamic_band)
            if not boxes:
                continue
            best = max(boxes, key=lambda b: b.conf)
            if dynamic_band is None and cfg.geometry.dynamic_center_enabled:
                warmup_boxes.append(best)
                if len(warmup_boxes) >= cfg.geometry.dynamic_center_warmup_hits:
                    candidate_band = geo_filter.build_dynamic_center_band(warmup_boxes)
                    if candidate_band is not None:
                        dynamic_band = candidate_band
            hits.append(
                FrameHit(
                    frame_id=item.frame_id,
                    frame_path=str(item.frame_path),
                    timestamp=item.timestamp,
                    conf=best.conf,
                    box=best,
                    phash=0,
                )
            )

    grouper = CoarseGrouper(cfg.grouping, coarse_min_iou=args.coarse_min_iou)
    groups = grouper.group(hits)

    payload = {
        "episode": args.episode,
        "frame_count": len(frame_items),
        "hit_count": len(hits),
        "coarse_group_count": len(groups),
        "coarse_min_iou": args.coarse_min_iou,
        "groups": [group.to_dict() for group in groups],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
