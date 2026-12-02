from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import csv

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.grouping.semantic_grouper import calc_phash, hamming_distance, iou
from src.schemas.types import BBox


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_label_overrides(path: Path) -> tuple[dict[str, str], set[str]]:
    def normalize_label(raw: str) -> str:
        s = str(raw or "").strip().lower()
        mapping = {
            "s": "same",
            "same": "same",
            "d": "different",
            "different": "different",
            "u": "uncertain",
            "uncertain": "uncertain",
        }
        return mapping.get(s, "")

    if not path.exists():
        return {}, set()
    if path.suffix.lower() == ".csv":
        overrides: dict[str, str] = {}
        exclude_ids: set[str] = set()
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pair_id = str(row.get("pair_id", "")).strip()
                label = normalize_label(str(row.get("human_label", "")))
                if not pair_id:
                    continue
                if label == "uncertain":
                    exclude_ids.add(pair_id)
                    continue
                if label in {"same", "different"}:
                    overrides[pair_id] = label
        return overrides, exclude_ids
    raw = _read_json(path)
    if not isinstance(raw, dict):
        return {}, set()
    overrides: dict[str, str] = {}
    for k, v in raw.items():
        label = normalize_label(str(v))
        if label in {"same", "different"}:
            overrides[str(k)] = label
    return overrides, set()


def _read_image(path: str) -> np.ndarray | None:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def _bbox_from_dict(raw: dict) -> BBox:
    return BBox(
        x1=float(raw["x1"]),
        y1=float(raw["y1"]),
        x2=float(raw["x2"]),
        y2=float(raw["y2"]),
        conf=float(raw.get("conf", 0.0)),
        cls_id=int(raw.get("cls_id", 0)),
    )


def _ratio_delta(a: float, b: float) -> float:
    base = max(abs(a), abs(b), 1e-6)
    return abs(a - b) / base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build grouping-stage pair dataset with geometric and hash features.")
    parser.add_argument("--coarse-groups", type=Path, required=True)
    parser.add_argument("--bootstrap-pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--label-overrides",
        type=Path,
        default=None,
        help="Optional JSON(pair_id->label) or CSV(with pair_id,human_label) for human label overrides.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coarse_payload = _read_json(args.coarse_groups)
    pair_payload = _read_json(args.bootstrap_pairs)
    overrides: dict[str, str] = {}
    exclude_ids: set[str] = set()
    if args.label_overrides is not None:
        overrides, exclude_ids = _read_label_overrides(args.label_overrides)

    coarse_groups = coarse_payload.get("groups", [])
    pair_items = pair_payload.get("pairs", [])

    coarse_by_id: dict[str, dict] = {}
    frame_to_group: dict[str, dict] = {}
    frame_lookup: dict[str, dict] = {}
    for coarse in coarse_groups:
        group_id = str(coarse.get("coarse_group_id", ""))
        coarse_by_id[group_id] = coarse
        for item in coarse.get("frame_items", []):
            frame_id = str(item.get("frame_id", ""))
            frame_lookup[frame_id] = item
            frame_to_group[frame_id] = coarse

    image_cache: dict[str, np.ndarray | None] = {}
    phash_cache: dict[str, int] = {}

    def frame_image(frame_id: str) -> np.ndarray | None:
        item = frame_lookup.get(frame_id)
        if not item:
            return None
        frame_path = str(item.get("frame_path", ""))
        if frame_path not in image_cache:
            image_cache[frame_path] = _read_image(frame_path)
        return image_cache[frame_path]

    def frame_hash(frame_id: str) -> int:
        if frame_id in phash_cache:
            return phash_cache[frame_id]
        item = frame_lookup.get(frame_id)
        if not item:
            phash_cache[frame_id] = 0
            return 0
        image = frame_image(frame_id)
        if image is None:
            phash_cache[frame_id] = 0
            return 0
        bbox = _bbox_from_dict(item["bbox"])
        value = calc_phash(image, bbox)
        phash_cache[frame_id] = value
        return value

    examples: list[dict] = []
    skipped = 0
    for pair in pair_items:
        left_id = str(pair.get("left_frame_id", ""))
        right_id = str(pair.get("right_frame_id", ""))
        left = frame_lookup.get(left_id)
        right = frame_lookup.get(right_id)
        if not left or not right:
            skipped += 1
            continue

        left_bbox = _bbox_from_dict(left["bbox"])
        right_bbox = _bbox_from_dict(right["bbox"])
        left_group = frame_to_group[left_id]
        right_group = frame_to_group[right_id]
        left_img = frame_image(left_id)
        right_img = frame_image(right_id)
        if left_img is None or right_img is None:
            skipped += 1
            continue
        left_h, left_w = left_img.shape[:2]
        right_h, right_w = right_img.shape[:2]
        left_area_ratio = left_bbox.area / max(float(left_h * left_w), 1.0)
        right_area_ratio = right_bbox.area / max(float(right_h * right_w), 1.0)
        area_ratio = (left_area_ratio + right_area_ratio) / 2.0

        left_duration = float(left_group["end_ts"]) - float(left_group["start_ts"])
        right_duration = float(right_group["end_ts"]) - float(right_group["start_ts"])
        duration_sec = max(left_duration, right_duration)

        left_ts = float(left.get("timestamp", 0.0))
        right_ts = float(right.get("timestamp", 0.0))
        time_gap_sec = abs(left_ts - right_ts)

        pair_id = str(pair["pair_id"])
        if pair_id in exclude_ids:
            skipped += 1
            continue
        label = overrides.get(pair_id, str(pair.get("label", "")))
        example = {
            "pair_id": pair_id,
            "left_frame_id": left_id,
            "right_frame_id": right_id,
            "left_coarse_group_id": str(left_group.get("coarse_group_id", "")),
            "right_coarse_group_id": str(right_group.get("coarse_group_id", "")),
            "left_frame_path": str(left.get("frame_path", "")),
            "right_frame_path": str(right.get("frame_path", "")),
            "left_bbox": {
                "x1": round(left_bbox.x1, 4),
                "y1": round(left_bbox.y1, 4),
                "x2": round(left_bbox.x2, 4),
                "y2": round(left_bbox.y2, 4),
                "conf": round(left_bbox.conf, 4),
                "cls_id": int(left_bbox.cls_id),
            },
            "right_bbox": {
                "x1": round(right_bbox.x1, 4),
                "y1": round(right_bbox.y1, 4),
                "x2": round(right_bbox.x2, 4),
                "y2": round(right_bbox.y2, 4),
                "conf": round(right_bbox.conf, 4),
                "cls_id": int(right_bbox.cls_id),
            },
            "left_timestamp": left_ts,
            "right_timestamp": right_ts,
            "time_gap_sec": round(time_gap_sec, 4),
            "duration_sec": round(duration_sec, 4),
            "left_conf": float(left.get("conf", 0.0)),
            "right_conf": float(right.get("conf", 0.0)),
            "iou": round(iou(left_bbox, right_bbox), 4),
            "hash_distance": int(hamming_distance(frame_hash(left_id), frame_hash(right_id))),
            "area_ratio": round(area_ratio, 6),
            "width_delta_ratio": round(_ratio_delta(left_bbox.width, right_bbox.width), 6),
            "height_delta_ratio": round(_ratio_delta(left_bbox.height, right_bbox.height), 6),
            "label": label,
            "bootstrap_confidence": str(pair.get("bootstrap_confidence", "")),
        }
        examples.append(example)

    payload = {
        "source_coarse_groups": str(args.coarse_groups),
        "source_bootstrap_pairs": str(args.bootstrap_pairs),
        "example_count": len(examples),
        "skipped_count": skipped,
        "examples": examples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
