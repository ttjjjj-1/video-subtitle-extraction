from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build oversplit-labeled training examples for Siamese torch retraining."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--episode", type=str, required=True)
    parser.add_argument("--pairs-json", type=Path, required=True)
    parser.add_argument("--review-csv", type=Path, required=True)
    parser.add_argument("--min-iou", type=float, default=0.97)
    parser.add_argument("--max-time-gap-sec", type=float, default=0.5)
    parser.add_argument("--min-text-len", type=int, default=4)
    parser.add_argument("--min-text-len-ratio", type=float, default=0.8)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/oversplit_siamese/oversplit_pair_labeled_dataset.json"),
    )
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _to_abs(base: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p).resolve()


def _load_roots(config_path: Path) -> tuple[Path, Path]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    project_root = _to_abs(config_path.parent, str(raw["project_root"]))
    dataset_root = _to_abs(project_root, str(raw["dataset_root"]))
    return project_root, dataset_root


def _read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _phash(image: np.ndarray, bbox: dict[str, Any]) -> int:
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, int(float(bbox.get("x1", 0.0)))))
    y1 = max(0, min(h - 1, int(float(bbox.get("y1", 0.0)))))
    x2 = max(0, min(w, int(float(bbox.get("x2", 0.0)))))
    y2 = max(0, min(h, int(float(bbox.get("y2", 0.0)))))
    if x2 <= x1 or y2 <= y1:
        return 0
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    low = dct[:8, :8]
    med = float(np.median(low[1:, 1:])) if low.size > 1 else 0.0
    bits = (low > med).astype(np.uint8).flatten()
    value = 0
    for bit in bits.tolist():
        value = (value << 1) | int(bit)
    return int(value)


def _hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def main() -> None:
    args = _parse_args()
    project_root, dataset_root = _load_roots(args.config)
    frames_dir = dataset_root / args.episode / "frames"
    groups_path = project_root / "outputs" / args.episode / "groups.json"
    groups = list(_read_json(groups_path).get("groups", []))
    by_gid = {str(g.get("group_id", "")): g for g in groups}

    pairs = list(_read_json(args.pairs_json).get("records", []))
    pair_by_id = {str(p.get("oversplit_pair_id", "")): p for p in pairs}
    labels = _read_csv(args.review_csv)
    pair_records = list(_read_json(args.pairs_json).get("records", []))
    pair_feature_by_id = {str(r.get("oversplit_pair_id", "")): r for r in pair_records}

    image_cache: dict[str, np.ndarray | None] = {}
    filtered_out = {
        "missing_pair_record": 0,
        "time_or_iou": 0,
        "text_len_short": 0,
        "text_len_ratio": 0,
    }
    label_count = {"same": 0, "different": 0}

    def frame_image(frame_id: str) -> np.ndarray | None:
        key = str(frame_id)
        if key not in image_cache:
            image_cache[key] = _read_image(frames_dir / f"{key}.jpg")
        return image_cache[key]

    examples: list[dict[str, Any]] = []
    skipped = 0
    for row in labels:
        label_raw = str(row.get("human_label", "")).strip().lower()
        if label_raw not in {"0", "1", "2"}:
            continue
        pair_id = str(row.get("oversplit_pair_id", "")).strip()
        pair_features = pair_feature_by_id.get(pair_id)
        if pair_features is None:
            filtered_out["missing_pair_record"] += 1
            continue
        iou = float(pair_features.get("iou", 0.0))
        time_gap_sec = float(pair_features.get("time_gap_sec", 0.0))
        if iou < float(args.min_iou) or time_gap_sec > float(args.max_time_gap_sec):
            filtered_out["time_or_iou"] += 1
            continue
        left_len = int(pair_features.get("left_text_len", 0))
        right_len = int(pair_features.get("right_text_len", 0))
        if left_len < int(args.min_text_len) or right_len < int(args.min_text_len):
            filtered_out["text_len_short"] += 1
            continue
        len_ratio = min(left_len, right_len) / max(left_len, right_len, 1)
        if len_ratio < float(args.min_text_len_ratio):
            filtered_out["text_len_ratio"] += 1
            continue
        pair = pair_by_id.get(pair_id)
        if pair is None:
            skipped += 1
            continue
        left_gid = str(pair.get("left_group_id", ""))
        right_gid = str(pair.get("right_group_id", ""))
        left = by_gid.get(left_gid)
        right = by_gid.get(right_gid)
        if left is None or right is None:
            skipped += 1
            continue
        left_frame_id = str(left.get("representative_frame", ""))
        right_frame_id = str(right.get("representative_frame", ""))
        left_bbox = dict(left.get("representative_bbox", {}))
        right_bbox = dict(right.get("representative_bbox", {}))
        left_img = frame_image(left_frame_id)
        right_img = frame_image(right_frame_id)
        if left_img is None or right_img is None:
            skipped += 1
            continue
        left_hash = _phash(left_img, left_bbox)
        right_hash = _phash(right_img, right_bbox)
        lw = max(float(left_bbox.get("x2", 0.0)) - float(left_bbox.get("x1", 0.0)), 1.0)
        rw = max(float(right_bbox.get("x2", 0.0)) - float(right_bbox.get("x1", 0.0)), 1.0)
        lh = max(float(left_bbox.get("y2", 0.0)) - float(left_bbox.get("y1", 0.0)), 1.0)
        rh = max(float(right_bbox.get("y2", 0.0)) - float(right_bbox.get("y1", 0.0)), 1.0)
        frame_area = max(float(left_img.shape[0] * left_img.shape[1]), 1.0)
        area_ratio = ((lw * lh) + (rw * rh)) / (2.0 * frame_area)
        label_name = "same" if label_raw == "1" else "different"
        label_count[label_name] += 1
        examples.append(
            {
                "pair_id": pair_id,
                "label": label_name,
                "iou": float(pair.get("iou", 0.0)),
                "hash_distance": _hamming(left_hash, right_hash),
                "area_ratio": float(area_ratio),
                "duration_sec": float(pair.get("duration_sec", 0.0)),
                "time_gap_sec": float(pair.get("time_gap_sec", 0.0)),
                "width_delta_ratio": float(pair.get("width_delta_ratio", 0.0)),
                "height_delta_ratio": float(pair.get("height_delta_ratio", 0.0)),
                "left_conf": float(pair.get("left_conf", 0.0)),
                "right_conf": float(pair.get("right_conf", 0.0)),
                "left_frame_id": left_frame_id,
                "right_frame_id": right_frame_id,
                "left_frame_path": str((frames_dir / f"{left_frame_id}.jpg").resolve()),
                "right_frame_path": str((frames_dir / f"{right_frame_id}.jpg").resolve()),
                "left_bbox": left_bbox,
                "right_bbox": right_bbox,
            }
        )

    payload = {
        "type": "oversplit_pair_labeled_dataset_v1",
        "source_pairs_json": str(args.pairs_json),
        "source_review_csv": str(args.review_csv),
        "example_count": len(examples),
        "skipped_count": skipped,
        "label_count": label_count,
        "filters": {
            "min_iou": float(args.min_iou),
            "max_time_gap_sec": float(args.max_time_gap_sec),
            "min_text_len": int(args.min_text_len),
            "min_text_len_ratio": float(args.min_text_len_ratio),
            "filtered_out": filtered_out,
        },
        "examples": examples,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output_json)
    print(json.dumps({"example_count": len(examples), "skipped_count": skipped}, ensure_ascii=False))


if __name__ == "__main__":
    main()
