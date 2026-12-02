from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build oversplit-only adjacent pair dataset for post-group Siamese merge gate."
    )
    parser.add_argument("--groups-json", type=Path, required=True)
    parser.add_argument("--review-csv", type=Path, required=True)
    parser.add_argument("--ocr-json", type=Path, required=True)
    parser.add_argument("--min-iou", type=float, default=0.97)
    parser.add_argument("--max-time-gap-sec", type=float, default=0.5)
    parser.add_argument("--min-text-len", type=int, default=4)
    parser.add_argument("--min-text-len-ratio", type=float, default=0.8)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("outputs/oversplit_siamese/oversplit_pair_dataset.json"),
    )
    parser.add_argument("--max-negative-per-positive", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _normalize_text(s: str) -> str:
    return "".join(str(s).strip().split())


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _text_distance_ratio(a: str, b: str) -> float:
    x = _normalize_text(a)
    y = _normalize_text(b)
    base = max(len(x), len(y), 1)
    return _edit_distance(x, y) / base


def _frame_num(frame_id: str) -> int:
    token = "".join(ch for ch in str(frame_id) if ch.isdigit())
    return int(token) if token else -1


def _bbox_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax1 = float(a.get("x1", 0.0))
    ay1 = float(a.get("y1", 0.0))
    ax2 = float(a.get("x2", 0.0))
    ay2 = float(a.get("y2", 0.0))
    bx1 = float(b.get("x1", 0.0))
    by1 = float(b.get("y1", 0.0))
    bx2 = float(b.get("x2", 0.0))
    by2 = float(b.get("y2", 0.0))
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _ratio_delta(a: float, b: float) -> float:
    denom = max(max(abs(a), abs(b)), 1e-6)
    return abs(a - b) / denom


def _pair_features(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    lb = dict(left.get("representative_bbox", {}))
    rb = dict(right.get("representative_bbox", {}))
    lw = max(float(lb.get("x2", 0.0)) - float(lb.get("x1", 0.0)), 1.0)
    rw = max(float(rb.get("x2", 0.0)) - float(rb.get("x1", 0.0)), 1.0)
    lh = max(float(lb.get("y2", 0.0)) - float(lb.get("y1", 0.0)), 1.0)
    rh = max(float(rb.get("y2", 0.0)) - float(rb.get("y1", 0.0)), 1.0)
    lc_x = (float(lb.get("x1", 0.0)) + float(lb.get("x2", 0.0))) / 2.0
    rc_x = (float(rb.get("x1", 0.0)) + float(rb.get("x2", 0.0))) / 2.0
    lc_y = (float(lb.get("y1", 0.0)) + float(lb.get("y2", 0.0))) / 2.0
    rc_y = (float(rb.get("y1", 0.0)) + float(rb.get("y2", 0.0))) / 2.0
    return {
        "iou": round(_bbox_iou(lb, rb), 6),
        "time_gap_sec": round(
            max(0.0, float(right.get("start_ts", 0.0)) - float(left.get("end_ts", 0.0))),
            6,
        ),
        "duration_sec": round(
            max(
                float(left.get("end_ts", 0.0)) - float(left.get("start_ts", 0.0)),
                float(right.get("end_ts", 0.0)) - float(right.get("start_ts", 0.0)),
            ),
            6,
        ),
        "width_delta_ratio": round(_ratio_delta(lw, rw), 6),
        "height_delta_ratio": round(_ratio_delta(lh, rh), 6),
        "center_dx_ratio": round(abs(lc_x - rc_x) / max(lw, rw, 1.0), 6),
        "center_dy_ratio": round(abs(lc_y - rc_y) / max(lh, rh, 1.0), 6),
        "left_conf": round(float(left.get("mean_conf", 0.0)), 6),
        "right_conf": round(float(right.get("mean_conf", 0.0)), 6),
    }


def main() -> None:
    args = _parse_args()
    random.seed(int(args.seed))

    groups_payload = _read_json(args.groups_json)
    groups = list(groups_payload.get("groups", []))
    review_rows = _read_csv(args.review_csv)
    ocr_payload = _read_json(args.ocr_json)
    ocr_items = list(ocr_payload.get("items", []))
    text_by_group_id = {
        str(item.get("group_id", "")).strip(): str(item.get("text", "")).strip()
        for item in ocr_items
        if str(item.get("group_id", "")).strip()
    }

    action_by_gid = {
        str(row.get("original_group_id", "")).strip(): str(row.get("action", "")).strip().lower()
        for row in review_rows
    }

    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    filtered_out = {
        "time_or_iou": 0,
        "text_empty_or_short": 0,
        "text_len_mismatch": 0,
    }

    for idx in range(len(groups) - 1):
        left = groups[idx]
        right = groups[idx + 1]
        left_gid = str(left.get("group_id", ""))
        right_gid = str(right.get("group_id", ""))
        left_action = action_by_gid.get(left_gid, "")
        right_action = action_by_gid.get(right_gid, "")
        if not left_action or not right_action:
            continue
        pair = {
            "oversplit_pair_id": f"{left_gid}__{right_gid}",
            "dataset_type": "oversplit_adjacent_pairs_v1",
            "left_group_id": left_gid,
            "right_group_id": right_gid,
            "left_action": left_action,
            "right_action": right_action,
            "left_start_frame_num": _frame_num(str(left.get("frame_ids", [""])[0])),
            "left_end_frame_num": _frame_num(str(left.get("frame_ids", [""])[-1])),
            "right_start_frame_num": _frame_num(str(right.get("frame_ids", [""])[0])),
            "right_end_frame_num": _frame_num(str(right.get("frame_ids", [""])[-1])),
        }
        pair.update(_pair_features(left, right))
        left_text = text_by_group_id.get(left_gid, "")
        right_text = text_by_group_id.get(right_gid, "")
        pair["left_text"] = left_text
        pair["right_text"] = right_text
        pair["left_text_len"] = len(_normalize_text(left_text))
        pair["right_text_len"] = len(_normalize_text(right_text))
        pair["text_distance_ratio"] = round(_text_distance_ratio(left_text, right_text), 6)

        # Targeted sampling: keep only near-identical box/time candidates first.
        if float(pair["time_gap_sec"]) > float(args.max_time_gap_sec) or float(pair["iou"]) < float(args.min_iou):
            filtered_out["time_or_iou"] += 1
            continue

        # Text-aware constraints: require non-trivial text length and comparable lengths.
        left_len = int(pair["left_text_len"])
        right_len = int(pair["right_text_len"])
        if left_len < int(args.min_text_len) or right_len < int(args.min_text_len):
            filtered_out["text_empty_or_short"] += 1
            continue
        len_ratio = min(left_len, right_len) / max(left_len, right_len, 1)
        pair["text_len_ratio"] = round(float(len_ratio), 6)
        if len_ratio < float(args.min_text_len_ratio):
            filtered_out["text_len_mismatch"] += 1
            continue

        # oversplit-only positive: at least one side is labeled drop.
        if left_action == "drop" or right_action == "drop":
            pair["oversplit_label"] = 1
            pair["oversplit_label_name"] = "merge_back"
            positives.append(pair)
            continue
        # conservative negative: both sides are kept/adjusted.
        if left_action in {"keep", "adjust"} and right_action in {"keep", "adjust"}:
            pair["oversplit_label"] = 0
            pair["oversplit_label_name"] = "keep_split"
            negatives.append(pair)

    max_neg = max(0, int(args.max_negative_per_positive)) * len(positives)
    if max_neg and len(negatives) > max_neg:
        negatives = random.sample(negatives, k=max_neg)

    dataset = positives + negatives
    random.shuffle(dataset)

    payload = {
        "dataset_type": "oversplit_adjacent_pairs_v1",
        "note": "This dataset is oversplit-only and must not be mixed with grouping_pair_dataset.",
        "source_groups_json": str(args.groups_json),
        "source_review_csv": str(args.review_csv),
        "record_count": len(dataset),
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "filters": {
            "min_iou": float(args.min_iou),
            "max_time_gap_sec": float(args.max_time_gap_sec),
            "min_text_len": int(args.min_text_len),
            "min_text_len_ratio": float(args.min_text_len_ratio),
            "filtered_out": filtered_out,
        },
        "records": dataset,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output_json)
    print(
        json.dumps(
            {
                "record_count": len(dataset),
                "positive_count": len(positives),
                "negative_count": len(negatives),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
