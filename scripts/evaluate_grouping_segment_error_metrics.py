from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate grouping segment error metrics from manual segment review actions."
    )
    parser.add_argument("--review-csv", type=Path, required=True, help="segment_gold_review.csv")
    parser.add_argument("--output-json", type=Path, required=True, help="grouping_segment_error_metrics.json")
    parser.add_argument("--output-md", type=Path, required=True, help="grouping_segment_error_metrics.md")
    return parser.parse_args()


def _norm_action(raw: str) -> str:
    s = str(raw or "").strip().lower()
    if s in {"", "keep"}:
        return "keep"
    if s in {"adjust", "update_range"}:
        return "adjust"
    if s == "drop":
        return "drop"
    if s == "split":
        return "split"
    if s == "merge":
        return "merge"
    return s


def _safe_div(n: int, d: int) -> float:
    if d <= 0:
        return 0.0
    return round(float(n) / float(d), 6)


def main() -> None:
    args = parse_args()
    if not args.review_csv.exists():
        raise FileNotFoundError(f"Missing review csv: {args.review_csv}")

    total_pred_segments = 0
    keep_count = 0
    adjust_count = 0
    drop_count = 0
    split_count = 0
    merge_count = 0
    unknown_action_count = 0

    with args.review_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gid = str(row.get("original_group_id", "")).strip()
            if not gid:
                continue
            total_pred_segments += 1
            action = _norm_action(row.get("action", ""))
            if action == "keep":
                keep_count += 1
            elif action == "adjust":
                adjust_count += 1
            elif action == "drop":
                drop_count += 1
            elif action == "split":
                split_count += 1
            elif action == "merge":
                merge_count += 1
            else:
                unknown_action_count += 1

    # Per requested semantics:
    # - drop: over-split (redundant / fragmented prediction)
    # - merge: multiple pred segments should merge -> also over-split
    over_split_count = drop_count + merge_count
    kept_gold_segments = max(0, total_pred_segments - over_split_count)

    # Over-merge from split annotations only.
    # If no split annotations present, do not pretend 0; mark unknown.
    if split_count > 0:
        over_merge_count: int | str = split_count
        over_merge_status = "from_split_annotations"
    else:
        over_merge_count = "requires_boundary_split_annotations"
        over_merge_status = "unknown"

    payload: dict = {
        "review_csv": str(args.review_csv),
        "action_semantics": {
            "keep": "prediction kept as correct segment",
            "adjust": "boundary adjustment only; not over-split/over-merge",
            "drop": "redundant or wrongly split segment; counts as over-split",
            "split": "prediction should split into multiple gold segments; counts as over-merge",
            "merge": "multiple predictions should merge into one gold segment; counts as over-split",
        },
        "total_pred_segments": total_pred_segments,
        "kept_gold_segments": kept_gold_segments,
        "drop_count": drop_count,
        "merge_count": merge_count,
        "split_count": split_count,
        "boundary_adjust_count": adjust_count,
        "keep_count": keep_count,
        "unknown_action_count": unknown_action_count,
        "over_split_count": over_split_count,
        "over_split_rate_by_pred": _safe_div(over_split_count, total_pred_segments),
        "over_split_rate_by_gold": _safe_div(over_split_count, kept_gold_segments),
        "over_merge_count": over_merge_count,
        "over_merge_status": over_merge_status,
        "notes": [
            "This review protocol treats drop/merge as over-split signals.",
            "Therefore over_split_count should not be 0 unless drop_count=0 and merge_count=0.",
        ],
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Grouping Segment Error Metrics",
        "",
        f"- review_csv: `{args.review_csv}`",
        f"- total_pred_segments: **{total_pred_segments}**",
        f"- kept_gold_segments: **{kept_gold_segments}**",
        f"- drop_count: **{drop_count}**",
        f"- merge_count: **{merge_count}**",
        f"- split_count: **{split_count}**",
        f"- boundary_adjust_count: **{adjust_count}**",
        "",
        "## Over-Split",
        f"- over_split_count = drop_count + merge_count = **{over_split_count}**",
        f"- over_split_rate_by_pred = over_split_count / total_pred_segments = **{payload['over_split_rate_by_pred']}**",
        f"- over_split_rate_by_gold = over_split_count / kept_gold_segments = **{payload['over_split_rate_by_gold']}**",
        "",
        "## Over-Merge",
        f"- over_merge_count: **{over_merge_count}**",
        f"- over_merge_status: **{over_merge_status}**",
        "",
        "## Note",
        "- 本次人工标注以 drop 表示误拆/重复段，因此 over_split_count 不可能为 0，除非 drop_count=0（且 merge_count=0）。",
    ]
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(str(args.output_json))
    print(str(args.output_md))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
