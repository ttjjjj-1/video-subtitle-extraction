from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _norm_label(raw: str) -> str:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate grouping pair review results and report over-merge / over-split metrics."
    )
    parser.add_argument("--input-csv", type=Path, required=True, help="review_pairs_all.csv or review_pairs_labeled.csv")
    parser.add_argument("--output", type=Path, required=True, help="output metrics json")
    return parser.parse_args()


def _safe_div(n: int, d: int) -> float:
    if d <= 0:
        return 0.0
    return round(float(n) / float(d), 6)


def main() -> None:
    args = parse_args()
    if not args.input_csv.exists():
        raise FileNotFoundError(f"Missing input csv: {args.input_csv}")

    total_rows = 0
    labeled_rows = 0
    blank_rows = 0
    invalid_rows = 0
    uncertain_rows = 0

    auto_same = 0
    auto_different = 0
    human_same = 0
    human_different = 0

    same_to_different = 0  # over-merge: predicted same, human says different
    different_to_same = 0  # over-split: predicted different, human says same
    unchanged = 0

    with args.input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            auto = _norm_label(str(row.get("auto_label", "")))
            human = _norm_label(str(row.get("human_label", "")))

            if auto == "same":
                auto_same += 1
            elif auto == "different":
                auto_different += 1

            if human == "":
                blank_rows += 1
                continue
            if human == "uncertain":
                uncertain_rows += 1
                labeled_rows += 1
                continue
            if human not in {"same", "different"}:
                invalid_rows += 1
                continue

            labeled_rows += 1
            if human == "same":
                human_same += 1
            else:
                human_different += 1

            if auto not in {"same", "different"}:
                continue

            if auto == "same" and human == "different":
                same_to_different += 1
            elif auto == "different" and human == "same":
                different_to_same += 1
            elif auto == human:
                unchanged += 1

    comparable = same_to_different + different_to_same + unchanged
    payload = {
        "input_csv": str(args.input_csv),
        "total_rows": total_rows,
        "labeled_rows": labeled_rows,
        "blank_rows": blank_rows,
        "invalid_human_label_count": invalid_rows,
        "uncertain_excluded_count": uncertain_rows,
        "auto_same_count": auto_same,
        "auto_different_count": auto_different,
        "human_same_count": human_same,
        "human_different_count": human_different,
        "same_to_different_count": same_to_different,
        "different_to_same_count": different_to_same,
        "unchanged_count": unchanged,
        "comparable_count": comparable,
        "over_merge_count": same_to_different,
        "over_split_count": different_to_same,
        # conditional rates
        "over_merge_rate_by_auto_same": _safe_div(same_to_different, auto_same),
        "over_split_rate_by_auto_different": _safe_div(different_to_same, auto_different),
        "over_merge_rate_by_human_different": _safe_div(same_to_different, human_different),
        "over_split_rate_by_human_same": _safe_div(different_to_same, human_same),
        # global view
        "over_merge_rate_over_reviewed": _safe_div(same_to_different, comparable),
        "over_split_rate_over_reviewed": _safe_div(different_to_same, comparable),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
