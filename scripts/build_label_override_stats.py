from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _normalize(raw: str) -> str:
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
    parser = argparse.ArgumentParser(description="Build label override stats from reviewed CSV.")
    parser.add_argument("--labeled-csv", type=Path, required=True)
    parser.add_argument("--all-csv", type=Path, required=True, help="review_pairs_all.csv with auto_label.")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = list(csv.DictReader(args.labeled_csv.open("r", encoding="utf-8-sig", newline="")))
    all_rows = list(csv.DictReader(args.all_csv.open("r", encoding="utf-8-sig", newline="")))
    auto_by_id = {str(r.get("pair_id", "")).strip(): str(r.get("auto_label", "")).strip().lower() for r in all_rows}

    total_rows = len(rows)
    human_same_count = 0
    human_different_count = 0
    invalid_human_label_count = 0
    blank_count = 0
    human_confirmed_count = 0
    human_corrected_count = 0
    same_to_different_count = 0
    different_to_same_count = 0
    uncertain_excluded_count = 0

    for row in rows:
        pair_id = str(row.get("pair_id", "")).strip()
        auto_label = auto_by_id.get(pair_id, "")
        norm = _normalize(str(row.get("human_label", "")))
        raw = str(row.get("human_label", "")).strip()
        if not raw:
            blank_count += 1
            continue
        if not norm:
            invalid_human_label_count += 1
            continue
        if norm == "uncertain":
            uncertain_excluded_count += 1
            continue
        if norm == "same":
            human_same_count += 1
        elif norm == "different":
            human_different_count += 1

        if auto_label in {"same", "different"}:
            if auto_label == norm:
                human_confirmed_count += 1
            else:
                human_corrected_count += 1
                if auto_label == "same" and norm == "different":
                    same_to_different_count += 1
                elif auto_label == "different" and norm == "same":
                    different_to_same_count += 1

    payload = {
        "total_rows": total_rows,
        "human_same_count": human_same_count,
        "human_different_count": human_different_count,
        "invalid_human_label_count": invalid_human_label_count,
        "blank_count": blank_count,
        "human_confirmed_count": human_confirmed_count,
        "human_corrected_count": human_corrected_count,
        "same_to_different_count": same_to_different_count,
        "different_to_same_count": different_to_same_count,
        "uncertain_excluded_count": uncertain_excluded_count,
        "labeled_csv": str(args.labeled_csv),
        "all_csv": str(args.all_csv),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
