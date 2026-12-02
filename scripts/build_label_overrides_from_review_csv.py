from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build label_overrides.json from reviewed CSV (only modified items).")
    parser.add_argument("--input-csv", type=Path, required=True, help="review_pairs_labeled.csv")
    parser.add_argument("--output-json", type=Path, required=True, help="label_overrides.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides: dict[str, str] = {}
    with args.input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pair_id = str(row.get("pair_id", "")).strip()
            auto_label = str(row.get("auto_label", "")).strip().lower()
            human_label = str(row.get("human_label", "")).strip().lower()
            if not pair_id or human_label not in {"same", "different"}:
                continue
            if human_label != auto_label:
                overrides[pair_id] = human_label
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(overrides, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"override_count={len(overrides)}")
    print(f"output={args.output_json}")


if __name__ == "__main__":
    main()
