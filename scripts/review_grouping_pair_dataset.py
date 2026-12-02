from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export grouping pair dataset to markdown review form.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    examples = payload.get("examples", [])[: args.limit]

    lines = [
        "# Grouping Siamese Pair Review",
        "",
        f"- example_count: {payload.get('example_count', 0)}",
        f"- shown: {len(examples)}",
        "",
        "| pair_id | label | gap(s) | dur(s) | IoU | hash | area_ratio | left_group | right_group |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for ex in examples:
        lines.append(
            "| {pair_id} | {label} | {time_gap_sec:.2f} | {duration_sec:.2f} | {iou:.3f} | {hash_distance} | {area_ratio:.4f} | {left_coarse_group_id} | {right_coarse_group_id} |".format(
                **ex
            )
        )
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
