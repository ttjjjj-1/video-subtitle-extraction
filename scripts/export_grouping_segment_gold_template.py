from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export grouping segment gold template (all segments imply same-in-group).")
    parser.add_argument("--groups", type=Path, required=True, help="groups.json from pipeline")
    parser.add_argument("--output-csv", type=Path, required=True, help="segment_gold_review.csv")
    parser.add_argument("--output-json", type=Path, required=True, help="segment_gold_template.json")
    return parser.parse_args()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    payload = _read_json(args.groups)
    groups = list(payload.get("groups", []))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "segment_id",
                "original_group_id",
                "original_start_frame_id",
                "original_end_frame_id",
                "human_start_frame_id",
                "human_end_frame_id",
                "action",
                "note",
            ],
        )
        writer.writeheader()
        for idx, g in enumerate(groups, start=1):
            frame_ids = list(g.get("frame_ids", []))
            writer.writerow(
                {
                    "segment_id": f"seg_{idx:04d}",
                    "original_group_id": str(g.get("group_id", "")),
                    "original_start_frame_id": str(frame_ids[0]) if frame_ids else "",
                    "original_end_frame_id": str(frame_ids[-1]) if frame_ids else "",
                    "human_start_frame_id": "",
                    "human_end_frame_id": "",
                    "action": "keep",
                    "note": "",
                }
            )

    template = {
        "type": "grouping_segment_gold_template",
        "rule": "All frames within one corrected segment are treated as SAME.",
        "source_groups_path": str(args.groups),
        "segment_count": len(groups),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(args.output_csv))
    print(str(args.output_json))


if __name__ == "__main__":
    main()
