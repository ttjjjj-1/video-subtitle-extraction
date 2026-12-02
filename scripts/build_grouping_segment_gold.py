from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build grouping segment gold standard from corrected segment boundaries.")
    parser.add_argument("--groups", type=Path, required=True, help="original groups.json")
    parser.add_argument("--review-csv", type=Path, required=True, help="segment_gold_review.csv")
    parser.add_argument("--output", type=Path, required=True, help="grouping_segment_gold.json")
    return parser.parse_args()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    groups_payload = _read_json(args.groups)
    groups = list(groups_payload.get("groups", []))
    by_gid = {str(g.get("group_id", "")): g for g in groups}

    corrected_segments: list[dict] = []
    changed_count = 0
    drop_count = 0

    with args.review_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gid = str(row.get("original_group_id", "")).strip()
            if gid not in by_gid:
                continue
            g = by_gid[gid]
            frame_ids = list(g.get("frame_ids", []))
            if not frame_ids:
                continue

            action = str(row.get("action", "keep")).strip().lower()
            if action == "drop":
                drop_count += 1
                continue

            hs = str(row.get("human_start_frame_id", "")).strip()
            he = str(row.get("human_end_frame_id", "")).strip()
            new_ids = frame_ids
            changed = False
            if hs and he and hs in frame_ids and he in frame_ids:
                i1 = frame_ids.index(hs)
                i2 = frame_ids.index(he)
                if i1 <= i2:
                    sliced = frame_ids[i1 : i2 + 1]
                    if sliced:
                        new_ids = sliced
                        changed = (new_ids != frame_ids)
            if changed:
                changed_count += 1

            corrected_segments.append(
                {
                    "segment_id": str(row.get("segment_id", "")).strip(),
                    "source_group_id": gid,
                    "frame_ids": new_ids,
                    "start_frame_id": new_ids[0],
                    "end_frame_id": new_ids[-1],
                    "all_same_within_segment": True,
                    "changed": changed,
                    "note": str(row.get("note", "")).strip(),
                }
            )

    out = {
        "type": "grouping_segment_gold",
        "rule": "All frames in each segment are SAME; different segments are treated as separate groups.",
        "source_groups_path": str(args.groups),
        "source_review_csv": str(args.review_csv),
        "summary": {
            "original_group_count": len(groups),
            "gold_segment_count": len(corrected_segments),
            "range_changed_count": changed_count,
            "drop_count": drop_count,
        },
        "segments": corrected_segments,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(args.output))
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
