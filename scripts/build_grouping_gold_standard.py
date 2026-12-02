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
    parser = argparse.ArgumentParser(description="Build unified grouping gold standard from manual review CSVs.")
    parser.add_argument("--groups", type=Path, required=True, help="groups.json")
    parser.add_argument("--group-review-csv", type=Path, required=True, help="group_boundaries_review.csv")
    parser.add_argument("--pair-review-csv", type=Path, required=True, help="pair_labels_review.csv")
    parser.add_argument("--output", type=Path, required=True, help="gold_standard.json")
    return parser.parse_args()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    groups_payload = _read_json(args.groups)
    groups = list(groups_payload.get("groups", []))
    by_gid = {str(g.get("group_id", "")): g for g in groups}

    corrected_groups: list[dict] = []
    group_changes = 0
    dropped_groups = 0
    with args.group_review_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gid = str(row.get("group_id", "")).strip()
            if not gid or gid not in by_gid:
                continue
            g = by_gid[gid]
            frame_ids = list(g.get("frame_ids", []))
            if not frame_ids:
                continue
            action = str(row.get("action", "")).strip().lower()
            if action == "drop_group":
                dropped_groups += 1
                continue

            hs = str(row.get("human_start_frame_id", "")).strip()
            he = str(row.get("human_end_frame_id", "")).strip()
            new_frame_ids = frame_ids
            changed = False
            if hs and he and hs in frame_ids and he in frame_ids:
                i1 = frame_ids.index(hs)
                i2 = frame_ids.index(he)
                if i1 <= i2:
                    sliced = frame_ids[i1 : i2 + 1]
                    if sliced:
                        new_frame_ids = sliced
                        changed = new_frame_ids != frame_ids

            if action == "update_range" and not changed:
                # explicit update requested but invalid range; keep original and mark note only
                changed = False

            if changed:
                group_changes += 1

            corrected_groups.append(
                {
                    "group_id": gid,
                    "original_frame_ids": frame_ids,
                    "corrected_frame_ids": new_frame_ids,
                    "changed": changed,
                    "action": action or ("update_range" if changed else "keep"),
                    "note": str(row.get("note", "")).strip(),
                }
            )

    pair_overrides: dict[str, str] = {}
    uncertain_pairs: list[str] = []
    pair_changes = 0
    with args.pair_review_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pair_id = str(row.get("pair_id", "")).strip()
            if not pair_id:
                continue
            auto = _norm_label(row.get("auto_label", ""))
            human = _norm_label(row.get("human_label", ""))
            if not human:
                continue
            if human == "uncertain":
                uncertain_pairs.append(pair_id)
                continue
            if human not in {"same", "different"}:
                continue
            pair_overrides[pair_id] = human
            if human != auto and auto in {"same", "different"}:
                pair_changes += 1

    output = {
        "version": 1,
        "source_groups_path": str(args.groups),
        "source_group_review_csv": str(args.group_review_csv),
        "source_pair_review_csv": str(args.pair_review_csv),
        "summary": {
            "total_groups": len(groups),
            "kept_or_updated_groups": len(corrected_groups),
            "dropped_groups": dropped_groups,
            "group_range_changed_count": group_changes,
            "pair_override_count": len(pair_overrides),
            "pair_changed_count": pair_changes,
            "pair_uncertain_count": len(uncertain_pairs),
        },
        "group_corrections": corrected_groups,
        "pair_label_overrides": pair_overrides,
        "pair_uncertain_ids": uncertain_pairs,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(args.output))
    print(json.dumps(output["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
