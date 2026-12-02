from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export manual gold review bundle (group boundaries + pair labels).")
    parser.add_argument("--groups", type=Path, required=True, help="groups.json from main pipeline")
    parser.add_argument("--pairs-csv", type=Path, required=True, help="review_pairs_all.csv or review_pairs.csv")
    parser.add_argument("--output-dir", type=Path, required=True, help="output bundle dir")
    return parser.parse_args()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    groups_payload = _read_json(args.groups)
    groups = list(groups_payload.get("groups", []))

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    group_csv = out_dir / "group_boundaries_review.csv"
    pair_csv = out_dir / "pair_labels_review.csv"
    meta_json = out_dir / "gold_bundle_meta.json"
    readme_md = out_dir / "README.md"

    # 1) group boundary review template
    with group_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group_id",
                "original_start_frame_id",
                "original_end_frame_id",
                "human_start_frame_id",
                "human_end_frame_id",
                "action",
                "note",
            ],
        )
        writer.writeheader()
        for g in groups:
            frame_ids = list(g.get("frame_ids", []))
            writer.writerow(
                {
                    "group_id": str(g.get("group_id", "")),
                    "original_start_frame_id": str(frame_ids[0]) if frame_ids else "",
                    "original_end_frame_id": str(frame_ids[-1]) if frame_ids else "",
                    "human_start_frame_id": "",
                    "human_end_frame_id": "",
                    "action": "",
                    "note": "",
                }
            )

    # 2) pair label review template (copy minimal editable columns)
    with args.pairs_csv.open("r", encoding="utf-8-sig", newline="") as f_in, pair_csv.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f_out:
        reader = csv.DictReader(f_in)
        writer = csv.DictWriter(
            f_out,
            fieldnames=[
                "#",
                "pair_id",
                "auto_label",
                "human_label",
                "note",
            ],
        )
        writer.writeheader()
        idx = 1
        for row in reader:
            writer.writerow(
                {
                    "#": row.get("#", str(idx)),
                    "pair_id": str(row.get("pair_id", "")).strip(),
                    "auto_label": str(row.get("auto_label", "")).strip().lower(),
                    "human_label": str(row.get("human_label", "")).strip().lower(),
                    "note": str(row.get("note", "")).strip(),
                }
            )
            idx += 1

    meta = {
        "groups_path": str(args.groups),
        "pairs_csv_path": str(args.pairs_csv),
        "group_count": len(groups),
        "pair_count": idx - 1,
        "group_boundary_review_csv": str(group_csv),
        "pair_label_review_csv": str(pair_csv),
    }
    meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    readme_md.write_text(
        "\n".join(
            [
                "# Manual Gold Review Bundle",
                "",
                "请编辑以下两个文件：",
                "",
                "1. `group_boundaries_review.csv`",
                "- 修改分组帧起止：`human_start_frame_id`, `human_end_frame_id`",
                "- `action` 可填：`keep` / `update_range` / `drop_group`",
                "",
                "2. `pair_labels_review.csv`",
                "- 修改 same/different：`human_label` 可填 `same/different/uncertain`（或 s/d/u）",
                "",
                "编辑完成后，用 `build_grouping_gold_standard.py` 回灌生成统一 gold standard。",
            ]
        ),
        encoding="utf-8",
    )

    print(str(group_csv))
    print(str(pair_csv))
    print(str(meta_json))


if __name__ == "__main__":
    main()
