from __future__ import annotations

import json
from pathlib import Path


VALID_LABELS = {"same", "different"}


def load_labeled_candidates(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = []
    for item in payload.get("candidates", []):
        label = str(item.get("label", "")).strip().lower()
        if label not in VALID_LABELS:
            continue
        items.append(item)
    return items


def build_pair_examples(labeled_candidates: list[dict]) -> list[dict]:
    examples: list[dict] = []
    for item in labeled_candidates:
        examples.append(
            {
                "pair_id": f"{item['left_segment_id']}__{item['right_segment_id']}",
                "left_segment_id": item["left_segment_id"],
                "right_segment_id": item["right_segment_id"],
                "left_text": item["left_text"],
                "right_text": item["right_text"],
                "left_merge_key": item.get("left_merge_key", ""),
                "right_merge_key": item.get("right_merge_key", ""),
                "time_gap_sec": float(item.get("time_gap_sec", 0.0)),
                "left_conf": float(item.get("left_conf", 0.0)),
                "right_conf": float(item.get("right_conf", 0.0)),
                "label": str(item["label"]).strip().lower(),
            }
        )
    return examples

