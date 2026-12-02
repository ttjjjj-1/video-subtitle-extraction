from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.grouping.siamese_dataset import build_bootstrap_pairs


def _load_json(path: Path) -> dict | list:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build bootstrap pair dataset for grouping-stage Siamese training.")
    parser.add_argument("--coarse-groups", type=Path, required=True, help="JSON file containing coarse groups with frame_items.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON file.")
    parser.add_argument("--max-positive-pairs-per-group", type=int, default=12)
    parser.add_argument("--max-negative-pairs", type=int, default=200)
    args = parser.parse_args()

    raw = _load_json(args.coarse_groups)
    if isinstance(raw, dict):
        coarse_groups = raw.get("groups", [])
    else:
        coarse_groups = raw
    if not isinstance(coarse_groups, list):
        raise ValueError("Expected a JSON list of coarse groups or a payload containing a 'groups' list.")

    pairs = build_bootstrap_pairs(
        coarse_groups=coarse_groups,
        max_positive_pairs_per_group=args.max_positive_pairs_per_group,
        max_negative_pairs=args.max_negative_pairs,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "coarse_group_count": len(coarse_groups),
        "pair_count": len(pairs),
        "max_positive_pairs_per_group": args.max_positive_pairs_per_group,
        "max_negative_pairs": args.max_negative_pairs,
        "pairs": pairs,
    }
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
