from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export routed grouping Siamese candidates for manual review.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--area-ratio-max", type=float, default=0.05)
    parser.add_argument("--min-duration-sec", type=float, default=1.0)
    parser.add_argument("--min-iou", type=float, default=0.9)
    parser.add_argument("--ambiguous-hash-min", type=int, default=8)
    parser.add_argument("--ambiguous-hash-max", type=int, default=48)
    parser.add_argument("--score-threshold", type=float, default=0.75)
    parser.add_argument("--limit", type=int, default=80)
    return parser.parse_args()


def _score(example: dict, hash_max: int) -> float:
    normalized_hash = 1.0 - min(1.0, float(example["hash_distance"]) / max(hash_max, 1))
    return (float(example["iou"]) * 0.65) + (normalized_hash * 0.35)


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    examples = payload.get("examples", [])
    routed = []
    for ex in examples:
        if float(ex["area_ratio"]) > args.area_ratio_max:
            continue
        if float(ex["duration_sec"]) < args.min_duration_sec:
            continue
        if float(ex["iou"]) < args.min_iou:
            continue
        if not (args.ambiguous_hash_min <= int(ex["hash_distance"]) <= args.ambiguous_hash_max):
            continue
        score = _score(ex, args.ambiguous_hash_max)
        pred = "same" if score >= args.score_threshold else "different"
        routed.append({**ex, "score": round(score, 4), "pred": pred})

    routed.sort(key=lambda item: (-item["score"], item["time_gap_sec"]))
    shown = routed[: args.limit]
    lines = [
        "# Routed Grouping Siamese Review",
        "",
        f"- routed_count: {len(routed)}",
        f"- shown: {len(shown)}",
        f"- area_ratio_max: {args.area_ratio_max}",
        f"- min_duration_sec: {args.min_duration_sec}",
        f"- min_iou: {args.min_iou}",
        f"- ambiguous_hash: [{args.ambiguous_hash_min}, {args.ambiguous_hash_max}]",
        f"- score_threshold: {args.score_threshold}",
        "",
        "| pair_id | truth | pred | score | gap(s) | dur(s) | IoU | hash | area_ratio | left_group | right_group |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for ex in shown:
        lines.append(
            "| {pair_id} | {label} | {pred} | {score:.4f} | {time_gap_sec:.2f} | {duration_sec:.2f} | {iou:.3f} | {hash_distance} | {area_ratio:.4f} | {left_coarse_group_id} | {right_coarse_group_id} |".format(
                **ex
            )
        )
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
