from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import load_config
from src.grouping.siamese_gate import GroupingSiameseFeatures, GroupingSiameseJudge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate grouping-stage Siamese gate heuristic on pair examples.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--enabled", action="store_true")
    parser.add_argument("--area-ratio-max", type=float, default=None)
    parser.add_argument("--min-duration-sec", type=float, default=None)
    parser.add_argument("--min-iou", type=float, default=None)
    parser.add_argument("--ambiguous-hash-min", type=int, default=None)
    parser.add_argument("--ambiguous-hash-max", type=int, default=None)
    parser.add_argument("--score-threshold", type=float, default=None)
    return parser.parse_args()


def safe_div(a: int, b: int) -> float:
    return round(a / b, 4) if b else 0.0


def _as_bbox(raw: object) -> dict:
    if not isinstance(raw, dict):
        return {}
    return {
        "x1": float(raw.get("x1", 0.0)),
        "y1": float(raw.get("y1", 0.0)),
        "x2": float(raw.get("x2", 0.0)),
        "y2": float(raw.get("y2", 0.0)),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config.resolve())
    if args.enabled:
        cfg.grouping_siamese.enabled = True
    if args.area_ratio_max is not None:
        cfg.grouping_siamese.area_ratio_max = float(args.area_ratio_max)
    if args.min_duration_sec is not None:
        cfg.grouping_siamese.min_duration_sec = float(args.min_duration_sec)
    if args.min_iou is not None:
        cfg.grouping_siamese.min_iou = float(args.min_iou)
    if args.ambiguous_hash_min is not None:
        cfg.grouping_siamese.ambiguous_hash_min = int(args.ambiguous_hash_min)
    if args.ambiguous_hash_max is not None:
        cfg.grouping_siamese.ambiguous_hash_max = int(args.ambiguous_hash_max)
    if args.score_threshold is not None:
        cfg.grouping_siamese.score_threshold = float(args.score_threshold)
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    examples = payload.get("examples", [])
    judge = GroupingSiameseJudge(cfg.grouping_siamese)

    tp = fp = tn = fn = 0
    routed_count = 0
    bypass_count = 0
    records: list[dict] = []

    for ex in examples:
        decision = judge.predict(
            GroupingSiameseFeatures(
                pair_id=str(ex["pair_id"]),
                area_ratio=float(ex["area_ratio"]),
                duration_sec=float(ex["duration_sec"]),
                iou=float(ex["iou"]),
                hash_distance=int(ex["hash_distance"]),
                time_gap_sec=float(ex.get("time_gap_sec", 0.0)),
                width_delta_ratio=float(ex.get("width_delta_ratio", 0.0)),
                height_delta_ratio=float(ex.get("height_delta_ratio", 0.0)),
                left_conf=float(ex.get("left_conf", 0.0)),
                right_conf=float(ex.get("right_conf", 0.0)),
                left_frame_path=str(ex.get("left_frame_path", "")),
                right_frame_path=str(ex.get("right_frame_path", "")),
                left_bbox=_as_bbox(ex.get("left_bbox")),
                right_bbox=_as_bbox(ex.get("right_bbox")),
            )
        )
        truth = str(ex["label"]).strip().lower()
        pred = decision.pred_label
        if pred == "bypass":
            bypass_count += 1
        else:
            routed_count += 1
            if pred == "same" and truth == "same":
                tp += 1
            elif pred == "same" and truth == "different":
                fp += 1
            elif pred == "different" and truth == "different":
                tn += 1
            else:
                fn += 1
        records.append(
            {
                "pair_id": ex["pair_id"],
                "truth": truth,
                "pred": pred,
                "score": round(decision.score, 4),
                "routed": decision.routed,
                "iou": ex["iou"],
                "hash_distance": ex["hash_distance"],
                "area_ratio": ex["area_ratio"],
                "duration_sec": ex["duration_sec"],
                "bootstrap_confidence": ex.get("bootstrap_confidence", ""),
            }
        )

    scored_total = tp + fp + tn + fn
    out = {
        "source": str(args.input),
        "backend": cfg.grouping_siamese.backend,
        "config": {
            "enabled": cfg.grouping_siamese.enabled,
            "area_ratio_max": cfg.grouping_siamese.area_ratio_max,
            "min_duration_sec": cfg.grouping_siamese.min_duration_sec,
            "min_iou": cfg.grouping_siamese.min_iou,
            "ambiguous_hash_min": cfg.grouping_siamese.ambiguous_hash_min,
            "ambiguous_hash_max": cfg.grouping_siamese.ambiguous_hash_max,
            "score_threshold": cfg.grouping_siamese.score_threshold,
        },
        "example_count": len(examples),
        "routed_count": routed_count,
        "bypass_count": bypass_count,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "metrics": {
            "routed_ratio": safe_div(routed_count, len(examples)),
            "accuracy": safe_div(tp + tn, scored_total),
            "precision_same": safe_div(tp, tp + fp),
            "recall_same": safe_div(tp, tp + fn),
            "f1_same": safe_div(2 * tp, 2 * tp + fp + fn),
        },
        "records": records,
    }
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
