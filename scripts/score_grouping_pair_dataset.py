from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.grouping.pair_classifier import LogisticPairClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score grouping pair dataset with trained logreg model.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    examples = payload.get("examples", [])
    model = LogisticPairClassifier.load(args.model)
    probs = model.predict_proba(examples)

    records = []
    for ex, prob in zip(examples, probs, strict=False):
        pred = "same" if float(prob) >= args.threshold else "different"
        records.append(
            {
                "pair_id": ex["pair_id"],
                "truth": ex.get("label", ""),
                "pred": pred,
                "prob_same": round(float(prob), 4),
                "iou": ex["iou"],
                "hash_distance": ex["hash_distance"],
                "area_ratio": ex["area_ratio"],
                "duration_sec": ex["duration_sec"],
                "time_gap_sec": ex["time_gap_sec"],
                "left_coarse_group_id": ex["left_coarse_group_id"],
                "right_coarse_group_id": ex["right_coarse_group_id"],
            }
        )

    records.sort(key=lambda item: (-item["prob_same"], item["time_gap_sec"]))
    output = {
        "source": str(args.input),
        "model": str(args.model),
        "threshold": args.threshold,
        "record_count": len(records),
        "records": records,
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
