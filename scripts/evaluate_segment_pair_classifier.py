from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.segment_merge.model import SegmentPairClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate segment pair classifier on labeled examples")
    parser.add_argument("--input", type=Path, required=True, help="pair dataset json path")
    parser.add_argument("--output", type=Path, required=True, help="evaluation output json path")
    parser.add_argument("--threshold", type=float, default=0.82, help="same/different decision threshold")
    return parser.parse_args()


def safe_div(a: int, b: int) -> float:
    return round(a / b, 4) if b else 0.0


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    examples = payload.get("examples", [])
    clf = SegmentPairClassifier()

    tp = fp = tn = fn = 0
    records = []
    for example in examples:
        pred = clf.predict(example, threshold=args.threshold)
        truth = str(example["label"]).strip().lower()
        if pred.pred_label == "same" and truth == "same":
            tp += 1
        elif pred.pred_label == "same" and truth == "different":
            fp += 1
        elif pred.pred_label == "different" and truth == "different":
            tn += 1
        else:
            fn += 1
        records.append(
            {
                "pair_id": example["pair_id"],
                "truth": truth,
                "pred": pred.pred_label,
                "score": pred.score,
                "left_text": example["left_text"],
                "right_text": example["right_text"],
            }
        )

    out = {
        "source": str(args.input),
        "backend": "heuristic",
        "threshold": args.threshold,
        "example_count": len(examples),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "metrics": {
            "accuracy": safe_div(tp + tn, len(examples)),
            "precision_same": safe_div(tp, tp + fp),
            "recall_same": safe_div(tp, tp + fn),
            "f1_same": safe_div(2 * tp, 2 * tp + fp + fn),
        },
        "records": records,
    }
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
