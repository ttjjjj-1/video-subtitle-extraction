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
    parser = argparse.ArgumentParser(description="Train a lightweight grouping pair classifier.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--model-out", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--l2", type=float, default=1e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_payload = json.loads(args.train.read_text(encoding="utf-8"))
    val_payload = json.loads(args.val.read_text(encoding="utf-8"))
    train_examples = train_payload.get("examples", [])
    val_examples = val_payload.get("examples", [])

    model = LogisticPairClassifier()
    model.fit(train_examples, lr=args.lr, epochs=args.epochs, l2=args.l2)
    model.save(args.model_out)

    train_metrics = model.evaluate(train_examples, threshold=args.threshold)
    val_metrics = model.evaluate(val_examples, threshold=args.threshold)

    val_probs = model.predict_proba(val_examples)
    val_records = []
    for example, prob in zip(val_examples, val_probs, strict=False):
        val_records.append(
            {
                "pair_id": example["pair_id"],
                "truth": example["label"],
                "prob_same": round(float(prob), 4),
                "pred": "same" if float(prob) >= args.threshold else "different",
                "iou": example["iou"],
                "hash_distance": example["hash_distance"],
                "time_gap_sec": example["time_gap_sec"],
            }
        )

    report = {
        "train_source": str(args.train),
        "val_source": str(args.val),
        "model_path": str(args.model_out),
        "feature_names": model.to_dict()["feature_names"],
        "threshold": args.threshold,
        "train_metrics": train_metrics.__dict__,
        "val_metrics": val_metrics.__dict__,
        "weights": model.to_dict(),
        "val_records": val_records,
    }
    args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
