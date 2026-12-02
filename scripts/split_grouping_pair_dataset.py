from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split grouping pair dataset into train/val subsets.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--val-output", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    examples = payload.get("examples", [])

    by_label: dict[str, list[dict]] = {"same": [], "different": []}
    for ex in examples:
        label = str(ex.get("label", "")).strip().lower()
        if label in by_label:
            by_label[label].append(ex)

    rng = random.Random(args.seed)
    train_examples: list[dict] = []
    val_examples: list[dict] = []
    for label_examples in by_label.values():
        items = list(label_examples)
        rng.shuffle(items)
        cut = max(1, int(len(items) * args.val_ratio)) if items else 0
        val_examples.extend(items[:cut])
        train_examples.extend(items[cut:])

    rng.shuffle(train_examples)
    rng.shuffle(val_examples)

    train_payload = {
        "source": str(args.input),
        "split": "train",
        "example_count": len(train_examples),
        "examples": train_examples,
    }
    val_payload = {
        "source": str(args.input),
        "split": "val",
        "example_count": len(val_examples),
        "examples": val_examples,
    }
    args.train_output.write_text(json.dumps(train_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    args.val_output.write_text(json.dumps(val_payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
