from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.segment_merge.dataset import build_pair_examples, load_labeled_candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pair dataset from labeled segment merge candidates")
    parser.add_argument("--input", type=Path, required=True, help="ranked candidate json with label field")
    parser.add_argument("--output", type=Path, required=True, help="output dataset json path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labeled = load_labeled_candidates(args.input)
    examples = build_pair_examples(labeled)
    payload = {
        "source": str(args.input),
        "example_count": len(examples),
        "label_distribution": {
            "same": sum(1 for x in examples if x["label"] == "same"),
            "different": sum(1 for x in examples if x["label"] == "different"),
        },
        "examples": examples,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
