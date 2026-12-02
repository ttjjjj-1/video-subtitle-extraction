from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fail fast when CER/WER exceed stable baseline thresholds.")
    parser.add_argument("--evaluation", type=Path, required=True, help="Path to evaluation json.")
    parser.add_argument("--max-cer", type=float, default=0.1000)
    parser.add_argument("--max-wer", type=float, default=0.4000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.evaluation.exists():
        raise FileNotFoundError(f"Missing evaluation file: {args.evaluation}")

    payload = json.loads(args.evaluation.read_text(encoding="utf-8"))
    cer = payload.get("cer")
    wer = payload.get("wer")
    seg_count = payload.get("segment_count")

    if cer is None or wer is None:
        print("FAIL: CER/WER missing in evaluation payload.")
        sys.exit(2)

    cer = float(cer)
    wer = float(wer)
    ok = cer <= float(args.max_cer) and wer <= float(args.max_wer)

    print(
        f"quality_gate: cer={cer:.4f} (max={args.max_cer:.4f}), "
        f"wer={wer:.4f} (max={args.max_wer:.4f}), segment_count={seg_count}"
    )
    if not ok:
        print("FAIL: quality gate rejected this run (CER/WER regression).")
        sys.exit(1)

    print("PASS: quality gate accepted this run.")


if __name__ == "__main__":
    main()
