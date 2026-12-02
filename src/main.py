from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from src.core.config import load_config
from src.pipeline.runner import run_day1_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Day1 MVP subtitle extraction pipeline")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config")
    parser.add_argument("--episode", type=str, required=True, help="Episode directory name")
    parser.add_argument("--start-frame", type=int, default=0, help="Start frame offset (0-based)")
    parser.add_argument("--max-frames", type=int, default=300, help="Limit frames for quick run")
    parser.add_argument(
        "--reuse-groups",
        action="store_true",
        help="Reuse existing groups.json and skip detection/grouping",
    )
    parser.add_argument(
        "--reuse-ocr",
        action="store_true",
        help="Reuse existing ocr.json and skip detection/grouping/OCR",
    )
    parser.add_argument(
        "--ocr-backend",
        choices=["auto", "paddleocr", "rapidocr"],
        help="Override OCR backend mode for this run",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override runtime device, e.g. auto, cpu, cuda, or cuda:0",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    cfg = load_config(args.config.resolve())
    if args.device:
        device = str(args.device).lower()
        cfg = replace(
            cfg,
            device=device,
            ocr=replace(cfg.ocr, device=device),
            grouping_siamese=replace(cfg.grouping_siamese, device=device),
        )
    if args.ocr_backend:
        cfg = replace(cfg, ocr=replace(cfg.ocr, backend=args.ocr_backend))
    output_path = run_day1_pipeline(
        cfg=cfg,
        episode=args.episode,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        reuse_groups=args.reuse_groups or args.reuse_ocr,
        reuse_ocr=args.reuse_ocr,
    )
    logging.info("Done. subtitles.json => %s", output_path)
    logging.info("Tip: performance report => %s", output_path.with_name("perf.json"))


if __name__ == "__main__":
    main()
