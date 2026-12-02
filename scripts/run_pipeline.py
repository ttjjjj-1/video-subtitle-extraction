from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run the subtitle extraction pipeline")
    parser.add_argument("--episode", required=True, help="Episode directory name under the dataset root")
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "mvp.yaml",
        help="Path to the YAML configuration file",
    )
    parser.add_argument("--start-frame", type=int, default=0, help="Start frame offset (0-based)")
    parser.add_argument("--max-frames", type=int, default=300, help="Maximum number of frames to process")
    parser.add_argument("--device", help="Runtime device override, for example cpu, cuda, or cuda:0")
    parser.add_argument(
        "--ocr-backend",
        choices=["auto", "paddleocr", "rapidocr"],
        help="OCR backend override",
    )
    parser.add_argument("--reuse-groups", action="store_true", help="Reuse an existing groups.json")
    parser.add_argument("--reuse-ocr", action="store_true", help="Reuse an existing ocr.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    config_path = args.config if args.config.is_absolute() else project_root / args.config
    cmd = [
        sys.executable,
        "-m",
        "src.main",
        "--config",
        str(config_path),
        "--episode",
        args.episode,
        "--start-frame",
        str(args.start_frame),
        "--max-frames",
        str(args.max_frames),
    ]
    if args.device:
        cmd.extend(["--device", args.device])
    if args.ocr_backend:
        cmd.extend(["--ocr-backend", args.ocr_backend])
    if args.reuse_groups:
        cmd.append("--reuse-groups")
    if args.reuse_ocr:
        cmd.append("--reuse-ocr")

    completed = subprocess.run(cmd, cwd=project_root)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
