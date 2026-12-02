from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build editable reference subtitle template")
    parser.add_argument("--subtitles", type=Path, required=True, help="Path to subtitles.json")
    parser.add_argument("--output", type=Path, required=True, help="Path to output template json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = _load_json(args.subtitles)
    segments = list(payload.get("segments", []))

    template = {
        "episode": payload.get("episode", ""),
        "source_subtitles": str(args.subtitles),
        "instruction": "请逐条校对 ref_text 字段，作为 CER/WER 的标准答案。pred_text 为模型当前输出，仅供参考。",
        "segments": [],
    }

    for seg in segments:
        template["segments"].append(
            {
                "segment_id": seg.get("segment_id", ""),
                "start_ts": seg.get("start_ts", 0.0),
                "end_ts": seg.get("end_ts", 0.0),
                "pred_text": seg.get("text", ""),
                "ref_text": "",
                "notes": "",
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(args.output))


if __name__ == "__main__":
    main()
