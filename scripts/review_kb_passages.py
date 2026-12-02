from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize kb_passages.json for manual review")
    parser.add_argument("--input", type=Path, required=True, help="kb_passages.json path")
    parser.add_argument("--output", type=Path, required=True, help="markdown review output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    passages = payload.get("passages", [])

    lines = [
        "# KB Passage Review",
        "",
        f"- passage_count: {len(passages)}",
        f"- merge_strategy: {payload.get('merge_strategy', '')}",
        "",
        "| passage_id | time | entry_count | duration_sec | avg_conf | source_kb_ids | text |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for p in passages:
        lines.append(
            f"| {p['passage_id']} | {p['start_ts']}-{p['end_ts']} | {p['entry_count']} | "
            f"{float(p['duration_sec']):.1f} | {float(p['avg_conf']):.4f} | "
            f"{', '.join(p['source_kb_ids'])} | {str(p['text']).replace('|', '/')} |"
        )

    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
