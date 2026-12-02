from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize kb_topic_blocks.json for manual review")
    parser.add_argument("--input", type=Path, required=True, help="kb_topic_blocks.json path")
    parser.add_argument("--output", type=Path, required=True, help="markdown review output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    blocks = payload.get("topic_blocks", [])

    lines = [
        "# KB Topic Block Review",
        "",
        f"- topic_block_count: {len(blocks)}",
        f"- merge_strategy: {payload.get('merge_strategy', '')}",
        "",
        "| topic_id | time | passage_count | duration_sec | avg_conf | source_passage_ids | text |",
        "| --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for block in blocks:
        lines.append(
            f"| {block['topic_id']} | {block['start_ts']}-{block['end_ts']} | {block['passage_count']} | "
            f"{float(block['duration_sec']):.1f} | {float(block['avg_conf']):.4f} | "
            f"{', '.join(block['source_passage_ids'])} | {str(block['text']).replace('|', '/')} |"
        )

    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
