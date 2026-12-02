from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kb.topic_blocks import build_kb_topic_block_payload
from src.schemas.types import KbPassageEntry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare lexical and embedding_light topic block backends")
    parser.add_argument("--input", type=Path, required=True, help="kb_passages.json path")
    parser.add_argument("--json-output", type=Path, required=True, help="comparison json output path")
    parser.add_argument("--md-output", type=Path, required=True, help="comparison markdown output path")
    return parser.parse_args()


def _load_passages(path: Path) -> tuple[str, list[KbPassageEntry]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    episode = str(payload.get("episode", ""))
    passages = [KbPassageEntry(**item) for item in payload.get("passages", [])]
    return episode, passages


def _render_md(compare_payload: dict) -> str:
    lines = [
        "# Topic Block Backend Comparison",
        "",
        f"- episode: {compare_payload.get('episode', '')}",
        "",
        "| backend | topic_block_count | merge_strategy | notable_merge_gain |",
        "| --- | ---: | --- | --- |",
    ]
    for item in compare_payload.get("results", []):
        lines.append(
            f"| {item['backend']} | {item['topic_block_count']} | {item['merge_strategy']} | {item['notable_merge_gain']} |"
        )
    lines.extend(
        [
            "",
            "## Topic Blocks",
            "",
        ]
    )
    for item in compare_payload.get("results", []):
        lines.append(f"### {item['backend']}")
        lines.append("")
        lines.append("| topic_id | time | passage_count | source_passage_ids |")
        lines.append("| --- | --- | ---: | --- |")
        for block in item.get("topic_blocks", []):
            lines.append(
                f"| {block['topic_id']} | {block['start_ts']}-{block['end_ts']} | "
                f"{block['passage_count']} | {', '.join(block['source_passage_ids'])} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    episode, passages = _load_passages(args.input)

    common_kwargs = dict(
        episode=episode,
        passages=passages,
        max_time_gap_sec=2.0,
        min_topic_overlap=0.08,
        min_embedding_similarity=0.58,
        max_passage_duration_sec=12.0,
        min_conf=0.93,
        narrative_bridge_gap_sec=1.2,
        narrative_min_text_len=8,
    )

    lexical_payload = build_kb_topic_block_payload(backend="lexical", **common_kwargs)
    embedding_payload = build_kb_topic_block_payload(backend="embedding_light", **common_kwargs)

    lexical_count = int(lexical_payload.get("topic_block_count", 0))
    embedding_count = int(embedding_payload.get("topic_block_count", 0))

    compare_payload = {
        "episode": episode,
        "results": [
            {
                "backend": "lexical",
                "topic_block_count": lexical_count,
                "merge_strategy": lexical_payload.get("merge_strategy", ""),
                "notable_merge_gain": 0,
                "topic_blocks": lexical_payload.get("topic_blocks", []),
            },
            {
                "backend": "embedding_light",
                "topic_block_count": embedding_count,
                "merge_strategy": embedding_payload.get("merge_strategy", ""),
                "notable_merge_gain": max(0, lexical_count - embedding_count),
                "topic_blocks": embedding_payload.get("topic_blocks", []),
            },
        ],
    }

    args.json_output.write_text(json.dumps(compare_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    args.md_output.write_text(_render_md(compare_payload), encoding="utf-8")


if __name__ == "__main__":
    main()
