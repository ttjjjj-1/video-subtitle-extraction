from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.segment_merge.ranker import SegmentMergeRanker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank and export segment merge candidates")
    parser.add_argument("--input", type=Path, required=True, help="segment_merge_candidates.json path")
    parser.add_argument("--json-output", type=Path, required=True, help="ranked JSON output path")
    parser.add_argument("--md-output", type=Path, required=True, help="markdown review output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    ranker = SegmentMergeRanker()

    ranked = []
    for item in payload.get("candidates", []):
        score = ranker.score_candidate(item)
        ranked_item = dict(item)
        ranked_item["label"] = ""
        ranked_item["score"] = {
            "backend": score.backend,
            "final_score": score.final_score,
            "duplicate_score": score.duplicate_score,
            "confidence_gain": score.confidence_gain,
            "time_penalty": score.time_penalty,
            "keep_right": score.keep_right,
            "verdict": score.verdict,
        }
        ranked.append(ranked_item)

    ranked.sort(
        key=lambda x: (
            {"merge_strong": 0, "merge_review": 1, "keep_separate": 2}[x["score"]["verdict"]],
            -float(x["score"]["final_score"]),
            float(x["time_gap_sec"]),
        )
    )

    ranked_payload = {
        "source": str(args.input),
        "candidate_count": len(ranked),
        "backend": "heuristic",
        "candidates": ranked,
    }
    args.json_output.write_text(
        json.dumps(ranked_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Segment Merge Review",
        "",
        f"- candidate_count: {len(ranked)}",
        "- backend: heuristic",
        "- label: same / different",
        "",
        "| left_id | right_id | label | verdict | final_score | dt(s) | left_conf | right_conf | keep | left_text | right_text |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for item in ranked:
        score = item["score"]
        keep = "right" if score["keep_right"] else "left"
        lines.append(
            f"| {item['left_segment_id']} | {item['right_segment_id']} | {item['label']} | {score['verdict']} | "
            f"{score['final_score']:.4f} | {float(item['time_gap_sec']):.1f} | "
            f"{float(item['left_conf']):.4f} | {float(item['right_conf']):.4f} | {keep} | "
            f"{str(item['left_text']).replace('|', '/')} | {str(item['right_text']).replace('|', '/')} |"
        )

    args.md_output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
