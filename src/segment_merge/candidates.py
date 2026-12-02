from __future__ import annotations

import re

from src.schemas.types import SubtitleSegment


def _normalize_text(text: str) -> str:
    text = "".join(str(text).strip().split())
    text = text.replace("（", "(").replace("）", ")")
    return text


def _merge_key(text: str) -> str:
    text = _normalize_text(text)
    text = re.sub(r"(.)\1{1,}", r"\1", text)
    text = re.sub(r"(.{2,8})\1{1,}", r"\1", text)
    return text


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, start=1):
            old = dp[j]
            if ca == cb:
                dp[j] = prev
            else:
                dp[j] = min(prev, dp[j], dp[j - 1]) + 1
            prev = old
    return dp[-1]


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    dist = _edit_distance(a, b)
    base = max(len(a), len(b), 1)
    return max(0.0, 1.0 - dist / base)


def build_segment_merge_candidates(
    segments: list[SubtitleSegment],
    max_time_gap_sec: float = 4.0,
    min_similarity: float = 0.5,
    lookahead: int = 6,
) -> dict:
    candidates: list[dict] = []
    for i, left in enumerate(segments):
        left_key = _merge_key(left.text)
        for j in range(i + 1, min(len(segments), i + 1 + lookahead)):
            right = segments[j]
            dt = float(right.start_ts) - float(left.end_ts)
            if dt < 0:
                continue
            if dt > max_time_gap_sec:
                break
            right_key = _merge_key(right.text)
            sim = _similarity(left_key, right_key)
            if sim < min_similarity:
                continue
            rank_hint = sim + min(0.15, max(left.conf, right.conf) * 0.1)
            candidates.append(
                {
                    "left_segment_id": left.segment_id,
                    "right_segment_id": right.segment_id,
                    "left_text": left.text,
                    "right_text": right.text,
                    "left_merge_key": left_key,
                    "right_merge_key": right_key,
                    "time_gap_sec": round(dt, 4),
                    "text_similarity": round(sim, 4),
                    "left_conf": round(left.conf, 4),
                    "right_conf": round(right.conf, 4),
                    "left_duration_sec": round(max(0.0, left.end_ts - left.start_ts), 4),
                    "right_duration_sec": round(max(0.0, right.end_ts - right.start_ts), 4),
                    "rank_hint": round(rank_hint, 4),
                }
            )

    candidates.sort(
        key=lambda item: (
            -float(item["rank_hint"]),
            float(item["time_gap_sec"]),
            -max(float(item["left_conf"]), float(item["right_conf"])),
        )
    )

    return {
        "candidate_count": len(candidates),
        "max_time_gap_sec": max_time_gap_sec,
        "min_similarity": min_similarity,
        "lookahead": lookahead,
        "candidates": candidates,
    }
