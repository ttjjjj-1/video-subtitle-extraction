from __future__ import annotations

from src.schemas.types import KbSubtitleEntry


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


def build_kb_merge_candidates(
    entries: list[KbSubtitleEntry],
    max_time_gap_sec: float = 6.0,
    min_similarity: float = 0.58,
    lookahead: int = 8,
) -> dict:
    candidates: list[dict] = []
    for i, left in enumerate(entries):
        for j in range(i + 1, min(len(entries), i + 1 + lookahead)):
            right = entries[j]
            dt = float(right.start_ts) - float(left.end_ts)
            if dt < 0:
                continue
            if dt > max_time_gap_sec:
                break
            sim = _similarity(left.merge_key, right.merge_key)
            if sim < min_similarity:
                continue
            candidates.append(
                {
                    "left_kb_id": left.kb_id,
                    "right_kb_id": right.kb_id,
                    "left_text": left.text,
                    "right_text": right.text,
                    "left_merge_key": left.merge_key,
                    "right_merge_key": right.merge_key,
                    "time_gap_sec": round(dt, 4),
                    "text_similarity": round(sim, 4),
                    "left_conf": round(left.conf, 4),
                    "right_conf": round(right.conf, 4),
                    "left_duration_sec": round(left.duration_sec, 4),
                    "right_duration_sec": round(right.duration_sec, 4),
                    "rank_hint": round(sim + min(0.2, max(left.conf, right.conf) * 0.1), 4),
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
