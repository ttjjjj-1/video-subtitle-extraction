from __future__ import annotations

from dataclasses import dataclass
import re


def _normalize_text(text: str) -> str:
    return "".join(str(text).strip().split())


def _squash_repeats(text: str) -> str:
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


def _ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    dist = _edit_distance(a, b)
    base = max(len(a), len(b), 1)
    return max(0.0, 1.0 - dist / base)


@dataclass(slots=True)
class SegmentMergeScore:
    backend: str
    final_score: float
    duplicate_score: float
    confidence_gain: float
    time_penalty: float
    keep_right: bool
    verdict: str


class SegmentMergeRanker:
    """
    Heuristic baseline for segment-pair scoring.

    This is intentionally shaped like a model interface so a future Siamese
    encoder can replace only this class and keep the rest of the pipeline stable.
    """

    def __init__(self, backend: str = "heuristic") -> None:
        self.backend = backend

    def score_candidate(self, candidate: dict) -> SegmentMergeScore:
        left_text = str(candidate.get("left_text", ""))
        right_text = str(candidate.get("right_text", ""))
        left_key = _squash_repeats(_normalize_text(left_text))
        right_key = _squash_repeats(_normalize_text(right_text))
        duplicate_score = _ratio(left_key, right_key)

        left_conf = float(candidate.get("left_conf", 0.0))
        right_conf = float(candidate.get("right_conf", 0.0))
        confidence_gain = right_conf - left_conf

        time_gap = float(candidate.get("time_gap_sec", 0.0))
        time_penalty = min(0.25, max(0.0, time_gap) * 0.05)

        final_score = duplicate_score - time_penalty + max(0.0, confidence_gain) * 0.15
        final_score = max(0.0, min(1.0, final_score))

        keep_right = right_conf >= left_conf
        if final_score >= 0.9:
            verdict = "merge_strong"
        elif final_score >= 0.78:
            verdict = "merge_review"
        else:
            verdict = "keep_separate"

        return SegmentMergeScore(
            backend=self.backend,
            final_score=round(final_score, 4),
            duplicate_score=round(duplicate_score, 4),
            confidence_gain=round(confidence_gain, 4),
            time_penalty=round(time_penalty, 4),
            keep_right=keep_right,
            verdict=verdict,
        )
