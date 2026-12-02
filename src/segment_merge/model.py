from __future__ import annotations

from dataclasses import dataclass

from src.segment_merge.ranker import SegmentMergeRanker


@dataclass(slots=True)
class PairClassification:
    pair_id: str
    backend: str
    score: float
    pred_label: str


class SegmentPairClassifier:
    """
    Minimal classifier interface for future semantic merge models.

    Current default backend is heuristic. A future Siamese model should keep
    the same `predict()` interface and only replace the scoring backend.
    """

    def __init__(self, backend: str = "heuristic") -> None:
        self.backend = backend
        self._ranker = SegmentMergeRanker(backend=backend)

    def predict(self, example: dict, threshold: float = 0.82) -> PairClassification:
        score = self._ranker.score_candidate(
            {
                "left_text": example["left_text"],
                "right_text": example["right_text"],
                "left_conf": example["left_conf"],
                "right_conf": example["right_conf"],
                "time_gap_sec": example["time_gap_sec"],
            }
        )
        pred_label = "same" if score.final_score >= threshold else "different"
        return PairClassification(
            pair_id=example["pair_id"],
            backend=self.backend,
            score=score.final_score,
            pred_label=pred_label,
        )
