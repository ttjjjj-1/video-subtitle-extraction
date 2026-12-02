from __future__ import annotations

from dataclasses import dataclass

from src.core.config import GroupingSiameseConfig
from src.core.device import resolve_device
from src.grouping.pair_classifier import LogisticPairClassifier, example_to_feature_vector
from src.grouping.siamese_torch import SiameseTorchScorer


@dataclass(slots=True)
class GroupingSiameseFeatures:
    pair_id: str
    area_ratio: float
    duration_sec: float
    iou: float
    hash_distance: int
    time_gap_sec: float = 0.0
    width_delta_ratio: float = 0.0
    height_delta_ratio: float = 0.0
    left_conf: float = 0.0
    right_conf: float = 0.0
    left_text: str = ""
    right_text: str = ""
    left_frame_path: str = ""
    right_frame_path: str = ""
    left_bbox: dict | None = None
    right_bbox: dict | None = None


@dataclass(slots=True)
class GroupingSiameseDecision:
    pair_id: str
    backend: str
    routed: bool
    score: float
    pred_label: str
    apply_decision: bool


def should_route_to_siamese(
    features: GroupingSiameseFeatures,
    cfg: GroupingSiameseConfig,
) -> bool:
    if not cfg.enabled:
        return False
    if features.area_ratio > cfg.area_ratio_max:
        return False
    if features.duration_sec < cfg.min_duration_sec:
        return False
    if features.iou < cfg.min_iou:
        return False
    return cfg.ambiguous_hash_min <= features.hash_distance <= cfg.ambiguous_hash_max


class GroupingSiameseJudge:
    """
    Fine-group disambiguation hook with pluggable score-only backends.

    The judge can keep using heuristic scoring, a lightweight logistic model,
    or a torch Siamese classifier while preserving the same routing contract.
    """

    def __init__(self, cfg: GroupingSiameseConfig) -> None:
        self._cfg = cfg
        self._logreg_model: LogisticPairClassifier | None = None
        self._siamese_torch_model: SiameseTorchScorer | None = None
        if self._cfg.backend == "logreg" and self._cfg.model_path is not None and self._cfg.model_path.exists():
            self._logreg_model = LogisticPairClassifier.load(self._cfg.model_path)
        if self._cfg.backend == "siamese_torch" and self._cfg.model_path is not None and self._cfg.model_path.exists():
            self._siamese_torch_model = SiameseTorchScorer(
                self._cfg.model_path,
                device=resolve_device(self._cfg.device),
            )

    @property
    def backend(self) -> str:
        return self._cfg.backend

    def predict(self, features: GroupingSiameseFeatures) -> GroupingSiameseDecision:
        if not should_route_to_siamese(features, self._cfg):
            return GroupingSiameseDecision(
                pair_id=features.pair_id,
                backend=self._cfg.backend,
                routed=False,
                score=0.0,
                pred_label="bypass",
                apply_decision=self._cfg.apply_decision,
            )

        if self._cfg.backend == "logreg" and self._logreg_model is not None:
            prob = self._logreg_model.predict_proba(
                [
                    {
                        "iou": features.iou,
                        "hash_distance": features.hash_distance,
                        "area_ratio": features.area_ratio,
                        "duration_sec": features.duration_sec,
                        "time_gap_sec": features.time_gap_sec,
                        "width_delta_ratio": features.width_delta_ratio,
                        "height_delta_ratio": features.height_delta_ratio,
                        "left_conf": features.left_conf,
                        "right_conf": features.right_conf,
                    }
                ]
            )
            score = float(prob[0]) if len(prob) else 0.0
        elif self._cfg.backend == "siamese_torch" and self._siamese_torch_model is not None:
            pair_features = example_to_feature_vector(
                {
                    "iou": features.iou,
                    "hash_distance": features.hash_distance,
                    "area_ratio": features.area_ratio,
                    "duration_sec": features.duration_sec,
                    "time_gap_sec": features.time_gap_sec,
                    "width_delta_ratio": features.width_delta_ratio,
                    "height_delta_ratio": features.height_delta_ratio,
                    "left_conf": features.left_conf,
                    "right_conf": features.right_conf,
                }
            )
            left_bbox = features.left_bbox or {}
            right_bbox = features.right_bbox or {}
            score = self._siamese_torch_model.predict_proba(
                left_frame_path=features.left_frame_path,
                right_frame_path=features.right_frame_path,
                left_bbox=left_bbox,
                right_bbox=right_bbox,
                pair_features=pair_features,
            )
        else:
            normalized_hash = 1.0 - min(1.0, features.hash_distance / max(self._cfg.ambiguous_hash_max, 1))
            score = (features.iou * 0.65) + (normalized_hash * 0.35)
        pred_label = "same" if score >= self._cfg.score_threshold else "different"
        return GroupingSiameseDecision(
            pair_id=features.pair_id,
            backend=self._cfg.backend,
            routed=True,
            score=score,
            pred_label=pred_label,
            apply_decision=self._cfg.apply_decision,
        )
