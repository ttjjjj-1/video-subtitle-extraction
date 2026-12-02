from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


FEATURE_NAMES = [
    "iou",
    "hash_distance_norm",
    "area_ratio",
    "duration_sec_norm",
    "time_gap_sec_norm",
    "width_delta_ratio",
    "height_delta_ratio",
    "conf_mean",
    "conf_gap",
]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def example_to_feature_vector(example: dict) -> np.ndarray:
    hash_distance = float(example.get("hash_distance", 0.0))
    duration_sec = float(example.get("duration_sec", 0.0))
    time_gap_sec = float(example.get("time_gap_sec", 0.0))
    left_conf = float(example.get("left_conf", 0.0))
    right_conf = float(example.get("right_conf", 0.0))
    return np.array(
        [
            float(example.get("iou", 0.0)),
            hash_distance / 64.0,
            float(example.get("area_ratio", 0.0)),
            min(duration_sec, 12.0) / 12.0,
            min(time_gap_sec, 6.0) / 6.0,
            float(example.get("width_delta_ratio", 0.0)),
            float(example.get("height_delta_ratio", 0.0)),
            (left_conf + right_conf) / 2.0,
            abs(left_conf - right_conf),
        ],
        dtype=np.float64,
    )


def build_feature_matrix(examples: list[dict]) -> np.ndarray:
    if not examples:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.vstack([example_to_feature_vector(example) for example in examples])


def build_label_vector(examples: list[dict]) -> np.ndarray:
    labels = [1.0 if str(example.get("label", "")).strip().lower() == "same" else 0.0 for example in examples]
    return np.array(labels, dtype=np.float64)


@dataclass
class PairClassifierMetrics:
    accuracy: float
    precision_same: float
    recall_same: float
    f1_same: float
    tp: int
    fp: int
    tn: int
    fn: int


class LogisticPairClassifier:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0

    def fit(
        self,
        examples: list[dict],
        lr: float = 0.2,
        epochs: int = 1200,
        l2: float = 1e-4,
    ) -> None:
        x = build_feature_matrix(examples)
        y = build_label_vector(examples)
        if x.shape[0] == 0:
            raise ValueError("No training examples.")

        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        self.std_[self.std_ < 1e-6] = 1.0
        x_norm = (x - self.mean_) / self.std_

        weights = np.zeros(x.shape[1], dtype=np.float64)
        bias = 0.0
        n = float(x.shape[0])

        for _ in range(epochs):
            logits = x_norm @ weights + bias
            probs = sigmoid(logits)
            error = probs - y
            grad_w = (x_norm.T @ error) / n + (l2 * weights)
            grad_b = float(error.mean())
            weights -= lr * grad_w
            bias -= lr * grad_b

        self.weights_ = weights
        self.bias_ = bias

    def predict_proba(self, examples: list[dict]) -> np.ndarray:
        if self.mean_ is None or self.std_ is None or self.weights_ is None:
            raise ValueError("Model is not fitted.")
        x = build_feature_matrix(examples)
        if x.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        x_norm = (x - self.mean_) / self.std_
        logits = x_norm @ self.weights_ + self.bias_
        return sigmoid(logits)

    def evaluate(self, examples: list[dict], threshold: float = 0.5) -> PairClassifierMetrics:
        probs = self.predict_proba(examples)
        truth = build_label_vector(examples)
        pred = (probs >= threshold).astype(np.float64)
        tp = int(np.sum((pred == 1.0) & (truth == 1.0)))
        fp = int(np.sum((pred == 1.0) & (truth == 0.0)))
        tn = int(np.sum((pred == 0.0) & (truth == 0.0)))
        fn = int(np.sum((pred == 0.0) & (truth == 1.0)))
        accuracy = (tp + tn) / len(examples) if examples else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
        return PairClassifierMetrics(
            accuracy=round(accuracy, 4),
            precision_same=round(precision, 4),
            recall_same=round(recall, 4),
            f1_same=round(f1, 4),
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
        )

    def to_dict(self) -> dict:
        if self.mean_ is None or self.std_ is None or self.weights_ is None:
            raise ValueError("Model is not fitted.")
        return {
            "feature_names": FEATURE_NAMES,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
            "weights": self.weights_.tolist(),
            "bias": self.bias_,
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict) -> "LogisticPairClassifier":
        model = cls()
        model.mean_ = np.array(payload["mean"], dtype=np.float64)
        model.std_ = np.array(payload["std"], dtype=np.float64)
        model.weights_ = np.array(payload["weights"], dtype=np.float64)
        model.bias_ = float(payload["bias"])
        return model

    @classmethod
    def load(cls, path: Path) -> "LogisticPairClassifier":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)
