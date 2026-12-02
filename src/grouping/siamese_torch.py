from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import Dataset

from src.core.device import resolve_device
from src.grouping.pair_classifier import FEATURE_NAMES, example_to_feature_vector


def _read_image(path: str) -> np.ndarray | None:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except OSError:
        return None


def _crop_gray(image: np.ndarray, bbox: dict, crop_margin: int = 2) -> np.ndarray:
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, int(float(bbox["x1"])) - crop_margin))
    y1 = max(0, min(h - 1, int(float(bbox["y1"])) - crop_margin))
    x2 = max(0, min(w, int(float(bbox["x2"])) + crop_margin))
    y2 = max(0, min(h, int(float(bbox["y2"])) + crop_margin))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((32, 128), dtype=np.uint8)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((32, 128), dtype=np.uint8)
    return crop


def _resize_with_pad(gray: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = gray.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((out_h, out_w), dtype=np.float32)
    scale = min(out_w / float(w), out_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((out_h, out_w), 255, dtype=np.uint8)
    y0 = (out_h - new_h) // 2
    x0 = (out_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas.astype(np.float32) / 255.0


class SubtitleCropPairDataset(Dataset):
    def __init__(
        self,
        examples: list[dict],
        image_height: int = 48,
        image_width: int = 192,
        crop_margin: int = 2,
    ) -> None:
        self.examples = examples
        self.image_height = image_height
        self.image_width = image_width
        self.crop_margin = crop_margin
        self._image_cache: dict[str, np.ndarray | None] = {}

    def __len__(self) -> int:
        return len(self.examples)

    def _frame_image(self, path: str) -> np.ndarray | None:
        if path not in self._image_cache:
            self._image_cache[path] = _read_image(path)
        return self._image_cache[path]

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        ex = self.examples[idx]
        left_img = self._frame_image(str(ex["left_frame_path"]))
        right_img = self._frame_image(str(ex["right_frame_path"]))
        if left_img is None or right_img is None:
            raise FileNotFoundError(f"Failed to read frame image for pair {ex['pair_id']}")
        left_crop = _crop_gray(left_img, ex["left_bbox"], crop_margin=self.crop_margin)
        right_crop = _crop_gray(right_img, ex["right_bbox"], crop_margin=self.crop_margin)
        left_norm = _resize_with_pad(left_crop, self.image_height, self.image_width)
        right_norm = _resize_with_pad(right_crop, self.image_height, self.image_width)
        pair_features = example_to_feature_vector(ex).astype(np.float32)
        label = 1.0 if str(ex.get("label", "")).strip().lower() == "same" else 0.0
        return {
            "left": torch.from_numpy(left_norm).unsqueeze(0),
            "right": torch.from_numpy(right_norm).unsqueeze(0),
            "pair_features": torch.from_numpy(pair_features),
            "label": torch.tensor(label, dtype=torch.float32),
        }


class SiameseEncoder(nn.Module):
    def __init__(self, embedding_dim: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(64, embedding_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = x.flatten(1)
        x = self.proj(x)
        return x


class SiamesePairNet(nn.Module):
    def __init__(self, pair_feature_dim: int, embedding_dim: int = 64) -> None:
        super().__init__()
        self.encoder = SiameseEncoder(embedding_dim=embedding_dim)
        classifier_in = embedding_dim * 2 + pair_feature_dim
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, left: Tensor, right: Tensor, pair_features: Tensor) -> Tensor:
        left_emb = self.encoder(left)
        right_emb = self.encoder(right)
        abs_diff = torch.abs(left_emb - right_emb)
        mul = left_emb * right_emb
        fused = torch.cat([abs_diff, mul, pair_features], dim=1)
        logits = self.classifier(fused).squeeze(1)
        return logits


@dataclass
class SiameseMetrics:
    accuracy: float
    precision_same: float
    recall_same: float
    f1_same: float
    tp: int
    fp: int
    tn: int
    fn: int


def compute_binary_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> SiameseMetrics:
    pred = (probs >= threshold).astype(np.float32)
    truth = labels.astype(np.float32)
    tp = int(np.sum((pred == 1.0) & (truth == 1.0)))
    fp = int(np.sum((pred == 1.0) & (truth == 0.0)))
    tn = int(np.sum((pred == 0.0) & (truth == 0.0)))
    fn = int(np.sum((pred == 0.0) & (truth == 1.0)))
    accuracy = float((tp + tn) / len(labels)) if len(labels) else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
    f1 = float((2 * precision * recall) / (precision + recall)) if (precision + recall) else 0.0
    return SiameseMetrics(
        accuracy=round(accuracy, 4),
        precision_same=round(precision, 4),
        recall_same=round(recall, 4),
        f1_same=round(f1, 4),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def save_checkpoint(
    path: Path,
    model: SiamesePairNet,
    image_height: int,
    image_width: int,
    crop_margin: int,
) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "image_height": image_height,
        "image_width": image_width,
        "crop_margin": crop_margin,
        "pair_feature_dim": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> tuple[SiamesePairNet, dict]:
    payload = torch.load(path, map_location=map_location)
    model = SiamesePairNet(pair_feature_dim=int(payload["pair_feature_dim"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    meta = {
        "image_height": int(payload["image_height"]),
        "image_width": int(payload["image_width"]),
        "crop_margin": int(payload["crop_margin"]),
        "feature_names": list(payload.get("feature_names", FEATURE_NAMES)),
    }
    return model, meta


def dump_report(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class SiameseTorchScorer:
    def __init__(self, checkpoint_path: Path, device: str = "cpu") -> None:
        self._device = torch.device(resolve_device(device))
        self._model, self._meta = load_checkpoint(checkpoint_path, map_location=self._device)
        self._model.to(self._device)
        self._model.eval()

    @property
    def meta(self) -> dict:
        return dict(self._meta)

    def predict_proba(
        self,
        left_frame_path: str,
        right_frame_path: str,
        left_bbox: dict,
        right_bbox: dict,
        pair_features: np.ndarray,
    ) -> float:
        left_img = _read_image(left_frame_path)
        right_img = _read_image(right_frame_path)
        if left_img is None or right_img is None:
            return 0.0
        left_crop = _crop_gray(left_img, left_bbox, crop_margin=self._meta["crop_margin"])
        right_crop = _crop_gray(right_img, right_bbox, crop_margin=self._meta["crop_margin"])
        left_norm = _resize_with_pad(left_crop, self._meta["image_height"], self._meta["image_width"])
        right_norm = _resize_with_pad(right_crop, self._meta["image_height"], self._meta["image_width"])
        left_tensor = torch.from_numpy(left_norm).unsqueeze(0).unsqueeze(0).to(self._device, dtype=torch.float32)
        right_tensor = torch.from_numpy(right_norm).unsqueeze(0).unsqueeze(0).to(self._device, dtype=torch.float32)
        feature_tensor = torch.from_numpy(pair_features.astype(np.float32)).unsqueeze(0).to(self._device)
        with torch.no_grad():
            logits = self._model(left_tensor, right_tensor, feature_tensor)
            probs = torch.sigmoid(logits)
        return float(probs.item())
