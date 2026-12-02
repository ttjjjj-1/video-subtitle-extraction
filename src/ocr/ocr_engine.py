from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.core.device import resolve_device, resolve_paddle_use_gpu
from src.core.config import OcrConfig


@dataclass
class OcrResult:
    text: str
    score: float
    backend: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "score": round(self.score, 4),
            "backend": self.backend,
            "status": self.status,
        }


@dataclass
class OcrLineResult:
    text: str
    score: float
    backend: str
    status: str
    bbox: tuple[float, float, float, float]


class OcrEngine:
    def __init__(self, cfg: OcrConfig) -> None:
        self._cfg = cfg
        self._device = resolve_device(cfg.device)
        self._use_paddle_gpu = resolve_paddle_use_gpu(cfg.device)
        self._preferred_backend = "fallback"
        self._paddle = None
        self._rapid = None
        self._disable_paddle_after_failure = False
        backend_mode = (cfg.backend or "auto").lower()
        self._backend_mode = backend_mode

        if not cfg.enabled:
            return

        allow_paddle = backend_mode in {"auto", "paddleocr"}
        allow_rapid = backend_mode in {"auto", "rapidocr"}

        if allow_paddle:
            try:
                from paddleocr import PaddleOCR  # type: ignore

                self._paddle = PaddleOCR(
                    lang=cfg.lang,
                    use_textline_orientation=cfg.use_angle_cls,
                    use_gpu=self._use_paddle_gpu,
                )
                self._preferred_backend = "paddleocr"
            except Exception as exc:  # pragma: no cover - depends on local runtime
                logging.warning("PaddleOCR init failed, will try RapidOCR: %s", exc)

        if allow_rapid:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore

                self._rapid = RapidOCR()
                if self._preferred_backend == "fallback":
                    self._preferred_backend = "rapidocr"
            except Exception as exc:  # pragma: no cover - depends on local runtime
                logging.warning("RapidOCR init failed: %s", exc)

    @property
    def backend(self) -> str:
        return self._preferred_backend

    @property
    def ready(self) -> bool:
        return self._paddle is not None or self._rapid is not None

    @property
    def backend_mode(self) -> str:
        return self._backend_mode

    def crop_subtitle_region(
        self,
        image: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> np.ndarray | None:
        h, w = image.shape[:2]
        margin = max(0, int(self._cfg.crop_margin))
        left = max(0, min(w - 1, int(x1) - margin))
        top = max(0, min(h - 1, int(y1) - margin))
        right = max(0, min(w, int(x2) + margin))
        bottom = max(0, min(h, int(y2) + margin))
        if right <= left or bottom <= top:
            return None
        return image[top:bottom, left:right]

    def recognize_crop(self, crop: np.ndarray | None) -> OcrResult:
        if crop is None or crop.size == 0:
            return OcrResult(
                text=self._cfg.fallback_text,
                score=0.0,
                backend=self.backend,
                status="empty_crop",
            )

        if not self.ready:
            return OcrResult(
                text=self._cfg.fallback_text,
                score=0.0,
                backend="fallback",
                status="backend_unavailable",
            )

        if self._paddle is not None and not self._disable_paddle_after_failure:
            paddle_result = self._run_paddle(crop)
            if paddle_result.text:
                return paddle_result

            if paddle_result.status == "inference_error":
                self._disable_paddle_after_failure = True

            if self._backend_mode == "auto" and self._rapid is not None:
                rapid_result = self._run_rapid(crop)
                if rapid_result.text:
                    rapid_result.status = f"fallback_after_{paddle_result.status}"
                    return rapid_result
                return OcrResult(
                    text=self._cfg.fallback_text,
                    score=0.0,
                    backend="rapidocr",
                    status=f"paddle_{paddle_result.status}|rapid_{rapid_result.status}",
                )

            return paddle_result

        if self._rapid is not None:
            return self._run_rapid(crop)

        return OcrResult(
            text=self._cfg.fallback_text,
            score=0.0,
            backend="fallback",
            status="backend_unavailable",
        )

    def recognize_crop_lines(self, crop: np.ndarray | None) -> list[OcrLineResult]:
        if crop is None or crop.size == 0 or not self.ready:
            return []
        if self._rapid is not None:
            return self._run_rapid_lines(crop)
        return []

    def _run_paddle(self, crop: np.ndarray) -> OcrResult:
        try:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            raw = self._paddle.predict(
                rgb,
                use_textline_orientation=self._cfg.use_angle_cls,
                text_rec_score_thresh=0.0,
            )
            texts, scores = self._extract_text_scores(raw)
        except Exception as exc:  # pragma: no cover - local runtime dependent
            logging.warning("PaddleOCR inference failed, switching to RapidOCR: %s", exc)
            return OcrResult(
                text=self._cfg.fallback_text,
                score=0.0,
                backend="paddleocr",
                status="inference_error",
            )

        if not texts:
            return OcrResult(
                text=self._cfg.fallback_text,
                score=0.0,
                backend="paddleocr",
                status="no_text",
            )

        return OcrResult(
            text=self._normalize_text("".join(texts)),
            score=sum(scores) / len(scores) if scores else 0.0,
            backend="paddleocr",
            status="ok",
        )

    def _run_rapid(self, crop: np.ndarray) -> OcrResult:
        try:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            raw, _ = self._rapid(rgb)
        except Exception as exc:  # pragma: no cover - local runtime dependent
            logging.warning("RapidOCR inference failed: %s", exc)
            return OcrResult(
                text=self._cfg.fallback_text,
                score=0.0,
                backend="rapidocr",
                status="inference_error",
            )

        texts: list[str] = []
        scores: list[float] = []
        for item in raw or []:
            if not item or len(item) < 3:
                continue
            text = self._clean_piece(str(item[1]))
            score = self._safe_float(item[2])
            if text and score >= self._cfg.drop_score:
                texts.append(text)
                scores.append(score)

        if not texts:
            return OcrResult(
                text=self._cfg.fallback_text,
                score=0.0,
                backend="rapidocr",
                status="no_text",
            )

        return OcrResult(
            text=self._normalize_text("".join(texts)),
            score=sum(scores) / len(scores) if scores else 0.0,
            backend="rapidocr",
            status="ok",
        )

    def _run_rapid_lines(self, crop: np.ndarray) -> list[OcrLineResult]:
        try:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            raw, _ = self._rapid(rgb)
        except Exception as exc:  # pragma: no cover - local runtime dependent
            logging.warning("RapidOCR line inference failed: %s", exc)
            return []

        lines: list[OcrLineResult] = []
        for item in raw or []:
            if not item or len(item) < 3:
                continue
            bbox = self._bbox_from_rapid_item(item[0])
            if bbox is None:
                continue
            text = self._normalize_text(str(item[1]))
            score = self._safe_float(item[2])
            if text and score >= self._cfg.drop_score:
                lines.append(
                    OcrLineResult(
                        text=text,
                        score=score,
                        backend="rapidocr",
                        status="ok",
                        bbox=bbox,
                    )
                )
        lines.sort(key=lambda item: ((item.bbox[1] + item.bbox[3]) / 2.0, item.bbox[0]))
        return lines

    def _extract_text_scores(self, raw: Any) -> tuple[list[str], list[float]]:
        texts: list[str] = []
        scores: list[float] = []

        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            payload = self._coerce_payload(item)

            if isinstance(payload, dict):
                dict_texts, dict_scores = self._extract_from_dict(payload)
                texts.extend(dict_texts)
                scores.extend(dict_scores)
                continue

            if isinstance(payload, list):
                list_texts, list_scores = self._extract_from_list(payload)
                texts.extend(list_texts)
                scores.extend(list_scores)

        return texts, scores

    def _coerce_payload(self, item: Any) -> Any:
        if item is None:
            return None
        if isinstance(item, (dict, list, tuple, str, int, float)):
            return item
        if hasattr(item, "res"):
            return getattr(item, "res")
        if hasattr(item, "to_dict"):
            try:
                return item.to_dict()
            except Exception:
                pass
        if hasattr(item, "json"):
            try:
                json_value = item.json
                return json_value() if callable(json_value) else json_value
            except Exception:
                pass
        if hasattr(item, "__dict__"):
            return vars(item)
        return item

    def _extract_from_dict(self, payload: dict[str, Any]) -> tuple[list[str], list[float]]:
        texts: list[str] = []
        scores: list[float] = []

        rec_texts = payload.get("rec_texts") or payload.get("texts")
        rec_scores = payload.get("rec_scores") or payload.get("scores")
        if isinstance(rec_texts, list):
            if not isinstance(rec_scores, list):
                rec_scores = [1.0] * len(rec_texts)
            for text, score in zip(rec_texts, rec_scores):
                clean_text = self._clean_piece(text)
                clean_score = self._safe_float(score)
                if clean_text and clean_score >= self._cfg.drop_score:
                    texts.append(clean_text)
                    scores.append(clean_score)
            return texts, scores

        for value in payload.values():
            coerced = self._coerce_payload(value)
            if isinstance(coerced, dict):
                sub_texts, sub_scores = self._extract_from_dict(coerced)
                texts.extend(sub_texts)
                scores.extend(sub_scores)
            elif isinstance(coerced, list):
                sub_texts, sub_scores = self._extract_from_list(coerced)
                texts.extend(sub_texts)
                scores.extend(sub_scores)

        return texts, scores

    def _extract_from_list(self, payload: list[Any]) -> tuple[list[str], list[float]]:
        texts: list[str] = []
        scores: list[float] = []

        if len(payload) >= 2 and isinstance(payload[1], (list, tuple)) and len(payload[1]) >= 2:
            clean_text = self._clean_piece(payload[1][0])
            clean_score = self._safe_float(payload[1][1])
            if clean_text and clean_score >= self._cfg.drop_score:
                return [clean_text], [clean_score]

        for item in payload:
            coerced = self._coerce_payload(item)
            if isinstance(coerced, dict):
                sub_texts, sub_scores = self._extract_from_dict(coerced)
                texts.extend(sub_texts)
                scores.extend(sub_scores)
            elif isinstance(coerced, list):
                sub_texts, sub_scores = self._extract_from_list(coerced)
                texts.extend(sub_texts)
                scores.extend(sub_scores)

        return texts, scores

    def _clean_piece(self, value: Any) -> str:
        text = str(value).strip()
        text = re.sub(r"\s+", "", text)
        return text

    def _normalize_text(self, text: str) -> str:
        text = self._clean_piece(text)
        text = re.sub(r"(.)\1{2,}", r"\1", text)
        text = re.sub(r"(.{2,8})\1{2,}", r"\1", text)
        text = re.sub(r"([，。！？；：,.!?;:])\1{1,}", r"\1", text)
        text = (
            text.replace(",", "，")
            .replace(":", "：")
            .replace(";", "；")
            .replace("?", "？")
            .replace("!", "！")
            .replace("(", "（")
            .replace(")", "）")
        )
        text = re.sub(r"^[，。！？；：]+", "", text)
        text = re.sub(r"[，；：]{2,}$", "。", text)
        return text

    def _safe_float(self, value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _bbox_from_rapid_item(self, value: Any) -> tuple[float, float, float, float] | None:
        try:
            points = list(value)
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
        except (TypeError, ValueError, IndexError):
            return None
        if not xs or not ys:
            return None
        return min(xs), min(ys), max(xs), max(ys)

