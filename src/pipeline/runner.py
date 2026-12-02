from __future__ import annotations

import json
import logging
import re
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import threading

import cv2
import numpy as np
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback for minimal env
    def tqdm(iterable, **_: object):
        return iterable

from src.core.config import AppConfig
from src.data.dataset_index import build_episode_index
from src.detection.geometry_filter import DynamicCenterBand, GeometryFilter
from src.detection.yolo_detector import YoloDetector
from src.grouping.siamese_gate import GroupingSiameseFeatures, GroupingSiameseJudge
from src.grouping.semantic_grouper import FrameHit, SemanticGrouper, calc_phash
from src.kb import (
    build_kb_merge_candidates,
    build_kb_passage_payload,
    build_kb_payload,
    build_kb_topic_block_payload,
)
from src.ocr.ocr_engine import OcrEngine, OcrResult
from src.segment_merge import build_segment_merge_candidates
from src.schemas.types import BBox, KbSubtitleEntry, SubtitleSegment
from src.schemas.types import KbPassageEntry


class FrameCache:
    def __init__(self, max_size: int) -> None:
        self._max_size = max(1, max_size)
        self._cache: OrderedDict[str, np.ndarray | None] = OrderedDict()

    def _read_image(self, frame_path: Path) -> np.ndarray | None:
        try:
            data = np.fromfile(str(frame_path), dtype=np.uint8)
            if data.size == 0:
                return None
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except OSError:
            return None

    def get(self, frame_path: Path) -> np.ndarray | None:
        key = str(frame_path)
        if key in self._cache:
            image = self._cache.pop(key)
            self._cache[key] = image
            return image
        image = self._read_image(frame_path)
        self._cache[key] = image
        if len(self._cache) > self._max_size:
            self._cache.popitem(last=False)
        return image


_OCR_ENGINE_LOCAL = threading.local()


def _thread_ocr_engine(cfg: AppConfig) -> OcrEngine:
    engine = getattr(_OCR_ENGINE_LOCAL, "engine", None)
    if engine is None:
        engine = OcrEngine(cfg.ocr)
        _OCR_ENGINE_LOCAL.engine = engine
    return engine


def _normalize_text_key(text: str) -> str:
    return "".join(str(text).strip().split())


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


def _time_interval_iou(
    start_a: float,
    end_a: float,
    start_b: float,
    end_b: float,
) -> float:
    inter = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    union = max(end_a, end_b) - min(start_a, start_b)
    if union <= 0:
        return 0.0
    return inter / union


def _char_ngram_counts(text: str) -> dict[str, float]:
    key = _normalize_text_key(text)
    counts: dict[str, float] = {}
    if not key:
        return counts
    for ch in key:
        token = f"u:{ch}"
        counts[token] = counts.get(token, 0.0) + 1.0
    for idx in range(len(key) - 1):
        token = f"b:{key[idx:idx+2]}"
        counts[token] = counts.get(token, 0.0) + 1.0
    return counts


def _semantic_text_similarity(a: str, b: str) -> float:
    a_counts = _char_ngram_counts(_fuzzy_text_key(a))
    b_counts = _char_ngram_counts(_fuzzy_text_key(b))
    if not a_counts or not b_counts:
        return 0.0
    dot = sum(value * b_counts.get(token, 0.0) for token, value in a_counts.items())
    norm_a = sum(value * value for value in a_counts.values()) ** 0.5
    norm_b = sum(value * value for value in b_counts.values()) ** 0.5
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _kb_entry_from_payload(payload: dict) -> KbSubtitleEntry:
    return KbSubtitleEntry(
        kb_id=str(payload.get("kb_id", "")),
        source_segment_ids=[str(item) for item in payload.get("source_segment_ids", [])],
        start_ts=float(payload.get("start_ts", 0.0)),
        end_ts=float(payload.get("end_ts", 0.0)),
        text=str(payload.get("text", "")),
        normalized_text=str(payload.get("normalized_text", "")),
        merge_key=str(payload.get("merge_key", "")),
        conf=float(payload.get("conf", 0.0)),
        duration_sec=float(payload.get("duration_sec", 0.0)),
        frame_count=int(payload.get("frame_count", 0)),
    )


def _build_grouping_semantic_score_summary(
    records: list[dict],
    segments: list[SubtitleSegment],
) -> dict:
    if not records or not segments:
        return {"segment_scores": {}, "pair_scores": []}

    frame_to_segment: dict[str, str] = {}
    for seg in segments:
        for frame_id in seg.frame_ids:
            frame_to_segment[str(frame_id)] = str(seg.segment_id)

    segment_stats: dict[str, dict] = {}
    pair_stats: dict[tuple[str, str], dict] = {}
    for record in records:
        if not bool(record.get("routed", False)):
            continue
        left_segment_id = frame_to_segment.get(str(record.get("left_frame_id", "")))
        right_segment_id = frame_to_segment.get(str(record.get("right_frame_id", "")))
        if not left_segment_id or not right_segment_id:
            continue

        score = float(record.get("score", 0.0))
        pred_label = str(record.get("pred_label", ""))
        for segment_id in {left_segment_id, right_segment_id}:
            stats = segment_stats.setdefault(
                segment_id,
                {
                    "segment_id": segment_id,
                    "score_count": 0,
                    "score_sum": 0.0,
                    "score_max": 0.0,
                    "same_vote_count": 0,
                    "different_vote_count": 0,
                },
            )
            stats["score_count"] += 1
            stats["score_sum"] += score
            stats["score_max"] = max(float(stats["score_max"]), score)
            if pred_label == "same":
                stats["same_vote_count"] += 1
            elif pred_label == "different":
                stats["different_vote_count"] += 1

        if left_segment_id == right_segment_id:
            continue

        pair_key = tuple(sorted((left_segment_id, right_segment_id)))
        pair = pair_stats.setdefault(
            pair_key,
            {
                "left_segment_id": pair_key[0],
                "right_segment_id": pair_key[1],
                "score_count": 0,
                "score_sum": 0.0,
                "score_max": 0.0,
                "same_vote_count": 0,
                "different_vote_count": 0,
            },
        )
        pair["score_count"] += 1
        pair["score_sum"] += score
        pair["score_max"] = max(float(pair["score_max"]), score)
        if pred_label == "same":
            pair["same_vote_count"] += 1
        elif pred_label == "different":
            pair["different_vote_count"] += 1

    segment_scores: dict[str, dict] = {}
    for segment_id, stats in segment_stats.items():
        count = max(int(stats["score_count"]), 1)
        segment_scores[segment_id] = {
            "score_count": int(stats["score_count"]),
            "score_mean": round(float(stats["score_sum"]) / count, 4),
            "score_max": round(float(stats["score_max"]), 4),
            "same_vote_count": int(stats["same_vote_count"]),
            "different_vote_count": int(stats["different_vote_count"]),
        }

    pair_scores: list[dict] = []
    for pair in pair_stats.values():
        count = max(int(pair["score_count"]), 1)
        pair_scores.append(
            {
                "left_segment_id": str(pair["left_segment_id"]),
                "right_segment_id": str(pair["right_segment_id"]),
                "score_count": int(pair["score_count"]),
                "score_mean": round(float(pair["score_sum"]) / count, 4),
                "score_max": round(float(pair["score_max"]), 4),
                "same_vote_count": int(pair["same_vote_count"]),
                "different_vote_count": int(pair["different_vote_count"]),
            }
        )
    pair_scores.sort(
        key=lambda item: (
            -item["same_vote_count"],
            -item["score_max"],
            item["left_segment_id"],
            item["right_segment_id"],
        )
    )
    return {
        "segment_scores": segment_scores,
        "pair_scores": pair_scores,
    }


def _segment_duration(seg: SubtitleSegment) -> float:
    return max(0.0, float(seg.end_ts) - float(seg.start_ts))


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped


def _should_merge_text(prev_text: str, cur_text: str) -> bool:
    prev_key = _normalize_text_key(prev_text)
    cur_key = _normalize_text_key(cur_text)
    if not prev_key or not cur_key:
        return False
    if prev_key == cur_key:
        return True
    dist = _edit_distance(prev_key, cur_key)
    base = max(len(prev_key), len(cur_key))
    return dist <= 1 or (base > 0 and dist / base <= 0.12)


def _merge_text_segments(segments: list[SubtitleSegment]) -> list[SubtitleSegment]:
    if not segments:
        return []

    merged: list[SubtitleSegment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if _should_merge_text(prev.text, seg.text):
            prev.end_ts = seg.end_ts
            prev.frame_ids.extend(seg.frame_ids)
            prev.frame_ids = _dedupe_preserve_order(prev.frame_ids)
            if seg.conf > prev.conf:
                prev.conf = seg.conf
                prev.text = seg.text
            continue
        merged.append(seg)

    for idx, seg in enumerate(merged, start=1):
        seg.segment_id = f"seg_{idx:04d}"
    return merged


def _pick_better_clean_text(a: SubtitleSegment, b: SubtitleSegment) -> tuple[str, float]:
    a_key = _fuzzy_text_key(a.text)
    b_key = _fuzzy_text_key(b.text)
    if b.conf > a.conf + 0.03:
        return b.text, b.conf
    if a.conf > b.conf + 0.03:
        return a.text, a.conf
    if len(b_key) > len(a_key):
        return b.text, max(a.conf, b.conf)
    return a.text, max(a.conf, b.conf)


def _can_merge_clean_pair(prev: SubtitleSegment, cur: SubtitleSegment, cfg) -> bool:
    prev_key = _fuzzy_text_key(prev.text)
    cur_key = _fuzzy_text_key(cur.text)
    if not prev_key or not cur_key:
        return False

    dist = _edit_distance(prev_key, cur_key)
    similarity = _semantic_text_similarity(prev_key, cur_key)
    dt = float(cur.start_ts) - float(prev.end_ts)
    time_iou = _time_interval_iou(prev.start_ts, prev.end_ts, cur.start_ts, cur.end_ts)

    if time_iou > cfg.temporal_iou_min and dist <= cfg.max_edit_distance:
        return True
    if dt <= cfg.neighbor_gap_sec and dist <= cfg.max_edit_distance:
        return True
    if dt <= cfg.neighbor_gap_sec and dist <= cfg.loose_merge_max_edit_distance and similarity >= cfg.semantic_similarity_threshold:
        return True
    return _chinese_near_duplicate_text(prev.text, cur.text)


def _merge_short_duration_segments(segments: list[SubtitleSegment], cfg) -> list[SubtitleSegment]:
    if len(segments) <= 1:
        return segments

    merged = [SubtitleSegment(**seg.to_dict()) for seg in segments]
    idx = 0
    while idx < len(merged):
        cur = merged[idx]
        if _segment_duration(cur) > cfg.short_group_max_duration_sec:
            idx += 1
            continue

        candidates: list[tuple[float, int]] = []
        if idx > 0:
            prev = merged[idx - 1]
            if _can_merge_clean_pair(prev, cur, cfg):
                sim = _semantic_text_similarity(prev.text, cur.text)
                candidates.append((sim, idx - 1))
        if idx < len(merged) - 1:
            nxt = merged[idx + 1]
            if _can_merge_clean_pair(cur, nxt, cfg):
                sim = _semantic_text_similarity(cur.text, nxt.text)
                candidates.append((sim, idx + 1))

        if not candidates:
            idx += 1
            continue

        _, target_idx = max(candidates, key=lambda item: item[0])
        target = merged[target_idx]
        target.start_ts = min(target.start_ts, cur.start_ts)
        target.end_ts = max(target.end_ts, cur.end_ts)
        target.frame_ids = cur.frame_ids + target.frame_ids if target_idx > idx else target.frame_ids + cur.frame_ids
        target.frame_ids = _dedupe_preserve_order(target.frame_ids)
        target.text, target.conf = _pick_better_clean_text(target, cur)
        merged.pop(idx)
        if target_idx > idx:
            idx = max(0, idx - 1)
        else:
            idx = max(0, target_idx - 1)

    return merged


def _merge_temporal_overlap_duplicates(segments: list[SubtitleSegment], cfg) -> list[SubtitleSegment]:
    if len(segments) <= 1:
        return segments

    merged: list[SubtitleSegment] = []
    for seg in segments:
        if not merged:
            merged.append(seg)
            continue
        prev = merged[-1]
        overlap_iou = _time_interval_iou(prev.start_ts, prev.end_ts, seg.start_ts, seg.end_ts)
        if overlap_iou > cfg.temporal_iou_min and _can_merge_clean_pair(prev, seg, cfg):
            prev.start_ts = min(prev.start_ts, seg.start_ts)
            prev.end_ts = max(prev.end_ts, seg.end_ts)
            prev.frame_ids.extend(seg.frame_ids)
            prev.frame_ids = _dedupe_preserve_order(prev.frame_ids)
            prev.text, prev.conf = _pick_better_clean_text(prev, seg)
            continue
        merged.append(seg)
    return merged


def _merge_clean_semantic_segments(segments: list[SubtitleSegment], cfg) -> list[SubtitleSegment]:
    if not segments or not cfg.enabled:
        return segments

    merged: list[SubtitleSegment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if _can_merge_clean_pair(prev, seg, cfg):
            prev.start_ts = min(prev.start_ts, seg.start_ts)
            prev.end_ts = max(prev.end_ts, seg.end_ts)
            prev.frame_ids.extend(seg.frame_ids)
            prev.frame_ids = _dedupe_preserve_order(prev.frame_ids)
            prev.text, prev.conf = _pick_better_clean_text(prev, seg)
            continue
        merged.append(seg)

    merged = _merge_short_duration_segments(merged, cfg)
    merged = _merge_temporal_overlap_duplicates(merged, cfg)

    for idx, seg in enumerate(merged, start=1):
        seg.segment_id = f"seg_{idx:04d}"
    return merged


def _bbox_iou_from_payload(a: dict, b: dict) -> float:
    coords_a = _bbox_from_payload(a)
    coords_b = _bbox_from_payload(b)
    if coords_a is None or coords_b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = coords_a
    bx1, by1, bx2, by2 = coords_b
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _bbox_geom_close(a: dict, b: dict) -> bool:
    coords_a = _bbox_from_payload(a)
    coords_b = _bbox_from_payload(b)
    if coords_a is None or coords_b is None:
        return False
    ax1, ay1, ax2, ay2 = coords_a
    bx1, by1, bx2, by2 = coords_b
    aw = max(0.0, ax2 - ax1)
    ah = max(0.0, ay2 - ay1)
    bw = max(0.0, bx2 - bx1)
    bh = max(0.0, by2 - by1)
    acx = (ax1 + ax2) / 2.0
    bcx = (bx1 + bx2) / 2.0
    acy = (ay1 + ay2) / 2.0
    bcy = (by1 + by2) / 2.0
    width_delta = abs(aw - bw) / max(aw, bw, 1e-6)
    height_delta = abs(ah - bh) / max(ah, bh, 1e-6)
    dx = abs(acx - bcx) / max(aw, bw, 1e-6)
    dy = abs(acy - bcy) / max(ah, bh, 1e-6)
    return width_delta <= 0.02 and height_delta <= 0.05 and dx <= 0.01 and dy <= 0.03


def _loosely_same_text(prev_text: str, cur_text: str) -> bool:
    prev_key = _normalize_text_key(prev_text)
    cur_key = _normalize_text_key(cur_text)
    if not prev_key or not cur_key:
        return False
    if prev_key in cur_key or cur_key in prev_key:
        return True
    dist = _edit_distance(prev_key, cur_key)
    base = max(len(prev_key), len(cur_key))
    return base > 0 and dist / base <= 0.25


def _fuzzy_text_key(text: str) -> str:
    key = _normalize_text_key(text)
    key = re.sub(r"(.)\1{1,}", r"\1", key)
    key = re.sub(r"(.{2,8})\1{1,}", r"\1", key)
    return key


def _loosely_same_transition_text(prev_text: str, cur_text: str) -> bool:
    prev_key = _fuzzy_text_key(prev_text)
    cur_key = _fuzzy_text_key(cur_text)
    if not prev_key or not cur_key:
        return False
    if prev_key == cur_key or prev_key in cur_key or cur_key in prev_key:
        return True
    dist = _edit_distance(prev_key, cur_key)
    base = max(len(prev_key), len(cur_key))
    return base > 0 and dist / base <= 0.35


def _chinese_near_duplicate_text(prev_text: str, cur_text: str) -> bool:
    prev_key = _fuzzy_text_key(prev_text)
    cur_key = _fuzzy_text_key(cur_text)
    if not prev_key or not cur_key:
        return False
    if prev_key == cur_key or prev_key in cur_key or cur_key in prev_key:
        return True
    len_delta = abs(len(prev_key) - len(cur_key))
    dist = _edit_distance(prev_key, cur_key)
    base = max(len(prev_key), len(cur_key))
    if base <= 0:
        return False
    if len_delta <= 2 and dist <= 2:
        return True
    if len_delta <= 3 and dist <= 3 and dist / base <= 0.22:
        return True
    return dist / base <= 0.18


def _suppress_boundary_segments(
    segments: list[SubtitleSegment],
    groups_payload: list[dict],
    min_iou: float = 0.97,
    min_conf_gain: float = 0.08,
    min_best_conf: float = 0.94,
    max_short_len: int = 3,
    allow_best_leading: bool = False,
    text_matcher=_loosely_same_transition_text,
) -> list[SubtitleSegment]:
    if len(segments) <= 1 or len(groups_payload) != len(segments):
        return segments

    kept: list[SubtitleSegment] = []
    idx = 0
    while idx < len(segments):
        cur = segments[idx]
        cur_group = groups_payload[idx]
        candidate_end = idx

        for probe in range(idx + 1, min(idx + 3, len(segments))):
            prev_group = groups_payload[probe - 1]
            probe_group = groups_payload[probe]
            prev_seg = segments[probe - 1]
            probe_seg = segments[probe]
            dt = float(probe_seg.start_ts) - float(prev_seg.end_ts)
            if dt > 0.5:
                break
            if _bbox_iou_from_payload(
                prev_group.get("representative_bbox", {}),
                probe_group.get("representative_bbox", {}),
            ) < min_iou:
                break
            if not _bbox_geom_close(
                prev_group.get("representative_bbox", {}),
                probe_group.get("representative_bbox", {}),
            ):
                break
            candidate_end = probe

        if candidate_end > idx:
            run_segments = segments[idx : candidate_end + 1]
            best_offset = max(range(len(run_segments)), key=lambda off: run_segments[off].conf)
            best_idx = idx + best_offset
            best_seg = segments[best_idx]
            non_best_segments = [seg for seg in run_segments if seg is not best_seg]
            conf_ok = best_seg.conf >= cur.conf + min_conf_gain
            if allow_best_leading and non_best_segments:
                conf_ok = all(best_seg.conf >= seg.conf + min_conf_gain for seg in non_best_segments)
            text_ok = all(
                text_matcher(seg.text, best_seg.text)
                for seg in non_best_segments
            )
            noisy_chain_ok = False
            if (
                not text_ok
                and allow_best_leading
                and len(run_segments) == 3
                and best_offset == len(run_segments) - 1
            ):
                first_seg = run_segments[0]
                middle_seg = run_segments[1]
                noisy_chain_ok = (
                    text_matcher(first_seg.text, best_seg.text)
                    and len(middle_seg.frame_ids) <= max_short_len
                    and middle_seg.conf <= max(0.0, best_seg.conf - max(min_conf_gain, 0.12))
                )
            if (
                conf_ok
                and best_seg.conf >= min_best_conf
                and all(len(seg.frame_ids) <= max_short_len for seg in non_best_segments)
                and (text_ok or noisy_chain_ok)
            ):
                best_seg.start_ts = run_segments[0].start_ts
                best_seg.end_ts = run_segments[-1].end_ts
                merged_ids: list[str] = []
                for seg in run_segments:
                    merged_ids.extend(seg.frame_ids)
                best_seg.frame_ids = _dedupe_preserve_order(merged_ids)
                kept.append(best_seg)
                idx = candidate_end + 1
                continue

        kept.append(cur)
        idx += 1

    for new_idx, seg in enumerate(kept, start=1):
        seg.segment_id = f"seg_{new_idx:04d}"
    return kept


def _groups_to_segments(groups: list[dict]) -> list[SubtitleSegment]:
    segments: list[SubtitleSegment] = []
    for idx, g in enumerate(groups, start=1):
        segments.append(
            SubtitleSegment(
                segment_id=f"seg_{idx:04d}",
                start_ts=float(g["start_ts"]),
                end_ts=float(g["end_ts"]),
                text="",
                conf=float(g["mean_conf"]),
                frame_ids=list(g["frame_ids"]),
            )
        )
    return segments


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _bbox_from_payload(payload: dict) -> tuple[float, float, float, float] | None:
    keys = ("x1", "y1", "x2", "y2")
    if not all(k in payload for k in keys):
        return None
    return (
        float(payload["x1"]),
        float(payload["y1"]),
        float(payload["x2"]),
        float(payload["y2"]),
    )


def _bbox_obj_from_payload(payload: dict) -> BBox | None:
    bbox = _bbox_from_payload(payload)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    return BBox(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        conf=float(payload.get("conf", 0.0)),
        cls_id=int(payload.get("cls_id", 0)),
    )


def _select_group_frame_ids(frame_ids: list[str], max_samples: int = 5) -> list[str]:
    if len(frame_ids) <= max_samples:
        return frame_ids
    sample_positions = np.linspace(0, len(frame_ids) - 1, num=max_samples, dtype=int)
    return [frame_ids[pos] for pos in sample_positions.tolist()]


def _bbox_area(payload: dict) -> float:
    bbox = _bbox_from_payload(payload)
    if bbox is None:
        return 0.0
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _bbox_center(payload: dict) -> tuple[float, float] | None:
    bbox = _bbox_from_payload(payload)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _ratio_delta(a: float, b: float) -> float:
    base = max(abs(a), abs(b), 1e-6)
    return abs(a - b) / base


def _frame_clarity(crop: np.ndarray | None) -> float:
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _select_best_group_frame_ids(
    frame_ids: list[str],
    frame_path_by_id: dict[str, Path],
    box_by_frame_id: dict[str, object],
    ocr_engine: OcrEngine,
    frame_cache: FrameCache,
    max_samples: int = 2,
) -> list[str]:
    if len(frame_ids) <= 1:
        return frame_ids
    if len(frame_ids) <= max_samples:
        return frame_ids

    scored: list[tuple[float, str]] = []
    for frame_id in frame_ids:
        frame_path = frame_path_by_id.get(frame_id)
        box = box_by_frame_id.get(frame_id)
        if frame_path is None or box is None:
            continue
        image = frame_cache.get(frame_path)
        if image is None:
            continue
        crop = ocr_engine.crop_subtitle_region(
            image=image,
            x1=box.x1,
            y1=box.y1,
            x2=box.x2,
            y2=box.y2,
        )
        scored.append((_frame_clarity(crop), frame_id))

    if not scored:
        return _select_group_frame_ids(frame_ids, max_samples=max_samples)

    scored.sort(key=lambda item: item[0], reverse=True)
    keep_count = 1 if len(frame_ids) >= 4 else min(max_samples, len(frame_ids))
    top_ids = {frame_id for _, frame_id in scored[:keep_count]}
    return [frame_id for frame_id in frame_ids if frame_id in top_ids]


def _calc_crop_hash(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.astype(np.uint8).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return int(value)


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _lookup_cached_ocr(
    cache: dict[int, OcrResult],
    signature: int,
    near_threshold: int = 2,
) -> tuple[OcrResult | None, str]:
    hit = cache.get(signature)
    if hit is not None:
        return replace(hit), "exact"

    for cached_signature, cached_result in cache.items():
        if _hamming_distance(signature, cached_signature) <= near_threshold:
            return replace(cached_result), "near"

    return None, "miss"


def _should_premerge_groups(
    prev_group: dict,
    cur_group: dict,
    rep_hash_by_group: dict[str, int],
    cfg: AppConfig,
) -> bool:
    if len(list(prev_group.get("frame_ids", []))) > cfg.ocr.premerge_max_group_frames:
        return False
    if len(list(cur_group.get("frame_ids", []))) > cfg.ocr.premerge_max_group_frames:
        return False

    dt = float(cur_group["start_ts"]) - float(prev_group["end_ts"])
    if dt > cfg.ocr.premerge_max_gap_sec:
        return False

    prev_bbox = prev_group.get("representative_bbox", {})
    cur_bbox = cur_group.get("representative_bbox", {})
    prev_center = _bbox_center(prev_bbox)
    cur_center = _bbox_center(cur_bbox)
    if prev_center is None or cur_center is None:
        return False

    prev_area = _bbox_area(prev_bbox)
    cur_area = _bbox_area(cur_bbox)
    if _ratio_delta(prev_area, cur_area) > cfg.ocr.premerge_max_area_delta_ratio:
        return False

    prev_width = max(0.0, float(prev_bbox.get("x2", 0.0)) - float(prev_bbox.get("x1", 0.0)))
    cur_width = max(0.0, float(cur_bbox.get("x2", 0.0)) - float(cur_bbox.get("x1", 0.0)))
    prev_height = max(0.0, float(prev_bbox.get("y2", 0.0)) - float(prev_bbox.get("y1", 0.0)))
    cur_height = max(0.0, float(cur_bbox.get("y2", 0.0)) - float(cur_bbox.get("y1", 0.0)))
    if _ratio_delta(prev_width, cur_width) > cfg.ocr.premerge_max_width_delta_ratio:
        return False
    if _ratio_delta(prev_height, cur_height) > cfg.ocr.premerge_max_height_delta_ratio:
        return False

    dx = abs(prev_center[0] - cur_center[0]) / max(prev_width, cur_width, 1e-6)
    dy = abs(prev_center[1] - cur_center[1]) / max(prev_height, cur_height, 1e-6)
    if dx > cfg.ocr.premerge_max_center_dx_ratio or dy > cfg.ocr.premerge_max_center_dy_ratio:
        return False

    prev_hash = rep_hash_by_group.get(str(prev_group["group_id"]))
    cur_hash = rep_hash_by_group.get(str(cur_group["group_id"]))
    if prev_hash is None or cur_hash is None:
        return False
    return _hamming_distance(prev_hash, cur_hash) <= cfg.ocr.premerge_max_hash_distance


def _should_reuse_previous_result(
    prev_batch: dict,
    cur_batch: dict,
    prev_signature: int | None,
    cur_signature: int | None,
    prev_result: OcrResult | None,
) -> bool:
    if prev_result is None:
        return False
    if not str(prev_result.text).strip():
        return False
    if float(prev_result.score) < 0.9:
        return False
    if prev_signature is None or cur_signature is None:
        return False

    dt = float(cur_batch["start_ts"]) - float(prev_batch["end_ts"])
    if dt > 0.55:
        return False

    prev_bbox = prev_batch.get("representative_bbox", {})
    cur_bbox = cur_batch.get("representative_bbox", {})
    prev_center = _bbox_center(prev_bbox)
    cur_center = _bbox_center(cur_bbox)
    if prev_center is None or cur_center is None:
        return False

    prev_area = _bbox_area(prev_bbox)
    cur_area = _bbox_area(cur_bbox)
    if _ratio_delta(prev_area, cur_area) > 0.06:
        return False

    prev_width = max(0.0, float(prev_bbox.get("x2", 0.0)) - float(prev_bbox.get("x1", 0.0)))
    cur_width = max(0.0, float(cur_bbox.get("x2", 0.0)) - float(cur_bbox.get("x1", 0.0)))
    prev_height = max(0.0, float(prev_bbox.get("y2", 0.0)) - float(prev_bbox.get("y1", 0.0)))
    cur_height = max(0.0, float(cur_bbox.get("y2", 0.0)) - float(cur_bbox.get("y1", 0.0)))
    if _ratio_delta(prev_width, cur_width) > 0.05:
        return False
    if _ratio_delta(prev_height, cur_height) > 0.05:
        return False

    dx = abs(prev_center[0] - cur_center[0]) / max(prev_width, cur_width, 1e-6)
    dy = abs(prev_center[1] - cur_center[1]) / max(prev_height, cur_height, 1e-6)
    if dx > 0.03 or dy > 0.03:
        return False

    return _hamming_distance(prev_signature, cur_signature) <= 1


def _build_ocr_batches(
    groups_payload: list[dict],
    rep_hash_by_group: dict[str, int],
    cfg: AppConfig,
    oversplit_postmerge_summary: dict | None = None,
) -> tuple[list[dict], int]:
    if not groups_payload:
        return [], 0

    share_plan_by_pair: dict[tuple[str, str], dict] = {}
    if oversplit_postmerge_summary:
        for item in list(oversplit_postmerge_summary.get("merged_pairs", [])):
            left_group_id = str(item.get("left_group_id", ""))
            right_group_id = str(item.get("right_group_id", ""))
            if left_group_id and right_group_id:
                share_plan_by_pair[(left_group_id, right_group_id)] = dict(item)

    batches: list[dict] = []
    merge_count = 0

    def _init_batch(group: dict, batch_idx: int) -> dict:
        return {
            "batch_id": f"ocr_batch_{batch_idx:04d}",
            "group_ids": [str(group["group_id"])],
            "frame_ids": list(group["frame_ids"]),
            "representative_frame": str(group["representative_frame"]),
            "representative_bbox": dict(group.get("representative_bbox", {})),
            "start_ts": float(group["start_ts"]),
            "end_ts": float(group["end_ts"]),
        }

    idx = 0
    while idx < len(groups_payload):
        current_group = groups_payload[idx]
        current = _init_batch(current_group, len(batches) + 1)
        prev_group = current_group
        while idx < len(groups_payload) - 1:
            next_group = groups_payload[idx + 1]
            pair_key = (str(prev_group["group_id"]), str(next_group["group_id"]))
            share_plan = share_plan_by_pair.get(pair_key)
            if share_plan is not None:
                source_group_id = str(share_plan.get("source_group_id", str(prev_group["group_id"])))
                source_group = prev_group if source_group_id == str(prev_group["group_id"]) else next_group
                current["group_ids"].append(str(next_group["group_id"]))
                current["frame_ids"] = list(source_group.get("frame_ids", []))
                current["representative_frame"] = str(source_group.get("representative_frame", ""))
                current["representative_bbox"] = dict(source_group.get("representative_bbox", {}))
                current["end_ts"] = float(next_group["end_ts"])
                current["share_mode"] = "oversplit_siamese"
                current["share_source_group_id"] = source_group_id
                merge_count += 1
                idx += 1
                prev_group = next_group
                break
            if not _should_premerge_groups(prev_group, next_group, rep_hash_by_group, cfg):
                break
            current["group_ids"].append(str(next_group["group_id"]))
            current["frame_ids"].extend(list(next_group["frame_ids"]))
            current["end_ts"] = float(next_group["end_ts"])
            merge_count += 1
            idx += 1
            prev_group = next_group
        batches.append(current)
        idx += 1

    return batches, merge_count


def _text_distance_ratio(a: str, b: str) -> float:
    left = _normalize_text_key(a)
    right = _normalize_text_key(b)
    return _edit_distance(left, right) / max(len(left), len(right), 1)


def _select_review_frame_ids(frame_ids: list[str], max_samples: int) -> list[str]:
    max_samples = max(1, int(max_samples))
    if len(frame_ids) <= max_samples:
        return frame_ids
    positions = np.linspace(0, len(frame_ids) - 1, num=max_samples, dtype=int)
    return [frame_ids[pos] for pos in positions.tolist()]


def _group_payload_from_hits(group_id: str, hits: list[FrameHit], source_group_id: str = "") -> dict:
    rep = max(hits, key=lambda hit: hit.conf)
    payload = {
        "group_id": group_id,
        "start_ts": round(float(hits[0].timestamp), 4),
        "end_ts": round(float(hits[-1].timestamp), 4),
        "mean_conf": round(sum(float(hit.conf) for hit in hits) / len(hits), 4),
        "frame_ids": [hit.frame_id for hit in hits],
        "representative_frame": rep.frame_id,
        "representative_bbox": {
            "x1": round(rep.box.x1, 2),
            "y1": round(rep.box.y1, 2),
            "x2": round(rep.box.x2, 2),
            "y2": round(rep.box.y2, 2),
            "conf": round(rep.box.conf, 4),
            "cls_id": int(rep.box.cls_id),
        },
    }
    if source_group_id:
        payload["source_group_id"] = source_group_id
    return payload


def _candidate_long_group_chunks(
    group_hits: list[FrameHit],
    hash_split_distance: int,
    min_chunk_frames: int,
) -> tuple[list[list[FrameHit]], list[dict]]:
    transition_records: list[dict] = []
    candidate_cuts: list[int] = []
    for idx in range(1, len(group_hits)):
        left = group_hits[idx - 1]
        right = group_hits[idx]
        hash_distance = _hamming_distance(int(left.phash), int(right.phash))
        transition_records.append(
            {
                "left_frame_id": left.frame_id,
                "right_frame_id": right.frame_id,
                "left_ts": round(float(left.timestamp), 4),
                "right_ts": round(float(right.timestamp), 4),
                "hash_distance": int(hash_distance),
                "candidate_cut": bool(hash_distance >= hash_split_distance),
            }
        )
        if hash_distance >= hash_split_distance:
            candidate_cuts.append(idx)

    cuts: list[int] = []
    last_cut = 0
    min_chunk_frames = max(1, int(min_chunk_frames))
    for cut in candidate_cuts:
        if cut - last_cut < min_chunk_frames:
            continue
        if len(group_hits) - cut < min_chunk_frames:
            continue
        cuts.append(cut)
        last_cut = cut

    if not cuts:
        return [group_hits], transition_records

    chunks: list[list[FrameHit]] = []
    start = 0
    for cut in cuts:
        chunks.append(group_hits[start:cut])
        start = cut
    chunks.append(group_hits[start:])
    return chunks, transition_records


def _recognize_review_chunk(
    chunk_hits: list[FrameHit],
    frame_path_by_id: dict[str, Path],
    box_by_frame_id: dict[str, object],
    ocr_engine: OcrEngine,
    frame_cache: FrameCache,
    cfg: AppConfig,
) -> dict:
    frame_ids = [hit.frame_id for hit in chunk_hits]
    selected_frame_ids = _select_review_frame_ids(frame_ids, cfg.ocr.long_group_ocr_max_samples)
    fused_crop = _make_fused_crop(
        selected_frame_ids=selected_frame_ids,
        frame_path_by_id=frame_path_by_id,
        box_by_frame_id=box_by_frame_id,
        ocr_engine=ocr_engine,
        frame_cache=frame_cache,
        fusion_mode=cfg.ocr.fusion_mode,
    )
    result = ocr_engine.recognize_crop(fused_crop)
    return {
        "start_ts": round(float(chunk_hits[0].timestamp), 4),
        "end_ts": round(float(chunk_hits[-1].timestamp), 4),
        "frame_ids": frame_ids,
        "selected_frame_ids": selected_frame_ids,
        "text": result.text,
        "score": round(float(result.score), 4),
        "status": result.status,
        "backend": result.backend,
    }


def _should_split_review_chunks(chunk_reviews: list[dict], cfg: AppConfig) -> tuple[bool, list[dict]]:
    comparisons: list[dict] = []
    split = False
    for idx in range(1, len(chunk_reviews)):
        left = chunk_reviews[idx - 1]
        right = chunk_reviews[idx]
        left_text = str(left.get("text", ""))
        right_text = str(right.get("text", ""))
        ratio = _text_distance_ratio(left_text, right_text)
        left_ok = bool(_normalize_text_key(left_text)) and float(left.get("score", 0.0)) >= cfg.ocr.long_group_ocr_min_score
        right_ok = bool(_normalize_text_key(right_text)) and float(right.get("score", 0.0)) >= cfg.ocr.long_group_ocr_min_score
        split_vote = (
            left_ok
            and right_ok
            and ratio >= cfg.ocr.long_group_ocr_min_text_distance_ratio
        )
        comparisons.append(
            {
                "left_index": idx - 1,
                "right_index": idx,
                "text_distance_ratio": round(ratio, 4),
                "left_score": round(float(left.get("score", 0.0)), 4),
                "right_score": round(float(right.get("score", 0.0)), 4),
                "split_vote": bool(split_vote),
            }
        )
        split = split or split_vote
    return split, comparisons


def _review_and_split_long_groups(
    groups_payload: list[dict],
    hit_by_frame_id: dict[str, FrameHit],
    frame_path_by_id: dict[str, Path],
    box_by_frame_id: dict[str, object],
    ocr_engine: OcrEngine,
    frame_cache: FrameCache,
    cfg: AppConfig,
) -> tuple[list[dict], dict]:
    records: list[dict] = []
    summary = {
        "enabled": bool(cfg.ocr.long_group_review_enabled),
        "reviewed_group_count": 0,
        "split_group_count": 0,
        "added_group_count": 0,
        "records": records,
    }
    if not cfg.ocr.long_group_review_enabled:
        return groups_payload, summary

    revised_groups: list[dict] = []
    for group in groups_payload:
        source_group_id = str(group.get("group_id", ""))
        frame_ids = [str(frame_id) for frame_id in group.get("frame_ids", [])]
        group_hits = [hit_by_frame_id[frame_id] for frame_id in frame_ids if frame_id in hit_by_frame_id]
        group_hits.sort(key=lambda hit: (float(hit.timestamp), hit.frame_id))
        duration = max(0.0, float(group.get("end_ts", 0.0)) - float(group.get("start_ts", 0.0)))
        record = {
            "group_id": source_group_id,
            "start_ts": float(group.get("start_ts", 0.0)),
            "end_ts": float(group.get("end_ts", 0.0)),
            "duration_sec": round(duration, 4),
            "frame_count": len(frame_ids),
            "status": "skipped",
        }

        if duration < cfg.ocr.long_group_min_duration_sec or len(group_hits) < cfg.ocr.long_group_min_frames:
            record["reason"] = "below_review_threshold"
            revised_groups.append(group)
            records.append(record)
            continue

        summary["reviewed_group_count"] += 1
        chunks, transitions = _candidate_long_group_chunks(
            group_hits=group_hits,
            hash_split_distance=cfg.ocr.long_group_hash_split_distance,
            min_chunk_frames=cfg.ocr.long_group_min_chunk_frames,
        )
        record["transitions"] = transitions
        if len(chunks) <= 1:
            record["reason"] = "no_hash_cut"
            revised_groups.append(group)
            records.append(record)
            continue

        chunk_reviews = [
            _recognize_review_chunk(
                chunk_hits=chunk,
                frame_path_by_id=frame_path_by_id,
                box_by_frame_id=box_by_frame_id,
                ocr_engine=ocr_engine,
                frame_cache=frame_cache,
                cfg=cfg,
            )
            for chunk in chunks
        ]
        should_split, comparisons = _should_split_review_chunks(chunk_reviews, cfg)
        record["chunk_reviews"] = chunk_reviews
        record["comparisons"] = comparisons
        if not should_split:
            record["reason"] = "ocr_same_or_low_conf"
            revised_groups.append(group)
            records.append(record)
            continue

        summary["split_group_count"] += 1
        record["status"] = "split"
        record["reason"] = "hash_cut_confirmed_by_ocr"
        for chunk in chunks:
            revised_groups.append(_group_payload_from_hits("", chunk, source_group_id=source_group_id))
        records.append(record)

    renumbered: list[dict] = []
    for idx, group in enumerate(revised_groups, start=1):
        group = dict(group)
        group["group_id"] = f"group_{idx:04d}"
        renumbered.append(group)
    summary["added_group_count"] = len(renumbered) - len(groups_payload)
    return renumbered, summary


def _load_reference_segments(reference_path: Path) -> list[dict]:
    if not reference_path.exists():
        return []
    payload = _load_json(reference_path)
    segments = payload.get("segments", [])
    if not isinstance(segments, list):
        return []
    output: list[dict] = []
    for idx, item in enumerate(segments, start=1):
        if not isinstance(item, dict):
            continue
        text = str(item.get("ref_text", item.get("text", "")))
        if not _normalize_text_key(text):
            continue
        output.append(
            {
                "ref_id": str(item.get("segment_id", f"ref_{idx:04d}")),
                "start_ts": float(item.get("start_ts", 0.0)),
                "end_ts": float(item.get("end_ts", 0.0)),
                "text": text,
            }
        )
    return output


def _align_segments_for_diagnostic(
    prediction_segments: list[SubtitleSegment],
    reference_segments: list[dict],
) -> list[dict]:
    pred_texts = [seg.text for seg in prediction_segments]
    ref_texts = [str(item.get("text", "")) for item in reference_segments]
    pred_count = len(pred_texts)
    ref_count = len(ref_texts)
    dp = [[0.0] * (ref_count + 1) for _ in range(pred_count + 1)]
    parent: list[list[str]] = [[""] * (ref_count + 1) for _ in range(pred_count + 1)]
    for i in range(1, pred_count + 1):
        dp[i][0] = float(i)
        parent[i][0] = "delete"
    for j in range(1, ref_count + 1):
        dp[0][j] = float(j)
        parent[0][j] = "insert"

    for i in range(1, pred_count + 1):
        for j in range(1, ref_count + 1):
            sub_cost = min(1.2, _text_distance_ratio(pred_texts[i - 1], ref_texts[j - 1]))
            choices = [
                (dp[i - 1][j - 1] + sub_cost, "match"),
                (dp[i - 1][j] + 1.0, "delete"),
                (dp[i][j - 1] + 1.0, "insert"),
            ]
            best_cost, best_op = min(choices, key=lambda item: item[0])
            dp[i][j] = best_cost
            parent[i][j] = best_op

    alignments: list[dict] = []
    i = pred_count
    j = ref_count
    while i > 0 or j > 0:
        op = parent[i][j]
        if op == "match":
            pred = prediction_segments[i - 1]
            ref = reference_segments[j - 1]
            text_ratio = _text_distance_ratio(pred.text, str(ref.get("text", "")))
            alignments.append(
                {
                    "status": "matched" if text_ratio <= 0.05 else "text_mismatch",
                    "prediction": pred.to_dict(),
                    "reference": ref,
                    "text_distance_ratio": round(text_ratio, 4),
                    "start_delta_sec": round(float(pred.start_ts) - float(ref.get("start_ts", 0.0)), 4),
                    "end_delta_sec": round(float(pred.end_ts) - float(ref.get("end_ts", 0.0)), 4),
                }
            )
            i -= 1
            j -= 1
            continue
        if op == "delete" or j == 0:
            pred = prediction_segments[i - 1]
            alignments.append(
                {
                    "status": "extra_prediction",
                    "prediction": pred.to_dict(),
                    "reference": None,
                    "text_distance_ratio": None,
                }
            )
            i -= 1
            continue
        ref = reference_segments[j - 1]
        alignments.append(
            {
                "status": "missing_prediction",
                "prediction": None,
                "reference": ref,
                "text_distance_ratio": None,
            }
        )
        j -= 1

    alignments.reverse()
    return alignments


def _write_subtitle_diagnostic(
    out_dir: Path,
    episode_dir: Path,
    episode: str,
    segments: list[SubtitleSegment],
    ocr_items: list[dict],
    long_group_review_summary: dict,
    oversplit_postmerge_summary: dict,
) -> Path:
    reference_path = episode_dir / "reference_subtitles_template.json"
    reference_segments = _load_reference_segments(reference_path)
    alignments = _align_segments_for_diagnostic(segments, reference_segments) if reference_segments else []
    status_counts: dict[str, int] = {}
    for item in alignments:
        status = str(item.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1

    diagnostic_path = out_dir / "subtitles_diagnostic.json"
    payload = {
        "episode": episode,
        "reference_path": str(reference_path) if reference_path.exists() else "",
        "reference_used": bool(reference_segments),
        "prediction_segment_count": len(segments),
        "reference_segment_count": len(reference_segments),
        "ocr_item_count": len(ocr_items),
        "status_counts": status_counts,
        "long_group_review": {
            key: value
            for key, value in long_group_review_summary.items()
            if key != "records"
        },
        "oversplit_postmerge": oversplit_postmerge_summary,
        "alignments": alignments,
    }
    with diagnostic_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return diagnostic_path


def _oversplit_postmerge_with_siamese(
    groups_payload: list[dict],
    hit_by_frame_id: dict[str, FrameHit],
    cfg: AppConfig,
) -> tuple[list[dict], dict]:
    summary = {
        "enabled": bool(cfg.oversplit_postmerge.enabled),
        "candidate_count": 0,
        "routed_count": 0,
        "merged_count": 0,
        "skipped_count": 0,
        "reason": "",
        "merged_pairs": [],
        "drop_reason_counts": {
            "missing_hit": 0,
            "time_gap": 0,
            "iou": 0,
            "geom_delta": 0,
            "max_pairs": 0,
            "siamese_bypass": 0,
            "siamese_reject": 0,
        },
    }
    if not cfg.oversplit_postmerge.enabled:
        summary["reason"] = "disabled"
        return groups_payload, summary
    if len(groups_payload) <= 1:
        summary["reason"] = "not_enough_groups"
        return groups_payload, summary
    if not cfg.grouping_siamese.enabled:
        summary["reason"] = "grouping_siamese_disabled"
        return groups_payload, summary

    judge = GroupingSiameseJudge(cfg.grouping_siamese)
    merged_pairs: list[dict] = []
    idx = 0
    checked = 0
    max_pairs = max(1, int(cfg.oversplit_postmerge.max_pairs))
    while idx < len(groups_payload):
        if idx >= len(groups_payload) - 1:
            idx += 1
            continue
        cur = dict(groups_payload[idx])
        nxt = dict(groups_payload[idx + 1])
        cur_rep = str(cur.get("representative_frame", ""))
        nxt_rep = str(nxt.get("representative_frame", ""))
        left = hit_by_frame_id.get(cur_rep)
        right = hit_by_frame_id.get(nxt_rep)
        if left is None or right is None:
            summary["skipped_count"] += 1
            summary["drop_reason_counts"]["missing_hit"] += 1
            idx += 1
            continue
        dt = float(nxt.get("start_ts", 0.0)) - float(cur.get("end_ts", 0.0))
        if dt < -1e-6 or dt > cfg.oversplit_postmerge.max_time_gap_sec:
            summary["skipped_count"] += 1
            summary["drop_reason_counts"]["time_gap"] += 1
            idx += 1
            continue
        cur_bbox = dict(cur.get("representative_bbox", {}))
        nxt_bbox = dict(nxt.get("representative_bbox", {}))
        overlap_iou = _bbox_iou_from_payload(cur_bbox, nxt_bbox)
        if overlap_iou < cfg.oversplit_postmerge.min_iou:
            summary["skipped_count"] += 1
            summary["drop_reason_counts"]["iou"] += 1
            idx += 1
            continue
        cur_w = max(float(cur_bbox.get("x2", 0.0)) - float(cur_bbox.get("x1", 0.0)), 1.0)
        cur_h = max(float(cur_bbox.get("y2", 0.0)) - float(cur_bbox.get("y1", 0.0)), 1.0)
        nxt_w = max(float(nxt_bbox.get("x2", 0.0)) - float(nxt_bbox.get("x1", 0.0)), 1.0)
        nxt_h = max(float(nxt_bbox.get("y2", 0.0)) - float(nxt_bbox.get("y1", 0.0)), 1.0)
        width_delta = _ratio_delta(cur_w, nxt_w)
        height_delta = _ratio_delta(cur_h, nxt_h)
        cur_cx = (float(cur_bbox.get("x1", 0.0)) + float(cur_bbox.get("x2", 0.0))) / 2.0
        nxt_cx = (float(nxt_bbox.get("x1", 0.0)) + float(nxt_bbox.get("x2", 0.0))) / 2.0
        cur_cy = (float(cur_bbox.get("y1", 0.0)) + float(cur_bbox.get("y2", 0.0))) / 2.0
        nxt_cy = (float(nxt_bbox.get("y1", 0.0)) + float(nxt_bbox.get("y2", 0.0))) / 2.0
        center_dx = abs(cur_cx - nxt_cx) / max(cur_w, nxt_w, 1.0)
        center_dy = abs(cur_cy - nxt_cy) / max(cur_h, nxt_h, 1.0)
        if (
            width_delta > cfg.oversplit_postmerge.max_width_delta_ratio
            or height_delta > cfg.oversplit_postmerge.max_height_delta_ratio
            or center_dx > cfg.oversplit_postmerge.max_center_dx_ratio
            or center_dy > cfg.oversplit_postmerge.max_center_dy_ratio
        ):
            summary["skipped_count"] += 1
            summary["drop_reason_counts"]["geom_delta"] += 1
            idx += 1
            continue
        if checked >= max_pairs:
            summary["reason"] = "max_pairs_reached"
            summary["drop_reason_counts"]["max_pairs"] += max(0, len(groups_payload) - idx)
            break
        checked += 1
        summary["candidate_count"] += 1
        area_ratio = (
            max(left.box.area, 1.0) + max(right.box.area, 1.0)
        ) / max(float(left.frame_w * left.frame_h + right.frame_w * right.frame_h), 1.0)
        features = GroupingSiameseFeatures(
            pair_id=f"{left.frame_id}__{right.frame_id}",
            area_ratio=float(area_ratio),
            duration_sec=max(
                float(cur.get("end_ts", 0.0)) - float(cur.get("start_ts", 0.0)),
                float(nxt.get("end_ts", 0.0)) - float(nxt.get("start_ts", 0.0)),
            ),
            iou=float(overlap_iou),
            hash_distance=int(_hamming_distance(int(left.phash), int(right.phash))),
            time_gap_sec=max(0.0, dt),
            width_delta_ratio=float(width_delta),
            height_delta_ratio=float(height_delta),
            left_conf=float(left.conf),
            right_conf=float(right.conf),
            left_frame_path=str(left.frame_path),
            right_frame_path=str(right.frame_path),
            left_bbox={"x1": left.box.x1, "y1": left.box.y1, "x2": left.box.x2, "y2": left.box.y2},
            right_bbox={"x1": right.box.x1, "y1": right.box.y1, "x2": right.box.x2, "y2": right.box.y2},
        )
        decision = judge.predict(features)
        if decision.routed:
            summary["routed_count"] += 1
        if not decision.routed:
            summary["drop_reason_counts"]["siamese_bypass"] += 1
            idx += 1
            continue
        is_same = decision.pred_label == "same"
        score_ok = float(decision.score) >= float(cfg.oversplit_postmerge.min_score_same)
        if not (is_same and score_ok):
            summary["drop_reason_counts"]["siamese_reject"] += 1
            summary.setdefault("rejected_pairs", []).append(
                {
                    "left_group_id": str(cur.get("group_id", "")),
                    "right_group_id": str(nxt.get("group_id", "")),
                    "pair_id": str(features.pair_id),
                    "pred_label": str(decision.pred_label),
                    "score": round(float(decision.score), 4),
                    "score_ok": bool(score_ok),
                    "is_same": bool(is_same),
                    "min_score_same": round(float(cfg.oversplit_postmerge.min_score_same), 4),
                    "time_gap_sec": round(float(dt), 4),
                    "bbox_iou": round(float(overlap_iou), 4),
                    "width_delta_ratio": round(float(width_delta), 4),
                    "height_delta_ratio": round(float(height_delta), 4),
                    "center_dx_ratio": round(float(center_dx), 4),
                    "center_dy_ratio": round(float(center_dy), 4),
                }
            )
            idx += 1
            continue
        cur_conf = float(cur.get("mean_conf", 0.0))
        nxt_conf = float(nxt.get("mean_conf", 0.0))
        source_group = cur if cur_conf >= nxt_conf else nxt
        summary["merged_count"] += 1
        merged_pairs.append(
            {
                "left_group_id": str(cur.get("group_id", "")),
                "right_group_id": str(nxt.get("group_id", "")),
                "source_group_id": str(source_group.get("group_id", "")),
                "score": round(float(decision.score), 4),
                "time_gap_sec": round(float(dt), 4),
                "bbox_iou": round(float(overlap_iou), 4),
            }
        )
        idx += 2

    summary["merged_pairs"] = merged_pairs
    if not summary["reason"]:
        summary["reason"] = "ok"
    return groups_payload, summary


def _make_fused_crop(
    selected_frame_ids: list[str],
    frame_path_by_id: dict[str, Path],
    box_by_frame_id: dict[str, object],
    ocr_engine: OcrEngine,
    frame_cache: FrameCache,
    fusion_mode: str = "median",
    target_height: int = 64,
) -> np.ndarray | None:
    normalized_crops: list[np.ndarray] = []
    max_width = 0

    for frame_id in selected_frame_ids:
        frame_path = frame_path_by_id.get(frame_id)
        box = box_by_frame_id.get(frame_id)
        if frame_path is None or box is None:
            continue
        image = frame_cache.get(frame_path)
        if image is None:
            continue
        crop = ocr_engine.crop_subtitle_region(
            image=image,
            x1=box.x1,
            y1=box.y1,
            x2=box.x2,
            y2=box.y2,
        )
        if crop is None or crop.size == 0:
            continue
        h, w = crop.shape[:2]
        if h <= 0 or w <= 0:
            continue
        target_width = max(1, int(round(w * target_height / h)))
        resized = cv2.resize(crop, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
        normalized_crops.append(resized)
        max_width = max(max_width, target_width)

    if not normalized_crops:
        return None

    padded_crops: list[np.ndarray] = []
    for crop in normalized_crops:
        h, w = crop.shape[:2]
        if w < max_width:
            pad = np.full((h, max_width - w, 3), 255, dtype=np.uint8)
            crop = np.concatenate([crop, pad], axis=1)
        padded_crops.append(crop)

    stack = np.stack(padded_crops, axis=0).astype(np.float32)
    fused = np.median(stack, axis=0).astype(np.uint8)
    if fusion_mode == "pixel_vote" and len(padded_crops) >= 2:
        masks: list[np.ndarray] = []
        for crop in padded_crops:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            masks.append(mask > 0)
        vote_mask = np.sum(np.stack(masks, axis=0), axis=0) >= ((len(masks) + 1) // 2)
        fused = fused.copy()
        fused[vote_mask] = 255
    return fused


def _recognize_single_batch(
    batch: dict,
    fused_crop: np.ndarray | None,
    selected_frame_ids: list[str],
    fused_path: str,
    cfg: AppConfig,
) -> dict:
    rep_frame_id = str(batch["representative_frame"])
    if fused_crop is None:
        return {
            "rep_frame_id": rep_frame_id,
            "text": cfg.ocr.fallback_text,
            "score": 0.0,
            "status": "missing_fused_crop",
            "backend": cfg.ocr.backend,
            "selected_frame_ids": selected_frame_ids,
            "fused_path": fused_path,
        }

    engine = _thread_ocr_engine(cfg)
    result = engine.recognize_crop(fused_crop)
    return {
        "rep_frame_id": rep_frame_id,
        "text": result.text,
        "score": result.score,
        "status": result.status,
        "backend": result.backend,
        "selected_frame_ids": selected_frame_ids,
        "fused_path": fused_path,
    }


def _build_packed_ocr_image(
    records: list[dict],
    gap_px: int,
) -> tuple[np.ndarray | None, list[dict]]:
    crops = [item.get("fused_crop") for item in records]
    valid_crops = [crop for crop in crops if isinstance(crop, np.ndarray) and crop.size > 0]
    if len(valid_crops) != len(records) or len(valid_crops) < 2:
        return None, []

    width = max(int(crop.shape[1]) for crop in valid_crops)
    gap_px = max(0, int(gap_px))
    total_height = sum(int(crop.shape[0]) for crop in valid_crops) + gap_px * (len(valid_crops) - 1)
    packed = np.full((total_height, width, 3), 255, dtype=np.uint8)
    slots: list[dict] = []
    y = 0
    for idx, crop in enumerate(valid_crops):
        h, w = crop.shape[:2]
        packed[y : y + h, 0:w] = crop
        slots.append({"record_index": idx, "y1": y, "y2": y + h})
        y += h + gap_px
    return packed, slots


def _recognize_packed_records(
    records: list[dict],
    cfg: AppConfig,
    packed_dir: Path,
    pack_idx: int,
) -> int:
    packed_image, slots = _build_packed_ocr_image(records, cfg.ocr.pack_gap_px)
    if packed_image is None:
        return 0

    packed_path = ""
    if cfg.ocr.save_packed_images:
        packed_dir.mkdir(parents=True, exist_ok=True)
        packed_path = str(packed_dir / f"packed_ocr_{pack_idx:04d}.jpg")
        cv2.imwrite(packed_path, packed_image)

    engine = _thread_ocr_engine(cfg)
    lines = engine.recognize_crop_lines(packed_image)
    if not lines:
        return 0

    assigned: dict[int, list] = {idx: [] for idx in range(len(records))}
    for line in lines:
        center_y = (float(line.bbox[1]) + float(line.bbox[3])) / 2.0
        for slot in slots:
            if float(slot["y1"]) <= center_y < float(slot["y2"]):
                assigned[int(slot["record_index"])].append(line)
                break

    completed = 0
    for idx, line_items in assigned.items():
        if not line_items:
            continue
        text = "".join(str(item.text) for item in line_items).strip()
        if not text:
            continue
        score = sum(float(item.score) for item in line_items) / len(line_items)
        if score < float(cfg.ocr.pack_min_score):
            continue
        status = "packed_ocr"
        if packed_path:
            status = f"{status}|{Path(packed_path).name}"
        records[idx]["result"] = OcrResult(
            text=text,
            score=score,
            backend=str(line_items[0].backend),
            status=status,
        )
        completed += 1
    return completed


def run_day1_pipeline(
    cfg: AppConfig,
    episode: str,
    start_frame: int = 0,
    max_frames: int | None = None,
    reuse_groups: bool = False,
    reuse_ocr: bool = False,
) -> Path:
    total_t0 = time.perf_counter()
    episode_dir = cfg.dataset_root / episode
    if not episode_dir.exists():
        raise FileNotFoundError(f"Episode directory not found: {episode_dir}")

    frames = build_episode_index(episode_dir, cfg.default_fps)
    start_frame = max(0, int(start_frame))
    if start_frame > 0:
        frames = frames[start_frame:]
    if max_frames is not None:
        frames = frames[:max_frames]
    frame_cache = FrameCache(cfg.frame_cache_size)

    out_dir = cfg.output_root / episode
    out_dir.mkdir(parents=True, exist_ok=True)
    groups_path = out_dir / "groups.json"
    ocr_path = out_dir / "ocr.json"

    if reuse_ocr and not ocr_path.exists():
        raise FileNotFoundError(f"Cannot reuse OCR because file is missing: {ocr_path}")
    if reuse_groups and not groups_path.exists():
        raise FileNotFoundError(f"Cannot reuse groups because file is missing: {groups_path}")

    hits: list[FrameHit] = []
    warmup_boxes: list[object] = []
    dynamic_band: DynamicCenterBand | None = None
    grouping_siamese_records: list[dict] = []
    oversplit_postmerge_summary: dict = {
        "enabled": bool(cfg.oversplit_postmerge.enabled),
        "candidate_count": 0,
        "routed_count": 0,
        "merged_count": 0,
        "skipped_count": 0,
        "reason": "not_run",
        "merged_pairs": [],
    }
    detect_elapsed = 0.0
    grouping_elapsed = 0.0

    if reuse_groups:
        groups_raw = _load_json(groups_path)
        groups_payload = list(groups_raw.get("groups", []))
        segments = _groups_to_segments(groups_payload)
        frame_path_by_id = {item.frame_id: item.frame_path for item in frames}
        frame_by_id = {item.frame_id: item for item in frames}
        hits = []
        for group in groups_payload:
            rep_bbox_payload = dict(group.get("representative_bbox", {}))
            rep_box = _bbox_obj_from_payload(rep_bbox_payload)
            for frame_id in list(group.get("frame_ids", [])):
                if rep_box is None:
                    continue
                frame_item = frame_by_id.get(str(frame_id))
                if frame_item is None:
                    continue
                frame_path = frame_item.frame_path
                image = frame_cache.get(frame_path)
                if image is not None:
                    h, w = image.shape[:2]
                    frame_phash = calc_phash(image, rep_box)
                else:
                    h, w = 0, 0
                    frame_phash = 0
                hits.append(
                    FrameHit(
                        frame_id=str(frame_id),
                        frame_path=str(frame_path),
                        timestamp=float(frame_item.timestamp),
                        conf=float(rep_bbox_payload.get("conf", group.get("mean_conf", 0.0))),
                        box=rep_box,
                        phash=frame_phash,
                        frame_w=w,
                        frame_h=h,
                    )
                )
        hit_by_frame_id = {hit.frame_id: hit for hit in hits}
        groups_payload, oversplit_postmerge_summary = _oversplit_postmerge_with_siamese(
            groups_payload=groups_payload,
            hit_by_frame_id=hit_by_frame_id,
            cfg=cfg,
        )
        segments = _groups_to_segments(groups_payload)
        if int(oversplit_postmerge_summary.get("merged_count", 0)) > 0:
            with groups_path.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "episode": episode,
                        "group_count": len(groups_payload),
                        "groups": groups_payload,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        logging.info("Reuse groups enabled, loaded %s", groups_path)
    else:
        detector = YoloDetector(
            model_path=cfg.model_path,
            image_size=cfg.image_size,
            conf=cfg.confidence_threshold,
            iou=cfg.iou_threshold,
            max_det=cfg.max_det,
            device=cfg.device,
        )
        geo_filter = GeometryFilter(cfg.geometry)

        detect_t0 = time.perf_counter()
        batch_size = max(1, cfg.detect_batch_size)
        for start in tqdm(range(0, len(frames), batch_size), desc="Day1 detect"):
            batch_items = frames[start : start + batch_size]
            batch_boxes = detector.predict_batch([item.frame_path for item in batch_items])
            for item, boxes in zip(batch_items, batch_boxes):
                image = frame_cache.get(item.frame_path)
                if image is None:
                    continue
                h, w = image.shape[:2]
                boxes = geo_filter.apply(boxes, w, h, dynamic_band=dynamic_band)
                if not boxes:
                    continue
                best = max(boxes, key=lambda b: b.conf)
                if dynamic_band is None and cfg.geometry.dynamic_center_enabled:
                    warmup_boxes.append(best)
                    if len(warmup_boxes) >= cfg.geometry.dynamic_center_warmup_hits:
                        candidate_band = geo_filter.build_dynamic_center_band(warmup_boxes)
                        if candidate_band is not None:
                            dynamic_band = candidate_band
                hits.append(
                    FrameHit(
                        frame_id=item.frame_id,
                        frame_path=str(item.frame_path),
                        timestamp=item.timestamp,
                        conf=best.conf,
                        box=best,
                        phash=calc_phash(image, best),
                        frame_w=w,
                        frame_h=h,
                    )
                )
        detect_elapsed = time.perf_counter() - detect_t0

        grouping_t0 = time.perf_counter()
        grouper = SemanticGrouper(cfg.grouping, cfg.grouping_siamese)
        groups = grouper.group(hits)
        groups_payload = [g.to_dict() for g in groups]
        hit_by_frame_id = {hit.frame_id: hit for hit in hits}
        groups_payload, oversplit_postmerge_summary = _oversplit_postmerge_with_siamese(
            groups_payload=groups_payload,
            hit_by_frame_id=hit_by_frame_id,
            cfg=cfg,
        )
        grouping_siamese_records = [r.to_dict() for r in grouper.siamese_records()]
        segments = _groups_to_segments(groups_payload)
        grouping_elapsed = time.perf_counter() - grouping_t0

        with groups_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "episode": episode,
                    "group_count": len(groups_payload),
                    "groups": groups_payload,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        if grouping_siamese_records:
            grouping_siamese_path = out_dir / "grouping_siamese_scores.json"
            with grouping_siamese_path.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "episode": episode,
                        "record_count": len(grouping_siamese_records),
                        "records": grouping_siamese_records,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

    ocr_items: list[dict] = []
    ocr_elapsed = 0.0
    ocr_cache: dict[int, OcrResult] = {}
    cache_exact_hits = 0
    cache_near_hits = 0
    cache_misses = 0
    premerge_count = 0
    ocr_batches: list[dict] = []
    strict_reuse_hits = 0
    premerge_fallback_group_count = 0
    packed_ocr_calls = 0
    packed_ocr_items = 0
    ocr_engine_backend = "reused"
    ocr_engine_ready = True
    long_group_review_summary: dict = {
        "enabled": bool(cfg.ocr.long_group_review_enabled),
        "reviewed_group_count": 0,
        "split_group_count": 0,
        "added_group_count": 0,
        "records": [],
    }

    if reuse_ocr:
        ocr_raw = _load_json(ocr_path)
        ocr_items = list(ocr_raw.get("items", []))
        ocr_engine_backend = str(ocr_raw.get("backend", "reused"))
        ocr_engine_ready = bool(ocr_raw.get("paddleocr_ready", True))
        batch_ids = {str(item.get("ocr_batch_id", item.get("group_id", ""))) for item in ocr_items}
        ocr_batches = [{"batch_id": batch_id} for batch_id in sorted(batch_ids) if batch_id]
        logging.info("Reuse OCR enabled, loaded %s", ocr_path)
    else:
        frame_path_by_id = {item.frame_id: item.frame_path for item in frames}
        box_by_frame_id = {hit.frame_id: hit.box for hit in hits}
        hit_by_frame_id = {hit.frame_id: hit for hit in hits}
        rep_hash_by_group: dict[str, int] = {}
        for group in groups_payload:
            group_id = str(group["group_id"])
            rep_frame = str(group.get("representative_frame", ""))
            hit = hit_by_frame_id.get(rep_frame)
            if hit is not None:
                rep_hash_by_group[group_id] = int(hit.phash)
                continue
            rep_hash = group.get("representative_hash")
            if rep_hash is not None:
                rep_hash_by_group[group_id] = int(rep_hash)
        ocr_engine = OcrEngine(cfg.ocr)
        ocr_engine_backend = ocr_engine.backend
        ocr_engine_ready = ocr_engine.ready
        ocr_t0 = time.perf_counter()
        groups_payload, long_group_review_summary = _review_and_split_long_groups(
            groups_payload=groups_payload,
            hit_by_frame_id=hit_by_frame_id,
            frame_path_by_id=frame_path_by_id,
            box_by_frame_id=box_by_frame_id,
            ocr_engine=ocr_engine,
            frame_cache=frame_cache,
            cfg=cfg,
        )
        if int(long_group_review_summary.get("added_group_count", 0)) != 0:
            split_group_ids = {
                str(record.get("group_id", ""))
                for record in list(long_group_review_summary.get("records", []))
                if str(record.get("status", "")) == "split" and str(record.get("group_id", ""))
            }
            merged_pairs = list(oversplit_postmerge_summary.get("merged_pairs", []))
            if split_group_ids and merged_pairs:
                kept_pairs: list[dict] = []
                invalidated_pairs: list[dict] = []
                for pair in merged_pairs:
                    pair_group_ids = {
                        str(pair.get("left_group_id", "")),
                        str(pair.get("right_group_id", "")),
                        str(pair.get("source_group_id", "")),
                    }
                    if split_group_ids & pair_group_ids:
                        invalidated_pairs.append(pair)
                    else:
                        kept_pairs.append(pair)
                oversplit_postmerge_summary["merged_pairs"] = kept_pairs
                oversplit_postmerge_summary["invalidated_pair_count_by_long_group_review"] = len(invalidated_pairs)
                if invalidated_pairs:
                    oversplit_postmerge_summary["invalidated_pairs_by_long_group_review"] = invalidated_pairs
                    oversplit_postmerge_summary["share_plan_invalidated_by_long_group_review"] = True
        segments = _groups_to_segments(groups_payload)
        rep_hash_by_group = {}
        for group in groups_payload:
            group_id = str(group["group_id"])
            rep_frame = str(group.get("representative_frame", ""))
            hit = hit_by_frame_id.get(rep_frame)
            if hit is not None:
                rep_hash_by_group[group_id] = int(hit.phash)
        groups_review_path = out_dir / "groups_review.json"
        with groups_review_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "episode": episode,
                    "summary": {
                        key: value
                        for key, value in long_group_review_summary.items()
                        if key != "records"
                    },
                    "records": long_group_review_summary.get("records", []),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        if int(long_group_review_summary.get("added_group_count", 0)) != 0:
            with groups_path.open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "episode": episode,
                        "group_count": len(groups_payload),
                        "groups": groups_payload,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        fused_dir = out_dir / "fused_groups"
        if cfg.ocr.save_fused_images:
            fused_dir.mkdir(parents=True, exist_ok=True)
        packed_dir = out_dir / "packed_ocr"
        ocr_cache: dict[int, OcrResult] = {}
        ocr_batches, premerge_count = _build_ocr_batches(
            groups_payload,
            rep_hash_by_group,
            cfg,
            oversplit_postmerge_summary=oversplit_postmerge_summary,
        )
        batch_records: list[dict] = []
        for batch in ocr_batches:
            selected_frame_ids = _select_best_group_frame_ids(
                frame_ids=list(batch["frame_ids"]),
                frame_path_by_id=frame_path_by_id,
                box_by_frame_id=box_by_frame_id,
                ocr_engine=ocr_engine,
                frame_cache=frame_cache,
                max_samples=2,
            )
            fused_crop = _make_fused_crop(
                selected_frame_ids=selected_frame_ids,
                frame_path_by_id=frame_path_by_id,
                box_by_frame_id=box_by_frame_id,
                ocr_engine=ocr_engine,
                frame_cache=frame_cache,
                fusion_mode=cfg.ocr.fusion_mode,
            )
            fused_path = ""
            fused_signature = None
            if fused_crop is not None:
                if cfg.ocr.save_fused_images:
                    fused_path = str(fused_dir / f"{batch['batch_id']}.jpg")
                    cv2.imwrite(fused_path, fused_crop)
                fused_signature = _calc_crop_hash(fused_crop)
                cached_result, cache_mode = _lookup_cached_ocr(ocr_cache, fused_signature)
                if cached_result is not None:
                    cached_result.status = f"cache_{cache_mode}|{cached_result.status}"
                    if cache_mode == "exact":
                        cache_exact_hits += 1
                    else:
                        cache_near_hits += 1
                    batch_records.append(
                        {
                            "batch": batch,
                            "selected_frame_ids": selected_frame_ids,
                            "fused_path": fused_path,
                            "fused_crop": fused_crop,
                            "fused_signature": fused_signature,
                            "result": cached_result,
                        }
                    )
                    continue
                cache_misses += 1

            batch_records.append(
                {
                    "batch": batch,
                    "selected_frame_ids": selected_frame_ids,
                    "fused_path": fused_path,
                    "fused_crop": fused_crop,
                    "fused_signature": fused_signature,
                    "result": None,
                }
            )

        pending_records = [item for item in batch_records if item["result"] is None]
        if cfg.ocr.pack_enabled and cfg.ocr.backend == "rapidocr":
            pack_size = max(2, int(cfg.ocr.pack_max_items))
            pack_idx = 1
            for start in range(0, len(pending_records), pack_size):
                chunk = pending_records[start : start + pack_size]
                if len(chunk) < 2:
                    continue
                completed = _recognize_packed_records(
                    records=chunk,
                    cfg=cfg,
                    packed_dir=packed_dir,
                    pack_idx=pack_idx,
                )
                pack_idx += 1
                if completed > 0:
                    packed_ocr_calls += 1
                    packed_ocr_items += completed
                    for item in chunk:
                        result = item.get("result")
                        fused_signature = item.get("fused_signature")
                        if result is not None and fused_signature is not None and result.text:
                            ocr_cache[fused_signature] = replace(result)
            pending_records = [item for item in batch_records if item["result"] is None]
        if pending_records:
            workers = max(1, int(cfg.ocr.workers))
            if workers > 1 and cfg.ocr.backend == "rapidocr":
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    results = list(
                        executor.map(
                            lambda item: _recognize_single_batch(
                                batch=item["batch"],
                                fused_crop=item["fused_crop"],
                                selected_frame_ids=item["selected_frame_ids"],
                                fused_path=item["fused_path"],
                                cfg=cfg,
                            ),
                            pending_records,
                        )
                    )
                for item, result_payload in zip(pending_records, results):
                    result = OcrResult(
                        text=str(result_payload["text"]),
                        score=float(result_payload["score"]),
                        backend=str(result_payload["backend"]),
                        status=str(result_payload["status"]),
                    )
                    fused_signature = item["fused_signature"]
                    if fused_signature is not None and result.text:
                        ocr_cache[fused_signature] = replace(result)
                    item["result"] = result
            else:
                prev_completed: dict | None = None
                for item in batch_records:
                    if item["result"] is not None:
                        prev_completed = item
                        continue
                    if (
                        prev_completed is not None
                        and _should_reuse_previous_result(
                            prev_batch=prev_completed["batch"],
                            cur_batch=item["batch"],
                            prev_signature=prev_completed["fused_signature"],
                            cur_signature=item["fused_signature"],
                            prev_result=prev_completed["result"],
                        )
                    ):
                        reused_result = replace(prev_completed["result"])
                        reused_result.status = f"strict_reuse|{reused_result.status}"
                        item["result"] = reused_result
                        strict_reuse_hits += 1
                        prev_completed = item
                        continue

                    result_payload = _recognize_single_batch(
                        batch=item["batch"],
                        fused_crop=item["fused_crop"],
                        selected_frame_ids=item["selected_frame_ids"],
                        fused_path=item["fused_path"],
                        cfg=cfg,
                    )
                    result = OcrResult(
                        text=str(result_payload["text"]),
                        score=float(result_payload["score"]),
                        backend=str(result_payload["backend"]),
                        status=str(result_payload["status"]),
                    )
                    fused_signature = item["fused_signature"]
                    if fused_signature is not None and result.text:
                        ocr_cache[fused_signature] = replace(result)
                    item["result"] = result
                    prev_completed = item

        group_payload_by_id = {str(group["group_id"]): group for group in groups_payload}
        batch_records.sort(key=lambda item: str(item["batch"]["batch_id"]))
        for prepared in batch_records:
            batch = prepared["batch"]
            result = prepared["result"]
            rep_frame_id = str(batch["representative_frame"])
            shared_result_allowed = True
            if len(batch["group_ids"]) > 1:
                if cfg.ocr.premerge_shared_require_non_empty and not str(result.text).strip():
                    shared_result_allowed = False
                if float(result.score) < float(cfg.ocr.premerge_shared_min_score):
                    shared_result_allowed = False

            if len(batch["group_ids"]) > 1 and not shared_result_allowed:
                for group_id in batch["group_ids"]:
                    group_payload = group_payload_by_id.get(str(group_id))
                    if group_payload is None:
                        continue
                    selected_frame_ids = _select_best_group_frame_ids(
                        frame_ids=list(group_payload.get("frame_ids", [])),
                        frame_path_by_id=frame_path_by_id,
                        box_by_frame_id=box_by_frame_id,
                        ocr_engine=ocr_engine,
                        frame_cache=frame_cache,
                        max_samples=2,
                    )
                    fused_crop = _make_fused_crop(
                        selected_frame_ids=selected_frame_ids,
                        frame_path_by_id=frame_path_by_id,
                        box_by_frame_id=box_by_frame_id,
                        ocr_engine=ocr_engine,
                        frame_cache=frame_cache,
                        fusion_mode=cfg.ocr.fusion_mode,
                    )
                    fallback_path = ""
                    if fused_crop is not None and cfg.ocr.save_fused_images:
                        fallback_path = str(fused_dir / f"{batch['batch_id']}_{group_id}.jpg")
                        cv2.imwrite(fallback_path, fused_crop)
                    fallback_payload = _recognize_single_batch(
                        batch={
                            "representative_frame": str(group_payload.get("representative_frame", rep_frame_id)),
                        },
                        fused_crop=fused_crop,
                        selected_frame_ids=selected_frame_ids,
                        fused_path=fallback_path,
                        cfg=cfg,
                    )
                    ocr_items.append(
                        {
                            "group_id": group_id,
                            "ocr_batch_id": batch["batch_id"],
                            "representative_frame": str(group_payload.get("representative_frame", rep_frame_id)),
                            "bbox": dict(group_payload.get("representative_bbox", {})),
                            "selected_frame_ids": selected_frame_ids,
                            "fused_image": fallback_path,
                            "text": str(fallback_payload["text"]),
                            "score": round(float(fallback_payload["score"]), 4),
                            "backend": str(fallback_payload["backend"]),
                            "status": f"premerge_fallback|{fallback_payload['status']}",
                        }
                    )
                    premerge_fallback_group_count += 1
                continue

            for group_id in batch["group_ids"]:
                ocr_items.append(
                    {
                        "group_id": group_id,
                        "ocr_batch_id": batch["batch_id"],
                        "representative_frame": rep_frame_id,
                        "bbox": batch.get("representative_bbox", {}),
                        "selected_frame_ids": prepared["selected_frame_ids"],
                        "fused_image": prepared["fused_path"],
                        "text": result.text,
                        "score": round(result.score, 4),
                        "backend": result.backend,
                        "status": result.status,
                    }
                )
        ocr_elapsed = time.perf_counter() - ocr_t0

        with ocr_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "episode": episode,
                    "backend": ocr_engine.backend,
                    "paddleocr_ready": ocr_engine.ready,
                    "item_count": len(ocr_items),
                    "items": ocr_items,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    out_path = out_dir / "subtitles.json"
    ocr_text_by_group = {item["group_id"]: item["text"] for item in ocr_items}
    ocr_score_by_group = {item["group_id"]: float(item["score"]) for item in ocr_items}
    for idx, seg in enumerate(segments, start=1):
        group_id = f"group_{idx:04d}"
        seg.text = ocr_text_by_group.get(group_id, cfg.ocr.fallback_text)
        ocr_score = ocr_score_by_group.get(group_id, 0.0)
        if ocr_score > 0:
            seg.conf = ocr_score
    clean_segments = _suppress_boundary_segments(
        [SubtitleSegment(**s.to_dict()) for s in segments],
        groups_payload,
        min_iou=0.94,
        min_conf_gain=0.02,
        min_best_conf=0.92,
        max_short_len=4,
        allow_best_leading=True,
        text_matcher=_chinese_near_duplicate_text,
    )
    clean_segments = _merge_text_segments(clean_segments)
    clean_segments = _merge_clean_semantic_segments(clean_segments, cfg.clean_merge)
    grouping_semantic_summary = _build_grouping_semantic_score_summary(
        grouping_siamese_records,
        clean_segments,
    )

    segments = _suppress_boundary_segments(segments, groups_payload)
    segments = _merge_text_segments(segments)

    payload = {
        "episode": episode,
        "model_path": str(cfg.model_path),
        "segment_count": len(segments),
        "segments": [s.to_dict() for s in segments],
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    diagnostic_path = _write_subtitle_diagnostic(
        out_dir=out_dir,
        episode_dir=episode_dir,
        episode=episode,
        segments=segments,
        ocr_items=ocr_items,
        long_group_review_summary=long_group_review_summary,
        oversplit_postmerge_summary=oversplit_postmerge_summary,
    )

    segment_candidates_out_path = out_dir / "segment_merge_candidates.json"
    segment_candidates_payload = build_segment_merge_candidates(
        segments=[SubtitleSegment(**s.to_dict()) for s in segments]
    )
    with segment_candidates_out_path.open("w", encoding="utf-8") as f:
        json.dump(segment_candidates_payload, f, ensure_ascii=False, indent=2)

    clean_out_path = out_dir / "subtitles_clean.json"
    clean_segment_payload = [s.to_dict() for s in clean_segments]
    for item in clean_segment_payload:
        segment_id = str(item.get("segment_id", ""))
        score_hint = grouping_semantic_summary["segment_scores"].get(segment_id)
        if score_hint is not None:
            item["grouping_semantic_score"] = score_hint
    clean_payload = {
        "episode": episode,
        "model_path": str(cfg.model_path),
        "segment_count": len(clean_segments),
        "grouping_semantic_pair_scores": grouping_semantic_summary["pair_scores"],
        "segments": clean_segment_payload,
    }
    with clean_out_path.open("w", encoding="utf-8") as f:
        json.dump(clean_payload, f, ensure_ascii=False, indent=2)

    kb_out_path = out_dir / "subtitles_kb.json"
    kb_payload = build_kb_payload(
        episode=episode,
        segments=[SubtitleSegment(**s.to_dict()) for s in clean_segments],
    )
    for entry in kb_payload.get("entries", []):
        source_ids = [str(item) for item in entry.get("source_segment_ids", [])]
        segment_hints = [
            grouping_semantic_summary["segment_scores"][segment_id]
            for segment_id in source_ids
            if segment_id in grouping_semantic_summary["segment_scores"]
        ]
        if segment_hints:
            score_count = sum(int(item["score_count"]) for item in segment_hints)
            same_vote_count = sum(int(item["same_vote_count"]) for item in segment_hints)
            different_vote_count = sum(int(item["different_vote_count"]) for item in segment_hints)
            score_max = max(float(item["score_max"]) for item in segment_hints)
            score_mean = sum(float(item["score_mean"]) for item in segment_hints) / len(segment_hints)
            entry["grouping_semantic_score"] = {
                "score_count": score_count,
                "score_mean": round(score_mean, 4),
                "score_max": round(score_max, 4),
                "same_vote_count": same_vote_count,
                "different_vote_count": different_vote_count,
            }
    kb_payload["grouping_semantic_pair_scores"] = grouping_semantic_summary["pair_scores"]
    with kb_out_path.open("w", encoding="utf-8") as f:
        json.dump(kb_payload, f, ensure_ascii=False, indent=2)

    kb_candidates_out_path = out_dir / "kb_merge_candidates.json"
    kb_candidates_payload = build_kb_merge_candidates(
        entries=[_kb_entry_from_payload(entry) for entry in kb_payload["entries"]]
    )
    with kb_candidates_out_path.open("w", encoding="utf-8") as f:
        json.dump(kb_candidates_payload, f, ensure_ascii=False, indent=2)

    kb_passages_out_path = out_dir / "kb_passages.json"
    kb_passages_payload = build_kb_passage_payload(
        episode=episode,
        entries=[_kb_entry_from_payload(entry) for entry in kb_payload["entries"]],
        max_time_gap_sec=cfg.kb_passage.max_time_gap_sec,
        immediate_merge_gap_sec=cfg.kb_passage.immediate_merge_gap_sec,
        min_topic_overlap=cfg.kb_passage.min_topic_overlap,
        short_text_time_gap_sec=cfg.kb_passage.short_text_time_gap_sec,
        short_text_len=cfg.kb_passage.short_text_len,
    )
    with kb_passages_out_path.open("w", encoding="utf-8") as f:
        json.dump(kb_passages_payload, f, ensure_ascii=False, indent=2)

    kb_topic_blocks_out_path = out_dir / "kb_topic_blocks.json"
    kb_topic_blocks_payload = build_kb_topic_block_payload(
        episode=episode,
        passages=[KbPassageEntry(**item) for item in kb_passages_payload["passages"]],
        backend=cfg.kb_topic_block.backend,
        max_time_gap_sec=cfg.kb_topic_block.max_time_gap_sec,
        min_topic_overlap=cfg.kb_topic_block.min_topic_overlap,
        min_embedding_similarity=cfg.kb_topic_block.min_embedding_similarity,
        max_passage_duration_sec=cfg.kb_topic_block.max_passage_duration_sec,
        min_conf=cfg.kb_topic_block.min_conf,
        narrative_bridge_gap_sec=cfg.kb_topic_block.narrative_bridge_gap_sec,
        narrative_min_text_len=cfg.kb_topic_block.narrative_min_text_len,
    )
    with kb_topic_blocks_out_path.open("w", encoding="utf-8") as f:
        json.dump(kb_topic_blocks_payload, f, ensure_ascii=False, indent=2)

    total_elapsed = time.perf_counter() - total_t0
    perf_path = out_dir / "perf.json"
    perf_payload = {
        "episode": episode,
        "frame_count": len(frames),
        "hit_frame_count": len(hits),
        "group_count": len(groups_payload),
        "ocr_item_count": len(ocr_items),
        "durations_sec": {
            "detect": round(detect_elapsed, 4),
            "grouping": round(grouping_elapsed, 4),
            "ocr": round(ocr_elapsed, 4),
            "total": round(total_elapsed, 4),
        },
        "throughput": {
            "frames_per_sec": round(len(frames) / total_elapsed, 4) if total_elapsed > 0 else 0.0,
            "ocr_groups_per_sec": round(len(ocr_items) / ocr_elapsed, 4) if ocr_elapsed > 0 else 0.0,
        },
        "ocr_backend_summary": {
            "primary_backend": ocr_engine_backend,
            "non_empty_text_items": sum(1 for item in ocr_items if str(item["text"]).strip()),
            "backend_counts": {
                backend: sum(1 for item in ocr_items if item["backend"] == backend)
                for backend in sorted({str(item["backend"]) for item in ocr_items})
            },
            "cache_stats": {
                "cache_size": len(ocr_cache),
                "exact_hits": cache_exact_hits,
                "near_hits": cache_near_hits,
                "misses": cache_misses,
                "hit_rate": round(
                    (cache_exact_hits + cache_near_hits) / len(ocr_items),
                    4,
                )
                if ocr_items
                else 0.0,
            },
            "premerge_stats": {
                "batch_count": len(ocr_batches),
                "merged_group_count": premerge_count,
                "saved_ocr_calls": len(groups_payload) - len(ocr_batches),
                "fallback_group_count": premerge_fallback_group_count,
            },
            "strict_reuse_stats": {
                "saved_ocr_calls": strict_reuse_hits,
                "hit_rate": round(strict_reuse_hits / len(ocr_batches), 4) if ocr_batches else 0.0,
            },
            "packed_ocr_stats": {
                "enabled": bool(cfg.ocr.pack_enabled),
                "pack_max_items": int(cfg.ocr.pack_max_items),
                "ocr_calls": packed_ocr_calls,
                "recognized_items": packed_ocr_items,
                "saved_ocr_calls": max(0, packed_ocr_items - packed_ocr_calls),
                "fallback_items": max(0, len(ocr_batches) - packed_ocr_items),
            },
            "long_group_review": {
                key: value
                for key, value in long_group_review_summary.items()
                if key != "records"
            },
            "oversplit_postmerge": oversplit_postmerge_summary,
        },
        "stage_reuse": {
            "reuse_groups": reuse_groups,
            "reuse_ocr": reuse_ocr,
            "groups_path": str(groups_path),
            "ocr_path": str(ocr_path),
        },
        "dynamic_center_band": {
            "enabled": cfg.geometry.dynamic_center_enabled,
            "activated": dynamic_band is not None,
            "warmup_hits": len(warmup_boxes),
            "sample_count": int(dynamic_band.sample_count) if dynamic_band is not None else 0,
            "center_x": round(dynamic_band.center_x, 2) if dynamic_band is not None else None,
            "center_y": round(dynamic_band.center_y, 2) if dynamic_band is not None else None,
            "half_width": round(dynamic_band.half_width, 2) if dynamic_band is not None else None,
            "half_height": round(dynamic_band.half_height, 2) if dynamic_band is not None else None,
        },
    }
    with perf_path.open("w", encoding="utf-8") as f:
        json.dump(perf_payload, f, ensure_ascii=False, indent=2)

    logging.info("Day1 output saved: %s", out_path)
    logging.info("Diagnostic output saved: %s", diagnostic_path)
    logging.info("OCR output saved: %s", ocr_path)
    logging.info("Performance output saved: %s", perf_path)
    return out_path
