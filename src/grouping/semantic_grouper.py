from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.core.config import GroupingConfig, GroupingSiameseConfig
from src.grouping.siamese_gate import GroupingSiameseFeatures, GroupingSiameseJudge
from src.schemas.types import BBox


@dataclass
class FrameHit:
    frame_id: str
    frame_path: str
    timestamp: float
    conf: float
    box: BBox
    phash: int
    frame_w: int = 0
    frame_h: int = 0


@dataclass
class SubtitleGroup:
    group_id: str
    start_ts: float
    end_ts: float
    mean_conf: float
    frame_ids: list[str]
    representative_frame: str
    representative_bbox: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "group_id": self.group_id,
            "start_ts": round(self.start_ts, 4),
            "end_ts": round(self.end_ts, 4),
            "mean_conf": round(self.mean_conf, 4),
            "frame_ids": self.frame_ids,
            "representative_frame": self.representative_frame,
            "representative_bbox": self.representative_bbox,
        }


@dataclass
class GroupingSiameseScoreRecord:
    pair_id: str
    backend: str
    routed: bool
    score: float
    pred_label: str
    apply_decision: bool
    area_ratio: float
    duration_sec: float
    iou: float
    hash_distance: int
    time_gap_sec: float
    left_frame_id: str
    right_frame_id: str
    left_frame_path: str
    right_frame_path: str
    left_bbox: dict[str, float]
    right_bbox: dict[str, float]
    original_rule_decision: str
    final_decision: str
    reason: str
    decision_changed: bool
    left_group_id: str
    right_group_id: str
    left_text: str
    right_text: str

    def to_dict(self) -> dict:
        return {
            "pair_id": self.pair_id,
            "backend": self.backend,
            "routed": self.routed,
            "score": round(self.score, 4),
            "pred_label": self.pred_label,
            "apply_decision": self.apply_decision,
            "area_ratio": round(self.area_ratio, 6),
            "duration_sec": round(self.duration_sec, 4),
            "iou": round(self.iou, 4),
            "hash_distance": int(self.hash_distance),
            "time_gap_sec": round(self.time_gap_sec, 4),
            "left_frame_id": self.left_frame_id,
            "right_frame_id": self.right_frame_id,
            "left_frame_path": self.left_frame_path,
            "right_frame_path": self.right_frame_path,
            "left_bbox": self.left_bbox,
            "right_bbox": self.right_bbox,
            "original_rule_decision": self.original_rule_decision,
            "final_decision": self.final_decision,
            "reason": self.reason,
            "decision_changed": self.decision_changed,
            "left_group_id": self.left_group_id,
            "right_group_id": self.right_group_id,
            "left_text": self.left_text,
            "right_text": self.right_text,
        }


def _crop_box(image: np.ndarray, box: BBox) -> np.ndarray | None:
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, int(box.x1)))
    y1 = max(0, min(h - 1, int(box.y1)))
    x2 = max(0, min(w, int(box.x2)))
    y2 = max(0, min(h, int(box.y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def calc_phash(image: np.ndarray, box: BBox) -> int:
    crop = _crop_box(image, box)
    if crop is None or crop.size == 0:
        return 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # dHash is more stable for near-duplicate subtitle crops across frames.
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.astype(np.uint8).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return int(value)


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def iou(a: BBox, b: BBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    union = a.area + b.area - inter
    if union <= 0:
        return 0.0
    return inter / union


def _ratio_delta(a: float, b: float) -> float:
    base = max(abs(a), abs(b), 1e-6)
    return abs(a - b) / base


def _center_delta_ratio(a: BBox, b: BBox) -> tuple[float, float]:
    base_w = max(a.width, b.width, 1e-6)
    base_h = max(a.height, b.height, 1e-6)
    dx = abs(((a.x1 + a.x2) / 2.0) - ((b.x1 + b.x2) / 2.0)) / base_w
    dy = abs(a.center_y - b.center_y) / base_h
    return dx, dy


def _geom_match(a: BBox, b: BBox, cfg: GroupingConfig) -> bool:
    area_delta = _ratio_delta(a.area, b.area)
    width_delta = _ratio_delta(a.width, b.width)
    height_delta = _ratio_delta(a.height, b.height)
    center_dx, center_dy = _center_delta_ratio(a, b)
    return (
        area_delta <= cfg.max_area_delta_ratio
        and width_delta <= cfg.max_width_delta_ratio
        and height_delta <= cfg.max_height_delta_ratio
        and center_dx <= cfg.max_center_dx_ratio
        and center_dy <= cfg.max_center_dy_ratio
    )


class SemanticGrouper:
    def __init__(self, cfg: GroupingConfig, siamese_cfg: GroupingSiameseConfig | None = None) -> None:
        self._cfg = cfg
        self._siamese_cfg = siamese_cfg
        self._siamese_judge = GroupingSiameseJudge(siamese_cfg) if siamese_cfg is not None else None
        self._siamese_records: list[GroupingSiameseScoreRecord] = []

    def _group_duration(self, group: list[FrameHit]) -> float:
        if not group:
            return 0.0
        return float(group[-1].timestamp) - float(group[0].timestamp)

    def _area_ratio(self, hit: FrameHit) -> float:
        frame_area = max(float(hit.frame_w * hit.frame_h), 1.0)
        return hit.box.area / frame_area

    def _siamese_features(self, hit: FrameHit, ref: FrameHit, group: list[FrameHit], hd: int, overlap: float) -> GroupingSiameseFeatures:
        return GroupingSiameseFeatures(
            pair_id=f"{ref.frame_id}__{hit.frame_id}",
            area_ratio=(self._area_ratio(hit) + self._area_ratio(ref)) / 2.0,
            duration_sec=max(self._group_duration(group), abs(hit.timestamp - ref.timestamp)),
            iou=overlap,
            hash_distance=hd,
            time_gap_sec=abs(hit.timestamp - ref.timestamp),
            width_delta_ratio=_ratio_delta(hit.box.width, ref.box.width),
            height_delta_ratio=_ratio_delta(hit.box.height, ref.box.height),
            left_conf=ref.conf,
            right_conf=hit.conf,
            left_frame_path=ref.frame_path,
            right_frame_path=hit.frame_path,
            left_bbox={
                "x1": ref.box.x1,
                "y1": ref.box.y1,
                "x2": ref.box.x2,
                "y2": ref.box.y2,
            },
            right_bbox={
                "x1": hit.box.x1,
                "y1": hit.box.y1,
                "x2": hit.box.x2,
                "y2": hit.box.y2,
            },
        )

    def siamese_records(self) -> list[GroupingSiameseScoreRecord]:
        return list(self._siamese_records)

    def _hit_matches_group(self, hit: FrameHit, group: list[FrameHit], group_id: str = "") -> bool:
        recent = group[-5:]
        for ref in recent:
            hd = hamming_distance(hit.phash, ref.phash)
            overlap = iou(hit.box, ref.box)
            geom_ok = _geom_match(hit.box, ref.box, self._cfg)
            if (
                hd <= self._cfg.max_hash_distance
                and overlap >= self._cfg.min_iou
                and geom_ok
            ):
                return True
            if (
                geom_ok
                and overlap >= self._cfg.min_iou
                and self._siamese_judge is not None
                and self._siamese_cfg is not None
            ):
                features = self._siamese_features(hit, ref, group, hd, overlap)
                decision = self._siamese_judge.predict(features)
                relaxed_rule_match = (
                    hd <= self._cfg.relaxed_hash_distance
                    and overlap >= self._cfg.min_iou
                    and geom_ok
                )
                original_rule_decision = "same" if relaxed_rule_match else "different"
                final_decision = original_rule_decision
                reason = "rule_only"
                decision_changed = False
                can_apply_fine_only = (
                    decision.routed
                    and self._siamese_cfg.apply_decision
                    and self._siamese_cfg.decision_scope == "fine_grouping_only"
                )
                if can_apply_fine_only:
                    if decision.score >= self._siamese_cfg.apply_same_threshold and decision.pred_label == "same":
                        final_decision = "same"
                        reason = "siamese_high_conf_same"
                        decision_changed = original_rule_decision != final_decision
                    elif decision.score <= self._siamese_cfg.apply_different_threshold and decision.pred_label == "different":
                        final_decision = "different"
                        reason = "siamese_high_conf_different"
                        decision_changed = original_rule_decision != final_decision
                    else:
                        final_decision = original_rule_decision
                        reason = "siamese_mid_conf_keep_rule"
                elif decision.routed and self._siamese_cfg.apply_decision:
                    final_decision = decision.pred_label
                    reason = "siamese_apply_legacy"
                    decision_changed = original_rule_decision != final_decision
                if decision.routed:
                    self._siamese_records.append(
                        GroupingSiameseScoreRecord(
                            pair_id=decision.pair_id,
                            backend=decision.backend,
                            routed=decision.routed,
                            score=decision.score,
                            pred_label=decision.pred_label,
                            apply_decision=decision.apply_decision,
                            area_ratio=features.area_ratio,
                            duration_sec=features.duration_sec,
                            iou=features.iou,
                            hash_distance=features.hash_distance,
                            time_gap_sec=features.time_gap_sec,
                            left_frame_id=ref.frame_id,
                            right_frame_id=hit.frame_id,
                            left_frame_path=features.left_frame_path,
                            right_frame_path=features.right_frame_path,
                            left_bbox={
                                "x1": float(ref.box.x1),
                                "y1": float(ref.box.y1),
                                "x2": float(ref.box.x2),
                                "y2": float(ref.box.y2),
                            },
                            right_bbox={
                                "x1": float(hit.box.x1),
                                "y1": float(hit.box.y1),
                                "x2": float(hit.box.x2),
                                "y2": float(hit.box.y2),
                            },
                            original_rule_decision=original_rule_decision,
                            final_decision=final_decision,
                            reason=reason,
                            decision_changed=decision_changed,
                            left_group_id=group_id,
                            right_group_id=f"pending_{hit.frame_id}",
                            left_text="",
                            right_text="",
                        )
                    )
                if decision.routed and self._siamese_cfg.apply_decision:
                    return final_decision == "same"
            if (
                hd <= self._cfg.relaxed_hash_distance
                and overlap >= self._cfg.min_iou
                and geom_ok
            ):
                return True
        return False

    def _short_group_neighbor_match(self, short_group: list[FrameHit], neighbor_group: list[FrameHit]) -> bool:
        if not short_group or not neighbor_group:
            return False
        probe_hit = short_group[0]
        return self._hit_matches_group(probe_hit, neighbor_group)

    def _merge_short_groups(self, groups: list[list[FrameHit]]) -> list[list[FrameHit]]:
        if len(groups) <= 2:
            return groups

        merged = [list(group) for group in groups]
        changed = True
        while changed:
            changed = False
            idx = 1
            while idx < len(merged) - 1:
                cur_group = merged[idx]
                if len(cur_group) > 2:
                    idx += 1
                    continue

                first_hit = cur_group[0]
                prev_group = merged[idx - 1]
                next_group = merged[idx + 1]

                prev_gap = first_hit.timestamp - prev_group[-1].timestamp
                next_gap = next_group[0].timestamp - cur_group[-1].timestamp
                prev_match = prev_gap <= self._cfg.max_time_gap_sec and self._short_group_neighbor_match(cur_group, prev_group)
                next_match = next_gap <= self._cfg.max_time_gap_sec and self._hit_matches_group(next_group[0], cur_group)

                if prev_match and (not next_match or prev_gap <= next_gap):
                    prev_group.extend(cur_group)
                    merged.pop(idx)
                    changed = True
                    continue

                if next_match:
                    next_group[:0] = cur_group
                    merged.pop(idx)
                    changed = True
                    continue

                idx += 1

        return merged

    def group(self, hits: list[FrameHit]) -> list[SubtitleGroup]:
        if not hits:
            return []

        groups: list[list[FrameHit]] = [[hits[0]]]

        for hit in hits[1:]:
            cur_group = groups[-1]
            prev_hit = cur_group[-1]
            dt = hit.timestamp - prev_hit.timestamp
            if dt > self._cfg.max_time_gap_sec:
                groups.append([hit])
                continue

            is_match = self._hit_matches_group(hit, cur_group, group_id=f"group_{len(groups):04d}")

            if is_match:
                cur_group.append(hit)
            else:
                groups.append([hit])

        groups = self._merge_short_groups(groups)

        output: list[SubtitleGroup] = []
        for idx, g in enumerate(groups, start=1):
            rep = max(g, key=lambda x: x.conf)
            output.append(
                SubtitleGroup(
                    group_id=f"group_{idx:04d}",
                    start_ts=g[0].timestamp,
                    end_ts=g[-1].timestamp,
                    mean_conf=sum(x.conf for x in g) / len(g),
                    frame_ids=[x.frame_id for x in g],
                    representative_frame=rep.frame_id,
                    representative_bbox={
                        "x1": round(rep.box.x1, 2),
                        "y1": round(rep.box.y1, 2),
                        "x2": round(rep.box.x2, 2),
                        "y2": round(rep.box.y2, 2),
                        "conf": round(rep.box.conf, 4),
                        "cls_id": int(rep.box.cls_id),
                    },
                )
            )
        return output
