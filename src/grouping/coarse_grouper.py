from __future__ import annotations

from dataclasses import dataclass

from src.core.config import GroupingConfig
from src.grouping.semantic_grouper import FrameHit, _geom_match, iou


@dataclass
class CoarseSubtitleGroup:
    coarse_group_id: str
    start_ts: float
    end_ts: float
    mean_conf: float
    frame_ids: list[str]
    representative_frame: str
    representative_bbox: dict[str, float]
    frame_items: list[dict]

    def to_dict(self) -> dict:
        return {
            "coarse_group_id": self.coarse_group_id,
            "start_ts": round(self.start_ts, 4),
            "end_ts": round(self.end_ts, 4),
            "mean_conf": round(self.mean_conf, 4),
            "frame_ids": self.frame_ids,
            "representative_frame": self.representative_frame,
            "representative_bbox": self.representative_bbox,
            "frame_items": self.frame_items,
        }


class CoarseGrouper:
    """
    Conservative grouping before hash-based fine splitting.

    This stage intentionally ignores pHash/dHash and groups only by:
    - time continuity
    - IoU
    - geometry deltas
    """

    def __init__(self, cfg: GroupingConfig, coarse_min_iou: float = 0.5) -> None:
        self._cfg = cfg
        self._coarse_min_iou = max(coarse_min_iou, cfg.min_iou)

    def _hit_matches_group(self, hit: FrameHit, group: list[FrameHit]) -> bool:
        recent = group[-5:]
        for ref in recent:
            overlap = iou(hit.box, ref.box)
            geom_ok = _geom_match(hit.box, ref.box, self._cfg)
            if overlap >= self._coarse_min_iou and geom_ok:
                return True
        return False

    def group(self, hits: list[FrameHit]) -> list[CoarseSubtitleGroup]:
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

            if self._hit_matches_group(hit, cur_group):
                cur_group.append(hit)
            else:
                groups.append([hit])

        output: list[CoarseSubtitleGroup] = []
        for idx, g in enumerate(groups, start=1):
            rep = max(g, key=lambda x: x.conf)
            output.append(
                CoarseSubtitleGroup(
                    coarse_group_id=f"coarse_{idx:04d}",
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
                    frame_items=[
                        {
                            "frame_id": hit.frame_id,
                            "frame_path": hit.frame_path,
                            "timestamp": round(hit.timestamp, 4),
                            "conf": round(hit.conf, 4),
                            "bbox": {
                                "x1": round(hit.box.x1, 2),
                                "y1": round(hit.box.y1, 2),
                                "x2": round(hit.box.x2, 2),
                                "y2": round(hit.box.y2, 2),
                                "conf": round(hit.box.conf, 4),
                                "cls_id": int(hit.box.cls_id),
                            },
                        }
                        for hit in g
                    ],
                )
            )
        return output
