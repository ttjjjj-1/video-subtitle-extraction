from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_id: int = 0

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0


@dataclass
class SubtitleSegment:
    segment_id: str
    start_ts: float
    end_ts: float
    text: str
    conf: float
    frame_ids: list[str]

    def to_dict(self) -> dict:
        return {
            "segment_id": self.segment_id,
            "start_ts": round(self.start_ts, 4),
            "end_ts": round(self.end_ts, 4),
            "text": self.text,
            "conf": round(self.conf, 4),
            "frame_ids": self.frame_ids,
        }


@dataclass
class KbSubtitleEntry:
    kb_id: str
    source_segment_ids: list[str]
    start_ts: float
    end_ts: float
    text: str
    normalized_text: str
    merge_key: str
    conf: float
    duration_sec: float
    frame_count: int


@dataclass
class KbPassageEntry:
    passage_id: str
    source_kb_ids: list[str]
    start_ts: float
    end_ts: float
    text: str
    normalized_text: str
    entry_count: int
    avg_conf: float
    duration_sec: float


@dataclass
class KbTopicBlockEntry:
    topic_id: str
    source_passage_ids: list[str]
    start_ts: float
    end_ts: float
    text: str
    normalized_text: str
    passage_count: int
    avg_conf: float
    duration_sec: float
