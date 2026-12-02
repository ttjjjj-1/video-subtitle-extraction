from __future__ import annotations

import re
from dataclasses import asdict

from src.schemas.types import KbPassageEntry, KbSubtitleEntry


def _normalize_text(text: str) -> str:
    return "".join(str(text).strip().split())


def _char_bigrams(text: str) -> set[str]:
    text = _normalize_text(text)
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def _topic_overlap(a: str, b: str) -> float:
    sa = _char_bigrams(a)
    sb = _char_bigrams(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def _join_texts(texts: list[str]) -> str:
    merged = " ".join(t.strip() for t in texts if str(t).strip())
    merged = re.sub(r"\s+", " ", merged).strip()
    return merged


def _should_merge_passage(
    prev: KbPassageEntry,
    cur: KbSubtitleEntry,
    max_time_gap_sec: float,
    immediate_merge_gap_sec: float,
    min_topic_overlap: float,
    short_text_time_gap_sec: float,
    short_text_len: int,
) -> bool:
    dt = float(cur.start_ts) - float(prev.end_ts)
    if dt > max_time_gap_sec:
        return False
    if dt <= immediate_merge_gap_sec:
        return True
    overlap = _topic_overlap(prev.normalized_text, cur.normalized_text)
    if overlap >= min_topic_overlap:
        return True
    if len(cur.normalized_text) <= short_text_len and dt <= short_text_time_gap_sec:
        return True
    return False


def build_kb_passage_payload(
    episode: str,
    entries: list[KbSubtitleEntry],
    merge_strategy: str = "time_topic_v1",
    max_time_gap_sec: float = 2.0,
    immediate_merge_gap_sec: float = 0.5,
    min_topic_overlap: float = 0.18,
    short_text_time_gap_sec: float = 1.0,
    short_text_len: int = 8,
) -> dict:
    if not entries:
        return {
            "episode": episode,
            "passage_count": 0,
            "merge_strategy": merge_strategy,
            "passages": [],
        }

    passages: list[KbPassageEntry] = []
    current = KbPassageEntry(
        passage_id="passage_0001",
        source_kb_ids=[entries[0].kb_id],
        start_ts=entries[0].start_ts,
        end_ts=entries[0].end_ts,
        text=entries[0].text,
        normalized_text=entries[0].normalized_text,
        entry_count=1,
        avg_conf=entries[0].conf,
        duration_sec=max(0.0, entries[0].end_ts - entries[0].start_ts),
    )

    conf_sum = entries[0].conf
    text_parts = [entries[0].text]
    norm_parts = [entries[0].normalized_text]

    for idx, entry in enumerate(entries[1:], start=2):
        if _should_merge_passage(
            current,
            entry,
            max_time_gap_sec=max_time_gap_sec,
            immediate_merge_gap_sec=immediate_merge_gap_sec,
            min_topic_overlap=min_topic_overlap,
            short_text_time_gap_sec=short_text_time_gap_sec,
            short_text_len=short_text_len,
        ):
            current.source_kb_ids.append(entry.kb_id)
            current.end_ts = entry.end_ts
            current.entry_count += 1
            conf_sum += entry.conf
            current.avg_conf = round(conf_sum / current.entry_count, 4)
            current.duration_sec = max(0.0, current.end_ts - current.start_ts)
            text_parts.append(entry.text)
            norm_parts.append(entry.normalized_text)
            current.text = _join_texts(text_parts)
            current.normalized_text = _join_texts(norm_parts)
            continue

        passages.append(current)
        conf_sum = entry.conf
        text_parts = [entry.text]
        norm_parts = [entry.normalized_text]
        current = KbPassageEntry(
            passage_id=f"passage_{len(passages) + 1:04d}",
            source_kb_ids=[entry.kb_id],
            start_ts=entry.start_ts,
            end_ts=entry.end_ts,
            text=entry.text,
            normalized_text=entry.normalized_text,
            entry_count=1,
            avg_conf=entry.conf,
            duration_sec=max(0.0, entry.end_ts - entry.start_ts),
        )

    passages.append(current)

    return {
        "episode": episode,
        "passage_count": len(passages),
        "merge_strategy": merge_strategy,
        "passages": [asdict(p) for p in passages],
    }
