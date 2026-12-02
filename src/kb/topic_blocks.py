from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict

from src.schemas.types import KbPassageEntry, KbTopicBlockEntry


def _normalize_text(text: str) -> str:
    return "".join(str(text).strip().split())


def _char_bigrams(text: str) -> set[str]:
    text = _normalize_text(text)
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def _char_ngram_counts(text: str) -> Counter[str]:
    text = _normalize_text(text)
    counts: Counter[str] = Counter()
    if not text:
        return counts
    for ch in text:
        counts[f"u:{ch}"] += 1
    if len(text) < 2:
        return counts
    for i in range(len(text) - 1):
        counts[f"b:{text[i:i + 2]}"] += 1
    return counts


def _topic_overlap(a: str, b: str) -> float:
    sa = _char_bigrams(a)
    sb = _char_bigrams(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def _embedding_similarity(a: str, b: str) -> float:
    va = _char_ngram_counts(a)
    vb = _char_ngram_counts(b)
    if not va or not vb:
        return 0.0
    dot = sum(va[key] * vb.get(key, 0) for key in va)
    norm_a = sum(value * value for value in va.values()) ** 0.5
    norm_b = sum(value * value for value in vb.values()) ** 0.5
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _join_texts(texts: list[str]) -> str:
    merged = " ".join(t.strip() for t in texts if str(t).strip())
    merged = re.sub(r"\s+", " ", merged).strip()
    return merged


def _looks_narrative(text: str) -> bool:
    length = len(_normalize_text(text))
    return length >= 8


def _is_short_lead(text: str, max_len: int = 8) -> bool:
    length = len(_normalize_text(text))
    return 0 < length <= max_len


def _should_merge_topic_block(
    prev: KbTopicBlockEntry,
    cur: KbPassageEntry,
    backend: str,
    max_time_gap_sec: float,
    min_topic_overlap: float,
    min_embedding_similarity: float,
    max_passage_duration_sec: float,
    min_conf: float,
    narrative_bridge_gap_sec: float,
    narrative_min_text_len: int,
) -> bool:
    dt = float(cur.start_ts) - float(prev.end_ts)
    if dt > max_time_gap_sec:
        return False
    if prev.avg_conf < min_conf or cur.avg_conf < min_conf:
        return False
    if cur.duration_sec > max_passage_duration_sec:
        return False
    overlap = _topic_overlap(prev.normalized_text, cur.normalized_text)
    if overlap >= min_topic_overlap:
        return True
    if backend == "embedding_light":
        embedding_sim = _embedding_similarity(prev.normalized_text, cur.normalized_text)
        if embedding_sim >= min_embedding_similarity:
            return True
    if (
        dt <= narrative_bridge_gap_sec
        and prev.passage_count == 1
        and _is_short_lead(prev.text)
        and _looks_narrative(cur.text)
        and cur.avg_conf >= min_conf
    ):
        return True
    if dt <= 1.0 and _looks_narrative(prev.text) and _looks_narrative(cur.text):
        return True
    if (
        dt <= narrative_bridge_gap_sec
        and len(_normalize_text(prev.text)) >= narrative_min_text_len
        and len(_normalize_text(cur.text)) >= narrative_min_text_len
        and prev.avg_conf >= min_conf
        and cur.avg_conf >= min_conf
        and prev.passage_count <= 2
        and cur.entry_count <= 2
    ):
        return True
    return False


def build_kb_topic_block_payload(
    episode: str,
    passages: list[KbPassageEntry],
    merge_strategy: str = "narrative_topic_v1",
    backend: str = "embedding_light",
    max_time_gap_sec: float = 2.0,
    min_topic_overlap: float = 0.08,
    min_embedding_similarity: float = 0.58,
    max_passage_duration_sec: float = 12.0,
    min_conf: float = 0.93,
    narrative_bridge_gap_sec: float = 1.2,
    narrative_min_text_len: int = 8,
) -> dict:
    if not passages:
        return {
            "episode": episode,
            "topic_block_count": 0,
            "merge_strategy": merge_strategy,
            "topic_blocks": [],
        }

    blocks: list[KbTopicBlockEntry] = []
    current = KbTopicBlockEntry(
        topic_id="topic_0001",
        source_passage_ids=[passages[0].passage_id],
        start_ts=passages[0].start_ts,
        end_ts=passages[0].end_ts,
        text=passages[0].text,
        normalized_text=passages[0].normalized_text,
        passage_count=1,
        avg_conf=passages[0].avg_conf,
        duration_sec=max(0.0, passages[0].end_ts - passages[0].start_ts),
    )

    conf_sum = passages[0].avg_conf
    text_parts = [passages[0].text]
    norm_parts = [passages[0].normalized_text]

    for passage in passages[1:]:
        if _should_merge_topic_block(
            current,
            passage,
            backend=backend,
            max_time_gap_sec=max_time_gap_sec,
            min_topic_overlap=min_topic_overlap,
            min_embedding_similarity=min_embedding_similarity,
            max_passage_duration_sec=max_passage_duration_sec,
            min_conf=min_conf,
            narrative_bridge_gap_sec=narrative_bridge_gap_sec,
            narrative_min_text_len=narrative_min_text_len,
        ):
            current.source_passage_ids.append(passage.passage_id)
            current.end_ts = passage.end_ts
            current.passage_count += 1
            conf_sum += passage.avg_conf
            current.avg_conf = round(conf_sum / current.passage_count, 4)
            current.duration_sec = max(0.0, current.end_ts - current.start_ts)
            text_parts.append(passage.text)
            norm_parts.append(passage.normalized_text)
            current.text = _join_texts(text_parts)
            current.normalized_text = _join_texts(norm_parts)
            continue

        blocks.append(current)
        conf_sum = passage.avg_conf
        text_parts = [passage.text]
        norm_parts = [passage.normalized_text]
        current = KbTopicBlockEntry(
            topic_id=f"topic_{len(blocks) + 1:04d}",
            source_passage_ids=[passage.passage_id],
            start_ts=passage.start_ts,
            end_ts=passage.end_ts,
            text=passage.text,
            normalized_text=passage.normalized_text,
            passage_count=1,
            avg_conf=passage.avg_conf,
            duration_sec=max(0.0, passage.end_ts - passage.start_ts),
        )

    blocks.append(current)

    return {
        "episode": episode,
        "topic_block_count": len(blocks),
        "merge_strategy": f"{merge_strategy}+{backend}",
        "topic_blocks": [asdict(block) for block in blocks],
    }
