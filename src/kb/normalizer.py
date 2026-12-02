from __future__ import annotations

import re
from dataclasses import asdict

from src.schemas.types import KbSubtitleEntry, SubtitleSegment


def _normalize_text(text: str) -> str:
    text = str(text).strip()
    text = "".join(text.split())
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("，", ",").replace("。", ".").replace("！", "!").replace("？", "?")
    text = text.replace("；", ";").replace("：", ":")
    text = re.sub(r"([，。！？；：,.!?;:])\1{1,}", r"\1", text)
    text = re.sub(r"[,.!?;:]+$", "", text)
    return text


def _merge_key(text: str) -> str:
    text = _normalize_text(text)
    text = re.sub(r"(.)\1{1,}", r"\1", text)
    text = re.sub(r"(.{2,8})\1{1,}", r"\1", text)
    return text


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


def _is_near_duplicate(a: SubtitleSegment, b: SubtitleSegment) -> bool:
    dt = float(b.start_ts) - float(a.end_ts)
    if dt > 0.5:
        return False
    a_key = _merge_key(a.text)
    b_key = _merge_key(b.text)
    if not a_key or not b_key:
        return False
    if a_key == b_key or a_key in b_key or b_key in a_key:
        return True
    dist = _edit_distance(a_key, b_key)
    base = max(len(a_key), len(b_key))
    if base <= 0:
        return False
    return dist <= 2 or dist / base <= 0.18


def _pick_better(a: SubtitleSegment, b: SubtitleSegment) -> tuple[str, float]:
    a_key = _merge_key(a.text)
    b_key = _merge_key(b.text)
    if b.conf > a.conf + 0.03:
        return b.text, b.conf
    if a.conf > b.conf + 0.03:
        return a.text, a.conf
    if len(b_key) > len(a_key):
        return b.text, max(a.conf, b.conf)
    return a.text, max(a.conf, b.conf)


def _semantic_merge_score(a: SubtitleSegment, b: SubtitleSegment) -> float:
    a_key = _merge_key(a.text)
    b_key = _merge_key(b.text)
    if not a_key or not b_key:
        return 0.0
    dist = _edit_distance(a_key, b_key)
    base = max(len(a_key), len(b_key), 1)
    sim = 1.0 - dist / base
    dt = max(0.0, float(b.start_ts) - float(a.end_ts))
    time_bonus = 0.08 if dt <= 0.5 else 0.0
    conf_bonus = min(max(a.conf, b.conf), 1.0) * 0.05
    return sim + time_bonus + conf_bonus


def _should_merge_kb_pair(a: SubtitleSegment, b: SubtitleSegment) -> bool:
    dt = float(b.start_ts) - float(a.end_ts)
    if dt > 0.8:
        return False
    a_key = _merge_key(a.text)
    b_key = _merge_key(b.text)
    if not a_key or not b_key:
        return False
    if a_key == b_key or a_key in b_key or b_key in a_key:
        return True
    dist = _edit_distance(a_key, b_key)
    base = max(len(a_key), len(b_key), 1)
    if dist <= 2 and abs(len(a_key) - len(b_key)) <= 2:
        return True
    return _semantic_merge_score(a, b) >= 0.84


def build_kb_payload(
    episode: str,
    segments: list[SubtitleSegment],
    merge_strategy: str = "rule_text_v1",
) -> dict:
    if not segments:
        return {
            "episode": episode,
            "entry_count": 0,
            "merge_strategy": merge_strategy,
            "entries": [],
        }

    merged: list[SubtitleSegment] = [SubtitleSegment(**segments[0].to_dict())]
    for src in segments[1:]:
        seg = SubtitleSegment(**src.to_dict())
        prev = merged[-1]
        if _is_near_duplicate(prev, seg):
            prev.end_ts = seg.end_ts
            prev.text, prev.conf = _pick_better(prev, seg)
            prev.frame_ids.extend(seg.frame_ids)
            continue
        merged.append(seg)

    second_pass: list[SubtitleSegment] = [merged[0]]
    for seg in merged[1:]:
        prev = second_pass[-1]
        if _should_merge_kb_pair(prev, seg):
            prev.end_ts = seg.end_ts
            prev.text, prev.conf = _pick_better(prev, seg)
            prev.frame_ids.extend(seg.frame_ids)
            continue
        second_pass.append(seg)

    entries: list[KbSubtitleEntry] = []
    for idx, seg in enumerate(second_pass, start=1):
        norm_text = _normalize_text(seg.text)
        merge_key = _merge_key(seg.text)
        entries.append(
            KbSubtitleEntry(
                kb_id=f"kb_{idx:04d}",
                source_segment_ids=[seg.segment_id],
                start_ts=seg.start_ts,
                end_ts=seg.end_ts,
                text=seg.text,
                normalized_text=norm_text,
                merge_key=merge_key,
                conf=seg.conf,
                duration_sec=max(0.0, seg.end_ts - seg.start_ts),
                frame_count=len(seg.frame_ids),
            )
        )

    return {
        "episode": episode,
        "entry_count": len(entries),
        "merge_strategy": merge_strategy,
        "entries": [asdict(entry) for entry in entries],
    }
