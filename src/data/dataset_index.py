from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class FrameItem:
    frame_id: str
    frame_path: Path
    timestamp: float


def _extract_frame_number(file_name: str) -> int:
    match = re.search(r"(\d+)", file_name)
    return int(match.group(1)) if match else 0


def _load_timestamp_map(episode_dir: Path) -> dict[str, float]:
    project_path = episode_dir / "project.json"
    if not project_path.exists():
        return {}

    try:
        with project_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}

    frames = raw.get("frames", [])
    if not isinstance(frames, list):
        return {}

    timestamp_map: dict[str, float] = {}
    for item in frames:
        if not isinstance(item, dict):
            continue
        rel_path = str(item.get("path", ""))
        timestamp = item.get("timestamp")
        if not rel_path or timestamp is None:
            continue
        frame_id = Path(rel_path).stem
        try:
            timestamp_map[frame_id] = float(timestamp)
        except (TypeError, ValueError):
            continue
    return timestamp_map


def build_episode_index(episode_dir: Path, default_fps: float) -> list[FrameItem]:
    frames_dir = episode_dir / "frames"
    frame_paths = sorted(frames_dir.glob("*.jpg")) if frames_dir.exists() else sorted(episode_dir.glob("*.jpg"))
    timestamp_map = _load_timestamp_map(episode_dir)

    frame_items: list[FrameItem] = []
    for frame_path in frame_paths:
        number = _extract_frame_number(frame_path.stem)
        timestamp = timestamp_map.get(frame_path.stem)
        if timestamp is None:
            timestamp = number / default_fps if default_fps > 0 else 0.0
        frame_items.append(
            FrameItem(
                frame_id=frame_path.stem,
                frame_path=frame_path,
                timestamp=timestamp,
            )
        )
    return frame_items
