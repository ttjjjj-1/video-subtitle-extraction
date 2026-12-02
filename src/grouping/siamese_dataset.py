from __future__ import annotations

from itertools import combinations


def build_positive_pairs_from_coarse_groups(
    coarse_groups: list[dict],
    max_pairs_per_group: int = 12,
) -> list[dict]:
    pairs: list[dict] = []
    for coarse in coarse_groups:
        frames = list(coarse.get("frame_items", []))
        group_id = str(coarse.get("coarse_group_id", ""))
        emitted = 0
        for left, right in combinations(frames, 2):
            pairs.append(
                {
                    "pair_id": f"{group_id}:{left['frame_id']}__{right['frame_id']}",
                    "source_coarse_group_id": group_id,
                    "left_frame_id": left["frame_id"],
                    "right_frame_id": right["frame_id"],
                    "label": "same",
                    "bootstrap_confidence": "high",
                }
            )
            emitted += 1
            if emitted >= max_pairs_per_group:
                break
    return pairs


def build_negative_pairs_from_coarse_groups(
    coarse_groups: list[dict],
    max_pairs: int = 200,
) -> list[dict]:
    pairs: list[dict] = []
    emitted = 0
    for left_group, right_group in combinations(coarse_groups, 2):
        left_frames = list(left_group.get("frame_items", []))
        right_frames = list(right_group.get("frame_items", []))
        if not left_frames or not right_frames:
            continue
        left = left_frames[0]
        right = right_frames[0]
        pairs.append(
            {
                "pair_id": f"{left_group['coarse_group_id']}:{left['frame_id']}__{right_group['coarse_group_id']}:{right['frame_id']}",
                "left_coarse_group_id": str(left_group.get("coarse_group_id", "")),
                "right_coarse_group_id": str(right_group.get("coarse_group_id", "")),
                "left_frame_id": left["frame_id"],
                "right_frame_id": right["frame_id"],
                "label": "different",
                "bootstrap_confidence": "medium",
            }
        )
        emitted += 1
        if emitted >= max_pairs:
            break
    return pairs


def build_bootstrap_pairs(
    coarse_groups: list[dict],
    max_positive_pairs_per_group: int = 12,
    max_negative_pairs: int = 200,
) -> list[dict]:
    pairs = build_positive_pairs_from_coarse_groups(
        coarse_groups=coarse_groups,
        max_pairs_per_group=max_positive_pairs_per_group,
    )
    pairs.extend(
        build_negative_pairs_from_coarse_groups(
            coarse_groups=coarse_groups,
            max_pairs=max_negative_pairs,
        )
    )
    return pairs
