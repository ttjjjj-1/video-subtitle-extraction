from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class GeometryFilterConfig:
    min_area_ratio: float
    max_area_ratio: float
    min_aspect_ratio: float
    max_aspect_ratio: float
    min_center_x_ratio: float
    max_center_x_ratio: float
    min_center_y_ratio: float
    max_center_y_ratio: float
    dynamic_center_enabled: bool
    dynamic_center_warmup_hits: int
    dynamic_center_min_conf: float
    dynamic_center_band_scale: float


@dataclass
class GroupingConfig:
    max_time_gap_sec: float
    max_hash_distance: int
    relaxed_hash_distance: int
    min_iou: float
    max_area_delta_ratio: float
    max_width_delta_ratio: float
    max_height_delta_ratio: float
    max_center_dx_ratio: float
    max_center_dy_ratio: float
    short_group_max_duration_sec: float


@dataclass
class OcrConfig:
    enabled: bool
    backend: str
    device: str
    lang: str
    use_angle_cls: bool
    drop_score: float
    crop_margin: int
    fallback_text: str
    save_fused_images: bool
    workers: int
    fusion_mode: str
    pack_enabled: bool
    pack_max_items: int
    pack_gap_px: int
    pack_min_score: float
    save_packed_images: bool
    premerge_max_group_frames: int
    premerge_max_gap_sec: float
    premerge_max_area_delta_ratio: float
    premerge_max_width_delta_ratio: float
    premerge_max_height_delta_ratio: float
    premerge_max_center_dx_ratio: float
    premerge_max_center_dy_ratio: float
    premerge_max_hash_distance: int
    premerge_shared_min_score: float
    premerge_shared_require_non_empty: bool
    long_group_review_enabled: bool
    long_group_min_duration_sec: float
    long_group_min_frames: int
    long_group_hash_split_distance: int
    long_group_min_chunk_frames: int
    long_group_ocr_max_samples: int
    long_group_ocr_min_text_distance_ratio: float
    long_group_ocr_min_score: float


@dataclass
class CleanMergeConfig:
    enabled: bool
    neighbor_gap_sec: float
    max_edit_distance: int
    loose_merge_max_edit_distance: int
    semantic_similarity_threshold: float
    temporal_iou_min: float
    short_group_max_duration_sec: float


@dataclass
class GroupingSiameseConfig:
    enabled: bool
    backend: str
    model_path: Path | None
    device: str
    apply_decision: bool
    area_ratio_max: float
    min_duration_sec: float
    min_iou: float
    ambiguous_hash_min: int
    ambiguous_hash_max: int
    score_threshold: float
    decision_scope: str
    apply_same_threshold: float
    apply_different_threshold: float


@dataclass
class OversplitPostMergeConfig:
    enabled: bool
    max_time_gap_sec: float
    min_iou: float
    max_width_delta_ratio: float
    max_height_delta_ratio: float
    max_center_dx_ratio: float
    max_center_dy_ratio: float
    min_score_same: float
    max_pairs: int


@dataclass
class KbPassageConfig:
    max_time_gap_sec: float
    immediate_merge_gap_sec: float
    min_topic_overlap: float
    short_text_time_gap_sec: float
    short_text_len: int


@dataclass
class KbTopicBlockConfig:
    backend: str
    max_time_gap_sec: float
    min_topic_overlap: float
    min_embedding_similarity: float
    max_passage_duration_sec: float
    min_conf: float
    narrative_bridge_gap_sec: float
    narrative_min_text_len: int


@dataclass
class AppConfig:
    project_root: Path
    dataset_root: Path
    model_path: Path
    output_root: Path
    device: str
    image_size: int
    confidence_threshold: float
    iou_threshold: float
    max_det: int
    default_fps: float
    detect_batch_size: int
    frame_cache_size: int
    geometry: GeometryFilterConfig
    grouping: GroupingConfig
    ocr: OcrConfig
    clean_merge: CleanMergeConfig
    grouping_siamese: GroupingSiameseConfig
    oversplit_postmerge: OversplitPostMergeConfig
    kb_passage: KbPassageConfig
    kb_topic_block: KbTopicBlockConfig


def _to_abs(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def load_config(config_path: Path) -> AppConfig:
    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    project_root = _to_abs(config_path.parent, raw["project_root"])
    dataset_root = _to_abs(project_root, raw["dataset_root"])
    model_path = _to_abs(project_root, raw["model_path"])
    output_root = _to_abs(project_root, raw["output_root"])
    device = str(raw.get("device", "auto")).lower()

    geom_raw = raw["geometry_filter"]
    geometry = GeometryFilterConfig(
        min_area_ratio=float(geom_raw["min_area_ratio"]),
        max_area_ratio=float(geom_raw["max_area_ratio"]),
        min_aspect_ratio=float(geom_raw["min_aspect_ratio"]),
        max_aspect_ratio=float(geom_raw["max_aspect_ratio"]),
        min_center_x_ratio=float(geom_raw.get("min_center_x_ratio", 0.05)),
        max_center_x_ratio=float(geom_raw.get("max_center_x_ratio", 0.95)),
        min_center_y_ratio=float(geom_raw["min_center_y_ratio"]),
        max_center_y_ratio=float(geom_raw.get("max_center_y_ratio", 0.98)),
        dynamic_center_enabled=bool(geom_raw.get("dynamic_center_enabled", True)),
        dynamic_center_warmup_hits=int(geom_raw.get("dynamic_center_warmup_hits", 24)),
        dynamic_center_min_conf=float(geom_raw.get("dynamic_center_min_conf", 0.8)),
        dynamic_center_band_scale=float(geom_raw.get("dynamic_center_band_scale", 2.5)),
    )
    grouping_raw = raw["grouping"]
    grouping = GroupingConfig(
        max_time_gap_sec=float(grouping_raw["max_time_gap_sec"]),
        max_hash_distance=int(grouping_raw["max_hash_distance"]),
        relaxed_hash_distance=int(grouping_raw.get("relaxed_hash_distance", grouping_raw.get("max_hash_distance", 24) + 4)),
        min_iou=float(grouping_raw["min_iou"]),
        max_area_delta_ratio=float(grouping_raw.get("max_area_delta_ratio", 0.35)),
        max_width_delta_ratio=float(grouping_raw.get("max_width_delta_ratio", 0.35)),
        max_height_delta_ratio=float(grouping_raw.get("max_height_delta_ratio", 0.35)),
        max_center_dx_ratio=float(grouping_raw.get("max_center_dx_ratio", 0.2)),
        max_center_dy_ratio=float(grouping_raw.get("max_center_dy_ratio", 0.2)),
        short_group_max_duration_sec=float(grouping_raw.get("short_group_max_duration_sec", 0.5)),
    )
    ocr_raw = raw.get("ocr", {})
    ocr = OcrConfig(
        enabled=bool(ocr_raw.get("enabled", True)),
        backend=str(ocr_raw.get("backend", "auto")).lower(),
        device=str(ocr_raw.get("device", device)).lower(),
        lang=str(ocr_raw.get("lang", "ch")),
        use_angle_cls=bool(ocr_raw.get("use_angle_cls", False)),
        drop_score=float(ocr_raw.get("drop_score", 0.5)),
        crop_margin=int(ocr_raw.get("crop_margin", 2)),
        fallback_text=str(ocr_raw.get("fallback_text", "")),
        save_fused_images=bool(ocr_raw.get("save_fused_images", False)),
        workers=int(ocr_raw.get("workers", 1)),
        fusion_mode=str(ocr_raw.get("fusion_mode", "median")).lower(),
        pack_enabled=bool(ocr_raw.get("pack_enabled", False)),
        pack_max_items=int(ocr_raw.get("pack_max_items", 6)),
        pack_gap_px=int(ocr_raw.get("pack_gap_px", 24)),
        pack_min_score=float(ocr_raw.get("pack_min_score", 0.5)),
        save_packed_images=bool(ocr_raw.get("save_packed_images", False)),
        premerge_max_group_frames=int(ocr_raw.get("premerge_max_group_frames", 2)),
        premerge_max_gap_sec=float(ocr_raw.get("premerge_max_gap_sec", 0.08)),
        premerge_max_area_delta_ratio=float(ocr_raw.get("premerge_max_area_delta_ratio", 0.12)),
        premerge_max_width_delta_ratio=float(ocr_raw.get("premerge_max_width_delta_ratio", 0.10)),
        premerge_max_height_delta_ratio=float(ocr_raw.get("premerge_max_height_delta_ratio", 0.10)),
        premerge_max_center_dx_ratio=float(ocr_raw.get("premerge_max_center_dx_ratio", 0.06)),
        premerge_max_center_dy_ratio=float(ocr_raw.get("premerge_max_center_dy_ratio", 0.06)),
        premerge_max_hash_distance=int(ocr_raw.get("premerge_max_hash_distance", 3)),
        premerge_shared_min_score=float(ocr_raw.get("premerge_shared_min_score", 0.92)),
        premerge_shared_require_non_empty=bool(ocr_raw.get("premerge_shared_require_non_empty", True)),
        long_group_review_enabled=bool(ocr_raw.get("long_group_review_enabled", True)),
        long_group_min_duration_sec=float(ocr_raw.get("long_group_min_duration_sec", 3.0)),
        long_group_min_frames=int(ocr_raw.get("long_group_min_frames", 6)),
        long_group_hash_split_distance=int(ocr_raw.get("long_group_hash_split_distance", 18)),
        long_group_min_chunk_frames=int(ocr_raw.get("long_group_min_chunk_frames", 2)),
        long_group_ocr_max_samples=int(ocr_raw.get("long_group_ocr_max_samples", 2)),
        long_group_ocr_min_text_distance_ratio=float(ocr_raw.get("long_group_ocr_min_text_distance_ratio", 0.28)),
        long_group_ocr_min_score=float(ocr_raw.get("long_group_ocr_min_score", 0.5)),
    )
    clean_merge_raw = raw.get("clean_merge", {})
    clean_merge = CleanMergeConfig(
        enabled=bool(clean_merge_raw.get("enabled", True)),
        neighbor_gap_sec=float(clean_merge_raw.get("neighbor_gap_sec", 0.5)),
        max_edit_distance=int(clean_merge_raw.get("max_edit_distance", 2)),
        loose_merge_max_edit_distance=int(clean_merge_raw.get("loose_merge_max_edit_distance", 4)),
        semantic_similarity_threshold=float(clean_merge_raw.get("semantic_similarity_threshold", 0.95)),
        temporal_iou_min=float(clean_merge_raw.get("temporal_iou_min", 0.0)),
        short_group_max_duration_sec=float(clean_merge_raw.get("short_group_max_duration_sec", 0.5)),
    )
    grouping_siamese_raw = raw.get("grouping_siamese", {})
    grouping_siamese = GroupingSiameseConfig(
        enabled=bool(grouping_siamese_raw.get("enabled", False)),
        backend=str(grouping_siamese_raw.get("backend", "heuristic")).lower(),
        model_path=_to_abs(project_root, grouping_siamese_raw["model_path"]) if grouping_siamese_raw.get("model_path") else None,
        device=str(grouping_siamese_raw.get("device", device)).lower(),
        apply_decision=bool(grouping_siamese_raw.get("apply_decision", False)),
        area_ratio_max=float(grouping_siamese_raw.get("area_ratio_max", 0.05)),
        min_duration_sec=float(grouping_siamese_raw.get("min_duration_sec", 1.0)),
        min_iou=float(grouping_siamese_raw.get("min_iou", 0.85)),
        ambiguous_hash_min=int(grouping_siamese_raw.get("ambiguous_hash_min", 8)),
        ambiguous_hash_max=int(grouping_siamese_raw.get("ambiguous_hash_max", 24)),
        score_threshold=float(grouping_siamese_raw.get("score_threshold", 0.82)),
        decision_scope=str(grouping_siamese_raw.get("decision_scope", "all")).lower(),
        apply_same_threshold=float(grouping_siamese_raw.get("apply_same_threshold", 0.95)),
        apply_different_threshold=float(grouping_siamese_raw.get("apply_different_threshold", 0.05)),
    )
    oversplit_raw = raw.get("oversplit_postmerge", {})
    oversplit_postmerge = OversplitPostMergeConfig(
        enabled=bool(oversplit_raw.get("enabled", False)),
        max_time_gap_sec=float(oversplit_raw.get("max_time_gap_sec", 0.15)),
        min_iou=float(oversplit_raw.get("min_iou", 0.98)),
        max_width_delta_ratio=float(oversplit_raw.get("max_width_delta_ratio", 0.06)),
        max_height_delta_ratio=float(oversplit_raw.get("max_height_delta_ratio", 0.06)),
        max_center_dx_ratio=float(oversplit_raw.get("max_center_dx_ratio", 0.04)),
        max_center_dy_ratio=float(oversplit_raw.get("max_center_dy_ratio", 0.03)),
        min_score_same=float(oversplit_raw.get("min_score_same", 0.98)),
        max_pairs=int(oversplit_raw.get("max_pairs", 200)),
    )
    kb_passage_raw = raw.get("kb_passage", {})
    kb_passage = KbPassageConfig(
        max_time_gap_sec=float(kb_passage_raw.get("max_time_gap_sec", 2.0)),
        immediate_merge_gap_sec=float(kb_passage_raw.get("immediate_merge_gap_sec", 0.5)),
        min_topic_overlap=float(kb_passage_raw.get("min_topic_overlap", 0.18)),
        short_text_time_gap_sec=float(kb_passage_raw.get("short_text_time_gap_sec", 1.0)),
        short_text_len=int(kb_passage_raw.get("short_text_len", 8)),
    )
    kb_topic_block_raw = raw.get("kb_topic_block", {})
    kb_topic_block = KbTopicBlockConfig(
        backend=str(kb_topic_block_raw.get("backend", "embedding_light")).lower(),
        max_time_gap_sec=float(kb_topic_block_raw.get("max_time_gap_sec", 2.0)),
        min_topic_overlap=float(kb_topic_block_raw.get("min_topic_overlap", 0.08)),
        min_embedding_similarity=float(kb_topic_block_raw.get("min_embedding_similarity", 0.58)),
        max_passage_duration_sec=float(kb_topic_block_raw.get("max_passage_duration_sec", 12.0)),
        min_conf=float(kb_topic_block_raw.get("min_conf", 0.93)),
        narrative_bridge_gap_sec=float(kb_topic_block_raw.get("narrative_bridge_gap_sec", 1.2)),
        narrative_min_text_len=int(kb_topic_block_raw.get("narrative_min_text_len", 8)),
    )

    return AppConfig(
        project_root=project_root,
        dataset_root=dataset_root,
        model_path=model_path,
        output_root=output_root,
        device=device,
        image_size=int(raw["image_size"]),
        confidence_threshold=float(raw["confidence_threshold"]),
        iou_threshold=float(raw["iou_threshold"]),
        max_det=int(raw["max_det"]),
        default_fps=float(raw["default_fps"]),
        detect_batch_size=int(raw.get("detect_batch_size", 8)),
        frame_cache_size=int(raw.get("frame_cache_size", 64)),
        geometry=geometry,
        grouping=grouping,
        ocr=ocr,
        clean_merge=clean_merge,
        grouping_siamese=grouping_siamese,
        oversplit_postmerge=oversplit_postmerge,
        kb_passage=kb_passage,
        kb_topic_block=kb_topic_block,
    )
