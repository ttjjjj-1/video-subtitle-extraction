from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            text = raw.decode(encoding)
            return json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return json.loads(raw.decode("utf-8", errors="ignore").lstrip("\ufeff"))


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).strip()


def _tokenize_words(text: str) -> list[str]:
    return [token for token in re.split(r"\s+", str(text or "").strip()) if token]


def _edit_distance(seq_a: list[Any], seq_b: list[Any]) -> int:
    if seq_a == seq_b:
        return 0
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)

    dp = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        prev = dp[0]
        dp[0] = i
        for j, item_b in enumerate(seq_b, start=1):
            old = dp[j]
            if item_a == item_b:
                dp[j] = prev
            else:
                dp[j] = min(prev, dp[j], dp[j - 1]) + 1
            prev = old
    return dp[-1]


def _read_reference_text(reference_path: Path) -> str:
    if reference_path.suffix.lower() == ".json":
        payload = _load_json(reference_path)
        if isinstance(payload.get("segments"), list):
            return "\n".join(
                str(seg.get("ref_text", seg.get("text", ""))) for seg in payload["segments"]
            )
        if isinstance(payload.get("items"), list):
            return "\n".join(
                str(item.get("ref_text", item.get("text", ""))) for item in payload["items"]
            )
        if "text" in payload:
            return str(payload.get("text", ""))
        return json.dumps(payload, ensure_ascii=False)

    for encoding in ("utf-8", "gbk", "utf-8-sig"):
        try:
            return reference_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return reference_path.read_text(encoding="utf-8", errors="ignore")


def _read_reference_lines(reference_path: Path) -> list[str]:
    if reference_path.suffix.lower() != ".json":
        return [line for line in _read_reference_text(reference_path).splitlines() if _normalize_text(line)]

    payload = _load_json(reference_path)
    if isinstance(payload.get("segments"), list):
        return [
            str(seg.get("ref_text", seg.get("text", "")))
            for seg in payload["segments"]
            if _normalize_text(seg.get("ref_text", seg.get("text", "")))
        ]
    if isinstance(payload.get("items"), list):
        return [
            str(item.get("ref_text", item.get("text", "")))
            for item in payload["items"]
            if _normalize_text(item.get("ref_text", item.get("text", "")))
        ]
    if "text" in payload:
        return [str(payload.get("text", ""))]
    return [json.dumps(payload, ensure_ascii=False)]


def _read_prediction_lines(subtitles_payload: dict[str, Any]) -> list[str]:
    return [
        str(seg.get("text", ""))
        for seg in subtitles_payload.get("segments", [])
        if _normalize_text(seg.get("text", ""))
    ]


def _count_duplicate_extra_texts(lines: list[str]) -> tuple[int, int]:
    """
    Count duplicates with the user's rule:
    first occurrence does not count, each subsequent occurrence counts as 1 extra.
    Returns:
      - duplicate_extra_total
      - duplicate_cluster_count
    """
    counts: dict[str, int] = {}
    for line in lines:
        normalized = _normalize_text(line)
        if not normalized:
            continue
        counts[normalized] = counts.get(normalized, 0) + 1
    duplicate_extra_total = sum(max(0, c - 1) for c in counts.values())
    duplicate_cluster_count = sum(1 for c in counts.values() if c >= 2)
    return duplicate_extra_total, duplicate_cluster_count


def _count_near_duplicate_extra_texts(
    lines: list[str],
    max_distance_ratio: float = 0.30,
) -> tuple[int, int]:
    """
    Count approximate duplicates by clustering lines with normalized edit-distance
    ratio <= max_distance_ratio. The first item in a cluster is free; later items
    count as extra duplicates.
    """
    normalized = [_normalize_text(line) for line in lines if _normalize_text(line)]
    n = len(normalized)
    if n <= 1:
        return 0, 0

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            base = max(len(normalized[i]), len(normalized[j]), 1)
            ratio = _edit_distance(list(normalized[i]), list(normalized[j])) / base
            if ratio <= max_distance_ratio:
                union(i, j)

    cluster_sizes: dict[int, int] = {}
    for i in range(n):
        root = find(i)
        cluster_sizes[root] = cluster_sizes.get(root, 0) + 1

    duplicate_extra_total = sum(max(0, size - 1) for size in cluster_sizes.values())
    duplicate_cluster_count = sum(1 for size in cluster_sizes.values() if size >= 2)
    return duplicate_extra_total, duplicate_cluster_count


def _merge_adjacent_duplicate_lines(lines: list[str]) -> list[str]:
    if not lines:
        return []
    merged = [lines[0]]
    for line in lines[1:]:
        if _normalize_text(line) == _normalize_text(merged[-1]):
            continue
        merged.append(line)
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate subtitle extraction outputs")
    parser.add_argument("--subtitles", type=Path, required=True, help="Path to subtitles.json")
    parser.add_argument("--subtitles-clean", type=Path, help="Optional path to subtitles_clean.json")
    parser.add_argument("--perf", type=Path, required=True, help="Path to perf.json")
    parser.add_argument("--ocr", type=Path, help="Optional path to ocr.json")
    parser.add_argument(
        "--reference",
        type=Path,
        help="Optional reference text/subtitles file for CER/WER computation",
    )
    parser.add_argument("--output", type=Path, help="Optional path to save evaluation json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subtitles = _load_json(args.subtitles)
    subtitles_clean = _load_json(args.subtitles_clean) if args.subtitles_clean else {}
    perf = _load_json(args.perf)
    ocr = _load_json(args.ocr) if args.ocr else {}

    segments = list(subtitles.get("segments", []))
    ocr_items = list(ocr.get("items", [])) if ocr else []
    non_empty_ocr_texts = [
        str(item.get("text", ""))
        for item in ocr_items
        if _normalize_text(item.get("text", ""))
    ]
    (
        ocr_duplicate_extra_count,
        ocr_duplicate_cluster_count,
    ) = _count_duplicate_extra_texts(non_empty_ocr_texts)

    prediction_lines = _read_prediction_lines(subtitles)
    (
        segment_near_duplicate_extra_count,
        segment_near_duplicate_cluster_count,
    ) = _count_near_duplicate_extra_texts(prediction_lines, max_distance_ratio=0.30)
    clean_prediction_lines = _read_prediction_lines(subtitles_clean) if subtitles_clean else []
    (
        clean_segment_near_duplicate_extra_count,
        clean_segment_near_duplicate_cluster_count,
    ) = _count_near_duplicate_extra_texts(clean_prediction_lines, max_distance_ratio=0.30)
    predicted_text = "\n".join(prediction_lines)
    normalized_pred = _normalize_text(predicted_text)
    clean_predicted_text = "\n".join(clean_prediction_lines)
    normalized_clean_pred = _normalize_text(clean_predicted_text)

    evaluation: dict[str, Any] = {
        "episode": subtitles.get("episode", perf.get("episode", "")),
        "segment_count": len(segments),
        "non_empty_segment_count": sum(1 for seg in segments if _normalize_text(seg.get("text", ""))),
        "ocr_item_count": len(ocr_items),
        "non_empty_ocr_item_count": sum(1 for item in ocr_items if _normalize_text(item.get("text", ""))),
        "non_empty_segment_rate": round(
            sum(1 for seg in segments if _normalize_text(seg.get("text", ""))) / len(segments),
            4,
        )
        if segments
        else 0.0,
        "non_empty_ocr_rate": round(
            sum(1 for item in ocr_items if _normalize_text(item.get("text", ""))) / len(ocr_items),
            4,
        )
        if ocr_items
        else 0.0,
        # Group-level duplicate metric based on OCR items:
        # first occurrence is free, each subsequent identical text counts as one extra duplicate.
        "ocr_duplicate_extra_count": int(ocr_duplicate_extra_count),
        "ocr_duplicate_cluster_count": int(ocr_duplicate_cluster_count),
        "ocr_duplicate_rate_by_items": round(
            ocr_duplicate_extra_count / len(non_empty_ocr_texts),
            4,
        )
        if non_empty_ocr_texts
        else 0.0,
        # Segment-level approximate duplicate metric:
        # lightly perturbed OCR outputs can still be treated as the same sentence.
        "segment_near_duplicate_extra_count": int(segment_near_duplicate_extra_count),
        "segment_near_duplicate_cluster_count": int(segment_near_duplicate_cluster_count),
        "segment_near_duplicate_rate": round(
            segment_near_duplicate_extra_count / len(prediction_lines),
            4,
        )
        if prediction_lines
        else 0.0,
        "segment_near_duplicate_rate_by_ocr_items": round(
            segment_near_duplicate_extra_count / len(non_empty_ocr_texts),
            4,
        )
        if non_empty_ocr_texts
        else 0.0,
        "clean_segment_count": len(clean_prediction_lines) if clean_prediction_lines else None,
        "clean_segment_near_duplicate_extra_count": int(clean_segment_near_duplicate_extra_count),
        "clean_segment_near_duplicate_cluster_count": int(clean_segment_near_duplicate_cluster_count),
        "clean_segment_near_duplicate_rate": round(
            clean_segment_near_duplicate_extra_count / len(clean_prediction_lines),
            4,
        )
        if clean_prediction_lines
        else None,
        "clean_segment_near_duplicate_rate_by_ocr_items": round(
            clean_segment_near_duplicate_extra_count / len(non_empty_ocr_texts),
            4,
        )
        if clean_prediction_lines and non_empty_ocr_texts
        else None,
        "mean_segment_conf": round(
            sum(float(seg.get("conf", 0.0)) for seg in segments) / len(segments),
            4,
        )
        if segments
        else 0.0,
        "durations_sec": perf.get("durations_sec", {}),
        "throughput": perf.get("throughput", {}),
        "ocr_backend_summary": perf.get("ocr_backend_summary", {}),
        "reference_used": False,
        "cer": None,
        "cer_final": None,
        "wer": None,
        "segment_sequence_error_rate": None,
        "dedup_reference_line_count": None,
        "dedup_prediction_line_count": None,
        "dedup_cer": None,
        "dedup_segment_sequence_error_rate": None,
        "wer_note": "Whitespace-token WER is weak for Chinese subtitles; segment_sequence_error_rate is more informative.",
    }

    if args.reference and args.reference.exists():
        reference_lines = _read_reference_lines(args.reference)
        reference_text = "\n".join(reference_lines)
        normalized_ref = _normalize_text(reference_text)
        ref_chars = list(normalized_ref)
        pred_chars = list(normalized_pred)
        char_dist = _edit_distance(ref_chars, pred_chars)
        clean_pred_chars = list(normalized_clean_pred)
        clean_char_dist = _edit_distance(ref_chars, clean_pred_chars)

        ref_words = _tokenize_words(reference_text)
        pred_words = _tokenize_words(predicted_text)
        word_dist = _edit_distance(ref_words, pred_words)
        line_dist = _edit_distance(
            [_normalize_text(line) for line in reference_lines],
            [_normalize_text(line) for line in prediction_lines],
        )

        dedup_ref_lines = _merge_adjacent_duplicate_lines(reference_lines)
        dedup_pred_lines = _merge_adjacent_duplicate_lines(prediction_lines)
        dedup_ref_text = "\n".join(dedup_ref_lines)
        dedup_pred_text = "\n".join(dedup_pred_lines)
        dedup_ref_chars = list(_normalize_text(dedup_ref_text))
        dedup_pred_chars = list(_normalize_text(dedup_pred_text))
        dedup_char_dist = _edit_distance(dedup_ref_chars, dedup_pred_chars)
        dedup_line_dist = _edit_distance(
            [_normalize_text(line) for line in dedup_ref_lines],
            [_normalize_text(line) for line in dedup_pred_lines],
        )

        evaluation["reference_used"] = True
        evaluation["reference_path"] = str(args.reference)
        evaluation["reference_char_count"] = len(ref_chars)
        evaluation["prediction_char_count"] = len(pred_chars)
        evaluation["cer"] = round(char_dist / len(ref_chars), 4) if ref_chars else None
        evaluation["clean_prediction_char_count"] = len(clean_pred_chars) if clean_prediction_lines else None
        evaluation["cer_final"] = (
            round(clean_char_dist / len(ref_chars), 4) if ref_chars and clean_prediction_lines else None
        )
        evaluation["wer"] = round(word_dist / len(ref_words), 4) if ref_words else None
        evaluation["segment_sequence_error_rate"] = (
            round(line_dist / len(reference_lines), 4) if reference_lines else None
        )
        evaluation["dedup_reference_line_count"] = len(dedup_ref_lines)
        evaluation["dedup_prediction_line_count"] = len(dedup_pred_lines)
        evaluation["dedup_cer"] = (
            round(dedup_char_dist / len(dedup_ref_chars), 4) if dedup_ref_chars else None
        )
        evaluation["dedup_segment_sequence_error_rate"] = (
            round(dedup_line_dist / len(dedup_ref_lines), 4) if dedup_ref_lines else None
        )

    output_text = json.dumps(evaluation, ensure_ascii=False, indent=2)
    print(output_text)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_text, encoding="utf-8")


if __name__ == "__main__":
    main()
