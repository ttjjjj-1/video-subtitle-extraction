from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate grouping over-split and boundary errors from manual segment review.")
    parser.add_argument(
        "--review-csv",
        type=Path,
        default=Path("outputs/siamese_scoreonly/segment_gold_review.csv"),
        help="segment_gold_review.csv (fallback when gold-json not provided)",
    )
    parser.add_argument(
        "--gold-json",
        type=Path,
        default=None,
        help="grouping_segment_gold.json (preferred). If provided, uses gold boundaries from this file.",
    )
    parser.add_argument(
        "--episode",
        type=str,
        help="Episode name used to derive default groups.json and ocr.json paths",
    )
    parser.add_argument(
        "--groups-json",
        type=Path,
        default=None,
        help="optional groups.json for conf/text enrichment",
    )
    parser.add_argument(
        "--ocr-json",
        type=Path,
        default=None,
        help="optional ocr.json for text/conf enrichment",
    )
    parser.add_argument(
        "--output-details-csv",
        type=Path,
        default=Path("outputs/siamese_scoreonly/grouping_boundary_error_details.csv"),
    )
    parser.add_argument(
        "--output-metrics-json",
        type=Path,
        default=Path("outputs/siamese_scoreonly/grouping_boundary_error_metrics.json"),
    )
    parser.add_argument(
        "--output-metrics-md",
        type=Path,
        default=Path("outputs/siamese_scoreonly/grouping_boundary_error_metrics.md"),
    )
    return parser.parse_args()


def _norm_action(raw: str) -> str:
    s = str(raw or "").strip().lower()
    if s == "":
        return ""
    if s in {"keep"}:
        return "keep"
    if s in {"adjust", "update_range"}:
        return "adjust"
    if s in {"drop"}:
        return "drop"
    if s in {"uncertain", "u"}:
        return "uncertain"
    return s


def _frame_num(frame_id: str) -> int | None:
    s = str(frame_id or "").strip()
    if not s:
        return None
    m = re.search(r"(\d+)$", s)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _safe_div(n: float, d: float) -> float:
    if d <= 0:
        return 0.0
    return round(float(n) / float(d), 6)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_gold_rows_from_json(gold_json_path: Path) -> list[dict]:
    payload = _read_json(gold_json_path)
    rows: list[dict] = []
    # schema A: {segments:[...]}
    if isinstance(payload.get("segments"), list):
        for seg in payload["segments"]:
            gid = str(
                seg.get("original_group_id")
                or seg.get("source_group_id")
                or seg.get("group_id")
                or ""
            ).strip()
            if not gid:
                continue
            # Preferred: user-edited original_* fields as gold boundary
            gs = str(seg.get("original_start_frame_id", "")).strip()
            ge = str(seg.get("original_end_frame_id", "")).strip()
            # Fallback fields
            if not gs:
                gs = str(seg.get("human_start_frame_id", "")).strip() or str(seg.get("start_frame_id", "")).strip()
            if not ge:
                ge = str(seg.get("human_end_frame_id", "")).strip() or str(seg.get("end_frame_id", "")).strip()
            rows.append(
                {
                    "segment_id": str(seg.get("segment_id", "")).strip(),
                    "original_group_id": gid,
                    "action": str(seg.get("action", "keep")).strip().lower() or "keep",
                    "gold_start_frame_id": gs,
                    "gold_end_frame_id": ge,
                    "note": str(seg.get("note", "")).strip(),
                }
            )
        return rows

    # schema B: {rows:[...]} or top-level list-like containers
    for key in ("rows", "items", "data"):
        if isinstance(payload.get(key), list):
            for seg in payload[key]:
                gid = str(seg.get("original_group_id") or seg.get("source_group_id") or seg.get("group_id") or "").strip()
                if not gid:
                    continue
                gs = str(seg.get("original_start_frame_id", "")).strip() or str(seg.get("start_frame_id", "")).strip()
                ge = str(seg.get("original_end_frame_id", "")).strip() or str(seg.get("end_frame_id", "")).strip()
                rows.append(
                    {
                        "segment_id": str(seg.get("segment_id", "")).strip(),
                        "original_group_id": gid,
                        "action": str(seg.get("action", "keep")).strip().lower() or "keep",
                        "gold_start_frame_id": gs,
                        "gold_end_frame_id": ge,
                        "note": str(seg.get("note", "")).strip(),
                    }
                )
            return rows
    return rows


def main() -> None:
    args = parse_args()
    if args.gold_json is None and not args.review_csv.exists():
        raise FileNotFoundError(f"Missing review csv: {args.review_csv}")
    if args.episode:
        if args.groups_json is None:
            args.groups_json = Path("outputs") / args.episode / "groups.json"
        if args.ocr_json is None:
            args.ocr_json = Path("outputs") / args.episode / "ocr.json"

    group_conf: dict[str, float] = {}
    group_text: dict[str, str] = {}
    if args.groups_json is not None and args.groups_json.exists():
        groups = _read_json(args.groups_json).get("groups", [])
        for g in groups:
            gid = str(g.get("group_id", ""))
            group_conf[gid] = float(g.get("mean_conf", 0.0))
    if args.ocr_json is not None and args.ocr_json.exists():
        ocr_items = _read_json(args.ocr_json).get("items", [])
        for item in ocr_items:
            gid = str(item.get("group_id", ""))
            if gid and gid not in group_text:
                group_text[gid] = str(item.get("text", ""))
            if gid and gid in group_conf and float(item.get("score", 0.0)) > 0:
                group_conf[gid] = float(item.get("score", 0.0))

    # prediction groups map
    pred_groups: dict[str, tuple[str, str]] = {}
    if args.groups_json is not None and args.groups_json.exists():
        groups = _read_json(args.groups_json).get("groups", [])
        for g in groups:
            gid = str(g.get("group_id", "")).strip()
            fids = list(g.get("frame_ids", []))
            if gid and fids:
                pred_groups[gid] = (str(fids[0]), str(fids[-1]))

    total_pred_segments = 0
    keep_count = 0
    adjust_count = 0
    drop_count = 0
    uncertain_count = 0
    blank_action_count = 0

    boundary_adjust_count = 0
    boundary_exact_count = 0
    valid_kept_segments = 0

    total_extra_frames = 0
    total_missing_frames = 0
    total_absolute_boundary_error = 0
    adjusted_absolute_sum = 0
    adjusted_count = 0
    max_absolute_boundary_error = 0
    max_extra_frames_single_segment = 0
    max_missing_frames_single_segment = 0

    detail_rows: list[dict] = []

    review_rows: list[dict] = []
    if args.gold_json is not None and args.gold_json.exists():
        review_rows = _load_gold_rows_from_json(args.gold_json)
    else:
        with args.review_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                review_rows.append(
                    {
                        "segment_id": str(row.get("segment_id", "")).strip(),
                        "original_group_id": str(row.get("original_group_id", "")).strip(),
                        "action": str(row.get("action", "")),
                        "gold_start_frame_id": str(row.get("human_start_frame_id", "")).strip()
                        or str(row.get("original_start_frame_id", "")).strip(),
                        "gold_end_frame_id": str(row.get("human_end_frame_id", "")).strip()
                        or str(row.get("original_end_frame_id", "")).strip(),
                        "note": str(row.get("note", "")).strip(),
                    }
                )

    for row in review_rows:
            seg_id = str(row.get("segment_id", "")).strip()
            gid = str(row.get("original_group_id", "")).strip()
            if not gid:
                continue
            total_pred_segments += 1

            action_raw = str(row.get("action", ""))
            action = _norm_action(action_raw)

            if action == "":
                blank_action_count += 1
            elif action == "uncertain":
                uncertain_count += 1
            elif action == "drop":
                drop_count += 1
            elif action == "keep":
                keep_count += 1
            elif action == "adjust":
                adjust_count += 1
            else:
                # unknown actions counted as uncertain
                uncertain_count += 1
                action = "uncertain"

            pred_s, pred_e = pred_groups.get(gid, ("", ""))
            orig_s = pred_s
            orig_e = pred_e
            hum_s = str(row.get("gold_start_frame_id", "")).strip()
            hum_e = str(row.get("gold_end_frame_id", "")).strip()

            # For keep/adjust, if human boundary is blank use original boundary.
            if action in {"keep", "adjust"}:
                valid_kept_segments += 1
                hs = hum_s or orig_s
                he = hum_e or orig_e
                osn = _frame_num(orig_s)
                oen = _frame_num(orig_e)
                hsn = _frame_num(hs)
                hen = _frame_num(he)

                start_delta = 0
                end_delta = 0
                extra_left = 0
                missing_left = 0
                extra_right = 0
                missing_right = 0

                if osn is not None and hsn is not None:
                    start_delta = osn - hsn
                    extra_left = max(0, hsn - osn)
                    missing_left = max(0, osn - hsn)
                if oen is not None and hen is not None:
                    end_delta = oen - hen
                    extra_right = max(0, oen - hen)
                    missing_right = max(0, hen - oen)

                extra_cnt = extra_left + extra_right
                missing_cnt = missing_left + missing_right
                abs_err = abs(start_delta) + abs(end_delta)

                if start_delta != 0 or end_delta != 0:
                    boundary_adjust_count += 1
                    adjusted_count += 1
                    adjusted_absolute_sum += abs_err
                else:
                    boundary_exact_count += 1

                total_extra_frames += extra_cnt
                total_missing_frames += missing_cnt
                total_absolute_boundary_error += abs_err
                max_absolute_boundary_error = max(max_absolute_boundary_error, abs_err)
                max_extra_frames_single_segment = max(max_extra_frames_single_segment, extra_cnt)
                max_missing_frames_single_segment = max(max_missing_frames_single_segment, missing_cnt)
            else:
                start_delta = 0
                end_delta = 0
                extra_left = 0
                extra_right = 0
                missing_left = 0
                missing_right = 0
                extra_cnt = 0
                missing_cnt = 0
                abs_err = 0

            detail_rows.append(
                {
                    "segment_id": seg_id,
                    "action": action if action else "",
                    "original_start_frame_id": orig_s,
                    "original_end_frame_id": orig_e,
                    "human_start_frame_id": hum_s,
                    "human_end_frame_id": hum_e,
                    "start_delta": start_delta,
                    "end_delta": end_delta,
                    "extra_left_frames": extra_left,
                    "extra_right_frames": extra_right,
                    "missing_left_frames": missing_left,
                    "missing_right_frames": missing_right,
                    "extra_frame_count": extra_cnt,
                    "missing_frame_count": missing_cnt,
                    "absolute_boundary_error": abs_err,
                    "text": group_text.get(gid, ""),
                    "conf": round(group_conf.get(gid, 0.0), 4),
                    "note": str(row.get("note", "")).strip(),
                }
            )

    over_split_count = drop_count
    kept_gold_segments = valid_kept_segments
    metrics = {
        "review_csv": str(args.review_csv),
        "gold_json": str(args.gold_json) if args.gold_json is not None else "",
        "total_pred_segments": total_pred_segments,
        "keep_count": keep_count,
        "adjust_count": adjust_count,
        "drop_count": drop_count,
        "uncertain_count": uncertain_count,
        "blank_action_count": blank_action_count,
        "valid_kept_segments": valid_kept_segments,
        "kept_gold_segments": kept_gold_segments,
        "over_split_count": over_split_count,
        "over_split_rate_by_pred": _safe_div(over_split_count, total_pred_segments),
        "over_split_rate_by_gold": _safe_div(over_split_count, kept_gold_segments),
        "boundary_adjust_count": boundary_adjust_count,
        "boundary_exact_count": boundary_exact_count,
        "boundary_adjust_rate_by_kept": _safe_div(boundary_adjust_count, valid_kept_segments),
        "total_extra_frames": total_extra_frames,
        "total_missing_frames": total_missing_frames,
        "total_absolute_boundary_error": total_absolute_boundary_error,
        "mean_absolute_boundary_error_per_kept_segment": _safe_div(total_absolute_boundary_error, valid_kept_segments),
        "mean_absolute_boundary_error_per_adjusted_segment": _safe_div(adjusted_absolute_sum, adjusted_count),
        "max_absolute_boundary_error": max_absolute_boundary_error,
        "max_extra_frames_single_segment": max_extra_frames_single_segment,
        "max_missing_frames_single_segment": max_missing_frames_single_segment,
        "over_merge_count": "not_measured",
        "over_merge_note": "Current annotation only supports drop and boundary adjustment. Over-merge requires split annotations or gold segment mapping.",
    }

    args.output_details_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_details_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "segment_id",
                "action",
                "original_start_frame_id",
                "original_end_frame_id",
                "human_start_frame_id",
                "human_end_frame_id",
                "start_delta",
                "end_delta",
                "extra_left_frames",
                "extra_right_frames",
                "missing_left_frames",
                "missing_right_frames",
                "extra_frame_count",
                "missing_frame_count",
                "absolute_boundary_error",
                "text",
                "conf",
                "note",
            ],
        )
        writer.writeheader()
        writer.writerows(detail_rows)

    args.output_metrics_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_metrics_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Grouping Boundary Error Metrics",
        "",
        f"- review_csv: `{args.review_csv}`",
        f"- total_pred_segments: **{total_pred_segments}**",
        f"- keep_count: **{keep_count}**",
        f"- adjust_count: **{adjust_count}**",
        f"- drop_count: **{drop_count}**",
        f"- uncertain_count: **{uncertain_count}**",
        f"- valid_kept_segments: **{valid_kept_segments}**",
        "",
        "## Over-Split (Drop-Based)",
        "- action=drop 表示误拆或重复短段。",
        f"- over_split_count: **{over_split_count}**",
        f"- over_split_rate_by_pred: **{metrics['over_split_rate_by_pred']}**",
        f"- over_split_rate_by_gold: **{metrics['over_split_rate_by_gold']}**",
        "",
        "## Boundary Deviation",
        f"- boundary_adjust_count: **{boundary_adjust_count}**",
        f"- boundary_exact_count: **{boundary_exact_count}**",
        f"- boundary_adjust_rate_by_kept: **{metrics['boundary_adjust_rate_by_kept']}**",
        f"- total_extra_frames: **{total_extra_frames}**",
        f"- total_missing_frames: **{total_missing_frames}**",
        f"- total_absolute_boundary_error: **{total_absolute_boundary_error}**",
        f"- mean_absolute_boundary_error_per_kept_segment: **{metrics['mean_absolute_boundary_error_per_kept_segment']}**",
        f"- mean_absolute_boundary_error_per_adjusted_segment: **{metrics['mean_absolute_boundary_error_per_adjusted_segment']}**",
        f"- max_absolute_boundary_error: **{max_absolute_boundary_error}**",
        f"- max_extra_frames_single_segment: **{max_extra_frames_single_segment}**",
        f"- max_missing_frames_single_segment: **{max_missing_frames_single_segment}**",
        "",
        "## Over-Merge",
        "- 本轮人工标准主要评估误拆与边界偏差。",
        "- 当前标注未提供 split 或一对多 gold 映射，因此不直接计算误并率。",
        f"- over_merge_count: **{metrics['over_merge_count']}**",
        f"- over_merge_note: {metrics['over_merge_note']}",
    ]
    args.output_metrics_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_metrics_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(str(args.output_details_csv))
    print(str(args.output_metrics_json))
    print(str(args.output_metrics_md))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
