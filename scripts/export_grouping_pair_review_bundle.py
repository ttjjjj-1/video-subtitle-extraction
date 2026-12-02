from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _norm_text(text: str) -> str:
    return "".join(str(text).strip().split())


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


def _parse_bbox(raw: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw, dict):
        try:
            return (float(raw["x1"]), float(raw["y1"]), float(raw["x2"]), float(raw["y2"]))
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        try:
            return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
        except (TypeError, ValueError):
            return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            obj = json.loads(s)
            return _parse_bbox(obj)
        except json.JSONDecodeError:
            nums = re.findall(r"-?\d+(?:\.\d+)?", s)
            if len(nums) >= 4:
                try:
                    return (float(nums[0]), float(nums[1]), float(nums[2]), float(nums[3]))
                except ValueError:
                    return None
    return None


def _safe_pair_id(pair_id: str, used: set[str]) -> str:
    base = re.sub(r'[<>:"/\\|?*\s]+', "_", pair_id.strip())
    base = re.sub(r"_+", "_", base).strip("._")
    if not base:
        base = "pair"
    if len(base) > 80:
        base = base[:80].rstrip("._")
    digest = hashlib.md5(pair_id.encode("utf-8")).hexdigest()[:8]
    cand = f"{base}_{digest}"
    if cand not in used:
        used.add(cand)
        return cand
    idx = 2
    while True:
        c2 = f"{cand}_{idx}"
        if c2 not in used:
            used.add(c2)
            return c2
        idx += 1


def _read_image(path: str) -> np.ndarray | None:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def _write_image(path: Path, image: np.ndarray) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(path.suffix.lower() or ".jpg", image)
        if not ok:
            return False
        buf.tofile(str(path))
        return path.exists() and path.stat().st_size > 0
    except OSError:
        return False


def _crop_with_padding(image: np.ndarray, bbox_xyxy: tuple[float, float, float, float], padding: int) -> np.ndarray | None:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1i = int(np.floor(x1)) - padding
    y1i = int(np.floor(y1)) - padding
    x2i = int(np.ceil(x2)) + padding
    y2i = int(np.ceil(y2)) + padding
    x1i = max(0, min(w, x1i))
    y1i = max(0, min(h, y1i))
    x2i = max(0, min(w, x2i))
    y2i = max(0, min(h, y2i))
    if x2i <= x1i or y2i <= y1i:
        return None
    crop = image[y1i:y2i, x1i:x2i]
    if crop.size == 0:
        return None
    return crop


def _heuristic_score(ex: dict, hash_max: int = 48) -> float:
    normalized_hash = 1.0 - min(1.0, float(ex.get("hash_distance", 0)) / max(hash_max, 1))
    return round((float(ex.get("iou", 0.0)) * 0.65) + (normalized_hash * 0.35), 4)


def _priority(risk_score: float) -> str:
    if risk_score >= 0.85:
        return "high"
    if risk_score >= 0.6:
        return "medium"
    return "low"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export compact review HTML + CSV bundle from pair dataset.")
    parser.add_argument("--input", type=Path, required=True, help="grouping_pair_dataset.json")
    parser.add_argument("--eval", type=Path, default=None, help="optional gate eval json for suggested_label/model_score/risk")
    parser.add_argument("--output-csv", type=Path, required=True, help="legacy review_pairs.csv path")
    parser.add_argument("--output-html-dir", type=Path, required=True, help="review_pairs_html dir")
    parser.add_argument("--review-budget", type=int, default=0, help="0 means all; otherwise export top-N by risk order")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--export-crops", action="store_true", default=True)
    parser.add_argument("--no-export-crops", action="store_false", dest="export_crops")
    parser.add_argument("--crop-padding", type=int, default=4)
    parser.add_argument("--crop-max-width", type=int, default=520)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pair_payload = json.loads(args.input.read_text(encoding="utf-8"))
    examples = list(pair_payload.get("examples", []))
    eval_by_id: dict[str, dict] = {}
    if args.eval is not None and args.eval.exists():
        eval_payload = json.loads(args.eval.read_text(encoding="utf-8"))
        eval_by_id = {str(r.get("pair_id", "")): r for r in eval_payload.get("records", [])}

    merged: list[dict] = []
    for ex in examples:
        pair_id = str(ex.get("pair_id", ""))
        ev = eval_by_id.get(pair_id, {})
        model_score = float(ev.get("score", _heuristic_score(ex)))
        suggested = str(ev.get("pred", "")).strip().lower()
        if not suggested:
            suggested = "same" if model_score >= args.threshold else "different"
        auto_label = str(ex.get("label", "")).strip().lower() or suggested
        risk_score = 1.0 - min(1.0, abs(model_score - args.threshold) / 0.5)
        risk_reason = "near_threshold"
        if auto_label != suggested:
            risk_score += 0.2
            risk_reason = "auto_vs_model_disagree"
        left_text = str(ex.get("left_text", "") or "")
        right_text = str(ex.get("right_text", "") or "")
        text_distance = _edit_distance(_norm_text(left_text), _norm_text(right_text))
        merged.append(
            {
                "#": 0,
                "pair_id": pair_id,
                "left_frame_path": str(ex.get("left_frame_path", "")),
                "right_frame_path": str(ex.get("right_frame_path", "")),
                "left_bbox_raw": ex.get("left_bbox"),
                "right_bbox_raw": ex.get("right_bbox"),
                "left_text": left_text,
                "right_text": right_text,
                "left_conf": ex.get("left_conf", ""),
                "right_conf": ex.get("right_conf", ""),
                "auto_label": auto_label,
                "suggested_label": suggested,
                "model_score": round(model_score, 4),
                "time_gap_sec": ex.get("time_gap_sec", 0.0),
                "hash_distance": ex.get("hash_distance", 0),
                "text_distance": text_distance,
                "risk_score": round(risk_score, 4),
                "risk_reason": risk_reason,
                "priority": _priority(risk_score),
            }
        )

    prio_rank = {"high": 0, "medium": 1, "low": 2}
    merged.sort(
        key=lambda x: (
            prio_rank.get(str(x["priority"]), 3),
            -float(x["risk_score"]),
            abs(float(x["model_score"]) - args.threshold),
        )
    )
    selected = merged[: args.review_budget] if args.review_budget > 0 else merged
    for idx, item in enumerate(selected, start=1):
        item["#"] = idx

    out_dir = args.output_html_dir
    crops_dir = out_dir / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.export_crops:
        crops_dir.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    csv_all_path = args.output_csv.parent / "review_pairs_all.csv"
    csv_template_path = args.output_csv.parent / "review_pairs_labeled_template.csv"
    csv_legacy_path = args.output_csv

    debug_rows: list[dict] = []
    html_rows: list[str] = []
    csv_all_rows: list[dict] = []

    missing_frame_count = 0
    invalid_bbox_count = 0
    read_failed_count = 0
    empty_crop_count = 0
    crop_image_count = 0
    missing_crop_file_count = 0
    broken_img_ref_count = 0

    used_names: set[str] = set()
    for item in selected:
        pair_id = item["pair_id"]
        safe_id = _safe_pair_id(pair_id, used_names)

        left_bbox = _parse_bbox(item["left_bbox_raw"])
        right_bbox = _parse_bbox(item["right_bbox_raw"])
        left_bbox_repr = json.dumps(item["left_bbox_raw"], ensure_ascii=False) if item["left_bbox_raw"] is not None else ""
        right_bbox_repr = json.dumps(item["right_bbox_raw"], ensure_ascii=False) if item["right_bbox_raw"] is not None else ""

        left_img_src = ""
        right_img_src = ""
        left_status = ""
        right_status = ""
        left_crop_abs = ""
        right_crop_abs = ""

        if not args.export_crops:
            left_status = "crop_export_disabled"
            right_status = "crop_export_disabled"
        else:
            left_frame = Path(item["left_frame_path"])
            if not left_frame.exists():
                missing_frame_count += 1
                left_status = "missing_frame"
            else:
                left_img = _read_image(str(left_frame))
                if left_img is None:
                    read_failed_count += 1
                    left_status = "read_failed"
                elif left_bbox is None:
                    invalid_bbox_count += 1
                    left_status = "invalid_bbox"
                else:
                    left_crop = _crop_with_padding(left_img, left_bbox, args.crop_padding)
                    if left_crop is None:
                        empty_crop_count += 1
                        left_status = "empty_crop"
                    else:
                        left_abs_path = crops_dir / f"{safe_id}_left.jpg"
                        if _write_image(left_abs_path, left_crop):
                            left_crop_abs = str(left_abs_path)
                            left_img_src = left_abs_path.relative_to(out_dir).as_posix()
                            crop_image_count += 1
                        else:
                            read_failed_count += 1
                            left_status = "read_failed"

            right_frame = Path(item["right_frame_path"])
            if not right_frame.exists():
                missing_frame_count += 1
                right_status = "missing_frame"
            else:
                right_img = _read_image(str(right_frame))
                if right_img is None:
                    read_failed_count += 1
                    right_status = "read_failed"
                elif right_bbox is None:
                    invalid_bbox_count += 1
                    right_status = "invalid_bbox"
                else:
                    right_crop = _crop_with_padding(right_img, right_bbox, args.crop_padding)
                    if right_crop is None:
                        empty_crop_count += 1
                        right_status = "empty_crop"
                    else:
                        right_abs_path = crops_dir / f"{safe_id}_right.jpg"
                        if _write_image(right_abs_path, right_crop):
                            right_crop_abs = str(right_abs_path)
                            right_img_src = right_abs_path.relative_to(out_dir).as_posix()
                            crop_image_count += 1
                        else:
                            read_failed_count += 1
                            right_status = "read_failed"

        if left_img_src and (not (out_dir / left_img_src).exists() or (out_dir / left_img_src).stat().st_size <= 0):
            broken_img_ref_count += 1
            missing_crop_file_count += 1
            left_img_src = ""
            left_status = "missing_crop_file"
        if right_img_src and (not (out_dir / right_img_src).exists() or (out_dir / right_img_src).stat().st_size <= 0):
            broken_img_ref_count += 1
            missing_crop_file_count += 1
            right_img_src = ""
            right_status = "missing_crop_file"

        debug_rows.append(
            {
                "pair_id": pair_id,
                "side": "left",
                "frame_path": item["left_frame_path"],
                "bbox": left_bbox_repr,
                "crop_abs_path": left_crop_abs,
                "crop_rel_src": left_img_src,
                "crop_exists": str(bool(left_img_src and (out_dir / left_img_src).exists())).lower(),
                "crop_size_bytes": int((out_dir / left_img_src).stat().st_size) if left_img_src and (out_dir / left_img_src).exists() else 0,
                "html_ref_exists": str(bool(left_img_src and (out_dir / left_img_src).exists())).lower(),
                "error_reason": left_status,
            }
        )
        debug_rows.append(
            {
                "pair_id": pair_id,
                "side": "right",
                "frame_path": item["right_frame_path"],
                "bbox": right_bbox_repr,
                "crop_abs_path": right_crop_abs,
                "crop_rel_src": right_img_src,
                "crop_exists": str(bool(right_img_src and (out_dir / right_img_src).exists())).lower(),
                "crop_size_bytes": int((out_dir / right_img_src).stat().st_size) if right_img_src and (out_dir / right_img_src).exists() else 0,
                "html_ref_exists": str(bool(right_img_src and (out_dir / right_img_src).exists())).lower(),
                "error_reason": right_status,
            }
        )

        row_all = {
            "#": item["#"],
            "pair_id": pair_id,
            "left_frame_path": item["left_frame_path"],
            "right_frame_path": item["right_frame_path"],
            "left_bbox": left_bbox_repr,
            "right_bbox": right_bbox_repr,
            "left_text": item["left_text"],
            "right_text": item["right_text"],
            "auto_label": item["auto_label"],
            "suggested_label": item["suggested_label"],
            "model_score": item["model_score"],
            "risk_score": item["risk_score"],
            "risk_reason": item["risk_reason"],
            "priority": item["priority"],
            "time_gap_sec": item["time_gap_sec"],
            "hash_distance": item["hash_distance"],
            "text_distance": item["text_distance"],
            "left_conf": item["left_conf"],
            "right_conf": item["right_conf"],
            "human_label": "",
            "note": "",
        }
        csv_all_rows.append(row_all)

        def _img_or_status(src: str, status: str) -> str:
            if src:
                return f'<img src="{src}" loading="lazy" />'
            return f'<div class="status">{html.escape(status or "missing_crop_file")}</div>'

        details_html = (
            "<details><summary>详情</summary>"
            f"<div><b>auto_label:</b> {html.escape(str(item['auto_label']))}</div>"
            f"<div><b>suggested_label:</b> {html.escape(str(item['suggested_label']))}</div>"
            f"<div><b>model_score:</b> {item['model_score']}</div>"
            f"<div><b>risk_score:</b> {item['risk_score']}</div>"
            f"<div><b>risk_reason:</b> {html.escape(str(item['risk_reason']))}</div>"
            f"<div><b>left_frame_path:</b> <small>{html.escape(item['left_frame_path'])}</small></div>"
            f"<div><b>right_frame_path:</b> <small>{html.escape(item['right_frame_path'])}</small></div>"
            f"<div><b>left_bbox:</b> <small>{html.escape(left_bbox_repr)}</small></div>"
            f"<div><b>right_bbox:</b> <small>{html.escape(right_bbox_repr)}</small></div>"
            f"<div><b>hash_distance:</b> {item['hash_distance']}</div>"
            f"<div><b>text_distance:</b> {item['text_distance']}</div>"
            f"<div><b>time_gap_sec:</b> {item['time_gap_sec']}</div>"
            f"<div><b>left_conf:</b> {item['left_conf']}</div>"
            f"<div><b>right_conf:</b> {item['right_conf']}</div>"
            "</details>"
        )

        html_rows.append(
            "<tr>"
            f"<td>{item['#']}</td>"
            f"<td>{html.escape(pair_id)}{details_html}</td>"
            f"<td>{_img_or_status(left_img_src, left_status)}</td>"
            f"<td>{_img_or_status(right_img_src, right_status)}</td>"
            "<td>请在 review_pairs_labeled_template.csv 填 human_label: same / different / uncertain</td>"
            "</tr>"
        )

    # spot-check first 20 img refs
    checked = 0
    for dbg in debug_rows:
        src = str(dbg.get("crop_rel_src", "")).strip()
        if not src:
            continue
        checked += 1
        ok = (out_dir / src).exists()
        dbg["html_ref_exists"] = str(ok).lower()
        if not ok:
            print(f"WARNING: broken img ref pair={dbg.get('pair_id','')} side={dbg.get('side','')} src={src}")
            broken_img_ref_count += 1
        if checked >= 20:
            break

    # write CSVs
    with csv_all_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "#",
                "pair_id",
                "left_frame_path",
                "right_frame_path",
                "left_bbox",
                "right_bbox",
                "left_text",
                "right_text",
                "auto_label",
                "suggested_label",
                "model_score",
                "risk_score",
                "risk_reason",
                "priority",
                "time_gap_sec",
                "hash_distance",
                "text_distance",
                "left_conf",
                "right_conf",
                "human_label",
                "note",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_all_rows)

    with csv_template_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["#", "pair_id", "human_label", "note"])
        writer.writeheader()
        for row in csv_all_rows:
            writer.writerow({"#": row["#"], "pair_id": row["pair_id"], "human_label": "", "note": ""})

    # legacy compatibility
    with csv_legacy_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "#",
                "pair_id",
                "left_frame_path",
                "right_frame_path",
                "left_bbox",
                "right_bbox",
                "left_text",
                "right_text",
                "auto_label",
                "suggested_label",
                "model_score",
                "risk_score",
                "risk_reason",
                "priority",
                "time_gap_sec",
                "hash_distance",
                "text_distance",
                "left_conf",
                "right_conf",
                "human_label",
                "note",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_all_rows)

    total_pairs = len(examples)
    need_review_count = len(selected)
    high_priority_count = sum(1 for x in selected if x["priority"] == "high")
    medium_priority_count = sum(1 for x in selected if x["priority"] == "medium")
    low_priority_count = sum(1 for x in selected if x["priority"] == "low")

    html_text = (
        "<!doctype html><html><head><meta charset='utf-8'/>"
        "<title>Review Pairs</title>"
        "<style>"
        "body{font-family:Segoe UI,Arial,sans-serif;margin:16px;}"
        "table{border-collapse:collapse;width:100%;font-size:12px;}"
        "th,td{border:1px solid #ddd;padding:6px;vertical-align:top;}"
        "thead th{position:sticky;top:0;background:#fafafa;}"
        f"img{{max-width:{max(120, args.crop_max_width)}px;height:auto;display:block;background:#fff;}}"
        ".status{color:#b00020;font-weight:600;}"
        "details{margin-top:6px;}"
        "</style></head><body>"
        "<h1>Review Pairs</h1>"
        "<p>本页面仅用于查看图片，请在 review_pairs_labeled_template.csv 中填写 human_label。可填写 same / different / uncertain，留空表示不修改自动标签。</p>"
        "<ul>"
        f"<li>total_pairs: {total_pairs}</li>"
        f"<li>need_review_count: {need_review_count}</li>"
        f"<li>high_priority_count: {high_priority_count}</li>"
        f"<li>medium_priority_count: {medium_priority_count}</li>"
        f"<li>low_priority_count: {low_priority_count}</li>"
        f"<li>crop_image_count: {crop_image_count}</li>"
        f"<li>broken_img_ref_count: {broken_img_ref_count}</li>"
        f"<li>missing_crop_file_count: {missing_crop_file_count}</li>"
        f"<li>missing_frame_count: {missing_frame_count}</li>"
        f"<li>invalid_bbox_count: {invalid_bbox_count}</li>"
        f"<li>read_failed_count: {read_failed_count}</li>"
        f"<li>empty_crop_count: {empty_crop_count}</li>"
        "</ul>"
        "<table><thead><tr>"
        "<th>#</th><th>pair_id</th><th>left crop</th><th>right crop</th><th>human_label</th>"
        "</tr></thead><tbody>"
        + "".join(html_rows)
        + "</tbody></table></body></html>"
    )
    html_path = out_dir / "index.html"
    html_path.write_text(html_text, encoding="utf-8")

    debug_path = out_dir / "img_debug.csv"
    with debug_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id",
                "side",
                "frame_path",
                "bbox",
                "crop_abs_path",
                "crop_rel_src",
                "crop_exists",
                "crop_size_bytes",
                "html_ref_exists",
                "error_reason",
            ],
        )
        writer.writeheader()
        writer.writerows(debug_rows)

    stats_payload = {
        "total_pairs": total_pairs,
        "need_review_count": need_review_count,
        "high_priority_count": high_priority_count,
        "medium_priority_count": medium_priority_count,
        "low_priority_count": low_priority_count,
        "exported_pair_count": need_review_count,
        "crop_image_count": crop_image_count,
        "broken_img_ref_count": broken_img_ref_count,
        "missing_crop_file_count": missing_crop_file_count,
        "missing_frame_count": missing_frame_count,
        "invalid_bbox_count": invalid_bbox_count,
        "read_failed_count": read_failed_count,
        "empty_crop_count": empty_crop_count,
        "html_visible_columns": ["#", "pair_id", "left crop", "right crop", "human_label"],
        "hidden_detail_fields": [
            "auto_label",
            "suggested_label",
            "model_score",
            "risk_score",
            "risk_reason",
            "left_frame_path",
            "right_frame_path",
            "left_bbox",
            "right_bbox",
            "hash_distance",
            "text_distance",
            "time_gap_sec",
            "left_conf",
            "right_conf",
        ],
        "csv_all_path": str(csv_all_path),
        "csv_labeled_template_path": str(csv_template_path),
        "csv_legacy_path": str(csv_legacy_path),
        "html_path": str(html_path),
        "csv_path": str(csv_legacy_path),
    }
    stats_path = out_dir / "export_stats.json"
    stats_path.write_text(json.dumps(stats_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"review_csv={csv_legacy_path}")
    print(f"review_csv_all={csv_all_path}")
    print(f"review_csv_template={csv_template_path}")
    print(f"review_html={html_path}")
    print(f"export_stats={stats_path}")
    print(f"img_debug={debug_path}")
    print(f"exported_pair_count={need_review_count}")


if __name__ == "__main__":
    main()
