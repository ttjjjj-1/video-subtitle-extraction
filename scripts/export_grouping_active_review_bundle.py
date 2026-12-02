from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np


def _read_image(path: str) -> np.ndarray | None:
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def _crop(image: np.ndarray, bbox: dict, margin: int = 2) -> np.ndarray:
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, int(float(bbox.get("x1", 0))) - margin))
    y1 = max(0, min(h - 1, int(float(bbox.get("y1", 0))) - margin))
    x2 = max(0, min(w, int(float(bbox.get("x2", 0))) + margin))
    y2 = max(0, min(h, int(float(bbox.get("y2", 0))) + margin))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((48, 192, 3), dtype=np.uint8)
    return image[y1:y2, x1:x2]


def _render_crop(image: np.ndarray, out_h: int = 72, out_w: int = 320) -> np.ndarray:
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    scale = min(out_w / float(w), out_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    y0 = (out_h - nh) // 2
    x0 = (out_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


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


def _risk_item(ex: dict, threshold: float) -> tuple[float, str]:
    score = float(ex.get("model_score", 0.0))
    margin = abs(score - threshold)
    risk = 1.0 - min(1.0, margin / 0.5)
    reasons = []
    if margin <= 0.08:
        reasons.append("near_threshold")
    auto_label = str(ex.get("auto_label", ""))
    base_label = str(ex.get("base_label", ""))
    if base_label and auto_label and base_label != auto_label:
        risk += 0.2
        reasons.append("label_disagree")
    if float(ex.get("time_gap_sec", 0.0)) <= 1.0 and int(ex.get("text_distance", 0)) >= 4:
        risk += 0.15
        reasons.append("low_gap_high_text_dist")
    return min(1.5, risk), ",".join(reasons) if reasons else "near_boundary"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export active-learning review bundle from pair dataset + eval records.")
    parser.add_argument("--pairs", type=Path, required=True, help="grouping_pair_dataset(.json)")
    parser.add_argument("--eval", type=Path, required=True, help="grouping_siamese_gate_eval(.json)")
    parser.add_argument("--output-csv", type=Path, required=True, help="review_pairs.csv")
    parser.add_argument("--output-html-dir", type=Path, required=True, help="review_pairs_html dir")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--review-budget", type=int, default=300, help="max number of high-risk samples to export")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pair_payload = json.loads(args.pairs.read_text(encoding="utf-8"))
    eval_payload = json.loads(args.eval.read_text(encoding="utf-8"))
    pair_by_id = {str(ex["pair_id"]): ex for ex in pair_payload.get("examples", [])}

    candidates: list[dict] = []
    for rec in eval_payload.get("records", []):
        pair_id = str(rec.get("pair_id", ""))
        ex = pair_by_id.get(pair_id)
        if ex is None:
            continue
        pred = str(rec.get("pred", "bypass")).strip().lower()
        if pred == "bypass":
            continue
        left_text = str(ex.get("left_text", "") or "")
        right_text = str(ex.get("right_text", "") or "")
        row = {
            "pair_id": pair_id,
            "left_frame_path": str(ex.get("left_frame_path", "")),
            "right_frame_path": str(ex.get("right_frame_path", "")),
            "left_bbox": ex.get("left_bbox", {}) or {},
            "right_bbox": ex.get("right_bbox", {}) or {},
            "left_text": left_text,
            "right_text": right_text,
            "base_label": str(ex.get("label", "")),
            "auto_label": pred,
            "model_score": float(rec.get("score", 0.0)),
            "time_gap_sec": float(ex.get("time_gap_sec", 0.0)),
            "hash_distance": int(ex.get("hash_distance", 0)),
            "text_distance": _edit_distance(_norm_text(left_text), _norm_text(right_text)),
            "human_label": "",
        }
        risk, reason = _risk_item(row, args.threshold)
        row["risk_score"] = round(risk, 4)
        row["risk_reason"] = reason
        candidates.append(row)

    candidates.sort(key=lambda x: (-float(x["risk_score"]), abs(float(x["model_score"]) - args.threshold)))
    selected = candidates[: max(1, args.review_budget)]

    out_html_dir = args.output_html_dir
    img_dir = out_html_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    html_rows: list[str] = []
    csv_rows: list[dict] = []
    for idx, row in enumerate(selected, start=1):
        left_img = _read_image(row["left_frame_path"])
        right_img = _read_image(row["right_frame_path"])
        left = _render_crop(_crop(left_img, row["left_bbox"])) if left_img is not None else np.full((72, 320, 3), 240, dtype=np.uint8)
        right = _render_crop(_crop(right_img, row["right_bbox"])) if right_img is not None else np.full((72, 320, 3), 240, dtype=np.uint8)
        base = f"{idx:05d}"
        left_rel = f"images/{base}_left.jpg"
        right_rel = f"images/{base}_right.jpg"
        cv2.imwrite(str(out_html_dir / left_rel), left)
        cv2.imwrite(str(out_html_dir / right_rel), right)

        csv_rows.append(
            {
                "pair_id": row["pair_id"],
                "left_frame_path": row["left_frame_path"],
                "right_frame_path": row["right_frame_path"],
                "left_bbox": json.dumps(row["left_bbox"], ensure_ascii=False),
                "right_bbox": json.dumps(row["right_bbox"], ensure_ascii=False),
                "left_text": row["left_text"],
                "right_text": row["right_text"],
                "auto_label": row["auto_label"],
                "model_score": row["model_score"],
                "time_gap_sec": row["time_gap_sec"],
                "hash_distance": row["hash_distance"],
                "text_distance": row["text_distance"],
                "human_label": "",
                "risk_score": row["risk_score"],
                "risk_reason": row["risk_reason"],
            }
        )

        html_rows.append(
            "<tr>"
            f"<td>{idx}</td><td>{html.escape(row['pair_id'])}</td>"
            f"<td><img src=\"{left_rel}\" loading=\"lazy\"/></td>"
            f"<td><img src=\"{right_rel}\" loading=\"lazy\"/></td>"
            f"<td>{row['auto_label']}</td><td>{row['model_score']:.4f}</td>"
            f"<td>{row['risk_score']:.4f}</td><td>{html.escape(row['risk_reason'])}</td>"
            "<td>same / different</td></tr>"
        )

    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id",
                "left_frame_path",
                "right_frame_path",
                "left_bbox",
                "right_bbox",
                "left_text",
                "right_text",
                "auto_label",
                "model_score",
                "time_gap_sec",
                "hash_distance",
                "text_distance",
                "human_label",
                "risk_score",
                "risk_reason",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    html_text = (
        "<!doctype html><html><head><meta charset='utf-8'/>"
        "<title>Active Review Pairs</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:16px;}table{border-collapse:collapse;width:100%;font-size:12px;}th,td{border:1px solid #ddd;padding:6px;}thead th{position:sticky;top:0;background:#fafafa;}img{width:320px;height:72px;object-fit:contain;background:#fff;}</style>"
        "</head><body>"
        f"<h1>Active Review Pairs ({len(csv_rows)})</h1>"
        "<p>已按风险排序。仅需复核并填写 human_label（same/different）。</p>"
        "<table><thead><tr><th>#</th><th>pair_id</th><th>left</th><th>right</th><th>auto_label</th><th>model_score</th><th>risk_score</th><th>risk_reason</th><th>human_label</th></tr></thead><tbody>"
        + "".join(html_rows)
        + "</tbody></table></body></html>"
    )
    (out_html_dir / "index.html").write_text(html_text, encoding="utf-8")
    print(f"review_csv={args.output_csv}")
    print(f"review_html={(out_html_dir / 'index.html')}")
    print(f"selected_count={len(csv_rows)}")


if __name__ == "__main__":
    main()
