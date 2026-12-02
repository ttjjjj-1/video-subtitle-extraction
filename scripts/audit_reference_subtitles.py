from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return json.loads(raw.decode(encoding))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return json.loads(raw.decode("utf-8", errors="ignore").lstrip("\ufeff"))


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).strip()


def _looks_like_ocr_residue(text: str) -> list[str]:
    reasons: list[str] = []
    norm = _normalize(text)
    if not norm:
        reasons.append("empty")
        return reasons

    if re.search(r"(.)\1", norm):
        reasons.append("double-char")

    suspicious_tokens = (
        "之工",
        "山林司",
        "数干",
        "保储",
        "富冒",
        "它它",
        "生生吃",
        "人人",
        "冒冒",
    )
    for token in suspicious_tokens:
        if token in norm:
            reasons.append(f"token:{token}")

    if any(ch in norm for ch in ("叉", "众", "储", "司", "工")) and len(norm) >= 6:
        reasons.append("rare-char-context")

    return reasons


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit reference subtitle json for suspicious entries")
    parser.add_argument("--reference", type=Path, required=True, help="Path to reference_subtitles_template.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = _load_json(args.reference)
    segments = list(payload.get("segments", []))

    ref_texts = [_normalize(seg.get("ref_text", "")) for seg in segments if _normalize(seg.get("ref_text", ""))]
    duplicate_counts = Counter(ref_texts)

    findings: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        seg_id = str(seg.get("segment_id", f"seg_{idx+1:04d}"))
        ref_text = str(seg.get("ref_text", ""))
        pred_text = str(seg.get("pred_text", ""))
        norm_ref = _normalize(ref_text)
        reasons = _looks_like_ocr_residue(ref_text)

        if duplicate_counts.get(norm_ref, 0) > 1:
            reasons.append(f"duplicate-ref:{duplicate_counts[norm_ref]}")

        if idx > 0:
            prev_ref = _normalize(segments[idx - 1].get("ref_text", ""))
            if norm_ref and norm_ref == prev_ref:
                reasons.append("adjacent-duplicate-ref")

        if reasons:
            findings.append(
                {
                    "segment_id": seg_id,
                    "start_ts": seg.get("start_ts"),
                    "end_ts": seg.get("end_ts"),
                    "pred_text": pred_text,
                    "ref_text": ref_text,
                    "reasons": reasons,
                }
            )

    report = {
        "reference_path": str(args.reference),
        "segment_count": len(segments),
        "unique_ref_text_count": len(set(ref_texts)),
        "finding_count": len(findings),
        "findings": findings,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
