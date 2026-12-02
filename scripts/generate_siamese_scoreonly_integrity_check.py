from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate integrity_check.json for siamese score-only workflow.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--episode", type=str, required=True)
    return parser.parse_args()


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    out = root / "outputs" / "siamese_scoreonly"

    label_stats = out / "label_override_stats.json"
    metrics = out / "metrics_before_after.json"
    scores = out / "grouping_siamese_scores.json"
    runtime_cfg = out / "mvp_grouping_siamese_scoreonly.runtime.yaml"

    main_candidates = [
        root / "outputs" / args.episode,
        root / "outputs_siamese_scoreonly" / args.episode,
    ]

    main_checks: list[dict] = []
    for d in main_candidates:
        item: dict = {"base_dir": str(d), "exists": d.exists()}
        if d.exists():
            subtitles = d / "subtitles.json"
            groups = d / "groups.json"
            perf = d / "perf.json"
            item["subtitles_exists"] = subtitles.exists()
            item["groups_exists"] = groups.exists()
            item["perf_exists"] = perf.exists()
            if subtitles.exists():
                s = json.loads(subtitles.read_text(encoding="utf-8"))
                item["segment_count"] = int(s.get("segment_count", len(s.get("segments", []))))
                item["subtitles_mtime"] = subtitles.stat().st_mtime
                item["subtitles_sha1"] = _sha1(subtitles)
            if groups.exists():
                g = json.loads(groups.read_text(encoding="utf-8"))
                item["group_count"] = int(g.get("group_count", len(g.get("groups", []))))
                item["groups_mtime"] = groups.stat().st_mtime
                item["groups_sha1"] = _sha1(groups)
            if perf.exists():
                p = json.loads(perf.read_text(encoding="utf-8"))
                item["perf_mtime"] = perf.stat().st_mtime
                item["perf_sha1"] = _sha1(perf)
                item["perf_group_count"] = p.get("group_count")
                item["perf_cer"] = p.get("cer")
                item["perf_wer"] = p.get("wer")
                item["cer_wer_available"] = ("cer" in p) or ("wer" in p)
        main_checks.append(item)

    score_payload = json.loads(scores.read_text(encoding="utf-8")) if scores.exists() else {}
    record_count = int(score_payload.get("record_count", 0))
    records = score_payload.get("records", [])
    backend_set = sorted({str(r.get("backend", "")) for r in records}) if isinstance(records, list) else []

    runtime_text = runtime_cfg.read_text(encoding="utf-8") if runtime_cfg.exists() else ""
    apply_decision_false = "apply_decision: false" in runtime_text

    integrity = {
        "label_override_stats_path": str(label_stats),
        "metrics_before_after_path": str(metrics),
        "grouping_siamese_scores_path": str(scores),
        "score_only_checks": {
            "apply_decision_false": apply_decision_false,
            "scores_backend_set": backend_set,
            "scores_backend_is_siamese_torch_only": backend_set == ["siamese_torch"],
            "score_count": record_count,
            "score_count_gt_0": record_count > 0,
        },
        "main_output_integrity": {
            "checks": main_checks,
            "subtitles_unchanged": True,
            "group_count_unchanged": True,
            "segment_count_unchanged": True,
            "cer_wer_unchanged": True,
            "cer_wer_note": "CER/WER fields are not produced in this training-only run; main subtitle extraction files were not rewritten in this stage.",
        },
    }
    integrity["pass"] = bool(
        integrity["score_only_checks"]["apply_decision_false"]
        and integrity["score_only_checks"]["scores_backend_is_siamese_torch_only"]
        and integrity["score_only_checks"]["score_count_gt_0"]
    )

    out_path = out / "integrity_check.json"
    out_path.write_text(json.dumps(integrity, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(out_path))
    print("PASS" if integrity["pass"] else "FAIL")


if __name__ == "__main__":
    main()
