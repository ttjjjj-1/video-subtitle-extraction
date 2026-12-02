from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run siamese_torch fine-grouping experiment without touching stable outputs.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--episode", type=str, required=True)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--reference", type=Path, default=None, help="Optional reference subtitles file for CER/WER.")
    return parser.parse_args()


def _run(cmd: list[str], cwd: Path) -> None:
    print(f"[RUN] {' '.join(cmd)}")
    env = dict(os.environ)
    root_str = str(ROOT)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = root_str if not existing else f"{root_str};{existing}"
    subprocess.run(cmd, cwd=cwd, check=True, env=env)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _runtime_cfg(base_cfg: Path, out_path: Path, output_root: Path, apply_decision: bool, decision_scope: str) -> None:
    raw = yaml.safe_load(base_cfg.read_text(encoding="utf-8"))
    raw["project_root"] = str(ROOT)
    raw["output_root"] = str(output_root)
    gs = dict(raw.get("grouping_siamese", {}))
    gs["enabled"] = True
    gs["backend"] = "siamese_torch"
    gs["apply_decision"] = bool(apply_decision)
    gs["decision_scope"] = str(decision_scope)
    gs.setdefault("apply_same_threshold", 0.95)
    gs.setdefault("apply_different_threshold", 0.05)
    raw["grouping_siamese"] = gs
    out_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _find_reference(episode_out: Path, arg_reference: Path | None) -> Path | None:
    if arg_reference is not None and arg_reference.exists():
        return arg_reference.resolve()
    eval_path = episode_out / "evaluation.json"
    if eval_path.exists():
        payload = _read_json(eval_path)
        ref = Path(str(payload.get("reference_path", "")))
        if str(ref) and ref.exists():
            return ref
    return None


def _run_eval(py: str, subtitles: Path, perf: Path, ocr: Path, output: Path, reference: Path | None) -> dict[str, Any]:
    cmd = [
        py,
        str(ROOT / "scripts" / "evaluate_pipeline.py"),
        "--subtitles",
        str(subtitles),
        "--perf",
        str(perf),
        "--ocr",
        str(ocr),
        "--output",
        str(output),
    ]
    if reference is not None:
        cmd.extend(["--reference", str(reference)])
    _run(cmd, ROOT)
    return _read_json(output)


def _adjacent_duplicate_count(subtitles_payload: dict[str, Any]) -> int:
    segments = list(subtitles_payload.get("segments", []))
    prev = None
    cnt = 0
    for seg in segments:
        cur = "".join(str(seg.get("text", "")).split())
        if prev is not None and prev and cur and prev == cur:
            cnt += 1
        prev = cur
    return cnt


def _build_snapshot(groups_path: Path, subtitles_path: Path, out_path: Path) -> dict[str, Any]:
    groups = _read_json(groups_path)
    subtitles = _read_json(subtitles_path)
    payload = {
        "group_count": int(groups.get("group_count", len(groups.get("groups", [])))),
        "segment_count": int(subtitles.get("segment_count", len(subtitles.get("segments", [])))),
        "groups_path": str(groups_path),
        "subtitles_path": str(subtitles_path),
        "groups": groups.get("groups", []),
        "segments": subtitles.get("segments", []),
    }
    _write_json(out_path, payload)
    return payload


def _frame_to_group(groups_payload: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for g in groups_payload.get("groups", []):
        gid = str(g.get("group_id", ""))
        for fid in g.get("frame_ids", []):
            mapping[str(fid)] = gid
    return mapping


def main() -> None:
    args = parse_args()
    py = str(args.python.resolve())
    base_cfg = args.config.resolve()
    if not base_cfg.exists():
        raise FileNotFoundError(f"Missing config: {base_cfg}")
    if not Path(py).exists():
        raise FileNotFoundError(f"Missing python: {py}")

    experiment_root = ROOT / "outputs" / args.episode / "siamese_fine_grouping_experiment"
    baseline_root = experiment_root / "baseline_run_root"
    fine_root = experiment_root / "experiment_run_root"
    baseline_runtime_cfg = experiment_root / "runtime_baseline.yaml"
    fine_runtime_cfg = experiment_root / "runtime_experiment.yaml"
    experiment_root.mkdir(parents=True, exist_ok=True)

    _runtime_cfg(base_cfg, baseline_runtime_cfg, baseline_root, apply_decision=False, decision_scope="score_only")
    _runtime_cfg(base_cfg, fine_runtime_cfg, fine_root, apply_decision=True, decision_scope="fine_grouping_only")

    _run(
        [
            py,
            "-m",
            "src.main",
            "--config",
            str(baseline_runtime_cfg),
            "--episode",
            args.episode,
            "--max-frames",
            str(args.max_frames),
        ],
        ROOT,
    )
    _run(
        [
            py,
            "-m",
            "src.main",
            "--config",
            str(fine_runtime_cfg),
            "--episode",
            args.episode,
            "--max-frames",
            str(args.max_frames),
        ],
        ROOT,
    )

    baseline_out = baseline_root / args.episode
    fine_out = fine_root / args.episode
    baseline_groups = baseline_out / "groups.json"
    fine_groups = fine_out / "groups.json"
    baseline_subtitles = baseline_out / "subtitles.json"
    fine_subtitles = fine_out / "subtitles.json"
    baseline_clean = baseline_out / "subtitles_clean.json"
    fine_clean = fine_out / "subtitles_clean.json"
    baseline_kb = baseline_out / "subtitles_kb.json"
    fine_kb = fine_out / "subtitles_kb.json"
    baseline_perf = baseline_out / "perf.json"
    fine_perf = fine_out / "perf.json"
    baseline_ocr = baseline_out / "ocr.json"
    fine_ocr = fine_out / "ocr.json"
    fine_scores = fine_out / "grouping_siamese_scores.json"

    for p in [baseline_groups, fine_groups, baseline_subtitles, fine_subtitles, baseline_perf, fine_perf]:
        if not p.exists():
            raise FileNotFoundError(f"Missing expected experiment file: {p}")

    baseline_snapshot = _build_snapshot(
        baseline_groups,
        baseline_subtitles,
        experiment_root / "baseline_grouping_snapshot.json",
    )
    fine_snapshot = _build_snapshot(
        fine_groups,
        fine_subtitles,
        experiment_root / "siamese_fine_grouping_snapshot.json",
    )

    ref = _find_reference(ROOT / "outputs" / args.episode, args.reference)
    baseline_eval = _run_eval(py, baseline_subtitles, baseline_perf, baseline_ocr, experiment_root / "baseline_evaluation.json", ref)
    fine_eval = _run_eval(py, fine_subtitles, fine_perf, fine_ocr, experiment_root / "experiment_evaluation.json", ref)

    base_groups_payload = _read_json(baseline_groups)
    fine_groups_payload = _read_json(fine_groups)
    fine_score_payload = _read_json(fine_scores) if fine_scores.exists() else {"records": []}
    fine_records = list(fine_score_payload.get("records", []))
    fine_frame_to_group = _frame_to_group(fine_groups_payload)
    normalized_fine_records: list[dict[str, Any]] = []
    for rec in fine_records:
        left_frame_id = str(rec.get("left_frame_id", ""))
        right_frame_id = str(rec.get("right_frame_id", ""))
        normalized = dict(rec)
        normalized["left_group_id"] = fine_frame_to_group.get(left_frame_id, str(rec.get("left_group_id", "")))
        normalized["right_group_id"] = fine_frame_to_group.get(right_frame_id, str(rec.get("right_group_id", "")))
        normalized_fine_records.append(normalized)
    fine_records = normalized_fine_records
    changed_records = [r for r in fine_records if bool(r.get("decision_changed", False))]
    high_conf_same = [r for r in fine_records if float(r.get("score", 0.0)) >= 0.95]
    high_conf_diff = [r for r in fine_records if float(r.get("score", 1.0)) <= 0.05]
    merged_changed = [r for r in changed_records if str(r.get("final_decision", "")) == "same"]
    split_changed = [r for r in changed_records if str(r.get("final_decision", "")) == "different"]

    baseline_group_count = int(base_groups_payload.get("group_count", len(base_groups_payload.get("groups", []))))
    experiment_group_count = int(fine_groups_payload.get("group_count", len(fine_groups_payload.get("groups", []))))
    baseline_segment_count = int(baseline_snapshot["segment_count"])
    experiment_segment_count = int(fine_snapshot["segment_count"])

    baseline_sub_payload = _read_json(baseline_subtitles)
    fine_sub_payload = _read_json(fine_subtitles)
    baseline_dup = _adjacent_duplicate_count(baseline_sub_payload)
    experiment_dup = _adjacent_duplicate_count(fine_sub_payload)

    comparison_report = {
        "episode": args.episode,
        "backend": "siamese_torch",
        "apply_decision": True,
        "decision_scope": "fine_grouping_only",
        "apply_same_threshold": 0.95,
        "apply_different_threshold": 0.05,
        "baseline_group_count": baseline_group_count,
        "experiment_group_count": experiment_group_count,
        "baseline_segment_count": baseline_segment_count,
        "experiment_segment_count": experiment_segment_count,
        "changed_pair_count": len(changed_records),
        "merged_by_siamese_count": len(merged_changed),
        "split_or_rejected_by_siamese_count": len(split_changed),
        "unchanged_count": max(0, len(fine_records) - len(changed_records)),
        "high_conf_same_count": len(high_conf_same),
        "high_conf_different_count": len(high_conf_diff),
        "duplicate_subtitle_count": {
            "baseline": baseline_dup,
            "experiment": experiment_dup,
            "delta": experiment_dup - baseline_dup,
        },
        "cer_wer": {
            "baseline_cer": baseline_eval.get("cer"),
            "experiment_cer": fine_eval.get("cer"),
            "baseline_wer": baseline_eval.get("wer"),
            "experiment_wer": fine_eval.get("wer"),
            "cer_delta": None if baseline_eval.get("cer") is None or fine_eval.get("cer") is None else round(float(fine_eval["cer"]) - float(baseline_eval["cer"]), 4),
            "wer_delta": None if baseline_eval.get("wer") is None or fine_eval.get("wer") is None else round(float(fine_eval["wer"]) - float(baseline_eval["wer"]), 4),
        },
        "performance": {
            "baseline_total_sec": _read_json(baseline_perf).get("durations_sec", {}).get("total"),
            "experiment_total_sec": _read_json(fine_perf).get("durations_sec", {}).get("total"),
            "baseline_fps": _read_json(baseline_perf).get("throughput", {}).get("frames_per_sec"),
            "experiment_fps": _read_json(fine_perf).get("throughput", {}).get("frames_per_sec"),
        },
        "changed_pairs": changed_records,
        "output_paths": {
            "baseline_grouping_snapshot": str(experiment_root / "baseline_grouping_snapshot.json"),
            "siamese_fine_grouping_snapshot": str(experiment_root / "siamese_fine_grouping_snapshot.json"),
            "comparison_report_json": str(experiment_root / "comparison_report.json"),
            "comparison_report_md": str(experiment_root / "comparison_report.md"),
            "experiment_subtitles_json": str(fine_subtitles),
            "experiment_subtitles_clean_json": str(fine_clean),
            "experiment_subtitles_kb_json": str(fine_kb),
        },
    }
    _write_json(experiment_root / "comparison_report.json", comparison_report)

    cer_delta = comparison_report["cer_wer"]["cer_delta"]
    wer_delta = comparison_report["cer_wer"]["wer_delta"]
    cer_improved = cer_delta is not None and cer_delta < 0
    wer_improved = wer_delta is not None and wer_delta < 0
    dup_improved = experiment_dup < baseline_dup
    has_changed = len(changed_records) > 0
    has_split = len(split_changed) > 0
    has_merge = len(merged_changed) > 0
    likely_mismerge_risk = has_merge and (not cer_improved and not wer_improved)
    recommend_main = cer_improved or wer_improved
    if likely_mismerge_risk or not recommend_main:
        recommendation = "建议继续保留 score-only，不纳入主流程硬决策。"
    else:
        recommendation = "可在更多样本复核后考虑纳入，但需保留回滚开关。"

    md = [
        f"# Siamese Fine Grouping Experiment ({args.episode})",
        "",
        "## Core Result",
        f"- CER 是否改善: {'是' if cer_improved else '否/未计算'}",
        f"- WER 是否改善: {'是' if wer_improved else '否/未计算'}",
        f"- 是否减少重复字幕: {'是' if dup_improved else '否'} (baseline={baseline_dup}, experiment={experiment_dup})",
        f"- 是否导致误合并风险: {'是' if likely_mismerge_risk else '未见明显增加'}",
        f"- 是否建议纳入论文主方案: {'建议' if recommend_main and not likely_mismerge_risk else '不建议'}",
        f"- 结论: {recommendation}",
        "",
        "## Stats",
        f"- baseline_group_count: {baseline_group_count}",
        f"- experiment_group_count: {experiment_group_count}",
        f"- baseline_segment_count: {baseline_segment_count}",
        f"- experiment_segment_count: {experiment_segment_count}",
        f"- changed_pair_count: {len(changed_records)}",
        f"- merged_by_siamese_count: {len(merged_changed)}",
        f"- split_or_rejected_by_siamese_count: {len(split_changed)}",
        f"- unchanged_count: {max(0, len(fine_records) - len(changed_records))}",
        f"- high_conf_same_count: {len(high_conf_same)}",
        f"- high_conf_different_count: {len(high_conf_diff)}",
        "",
        "## Notes",
        "- 默认主流程仍应保持 apply_decision=false。",
        "- 本实验仅验证 fine_grouping_only 的高置信改判能力，不影响 coarse grouping。",
    ]
    (experiment_root / "comparison_report.md").write_text("\n".join(md), encoding="utf-8")

    # Convenience copies with explicit experiment naming.
    shutil.copy2(fine_subtitles, experiment_root / "subtitles.experiment.json")
    shutil.copy2(fine_clean, experiment_root / "subtitles_clean.experiment.json")
    shutil.copy2(fine_kb, experiment_root / "subtitles_kb.experiment.json")

    print(str(experiment_root / "comparison_report.json"))
    print(str(experiment_root / "comparison_report.md"))


if __name__ == "__main__":
    main()
