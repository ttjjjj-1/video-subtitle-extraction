from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-click Siamese score-only active-learning pipeline.")
    parser.add_argument("--config", type=Path, required=True, help="Base YAML config file.")
    parser.add_argument("--episode", type=str, required=True, help="Episode directory under dataset_root.")
    parser.add_argument("--max-frames", type=int, default=300, help="Frame limit used for coarse export.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio for split.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split/train.")
    parser.add_argument("--backend", choices=["siamese_torch", "logreg"], default="siamese_torch")
    parser.add_argument("--threshold", type=float, default=0.5, help="same/different threshold.")
    parser.add_argument("--coarse-min-iou", type=float, default=0.5)
    parser.add_argument("--max-positive-pairs-per-group", type=int, default=12)
    parser.add_argument("--max-negative-pairs", type=int, default=200)
    parser.add_argument("--review-budget", type=int, default=300, help="High-risk sample count for manual review.")
    parser.add_argument("--export-crops", action="store_true", default=True, help="Export local crop images for HTML review.")
    parser.add_argument("--no-export-crops", action="store_false", dest="export_crops", help="Disable crop image export.")
    parser.add_argument("--crop-padding", type=int, default=4)
    parser.add_argument("--crop-max-width", type=int, default=520)
    parser.add_argument("--label-overrides", type=Path, default=None, help="Optional .json or reviewed .csv for correction.")
    parser.add_argument("--skip-correction-retrain", action="store_true", help="Skip corrected retrain.")
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="Python executable.")
    return parser.parse_args()


def _require_file(path: Path, hint: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}\nHint: {hint}")


def _run(cmd: list[str], cwd: Path) -> None:
    print(f"[RUN] {' '.join(cmd)}")
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    root_str = str(ROOT)
    env["PYTHONPATH"] = root_str if not existing else f"{root_str};{existing}"
    subprocess.run(cmd, cwd=cwd, check=True, env=env)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _summarize_score_distribution(records: list[dict]) -> dict:
    routed_scores = [float(r.get("score", 0.0)) for r in records if bool(r.get("routed", False))]
    if not routed_scores:
        return {"count": 0, "min": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "max": 0.0}
    scores = sorted(routed_scores)
    n = len(scores)

    def pct(p: float) -> float:
        if n == 1:
            return round(scores[0], 4)
        idx = int(round((n - 1) * p))
        idx = max(0, min(n - 1, idx))
        return round(scores[idx], 4)

    return {
        "count": n,
        "min": round(scores[0], 4),
        "p25": pct(0.25),
        "p50": pct(0.50),
        "p75": pct(0.75),
        "max": round(scores[-1], 4),
    }


def _build_scores_export(eval_payload: dict, pair_payload: dict, backend: str) -> dict:
    pair_by_id = {str(ex["pair_id"]): ex for ex in pair_payload.get("examples", [])}
    records: list[dict] = []
    for item in eval_payload.get("records", []):
        pair_id = str(item.get("pair_id", ""))
        ex = pair_by_id.get(pair_id, {})
        records.append(
            {
                "pair_id": pair_id,
                "backend": backend,
                "routed": bool(item.get("routed", False)),
                "score": float(item.get("score", 0.0)),
                "pred_label": str(item.get("pred", "bypass")),
                "apply_decision": False,
                "area_ratio": float(item.get("area_ratio", ex.get("area_ratio", 0.0))),
                "duration_sec": float(item.get("duration_sec", ex.get("duration_sec", 0.0))),
                "iou": float(item.get("iou", ex.get("iou", 0.0))),
                "hash_distance": int(item.get("hash_distance", ex.get("hash_distance", 0))),
                "time_gap_sec": float(ex.get("time_gap_sec", 0.0)),
                "left_frame_id": str(ex.get("left_frame_id", "")),
                "right_frame_id": str(ex.get("right_frame_id", "")),
            }
        )
    return {"record_count": len(records), "records": records}


def _write_runtime_config(base_config: Path, out_path: Path, backend: str, model_path: Path, threshold: float) -> None:
    raw = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    grouping = dict(raw.get("grouping_siamese", {}))
    grouping["enabled"] = True
    grouping["backend"] = backend
    grouping["model_path"] = str(model_path.resolve())
    grouping["apply_decision"] = False
    grouping["score_threshold"] = float(threshold)
    raw["grouping_siamese"] = grouping
    out_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _train_model(py: str, backend: str, out_dir: Path, train_path: Path, val_path: Path, threshold: float, seed: int, tag: str) -> tuple[Path, Path]:
    if backend == "siamese_torch":
        model_out = out_dir / f"grouping_pair_siamese_torch_model_{tag}.pt"
        report_out = out_dir / f"grouping_pair_siamese_torch_report_{tag}.json"
        mismatch_out = out_dir / f"grouping_pair_siamese_torch_mismatches_{tag}.md"
        _run(
            [
                py,
                str(ROOT / "scripts" / "train_grouping_siamese_torch.py"),
                "--train",
                str(train_path),
                "--val",
                str(val_path),
                "--model-out",
                str(model_out),
                "--report-out",
                str(report_out),
                "--mismatch-out",
                str(mismatch_out),
                "--threshold",
                str(threshold),
                "--seed",
                str(seed),
            ],
            ROOT,
        )
        return model_out, report_out

    model_out = out_dir / f"grouping_pair_logreg_model_{tag}.json"
    report_out = out_dir / f"grouping_pair_logreg_report_{tag}.json"
    _run(
        [
            py,
            str(ROOT / "scripts" / "train_grouping_pair_classifier.py"),
            "--train",
            str(train_path),
            "--val",
            str(val_path),
            "--model-out",
            str(model_out),
            "--report-out",
            str(report_out),
            "--threshold",
            str(threshold),
        ],
        ROOT,
    )
    return model_out, report_out


def _metric_pack(val_metrics: dict) -> dict:
    fp = int(val_metrics.get("fp", 0))
    fn = int(val_metrics.get("fn", 0))
    return {
        "accuracy": float(val_metrics.get("accuracy", 0.0)),
        "precision_same": float(val_metrics.get("precision_same", 0.0)),
        "recall_same": float(val_metrics.get("recall_same", 0.0)),
        "f1_same": float(val_metrics.get("f1_same", 0.0)),
        "false_positive_count": fp,
        "false_negative_count": fn,
    }


def _print_metric_pack(prefix: str, packed: dict) -> None:
    print(
        f"{prefix} accuracy={packed['accuracy']} "
        f"precision_same={packed['precision_same']} "
        f"recall_same={packed['recall_same']} "
        f"f1_same={packed['f1_same']} "
        f"false_positive_count={packed['false_positive_count']} "
        f"false_negative_count={packed['false_negative_count']}"
    )


def main() -> None:
    args = parse_args()
    py = str(args.python.resolve())
    cfg_path = args.config.resolve()
    _require_file(cfg_path, "Provide a valid --config path.")
    _require_file(Path(py), "Provide a valid --python executable path.")

    cfg = load_config(cfg_path)
    episode_dir = cfg.dataset_root / args.episode
    if not episode_dir.exists():
        raise FileNotFoundError(f"Missing episode directory: {episode_dir}")

    out_dir = ROOT / "outputs" / "siamese_scoreonly"
    out_dir.mkdir(parents=True, exist_ok=True)

    coarse_path = out_dir / "coarse_groups.json"
    bootstrap_pairs_path = out_dir / "grouping_siamese_bootstrap_pairs.json"
    pair_dataset_path = out_dir / "grouping_pair_dataset.json"
    pair_dataset_corrected_path = out_dir / "grouping_pair_dataset_corrected.json"
    review_csv_path = out_dir / "review_pairs.csv"
    review_html_dir = out_dir / "review_pairs_html"
    train_path = out_dir / "grouping_pair_train.json"
    val_path = out_dir / "grouping_pair_val.json"
    train_corrected_path = out_dir / "grouping_pair_train_corrected.json"
    val_corrected_path = out_dir / "grouping_pair_val_corrected.json"
    routed_review_path = out_dir / "grouping_siamese_routed_review.md"
    eval_out_path = out_dir / "grouping_siamese_gate_eval.json"
    runtime_config_path = out_dir / "mvp_grouping_siamese_scoreonly.runtime.yaml"
    scores_out_path = out_dir / "grouping_siamese_scores.json"
    metrics_compare_path = out_dir / "metrics_before_after.json"
    review_metrics_path = out_dir / "grouping_review_metrics.json"

    print("\n[Step 1/8] build pairs")
    print(f"input: config={cfg_path} episode={args.episode} max_frames={args.max_frames}")
    print(f"output: coarse={coarse_path} bootstrap_pairs={bootstrap_pairs_path} pair_dataset={pair_dataset_path}")
    _run(
        [
            py,
            str(ROOT / "scripts" / "export_coarse_groups.py"),
            "--config",
            str(cfg_path),
            "--episode",
            args.episode,
            "--output",
            str(coarse_path),
            "--max-frames",
            str(args.max_frames),
            "--coarse-min-iou",
            str(args.coarse_min_iou),
        ],
        ROOT,
    )
    _run(
        [
            py,
            str(ROOT / "scripts" / "build_grouping_siamese_bootstrap.py"),
            "--coarse-groups",
            str(coarse_path),
            "--output",
            str(bootstrap_pairs_path),
            "--max-positive-pairs-per-group",
            str(args.max_positive_pairs_per_group),
            "--max-negative-pairs",
            str(args.max_negative_pairs),
        ],
        ROOT,
    )
    _run(
        [
            py,
            str(ROOT / "scripts" / "build_grouping_pair_dataset.py"),
            "--coarse-groups",
            str(coarse_path),
            "--bootstrap-pairs",
            str(bootstrap_pairs_path),
            "--output",
            str(pair_dataset_path),
        ],
        ROOT,
    )
    _require_file(pair_dataset_path, "pair dataset should be generated in step 1.")
    pair_payload = _read_json(pair_dataset_path)
    print(f"metrics: example_count={pair_payload.get('example_count', 0)} skipped_count={pair_payload.get('skipped_count', 0)}")

    print("\n[Step 2/8] split (baseline)")
    print(f"input: {pair_dataset_path}")
    print(f"output: train={train_path} val={val_path}")
    _run(
        [
            py,
            str(ROOT / "scripts" / "split_grouping_pair_dataset.py"),
            "--input",
            str(pair_dataset_path),
            "--train-output",
            str(train_path),
            "--val-output",
            str(val_path),
            "--val-ratio",
            str(args.val_ratio),
            "--seed",
            str(args.seed),
        ],
        ROOT,
    )
    train_payload = _read_json(train_path)
    val_payload = _read_json(val_path)
    print(f"metrics: train_count={train_payload.get('example_count', 0)} val_count={val_payload.get('example_count', 0)}")

    print("\n[Step 3/8] train baseline")
    print(f"input: train={train_path} val={val_path}")
    baseline_model, baseline_report = _train_model(
        py=py,
        backend=args.backend,
        out_dir=out_dir,
        train_path=train_path,
        val_path=val_path,
        threshold=args.threshold,
        seed=args.seed,
        tag="baseline",
    )
    baseline_report_payload = _read_json(baseline_report)
    baseline_pack = _metric_pack(dict(baseline_report_payload.get("val_metrics", {})))
    _print_metric_pack("metrics:", baseline_pack)

    print("\n[Step 4/8] model pre-label + high-risk review export")
    runtime_baseline_cfg = out_dir / "mvp_grouping_siamese_scoreonly.baseline.runtime.yaml"
    eval_baseline_out = out_dir / "grouping_siamese_gate_eval_baseline.json"
    _write_runtime_config(
        base_config=cfg_path,
        out_path=runtime_baseline_cfg,
        backend=args.backend,
        model_path=baseline_model,
        threshold=args.threshold,
    )
    _run(
        [
            py,
            str(ROOT / "scripts" / "evaluate_grouping_siamese_gate.py"),
            "--config",
            str(runtime_baseline_cfg),
            "--input",
            str(pair_dataset_path),
            "--output",
            str(eval_baseline_out),
        ],
        ROOT,
    )
    print(f"input: pairs={pair_dataset_path} eval={eval_baseline_out}")
    print(f"output: review_csv={review_csv_path} review_html={review_html_dir / 'index.html'}")
    review_cmd = [
        py,
        str(ROOT / "scripts" / "export_grouping_pair_review_bundle.py"),
        "--input",
        str(pair_dataset_path),
        "--eval",
        str(eval_baseline_out),
        "--output-csv",
        str(review_csv_path),
        "--output-html-dir",
        str(review_html_dir),
        "--threshold",
        str(args.threshold),
        "--review-budget",
        str(args.review_budget),
        "--crop-padding",
        str(args.crop_padding),
        "--crop-max-width",
        str(args.crop_max_width),
    ]
    if args.export_crops:
        review_cmd.append("--export-crops")
    else:
        review_cmd.append("--no-export-crops")
    _run(review_cmd, ROOT)

    use_correction = (args.label_overrides is not None) and (not args.skip_correction_retrain)
    corrected_model = baseline_model
    corrected_pack = baseline_pack
    eval_input_path = pair_dataset_path

    if use_correction:
        overrides_path = args.label_overrides.resolve()
        _require_file(overrides_path, "Provide existing --label-overrides (.json or .csv).")
        print("\n[Step 5/8] apply human label overrides + retrain")
        print(f"input: pair_dataset={pair_dataset_path} overrides={overrides_path}")
        print(f"output: corrected_pair_dataset={pair_dataset_corrected_path}")
        _run(
            [
                py,
                str(ROOT / "scripts" / "build_grouping_pair_dataset.py"),
                "--coarse-groups",
                str(coarse_path),
                "--bootstrap-pairs",
                str(bootstrap_pairs_path),
                "--output",
                str(pair_dataset_corrected_path),
                "--label-overrides",
                str(overrides_path),
            ],
            ROOT,
        )
        _run(
            [
                py,
                str(ROOT / "scripts" / "split_grouping_pair_dataset.py"),
                "--input",
                str(pair_dataset_corrected_path),
                "--train-output",
                str(train_corrected_path),
                "--val-output",
                str(val_corrected_path),
                "--val-ratio",
                str(args.val_ratio),
                "--seed",
                str(args.seed),
            ],
            ROOT,
        )
        corrected_model, corrected_report = _train_model(
            py=py,
            backend=args.backend,
            out_dir=out_dir,
            train_path=train_corrected_path,
            val_path=val_corrected_path,
            threshold=args.threshold,
            seed=args.seed,
            tag="corrected",
        )
        corrected_report_payload = _read_json(corrected_report)
        corrected_pack = _metric_pack(dict(corrected_report_payload.get("val_metrics", {})))
        _print_metric_pack("metrics(corrected):", corrected_pack)
        eval_input_path = pair_dataset_corrected_path
        if overrides_path.suffix.lower() == ".csv":
            print("review metrics:")
            print(f"input: {overrides_path}")
            print(f"output: {review_metrics_path}")
            _run(
                [
                    py,
                    str(ROOT / "scripts" / "evaluate_grouping_review_metrics.py"),
                    "--input-csv",
                    str(overrides_path),
                    "--output",
                    str(review_metrics_path),
                ],
                ROOT,
            )
    else:
        print("\n[Step 5/8] apply human label overrides + retrain")
        print("skip: no --label-overrides provided or --skip-correction-retrain enabled.")

    compare_payload = {
        "before": baseline_pack,
        "after": corrected_pack,
        "delta": {
            "accuracy": round(corrected_pack["accuracy"] - baseline_pack["accuracy"], 6),
            "precision_same": round(corrected_pack["precision_same"] - baseline_pack["precision_same"], 6),
            "recall_same": round(corrected_pack["recall_same"] - baseline_pack["recall_same"], 6),
            "f1_same": round(corrected_pack["f1_same"] - baseline_pack["f1_same"], 6),
            "false_positive_count": corrected_pack["false_positive_count"] - baseline_pack["false_positive_count"],
            "false_negative_count": corrected_pack["false_negative_count"] - baseline_pack["false_negative_count"],
        },
    }
    _write_json(metrics_compare_path, compare_payload)
    print(f"metrics_compare={metrics_compare_path}")

    print("\n[Step 6/8] offline eval")
    _write_runtime_config(
        base_config=cfg_path,
        out_path=runtime_config_path,
        backend=args.backend,
        model_path=corrected_model,
        threshold=args.threshold,
    )
    print(f"input: config={runtime_config_path} eval_input={eval_input_path}")
    print(f"output: {eval_out_path}")
    _run(
        [
            py,
            str(ROOT / "scripts" / "evaluate_grouping_siamese_gate.py"),
            "--config",
            str(runtime_config_path),
            "--input",
            str(eval_input_path),
            "--output",
            str(eval_out_path),
        ],
        ROOT,
    )
    eval_payload = _read_json(eval_out_path)
    metrics = eval_payload.get("metrics", {})
    print(
        "metrics: "
        f"accuracy={metrics.get('accuracy', 0.0)} "
        f"precision_same={metrics.get('precision_same', 0.0)} "
        f"recall_same={metrics.get('recall_same', 0.0)} "
        f"f1_same={metrics.get('f1_same', 0.0)}"
    )

    print("\n[Step 7/8] routed review")
    print(f"input: {eval_input_path}")
    print(f"output: review={routed_review_path}")
    _run(
        [
            py,
            str(ROOT / "scripts" / "export_grouping_siamese_routed_review.py"),
            "--input",
            str(eval_input_path),
            "--output",
            str(routed_review_path),
            "--area-ratio-max",
            str(eval_payload.get("config", {}).get("area_ratio_max", 0.05)),
            "--min-duration-sec",
            str(eval_payload.get("config", {}).get("min_duration_sec", 1.0)),
            "--min-iou",
            str(eval_payload.get("config", {}).get("min_iou", 0.9)),
            "--ambiguous-hash-min",
            str(eval_payload.get("config", {}).get("ambiguous_hash_min", 8)),
            "--ambiguous-hash-max",
            str(eval_payload.get("config", {}).get("ambiguous_hash_max", 48)),
            "--score-threshold",
            str(eval_payload.get("config", {}).get("score_threshold", args.threshold)),
            "--limit",
            "80",
        ],
        ROOT,
    )
    routed_count = int(eval_payload.get("routed_count", 0))
    bypass_count = int(eval_payload.get("bypass_count", 0))
    score_dist = _summarize_score_distribution(list(eval_payload.get("records", [])))
    print(f"metrics: routed_count={routed_count} bypass_count={bypass_count} score_distribution={score_dist}")

    print("\n[Step 8/8] export scores")
    print(f"input: eval={eval_out_path} pair_dataset={eval_input_path}")
    print(f"output: {scores_out_path}")
    eval_pair_payload = _read_json(eval_input_path)
    scores_payload = _build_scores_export(eval_payload=eval_payload, pair_payload=eval_pair_payload, backend=args.backend)
    _write_json(scores_out_path, scores_payload)
    print(f"metrics: record_count={scores_payload.get('record_count', 0)}")

    print("\nDone.")
    print(f"- outputs dir: {out_dir}")
    print(f"- review csv: {review_csv_path}")
    print(f"- review html: {review_html_dir / 'index.html'}")
    print(f"- metrics compare: {metrics_compare_path}")
    if review_metrics_path.exists():
        print(f"- review metrics: {review_metrics_path}")
    print(f"- offline eval: {eval_out_path}")
    print(f"- scores file: {scores_out_path}")
    print("- score-only preserved: apply_decision=false; main grouping/subtitles pipeline untouched.")


if __name__ == "__main__":
    main()
