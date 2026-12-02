from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.grouping.siamese_torch import (
    FEATURE_NAMES,
    SubtitleCropPairDataset,
    SiamesePairNet,
    compute_binary_metrics,
    dump_report,
    save_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a torch Siamese pair classifier for grouping-stage disambiguation.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--model-out", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--mismatch-out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--image-height", type=int, default=48)
    parser.add_argument("--image-width", type=int, default=192)
    parser.add_argument("--crop-margin", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _load_examples(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("examples", []))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build_loader(examples: list[dict], image_height: int, image_width: int, crop_margin: int, batch_size: int, shuffle: bool) -> DataLoader:
    ds = SubtitleCropPairDataset(
        examples=examples,
        image_height=image_height,
        image_width=image_width,
        crop_margin=crop_margin,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def _evaluate(model: SiamesePairNet, loader: DataLoader, examples: list[dict], threshold: float, device: torch.device) -> tuple[dict, list[dict]]:
    model.eval()
    all_probs: list[float] = []
    all_labels: list[float] = []
    with torch.no_grad():
        for batch in loader:
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            pair_features = batch["pair_features"].to(device)
            labels = batch["label"].cpu().numpy()
            logits = model(left, right, pair_features)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(float(x) for x in probs)
            all_labels.extend(float(x) for x in labels)
    labels_np = np.array(all_labels, dtype=np.float32)
    probs_np = np.array(all_probs, dtype=np.float32)
    metrics = compute_binary_metrics(labels_np, probs_np, threshold=threshold)
    records: list[dict] = []
    for example, prob, label in zip(examples, probs_np.tolist(), labels_np.tolist(), strict=False):
        pred = "same" if prob >= threshold else "different"
        truth = "same" if label >= 0.5 else "different"
        records.append(
            {
                "pair_id": example["pair_id"],
                "truth": truth,
                "pred": pred,
                "prob_same": round(float(prob), 4),
                "iou": example["iou"],
                "hash_distance": example["hash_distance"],
                "time_gap_sec": example["time_gap_sec"],
                "left_frame_id": example["left_frame_id"],
                "right_frame_id": example["right_frame_id"],
            }
        )
    return metrics.__dict__, records


def _write_mismatches(path: Path, records: list[dict]) -> None:
    mismatches = [r for r in records if r["truth"] != r["pred"]]
    lines = ["# Grouping Siamese Torch Mismatches", ""]
    if not mismatches:
        lines.append("No mismatches.")
    else:
        for item in mismatches:
            lines.append(
                f"- `{item['pair_id']}` truth=`{item['truth']}` pred=`{item['pred']}` prob_same=`{item['prob_same']}` "
                f"IoU=`{item['iou']}` hash=`{item['hash_distance']}` gap=`{item['time_gap_sec']}`"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    _set_seed(args.seed)
    train_examples = _load_examples(args.train)
    val_examples = _load_examples(args.val)

    device = torch.device("cpu")
    train_loader = _build_loader(
        train_examples,
        image_height=args.image_height,
        image_width=args.image_width,
        crop_margin=args.crop_margin,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = _build_loader(
        val_examples,
        image_height=args.image_height,
        image_width=args.image_width,
        crop_margin=args.crop_margin,
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = SiamesePairNet(pair_feature_dim=len(FEATURE_NAMES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    history: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        count = 0
        for batch in train_loader:
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            pair_features = batch["pair_features"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            logits = model(left, right, pair_features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * left.size(0)
            count += int(left.size(0))
        train_loss = running_loss / max(count, 1)
        train_metrics, _ = _evaluate(model, train_loader, train_examples, args.threshold, device)
        val_metrics, _ = _evaluate(model, val_loader, val_examples, args.threshold, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_f1_same": train_metrics["f1_same"],
                "val_f1_same": val_metrics["f1_same"],
                "val_accuracy": val_metrics["accuracy"],
            }
        )

    save_checkpoint(
        path=args.model_out,
        model=model,
        image_height=args.image_height,
        image_width=args.image_width,
        crop_margin=args.crop_margin,
    )
    train_metrics, _ = _evaluate(model, train_loader, train_examples, args.threshold, device)
    val_metrics, val_records = _evaluate(model, val_loader, val_examples, args.threshold, device)
    _write_mismatches(args.mismatch_out, val_records)

    report = {
        "train_source": str(args.train),
        "val_source": str(args.val),
        "model_path": str(args.model_out),
        "threshold": args.threshold,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "image_height": args.image_height,
        "image_width": args.image_width,
        "crop_margin": args.crop_margin,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "history": history,
        "val_records": val_records,
    }
    dump_report(args.report_out, report)


if __name__ == "__main__":
    main()
