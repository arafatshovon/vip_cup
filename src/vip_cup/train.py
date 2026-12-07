"""Train the six-biomarker ResNet-50 with eye-level cross-validation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from vip_cup.constants import BIOMARKERS
from vip_cup.data import OCTBiomarkerDataset, load_training_table
from vip_cup.metrics import calculate_metrics
from vip_cup.models import BiomarkerResNet, load_compatible_checkpoint
from vip_cup.splits import eye_level_splits


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses = []
    true_rows: list[np.ndarray] = []
    pred_rows: list[np.ndarray] = []
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_fn(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        probabilities = torch.sigmoid(logits.detach())
        pred_rows.append((probabilities >= 0.5).to(torch.int64).cpu().numpy())
        true_rows.append(targets.to(torch.int64).cpu().numpy())
    if not losses:
        raise ValueError("The selected data split produced an empty loader")
    truth = np.concatenate(true_rows)
    prediction = np.concatenate(pred_rows)
    return float(np.mean(losses)), truth, prediction


def train_fold(
    frame: pd.DataFrame,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    fold: int,
    output_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
    workers: int,
    learning_rate: float,
    seed: int,
    checkpoint: str | None,
) -> dict[str, object]:
    fold_dir = output_dir / f"fold_{fold:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    train_frame = frame.iloc[train_indices].reset_index(drop=True)
    valid_frame = frame.iloc[valid_indices].reset_index(drop=True)
    train_loader = DataLoader(
        OCTBiomarkerDataset(train_frame, training=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        OCTBiomarkerDataset(valid_frame, training=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )

    model = BiomarkerResNet().to(device)
    if checkpoint:
        load_compatible_checkpoint(model, checkpoint)
        model.to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_score = -1.0
    history: list[dict[str, object]] = []
    best_checkpoint = fold_dir / "best_model.pt"

    for epoch in range(1, epochs + 1):
        train_loss, _, _ = _run_epoch(model, train_loader, loss_fn, device, optimizer)
        valid_loss, truth, prediction = _run_epoch(model, valid_loader, loss_fn, device)
        metrics = calculate_metrics(truth, prediction)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": valid_loss,
            **metrics,
        }
        history.append(row)
        print(
            f"fold={fold}/{epoch=} train_loss={train_loss:.4f} "
            f"validation_loss={valid_loss:.4f} macro_f1={metrics['macro_f1']:.4f}",
            flush=True,
        )
        if metrics["macro_f1"] > best_score:
            best_score = float(metrics["macro_f1"])
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "fold": fold,
                    "threshold": 0.5,
                    "biomarkers": list(BIOMARKERS),
                    "image_size": 224,
                    "image_mean": 0.1706,
                    "image_std": 0.2112,
                    "validation_metrics": metrics,
                    "seed": seed,
                },
                best_checkpoint,
            )
            (fold_dir / "best_metrics.json").write_text(json.dumps(row, indent=2) + "\n")

    pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
    best_metrics = json.loads((fold_dir / "best_metrics.json").read_text())
    return {
        "fold": fold,
        "checkpoint": str(best_checkpoint),
        "best_epoch": best_metrics["epoch"],
        "macro_f1": best_metrics["macro_f1"],
        "f1_by_biomarker": best_metrics["f1_by_biomarker"],
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Root directory containing TRAIN/ and TEST/.")
    parser.add_argument("--output-dir", default="outputs/cv", help="Directory for fold checkpoints and metrics.")
    parser.add_argument("--folds", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--checkpoint", help="Optional compatible grayscale ResNet-50 checkpoint.")
    parser.add_argument("--device", default="auto", help="auto, cpu, or a PyTorch device such as cuda:0.")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.folds < 2:
        raise SystemExit("epochs and batch-size must be positive; folds must be at least 2")
    seed_everything(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    frame = load_training_table(args.data_root)
    split_list = eye_level_splits(frame, n_splits=args.folds, seed=args.seed)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for fold, (train_idx, valid_idx) in enumerate(split_list, start=1):
        seed_everything(args.seed + fold)
        results.append(
            train_fold(
                frame,
                train_idx,
                valid_idx,
                fold,
                output_dir,
                device,
                args.epochs,
                args.batch_size,
                args.workers,
                args.learning_rate,
                args.seed + fold,
                args.checkpoint,
            )
        )
    summary = {
        "seed": args.seed,
        "folds": args.folds,
        "macro_f1_mean": float(np.mean([item["macro_f1"] for item in results])),
        "macro_f1_std": float(np.std([item["macro_f1"] for item in results])),
        "fold_results": results,
    }
    (output_dir / "cross_validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
