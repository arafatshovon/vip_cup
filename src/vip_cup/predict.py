"""Run a trained checkpoint and create a challenge-format submission CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from vip_cup.constants import BIOMARKERS
from vip_cup.data import load_test_table, make_transforms
from vip_cup.models import load_model_checkpoint
class OCTInferenceDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)
        self.transform = make_transforms(training=False)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        with Image.open(self.frame.iloc[index]["image_path"]) as source:
            image = source.convert("L")
        return self.transform(image)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Root directory containing TEST/.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint from a training fold.")
    parser.add_argument("--template", help="Optional path to submission template CSV.")
    parser.add_argument("--output", default="outputs/submission.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    test_frame, submission, _ = load_test_table(args.data_root, args.template)
    model, checkpoint = load_model_checkpoint(args.checkpoint, device)
    model.eval()
    loader = DataLoader(
        OCTInferenceDataset(test_frame),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    threshold = args.threshold if args.threshold is not None else float(checkpoint.get("threshold", 0.5))
    predictions = []
    with torch.inference_mode():
        for images in loader:
            probabilities = torch.sigmoid(model(images.to(device)))
            predictions.append((probabilities >= threshold).to(torch.int64).cpu().numpy())
    prediction_array = np.concatenate(predictions, axis=0) if predictions else np.empty((0, len(BIOMARKERS)))
    if len(prediction_array) != len(submission):
        raise RuntimeError("Prediction count does not match submission template rows")
    for index, column in enumerate(BIOMARKERS):
        submission[column] = prediction_array[:, index].astype(int)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False)
    print(f"Wrote {len(submission)} predictions to {output}")


if __name__ == "__main__":
    main()
