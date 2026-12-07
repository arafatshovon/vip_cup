"""Train supervised MoCo on the notebook's clinical labels and export features."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from vip_cup.constants import BIOMARKERS, IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD
from vip_cup.data import load_training_table
from vip_cup.moco import SupConQueueLoss, SupMoCo


def _clinical_column(frame: pd.DataFrame, name: str) -> str:
    aliases = {
        "BCVA": ("BCVA", "Week 0 BCVA", "Baseline BCVA", "Visual Acuity"),
        "CST": ("CST", "Week 0 CST", "Baseline CST", "Central Subfield Thickness"),
        "Eye_ID": ("Eye_ID", "Eye ID", "Eye Id"),
    }
    for candidate in aliases[name]:
        if candidate in frame.columns:
            return candidate
    raise ValueError(
        f"Clinical table needs a {name} column for the MoCo experiment; "
        f"available columns: {', '.join(map(str, frame.columns))}"
    )


class TwoViewTransform:
    def __init__(self):
        self.transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=5)], p=0.5),
                transforms.ToTensor(),
                transforms.Normalize((IMAGE_MEAN,), (IMAGE_STD,)),
            ]
        )

    def __call__(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        return self.transform(image), self.transform(image)


class MoCoDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, clinical_labels: np.ndarray):
        self.frame = frame.reset_index(drop=True)
        self.labels = torch.as_tensor(clinical_labels, dtype=torch.long)
        self.transform = TwoViewTransform()

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as source:
            image = source.convert("L")
        query, key = self.transform(image)
        return query, key, self.labels[index]


def _make_clinical_labels(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    columns = [_clinical_column(frame, name) for name in ("BCVA", "CST", "Eye_ID")]
    encoded = []
    for column in columns:
        values = frame[column]
        categorical = values.astype("string").fillna("__MISSING__")
        codes, _ = pd.factorize(categorical, sort=True)
        encoded.append(codes.astype(np.int64))
    return np.stack(encoded, axis=1), columns


def _seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _export_features(model: SupMoCo, frame: pd.DataFrame, device, output: Path, batch_size: int, workers: int):
    encoder = model.encoder_q
    encoder.fc = torch.nn.Identity()
    encoder.eval()
    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize((IMAGE_MEAN,), (IMAGE_STD,)),
        ]
    )

    class FeatureDataset(Dataset):
        def __len__(self):
            return len(frame)

        def __getitem__(self, index):
            with Image.open(frame.iloc[index]["image_path"]) as source:
                image = source.convert("L")
            return transform(image)

    loader = DataLoader(FeatureDataset(), batch_size=batch_size, shuffle=False, num_workers=workers)
    offset = 0
    with torch.inference_mode():
        for images in loader:
            features = encoder(images.to(device)).cpu().numpy()
            end = offset + len(features)
            table = pd.DataFrame(features, columns=[f"F{i}" for i in range(features.shape[1])])
            for biomarker in BIOMARKERS:
                table[biomarker] = frame.iloc[offset:end][biomarker].to_numpy()
            table["File_Path"] = frame.iloc[offset:end]["File_Path"].to_numpy()
            table.to_csv(output, index=False, mode="w" if offset == 0 else "a", header=offset == 0)
            offset = end


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default="outputs/moco")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--queue-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--device", default="auto")
    return parser


def main():
    args = make_parser().parse_args()
    _seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    frame = load_training_table(args.data_root, with_clinical=True)
    clinical_labels, clinical_columns = _make_clinical_labels(frame)
    dataset = MoCoDataset(frame, clinical_labels)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        drop_last=False,
        pin_memory=device.type == "cuda",
    )
    model = SupMoCo(num_cl=clinical_labels.shape[1], queue_size=args.queue_size).to(device)
    optimizer = torch.optim.AdamW(model.encoder_q.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_fn = SupConQueueLoss()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        for query, key, labels in loader:
            query, key, labels = query.to(device), key.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, masks = model(query, key, labels)
            loss = loss_fn(logits, masks)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        history.append({"epoch": epoch, "train_loss": mean_loss})
        print(f"epoch={epoch}/{args.epochs} train_loss={mean_loss:.4f}", flush=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "clinical_columns": clinical_columns,
                "seed": args.seed,
            },
            output_dir / "sup_moco.pt",
        )
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    (output_dir / "config.json").write_text(
        json.dumps({"clinical_columns": clinical_columns, "seed": args.seed, "queue_size": args.queue_size}, indent=2) + "\n"
    )
    _export_features(model, frame, device, output_dir / "sup_moco_features.csv", args.batch_size, args.workers)
    print(f"Wrote MoCo checkpoint and embeddings to {output_dir}")


if __name__ == "__main__":
    main()
