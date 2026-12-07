"""Generate compact dataset summaries and visual checks from OLIVES files."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from vip_cup.constants import BIOMARKERS
from vip_cup.data import load_training_table, load_test_table


def run_eda(data_root: str | Path, output_dir: str | Path, sample_images: int = 12) -> dict:
    root = Path(data_root).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame = load_training_table(root, with_clinical=True)
    test_records, _, _ = load_test_table(root)

    label_rows = []
    for column in BIOMARKERS:
        positive = int(frame[column].sum())
        label_rows.append(
            {
                "biomarker": column,
                "positive": positive,
                "negative": int(len(frame) - positive),
                "positive_fraction": float(positive / max(1, len(frame))),
            }
        )
    label_summary = pd.DataFrame(label_rows)
    label_summary.to_csv(output / "label_distribution.csv", index=False)

    missing_clinical = {}
    for column in frame.columns:
        if column not in {"File_Path", "image_path", "group_id", *BIOMARKERS}:
            count = int(frame[column].isna().sum())
            if count:
                missing_clinical[column] = count
    summary = {
        "train_images": int(len(frame)),
        "test_images": int(len(test_records)),
        "eye_groups": int(frame["group_id"].nunique()),
        "biomarkers": list(BIOMARKERS),
        "missing_clinical_values": missing_clinical,
        "duplicate_training_paths": int(frame["File_Path"].duplicated().sum()),
    }
    (output / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(label_summary["biomarker"], label_summary["positive_fraction"], color="#3977a8")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Positive fraction")
    axis.set_title("Training biomarker prevalence")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "label_prevalence.png", dpi=160)
    plt.close(figure)

    count = min(sample_images, len(frame))
    if count:
        sampled = frame.sample(n=count, random_state=3000).reset_index(drop=True)
        columns = min(4, count)
        rows = math.ceil(count / columns)
        figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows), squeeze=False)
        for index, axis in enumerate(axes.flat):
            axis.axis("off")
            if index >= count:
                continue
            record = sampled.iloc[index]
            with Image.open(record["image_path"]) as source:
                axis.imshow(source.convert("L"), cmap="gray")
            label_text = " ".join(f"{name}:{int(record[name])}" for name in BIOMARKERS)
            axis.set_title(label_text, fontsize=8)
        figure.suptitle("Sample grayscale OCT scans and biomarker labels")
        figure.tight_layout()
        figure.savefig(output / "sample_oct_images.png", dpi=160)
        plt.close(figure)

    print(f"EDA outputs written to {output}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default="outputs/eda")
    parser.add_argument("--sample-images", type=int, default=12)
    args = parser.parse_args()
    if args.sample_images < 0:
        raise SystemExit("sample-images must be zero or greater")
    run_eda(args.data_root, args.output_dir, args.sample_images)


if __name__ == "__main__":
    main()
