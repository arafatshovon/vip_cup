"""Dataset discovery, joins, path resolution, splits, and PyTorch datasets."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from vip_cup.constants import BIOMARKERS, IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD


def _find_file(root: Path, filename: str, candidates: Iterable[str]) -> Path:
    for candidate in candidates:
        path = root / candidate
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not find {filename} below {root}. Expected one of: "
        + ", ".join(candidates)
    )


def dataset_file(root: str | Path, filename: str, split: str = "train") -> Path:
    """Find a metadata file in the challenge root or a flattened data directory."""
    root = Path(root).expanduser().resolve()
    if split == "train":
        candidates = (
            f"TRAIN/{filename}",
            f"TRAIN/OLIVES/{filename}",
            f"data/{filename}",
            f"{filename}",
        )
    elif split == "test":
        candidates = (f"TEST/{filename}", f"data/{filename}", f"{filename}")
    else:
        raise ValueError("split must be 'train' or 'test'")
    return _find_file(root, filename, candidates)


def _canonicalize_file_path(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "File_Path" not in frame.columns:
        first = frame.columns[0]
        frame = frame.rename(columns={first: "File_Path"})
    frame["File_Path"] = frame["File_Path"].astype(str).str.replace("\\", "/", regex=False)
    return frame


def _path_group(file_path: str) -> str:
    """Build a patient/eye fallback group from a scan's relative path."""
    parts = [part for part in str(file_path).strip("/").split("/") if part]
    if not parts:
        return str(file_path)
    visit_index = next(
        (i for i, part in enumerate(parts) if re.fullmatch(r"(?:V|W)\d+", part, re.I)),
        None,
    )
    if visit_index is not None:
        eye = parts[visit_index + 1] if visit_index + 1 < len(parts) else ""
        return "/".join(parts[:visit_index] + ([eye] if eye.upper() in {"OD", "OS", "OU"} else []))
    # If no visit component is present, the parent folder is the most useful
    # available grouping level and avoids treating adjacent slices as patients.
    return "/".join(parts[:-1]) or parts[0]


def load_training_table(data_root: str | Path, with_clinical: bool = False) -> pd.DataFrame:
    """Load biomarker labels and optional clinical metadata from the challenge files."""
    root = Path(data_root).expanduser().resolve()
    biomarker_path = dataset_file(root, "Training_Biomarker_Data.csv", "train")
    labels = _canonicalize_file_path(pd.read_csv(biomarker_path))
    missing = [column for column in BIOMARKERS if column not in labels.columns]
    if missing:
        raise ValueError(f"Biomarker CSV is missing columns: {', '.join(missing)}")

    if with_clinical:
        clinical_path = dataset_file(root, "Training_Unlabeled_Clinical_Data.xlsx", "train")
        clinical = _canonicalize_file_path(pd.read_excel(clinical_path))
        # Keep one row per path if the clinical table contains duplicate metadata rows.
        clinical = clinical.drop_duplicates(subset=["File_Path"], keep="first")
        labels = labels.merge(clinical, on="File_Path", how="left", suffixes=("", "_clinical"))

    for column in BIOMARKERS:
        labels[column] = pd.to_numeric(labels[column], errors="coerce")
    if labels[list(BIOMARKERS)].isna().any().any():
        raise ValueError("Biomarker labels contain missing or non-numeric values")
    observed = set(np.unique(labels[list(BIOMARKERS)].to_numpy()).tolist())
    if not observed.issubset({0, 1}):
        raise ValueError(f"Expected binary 0/1 labels in {BIOMARKERS}; found {sorted(observed)}")

    if "Eye_ID" in labels.columns:
        eye_ids = labels["Eye_ID"]
        labels["group_id"] = [
            f"eye:{value}" if pd.notna(value) else f"path:{_path_group(path)}"
            for value, path in zip(eye_ids, labels["File_Path"])
        ]
    else:
        labels["group_id"] = labels["File_Path"].map(lambda value: f"path:{_path_group(value)}")

    labels["image_path"] = labels["File_Path"].map(lambda value: resolve_image_path(root, value, "train"))
    return labels


def resolve_image_path(data_root: str | Path, file_path: str, split: str) -> Path:
    """Resolve notebook-style relative paths in either Kaggle or extracted layouts."""
    root = Path(data_root).expanduser().resolve()
    relative = Path(str(file_path).replace("\\", "/").lstrip("/"))
    parts = relative.parts
    candidates: list[Path] = []

    if split == "train":
        candidates.extend(
            [
                root / "TRAIN" / "OLIVES" / relative,
                root / "TRAIN" / "OLIVES" / "TREX_DME" / relative,
                root / "data" / relative,
                root / relative,
            ]
        )
        if parts and parts[0].lower() == "trex dme":
            tail = Path(*parts[1:])
            candidates.extend(
                [
                    root / "TRAIN" / "OLIVES" / "TREX_DME" / "TREX DME" / tail,
                    root / "TREX DME" / tail,
                    root / "data" / "TREX DME" / tail,
                ]
            )
        elif parts and parts[0] == "Prime_FULL":
            tail = Path(*parts[1:])
            candidates.extend(
                [root / "TRAIN" / "OLIVES" / "Prime_FULL" / tail, root / "Prime_FULL" / tail]
            )
    elif split == "test":
        candidates.extend(
            [
                root / "TEST" / relative,
                root / relative,
                root / "data" / relative,
            ]
        )
        if parts and parts[0].upper() == "RECOVERY":
            tail = Path(*parts[1:])
            candidates.extend(
                [root / "TEST" / "RECOVERY" / tail, root / "RECOVERY" / tail, root / "data" / "RECOVERY" / tail]
            )
    else:
        raise ValueError("split must be 'train' or 'test'")

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Image for {file_path!r} was not found below {root}. Check the dataset layout "
        "and the --data-root argument."
    )


def make_transforms(training: bool) -> transforms.Compose:
    operations: list[object] = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BILINEAR)]
    if training:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(p=0.4),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
            ]
        )
    operations.extend([transforms.ToTensor(), transforms.Normalize((IMAGE_MEAN,), (IMAGE_STD,))])
    return transforms.Compose(operations)


class OCTBiomarkerDataset(Dataset):
    """Single OCT scans with six binary biomarker targets."""

    def __init__(self, frame: pd.DataFrame, training: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.transform = make_transforms(training)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as source:
            image = source.convert("L")
        tensor = self.transform(image)
        target = torch.tensor(row[list(BIOMARKERS)].to_numpy(dtype=np.float32), dtype=torch.float32)
        return tensor, target


def load_submission_template(data_root: str | Path, template: str | Path | None = None) -> pd.DataFrame:
    root = Path(data_root).expanduser().resolve()
    if template is None:
        template_path = dataset_file(root, "test_set_submission_template.csv", "test")
    else:
        template_path = Path(template).expanduser().resolve()
    return pd.read_csv(template_path)


def submission_path_column(frame: pd.DataFrame) -> str:
    candidates = [column for column in frame.columns if "path" in str(column).lower()]
    if candidates:
        return candidates[0]
    return frame.columns[0]


def load_test_table(
    data_root: str | Path, template: str | Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    submission = load_submission_template(data_root, template)
    path_column = submission_path_column(submission)
    missing = [column for column in BIOMARKERS if column not in submission.columns]
    if missing:
        raise ValueError(f"Submission template is missing columns: {', '.join(missing)}")
    records = pd.DataFrame({"File_Path": submission[path_column].astype(str)})
    records["image_path"] = records["File_Path"].map(
        lambda value: resolve_image_path(data_root, value, "test")
    )
    return records, submission, path_column
