"""Eye-grouped multilabel-stratified cross-validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vip_cup.constants import BIOMARKERS


def eye_level_splits(
    frame: pd.DataFrame, n_splits: int = 8, seed: int = 3000
) -> list[tuple[np.ndarray, np.ndarray]]:
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    except ImportError as error:
        raise RuntimeError(
            "Cross-validation requires iterative-stratification. Install project dependencies with `python -m pip install -e .`."
        ) from error
    if "group_id" not in frame.columns:
        raise ValueError("Training table must include group_id")
    grouped = frame.groupby("group_id", sort=True)[list(BIOMARKERS)].mean().round().astype(int)
    if len(grouped) < n_splits:
        raise ValueError(f"Need at least {n_splits} eye groups; found {len(grouped)}")
    splitter = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    groups = grouped.index.to_numpy()
    labels = grouped.to_numpy(dtype=np.int64)
    result = []
    frame_groups = frame["group_id"].to_numpy()
    for train_group_indices, valid_group_indices in splitter.split(np.zeros(len(groups)), labels):
        train_groups = set(groups[train_group_indices])
        valid_groups = set(groups[valid_group_indices])
        train_rows = np.flatnonzero(np.isin(frame_groups, list(train_groups)))
        valid_rows = np.flatnonzero(np.isin(frame_groups, list(valid_groups)))
        if set(frame_groups[train_rows]).intersection(frame_groups[valid_rows]):
            raise RuntimeError("Eye-level split leaked a group across train and validation")
        result.append((train_rows, valid_rows))
    return result
