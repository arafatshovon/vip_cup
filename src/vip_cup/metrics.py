"""Competition-oriented multilabel metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from vip_cup.constants import BIOMARKERS


def calculate_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, object]:
    truth = np.asarray(truth, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.int64)
    if truth.ndim != 2 or truth.shape[1] != len(BIOMARKERS):
        raise ValueError(f"Expected labels shaped (n, {len(BIOMARKERS)})")
    label_f1 = [
        float(f1_score(truth[:, i], prediction[:, i], zero_division=0))
        for i in range(len(BIOMARKERS))
    ]
    label_balanced_accuracy = [
        float(balanced_accuracy_score(truth[:, i], prediction[:, i]))
        for i in range(len(BIOMARKERS))
    ]
    sensitivity = [
        float(recall_score(truth[:, i], prediction[:, i], pos_label=1, zero_division=0))
        for i in range(len(BIOMARKERS))
    ]
    specificity = [
        float(recall_score(truth[:, i], prediction[:, i], pos_label=0, zero_division=0))
        for i in range(len(BIOMARKERS))
    ]
    return {
        "macro_f1": float(np.mean(label_f1)),
        "f1_by_biomarker": dict(zip(BIOMARKERS, label_f1)),
        "balanced_accuracy": float(np.mean(label_balanced_accuracy)),
        "balanced_accuracy_by_biomarker": dict(zip(BIOMARKERS, label_balanced_accuracy)),
        "sensitivity": dict(zip(BIOMARKERS, sensitivity)),
        "specificity": dict(zip(BIOMARKERS, specificity)),
    }
