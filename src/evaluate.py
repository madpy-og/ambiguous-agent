"""Metrik evaluasi multi-label, bootstrap CI selisih model vs baseline, dan analisis kesalahan."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

LABEL_COLS = ["vague", "ambigu"]


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Hitung macro-F1 serta precision, recall, dan F1 per label."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    metrics: dict[str, float] = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    for idx, name in enumerate(LABEL_COLS):
        metrics[f"{name}_precision"] = float(
            precision_score(y_true[:, idx], y_pred[:, idx], zero_division=0)
        )
        metrics[f"{name}_recall"] = float(
            recall_score(y_true[:, idx], y_pred[:, idx], zero_division=0)
        )
        metrics[f"{name}_f1"] = float(
            f1_score(y_true[:, idx], y_pred[:, idx], zero_division=0)
        )
    return metrics


def per_label_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, list[list[int]]]:
    """Hitung confusion matrix 2x2 untuk masing-masing label."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    return {
        name: confusion_matrix(y_true[:, idx], y_pred[:, idx], labels=[0, 1]).tolist()
        for idx, name in enumerate(LABEL_COLS)
    }


def bootstrap_macro_f1_diff(
    y_true: np.ndarray,
    y_pred_model: np.ndarray,
    y_pred_baseline: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Hitung interval kepercayaan bootstrap 95% untuk selisih macro-F1 (model - baseline)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1_m = f1_score(y_true[idx], y_pred_model[idx], average="macro", zero_division=0)
        f1_b = f1_score(y_true[idx], y_pred_baseline[idx], average="macro", zero_division=0)
        diffs[b] = f1_m - f1_b

    return {
        "diff_mean": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }


def collect_errors(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """Kumpulkan baris yang salah prediksi pada minimal satu label."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    mismatch = (y_true != y_pred).any(axis=1)

    err_df = df.loc[mismatch].copy()
    err_df["pred_vague"] = y_pred[mismatch, 0]
    err_df["pred_ambigu"] = y_pred[mismatch, 1]
    return err_df.reset_index(drop=True)


def format_report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Format ringkasan classification_report untuk log terminal/notebook."""
    return classification_report(
        y_true, y_pred, target_names=LABEL_COLS, zero_division=0
    )
