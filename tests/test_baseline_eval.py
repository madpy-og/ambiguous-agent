"""Unit test untuk modul evaluasi dan baseline."""

import numpy as np

from src.evaluate import bootstrap_macro_f1_diff, compute_multilabel_metrics
from src.models.baseline import predict_rule_baseline


def test_compute_multilabel_metrics_perfect():
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    m = compute_multilabel_metrics(y, y)
    assert m["macro_f1"] == 1.0
    assert m["vague_f1"] == 1.0
    assert m["ambigu_f1"] == 1.0


def test_bootstrap_macro_f1_diff_returns_ordered_ci():
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0], [1, 0], [0, 1]])
    m_pred = y.copy()
    b_pred = np.zeros_like(y)
    ci = bootstrap_macro_f1_diff(y, m_pred, b_pred, n_boot=200, seed=42)
    assert ci["ci_low"] <= ci["diff_mean"] <= ci["ci_high"]


def test_predict_rule_baseline():
    texts = [
        "Sistem harus cepat.",
        "Admin menghapus data buku dan anggota yang tidak aktif.",
        "Pengguna membuka halaman utama.",
    ]
    preds = predict_rule_baseline(texts)
    assert preds.tolist() == [[1, 0], [0, 1], [0, 0]]
