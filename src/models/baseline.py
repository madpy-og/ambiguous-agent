"""Baseline aturan (kamus + pola) dan TF-IDF + Logistic Regression."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from src.agent.rules import find_vague_words, match_ambigu_coordination
from src.data.prepare import load_config
from src.evaluate import LABEL_COLS, compute_multilabel_metrics


def predict_rule_baseline(texts: list[str]) -> np.ndarray:
    """Prediksi multi-label menggunakan kamus vague dan pola koordinasi ambigu."""
    preds = []
    for text in texts:
        v = 1 if find_vague_words(text) else 0
        a = 1 if match_ambigu_coordination(text) else 0
        preds.append([v, a])
    return np.asarray(preds, dtype=int)


def build_tfidf_classifier(seed: int = 42) -> tuple[TfidfVectorizer, OneVsRestClassifier]:
    """Buat pipeline TF-IDF + OneVsRest Logistic Regression."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = OneVsRestClassifier(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    )
    return vectorizer, clf


def evaluate_baselines(
    train_cv_path: str | Path,
    test_path: str | Path,
    reports_dir: str | Path,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Jalankan evaluasi 5-fold CV dan test set untuk kedua baseline."""
    train_cv_df = pd.read_csv(train_cv_path)
    test_df = pd.read_csv(test_path)

    y_train_all = train_cv_df[LABEL_COLS].to_numpy(dtype=int)
    y_test = test_df[LABEL_COLS].to_numpy(dtype=int)

    # 1. Rule-based baseline pada test set
    rule_test_pred = predict_rule_baseline(test_df["kalimat"].tolist())
    rule_test_metrics = compute_multilabel_metrics(y_test, rule_test_pred)

    # 2. TF-IDF + LogReg out-of-fold 5-fold CV
    oof_preds = np.zeros_like(y_train_all)
    for fold in sorted(train_cv_df["fold"].unique()):
        tr_mask = train_cv_df["fold"] != fold
        va_mask = train_cv_df["fold"] == fold
        vec, clf = build_tfidf_classifier(seed=seed)
        X_tr = vec.fit_transform(train_cv_df.loc[tr_mask, "kalimat"])
        X_va = vec.transform(train_cv_df.loc[va_mask, "kalimat"])
        clf.fit(X_tr, y_train_all[tr_mask])
        oof_preds[va_mask] = clf.predict(X_va)

    tfidf_cv_metrics = compute_multilabel_metrics(y_train_all, oof_preds)

    # Fit ulang TF-IDF + LogReg pada seluruh train_cv lalu evaluasi sekali di test set
    vec_full, clf_full = build_tfidf_classifier(seed=seed)
    X_full = vec_full.fit_transform(train_cv_df["kalimat"])
    X_test = vec_full.transform(test_df["kalimat"])
    clf_full.fit(X_full, y_train_all)
    tfidf_test_pred = clf_full.predict(X_test)
    tfidf_test_metrics = compute_multilabel_metrics(y_test, tfidf_test_pred)

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "id": test_df["id"],
            "kalimat": test_df["kalimat"],
            "true_vague": y_test[:, 0],
            "true_ambigu": y_test[:, 1],
            "rule_vague": rule_test_pred[:, 0],
            "rule_ambigu": rule_test_pred[:, 1],
            "tfidf_vague": tfidf_test_pred[:, 0],
            "tfidf_ambigu": tfidf_test_pred[:, 1],
        }
    ).to_csv(out_dir / "baseline_test_predictions.csv", index=False, encoding="utf-8")

    return {
        "rule_test": rule_test_metrics,
        "tfidf_cv": tfidf_cv_metrics,
        "tfidf_test": tfidf_test_metrics,
    }


def main() -> None:
    """Jalankan evaluasi baseline berdasarkan configs/config.yaml."""
    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed_dir"])
    results = evaluate_baselines(
        train_cv_path=processed_dir / "train_cv.csv",
        test_path=processed_dir / "test.csv",
        reports_dir=cfg["paths"]["reports_dir"],
        seed=cfg["training"]["seed"],
    )
    for name, metrics in results.items():
        print(f"[{name}] macro_f1={metrics['macro_f1']:.4f} | "
              f"vague_f1={metrics['vague_f1']:.4f} | ambigu_f1={metrics['ambigu_f1']:.4f}")


if __name__ == "__main__":
    main()
