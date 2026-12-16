"""Fine-tuning IndoBERT multi-label (vague, ambigu) dengan 5-fold CV dan 3-seed evaluasi."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.prepare import load_config
from src.evaluate import (
    LABEL_COLS,
    bootstrap_macro_f1_diff,
    compute_multilabel_metrics,
    per_label_confusion_matrices,
)


def set_seed(seed: int) -> None:
    """Tetapkan seed agar eksperimen dapat direproduksi."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RequirementDataset(Dataset):
    """Dataset PyTorch untuk klasifikasi multi-label kalimat requirement."""

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray | None,
        tokenizer,
        max_length: int,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = (
            torch.tensor(labels, dtype=torch.float32) if labels is not None else None
        )

    def __len__(self) -> int:
        return self.encodings["input_ids"].size(0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


def train_one_model(
    train_df: pd.DataFrame,
    model_name: str,
    max_length: int,
    batch_size: int,
    epochs: int,
    lr: float,
    seed: int,
    device: str,
):
    """Latih satu model IndoBERT multi-label pada train_df."""
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_COLS),
        problem_type="multi_label_classification",
        id2label={i: name for i, name in enumerate(LABEL_COLS)},
        label2id={name: i for i, name in enumerate(LABEL_COLS)},
    ).to(device)

    y_train = train_df[LABEL_COLS].to_numpy(dtype=np.float32)
    ds = RequirementDataset(train_df["kalimat"].tolist(), y_train, tokenizer, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in loader:
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
        avg_loss = total_loss / max(1, len(loader))
        print(f"  [seed={seed}] Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")

    return model, tokenizer


@torch.no_grad()
def predict_probs(
    model,
    tokenizer,
    texts: list[str],
    max_length: int,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Hitung probabilitas sigmoid untuk tiap label."""
    model.eval()
    ds = RequirementDataset(texts, None, tokenizer, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    probs_list = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items()}
        logits = model(**inputs).logits
        probs_list.append(torch.sigmoid(logits).cpu().numpy())
    return np.vstack(probs_list)


def tune_threshold(y_true: np.ndarray, oof_probs: np.ndarray) -> tuple[float, float]:
    """Cari threshold terbaik pada prediksi out-of-fold berdasarkan macro-F1."""
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.arange(0.30, 0.71, 0.05):
        preds = (oof_probs >= thr).astype(int)
        score = compute_multilabel_metrics(y_true, preds)["macro_f1"]
        if score > best_f1:
            best_f1 = score
            best_thr = float(round(thr, 2))
    return best_thr, best_f1


def run_cv_and_train(cfg: dict, skip_cv: bool = False) -> dict:
    """Jalankan 5-fold CV (opsional), lalu latih 3 seed dan evaluasi di test set."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Menggunakan device: {device}")

    processed_dir = Path(cfg["paths"]["processed_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_cv_df = pd.read_csv(processed_dir / "train_cv.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    model_name = cfg["model"]["name"]
    max_length = int(cfg["model"]["max_length"])
    lr = float(cfg["training"]["learning_rate"])
    batch_size = int(cfg["training"]["batch_size"])
    epochs = int(cfg["training"]["epochs"])
    seed = int(cfg["training"]["seed"])
    threshold = float(cfg["training"]["threshold"])

    cv_summary = {}
    if not skip_cv:
        print("\n=== 1. 5-Fold Cross-Validation ===")
        oof_probs = np.zeros((len(train_cv_df), len(LABEL_COLS)), dtype=float)
        for fold in sorted(train_cv_df["fold"].unique()):
            print(f"\nFold {fold}:")
            tr_df = train_cv_df[train_cv_df["fold"] != fold].reset_index(drop=True)
            va_mask = train_cv_df["fold"] == fold
            va_texts = train_cv_df.loc[va_mask, "kalimat"].tolist()

            model, tokenizer = train_one_model(
                tr_df, model_name, max_length, batch_size, epochs, lr, seed, device
            )
            oof_probs[va_mask] = predict_probs(
                model, tokenizer, va_texts, max_length, batch_size, device
            )

        y_cv = train_cv_df[LABEL_COLS].to_numpy(dtype=int)
        threshold, best_cv_f1 = tune_threshold(y_cv, oof_probs)
        cv_metrics = compute_multilabel_metrics(y_cv, (oof_probs >= threshold).astype(int))
        cv_summary = {"best_threshold": threshold, "oof_metrics": cv_metrics}
        print(f"\nOOF 5-fold terbaik: threshold={threshold}, macro_f1={best_cv_f1:.4f}")

    print("\n=== 2. Pelatihan 3 Seed & Evaluasi Test Set ===")
    seeds = [seed, 123, 456]
    y_test = test_df[LABEL_COLS].to_numpy(dtype=int)
    seed_metrics = []
    demo_probs = None

    for s in seeds:
        print(f"\nTraining full train_cv dengan seed={s}:")
        model, tokenizer = train_one_model(
            train_cv_df, model_name, max_length, batch_size, epochs, lr, s, device
        )
        probs = predict_probs(
            model, tokenizer, test_df["kalimat"].tolist(), max_length, batch_size, device
        )
        preds = (probs >= threshold).astype(int)
        m = compute_multilabel_metrics(y_test, preds)
        m["seed"] = s
        m["confusion_matrices"] = per_label_confusion_matrices(y_test, preds)
        seed_metrics.append(m)
        print(f"  [Test seed={s}] macro_f1={m['macro_f1']:.4f} | "
              f"vague_f1={m['vague_f1']:.4f} | ambigu_f1={m['ambigu_f1']:.4f}")

        if s == seed:
            demo_probs = probs
            save_path = models_dir / f"indobert_seed{seed}"
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"  Model demo tersimpan di: {save_path}")

    macro_f1_vals = [m["macro_f1"] for m in seed_metrics]
    summary = {
        "threshold": threshold,
        "cv": cv_summary,
        "test_seeds": seed_metrics,
        "test_macro_f1_mean": float(np.mean(macro_f1_vals)),
        "test_macro_f1_std": float(np.std(macro_f1_vals)),
    }

    # Simpan prediksi test untuk seed utama dan bootstrap CI vs baseline TF-IDF
    if demo_probs is not None:
        demo_preds = (demo_probs >= threshold).astype(int)
        pred_df = test_df[["id", "kalimat", "vague", "ambigu", "id_dokumen"]].copy()
        pred_df["prob_vague"] = demo_probs[:, 0].round(4)
        pred_df["prob_ambigu"] = demo_probs[:, 1].round(4)
        pred_df["pred_vague"] = demo_preds[:, 0]
        pred_df["pred_ambigu"] = demo_preds[:, 1]
        pred_df.to_csv(reports_dir / "indobert_test_predictions.csv", index=False, encoding="utf-8")

        base_path = reports_dir / "baseline_test_predictions.csv"
        if base_path.exists():
            base_df = pd.read_csv(base_path)
            base_preds = base_df[["tfidf_vague", "tfidf_ambigu"]].to_numpy(dtype=int)
            summary["bootstrap_vs_tfidf"] = bootstrap_macro_f1_diff(
                y_test, demo_preds, base_preds, seed=seed
            )

    with (reports_dir / "indobert_test_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"\nRingkasan Test (3 seed): macro_f1 = "
        f"{summary['test_macro_f1_mean']:.4f} ± {summary['test_macro_f1_std']:.4f}"
    )
    return summary


def main() -> None:
    """Entry point CLI untuk pelatihan IndoBERT."""
    parser = argparse.ArgumentParser(description="Fine-tuning IndoBERT multi-label.")
    parser.add_argument("--skip-cv", action="store_true", help="Lewati 5-fold CV.")
    args = parser.parse_args()

    cfg = load_config()
    run_cv_and_train(cfg, skip_cv=args.skip_cv)


if __name__ == "__main__":
    main()
