"""Pembagian test set (20% data asli per dokumen) dan 5-fold StratifiedGroupKFold."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.prepare import load_config


def _make_strata(df: pd.DataFrame) -> pd.Series:
    """Gabungkan label multi-label (vague, ambigu) menjadi kelas stratifikasi 0..3."""
    return df["vague"].astype(int) * 2 + df["ambigu"].astype(int)


def select_test_documents(
    real_df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> set[str]:
    """Pilih himpunan id_dokumen untuk test set (~20% data asli) dengan semua label terwakili."""
    n_splits = max(2, round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    strata = _make_strata(real_df)

    best_docs: set[str] | None = None
    best_score = float("inf")
    target_n = len(real_df) * test_size

    for _, test_idx in sgkf.split(real_df, strata, groups=real_df["id_dokumen"]):
        cand = real_df.iloc[test_idx]
        has_vague = (cand["vague"] == 1).any()
        has_ambigu = (cand["ambigu"] == 1).any()
        if not (has_vague and has_ambigu):
            continue
        diff = abs(len(cand) - target_n)
        if diff < best_score:
            best_score = diff
            best_docs = set(cand["id_dokumen"].unique())

    if best_docs is None:
        # Fallback: ambil fold pertama jika tidak ada fold yang memuat kedua label
        _, test_idx = next(sgkf.split(real_df, strata, groups=real_df["id_dokumen"]))
        best_docs = set(real_df.iloc[test_idx]["id_dokumen"].unique())

    return best_docs


def split_dataset(
    clean_path: str | Path,
    processed_dir: str | Path,
    test_size: float = 0.2,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bagi dataset menjadi test.csv (data asli) dan train_cv.csv (dengan kolom fold)."""
    df = pd.read_csv(clean_path)

    # Test set hanya dari data non-AI (PRD 7.2 & 7.3)
    real_df = df[df["sumber"] != "ai_augmentasi"].copy()
    test_docs = select_test_documents(real_df, test_size=test_size, seed=seed)

    test_df = df[df["id_dokumen"].isin(test_docs)].copy().reset_index(drop=True)
    train_cv_df = df[~df["id_dokumen"].isin(test_docs)].copy().reset_index(drop=True)

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    strata = _make_strata(train_cv_df)
    train_cv_df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(train_cv_df, strata, groups=train_cv_df["id_dokumen"])
    ):
        train_cv_df.loc[val_idx, "fold"] = fold_idx

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(out_dir / "test.csv", index=False, encoding="utf-8")
    train_cv_df.to_csv(out_dir / "train_cv.csv", index=False, encoding="utf-8")
    return train_cv_df, test_df


def main() -> None:
    """Jalankan pembagian dataset berdasarkan configs/config.yaml."""
    cfg = load_config()
    clean_path = Path(cfg["paths"]["interim_dir"]) / "dataset_clean.csv"
    processed_dir = cfg["paths"]["processed_dir"]
    train_cv_df, test_df = split_dataset(
        clean_path=clean_path,
        processed_dir=processed_dir,
        test_size=cfg["training"]["test_size"],
        n_folds=cfg["training"]["n_folds"],
        seed=cfg["training"]["seed"],
    )

    print(f"Test set     : {len(test_df)} baris (dokumen: {sorted(test_df['id_dokumen'].unique())})")
    print(f"  vague=1    : {(test_df['vague'] == 1).sum()}, ambigu=1: {(test_df['ambigu'] == 1).sum()}")
    print(f"Train+CV set : {len(train_cv_df)} baris ({cfg['training']['n_folds']} fold)")
    print(f"  vague=1    : {(train_cv_df['vague'] == 1).sum()}, ambigu=1: {(train_cv_df['ambigu'] == 1).sum()}")


if __name__ == "__main__":
    main()
