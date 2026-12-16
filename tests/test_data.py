"""Unit test untuk persiapan dan pembagian dataset tanpa kebocoran dokumen."""

import pandas as pd
import pytest

from src.data.prepare import prepare_dataset, validate_dataframe
from src.data.split import split_dataset


def test_validate_dataframe_rejects_missing_columns():
    df = pd.DataFrame({"id": ["1"], "kalimat": ["Sistem harus cepat."]})
    with pytest.raises(ValueError):
        validate_dataframe(df)


def test_prepare_and_split_no_leakage(tmp_path):
    raw_csv = tmp_path / "raw.csv"
    clean_csv = tmp_path / "clean.csv"
    processed_dir = tmp_path / "processed"

    rows = []
    docs = ["doc_a", "doc_b", "doc_c", "doc_d", "doc_e"]
    for d_idx, doc in enumerate(docs):
        for i in range(4):
            rows.append(
                {
                    "id": f"R-{d_idx}-{i}",
                    "kalimat": f"Sistem {doc} memproses data ke-{i} dengan   spasi  ganda.",
                    "vague": 1 if i == 0 else 0,
                    "ambigu": 1 if i == 1 else 0,
                    "jenis_ambigu": "koordinasi" if i == 1 else "",
                    "kata_penyebab": "cepat" if i == 0 else ("data" if i == 1 else ""),
                    "sumber": "skpl_pdf",
                    "id_dokumen": doc,
                }
            )
    # Tambahkan duplikat dan data AI sintetis
    rows.append(rows[0].copy())
    for i in range(4):
        rows.append(
            {
                "id": f"AI-{i}",
                "kalimat": f"Admin mengelola berkas dan laporan yang masuk ke-{i}.",
                "vague": 0,
                "ambigu": 1,
                "jenis_ambigu": "koordinasi",
                "kata_penyebab": "berkas dan laporan yang masuk",
                "sumber": "ai_augmentasi",
                "id_dokumen": f"sintetis_{i}",
            }
        )

    pd.DataFrame(rows).to_csv(raw_csv, index=False)
    clean_df = prepare_dataset(raw_csv, clean_csv)

    # Duplikat terhapus dan spasi ternormalisasi
    assert len(clean_df) == 24
    assert "   " not in clean_df.loc[0, "kalimat"]

    train_cv_df, test_df = split_dataset(
        clean_csv, processed_dir, test_size=0.2, n_folds=4, seed=42
    )

    # Test set tidak boleh mengandung ai_augmentasi
    assert "ai_augmentasi" not in set(test_df["sumber"])

    # Tidak boleh ada id_dokumen yang bocor antara test dan train_cv
    assert set(test_df["id_dokumen"]).isdisjoint(set(train_cv_df["id_dokumen"]))

    # Tidak boleh ada id_dokumen yang muncul di lebih dari satu fold
    doc_folds = train_cv_df.groupby("id_dokumen")["fold"].nunique()
    assert (doc_folds == 1).all()
