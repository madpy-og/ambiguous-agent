"""Validasi skema, normalisasi spasi, dan deduplikasi dataset mentah."""

import re
from pathlib import Path

import pandas as pd
import yaml

REQUIRED_COLUMNS = [
    "id",
    "kalimat",
    "vague",
    "ambigu",
    "jenis_ambigu",
    "kata_penyebab",
    "sumber",
    "id_dokumen",
]


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    """Muat konfigurasi YAML proyek."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_whitespace(text: str) -> str:
    """Normalkan spasi tanpa stemming atau penghapusan stopword."""
    return re.sub(r"\s+", " ", str(text)).strip()


def validate_dataframe(df: pd.DataFrame) -> None:
    """Validasi skema dan tipe nilai dasar dataset requirement."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    if df["kalimat"].isna().any() or (df["kalimat"].astype(str).str.strip() == "").any():
        raise ValueError("Terdapat baris dengan kolom 'kalimat' kosong.")

    if df["id_dokumen"].isna().any() or (df["id_dokumen"].astype(str).str.strip() == "").any():
        raise ValueError("Terdapat baris dengan kolom 'id_dokumen' kosong.")

    for label_col in ("vague", "ambigu"):
        if df[label_col].isna().any():
            raise ValueError(f"Terdapat nilai kosong pada kolom '{label_col}'.")
        invalid = set(df[label_col].astype(int).unique()) - {0, 1}
        if invalid:
            raise ValueError(f"Nilai tidak valid pada '{label_col}': {invalid}")


def prepare_dataset(raw_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    """Bersihkan spasi, validasi skema, deduplikasi, dan simpan ke data/interim."""
    df = pd.read_csv(raw_path)
    validate_dataframe(df)

    df = df.copy()
    df["kalimat"] = df["kalimat"].map(normalize_whitespace)
    df["vague"] = df["vague"].astype(int)
    df["ambigu"] = df["ambigu"].astype(int)
    for col in ("jenis_ambigu", "kata_penyebab", "sumber", "id_dokumen"):
        df[col] = df[col].fillna("").astype(str).str.strip()

    # Deduplikasi berdasarkan kalimat lowercase tanpa mengubah teks asli
    df["_norm_key"] = df["kalimat"].str.lower()
    df = df.drop_duplicates(subset=["_norm_key"], keep="first").drop(columns=["_norm_key"])
    df = df.reset_index(drop=True)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return df


def main() -> None:
    """Jalankan persiapan dataset berdasarkan configs/config.yaml."""
    cfg = load_config()
    raw_path = cfg["paths"]["raw_data"]
    interim_path = Path(cfg["paths"]["interim_dir"]) / "dataset_clean.csv"
    df = prepare_dataset(raw_path, interim_path)
    print(f"Dataset bersih tersimpan: {len(df)} baris -> {interim_path}")


if __name__ == "__main__":
    main()
