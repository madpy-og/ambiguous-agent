# Agen Deteksi dan Resolusi Ambiguitas Software Requirement (Bahasa Indonesia)

Proyek UAS NLP untuk mendeteksi kalimat requirement yang **vague** dan/atau **ambigu** (klasifikasi multi-label berbasis `indobenchmark/indobert-base-p1`) serta membantu pengguna menulis ulang requirement menjadi jelas melalui alur klarifikasi maksimal 2 putaran (tanpa LLM).

## Struktur Folder
- `configs/config.yaml` — konfigurasi model, seed, hyperparameter, dan path.
- `data/` — `raw/` (dataset mentah), `interim/` (`dataset_clean.csv`), `processed/` (`train_cv.csv`, `test.csv`).
- `docs/pedoman_label.md` — pedoman anotasi multi-label & kasus sulit.
- `notebooks/` — `01_eda.ipynb`, `02_train.ipynb`, `03_evaluasi.ipynb`, `04_colab_end_to_end.ipynb`.
- `src/` — modul persiapan data (`data/`), model (`models/`), state machine agen (`agent/`), dan evaluasi (`evaluate.py`).
- `app.py` — antarmuka demo Gradio.
- `tests/` — unit test `pytest` untuk kamus, dataset, evaluasi, dan alur agen.

## Cara Menjalankan

### 1. Google Colab (Disarankan untuk Training & Demo `share=True`)
Buka `notebooks/04_colab_end_to_end.ipynb` di Google Colab dengan runtime **T4 GPU**, lalu jalankan **Run all**.

### 2. Lokal (Windows PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Persiapan & split data
python -m src.data.prepare
python -m src.data.split

# Baseline & unit test
python -m src.models.baseline
pytest -v

# Jalankan demo Gradio (setelah models/indobert_seed42 tersedia)
python app.py
```
