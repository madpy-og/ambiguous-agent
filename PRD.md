# PRD: Agen Deteksi dan Resolusi Ambiguitas pada Software Requirement Bahasa Indonesia

**Penyusun:** Madda Athia Rahman
**Konteks:** UAS, lanjutan UTS CPMK 0502
**Status:** Draf v4, 16 Desember 2026

> Asumsi yang perlu dicek: deadline, rubrik UAS, dan jumlah anggota belum diketahui. PRD ini mengasumsikan dikerjakan sendiri dengan GPU Google Colab.

**Daftar isi:** 1. Latar belakang · 2. Tujuan dan kriteria sukses · 3. Pengguna dan alur · 4. Kebutuhan fungsional · 5. Arsitektur dan tech stack · 6. Struktur folder · 7. Proses CRISP-DM · 8. Tahapan · 9. Risiko · 10. Deliverable

## 1. Latar belakang
Requirement yang tidak terukur atau bisa ditafsirkan ganda berisiko membuat hasil pengembangan tidak sesuai harapan. Prototipe UTS (IndoBERT, 3 kelas, saran berbasis kamus) sudah berjalan, tetapi:

- Data hanya 54 kalimat hasil generate AI, dengan data uji 11 kalimat (akurasi 0,82).
- Baseline TF-IDF + Logistic Regression mendapat 0,64 pada split yang sama, dan 0,70 ± 0,12 pada cross-validation berulang.
- Data mudah ditebak: 12 dari 18 kalimat "jelas" berangka, kelas lain tidak satu pun.
- Pencocokan kamus salah pada substring ("aman" cocok dengan "halaman").
- Saran untuk kalimat ambigu masih generik.

## 2. Tujuan dan kriteria sukses
1. Mendeteksi requirement yang vague atau ambigu dan menunjukkan penyebabnya.
2. Membantu pengguna menulis ulang requirement menjadi jelas dan terukur.
3. Membuktikan kinerja model dengan evaluasi yang dapat dipertanggungjawabkan.

**Di luar cakupan:** bahasa selain Indonesia, analisis konflik antar-requirement, pemrosesan dokumen PDF/DOCX utuh, dan deployment produksi.

### Kriteria sukses
| Ukuran | Target |
|---|---|
| Macro-F1 pada test set | ≥ 0,75 |
| Dibanding baseline terbaik | Lebih tinggi; jika tidak, dilaporkan dan dianalisis |
| Requirement hasil tulis ulang yang dinilai jelas oleh manusia (sampel 20) | ≥ 16 |
| Waktu respons deteksi di Colab | ≤ 3 detik per kalimat |

Angka target adalah usulan awal, bukan standar baku.

## 3. Pengguna dan alur
**Pengguna:** Mahasiswa informatika dan analis sistem pemula yang menyusun SKPL/SRS.

### Aturan gabungan model dan kamus
| Kondisi | Keputusan agen |
|---|---|
| Model: vague, kamus menemukan kata | Vague; tanyakan sesuai kata |
| Model: vague, kamus tidak menemukan kata | Vague; ajukan pertanyaan umum |
| Model: tidak vague, kamus menemukan kata, kalimat tanpa angka | "Perlu diperiksa"; pengguna memilih memperbaiki atau mengabaikan |
| Model: tidak vague, kamus menemukan kata, kalimat berangka | Ikuti model; kata ditampilkan sebagai catatan |
| Model: tidak vague, kamus tidak menemukan kata | Tidak vague |
| Model: ambigu | Ambigu; pola dipakai untuk menyusun tafsiran |
| Model: tidak ambigu | Tidak ambigu; pola tidak dijalankan |

Kalimat disebut **jelas** hanya jika tidak vague, tidak ambigu, dan tidak berstatus "perlu diperiksa". Aturan yang sama dipakai saat memeriksa ulang hasil tulis ulang.

### Alur agen
1. Pengguna memasukkan satu requirement.
2. Agen mendeteksi label: jelas, vague, ambigu, atau vague sekaligus ambigu.
3. Jika bermasalah, agen menunjukkan penyebab dan mengajukan pertanyaan klarifikasi (ambigu: tampilkan 2 tafsiran untuk dipilih).
4. Pengguna menjawab.
5. Agen menulis ulang requirement, lalu memeriksanya lagi.
6. Maksimal 2 putaran klarifikasi. Jika masih bermasalah, agen menampilkan sisa masalahnya.

## 4. Kebutuhan fungsional
| ID | Kebutuhan | Prioritas | Kriteria diterima |
|---|---|---|---|
| F1 | Klasifikasi multi-label (vague, ambigu; keduanya negatif = jelas) | Wajib | Tiap input mendapat label dan probabilitas per label |
| F2 | Menandai kata vague dengan batas kata | Wajib | "halaman" tidak terdeteksi sebagai "aman" |
| F3 | Pertanyaan klarifikasi untuk vague | Wajib | Ada pertanyaan untuk tiap kata terdeteksi, plus pertanyaan umum jika kata tidak ada di kamus |
| F4 | Dua tafsiran untuk ambigu | Wajib | Berlaku untuk pola "A dan/atau B yang ..."; pola lain mendapat saran umum |
| F4b | Tafsiran untuk kata ganti dan pola lain | Opsional | Dikerjakan hanya jika F1 sampai F5 selesai |
| F5 | Tulis ulang dari jawaban pengguna dan periksa ulang | Wajib | Hasil tulis ulang ditampilkan beserta label barunya |
| F6 | Demo antarmuka Gradio | Sebaiknya | Alur F1 sampai F5 dapat dicoba saat presentasi |
| F7 | Token classification untuk penyebab | Opsional | Dikerjakan hanya jika F1 sampai F5 selesai |

**Tanpa LLM.** Deteksi memakai model sendiri hasil fine-tuning IndoBERT pada dataset proyek. Resolusi memakai aturan dan template: kalimat ditulis ulang dengan mengisi jawaban pengguna ke pola yang sudah disiapkan. Pola di luar cakupan hanya mendapat saran, dan pengguna menulis ulang sendiri.

### Penanganan input
| Input | Respons |
|---|---|
| Kosong atau kurang dari 3 kata | Minta pengguna melengkapi kalimat |
| Lebih dari satu kalimat | Minta dimasukkan satu per satu |
| Terdeteksi bukan bahasa Indonesia (cek heuristik kata umum) | Tampilkan peringatan bahwa hasil mungkin tidak akurat |
| Melebihi `max_length` token | Tolak dan minta dipersingkat |
| Jawaban klarifikasi kosong atau tidak sesuai format | Ulangi pertanyaan dengan contoh |

### Kebutuhan non-fungsional
| ID | Aspek | Kriteria |
|---|---|---|
| N1 | Waktu respons | Deteksi ≤ 3 detik per kalimat di Colab |
| N2 | Reproduksibilitas | Seed, konfigurasi, dan versi pustaka tercatat; hasil dapat dijalankan ulang dari repositori dan dataset |
| N3 | Privasi | Dataset dianonimkan; input demo tidak disimpan tanpa persetujuan |
| N4 | Kemudahan pakai | 3 dari 3 pengguna uji dapat menyelesaikan satu perbaikan requirement tanpa dibantu |
| N5 | Ketahanan | Semua kasus pada tabel penanganan input lulus uji `pytest` |

## 5. Arsitektur dan tech stack
### Keputusan arsitektur

**Python modular sebagai inti, notebook tipis untuk menjalankan dan menjelaskan. Tanpa LangChain.**

| Opsi | Kelebihan | Kekurangan | Keputusan |
|---|---|---|---|
| Notebook penuh (cell) | Mudah didemokan | Urutan eksekusi rawan kacau, sulit diuji | Tidak |
| Modular saja | Rapi, bisa diuji | Kurang enak untuk presentasi | Tidak |
| Modular + notebook | Rapi dan tetap mudah dijelaskan | Perlu sedikit setup di Colab | **Dipakai** |
| LangChain/LangGraph | Berguna untuk orkestrasi LLM dan tool | Proyek ini tidak memakai LLM | Tidak |

Alur agen (deteksi, tanya, tulis ulang, cek ulang, maksimal 2 putaran) dibuat sebagai state machine Python biasa. Proyek ini tidak memakai LLM.

### Tech stack
| Kebutuhan | Pilihan |
|---|---|
| Bahasa | Python 3 |
| Model | PyTorch + Hugging Face `transformers`, `indobenchmark/indobert-base-p1` |
| Data | `pandas` |
| Baseline, split, metrik | `scikit-learn` (`StratifiedGroupKFold` untuk mencegah kebocoran) |
| Konfigurasi | YAML (`pyyaml`) |
| Anotasi | Google Sheets (atau Label Studio) |
| Visualisasi | `matplotlib` |
| Demo | Gradio |
| Pengujian | `pytest` |
| Komputasi | Google Colab GPU |
| Versi kode | Git + GitHub |

Kunci versi pustaka di `requirements.txt` setelah pipeline berjalan.

## 6. Struktur folder
```
ambiguity-agent/
├── README.md              cara menjalankan
├── requirements.txt       daftar pustaka
├── configs/config.yaml    nama model, seed, hyperparameter, path
├── data/
│   ├── raw/               kalimat asli, tidak diubah
│   ├── interim/           hasil bersih dan anotasi
│   └── processed/         train dan test final
├── docs/                  PRD, pedoman label
├── notebooks/
│   ├── 01_eda.ipynb       eksplorasi data
│   ├── 02_train.ipynb     jalankan training di Colab
│   └── 03_evaluasi.ipynb  hasil, grafik, attention
├── src/
│   ├── data/prepare.py    bersihkan, deduplikasi, validasi skema
│   ├── data/split.py      split per dokumen
│   ├── models/baseline.py aturan dan TF-IDF
│   ├── models/train.py    fine-tuning multi-label
│   ├── models/predict.py  muat model, prediksi
│   ├── agent/rules.py     kamus vague dan pola ambigu
│   ├── agent/resolver.py  pertanyaan, tafsiran, tulis ulang
│   ├── agent/pipeline.py  state machine agen
│   └── evaluate.py        metrik dan analisis kesalahan
├── app.py                 antarmuka Gradio
├── tests/                 uji kamus, skema data, alur agen
└── models/, reports/      bobot model (tidak di-commit) dan hasil
```

## 7. Proses CRISP-DM

### 7.1 Business Understanding
- **Masalah:** requirement vague atau ambigu berisiko disalahpahami pengembang.
- **Tujuan bisnis:** membantu penyusun SRS memperbaiki requirement sebelum dipakai.
- **Tujuan data mining:** klasifikasi multi-label (vague, ambigu) dengan target pada bagian 2.
- **Keluaran:** dokumen PRD ini.

### 7.2 Data Understanding
- **Sumber:** SKPL/SRS asli dengan izin; data AI hanya untuk latih dan ditandai di kolom `sumber`.
- **Eksplorasi:** distribusi label, panjang kalimat, proporsi berangka dan ber-"dan/atau" per kelas, duplikat, jumlah kalimat per dokumen.
- **Cek jalan pintas:** jika satu ciri sederhana hampir menentukan label, tambah kasus tandingan.

**Kriteria data**
| Masuk | Keluar |
|---|---|
| Satu requirement berbahasa Indonesia | Judul, deskripsi umum, potongan tabel |
| Istilah teknis Inggris diperbolehkan | Mayoritas berbahasa asing |
| Asal dokumen tercatat | Duplikat atau hampir sama |
| Izin dipakai | Memuat data pribadi yang tidak bisa dianonimkan |

**Definisi label**
| Label | Aturan | Contoh |
|---|---|---|
| vague | Ada kriteria yang tidak bisa diuji | "Sistem harus merespons dengan cepat." |
| ambigu | Ada dua tafsiran atau lebih | "Admin menghapus data buku dan anggota yang tidak aktif." |
| jelas | Bukan keduanya | "Sistem mengunci akun selama 15 menit setelah 5 kali gagal login." |

Target 300–500 kalimat, usahakan tiap label minimal 25%.

**Kasus sulit yang wajib ada:** jelas tanpa angka, vague berangka, dan ber-"dan" tetapi tidak ambigu.

### 7.3 Data Preparation
1. Ekstrak satu kalimat requirement per baris.
2. Anonimkan, normalkan spasi, hapus duplikat. Jangan lakukan stemming atau hapus stopword: kata seperti "dan", "atau", "yang" justru penentu ambiguitas.
3. Anotasi dengan pedoman, hitung Cohen's kappa per label pada minimal 100 kalimat oleh 2 anotator (target ≥ 0,70), selesaikan perbedaan.
4. Kunci test set 20% (data asli, per dokumen), sisanya 5-fold.
5. Tokenisasi WordPiece; tentukan `max_length` dari distribusi panjang.

Skema: `id, kalimat, vague, ambigu, jenis_ambigu, kata_penyebab, sumber, id_dokumen`

### 7.4 Modeling
1. Baseline aturan, lalu TF-IDF + Logistic Regression.
2. IndoBERT dengan 2 output sigmoid dan `BCEWithLogitsLoss`.
3. Titik awal: learning rate 2e-5, batch 16, 3–6 epoch.
4. Pilih hyperparameter, jumlah epoch, dan threshold dari 5-fold (rata-rata macro-F1 dan prediksi out-of-fold).
5. Latih ulang konfigurasi terpilih pada seluruh data non-test dengan 3 seed. Seed untuk demo ditetapkan sebelum melihat hasil test (42).
6. Modul resolusi berbasis aturan dan template.

### 7.5 Evaluation
- **Model:** tiap dari 3 model diuji satu kali pada test set; laporkan macro-F1, precision/recall per label, confusion matrix per label, rata-rata ± simpangan baku.
- **Perbandingan:** laporkan model saja, baseline, dan gabungan model + kamus. Sertakan interval kepercayaan bootstrap untuk selisih dengan baseline; jika interval mencakup nol, jangan klaim model lebih baik.
- **Agen:** 20 hasil tulis ulang dinilai manusia (jelas, makna tidak berubah), target ≥ 16.
- **Analisis kesalahan:** minimal 10 contoh salah (atau semuanya jika kurang) beserta dugaan penyebab, dikelompokkan menurut jenis, misalnya cakupan "dan", rujukan, kata di luar kamus.
- **Keputusan:** jika target tidak tercapai, kembali ke data (7.2 atau 7.3) dengan memakai data validasi. Test set tidak dipakai untuk menyetel.

### 7.6 Deployment
| Opsi | Catatan |
|---|---|
| Gradio dari Colab (`share=True`) | **Dipakai untuk presentasi**; gratis, tautan sementara |
| Gradio lokal di laptop | Cadangan; jalan di CPU |
| Hugging Face Spaces | Gradio di `cpu-basic` butuh langganan PRO |

- Simpan model dan tokenizer dengan `save_pretrained` ke Google Drive atau Hugging Face Hub.
- Jangan simpan token di kode.
- Pemantauan sederhana: catat kasus salah dari uji pengguna untuk iterasi berikutnya (dengan persetujuan).

## 8. Tahapan
| Tahap | Keluaran |
|---|---|
| 1 | Kerangka folder, pemindahan kode UTS, perbaikan bug kamus |
| 2 | Pedoman label, pengumpulan data |
| 3 | Anotasi, kappa, pembagian data |
| 4 | Baseline dan fine-tuning |
| 5 | Alur agen dan antarmuka Gradio |
| 6 | Evaluasi, analisis kesalahan |
| 7 | Demo, slide, latihan presentasi |

## 9. Risiko
| Risiko | Mitigasi |
|---|---|
| Data asli sulit didapat | Turunkan target ke 200 kalimat dan laporkan sebagai keterbatasan |
| Tidak ada anotator kedua | Labeli ulang sampel setelah beberapa hari, sebut sebagai konsistensi intra-anotator |
| Label tidak seimbang | Class weight, laporkan metrik per label |
| Demo gagal saat presentasi | Siapkan rekaman layar dan keluaran notebook tersimpan |
| Waktu mepet | Kerjakan F1, F2, evaluasi, lalu F3 sampai F5 |

## 10. Deliverable
Kode dan notebook, `dataset_requirement.csv`, pedoman label, demo, dan slide presentasi.
