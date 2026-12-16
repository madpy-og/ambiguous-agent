# Pedoman Anotasi Dataset Requirement (Bahasa Indonesia)

Dokumen ini menjadi acuan pelabelan dataset pada proyek **Agen Deteksi dan Resolusi Ambiguitas Software Requirement** sesuai [PRD.md](../PRD.md).

## 1. Kriteria Data

| Masuk | Keluar (Dibuang) |
|---|---|
| Satu kalimat requirement berbahasa Indonesia | Judul bab, deskripsi umum, potongan tabel |
| Istilah teknis bahasa Inggris diperbolehkan (mis. *login*, *upload*) | Mayoritas kalimat berbahasa asing |
| Asal dokumen (`id_dokumen`) dan `sumber` tercatat | Duplikat atau hampir sama |
| Memiliki izin penggunaan dan sudah dianonimkan | Memuat data pribadi yang tidak dapat dianonimkan |

**Target dataset:** 300–500 kalimat, usahakan tiap label (`vague` dan `ambigu`) minimal 25%. Data hasil generate AI **hanya** digunakan untuk data latih dan wajib ditandai di kolom `sumber`.

## 2. Definisi Label (Multi-label)

Setiap kalimat dinilai secara independen untuk dua kolom biner (`0` atau `1`):

- **`vague` (`1` jika ya, `0` jika tidak):**
  Ada kriteria, sifat, atau ukuran yang **tidak bisa diuji secara objektif**.
  - *Contoh `vague=1, ambigu=0`:* `"Sistem harus merespons dengan cepat."`
- **`ambigu` (`1` jika ya, `0` jika tidak):**
  Struktur atau rujukan kalimat memiliki **dua tafsiran atau lebih** yang berbeda maknanya.
  - *Contoh `vague=0, ambigu=1`:* `"Admin menghapus data buku dan anggota yang tidak aktif."` (Apakah hanya anggota yang tidak aktif, atau buku dan anggota keduanya tidak aktif?)
- **`jelas` (`vague=0, ambigu=0`):**
  Terukur/dapat diuji dan hanya memiliki satu tafsiran.
  - *Contoh:* `"Sistem mengunci akun selama 15 menit setelah 5 kali gagal login."`
- **`vague` sekaligus `ambigu` (`vague=1, ambigu=1`):**
  Mengandung istilah tidak terukur sekaligus bisa ditafsirkan ganda.
  - *Contoh:* `"Admin dapat meninjau laporan dan pengajuan yang masuk secara cepat."`

## 3. Kasus Sulit yang Wajib Ada

Untuk mencegah model menebak lewat jalan pintas (seperti mengandalkan keberadaan angka atau kata `"dan"`):

1. **Jelas tanpa angka:** Kalimat jelas/terukur meski tidak memuat angka (mis. `"Sistem mengirim email konfirmasi setelah pengguna menekan tombol simpan."`).
2. **Vague berangka:** Kalimat tetap vague meski ada angka (mis. `"Sistem menampilkan maksimal 10 data dengan cepat."`).
3. **Ber-"dan" tetapi tidak ambigu:** Memakai `"dan"` namun cakupannya tunggal dan jelas (mis. `"Pengguna memasukkan username dan password untuk masuk ke sistem."`).

## 4. Skema Kolom CSV

Gunakan header persis berikut pada `data/raw/dataset_requirement.csv`:

| Kolom | Tipe / Nilai | Keterangan |
|---|---|---|
| `id` | string / int | ID unik baris (mis. `REQ-001`) |
| `kalimat` | string | Satu kalimat requirement utuh (jangan di-stem atau hapus stopword) |
| `vague` | `0` atau `1` | Label ketidakterukuran |
| `ambigu` | `0` atau `1` | Label ambiguitas |
| `jenis_ambigu` | string | Mis. `koordinasi`, `rujukan`, `lainnya`, atau kosong jika `ambigu=0` |
| `kata_penyebab` | string | Kata/frasa pemicu (pisahkan dengan `;` jika lebih dari satu) |
| `sumber` | string | Mis. `srs_asli` atau `ai_generated` |
| `id_dokumen` | string | Pengelompokan dokumen asal untuk `StratifiedGroupKFold` |

## 5. Konsistensi Anotasi

- Hitung **Cohen's kappa** per label pada minimal **100 kalimat** oleh 2 anotator (target `>= 0,70`), lalu selesaikan perbedaan sebelum pembagian dataset.
- Jika tidak ada anotator kedua, lakukan pelabelan ulang pada sampel setelah beberapa hari dan laporkan sebagai konsistensi intra-anotator.
