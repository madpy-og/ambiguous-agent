# Pedoman Anotasi Dataset Requirement (Bahasa Indonesia)

Dokumen ini menjadi acuan tunggal pelabelan dataset pada proyek **Agen Deteksi dan Resolusi Ambiguitas Software Requirement** sesuai [PRD.md](../PRD.md).

Setiap kalimat dinilai **sendiri, tanpa konteks kalimat lain**, karena agen menerima satu requirement per input.

## 1. Kriteria Data

| Masuk | Keluar (Dibuang) |
|---|---|
| Satu kalimat requirement berbahasa Indonesia | Judul bab, profil pengguna, latar belakang, potongan tabel |
| Istilah teknis bahasa Inggris diperbolehkan (mis. *login*, *upload*) | Mayoritas kalimat berbahasa asing |
| Asal dokumen (`id_dokumen`) dan `sumber` tercatat | Duplikat, hampir sama, atau kalimat terpotong |
| Memiliki izin penggunaan dan sudah dianonimkan | Memuat data pribadi yang tidak dapat dianonimkan |

**Target dataset:** 300–500 kalimat, usahakan tiap label (`vague` dan `ambigu`) minimal 25%. Data hasil generate AI / augmentasi (`ai_augmentasi`) **hanya** digunakan untuk data latih dan wajib ditandai di kolom `sumber`.

## 2. Aturan Label `vague = 1`

Ada kriteria, sifat, atau ukuran yang **tidak bisa diuji secara objektif**.

| Kasus | Label | Catatan |
|---|---|---|
| `"cepat"`, `"mudah"`, `"baik"`, `"kuat"`, `"intuitif"` tanpa ukuran | `1` | Jika ukuran yang jelas menyertai, nilai ukurannya |
| `"lengkap"` berarti semua anggota himpunan yang jelas (`"daftar lengkap mahasiswa"`) atau rinciannya tertutup (`"mulai dari ... hingga"`) | `0` | |
| `"lengkap"` tanpa kriteria atau dengan rincian terbuka (`"seperti"`) | `1` | |
| `"jika diperlukan"` untuk aksi opsional pengguna | `0` | |
| `"jika diperlukan"` sebagai syarat perilaku sistem atau data wajib | `1` | |
| Klaim manfaat tanpa ukuran (`"memudahkan"`, `"meningkatkan efisiensi"`) | `1` | |
| Nama field, tombol, menu, atau `"baik ... maupun"` | `0` | Bukan kriteria mutu |
| `"yang diinginkan"` berarti pilihan pengguna | `0` | |

- *Contoh `vague=1, ambigu=0`:* `"Sistem harus merespons dengan cepat."`

## 3. Aturan Label `ambigu = 1`

Ada dua tafsiran atau lebih yang **masuk akal**. Keberadaan kata `"dan"`, `"atau"`, `"yang"` saja tidak cukup.

- **`koordinasi`:** cakupan keterangan bisa merujuk ke satu atau kedua unsur (`"Admin menghapus data buku dan anggota yang tidak aktif."`).
- **`rujukan`:** kata ganti memiliki lebih dari satu rujukan, atau rujukannya tidak ada di kalimat (`"Ini"`, `"Hal ini"`, `"ID tersebut"`).
- Dua langkah berurutan (`"membuka menu dan memilih data"`) **bukan** ambigu.
- **`jelas` (`vague=0, ambigu=0`):** terukur/dapat diuji dan hanya memiliki satu tafsiran (mis. `"Sistem mengunci akun selama 15 menit setelah 5 kali gagal login."`).
- **`vague` sekaligus `ambigu` (`vague=1, ambigu=1`):** mengandung istilah tidak terukur sekaligus bisa ditafsirkan ganda.

## 4. Kasus Sulit yang Wajib Ada

Untuk mencegah model menebak lewat jalan pintas (seperti mengandalkan keberadaan angka atau kata `"dan"`):

1. **Jelas tanpa angka:** Kalimat jelas/terukur meski tidak memuat angka.
2. **Vague berangka:** Kalimat tetap vague meski ada angka.
3. **Ber-"dan" tetapi tidak ambigu:** Memakai `"dan"` namun cakupannya tunggal dan jelas.

## 5. Skema & Format Kolom CSV

Header wajib pada [dataset_requirement.csv](../data/raw/dataset_requirement.csv):

| Kolom | Tipe / Nilai | Keterangan |
|---|---|---|
| `id` | string | ID unik baris (mis. `REQ-0001`) |
| `kalimat` | string | Satu kalimat requirement utuh (jangan di-stem atau hapus stopword) |
| `vague` | `0` atau `1` | Label ketidakterukuran |
| `ambigu` | `0` atau `1` | Label ambiguitas |
| `jenis_ambigu` | string | `koordinasi`, `rujukan`, `lainnya`, atau kosong jika `ambigu=0` |
| `kata_penyebab` | string | Dikutip **persis** dari kalimat, dipisah `;`. Kosong jika kedua label `0` |
| `sumber` | string | `skpl_pdf`, `dataset_excel`, atau `ai_augmentasi` |
| `id_dokumen` | string | Pengelompokan dokumen asal untuk `StratifiedGroupKFold` |

## 6. Konsistensi Anotasi

- Hitung **Cohen's kappa** per label pada minimal **100 kalimat** oleh 2 anotator (target `>= 0,70`), lalu selesaikan perbedaan sebelum pembagian dataset.
- Jika tidak ada anotator kedua, lakukan pelabelan ulang pada sampel setelah beberapa hari dan laporkan sebagai konsistensi intra-anotator.
