"""Kamus kata vague dan pola ambiguitas berbasis aturan."""

import re
from typing import Optional

# Kamus kata vague + pertanyaan klarifikasi (dipindahkan dari prototipe UTS)
KAMUS_VAGUE: dict[str, str] = {
    "secepat mungkin": "Tentukan batas waktu yang konkret (contoh: maksimum 2 detik).",
    "sesegera mungkin": "Tentukan batas waktu yang konkret (contoh: dalam 1 menit).",
    "cepat": "Berapa batas waktu respons yang diharapkan (contoh: maksimum 2 detik)?",
    "user-friendly": "Apa ukuran kemudahan penggunaan (contoh: pengguna baru menyelesaikan tugas utama dalam 5 menit)?",
    "mudah": "Apa ukuran kemudahan (contoh: maksimal 3 klik untuk mencapai fitur utama)?",
    "banyak": "Sebutkan jumlah konkret (contoh: 500 pengguna bersamaan).",
    "handal": "Apa ukuran keandalan (contoh: ketersediaan 99,5% per bulan)?",
    "fleksibel": "Perubahan apa saja yang harus didukung dan seberapa cepat penerapannya?",
    "aman": "Ancaman apa yang dicegah dan standar apa yang dipakai (contoh: enkripsi, autentikasi dua faktor)?",
    "wajar": "Tentukan nilai batas yang konkret.",
    "baik": "Apa metrik dan target yang diukur?",
    "lancar": "Apa indikator lancar (contoh: tingkat kegagalan transaksi di bawah 1%)?",
    "ringan": "Tentukan batas memori/ukuran aplikasi (contoh: maksimum 100 MB).",
    "efisien": "Apa metrik efisiensi dan targetnya?",
    "akurat": "Tentukan tingkat akurasi minimal (contoh: 95%).",
    "stabil": "Apa ukuran stabil (contoh: maksimal 1 gangguan per bulan)?",
    "modern": "Apa kriteria tampilan modern yang dimaksud (contoh: mengikuti pedoman desain tertentu)?",
    "menarik": "Apa kriteria menarik yang dapat diukur (contoh: skor kepuasan pengguna minimal 4/5)?",
}

PERTANYAAN_VAGUE_UMUM = (
    "Terdapat istilah yang belum terukur. Ganti dengan nilai, metrik, atau batas yang konkret."
)

# Pola koordinasi ambigu: "<A> dan/atau <B> yang <C>"
_AMBIGU_KOORDINASI_RE = re.compile(
    r"(?P<before>.*?)\b(?P<a>[^\s,;]+(?:\s+[^\s,;]+){0,3})\s+"
    r"(?P<conj>dan/atau|dan|atau)\s+"
    r"(?P<b>[^\s,;]+(?:\s+[^\s,;]+){0,3})\s+"
    r"yang\s+(?P<modifier>[^.?!]+)",
    re.IGNORECASE,
)


def find_vague_words(text: str, kamus: Optional[dict[str, str]] = None) -> list[str]:
    """Temukan kata/frasa vague pada teks dengan pencocokan batas kata.

    Frasa yang lebih panjang dicek terlebih dahulu agar tidak tumpang tindih
    (misalnya 'secepat mungkin' tidak memicu 'cepat'), dan batas kata memastikan
    substring seperti 'aman' di dalam 'halaman' tidak ikut terdeteksi.
    """
    vocab = kamus if kamus is not None else KAMUS_VAGUE
    remaining = text.lower()
    found: list[str] = []

    for term in sorted(vocab, key=len, reverse=True):
        pattern = re.compile(rf"(?<!\w){re.escape(term.lower())}(?!\w)")
        if pattern.search(remaining):
            found.append(term)
            # Kosongkan kecocokan agar frasa lebih pendek di dalamnya tidak terhitung ganda
            remaining = pattern.sub(lambda m: " " * len(m.group(0)), remaining)

    return found


def has_number(text: str) -> bool:
    """Periksa apakah kalimat mengandung angka terukur."""
    return bool(re.search(r"\d", text))


def match_ambigu_coordination(text: str) -> Optional[dict[str, str]]:
    """Ekstrak komponen pola 'A dan/atau B yang ...' jika ada."""
    match = _AMBIGU_KOORDINASI_RE.search(text.strip())
    if not match:
        return None
    return {
        "before": match.group("before").strip(),
        "a": match.group("a").strip(),
        "conj": match.group("conj").lower(),
        "b": match.group("b").strip(),
        "modifier": match.group("modifier").strip(),
    }
