"""Ekstrak kandidat kalimat requirement dari sumber di data/raw/sources/ ke CSV."""

import csv
import re
from pathlib import Path

import openpyxl
from pypdf import PdfReader

from src.agent.rules import find_vague_words, match_ambigu_coordination

ROOT = Path(__file__).resolve().parents[2]
SOURCES_DIR = ROOT / "data" / "raw" / "sources"
OUTPUT_CSV = ROOT / "data" / "raw" / "dataset_requirement.csv"

_REQ_CUES = re.compile(
    r"\b(sistem|system|aplikasi|perangkat lunak|software|pengguna|user|admin|"
    r"kasir|nasabah|manajer|pelanggan|karyawan|mahasiswa|dosen|kaprodi|"
    r"dapat|harus|mampu|akan|memungkinkan|menampilkan|menyimpan|melakukan|"
    r"memilih|memasukkan|mengirim|mencatat|menghasilkan|memvalidasi)\b",
    re.IGNORECASE,
)

_NOISE_RE = re.compile(
    r"(dilarang untuk me-reproduksi|template dokumen ini|halaman \d+ dari \d+|"
    r"\.{3,}|bab [ivx]+|daftar pustaka|berdasarkan ruang lingkup|"
    r"kebutuhan fungsional merupakan|berikut adalah|tabel \d+|gambar \d+)",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Pecah teks menjadi kalimat tunggal dengan menjaga singkatan dan angka."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(
        r"\b(Rp|No|PT|CV|dr|Dr|Prof|H|Hj|S\.T|M\.Kom|dkk|dsb|dll|mis|hal)\.",
        r"\1<DOT>",
        text,
    )
    text = re.sub(r"(\d)\.(?=\d)", r"\1<DOT>", text)
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def clean_pdf_text(text: str) -> str:
    """Bersihkan header/footer umum dan pemenggalan kata di PDF."""
    text = re.sub(r"Teknik Informatika UPR\s+SKPL-\d+\s+Halaman \d+ dari \d+", " ", text)
    text = re.sub(r"Template dokumen ini.*?Palangka Raya\.", " ", text)
    text = re.sub(
        r"Program Studi\s+Magister Teknik Informatika.*?Informatika",
        " ",
        text,
        flags=re.S,
    )
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text


def extract_from_excel(path: Path) -> list[dict[str, str]]:
    """Ekstrak kalimat Bahasa Indonesia dari dataset Excel."""
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.active
    rows: list[dict[str, str]] = []

    for row in ws.iter_rows(min_row=3, values_only=True):
        app = str(row[1] or "").strip()
        indo = str(row[6] or "").strip()
        if not indo:
            continue
        doc_id = "geprek_resto" if "Geprek" in app else "academic_system"
        for sent in split_sentences(indo):
            words = sent.split()
            if 4 <= len(words) <= 60:
                rows.append(
                    {
                        "kalimat": sent,
                        "sumber": "dataset_excel",
                        "id_dokumen": doc_id,
                    }
                )
    return rows


def extract_from_pdf(
    path: Path, doc_id: str, page_ranges: list[tuple[int, int]]
) -> list[dict[str, str]]:
    """Ekstrak kandidat kalimat requirement dari rentang halaman SKPL PDF."""
    reader = PdfReader(str(path))
    pages_text = []
    for start, end in page_ranges:
        for idx in range(start, min(end, len(reader.pages))):
            pages_text.append(reader.pages[idx].extract_text() or "")

    cleaned = clean_pdf_text("\n".join(pages_text))
    rows: list[dict[str, str]] = []
    for sent in split_sentences(cleaned):
        sent_clean = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", sent).strip()
        words = sent_clean.split()
        if (
            5 <= len(words) <= 55
            and _REQ_CUES.search(sent_clean)
            and not _NOISE_RE.search(sent_clean)
        ):
            rows.append(
                {
                    "kalimat": sent_clean,
                    "sumber": "skpl_pdf",
                    "id_dokumen": doc_id,
                }
            )
    return rows


def main() -> None:
    """Jalankan ekstraksi, deduplikasi, dan simpan draf ke dataset_requirement.csv."""
    candidates: list[dict[str, str]] = []

    excel_path = SOURCES_DIR / "dataset_01_geprek_akademik.xlsx"
    if excel_path.exists():
        candidates.extend(extract_from_excel(excel_path))

    pdf_specs = [
        ("skpl_01_atm", "skpl_01_atm.pdf", [(3, 9)]),
        ("skpl_02_kasir_jersey", "skpl_02_kasir_jersey.pdf", [(14, 18), (52, 55)]),
        ("skpl_03_kasirpro_dani", "skpl_03_kasirpro_dani.pdf", [(6, 17)]),
        ("skpl_04_mguide_wisata", "skpl_04_mguide_wisata.pdf", [(7, 14)]),
        ("skpl_05_manajemen_restoran", "skpl_05_manajemen_restoran.pdf", [(5, 6)]),
    ]
    for doc_id, fname, ranges in pdf_specs:
        pdf_path = SOURCES_DIR / fname
        if pdf_path.exists():
            candidates.extend(extract_from_pdf(pdf_path, doc_id, ranges))

    # Deduplikasi berdasarkan teks kalimat yang dinormalisasi
    seen: set[str] = set()
    unique_rows: list[dict[str, str]] = []
    for item in candidates:
        norm = re.sub(r"\s+", " ", item["kalimat"].lower()).strip()
        if norm not in seen:
            seen.add(norm)
            unique_rows.append(item)

    fieldnames = [
        "id",
        "kalimat",
        "vague",
        "ambigu",
        "jenis_ambigu",
        "kata_penyebab",
        "sumber",
        "id_dokumen",
    ]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, item in enumerate(unique_rows, start=1):
            writer.writerow(
                {
                    "id": f"REQ-{idx:04d}",
                    "kalimat": item["kalimat"],
                    "vague": "",
                    "ambigu": "",
                    "jenis_ambigu": "",
                    "kata_penyebab": "",
                    "sumber": item["sumber"],
                    "id_dokumen": item["id_dokumen"],
                }
            )

    # Ringkasan diagnostik awal (hanya indikasi aturan, bukan label final)
    vague_hits = sum(1 for r in unique_rows if find_vague_words(r["kalimat"]))
    ambigu_hits = sum(1 for r in unique_rows if match_ambigu_coordination(r["kalimat"]))
    by_doc: dict[str, int] = {}
    for r in unique_rows:
        by_doc[r["id_dokumen"]] = by_doc.get(r["id_dokumen"], 0) + 1

    print(f"Total kalimat unik tersimpan: {len(unique_rows)} -> {OUTPUT_CSV}")
    print("Sebaran per id_dokumen:")
    for doc, count in sorted(by_doc.items()):
        print(f"  - {doc}: {count}")
    print(f"Indikasi awal kamus vague: {vague_hits} kalimat")
    print(f"Indikasi awal pola ambigu 'dan/atau ... yang': {ambigu_hits} kalimat")


if __name__ == "__main__":
    main()
