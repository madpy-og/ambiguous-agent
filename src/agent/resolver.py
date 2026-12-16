"""Modul resolusi berbasis aturan dan template (pertanyaan, 2 tafsiran, tulis ulang)."""

import re

from src.agent.rules import (
    KAMUS_VAGUE,
    PERTANYAAN_VAGUE_UMUM,
    match_ambigu_coordination,
)

SARAN_AMBIGU_UMUM = (
    "Struktur kalimat berpotensi memiliki lebih dari satu tafsiran. "
    "Pecah menjadi beberapa requirement terpisah atau perjelas cakupan dan rujukan katanya."
)


def build_vague_questions(kata_penyebab: list[str], use_general_fallback: bool = True) -> list[str]:
    """Susun daftar pertanyaan klarifikasi untuk kata vague yang terdeteksi."""
    questions: list[str] = []
    for kata in kata_penyebab:
        if kata in KAMUS_VAGUE:
            questions.append(f"Kata '{kata}' belum terukur. {KAMUS_VAGUE[kata]}")
    if not questions and use_general_fallback:
        questions.append(PERTANYAAN_VAGUE_UMUM)
    return questions


def build_ambigu_interpretations(kalimat: str) -> dict[str, object]:
    """Susun 2 tafsiran untuk pola 'A dan/atau B yang ...', atau saran umum untuk pola lain."""
    parsed = match_ambigu_coordination(kalimat)
    if not parsed:
        return {
            "has_pattern": False,
            "interpretations": [],
            "message": SARAN_AMBIGU_UMUM,
            "parsed": None,
        }

    a = parsed["a"]
    conj = parsed["conj"]
    b = parsed["b"]
    mod = parsed["modifier"]

    tafsiran_1 = f"1) '{mod}' hanya berlaku untuk '{b}' (bukan '{a}')."
    tafsiran_2 = f"2) '{mod}' berlaku untuk kedua unsur: '{a}' {conj} '{b}'."
    return {
        "has_pattern": True,
        "interpretations": [tafsiran_1, tafsiran_2],
        "message": (
            f"Pola '{a} {conj} {b} yang {mod}' memiliki dua tafsiran:\n"
            f"{tafsiran_1}\n{tafsiran_2}\n"
            "Pilih nomor tafsiran (1 atau 2)."
        ),
        "parsed": parsed,
    }


def rewrite_vague_sentence(
    kalimat: str,
    kata_penyebab: list[str],
    jawaban: str,
) -> str:
    """Tulis ulang kalimat vague dengan menyisipkan jawaban terukur pengguna."""
    answer = jawaban.strip().rstrip(".")
    if not answer:
        return kalimat

    # Jika jawaban berbentuk "kata=nilai; kata2=nilai2", terapkan per kata
    if "=" in answer and kata_penyebab:
        updated = kalimat
        for part in answer.split(";"):
            if "=" not in part:
                continue
            k, v = [x.strip() for x in part.split("=", 1)]
            if k and v:
                updated = re.sub(
                    rf"(?<!\w){re.escape(k)}(?!\w)",
                    v,
                    updated,
                    count=1,
                    flags=re.IGNORECASE,
                )
        return updated

    # Jika hanya 1 kata penyebab dan ditemukan di kalimat, ganti langsung
    if len(kata_penyebab) == 1:
        kata = kata_penyebab[0]
        pattern = re.compile(rf"(?<!\w){re.escape(kata)}(?!\w)", re.IGNORECASE)
        if pattern.search(kalimat):
            return pattern.sub(answer, kalimat, count=1)

    # Fallback: tambahkan spesifikasi terukur di akhir kalimat
    base = kalimat.strip().rstrip(".!?")
    return f"{base} ({answer})."


def rewrite_ambigu_sentence(kalimat: str, pilihan: str) -> str | None:
    """Tulis ulang kalimat pola 'A dan/atau B yang ...' sesuai pilihan tafsiran (1 atau 2)."""
    parsed = match_ambigu_coordination(kalimat)
    if not parsed:
        return None

    choice = pilihan.strip()
    if choice not in {"1", "2"}:
        return None

    before = parsed["before"]
    a = parsed["a"]
    conj = parsed["conj"]
    b = parsed["b"]
    mod = parsed["modifier"]

    prefix = f"{before} " if before else ""
    if choice == "1":
        # Hanya B yang memiliki modifier
        if conj == "atau":
            return f"{prefix}{a}, atau khusus untuk {b} yang {mod}."
        return f"{prefix}{a}, serta khusus untuk {b} yang {mod}."

    # Pilihan 2: kedua unsur memiliki modifier secara eksplisit
    return f"{prefix}{a} yang {mod} {conj} {b} yang {mod}."
