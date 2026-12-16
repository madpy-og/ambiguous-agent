"""Unit test untuk modul kamus dan pola aturan."""

from src.agent.rules import find_vague_words, has_number, match_ambigu_coordination


def test_word_boundary_prevents_substring_match():
    assert find_vague_words("Pengguna dapat membuka halaman utama.") == []
    assert find_vague_words("Sistem harus aman dari akses tidak sah.") == ["aman"]


def test_longest_phrase_matched_first():
    assert find_vague_words("Sistem harus merespons secepat mungkin.") == ["secepat mungkin"]
    assert find_vague_words("Aplikasi harus cepat dan mudah digunakan.") == ["cepat", "mudah"]


def test_hyphenated_vague_term():
    assert find_vague_words("Antarmuka harus user-friendly.") == ["user-friendly"]


def test_has_number():
    assert has_number("Sistem merespons dalam maksimal 2 detik.") is True
    assert has_number("Sistem merespons dengan cepat.") is False


def test_match_ambigu_coordination():
    parsed = match_ambigu_coordination(
        "Admin menghapus data buku dan anggota yang tidak aktif."
    )
    assert parsed is not None
    assert parsed["conj"] == "dan"
    assert parsed["modifier"] == "tidak aktif"
