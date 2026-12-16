"""Unit test untuk penanganan input, aturan gabungan model+kamus, dan alur state machine agen."""

from src.agent.pipeline import RequirementAgent, validate_input_text
from src.agent.resolver import build_ambigu_interpretations, rewrite_ambigu_sentence


def _make_mock_agent(pred_map: dict[str, dict] | None = None, default_pred=None):
    default = default_pred or {"vague": False, "ambigu": False, "prob_vague": 0.1, "prob_ambigu": 0.1}

    def _predict(text: str):
        if pred_map and text in pred_map:
            return pred_map[text]
        return default

    return RequirementAgent(predict_fn=_predict, max_length=64, max_rounds=2)


def test_input_handling_empty_and_short():
    assert validate_input_text("")["ok"] is False
    assert validate_input_text("Sistem cepat")["ok"] is False


def test_input_handling_multiple_sentences():
    res = validate_input_text("Sistem harus cepat. Aplikasi harus aman.")
    assert res["ok"] is False
    assert "lebih dari satu kalimat" in res["error"].lower()


def test_input_handling_exceeds_max_length():
    long_text = " ".join(["sistem"] * 50)
    res = validate_input_text(long_text, max_length=64)
    assert res["ok"] is False
    assert "melebihi batas" in res["error"].lower()


def test_input_handling_non_indonesian_warning():
    res = validate_input_text("The system must respond very fast.")
    assert res["ok"] is True
    assert res["warning"] is not None


def test_combined_rule_perlu_diperiksa_and_ignore():
    agent = _make_mock_agent()
    st = agent.start("Sistem harus berjalan cepat saat diakses.")
    assert st.status == "needs_clarification"
    assert st.needs_check is True
    assert st.vague is False

    # Pengguna memilih mengabaikan
    st2 = agent.submit_clarification(st, vague_answer="abaikan")
    assert st2.status == "clear"


def test_combined_rule_not_vague_with_number_follows_model():
    agent = _make_mock_agent()
    st = agent.start("Sistem harus merespons cepat dalam 2 detik.")
    assert st.status == "clear"
    assert len(st.notes) == 1


def test_vague_clarification_and_rewrite_flow():
    kal = "Sistem harus merespons dengan cepat."
    rewritten = "Sistem harus merespons dengan maksimum 2 detik."
    agent = _make_mock_agent(
        pred_map={
            kal: {"vague": True, "ambigu": False, "prob_vague": 0.9, "prob_ambigu": 0.1},
            rewritten: {"vague": False, "ambigu": False, "prob_vague": 0.1, "prob_ambigu": 0.1},
        }
    )
    st1 = agent.start(kal)
    assert st1.status == "needs_clarification"
    assert st1.round == 1
    assert any("cepat" in q for q in st1.vague_questions)

    # Jawaban kosong harus diulang
    st_empty = agent.submit_clarification(st1, vague_answer="")
    assert st_empty.status == "needs_clarification"
    assert "tidak boleh kosong" in st_empty.message.lower()

    # Jawaban valid -> tulis ulang -> periksa ulang -> clear
    st2 = agent.submit_clarification(st1, vague_answer="maksimum 2 detik")
    assert st2.current_text == rewritten
    assert st2.status == "clear"


def test_ambigu_two_interpretations_and_rewrite():
    kal = "Admin menghapus data buku dan anggota yang tidak aktif."
    info = build_ambigu_interpretations(kal)
    assert info["has_pattern"] is True
    assert len(info["interpretations"]) == 2

    rw1 = rewrite_ambigu_sentence(kal, "1")
    rw2 = rewrite_ambigu_sentence(kal, "2")
    assert rw1 is not None and "khusus untuk anggota yang tidak aktif" in rw1
    assert rw2 is not None and "buku yang tidak aktif dan anggota yang tidak aktif" in rw2


def test_max_two_rounds_cap():
    agent = _make_mock_agent(
        default_pred={"vague": True, "ambigu": False, "prob_vague": 0.9, "prob_ambigu": 0.1}
    )
    st1 = agent.start("Sistem harus cepat.")
    assert st1.round == 1

    st2 = agent.submit_clarification(st1, vague_answer="kurang dari 2 detik")
    assert st2.round == 2
    assert st2.status == "needs_clarification"

    st3 = agent.submit_clarification(st2, vague_answer="tetap cepat")
    assert st3.status == "max_rounds_reached"
