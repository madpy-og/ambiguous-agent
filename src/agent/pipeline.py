"""State machine agen deteksi dan resolusi ambiguitas requirement (maksimal 2 putaran)."""

from dataclasses import dataclass, field
import re
from typing import Callable

from src.agent.resolver import (
    build_ambigu_interpretations,
    build_vague_questions,
    rewrite_ambigu_sentence,
    rewrite_vague_sentence,
)
from src.agent.rules import find_vague_words, has_number

# Kata umum Bahasa Indonesia untuk heuristik cek bahasa (PRD Bagian 4)
_ID_COMMON_WORDS = {
    "sistem", "aplikasi", "perangkat", "lunak", "pengguna", "admin", "harus",
    "dapat", "akan", "untuk", "yang", "dengan", "pada", "dari", "dan", "atau",
    "tidak", "adalah", "dalam", "ke", "di", "oleh", "jika", "maka", "data",
    "fitur", "melakukan", "menampilkan", "menyimpan", "memasukkan", "nasabah",
    "mahasiswa", "dosen", "kasir", "pemilik", "pegawai", "laporan", "halaman",
    "tombol", "menu", "memilih", "mencatat", "mengirim", "memberikan", "layanan",
}


def validate_input_text(
    text: str,
    max_length: int = 64,
    token_len_fn: Callable[[str], int] | None = None,
) -> dict[str, object]:
    """Validasi input pengguna sesuai tabel penanganan input pada PRD Bagian 4."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    words = cleaned.split()

    if not cleaned or len(words) < 3:
        return {
            "ok": False,
            "error": "Kalimat terlalu pendek atau kosong. Masukkan minimal 3 kata requirement yang lengkap.",
            "warning": None,
        }

    # Cek lebih dari satu kalimat (abaikan titik pada angka/singkatan umum)
    protected = re.sub(r"\b(Rp|No|PT|CV|dr|Dr|Prof|dkk|dsb|dll|mis)\.", r"\1<DOT>", cleaned)
    protected = re.sub(r"(\d)\.(?=\d)", r"\1<DOT>", protected)
    sentences = [s.strip() for s in re.split(r"[.!?]+", protected) if s.strip()]
    if len(sentences) > 1:
        return {
            "ok": False,
            "error": "Terdeteksi lebih dari satu kalimat. Masukkan satu kalimat requirement per pemeriksaan.",
            "warning": None,
        }

    # Cek panjang token (atau estimasi kata * 1.6 jika tokenizer belum diberikan)
    tok_len = token_len_fn(cleaned) if token_len_fn else int(len(words) * 1.6)
    if tok_len > max_length:
        return {
            "ok": False,
            "error": f"Kalimat melebihi batas panjang ({tok_len} > {max_length} token). Mohon dipersingkat.",
            "warning": None,
        }

    # Heuristik bahasa Indonesia
    lower_words = {re.sub(r"[^\w-]", "", w.lower()) for w in words}
    id_hits = len(lower_words & _ID_COMMON_WORDS)
    warning = None
    if id_hits == 0:
        warning = (
            "Peringatan: kalimat terdeteksi mungkin bukan Bahasa Indonesia; "
            "hasil deteksi mungkin tidak akurat."
        )

    return {"ok": True, "error": None, "warning": warning, "cleaned": cleaned}


@dataclass
class AgentState:
    """Menyimpan state percakapan agen untuk satu requirement."""

    original_text: str
    current_text: str
    round: int = 0
    max_rounds: int = 2
    status: str = "init"  # init | invalid_input | clear | needs_clarification | max_rounds_reached
    vague: bool = False
    ambigu: bool = False
    needs_check: bool = False
    prob_vague: float = 0.0
    prob_ambigu: float = 0.0
    vague_words: list[str] = field(default_factory=list)
    vague_questions: list[str] = field(default_factory=list)
    ambigu_info: dict = field(default_factory=dict)
    warning: str | None = None
    notes: list[str] = field(default_factory=list)
    message: str = ""


class RequirementAgent:
    """State machine agen deteksi dan resolusi ambiguitas requirement."""

    def __init__(
        self,
        predict_fn: Callable[[str], dict[str, object]],
        max_length: int = 64,
        token_len_fn: Callable[[str], int] | None = None,
        max_rounds: int = 2,
    ) -> None:
        self.predict_fn = predict_fn
        self.max_length = max_length
        self.token_len_fn = token_len_fn
        self.max_rounds = max_rounds

    def _inspect(self, text: str, round_num: int, warning: str | None = None) -> AgentState:
        """Jalankan model + aturan kamus/pola sesuai tabel keputusan PRD Bagian 3."""
        pred = self.predict_fn(text)
        model_vague = bool(pred["vague"])
        model_ambigu = bool(pred["ambigu"])
        prob_vague = float(pred.get("prob_vague", 0.0))
        prob_ambigu = float(pred.get("prob_ambigu", 0.0))

        kamus_words = find_vague_words(text)
        berangka = has_number(text)

        vague_final = model_vague
        needs_check = False
        notes: list[str] = []
        vague_questions: list[str] = []

        if model_vague:
            vague_questions = build_vague_questions(kamus_words, use_general_fallback=True)
        else:
            if kamus_words and not berangka:
                needs_check = True
                vague_questions = build_vague_questions(kamus_words, use_general_fallback=False)
                notes.append(
                    f"Status 'perlu diperiksa': ditemukan kata {kamus_words} tanpa angka. "
                    "Anda dapat memperbaikinya atau ketik 'abaikan'."
                )
            elif kamus_words and berangka:
                notes.append(
                    f"Catatan: kata {kamus_words} terdeteksi, tetapi kalimat sudah memiliki angka terukur."
                )

        ambigu_info: dict = {}
        if model_ambigu:
            ambigu_info = build_ambigu_interpretations(text)

        is_clear = (not vague_final) and (not model_ambigu) and (not needs_check)
        if is_clear:
            status = "clear"
            msg = "Requirement sudah jelas dan terukur."
        elif round_num >= self.max_rounds:
            status = "max_rounds_reached"
            msg = "Batas maksimal 2 putaran tercapai. Masih terdapat sisa masalah pada requirement."
        else:
            status = "needs_clarification"
            msg = "Requirement perlu diklarifikasi."

        return AgentState(
            original_text=text,
            current_text=text,
            round=round_num,
            max_rounds=self.max_rounds,
            status=status,
            vague=vague_final,
            ambigu=model_ambigu,
            needs_check=needs_check,
            prob_vague=prob_vague,
            prob_ambigu=prob_ambigu,
            vague_words=kamus_words,
            vague_questions=vague_questions,
            ambigu_info=ambigu_info,
            warning=warning,
            notes=notes,
            message=msg,
        )

    def start(self, text: str) -> AgentState:
        """Mulai pemeriksaan satu requirement baru (Putaran 1)."""
        check = validate_input_text(
            text, max_length=self.max_length, token_len_fn=self.token_len_fn
        )
        if not check["ok"]:
            return AgentState(
                original_text=text,
                current_text=text,
                status="invalid_input",
                message=str(check["error"]),
            )

        cleaned = str(check["cleaned"])
        state = self._inspect(cleaned, round_num=0, warning=check["warning"])
        if state.status == "needs_clarification":
            state.round = 1
        return state

    def submit_clarification(
        self,
        state: AgentState,
        vague_answer: str = "",
        ambigu_choice: str = "",
    ) -> AgentState:
        """Proses jawaban klarifikasi pengguna, tulis ulang, dan periksa ulang."""
        if state.status in {"clear", "invalid_input", "max_rounds_reached"}:
            return state

        v_ans = (vague_answer or "").strip()
        a_ans = (ambigu_choice or "").strip()

        # Tangani opsi mengabaikan untuk status "perlu diperiksa"
        if state.needs_check and not state.vague and not state.ambigu:
            if v_ans.lower() == "abaikan":
                return AgentState(
                    original_text=state.original_text,
                    current_text=state.current_text,
                    round=state.round,
                    max_rounds=state.max_rounds,
                    status="clear",
                    vague=False,
                    ambigu=False,
                    needs_check=False,
                    prob_vague=state.prob_vague,
                    prob_ambigu=state.prob_ambigu,
                    vague_words=state.vague_words,
                    warning=state.warning,
                    notes=["Pengguna memilih mengabaikan catatan 'perlu diperiksa'."],
                    message="Requirement dinyatakan jelas sesuai pilihan pengguna.",
                )

        # Validasi jawaban kosong atau format pilihan ambigu tidak sesuai
        needs_vague_input = state.vague or state.needs_check
        needs_ambigu_input = state.ambigu and bool(state.ambigu_info.get("has_pattern"))

        if needs_vague_input and not v_ans:
            state.message = (
                "Jawaban klarifikasi vague tidak boleh kosong. "
                "Contoh: 'maksimum 2 detik' atau 'cepat=maksimum 2 detik'."
            )
            return state

        if needs_ambigu_input and a_ans not in {"1", "2"}:
            state.message = (
                "Pilihan tafsiran ambigu harus '1' atau '2'. Silakan pilih salah satu."
            )
            return state

        if state.ambigu and not state.ambigu_info.get("has_pattern") and not v_ans and not a_ans:
            state.message = (
                "Untuk pola ambigu di luar template, tuliskan kalimat perbaikan Anda secara langsung."
            )
            return state

        # Tulis ulang kalimat
        rewritten = state.current_text
        if needs_vague_input and v_ans:
            rewritten = rewrite_vague_sentence(rewritten, state.vague_words, v_ans)
        if state.ambigu:
            if state.ambigu_info.get("has_pattern"):
                rw = rewrite_ambigu_sentence(rewritten, a_ans)
                if rw:
                    rewritten = rw
            elif a_ans:
                rewritten = a_ans

        # Periksa ulang hasil tulis ulang
        new_state = self._inspect(rewritten, round_num=state.round, warning=state.warning)
        new_state.original_text = state.original_text
        if new_state.status == "needs_clarification":
            new_state.round = state.round + 1
        return new_state
