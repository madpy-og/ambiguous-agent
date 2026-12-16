"""Antarmuka demo Gradio untuk Agen Deteksi & Resolusi Ambiguitas Requirement."""

from functools import lru_cache
import gradio as gr

from src.agent.pipeline import AgentState, RequirementAgent
from src.data.prepare import load_config
from src.models.predict import AmbiguityPredictor


@lru_cache(maxsize=1)
def get_agent() -> RequirementAgent:
    """Muat predictor IndoBERT dan inisialisasi state machine agen."""
    cfg = load_config()
    predictor = AmbiguityPredictor()
    return RequirementAgent(
        predict_fn=predictor.predict,
        max_length=int(cfg["model"]["max_length"]),
        token_len_fn=lambda s: len(predictor.tokenizer.encode(s)),
        max_rounds=2,
    )


def format_state_output(state: AgentState) -> tuple[str, str, str]:
    """Format state agen menjadi ringkasan status, pertanyaan/tafsiran, dan teks terbaru."""
    label_parts = []
    if state.vague:
        label_parts.append("Vague")
    if state.ambigu:
        label_parts.append("Ambigu")
    if state.needs_check and not state.vague:
        label_parts.append("Perlu Diperiksa")
    if not label_parts and state.status == "clear":
        label_parts.append("Jelas")

    status_lines = [
        f"**Status:** `{state.status}` | **Label:** {', '.join(label_parts) or '-'} "
        f"| **Putaran:** {state.round}/{state.max_rounds}",
        f"**Probabilitas:** vague = `{state.prob_vague:.3f}`, ambigu = `{state.prob_ambigu:.3f}`",
        f"**Pesan:** {state.message}",
    ]
    if state.warning:
        status_lines.append(f"**Peringatan:** {state.warning}")
    if state.vague_words:
        status_lines.append(f"**Kata kamus terdeteksi:** {', '.join(state.vague_words)}")
    for note in state.notes:
        status_lines.append(f"- {note}")

    prompt_lines: list[str] = []
    if state.vague_questions:
        prompt_lines.append("**Pertanyaan Klarifikasi Vague:**")
        prompt_lines.extend(f"- {q}" for q in state.vague_questions)
    if state.ambigu and state.ambigu_info:
        prompt_lines.append("\n**Klarifikasi Ambiguitas:**")
        prompt_lines.append(str(state.ambigu_info.get("message", "")))

    return "\n".join(status_lines), "\n".join(prompt_lines) or "-", state.current_text


def on_check(kalimat: str):
    """Handler tombol Periksa Requirement."""
    agent = get_agent()
    state = agent.start(kalimat)
    status_md, prompt_md, current_txt = format_state_output(state)
    return state, status_md, prompt_md, current_txt


def on_clarify(state: AgentState | None, vague_ans: str, ambigu_ans: str):
    """Handler tombol Kirim Jawaban & Periksa Ulang."""
    if state is None:
        return None, "Silakan periksa kalimat requirement terlebih dahulu.", "-", ""
    agent = get_agent()
    new_state = agent.submit_clarification(state, vague_answer=vague_ans, ambigu_choice=ambigu_ans)
    status_md, prompt_md, current_txt = format_state_output(new_state)
    return new_state, status_md, prompt_md, current_txt


def build_demo() -> gr.Blocks:
    """Bangun antarmuka Gradio tanpa menyimpan input pengguna."""
    with gr.Blocks(title="Agen Deteksi & Resolusi Ambiguitas Requirement") as demo:
        gr.Markdown(
            "# Agen Deteksi & Resolusi Ambiguitas Software Requirement\n"
            "Masukkan **satu kalimat requirement Bahasa Indonesia** untuk dideteksi "
            "(`jelas`, `vague`, `ambigu`, atau `vague + ambigu`) dan diperbaiki hingga 2 putaran."
        )

        state_var = gr.State(value=None)

        with gr.Row():
            input_box = gr.Textbox(
                label="Kalimat Requirement",
                placeholder="Contoh: Sistem harus merespons dengan cepat.",
                lines=2,
            )

        with gr.Row():
            btn_check = gr.Button("Periksa Requirement", variant="primary")
            btn_reset = gr.Button("Reset")

        gr.Examples(
            examples=[
                ["Sistem mengunci akun selama 15 menit setelah 5 kali gagal login."],
                ["Sistem harus merespons dengan cepat."],
                ["Admin menghapus data buku dan anggota yang tidak aktif."],
                ["Aplikasi harus menampilkan laporan dan riwayat transaksi yang terbaru secara cepat."],
            ],
            inputs=[input_box],
        )

        status_out = gr.Markdown(label="Hasil Deteksi")
        prompt_out = gr.Markdown(label="Pertanyaan Klarifikasi / Tafsiran")
        rewritten_out = gr.Textbox(label="Kalimat Saat Ini / Hasil Tulis Ulang", interactive=False)

        with gr.Row():
            vague_input = gr.Textbox(
                label="Jawaban Klarifikasi Vague (atau ketik 'abaikan' jika perlu diperiksa)",
                placeholder="Contoh: maksimum 2 detik (atau kata=nilai; kata2=nilai2)",
            )
            ambigu_input = gr.Textbox(
                label="Pilihan Tafsiran Ambigu (1 atau 2, atau kalimat perbaikan jika di luar pola)",
                placeholder="Contoh: 1 atau 2",
            )

        btn_clarify = gr.Button("Kirim Jawaban & Periksa Ulang")

        btn_check.click(
            fn=on_check,
            inputs=[input_box],
            outputs=[state_var, status_out, prompt_out, rewritten_out],
        )
        btn_clarify.click(
            fn=on_clarify,
            inputs=[state_var, vague_input, ambigu_input],
            outputs=[state_var, status_out, prompt_out, rewritten_out],
        )
        btn_reset.click(
            fn=lambda: (None, "", "", "", "", "", ""),
            inputs=[],
            outputs=[
                state_var,
                input_box,
                status_out,
                prompt_out,
                rewritten_out,
                vague_input,
                ambigu_input,
            ],
        )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(share=False)
