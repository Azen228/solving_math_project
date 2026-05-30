"""
main.py — Orchestrator + Gradio web UI for the Math Solver project.

Pipeline
--------
User query
  ↓  encoder.classify()        → section, task_type, confidence
  ↓  embedding.retrieve()      → context_chunks (RAG)
  ↓  decoder.generate_answer() → step-by-step answer (Markdown + LaTeX)
  ↓  Gradio ChatInterface      → displayed to user

Usage
-----
    python main.py

Opens http://127.0.0.1:7860 in the browser automatically.
On first launch each model is downloaded from HuggingFace (once only).
"""

import os

# Set PyTorch allocator config to avoid fragmentation before importing torch
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gradio as gr

import decoder
import embedding
import encoder

# ── App metadata ───────────────────────────────────────────────────────────────
APP_TITLE = "🧮 Math Solver AI"
APP_SUBTITLE = (
    "Интеллектуальный помощник для решения математических задач. "
    "Введите задачу на **русском** языке — "
    "система определит тему, найдёт релевантный контекст из базы знаний "
    "и выдаст пошаговое решение с формулами."
)

EXAMPLE_QUERIES = [
    "Найди производную функции f(x) = x³ − 3x² + 2x в точке x = 1",
    "Реши квадратное уравнение 2x² − 7x + 3 = 0",
    "Найди площадь треугольника со сторонами 5, 12, 13",
    "Вычисли определённый интеграл ∫(x² + 2x) dx от 0 до 3",
    "Какова вероятность выпадения числа больше 4 при броске кубика дважды подряд?",
    "Найди определитель матрицы [[2, 1, 0], [1, 3, 1], [0, 1, 2]]",
    "Найди НОД(252, 105) и НОК(252, 105)",
    "Найди дисперсию и стандартное отклонение набора: 2, 4, 4, 4, 5, 5, 7, 9",
    "Реши систему уравнений: x + 2y = 7, 3x − y = 4",
    "Найди сумму первых 20 членов арифметической прогрессии 3, 7, 11, …",
]

# ── Custom CSS ─────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
/* ── Layout ── */
.gradio-container {
    max-width: 960px !important;
    margin: 0 auto !important;
    font-family: 'Inter', sans-serif;
}

/* ── Header ── */
#app-header {
    text-align: center;
    padding: 28px 20px 10px;
}
#app-header h1 {
    font-size: 2.4em;
    font-weight: 800;
    background: linear-gradient(135deg, #7c3aed 0%, #2563eb 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 8px;
}
#app-header p {
    color: #64748b;
    font-size: 0.98em;
    max-width: 680px;
    margin: 0 auto;
    line-height: 1.6;
}

/* ── Chat ── */
#chatbox {
    border-radius: 16px !important;
    border: 1px solid #e2e8f0 !important;
}

/* ── Input row ── */
#msg-row {
    gap: 8px;
    align-items: flex-end;
}
#msg-input textarea {
    border-radius: 12px !important;
    font-size: 0.97em !important;
    resize: none;
}
#send-btn {
    border-radius: 12px !important;
    font-weight: 600 !important;
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    border: none !important;
    height: 48px;
}

/* ── Examples ── */
.examples-holder .label {
    font-weight: 600;
    color: #475569;
    margin-bottom: 6px;
}

/* ── Status badge ── */
#status-row {
    font-size: 0.82em;
    color: #94a3b8;
    text-align: right;
    padding: 4px 8px;
}

footer { display: none !important; }
"""


# ── Pipeline ───────────────────────────────────────────────────────────────────
def _run_pipeline(query: str) -> tuple[str, str]:
    """
    Run the full encoder → RAG → decoder pipeline.

    Returns
    -------
    answer  : str  — Markdown + LaTeX answer for the chatbot
    status  : str  — Short metadata string for the status bar
    """
    print(f"\n{'─'*60}")
    print(f"[Main] Query: {query}")

    # 1. Classify
    clf = encoder.classify(query)
    section   = clf["section"]
    conf      = clf["confidence"]
    print(f"[Main] Section: {section} | conf={conf}")

    # 2. Retrieve context (bypass if confidence is too low)
    if conf < 0.45:
        print("[Main] Low confidence, skipping RAG retrieval.")
        chunks = []
    else:
        chunks = embedding.retrieve(query, section=section, top_k=2)
    print(f"[Main] Retrieved {len(chunks)} chunks")

    # 3. Generate answer
    answer = decoder.generate_answer(
        query=query,
        section=section,
        context_chunks=chunks,
    )

    # 4. Attach metadata header
    header = (
        f"> 📚 **Раздел:** {section}  |  "
        f"**Контекст:** {len(chunks)} фрагм.  |  "
        f"**Уверенность классификатора:** {conf:.2f}\n\n"
    )

    status = f"Раздел: {section}"
    return header + answer, status


# ── Gradio UI ──────────────────────────────────────────────────────────────────
def build_ui() -> gr.Blocks:
    with gr.Blocks(
        title=APP_TITLE,
    ) as demo:

        # ── Header ────────────────────────────────────────────────────────────
        gr.HTML(
            f"""
            <div id="app-header">
                <h1>{APP_TITLE}</h1>
                <p>{APP_SUBTITLE}</p>
            </div>
            """
        )

        # ── Chat window ────────────────────────────────────────────────────────
        chatbot = gr.Chatbot(
            label="",
            elem_id="chatbox",
            height=500,
            render_markdown=True,
            latex_delimiters=[
                {"left": "$$",   "right": "$$",   "display": True},
                {"left": "$",    "right": "$",    "display": False},
                {"left": "\\[",  "right": "\\]",  "display": True},
                {"left": "\\(",  "right": "\\)",  "display": False},
            ],
        )

        # ── Status bar ────────────────────────────────────────────────────────
        status_display = gr.Markdown("", elem_id="status-row")

        # ── Input row ─────────────────────────────────────────────────────────
        with gr.Row(elem_id="msg-row"):
            msg_input = gr.Textbox(
                placeholder="Введите математическую задачу…",
                label="",
                scale=9,
                lines=1,
                max_lines=6,
                elem_id="msg-input",
                show_label=False,
            )
            send_btn = gr.Button(
                "Решить ▶",
                variant="primary",
                scale=1,
                min_width=110,
                elem_id="send-btn",
            )

        # ── Utility buttons ────────────────────────────────────────────────────
        with gr.Row():
            clear_btn = gr.ClearButton(
                [msg_input, chatbot, status_display],
                value="🗑 Очистить чат",
                size="sm",
            )

        # ── Examples ──────────────────────────────────────────────────────────
        gr.Examples(
            examples=[[q] for q in EXAMPLE_QUERIES],
            inputs=msg_input,
            label="💡 Примеры запросов (нажмите, чтобы вставить)",
        )

        # ── Event handlers ────────────────────────────────────────────────────
        def respond(message: str, history: list[dict]):
            if not message.strip():
                return history, "", "Введите запрос."

            try:
                answer, status = _run_pipeline(message)
            except Exception as exc:  # noqa: BLE001
                answer = f"⚠️ Ошибка при обработке запроса: {exc}"
                status = "Ошибка"

            history.append({"role": "user",      "content": message})
            history.append({"role": "assistant", "content": answer})
            return history, "", status

        send_btn.click(
            respond,
            inputs=[msg_input, chatbot],
            outputs=[chatbot, msg_input, status_display],
        )
        msg_input.submit(
            respond,
            inputs=[msg_input, chatbot],
            outputs=[chatbot, msg_input, status_display],
        )

    return demo


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print(f"  {APP_TITLE} — запуск сервера")
    print("=" * 60)
    print("  URL : http://127.0.0.1:7860")
    print("  Примечание: при первом запуске модели скачиваются с HuggingFace.")
    print("=" * 60 + "\n")

    demo = build_ui()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=True,
        theme=gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="blue",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Inter"),
        ),
        css=CUSTOM_CSS,
    )
