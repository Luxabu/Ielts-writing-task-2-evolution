import gradio as gr

from main import run_full_pipeline
from flow2_heuristic import close_grammar_tool

# ============================================================
# CUSTOM CSS
# ============================================================

custom_css = """
.score-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
    margin: 12px 0 0 0;
}
.score-card {
    background: var(--background-fill-secondary, #f8f9fa);
    border: 1px solid var(--border-color-primary, #e0e0e0);
    border-radius: 10px;
    padding: 14px 16px;
    text-align: center;
}
.score-card .label {
    font-size: 11px;
    font-weight: 600;
    color: var(--body-text-color-subdued, #6b7280);
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.score-card .value {
    font-size: 28px;
    font-weight: 700;
    color: var(--color-accent, #2563eb);
    line-height: 1;
}
.score-card.overall {
    grid-column: span 2;
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
    border: none;
}
.score-card.overall .label {
    color: rgba(255,255,255,0.7);
}
.score-card.overall .value {
    font-size: 36px;
    color: #ffffff;
}
.confidence-note {
    text-align: right;
    font-size: 12px;
    color: #6b7280;
    margin-top: 6px;
}
"""

# ============================================================
# SCORE HTML HELPER
# ============================================================


def build_final_score_html(scores: dict, confidence: int) -> str:
    criteria = [
        ("Task Achievement", scores.get("Task Achievement", "—")),
        ("Coherence & Cohesion", scores.get("Coherence & Cohesion", "—")),
        (
            "Lexical Resource",
            scores.get("Lexical Resource") or scores.get("Vocabulary", "—"),
        ),
        (
            "Grammar Range & Accuracy",
            scores.get("Grammatical Range & Accuracy") or scores.get("Grammar", "—"),
        ),
    ]
    overall = scores.get("Overall", "—")

    cards = "".join(
        f'<div class="score-card">'
        f'  <div class="label">{label}</div>'
        f'  <div class="value">{val}</div>'
        f"</div>"
        for label, val in criteria
    )

    return f"""
<div class="score-grid">
  {cards}
  <div class="score-card overall">
    <div class="label">Overall Band</div>
    <div class="value">{overall}</div>
  </div>
</div>
<div class="confidence-note">Confidence: <strong>{confidence}%</strong></div>
"""


# ============================================================
# PROCESS FUNCTION
# ============================================================


def evaluate_essay(prompt_text, essay_text):
    if not prompt_text.strip():
        return ("Please enter the essay prompt.", "", "")
    if not essay_text.strip():
        return ("Please enter the essay.", "", "")

    try:
        results = run_full_pipeline(
            essay_text=essay_text,
            prompt_text=prompt_text,
            use_gemini=True,
        )

        final = results["final"]
        final_scores = final.get("final_scores", {})
        confidence = final.get("confidence_percent", 0)

        scores_html = build_final_score_html(final_scores, confidence)
        feedback_md = final.get("feedback_vietnamese", "No feedback available.")

        return ("Scoring complete.", scores_html, feedback_md)

    except Exception as e:
        import traceback

        traceback.print_exc()
        return (f"System error: {str(e)}", "", "")


# ============================================================
# GRADIO UI
# ============================================================

with gr.Blocks(title="IELTS Writing Scorer") as demo:

    gr.Markdown("## IELTS Writing Task 2 — Scorer")

    with gr.Row():

        with gr.Column(scale=1):
            prompt_input = gr.Textbox(
                label="Prompt",
                lines=6,
                placeholder="Enter the IELTS Writing Task 2 prompt...",
            )
            essay_input = gr.Textbox(
                label="Essay",
                lines=16,
                placeholder="Enter the essay...",
            )
            with gr.Row():
                submit_btn = gr.Button("Score", variant="primary", scale=3)
                clear_btn = gr.Button("Clear", variant="secondary", scale=1)

        with gr.Column(scale=1):
            status_output = gr.Textbox(label="Status", interactive=False, lines=1)
            scores_output = gr.HTML(label="Scores")
            feedback_output = gr.Markdown(label="Feedback")

    submit_btn.click(
        fn=evaluate_essay,
        inputs=[prompt_input, essay_input],
        outputs=[status_output, scores_output, feedback_output],
    )

    clear_btn.click(
        fn=lambda: ("", "", "", ""),
        inputs=[],
        outputs=[prompt_input, essay_input, scores_output, feedback_output],
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    try:
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,
            css=custom_css,
        )
    finally:
        close_grammar_tool()
