"""
VERTRONICS COGNIFY
Branded Gradio interface for the hybrid RAG application.
"""

import base64
from pathlib import Path

import gradio as gr

from src.qa_chain import QAChain


# ============================================================
# PROJECT PATHS AND ASSETS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

ASSETS_DIR = PROJECT_ROOT / "assets"

LOGO_PATH = ASSETS_DIR / "Official Symbol. Orange.jpeg"

CSS_PATH = ASSETS_DIR / "cognify.css"


# ============================================================
# VALIDATE INTERFACE ASSETS
# ============================================================

if not LOGO_PATH.is_file():
    raise FileNotFoundError(
        f"Official logo was not found: {LOGO_PATH}"
    )

if not CSS_PATH.is_file():
    raise FileNotFoundError(
        f"Custom CSS was not found: {CSS_PATH}"
    )


# ============================================================
# LOAD BRAND ASSETS
# ============================================================

logo_bytes = LOGO_PATH.read_bytes()

logo_base64 = base64.b64encode(
    logo_bytes
).decode("utf-8")

LOGO_DATA_URI = (
    f"data:image/jpeg;base64,{logo_base64}"
)

CUSTOM_CSS = CSS_PATH.read_text(
    encoding="utf-8"
)


# ============================================================
# APPLICATION INITIALIZATION
# ============================================================

qa_chain = QAChain()


# ============================================================
# BRAND THEME
# ============================================================

BRAND_THEME = gr.themes.Soft(
    primary_hue="orange",
    secondary_hue="stone",
    neutral_hue="stone",
)


# ============================================================
# QUESTION ANSWERING
# ============================================================

def answer_question(question: str):
    """
    Process a user question through the RAG pipeline.

    Returns:
        answer: Generated document-grounded response.
        sources: Retrieved source references.
    """

    if not question or not question.strip():
        return (
            "Enter a question to begin.",
            "No sources available.",
        )

    try:
        result = qa_chain.ask(question.strip())

        answer = result["answer"]

        if result["sources"]:
            source_lines = [
                (
                    f"- **{source['source']}** "
                    f"— Page {source['page']}"
                )
                for source in result["sources"]
            ]

            sources = "\n\n".join(source_lines)

        else:
            sources = (
                "No supporting document sources were identified."
            )

        return answer, sources

    except Exception as error:
        # Detailed diagnostics remain in the application terminal.
        print(f"Application error: {error}")

        return (
            "The request could not be completed. "
            "Check the application terminal for diagnostic details.",
            "Source information unavailable.",
        )


# ============================================================
# APPLICATION INTERFACE
# ============================================================

with gr.Blocks(
    title="Vertronics Cognify",
    theme=BRAND_THEME,
) as app:

    # --------------------------------------------------------
    # NAVIGATION HEADER
    # --------------------------------------------------------

    gr.HTML(
        f"""
        <header id="brand-navigation">

            <div class="brand-identity">

                <img
                    src="{LOGO_DATA_URI}"
                    class="brand-logo"
                    alt="Vertronics official logo"
                >

                <div class="brand-name">
                    VERTRONICS <span>COGNIFY</span>
                </div>

            </div>

            <div class="brand-navigation-label">
                Intelligent Document Research
            </div>

        </header>
        """
    )


    # --------------------------------------------------------
    # HERO SECTION
    # --------------------------------------------------------

    gr.HTML(
        """
        <section id="hero-section">

            <div class="hero-eyebrow">
                Knowledge, connected
            </div>

            <h1 class="hero-title">
                Ask better questions.<br>
                Find <span>documented answers.</span>
            </h1>

            <p class="hero-description">
                An intelligent document research assistant
                that retrieves information from your indexed
                documents and generates context-grounded answers.
            </p>

        </section>
        """
    )


    # --------------------------------------------------------
    # MAIN CONTENT
    # --------------------------------------------------------

    with gr.Row(equal_height=False):

        # QUESTION INPUT

        with gr.Column(scale=5):

            with gr.Group(elem_classes=["glass-panel"]):

                gr.HTML(
                    """
                    <div class="section-heading">
                        Ask Cognify
                    </div>

                    <div class="section-caption">
                        Enter a question about your indexed documents.
                    </div>
                    """
                )

                question_input = gr.Textbox(
                    label="Your question",
                    placeholder=(
                        "For example: Explain the steps involved "
                        "in FFT-based filtering of a signal."
                    ),
                    lines=4,
                    max_lines=8,
                    show_label=False,
                )

                with gr.Row():

                    submit_button = gr.Button(
                        "Ask Cognify  →",
                        variant="primary",
                        scale=3,
                    )

                    clear_button = gr.Button(
                        "Clear",
                        variant="secondary",
                        scale=1,
                    )

                gr.HTML(
                    """
                    <div class="example-label">
                        Designed for document-based research
                    </div>
                    """
                )


        # RESEARCH ENGINE

        with gr.Column(scale=3):

            with gr.Group(elem_classes=["glass-panel"]):

                gr.HTML(
                    """
                    <div class="section-heading">
                        Research engine
                    </div>

                    <div class="section-caption">
                        A hybrid retrieval and generation architecture.
                    </div>

                    <div class="engine-list">

                        <div class="engine-item">

                            <div class="engine-number">
                                01 / EMBEDDINGS
                            </div>

                            <div class="engine-title">
                                Google Gemini
                            </div>

                            <div class="engine-description">
                                Semantic document representation.
                            </div>

                        </div>


                        <div class="engine-item">

                            <div class="engine-number">
                                02 / RETRIEVAL
                            </div>

                            <div class="engine-title">
                                ChromaDB + LangChain
                            </div>

                            <div class="engine-description">
                                Local vector storage and retrieval.
                            </div>

                        </div>


                        <div class="engine-item">

                            <div class="engine-number">
                                03 / GENERATION
                            </div>

                            <div class="engine-title">
                                Ollama · Llama 3.2
                            </div>

                            <div class="engine-description">
                                Locally generated responses.
                            </div>

                        </div>

                    </div>
                    """
                )


    # --------------------------------------------------------
    # GENERATED ANSWER
    # --------------------------------------------------------

    with gr.Group(elem_classes=["glass-panel"]):

        gr.HTML(
            """
            <div class="section-heading">
                Generated answer
            </div>

            <div class="section-caption">
                Responses are generated using retrieved document context.
            </div>
            """
        )

        answer_output = gr.Markdown(
            value=(
                "Your answer will appear here after you submit "
                "a question."
            ),
            elem_id="answer-panel",
        )


    # --------------------------------------------------------
    # SOURCE REFERENCES
    # --------------------------------------------------------

    with gr.Group(elem_classes=["glass-panel"]):

        gr.HTML(
            """
            <div class="section-heading">
                Source references
            </div>

            <div class="section-caption">
                Document names and page references associated
                with retrieved passages.
            </div>
            """
        )

        sources_output = gr.Markdown(
            value="No sources available.",
            elem_id="sources-panel",
        )


    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    gr.HTML(
        """
        <footer id="brand-footer">

            <div>
                © 2026 VERTRONICS ELECTRONICS
            </div>

            <div>
                CONNECT. MAKE IT.
            </div>

            <div>
                VERTRONICS COGNIFY · RESEARCH EDITION
            </div>

        </footer>
        """
    )


    # --------------------------------------------------------
    # EVENT HANDLERS
    # --------------------------------------------------------

    submit_button.click(
        fn=answer_question,
        inputs=question_input,
        outputs=[
            answer_output,
            sources_output,
        ],
        show_progress="minimal",
    )

    question_input.submit(
        fn=answer_question,
        inputs=question_input,
        outputs=[
            answer_output,
            sources_output,
        ],
        show_progress="minimal",
    )

    clear_button.click(
        fn=lambda: (
            "",
            "Your answer will appear here after you submit a question.",
            "No sources available.",
        ),
        inputs=[],
        outputs=[
            question_input,
            answer_output,
            sources_output,
        ],
    )


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    app.launch(
        css=CUSTOM_CSS,
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )