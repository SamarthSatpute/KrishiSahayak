"""KrishiSahayak - Streamlit web interface (Marathi farmer advisory dashboard).

This is the farmer-facing web page. It reuses the existing logic without
duplicating any retrieval, embedding, ChromaDB or Ollama code:

  * ``rag.answer_question``        - the full RAG pipeline (retrieve + answer),
  * ``features.advise_crop``       - Crop Advisory,
  * ``features.assess_eligibility`` - Scheme Eligibility.

The page is a small dashboard:

  * a forest-green **hero banner** with the brand and a short overview,
  * a compact **dashboard grid** of document/corpus facts,
  * four **tabs** (navigation): *प्रश्न विचारा*, *पीक सल्ला*,
    *योजना पात्रता तपासा* and *माहिती व मर्यादा*,
  * a left **sidebar** with the settings and a document-library overview.

The user-facing text (titles, labels, buttons, examples, messages, source
headings and all disclaimers) is in Marathi, because the farmers using the app
read Marathi.

Run it from the project folder with:

    .venv\\Scripts\\python.exe -m streamlit run app.py

Ollama must be running and the configured model must be available first.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
from sentence_transformers import SentenceTransformer

import features
import index_documents as idx
import rag

# ---------------------------------------------------------------------------
# Page content and configuration
# ---------------------------------------------------------------------------

PAGE_TITLE = "कृषिसहायक — शेतकरी सल्ला प्रणाली"
PAGE_SUBTITLE = "महाराष्ट्रातील शेतकऱ्यांसाठी स्मार्ट सल्लागार"
PAGE_ICON = "🌾"

HERO_OVERVIEW = (
    "कृषिसहायक या प्रकल्पात अनुक्रमित (indexed) असलेल्या शासकीय दस्तऐवजांमधून उत्तरे देते. "
    "प्रश्न मराठीत विचारा — प्रत्येक उत्तरासोबत मूळ दस्तऐवज व पृष्ठ (स्रोत) दाखवले जाते."
)

DISCLAIMER = (
    "कृषिसहायक फक्त या संगणकावर सध्या अनुक्रमित (indexed) असलेल्या दस्तऐवजांमधूनच उत्तर देते. "
    "समाविष्ट असलेली नमुना दस्तऐवज **काल्पनिक** आहेत आणि खरी शासकीय धोरणे नाहीत. योजनांचे "
    "तपशील, रकमा, मुदती व पात्रता नेहमी **अधिकृत** शासकीय माहितीशी पडताळून पहा."
)

CROP_DISCLAIMER = (
    "पीक सल्ला फक्त अनुक्रमित दस्तऐवजांवर आधारित आहे. समाविष्ट दस्तऐवज **काल्पनिक** नमुने "
    "आहेत. हा सल्ला **कृषी** तज्ञांनी पडताळलेला नाही; कीटकनाशक, खत, पाणी व रोग याबाबत "
    "नेहीम अधिकृत कृषी स्रोतांकडून खात्री करा."
)

ELIGIBILITY_DISCLAIMER = (
    "ही एक **प्राथमिक** माहिती तपासणी आहे, ही **अधिकृत पात्रता** निश्चिती नाही. तुमची उत्तरे "
    "अनुक्रमित दस्तऐवजांतील पात्रता अटींशी तुलना करून दाखवली जातात. ही मंजुरी किंवा कोणत्याही "
    "लाभाची हमी नाही. समाविष्ट **काल्पनिक** नमुने खऱ्या शासकीय योजना नाहीत, म्हणून अधिकृत "
    "योजना दस्तऐवज किंवा कार्यालयाकडून खात्री करा."
)

# Three example questions, each based on documents currently in the index.
EXAMPLE_QUESTIONS = [
    "गाळप हंगाम २०२४–२५ साठी ऊसाचा एफआरपी दर किती आहे?",
    "ऊस तोडणी यंत्र खरेदीसाठी अनुदान किती मिळते?",
    "सन २०२३ खरीप हंगामात कापूस व सोयाबीनसाठी अर्थसहाय्य किती आहे?",
]

# Button labels are kept in one place so the tests and the UI never drift apart.
ASK_BUTTON = "विचारा"
CROP_ASK_BUTTON = "सल्ला विचारा"
ELIGIBILITY_BUTTON = "पात्रता तपासा"

# Tab (navigation) labels, also kept in one place.
TAB_ASK = "प्रश्न विचारा"
TAB_CROP = "पीक सल्ला"
TAB_ELIGIBILITY = "योजना पात्रता तपासा"
TAB_INFO = "माहिती व मर्यादा"

# Where the last ingestion wrote its summary. Used only to show a reliable
# document/passage count; it is never hard-coded.
LIBRARY_SUMMARY_PATH = Path(__file__).resolve().parent / "data" / "processed" / "ingest_summary.json"

# Status wording for the eligibility result. Colour AND text are both shown, so
# the meaning does not depend on colour alone.
STATUS_LABELS = {
    "satisfied": ("बहुधा पूर्ण", "ok"),
    "not_satisfied": ("बहुधा पूर्ण नाही", "no"),
    "unverified": ("तपासता आले नाही", "unknown"),
}

# Information cards shown in the "माहिती व मर्यादा" section.
INFO_CARDS = [
    (
        "अनुक्रमित दस्तऐवजांवर आधारित",
        "प्रत्येक उत्तर फक्त या संगणकावर अनुक्रमित (indexed) असलेल्या शासकीय "
        "दस्तऐवजांमधून घेतले जाते. भाषा मॉडेल स्वतःच्या स्मरणातील माहिती वापरत नाही.",
    ),
    (
        "स्रोत पडताळा",
        "आर्थिक किंवा कृषी निर्णय घेण्यापूर्वी उत्तरासोबत दाखवलेले मूळ PDF व पृष्ठ "
        "नेहमी तपासा.",
    ),
    (
        "जुने शासकीय ठराव",
        "काही ठराव जुने आहेत; त्यांतील लाभ, रकमा व मुदती आता लागू नसू शकतात. सध्याची "
        "स्थिती अधिकृत कार्यालयाकडून तपासा.",
    ),
    (
        "माहिती नाही म्हणजे ‘माहीत नाही’",
        "अपुरी किंवा अस्पष्ट माहिती म्हणजे ‘माहीत नाही’. ती पात्रता किंवा अपात्रतेचा "
        "पुरावा नाही, म्हणून ती माहिती गृहीत धरू नका.",
    ),
    (
        "अधिकृत पडताळणी",
        "योजनेचे तपशील, पात्रता व मुदतीसाठी संबंधित शासकीय विभाग किंवा कृषी "
        "कार्यालयाकडून खात्री करा.",
    ),
    (
        "काल्पनिक नमुने",
        "समाविष्ट असलेले काही नमुना दस्तऐवज **काल्पनिक** आहेत आणि खरी शासकीय धोरणे "
        "नाहीत. त्यांवर आधारित निर्णय घेऊ नका.",
    ),
]

# A small, self-contained style block. It uses only classes this file adds (plus
# the keyed ``ks_hero`` container that Streamlit exposes as ``.st-key-ks_hero``),
# so it is not tied to Streamlit's internal DOM. No user or model text is placed
# into raw HTML anywhere.
MAIN_CSS = """
<style>
  .stApp { background-color: #FAF7EF; }
  .stApp, .stApp * {
    font-family: "Nirmala UI", "Mangal", "Noto Sans Devanagari",
                 "Segoe UI", system-ui, -apple-system, sans-serif;
  }
  .block-container { padding-top: 1.6rem; }
  /* Streamlit gives headings their own font rule, so repeat the stack here to
     keep titles and section headings in the Devanagari-friendly font. */
  .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
    font-family: "Nirmala UI", "Mangal", "Noto Sans Devanagari",
                 "Segoe UI", system-ui, -apple-system, sans-serif !important;
  }

  /* Hero banner */
  .st-key-ks_hero {
    background: linear-gradient(135deg, #14532D 0%, #2E7D32 58%, #3E9142 100%);
    border: 1px solid #14532D;
    border-radius: 20px;
    padding: 1.7rem 1.9rem 1.55rem 1.9rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 22px rgba(20, 83, 45, 0.20);
  }
  .st-key-ks_hero h1 {
    color: #FFFFFF !important;
    font-size: 2.0rem;
    line-height: 1.25;
    margin: 0 0 0.15rem 0;
  }
  .ks-hero-sub {
    color: #D7F0D9;
    font-size: 1.08rem;
    font-weight: 600;
    margin: 0 0 0.6rem 0;
  }
  .ks-hero-text {
    color: #EAF7EC;
    font-size: 0.98rem;
    line-height: 1.65;
    margin: 0;
  }

  /* Dashboard stat cards */
  .ks-stat { text-align: center; padding: 0.2rem 0; }
  .ks-stat-value {
    display: block;
    font-size: 1.55rem;
    font-weight: 700;
    color: #1B5E20;
  }
  .ks-stat-label {
    display: block;
    font-size: 0.85rem;
    color: #5B6B60;
    margin-top: 0.15rem;
  }

  /* Cards and notes */
  .ks-card-title {
    color: #14532D;
    font-weight: 700;
    font-size: 1.02rem;
    margin: 0 0 0.3rem 0;
  }
  .ks-card-body { color: #33413A; line-height: 1.6; margin: 0; }
  .ks-note {
    background: #FFFBF2;
    border: 1px solid #F2DFB8;
    border-left: 5px solid #F0B429;
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    color: #6B4E16;
    line-height: 1.6;
  }

  /* Status chips */
  .ks-chip {
    display: inline-block;
    padding: 0.12rem 0.6rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 0.35rem;
  }
  .ks-chip-ok { background: #E6F4E7; color: #1B5E20; border: 1px solid #BFE3C1; }
  .ks-chip-no { background: #FDEBEA; color: #A3261C; border: 1px solid #F3C6C2; }
  .ks-chip-unknown { background: #FDF3E3; color: #92400E; border: 1px solid #F2D9AE; }

  /* Buttons */
  div.stButton > button, div.stFormSubmitButton > button {
    border-radius: 10px;
    font-weight: 600;
  }
</style>
"""


# ---------------------------------------------------------------------------
# Small, testable helpers
# ---------------------------------------------------------------------------

def format_source_label(source: dict) -> str:
    """Format one source as document name + chunk index.

    The page number is shown only when the source actually has one (PDF sources
    have pages; TXT sources do not).
    """
    document = str(source.get("document", "अज्ञात"))
    details: list[str] = []
    if "chunk_index" in source:
        details.append(f"तुकडा {source['chunk_index']}")
    if "page" in source:
        details.append(f"पृष्ठ {source['page']}")
    if details:
        return f"{document} — {', '.join(details)}"
    return document


def build_source_labels(sources: list[dict]) -> list[str]:
    """Turn a list of source dictionaries into readable labels."""
    return [format_source_label(source) for source in sources]


def load_library_summary() -> dict | None:
    """Read the ingestion summary to show reliable document counts.

    Returns ``None`` when the summary is missing or unreadable, so the caller
    can show a calm caption instead of a misleading number. Nothing is
    hard-coded and no model or index is loaded here.
    """
    try:
        with LIBRARY_SUMMARY_PATH.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    documents = data.get("documents")
    document_count = len(documents) if isinstance(documents, list) else data.get("files_processed")
    return {
        "document_count": document_count,
        "total_chunks": data.get("total_chunks"),
        "documents_needing_review": data.get("documents_needing_review") or [],
    }


def inject_styles() -> None:
    """Add the small visual style block (static, developer-authored HTML)."""
    st.markdown(MAIN_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_resources():
    """Open the ChromaDB collection and load the embedding model once.

    Caching keeps the page responsive: the model is loaded on the first
    question instead of on every interaction. It is never loaded just to render
    the page, so opening the app does not download or load anything.
    """
    embedding_model = idx.get_embedding_model()
    client = idx.make_client(idx.DEFAULT_CHROMA_DIR)
    collection = idx.get_collection(client, reset=False, embedding_model=embedding_model)
    model = SentenceTransformer(embedding_model)
    return collection, model


# ---------------------------------------------------------------------------
# Shared rendering helpers
# ---------------------------------------------------------------------------

def render_hero() -> None:
    """Render the forest-green hero banner with the brand and an overview."""
    with st.container(key="ks_hero"):
        st.title(PAGE_TITLE)
        st.markdown(f'<p class="ks-hero-sub">{PAGE_SUBTITLE}</p>', unsafe_allow_html=True)
        st.markdown(f'<p class="ks-hero-text">{HERO_OVERVIEW}</p>', unsafe_allow_html=True)


def render_dashboard_grid(summary: dict | None) -> None:
    """Render a compact grid of reliable document/corpus facts."""
    stats: list[tuple[str, str]] = []
    if summary and summary.get("document_count") is not None:
        stats.append((str(summary["document_count"]), "अनुक्रमित दस्तऐवज"))
    if summary and summary.get("total_chunks") is not None:
        stats.append((str(summary["total_chunks"]), "मजकूर तुकडे"))
    stats.append((str(len(features.CROP_OPTIONS)), "उपलब्ध पिके"))
    stats.append(("मराठी", "उत्तर भाषा"))

    columns = st.columns(len(stats))
    for column, (value, label) in zip(columns, stats):
        with column:
            with st.container(border=True):
                st.markdown(
                    f'<div class="ks-stat"><span class="ks-stat-value">{value}</span>'
                    f'<span class="ks-stat-label">{label}</span></div>',
                    unsafe_allow_html=True,
                )


def render_sources(sources: list[dict]) -> None:
    """Render a list of source references with their real metadata.

    The document name and 1-based page come straight from ChromaDB metadata, so
    citations can never be invented. Extra technical details are tucked into an
    expander to keep the main view tidy.
    """
    st.markdown("#### स्रोत दस्तऐवज")
    if not sources:
        st.caption("कोणतेही स्रोत तुकडे आढळले नाहीत.")
        return

    for number, label in enumerate(build_source_labels(sources), start=1):
        st.markdown(f"**{number}.** {label}")

    with st.expander("तपशील (तुकडा क्रमांक व अंतर)"):
        for number, source in enumerate(sources, start=1):
            distance = source.get("distance")
            distance_text = (
                f" · अंतर {distance:.4f}" if isinstance(distance, (int, float)) else ""
            )
            st.caption(f"{number}. {format_source_label(source)}{distance_text}")

    st.caption("स्रोत अनुक्रमित दस्तऐवजांमधून घेतले आहेत, भाषा मॉडेलकडून नाही.")


def render_chat_entry(entry: dict) -> None:
    """Render one question/answer pair in a chat-style layout."""
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        if entry.get("insufficient_evidence"):
            st.warning(entry["answer"])
        else:
            st.markdown(entry["answer"])
        render_sources(entry.get("sources", []))


def show_ollama_error() -> None:
    """Show a friendly message when the local language model is unavailable."""
    model_name = rag.get_ollama_model()
    st.error(
        "स्थानिक भाषा मॉडेल (Ollama) पर्यंत पोहोचता आले नाही. कृपया `ollama serve` "
        f"ने ते सुरू करा आणि `{model_name}` हे मॉडेल उपलब्ध असल्याची खात्री करा "
        f"(`ollama pull {model_name}`)."
    )


def show_ollama_timeout_error() -> None:
    """Show a friendly message when Ollama was reached but answered too slowly.

    This is deliberately different from :func:`show_ollama_error`: the model is
    running fine, it just needed more time, so we must not tell the farmer that
    Ollama is unreachable.
    """
    st.warning(
        "भाषा मॉडेलपर्यंत पोहोचता आले, पण उत्तर देण्यासाठी खूप वेळ लागला (वेळ मर्यादा "
        "संपली). कृपया पुन्हा प्रयत्न करा — पहिल्या वेळी मॉडेल सुरू होण्यास जास्त वेळ "
        "लागतो. किंवा साइडबारमधून कमी स्रोत तुकडे निवडा."
    )


def load_resources_or_render_error():
    """Load the cached resources, or show a friendly error and return ``None``."""
    try:
        return load_resources()
    except Exception as error:  # noqa: BLE001 - show any load problem to the user
        st.error(
            "अनुक्रमित दस्तऐवज लोड करता आले नाहीत. आधी दस्तऐवज अनुक्रमित (index) केले "
            "आहेत ना ते तपासा (python index_documents.py). तपशील: " + str(error)
        )
        return None


def render_library_overview(summary: dict | None) -> None:
    """Show a small, honest overview of the indexed document library."""
    st.markdown("#### माहितीकोश (दस्तऐवज)")
    if not summary:
        st.caption("दस्तऐवज माहिती उपलब्ध नाही. आधी ingest.py चालवा.")
        return

    left, right = st.columns(2)
    if summary.get("document_count") is not None:
        left.metric("दस्तऐवज", summary["document_count"])
    if summary.get("total_chunks") is not None:
        right.metric("मजकूर तुकडे", summary["total_chunks"])

    review = summary.get("documents_needing_review") or []
    if review:
        st.caption("पुनरावलोकन आवश्यक: " + ", ".join(review))
    st.caption("आकडे data/processed/ingest_summary.json वरून.")


# ---------------------------------------------------------------------------
# Tab 1 - General question answering
# ---------------------------------------------------------------------------

def use_example_question(question: str) -> None:
    """Put an example question in the input box and ask it immediately."""
    st.session_state["question_input"] = question
    st.session_state["ask_example"] = question


def answer_general_question(question: str, top_k: int) -> None:
    """Run the RAG pipeline for one question and keep the result in history."""
    resources = load_resources_or_render_error()
    if resources is None:
        return
    collection, model = resources

    try:
        with st.spinner("दस्तऐवज शोधत आहे आणि उत्तर लिहित आहे..."):
            result = rag.answer_question(
                question,
                top_k=top_k,
                collection=collection,
                model=model,
            )
    except rag.OllamaUnavailableError:
        show_ollama_error()
        return
    except rag.OllamaTimeoutError:
        show_ollama_timeout_error()
        return
    except rag.OllamaError as error:
        st.error(f"भाषा मॉडेलने त्रुटी दिली: {error}")
        return
    except ValueError:
        st.warning("कृपया रिकामा प्रश्न टाकू नका.")
        return

    # Keep the conversation so earlier answers stay on screen. The form submit
    # and the example buttons each fire only once, so a question is never added
    # twice by accident.
    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []
    st.session_state["qa_history"].append(result)


def render_general_assistant(top_k: int) -> None:
    """Render the question-answering section with a chat-style answer area."""
    st.subheader("सामान्य सहाय्यक")
    st.write(
        "या प्रकल्पात सध्या अनुक्रमित (indexed) असलेल्या कृषी दस्तऐवजांबद्दल प्रश्न विचारा. "
        "कृषिसहायक त्या दस्तऐवजांमध्ये शोध घेऊन तिथे सापडलेल्या माहितीवरूनच उत्तर लिहिते."
    )

    with st.container(border=True):
        st.markdown("**उदाहरण प्रश्न**")
        example_columns = st.columns(len(EXAMPLE_QUESTIONS))
        for index, example in enumerate(EXAMPLE_QUESTIONS):
            example_columns[index].button(
                example,
                key=f"example_{index}",
                on_click=use_example_question,
                args=(example,),
                use_container_width=True,
            )

        with st.form("question_form"):
            typed_question = st.text_input(
                "तुमचा प्रश्न",
                key="question_input",
                placeholder="उदा. गाळप हंगाम २०२४–२५ साठी ऊसाचा एफआरपी दर किती आहे?",
            )
            submitted = st.form_submit_button(
                ASK_BUTTON, type="primary", use_container_width=True
            )

    # Clicking an example question sets this flag so it is answered at once.
    example_question = st.session_state.pop("ask_example", None)
    question = (example_question or typed_question or "").strip()

    if submitted or example_question:
        if not question:
            st.warning("कृपया 'विचारा' दाबण्यापूर्वी प्रश्न लिहा.")
        else:
            answer_general_question(question, top_k)

    history = st.session_state.get("qa_history", [])
    if history:
        st.markdown("---")
        for entry in history:
            render_chat_entry(entry)


# ---------------------------------------------------------------------------
# Tab 2 - Crop Advisory Assistant
# ---------------------------------------------------------------------------

def use_crop_example(example: str) -> None:
    """Fill the crop problem box with an example and ask it at once."""
    st.session_state["crop_problem"] = example
    st.session_state["crop_ask_example"] = True


def run_crop_advisory(crop: str, growth_stage: str, problem: str, top_k: int) -> None:
    """Run the crop-advisory RAG call and render the result."""
    resources = load_resources_or_render_error()
    if resources is None:
        return
    collection, model = resources

    try:
        with st.spinner("दस्तऐवज शोधत आहे आणि सल्ला लिहित आहे..."):
            result = features.advise_crop(
                crop,
                growth_stage,
                problem,
                collection=collection,
                model=model,
                top_k=top_k,
            )
    except ValueError as error:
        st.warning(str(error))
        return
    except rag.OllamaUnavailableError:
        show_ollama_error()
        return
    except rag.OllamaTimeoutError:
        show_ollama_timeout_error()
        return
    except rag.OllamaError as error:
        st.error(f"भाषा मॉडेलने त्रुटी दिली: {error}")
        return

    if result["insufficient_evidence"]:
        st.warning(result["answer"])
        render_sources(result["sources"])
        return

    st.markdown("#### सल्ला")
    st.write(result["answer"])
    render_sources(result["sources"])


def render_crop_advisory(top_k: int) -> None:
    """Render the Crop Advisory Assistant."""
    st.subheader("पीक सल्ला सहाय्यक")
    st.write(
        "पीक व त्याची वाढीची अवस्था निवडा, नंतर तुमचा प्रश्न किंवा समस्या लिहा. "
        "सल्ला फक्त अनुक्रमित दस्तऐवजांवरूनच लिहिला जातो."
    )
    st.warning(CROP_DISCLAIMER)

    with st.container(border=True):
        left, right = st.columns(2)
        crop = left.selectbox("पीक", features.CROP_OPTIONS, key="crop_select")
        growth_stage = right.selectbox(
            "वाढीची अवस्था", features.GROWTH_STAGES, key="stage_select"
        )

        problem = st.text_area(
            "तुमचा प्रश्न किंवा समस्या",
            key="crop_problem",
            placeholder="उदा. पाने पिवळी पडत आहेत. मी काय तपासावे?",
        )

        if st.button(CROP_ASK_BUTTON, key="crop_ask", type="primary", use_container_width=True):
            asked_now = True
        else:
            asked_now = False

    with st.expander("उदाहरण प्रश्न (फक्त दाखवण्यासाठी)"):
        st.caption(
            "ही उदाहरणे प्रश्न कसा विचारावा हे दाखवतात. ती फक्त दाखवण्यासाठी आहेत, "
            "पडताळलेला सल्ला नाही, आणि त्यांची उत्तरे आधीच लिहिलेली नाहीत."
        )
        for index, example in enumerate(features.CROP_EXAMPLE_QUESTIONS):
            st.button(
                example,
                key=f"crop_example_{index}",
                on_click=use_crop_example,
                args=(example,),
            )

    asked_example = st.session_state.pop("crop_ask_example", False)
    if asked_now or asked_example:
        if not problem.strip():
            st.warning("कृपया तुमचा प्रश्न किंवा समस्या लिहा.")
        else:
            run_crop_advisory(crop, growth_stage, problem, top_k)


# ---------------------------------------------------------------------------
# Tab 3 - Government Scheme Eligibility Checker
# ---------------------------------------------------------------------------

def render_criteria(title: str, items: list[dict], status: str) -> None:
    """Render one category of eligibility criteria with a clear status badge."""
    label, tone = STATUS_LABELS.get(status, (title, "unknown"))
    st.markdown(f"##### {title}")
    if not items:
        st.caption("या श्रेणीत सध्या काही अटी नाहीत.")
        return
    for item in items:
        with st.container(border=True):
            st.markdown(
                f'<span class="ks-chip ks-chip-{tone}">{label}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**{item['criterion']}**")
            if item.get("explanation"):
                st.write(item["explanation"])
            if item.get("sources"):
                st.caption("आधार देणारे स्रोत: " + "; ".join(build_source_labels(item["sources"])))


def render_eligibility_result(result: dict) -> None:
    """Render a structured eligibility-check result."""
    if result.get("fictional_sources"):
        st.warning(
            "या तपासणीसाठी वापरलेले दस्तऐवज काल्पनिक नमुने आहेत. हा निकाल फक्त दाखवण्यासाठी "
            "आहे व खरी पात्रता माहिती नाही."
        )

    if result["insufficient_information"]:
        st.warning(result["message"])
        render_sources(result.get("retrieved_sources", []))
        return

    st.markdown("### प्राथमिक निकाल")
    st.caption(
        "ही प्राथमिक माहिती तपासणी आहे, ही अधिकृत पात्रता निश्चिती नाही. सर्व काही अधिकृत "
        "योजना दस्तऐवज किंवा कार्यालयाकडून पडताळून पहा."
    )
    if result.get("message"):
        st.write(result["message"])

    render_criteria("बहुधा पूर्ण होणाऱ्या अटी", result["satisfied"], "satisfied")
    render_criteria("बहुधा पूर्ण न होणाऱ्या अटी", result["not_satisfied"], "not_satisfied")
    render_criteria("तपासता न आलेल्या अटी", result["unverified"], "unverified")

    render_sources(result.get("retrieved_sources", []))


def run_eligibility_check(scheme_name: str, answers: dict, top_k: int) -> None:
    """Run the eligibility check and render the result."""
    resources = load_resources_or_render_error()
    if resources is None:
        return
    collection, model = resources

    try:
        with st.spinner("योजनेची माहिती शोधत आहे आणि अटींची तुलना करत आहे..."):
            result = features.assess_eligibility(
                scheme_name,
                answers,
                collection=collection,
                model=model,
                top_k=top_k,
            )
    except rag.OllamaUnavailableError:
        show_ollama_error()
        return
    except rag.OllamaTimeoutError:
        show_ollama_timeout_error()
        return
    except rag.OllamaError as error:
        st.error(f"भाषा मॉडेलने त्रुटी दिली: {error}")
        return
    except ValueError as error:
        st.warning(str(error))
        return

    render_eligibility_result(result)


def render_eligibility_checker(top_k: int) -> None:
    """Render the Government Scheme Eligibility Checker."""
    st.subheader("शासकीय योजना पात्रता तपासणी")
    st.write(
        "स्वतःबद्दल आणि योजनेबद्दल काही प्रश्नांची उत्तरे द्या. कृषिसहायक तुमची उत्तरे योजनेच्या "
        "अनुक्रमित दस्तऐवजांतील पात्रता अटींशी एक एक अट तपासून तुलना करते."
    )
    st.warning(ELIGIBILITY_DISCLAIMER)

    with st.container(border=True):
        scheme_choice = st.selectbox(
            "योजना",
            features.SCHEME_OPTIONS,
            key="elig_scheme",
        )
        custom_scheme = ""
        if scheme_choice == features.OTHER_SCHEME:
            custom_scheme = st.text_input("योजनेचे नाव", key="elig_custom_scheme")

        with st.form("eligibility_form"):
            state = st.text_input("राज्य", key="elig_state", placeholder="उदा. महाराष्ट्र")
            district = st.text_input("जिल्हा (ऐच्छिक)", key="elig_district")
            landholding = st.text_input(
                "जमीन धारण / मालकीचा तपशील",
                key="elig_land",
                placeholder="उदा. १.५ हेक्टर (माहीत नसल्यास रिकामे ठेवा)",
            )
            category = st.selectbox(
                "शेतकरी वर्ग",
                features.FARMER_CATEGORIES,
                key="elig_category",
            )
            other = st.text_area("इतर संबंधित तपशील (ऐच्छिक)", key="elig_other")

            submitted = st.form_submit_button(
                ELIGIBILITY_BUTTON, type="primary", use_container_width=True
            )

    st.caption(
        "आधार क्रमांक, बँक खाते क्रमांक किंवा OTP टाकू नका. या प्राथमिक तपासणीसाठी फक्त "
        "गैर-संवेदनशील माहिती पुरते."
    )

    if submitted:
        if scheme_choice == features.OTHER_SCHEME:
            scheme_name = custom_scheme.strip()
        else:
            scheme_name = scheme_choice

        if not scheme_name:
            st.warning("कृपया योजनेचे नाव लिहा.")
            return

        answers = features.build_answers(
            state=state,
            district=district,
            landholding=landholding,
            category=category,
            other=other,
        )
        run_eligibility_check(scheme_name, answers, top_k)


# ---------------------------------------------------------------------------
# Tab 4 - Information and limitations
# ---------------------------------------------------------------------------

def render_info_tab(summary: dict | None) -> None:
    """Explain how the app works and where its limits are with information cards."""
    st.subheader(TAB_INFO)
    st.write(
        "कृषिसहायक हे एक अभ्यास-प्रकल्प (capstone) सहाय्यक आहे. खालील मुद्दे वाचून याचा "
        "वापर कसा करावा हे समजून घ्या."
    )

    st.markdown(
        '<div class="ks-note">'
        "<strong>कृषिसहायक कसे काम करते:</strong> तुम्ही मराठीत प्रश्न विचारता; प्रणाली "
        "अनुक्रमित दस्तऐवजांमध्ये सर्वाधिक संबंधित भाग शोधते; आणि त्या माहितीवरून उत्तर व "
        "त्याचे स्रोत दाखवते."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    for start in range(0, len(INFO_CARDS), 2):
        columns = st.columns(2)
        for column, (title, body) in zip(columns, INFO_CARDS[start : start + 2]):
            with column:
                with st.container(border=True):
                    st.markdown(
                        f'<p class="ks-card-title">{title}</p>'
                        f'<p class="ks-card-body">{body}</p>',
                        unsafe_allow_html=True,
                    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### स्रोत दस्तऐवजांबद्दल")
    st.write(
        "उत्तरांमध्ये दाखवलेले स्रोत मूळ दस्तऐवजांच्या नावासह आणि पृष्ठ क्रमांकासह येतात "
        "(`उदा. 9.pdf — तुकडा 3, पृष्ठ 1`). ही माहिती दस्तऐवजांमधूनच घेतली जाते, भाषा "
        "मॉडेलकडून नाही."
    )
    if summary and summary.get("documents_needing_review"):
        st.caption(
            "जुन्या फॉन्टमुळे काही दस्तऐवजांचा मजकूर अपूर्ण असू शकतो; असे दस्तऐवज "
            "पुनरावलोकनासाठी खुणलेले आहेत: " + ", ".join(summary["documents_needing_review"]) + "."
        )

    st.warning(ELIGIBILITY_DISCLAIMER)


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def main() -> None:
    """Render the KrishiSahayak Streamlit dashboard."""
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="centered")
    inject_styles()

    summary = load_library_summary()

    render_hero()
    st.warning(DISCLAIMER)
    render_dashboard_grid(summary)

    with st.sidebar:
        st.header("सेटिंग्ज")
        st.caption(f"भाषा मॉडेल: `{rag.get_ollama_model()}`")
        top_k = st.slider(
            "पुनर्प्राप्त करायच्या स्रोत तुकड्यांची संख्या",
            min_value=1,
            max_value=10,
            value=rag.DEFAULT_TOP_K,
        )
        st.markdown("---")
        render_library_overview(summary)
        st.markdown("---")
        st.caption(
            "वरच्या टॅबमधून विभाग निवडा. समाविष्ट दस्तऐवज या प्रकल्पासाठी वापरले जातात; "
            "उत्तरांवर विश्वास ठेवण्यापूर्वी अधिकृत PDF वापरा."
        )

    ask_tab, crop_tab, eligibility_tab, info_tab = st.tabs(
        [TAB_ASK, TAB_CROP, TAB_ELIGIBILITY, TAB_INFO]
    )
    with ask_tab:
        render_general_assistant(top_k)
    with crop_tab:
        render_crop_advisory(top_k)
    with eligibility_tab:
        render_eligibility_checker(top_k)
    with info_tab:
        render_info_tab(summary)


if __name__ == "__main__":
    main()
