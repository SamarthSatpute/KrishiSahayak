"""KrishiSahayak - retrieval + answer generation (Phase 4: RAG pipeline).

This module implements the Retrieval-Augmented Generation pipeline:

  1. embed the user's question with the SAME model used for indexing,
  2. retrieve the closest chunks from the existing ChromaDB collection,
  3. send the question and the retrieved context to Ollama (Llama 3.1 8B),
  4. return an answer grounded in that context, together with the real source
     metadata that came from ChromaDB.

Retrieval and indexing helpers are reused from ``index_documents.py`` so the
ingestion/indexing code is not duplicated.

The web interface is provided separately by ``backend/api.py`` and
``krishisahayak_frontend/``; the RAG pipeline itself has no UI code.

Quick start (with the virtual environment active, from the project folder):

    python rag.py --question "ऊस पिकाची एफ.आर.पी. किती आहे?"
    python rag.py --question "योजनेची पात्रता काय आहे?" --top-k 3
"""

from __future__ import annotations

import argparse
import os
import re

import requests
from sentence_transformers import SentenceTransformer

import index_documents as idx

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_TOP_K = idx.DEFAULT_TOP_K  # 5

# Ollama settings. The model name and host can be overridden with environment
# variables so they are configured in ONE place, never hard-coded throughout.
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
# A local 8B model running on CPU can take well over two minutes to answer a
# full retrieved context (measured ~130 s for this project), so this safety
# limit is deliberately generous. It is a ceiling, not a target: a fast machine
# returns much sooner. Override per call with ``timeout=`` or ``--timeout``.
DEFAULT_OLLAMA_TIMEOUT = 300.0  # seconds

# Low temperature keeps the answers closely tied to the retrieved context
# instead of drifting into free-form text.
DEFAULT_TEMPERATURE = 0.1

# The system prompt keeps the model grounded in the retrieved context and makes
# it answer in simple Marathi. It is written in Marathi on purpose so the rules
# (and the answer) stay in the language the farmer reads.
SYSTEM_PROMPT = (
    "तुम्ही 'कृषिसहायक' आहात — महाराष्ट्रातील शेतकऱ्यांना शासकीय योजना, अनुदाने व पीक "
    "सल्ला सोप्या मराठीत समजून सांगणारा सहाय्यक.\n"
    "खालील नियम काटेकोरपणे पाळा:\n"
    "1. उत्तर नेहमी सोप्या, सहज मराठीत द्या.\n"
    "2. फक्त वापरकर्त्याने दिलेल्या क्रमांकित स्रोत मजकुराचा (context) वापर करून उत्तर द्या.\n"
    "3. स्रोत मजकुरात नसलेली योजनेची नावे, पात्रता अटी, रकमा, तारखा, मुदती, एफ.आर.पी. दर "
    "किंवा औषधोपचार स्वतःहून तयार करू नका.\n"
    "4. स्रोत मजकुरात पुरेशी माहिती नसल्यास स्पष्टपणे सांगा की ही माहिती दस्तऐवजांमध्ये "
    "उपलब्ध नाही.\n"
    "5. जे स्रोत वापरले त्यांचे कंसातील क्रमांक वाक्याशेजारी लिहा; इंग्रजी अंक वापरा "
    "(उदा. [1] किंवा [2]).\n"
    "6. शासकीय ठराव जुना असल्यास तो सध्या लागू आहे असे सांगू नका; 'या ठरावानुसार' असे म्हणा "
    "आणि सध्याची स्थिती अधिकृत कार्यालयाकडून तपासावी अशी सूचना द्या.\n"
    "7. कोणताही शेतकरी मंजूर, पात्र किंवा हक्कदार आहे असे ठामपणे सांगू नका.\n"
    "8. आकडे, तारखा, रकमा व अटी स्रोत मजकुरातील मूळ देवनागरी स्वरूपातच ठेवा."
)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "अनुक्रमित (indexed) दस्तऐवजांमध्ये या प्रश्नाचे उत्तर देण्यासाठी पुरेशी माहिती आढळली "
    "नाही. कृपया प्रश्न वेगळ्या शब्दांत विचारा, किंवा संबंधित दस्तऐवज जोडून पुन्हा "
    "अनुक्रमित (index) करा. टीप: सध्या समाविष्ट असलेले नमुना दस्तऐवज काल्पनिक आहेत आणि "
    "खरी शासकीय धोरणे नाहीत."
)

# The model is asked to cite context blocks by their bracketed number, e.g.
# "[2]". We use those numbers to find which retrieved chunks were really used.
CITATION_PATTERN = re.compile(r"\[(\d+)\]")


class OllamaError(Exception):
    """Raised when Ollama returns an error or an unusable response."""


class OllamaUnavailableError(OllamaError):
    """Raised when Ollama cannot be reached at all (not running / not installed)."""


class OllamaTimeoutError(OllamaError):
    """Raised when Ollama was reached but did not answer within the timeout.

    This is a *slow generation* problem (common with a large local model on a
    CPU), not a connection problem, so it is kept separate from
    :class:`OllamaUnavailableError` on purpose. Reporting it as "cannot reach
    Ollama" would be misleading.
    """


def get_ollama_host() -> str:
    """Return the Ollama base URL (``OLLAMA_HOST`` environment variable)."""
    return os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST).rstrip("/")


def get_ollama_model() -> str:
    """Return the Ollama chat model (``OLLAMA_MODEL`` environment variable)."""
    return os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)


def get_ollama_chat_url() -> str:
    """Return the Ollama chat endpoint URL."""
    return f"{get_ollama_host()}/api/chat"


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    collection=None,
    model: SentenceTransformer | None = None,
    chroma_dir=idx.DEFAULT_CHROMA_DIR,
    embedding_model: str | None = None,
) -> list[dict]:
    """Retrieve the ``top_k`` chunks most relevant to ``question``.

    Returns a list of flat dictionaries with the keys ``text``, ``document``,
    ``page`` (``None`` when the source has no page), ``chunk_index`` and
    ``distance``. Never returns more chunks than the collection holds, and
    returns an empty list for an empty collection.
    """
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    embedding_model = embedding_model or idx.get_embedding_model()

    # Open the existing persistent collection when one was not supplied.
    if collection is None:
        client = idx.make_client(chroma_dir)
        collection = idx.get_collection(client, reset=False, embedding_model=embedding_model)

    # Nothing indexed yet: return no evidence instead of failing.
    if collection.count() == 0:
        return []

    if model is None:
        model = SentenceTransformer(embedding_model)

    # Reuse the tested search helper (it embeds the question and caps top_k).
    matches = idx.search(collection, model, question, top_k)

    results: list[dict] = []
    for match in matches:
        metadata = match.get("metadata") or {}
        results.append(
            {
                "text": match.get("text", ""),
                "document": metadata.get("document", "unknown"),
                "page": metadata.get("page"),            # None when not present
                "chunk_index": metadata.get("chunk_index"),
                "distance": match.get("distance"),
            }
        )
    return results


def build_sources(retrieved: list[dict]) -> list[dict]:
    """Build the source-reference list from the REAL retrieved metadata.

    Citations always come from ChromaDB metadata, never from the language
    model, so they cannot be invented. Optional fields are included only when
    they actually exist.
    """
    sources: list[dict] = []
    for item in retrieved:
        source: dict = {"document": item.get("document", "unknown")}
        if item.get("page") is not None:
            source["page"] = item["page"]
        if item.get("chunk_index") is not None:
            source["chunk_index"] = item["chunk_index"]
        if item.get("distance") is not None:
            source["distance"] = item["distance"]
        sources.append(source)
    return sources


def format_source(source: dict) -> str:
    """Format one source reference as a short, readable string."""
    document = source.get("document", "unknown")
    details: list[str] = []
    if "page" in source:
        details.append(f"page {source['page']}")
    if "chunk_index" in source:
        details.append(f"chunk {source['chunk_index']}")
    if "distance" in source:
        details.append(f"distance {source['distance']:.4f}")
    if details:
        return f"{document} ({', '.join(details)})"
    return document


def select_used_sources(answer_text: str, retrieved: list[dict]) -> list[dict]:
    """Return references for the chunks the answer actually cited.

    The language model only provides bracketed numbers (for example ``[2]``).
    Those numbers are mapped back to the REAL retrieved chunks, so the returned
    metadata always comes from ChromaDB and cannot be invented by the model.
    Numbers that do not match a retrieved chunk are ignored.
    """
    used_chunks: list[dict] = []
    seen_indices: set[int] = set()
    for match in CITATION_PATTERN.finditer(answer_text or ""):
        index = int(match.group(1)) - 1
        if 0 <= index < len(retrieved) and index not in seen_indices:
            seen_indices.add(index)
            used_chunks.append(retrieved[index])
    return build_sources(used_chunks)


# ---------------------------------------------------------------------------
# Building the prompt
# ---------------------------------------------------------------------------

def build_context(retrieved: list[dict]) -> str:
    """Turn retrieved chunks into numbered context blocks for the prompt."""
    blocks: list[str] = []
    for number, item in enumerate(retrieved, start=1):
        header = f"[{number}] document={item.get('document', 'unknown')}"
        if item.get("page") is not None:
            header += f", page={item['page']}"
        if item.get("chunk_index") is not None:
            header += f", chunk_index={item['chunk_index']}"
        blocks.append(f"{header}\n{item.get('text', '')}")
    return "\n\n".join(blocks)


def build_user_message(question: str, retrieved: list[dict]) -> str:
    """Build the user message containing the question and retrieved context."""
    if not retrieved:
        return question
    return (
        "Source context:\n\n"
        f"{build_context(retrieved)}\n\n"
        f"Question: {question}\n\n"
        "वरील स्रोत मजकुराचाच वापर करून सोप्या मराठीत उत्तर द्या आणि वापरलेल्या "
        "दस्तऐवजांची नावे नमूद करा."
    )


# ---------------------------------------------------------------------------
# Talking to Ollama
# ---------------------------------------------------------------------------

def post_chat(
    messages: list[dict],
    *,
    model_name: str | None = None,
    timeout: float = DEFAULT_OLLAMA_TIMEOUT,
    json_mode: bool = False,
) -> str:
    """Send chat messages to Ollama and return the assistant reply text.

    This is the single place that performs the HTTP request. ``json_mode`` asks
    Ollama to constrain the reply to valid JSON (used by the eligibility
    checker). Raises ``OllamaUnavailableError`` if the server cannot be reached,
    ``OllamaTimeoutError`` if the server was reached but answered too slowly,
    and ``OllamaError`` for other HTTP or response problems.
    """
    model_name = model_name or get_ollama_model()
    payload: dict = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "options": {"temperature": DEFAULT_TEMPERATURE},
    }
    if json_mode:
        payload["format"] = "json"

    url = get_ollama_chat_url()
    try:
        response = requests.post(url, json=payload, timeout=timeout)
    except requests.exceptions.ConnectTimeout as error:
        # The connection itself timed out: the server is really not reachable.
        raise OllamaUnavailableError(
            f"Could not reach Ollama at {url} ({type(error).__name__})."
        ) from error
    except requests.exceptions.ReadTimeout as error:
        # The server WAS reached and is still generating. This is a slow-answer
        # problem, not a connection problem, so it must NOT be reported as
        # "unavailable". A large local model on CPU often needs more time.
        raise OllamaTimeoutError(
            f"Ollama at {url} was reached but did not finish answering within "
            f"{timeout:.0f}s. Try again, use a smaller model, retrieve fewer "
            f"chunks (lower top_k), or raise the timeout."
        ) from error
    except requests.RequestException as error:
        raise OllamaUnavailableError(
            f"Could not reach Ollama at {url} ({type(error).__name__})."
        ) from error

    if response.status_code == 404:
        raise OllamaError(
            f"Ollama could not find the model '{model_name}'. "
            f"Pull it first with: ollama pull {model_name}"
        )
    if response.status_code != 200:
        body = (response.text or "")[:200]
        raise OllamaError(f"Ollama returned HTTP {response.status_code}: {body}")

    try:
        data = response.json()
    except ValueError as error:
        raise OllamaError("Ollama returned a response that was not valid JSON.") from error

    if not isinstance(data, dict):
        raise OllamaError("Ollama returned an unexpected response format.")

    content = (data.get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise OllamaError("Ollama returned an empty answer.")

    return content.strip()


def ask_ollama(
    system_prompt: str,
    user_message: str,
    *,
    model_name: str | None = None,
    timeout: float = DEFAULT_OLLAMA_TIMEOUT,
    json_mode: bool = False,
) -> str:
    """Ask Ollama using a custom system prompt and user message.

    The crop-advisory and eligibility features need their own instructions while
    still sharing the same HTTP handling as :func:`call_ollama`.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]
    return post_chat(messages, model_name=model_name, timeout=timeout, json_mode=json_mode)


def call_ollama(
    question: str,
    retrieved: list[dict],
    *,
    model_name: str | None = None,
    timeout: float = DEFAULT_OLLAMA_TIMEOUT,
) -> str:
    """Send the question and retrieved context to Ollama and return the reply.

    Raises ``OllamaUnavailableError`` if the server cannot be reached, and
    ``OllamaError`` for other HTTP or response problems.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(question, retrieved)},
    ]
    return post_chat(messages, model_name=model_name, timeout=timeout)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def answer_question(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    *,
    collection=None,
    model: SentenceTransformer | None = None,
    chroma_dir=idx.DEFAULT_CHROMA_DIR,
    embedding_model: str | None = None,
    ollama_model: str | None = None,
    timeout: float = DEFAULT_OLLAMA_TIMEOUT,
) -> dict:
    """Run the full RAG pipeline and return a response dictionary.

    The returned dictionary has the keys ``question``, ``answer``, ``sources``
    and ``insufficient_evidence``. If no evidence is retrieved, no answer is
    generated from the model's own knowledge - a clear insufficient-evidence
    response is returned instead.
    """
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    question = question.strip()
    retrieved = retrieve(
        question,
        top_k,
        collection=collection,
        model=model,
        chroma_dir=chroma_dir,
        embedding_model=embedding_model,
    )
    sources = build_sources(retrieved)

    # No evidence: do not ask the LLM to answer from its own memory.
    if not retrieved:
        return {
            "question": question,
            "answer": INSUFFICIENT_EVIDENCE_MESSAGE,
            "sources": [],
            "insufficient_evidence": True,
        }

    answer_text = call_ollama(
        question,
        retrieved,
        model_name=ollama_model,
        timeout=timeout,
    )

    # Prefer only the chunks the answer actually cited (mapped to real
    # metadata). If the model used no bracketed citations, fall back to the
    # full retrieved set so the sources are still shown.
    used_sources = select_used_sources(answer_text, retrieved)

    return {
        "question": question,
        "answer": answer_text,
        "sources": used_sources or sources,
        "insufficient_evidence": False,
    }


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def print_response(result: dict) -> None:
    """Print a RAG response in a readable form."""
    print("=" * 70)
    print(f"Question: {result['question']}")
    print("=" * 70)
    print("\nAnswer:\n")
    print(result["answer"])

    print("\nSources:")
    if result["sources"]:
        for number, source in enumerate(result["sources"], start=1):
            print(f"  [{number}] {format_source(source)}")
    else:
        print("  (none)")

    if result["insufficient_evidence"]:
        print("\nNote: insufficient evidence was found in the indexed documents.")
    print("=" * 70)


def print_ollama_help() -> None:
    """Explain what to do when Ollama is not available."""
    model_name = get_ollama_model()
    print("\nOllama is not available, so no answer could be generated.")
    print("The retrieved sources above still came from ChromaDB.")
    print("\nTo use the language model:")
    print("  1. Install Ollama:        https://ollama.com/download")
    print("  2. Start the server:      ollama serve")
    print(f"  3. Download the model:    ollama pull {model_name}")
    print("  4. Check it is running:   ollama list")
    print("\nYou can still search the documents without the LLM:")
    print('  python index_documents.py --search "your question"')


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the RAG pipeline for one question."""
    parser = argparse.ArgumentParser(
        description="Ask KrishiSahayak a question using the local RAG pipeline."
    )
    parser.add_argument("--question", "-q", required=True, help="The question to ask.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--chroma-dir",
        default=str(idx.DEFAULT_CHROMA_DIR),
        help="Folder of the local ChromaDB database (default: chroma_db)",
    )
    parser.add_argument(
        "--embedding-model",
        default=idx.get_embedding_model(),
        help=f"Embedding model (default: {idx.get_embedding_model()})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Ollama model (default: {get_ollama_model()} or $OLLAMA_MODEL)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_OLLAMA_TIMEOUT,
        help=f"Ollama request timeout in seconds (default: {DEFAULT_OLLAMA_TIMEOUT})",
    )
    args = parser.parse_args(argv)

    try:
        result = answer_question(
            args.question,
            top_k=args.top_k,
            chroma_dir=args.chroma_dir,
            embedding_model=args.embedding_model,
            ollama_model=args.model,
            timeout=args.timeout,
        )
    except ValueError as error:
        print(f"ERROR: {error}")
        return 1
    except OllamaUnavailableError as error:
        print(f"\n{error}")
        # Show the retrieved sources even if generation failed.
        try:
            retrieved = retrieve(
                args.question,
                top_k=args.top_k,
                chroma_dir=args.chroma_dir,
                embedding_model=args.embedding_model,
            )
            print("\nSources retrieved from the documents:")
            for number, source in enumerate(build_sources(retrieved), start=1):
                print(f"  [{number}] {format_source(source)}")
        except Exception:  # noqa: BLE001 - best effort only
            pass
        print_ollama_help()
        return 1
    except OllamaTimeoutError as error:
        print(f"\nERROR: {error}")
        print("\nThe model is reachable but slow. Options:")
        print("  * ask again (the first run also loads the model into memory),")
        print("  * use a smaller model (--model llama3.2:3b),")
        print("  * retrieve fewer chunks (--top-k 3), or")
        print("  * raise --timeout (seconds).")
        return 1
    except OllamaError as error:
        print(f"\nERROR: {error}")
        print_ollama_help()
        return 1

    print_response(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
