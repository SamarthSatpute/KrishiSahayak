"""KrishiSahayak - embedding generation and ChromaDB indexing (Phase 3).

This module reads the chunks produced by ``ingest.py`` (``data/processed/
chunks.jsonl``), turns each chunk into an embedding with Sentence Transformers,
and stores the text, embedding and metadata in a local ChromaDB collection
called ``krishisahayak_documents`` under ``chroma_db/``.

The chunks are Marathi, so the default embedding model is a multilingual one
(``sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2``). The same
model must be used for indexing and for searching; the model name is stored in
the collection metadata and a mismatch is reported instead of silently mixing
vectors from two different models.

It can also search the collection: the question is embedded with the same
model and the closest chunks are returned with their metadata and distances.

What this phase does NOT do (on purpose): no LLM answers, no web interface.

Quick start (with the virtual environment active, from the project folder):

    python index_documents.py
    python index_documents.py --search "When should farmers sow the crop?"
    python index_documents.py --reset            # rebuild the collection
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------

DEFAULT_CHUNKS_FILE = Path("data/processed/chunks.jsonl")
DEFAULT_CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "krishisahayak_documents"

# A multilingual model that understands Marathi (and English) text. The SAME
# model MUST be used for indexing and for searching, otherwise the vectors are
# not comparable. It can be overridden with the EMBEDDING_MODEL environment
# variable (or the --model flag).
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

DEFAULT_TOP_K = 5
DEFAULT_BATCH_SIZE = 32

# --- Transparent query normalization + lexical re-ranking -------------------
# The PDFs write numbers in ASCII ("2024-2025", "10.25", "0.1") while farmers
# often type Marathi digits ("२०२४–२५", "१०.२५", "०.१"). The question is
# normalized to ASCII digits (and dotted Marathi acronyms such as
# "एफ.आर.पी." are merged) so both spellings match the same documents.
#
# On top of the vector search we add a small, fully transparent lexical boost:
# ChromaDB returns a wider candidate pool by cosine similarity, then each
# candidate is re-scored as ``similarity + weight * lexical_overlap`` where
# ``lexical_overlap`` is the fraction of the question's content words that
# appear in the chunk. This lifts distinctive terms (e.g. "तोडणी यंत्र",
# "एफआरपी") that the embedding model under-weights, with no new dependency and
# no change to the stored embeddings.
DEFAULT_RERANK_POOL = 60
DEFAULT_RERANK_WEIGHT = 0.3


class EmbeddingModelMismatchError(RuntimeError):
    """Raised when the collection was built with a different embedding model."""


def get_embedding_model() -> str:
    """Return the embedding model name (``EMBEDDING_MODEL`` env var or default)."""
    return os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL


# ---------------------------------------------------------------------------
# Reading and validating chunks
# ---------------------------------------------------------------------------

def load_chunks(chunks_path: Path | str) -> tuple[list[dict], int, list[str]]:
    """Read a JSONL chunks file, skipping records that cannot be indexed.

    Returns ``(valid_chunks, skipped_count, problems)`` where ``problems`` is a
    list of human-readable messages about the skipped lines. Empty lines,
    malformed JSON and records without usable text are skipped gracefully.
    """
    path = Path(chunks_path)
    if not path.is_file():
        raise FileNotFoundError(f"Chunks file not found: {path}")

    valid_chunks: list[dict] = []
    skipped_count = 0
    problems: list[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue  # ignore blank lines

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as error:
                skipped_count += 1
                problems.append(f"line {line_number}: invalid JSON ({error.msg})")
                continue

            if not isinstance(record, dict):
                skipped_count += 1
                problems.append(f"line {line_number}: not a JSON object")
                continue

            text = record.get("text")
            if not isinstance(text, str) or not text.strip():
                skipped_count += 1
                problems.append(f"line {line_number}: missing or empty 'text'")
                continue

            valid_chunks.append(record)

    return valid_chunks, skipped_count, problems


def make_chunk_id(chunk: dict) -> str:
    """Return a stable, unique ID for a chunk.

    The ID is derived from the document name, page and chunk index. Because it
    is deterministic, indexing the same chunks again overwrites the same rows
    instead of adding duplicates.
    """
    document = str(chunk.get("document", "unknown"))
    page = chunk.get("page")
    page_part = "none" if page is None else str(page)

    chunk_index = chunk.get("chunk_index")
    if isinstance(chunk_index, int):
        identity = f"{document}|page={page_part}|index={chunk_index}"
    else:
        # No usable chunk index: fall back to a hash of the text so that
        # different chunks do not collide.
        text_digest = hashlib.sha1(str(chunk.get("text", "")).encode("utf-8")).hexdigest()[:12]
        identity = f"{document}|page={page_part}|text={text_digest}"

    digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:24]
    return f"chunk_{digest}"


def build_metadata(chunk: dict) -> dict:
    """Build the ChromaDB metadata dictionary for a chunk.

    Only scalar values are stored (ChromaDB metadata cannot hold ``None``), so
    a page number is included only when the chunk actually has one.
    """
    metadata: dict = {"document": str(chunk.get("document", "unknown"))}

    chunk_index = chunk.get("chunk_index")
    if isinstance(chunk_index, int):
        metadata["chunk_index"] = chunk_index

    page = chunk.get("page")
    if isinstance(page, int):
        metadata["page"] = page

    char_count = chunk.get("char_count")
    if isinstance(char_count, int):
        metadata["char_count"] = char_count

    return metadata


# ---------------------------------------------------------------------------
# ChromaDB collection
# ---------------------------------------------------------------------------

def make_client(chroma_dir: Path | str = DEFAULT_CHROMA_DIR) -> chromadb.ClientAPI:
    """Create a persistent ChromaDB client stored in ``chroma_dir``."""
    Path(chroma_dir).mkdir(parents=True, exist_ok=True)
    settings = chromadb.Settings(anonymized_telemetry=False)
    return chromadb.PersistentClient(path=str(chroma_dir), settings=settings)


def get_collection(
    client: chromadb.ClientAPI,
    reset: bool = False,
    embedding_model: str | None = None,
):
    """Open (or create) the documents collection, optionally deleting it first.

    The embedding-model name is stored in the collection metadata so that the
    collection can never be accidentally filled with vectors from two different
    models (which would make search results meaningless). If the collection
    already holds data from another model, ``EmbeddingModelMismatchError`` is
    raised and the caller is asked to rebuild with ``reset=True``.
    """
    desired_model = embedding_model or get_embedding_model()
    metadata = {"hnsw:space": "cosine", "embedding_model": desired_model}

    if reset:
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:  # noqa: BLE001 - collection may not exist yet
            pass

    collection = client.get_or_create_collection(name=COLLECTION_NAME, metadata=metadata)
    stored_model = (collection.metadata or {}).get("embedding_model")

    if stored_model == desired_model:
        return collection

    if collection.count() == 0:
        # Empty collection: safe to stamp it with the requested model.
        try:
            collection.modify(metadata=metadata)
        except Exception:  # noqa: BLE001 - metadata update is best-effort
            pass
        return collection

    raise EmbeddingModelMismatchError(
        f"Collection '{COLLECTION_NAME}' was built with embedding model "
        f"'{stored_model or 'unknown'}', but '{desired_model}' was requested. "
        f"Embeddings from different models cannot be mixed. Rebuild the "
        f"collection with --reset (this re-embeds every chunk)."
    )


# ---------------------------------------------------------------------------
# Embedding and indexing
# ---------------------------------------------------------------------------

def embed_texts(model: SentenceTransformer, texts: list[str], batch_size: int = DEFAULT_BATCH_SIZE):
    """Embed a list of texts, returning plain Python lists of floats.

    ``normalize_embeddings=True`` keeps embeddings on the unit sphere, which
    pairs well with the cosine distance used by the collection.
    """
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vector.tolist() for vector in vectors]


def index_chunks(
    chunks: list[dict],
    collection,
    model: SentenceTransformer,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Embed and upsert chunks into the collection. Returns the number indexed."""
    indexed = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        ids = [make_chunk_id(chunk) for chunk in batch]
        texts = [str(chunk["text"]) for chunk in batch]
        metadatas = [build_metadata(chunk) for chunk in batch]
        embeddings = embed_texts(model, texts, batch_size)

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        indexed += len(batch)

    return indexed


def run_indexing(
    chunks_file: Path | str = DEFAULT_CHUNKS_FILE,
    chroma_dir: Path | str = DEFAULT_CHROMA_DIR,
    model_name: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    reset: bool = False,
) -> dict:
    """Load chunks, embed them and store them in ChromaDB.

    Returns a summary dictionary.
    """
    model_name = model_name or get_embedding_model()
    chunks, skipped_count, problems = load_chunks(chunks_file)

    client = make_client(chroma_dir)
    collection = get_collection(client, reset=reset, embedding_model=model_name)

    model = SentenceTransformer(model_name)
    indexed_count = index_chunks(chunks, collection, model, batch_size)

    return {
        "chunks_file": str(chunks_file),
        "chroma_dir": str(chroma_dir),
        "collection": COLLECTION_NAME,
        "embedding_model": model_name,
        "chunks_loaded": len(chunks),
        "chunks_indexed": indexed_count,
        "chunks_skipped": skipped_count,
        "problems": problems,
        "collection_count": collection.count(),
        "reset": reset,
    }


# ---------------------------------------------------------------------------
# Searching
# ---------------------------------------------------------------------------

def search(
    collection,
    model: SentenceTransformer,
    question: str,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int | None = None,
) -> list[dict]:
    """Return the ``top_k`` chunks most relevant to ``question``.

    ChromaDB first ranks a wider candidate pool by cosine similarity, then a
    small transparent lexical boost (:func:`rerank_matches`) re-orders that
    pool. Each result contains the chunk text, its metadata, the cosine
    ``distance`` (lower is closer) and a ``similarity`` score (``1 - distance``,
    higher is closer), plus the ``lexical_score`` and combined ``rerank_score``
    used for ordering.
    """
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    total = collection.count()
    if total == 0:
        return []

    query_vector = embed_texts(model, [question])[0]
    pool = candidate_k if candidate_k is not None else DEFAULT_RERANK_POOL
    pool = min(total, max(top_k, pool))
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=pool,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    matches: list[dict] = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        matches.append(
            {
                "text": text,
                "metadata": metadata or {},
                "distance": distance,
                "similarity": 1 - distance,
            }
        )
    return rerank_matches(matches, question, top_k)


# ---------------------------------------------------------------------------
# Query normalization and transparent lexical re-ranking
# ---------------------------------------------------------------------------

_MARATHI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DEVANAGARI = "\u0900-\u097F"
# A dot directly next to a Devanagari letter is Marathi abbreviation
# punctuation ("एफ.आर.पी.", "क्र."), not a decimal point, so it is dropped.
# Numeric decimals such as "10.25" are left untouched.
_DEVANAGARI_DOT = re.compile(rf"(?<=[{_DEVANAGARI}])\.|\.(?=[{_DEVANAGARI}])")
_TOKEN_PATTERN = re.compile(rf"[{_DEVANAGARI}]+|[a-z0-9]+")

# Very common Marathi/English function words that carry no topic signal. They
# are ignored when measuring lexical overlap so that only content words count.
STOPWORDS = frozenset({
    "किती", "काय", "का", "आहे", "आहेत", "साठी", "चा", "ची", "चे", "च्या",
    "या", "तो", "ती", "ते", "मध्ये", "व", "आणि", "किंवा", "पासून", "पर्यंत",
    "झाल्यास", "असल्यास", "मिळते", "द्या", "सांगा", "कोणता", "कोणती",
    "कोणते", "कसा", "कशी", "कसे", "कधी", "कुठे", "नाही", "हा", "ही", "हे",
    "यांचे", "यांच्या", "तसेच", "बाबत", "संदर्भात", "असेल", "होते", "होतो",
    "करा", "मला", "माहिती", "पाहिजे",
    "the", "a", "an", "of", "for", "and", "are", "is", "what", "how", "much",
    "does", "to", "in", "on", "with", "be",
})


def normalize_query(text: str) -> str:
    """Normalize a Marathi question for matching against the documents.

    Marathi digits become ASCII digits, en/em dashes become "-", and dotted
    Marathi acronyms ("एफ.आर.पी.") lose their dots, so the same wording
    matches whether the farmer or the PDF wrote it.
    """
    if not text:
        return ""
    text = text.translate(_MARATHI_DIGITS)
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = _DEVANAGARI_DOT.sub("", text)
    return text.lower()


def query_terms(text: str) -> list[str]:
    """Return the distinctive content words of a question (order preserved)."""
    tokens = _TOKEN_PATTERN.findall(normalize_query(text))
    terms: list[str] = []
    for token in tokens:
        if len(token) >= 2 and token not in STOPWORDS and token not in terms:
            terms.append(token)
    return terms


def lexical_overlap(terms: list[str], text: str) -> float:
    """Fraction of ``terms`` that appear (as substrings) in ``text``.

    Substring matching is intentional: Marathi inflects heavily, so the
    question's "खरेदी" should match the document's "खरेदीसाठी".
    """
    if not terms:
        return 0.0
    normalized = normalize_query(text)
    hits = sum(1 for term in terms if term in normalized)
    return hits / len(terms)


def rerank_matches(
    matches: list[dict],
    question: str,
    top_k: int,
    weight: float = DEFAULT_RERANK_WEIGHT,
) -> list[dict]:
    """Re-order ``matches`` by similarity plus a small lexical-overlap boost.

    The boost is deliberately small and transparent: each match's combined
    score is ``similarity + weight * lexical_overlap(question, text)``. Ties
    keep the original (vector) order because Python's sort is stable.
    """
    terms = query_terms(question)
    for match in matches:
        match["lexical_score"] = lexical_overlap(terms, match["text"])
        match["rerank_score"] = match["similarity"] + weight * match["lexical_score"]
    matches.sort(key=lambda match: match["rerank_score"], reverse=True)
    return matches[:top_k]


def run_search(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    chroma_dir: Path | str = DEFAULT_CHROMA_DIR,
    model_name: str | None = None,
) -> list[dict]:
    """Search an existing collection (loads the model on the way)."""
    model_name = model_name or get_embedding_model()
    client = make_client(chroma_dir)
    collection = get_collection(client, reset=False, embedding_model=model_name)
    if collection.count() == 0:
        return []
    model = SentenceTransformer(model_name)
    return search(collection, model, question, top_k)


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def print_index_summary(summary: dict) -> None:
    """Print a readable summary of an indexing run."""
    print("=" * 70)
    print("KrishiSahayak - embedding + ChromaDB indexing")
    print("=" * 70)
    print(f"Chunks file     : {summary['chunks_file']}")
    print(f"ChromaDB folder : {summary['chroma_dir']}")
    print(f"Collection      : {summary['collection']}")
    print(f"Embedding model : {summary['embedding_model']}")
    print()
    print(f"Chunks loaded   : {summary['chunks_loaded']}")
    print(f"Chunks indexed  : {summary['chunks_indexed']}")
    print(f"Chunks skipped  : {summary['chunks_skipped']}")
    for problem in summary["problems"]:
        print(f"  - {problem}")
    print()
    print(f"Collection now holds {summary['collection_count']} record(s).")
    print("(Re-running is safe: IDs are stable, so no duplicates are created.)")
    print("=" * 70)


def print_search_results(question: str, matches: list[dict]) -> None:
    """Print search results in a readable form."""
    print("=" * 70)
    print(f"Question: {question}")
    print("=" * 70)

    if not matches:
        print("No matches. Have you indexed the chunks yet?")
        print("Run: python index_documents.py")
        return

    for rank, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        page = metadata.get("page", "-")
        preview = " ".join(match["text"].split())
        if len(preview) > 220:
            preview = preview[:220] + "..."
        print(f"\n[{rank}] document={metadata.get('document', 'unknown')} "
              f"page={page} chunk_index={metadata.get('chunk_index', '-')}")
        print(f"    similarity={match['similarity']:.4f}  distance={match['distance']:.4f}")
        print(f"    {preview}")
    print("\n" + "=" * 70)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and either index the chunks or search the collection."""
    parser = argparse.ArgumentParser(
        description="Embed KrishiSahayak chunks and store/search them in ChromaDB."
    )
    parser.add_argument(
        "--chunks-file",
        default=str(DEFAULT_CHUNKS_FILE),
        help="JSONL file produced by ingest.py (default: data/processed/chunks.jsonl)",
    )
    parser.add_argument(
        "--chroma-dir",
        default=str(DEFAULT_CHROMA_DIR),
        help="Folder for the local ChromaDB database (default: chroma_db)",
    )
    parser.add_argument(
        "--model",
        default=get_embedding_model(),
        help=f"Sentence Transformers model (default: {get_embedding_model()})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Chunks embedded per batch (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and rebuild the collection before indexing",
    )
    parser.add_argument(
        "--search",
        default=None,
        help="Search the existing collection with this question instead of indexing",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of results to return when searching (default: {DEFAULT_TOP_K})",
    )
    args = parser.parse_args(argv)

    if args.search is not None:
        try:
            matches = run_search(
                question=args.search,
                top_k=args.top_k,
                chroma_dir=args.chroma_dir,
                model_name=args.model,
            )
        except Exception as error:  # noqa: BLE001 - report a friendly message
            print(f"ERROR: {type(error).__name__}: {error}")
            return 1
        print_search_results(args.search, matches)
        return 0

    try:
        summary = run_indexing(
            chunks_file=args.chunks_file,
            chroma_dir=args.chroma_dir,
            model_name=args.model,
            batch_size=args.batch_size,
            reset=args.reset,
        )
    except Exception as error:  # noqa: BLE001 - report a friendly message
        print(f"ERROR: {type(error).__name__}: {error}")
        return 1

    print_index_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
