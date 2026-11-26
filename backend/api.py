"""KrishiSahayak FastAPI backend (thin adapter for the HTML/CSS/JS frontend).

This module is the **only** new backend piece. It does not re-implement any of
the project's logic: each endpoint validates its input and then calls the
existing functions that make up the project's RAG pipeline:

  * ``rag.answer_question``         -> ``POST /api/ask``
  * ``features.advise_crop``        -> ``POST /api/crop-advisory``
  * ``features.assess_eligibility`` -> ``POST /api/eligibility``

The static frontend in ``krishisahayak_frontend/`` is served from the same
origin at ``/`` (so no CORS setup is needed), and the JSON API lives under
``/api``. Only the frontend directory is exposed as static files; the project
root, ``chroma_db/``, ``data/pdfs/`` and any ``.env`` stay private.

Run it from the project folder with::

    .venv\\Scripts\\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000

Ollama must be running and the configured model (``llama3.1:8b`` by default)
must be installed before answers can be generated.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from pathlib import Path

import requests
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Make the project root importable no matter where uvicorn is started from, so
# the existing modules are reused exactly as they are (no sys.path guessing at
# call time, no reliance on the current working directory).
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import features  # noqa: E402  (import after sys.path setup on purpose)
import index_documents as idx  # noqa: E402
import rag  # noqa: E402

FRONTEND_DIR = PROJECT_ROOT / "krishisahayak_frontend"
LIBRARY_SUMMARY_PATH = PROJECT_ROOT / "data" / "processed" / "ingest_summary.json"

# Input guards. Questions and free-text fields are capped so a malicious or
# accidental huge payload cannot be forwarded to the language model.
MAX_QUESTION_LENGTH = 1000
MAX_FREE_TEXT_LENGTH = 3000
MAX_TOP_K = 20
OLLAMA_PROBE_TIMEOUT = 3.0

logger = logging.getLogger("krishisahayak.api")

# ---------------------------------------------------------------------------
# Farmer-facing Marathi messages (safe to show; no internal details)
# ---------------------------------------------------------------------------

VALIDATION_MESSAGE = "दिलेली माहिती अयोग्य आहे. कृपया सर्व माहिती बरोबर भरा."
OLLAMA_UNAVAILABLE_MESSAGE = (
    "स्थानिक भाषा मॉडेल (Ollama) पर्यंत पोहोचता आले नाही. कृपया ollama serve ने ते "
    "सुरू करा आणि {model} हे मॉडेल उपलब्ध असल्याची खात्री करा."
)
OLLAMA_TIMEOUT_MESSAGE = (
    "भाषा मॉडेलपर्यंत पोहोचता आले, पण उत्तर देण्यासाठी खूप वेळ लागला (वेळ मर्यादा "
    "संपली). कृपया पुन्हा प्रयत्न करा — पहिल्या वेळी मॉडेल सुरू होण्यास जास्त वेळ "
    "लागतो."
)
OLLAMA_ERROR_MESSAGE = (
    "भाषा मॉडेलने त्रुटी दिली, म्हणून उत्तर दाखवता आले नाही. कृपया थोड्या वेळाने "
    "पुन्हा प्रयत्न करा."
)
RESOURCES_ERROR_MESSAGE = (
    "अनुक्रमित दस्तऐवज लोड करता आले नाहीत. दस्तऐवज अनुक्रमित (index) केले आहेत ना "
    "ते तपासा (python index_documents.py)."
)
UNEXPECTED_ERROR_MESSAGE = (
    "सर्व्हरवर अनपेक्षित त्रुटी आली. कृपया थोड्या वेळाने पुन्हा प्रयत्न करा."
)

# ---------------------------------------------------------------------------
# Lazy, cached resources (embedding model + ChromaDB collection)
# ---------------------------------------------------------------------------

_resources_lock = threading.Lock()
_resources_cache: tuple | None = None


def _get_resources():
    """Load and cache the ChromaDB collection and embedding model once.

    Loading them is expensive, so they are created on the first request instead
    of at import time (the API boots instantly and health checks stay cheap).
    """
    global _resources_cache
    if _resources_cache is None:
        with _resources_lock:
            if _resources_cache is None:
                embedding_model = idx.get_embedding_model()
                client = idx.make_client(idx.DEFAULT_CHROMA_DIR)
                collection = idx.get_collection(
                    client, reset=False, embedding_model=embedding_model
                )
                model = SentenceTransformer(embedding_model)
                _resources_cache = (collection, model)
    return _resources_cache


def _load_resources_or_fail():
    """Return the cached resources or raise a Marathi 500 for the API caller."""
    try:
        return _get_resources()
    except Exception:  # noqa: BLE001 - surfaced to the client as a safe message
        logger.exception("Failed to load the indexed document resources")
        raise HTTPException(status_code=500, detail=RESOURCES_ERROR_MESSAGE)


# ---------------------------------------------------------------------------
# Error translation: existing exceptions -> HTTP status + Marathi message
# ---------------------------------------------------------------------------

def _run_pipeline(func, *args, **kwargs):
    """Call an existing pipeline function and map its errors to HTTP errors.

    Classification follows the project's error contract: an unreachable Ollama
    (503), a slow generation (504) and any other model error (502) are kept
    distinct so the farmer is never told "Ollama is down" when it is merely slow.
    """
    try:
        return func(*args, **kwargs)
    except rag.OllamaUnavailableError as error:
        logger.warning("Ollama unavailable: %s", error)
        raise HTTPException(
            status_code=503,
            detail=OLLAMA_UNAVAILABLE_MESSAGE.format(model=rag.get_ollama_model()),
        ) from error
    except rag.OllamaTimeoutError as error:
        logger.warning("Ollama timeout: %s", error)
        raise HTTPException(status_code=504, detail=OLLAMA_TIMEOUT_MESSAGE) from error
    except rag.OllamaError as error:
        logger.error("Ollama error: %s", error)
        raise HTTPException(status_code=502, detail=OLLAMA_ERROR_MESSAGE) from error
    except ValueError as error:
        # These are the project's own Marathi validation messages.
        raise HTTPException(status_code=400, detail=str(error) or VALIDATION_MESSAGE)


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_LENGTH)
    top_k: int | None = Field(default=None, ge=1, le=MAX_TOP_K)

    @field_validator("question")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class CropAdvisoryRequest(BaseModel):
    crop: str = Field(..., min_length=1, max_length=100)
    growth_stage: str | None = Field(default=None, max_length=100)
    problem: str = Field(..., min_length=1, max_length=MAX_FREE_TEXT_LENGTH)
    top_k: int | None = Field(default=None, ge=1, le=MAX_TOP_K)

    @field_validator("problem")
    @classmethod
    def _strip_problem(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("empty")
        return stripped


class EligibilityRequest(BaseModel):
    scheme: str = Field(..., min_length=1, max_length=200)
    state: str = Field(default="", max_length=200)
    district: str = Field(default="", max_length=200)
    landholding: str = Field(default="", max_length=200)
    category: str = Field(default="", max_length=100)
    other: str = Field(default="", max_length=MAX_FREE_TEXT_LENGTH)
    top_k: int | None = Field(default=None, ge=1, le=MAX_TOP_K)

    @field_validator("scheme")
    @classmethod
    def _strip_scheme(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("empty")
        return stripped


class SourceModel(BaseModel):
    """One real source, mapped from the ChromaDB metadata."""

    filename: str
    page: int | None = None
    chunk_index: int | None = None
    distance: float | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceModel]
    insufficient_evidence: bool


class CriterionModel(BaseModel):
    criterion: str
    explanation: str = ""
    sources: list[SourceModel] = Field(default_factory=list)


class EligibilityResponse(BaseModel):
    scheme: str
    answers: dict[str, str]
    satisfied: list[CriterionModel]
    not_satisfied: list[CriterionModel]
    unverified: list[CriterionModel]
    insufficient_information: bool
    message: str
    retrieved_sources: list[SourceModel]
    fictional_sources: bool
    preliminary: bool


# ---------------------------------------------------------------------------
# Adapters: existing return formats -> API response formats
# ---------------------------------------------------------------------------

def _optional_int(value) -> int | None:
    """Return ``value`` as an int only when it really is a whole number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _map_source(source: dict) -> dict:
    """Map one ``rag.build_sources`` entry to the API source schema.

    The citation metadata (filename, page, chunk index) comes straight from
    ChromaDB - the frontend and the API never invent it. ``page`` is already
    1-based in the indexed metadata.
    """
    filename = source.get("document") or source.get("filename") or "अज्ञात"
    mapped = {
        "filename": str(filename),
        "page": _optional_int(source.get("page")),
        "chunk_index": _optional_int(source.get("chunk_index")),
    }
    distance = source.get("distance")
    if isinstance(distance, (int, float)) and not isinstance(distance, bool):
        mapped["distance"] = float(distance)
    return mapped


def _map_sources(sources) -> list[dict]:
    return [_map_source(source) for source in (sources or [])]


def _map_criteria(items) -> list[dict]:
    """Map the eligibility criterion lists to the API criterion schema."""
    mapped: list[dict] = []
    for item in items or []:
        mapped.append(
            {
                "criterion": str(item.get("criterion", "")),
                "explanation": str(item.get("explanation", "")),
                "sources": _map_sources(item.get("sources")),
            }
        )
    return mapped


def _load_library_summary() -> dict | None:
    """Read the real document/chunk/page counts written by ``ingest.py``.

    Nothing here is hard-coded: if the summary is missing the counts are simply
    reported as ``null`` and the frontend keeps its neutral placeholder.
    """
    try:
        data = json.loads(LIBRARY_SUMMARY_PATH.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 - a missing summary is not fatal
        logger.info("No usable ingest summary: %s", error)
        return None
    if not isinstance(data, dict):
        return None

    documents = data.get("documents") or []
    pages = 0
    for document in documents:
        if not isinstance(document, dict):
            continue
        try:
            pages += int(document.get("pages_total") or 0)
        except (TypeError, ValueError):
            continue

    return {
        "documents": data.get("files_processed"),
        "chunks": data.get("total_chunks"),
        "pages": pages or None,
    }


def _probe_ollama() -> dict:
    """Check whether Ollama is reachable and the configured model is present.

    This is a lightweight ``/api/tags`` call - it never runs a generation, so a
    health check cannot accidentally take minutes. Any failure is reported as
    ``reachable: false`` instead of raising.
    """
    host = rag.get_ollama_host()
    model = rag.get_ollama_model()
    info: dict = {"host": host, "model": model, "reachable": False, "model_present": None}
    try:
        response = requests.get(f"{host}/api/tags", timeout=OLLAMA_PROBE_TIMEOUT)
        response.raise_for_status()
        data = response.json()
    except Exception as error:  # noqa: BLE001 - any failure just means "not reachable"
        logger.info("Ollama probe did not succeed: %s", error)
        return info

    info["reachable"] = True
    names: list[str] = []
    for item in data.get("models") or []:
        if isinstance(item, dict):
            name = item.get("name") or item.get("model")
            if name:
                names.append(str(name))
    info["model_present"] = any(
        name == model or name.startswith(model + ":") for name in names
    )
    return info


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="कृषिसहायक API",
    description="Marathi farmer advisory API (thin adapter over the existing RAG pipeline).",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request, exc):  # noqa: ANN001 - FastAPI signature
    """Return a Marathi validation message instead of Pydantic's English errors."""
    logger.info("Validation error on %s: %s", request.url.path, exc.errors())
    return JSONResponse(status_code=422, content={"detail": VALIDATION_MESSAGE})


@app.exception_handler(Exception)
async def handle_unexpected_error(request, exc):  # noqa: ANN001 - FastAPI signature
    """Return a Marathi message and keep the internal detail in the server log."""
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": UNEXPECTED_ERROR_MESSAGE})


@app.get("/api/health")
def health() -> dict:
    """Report API status, Ollama availability and the indexed-library counts."""
    return {
        "status": "ok",
        "service": "krishisahayak",
        "api": {"available": True},
        "ollama": _probe_ollama(),
        "library": _load_library_summary(),
    }


@app.get("/api/options")
def options() -> dict:
    """Expose the real option lists so the frontend never hard-codes them."""
    return {
        "crops": list(features.CROP_OPTIONS),
        "growth_stages": list(features.GROWTH_STAGES),
        "schemes": list(features.SCHEME_OPTIONS),
        "other_scheme": features.OTHER_SCHEME,
        "farmer_categories": list(features.FARMER_CATEGORIES),
        "crop_example_questions": list(features.CROP_EXAMPLE_QUESTIONS),
        "max_question_length": MAX_QUESTION_LENGTH,
    }


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    """Answer a general Marathi question using the existing RAG pipeline."""
    collection, model = _load_resources_or_fail()
    result = _run_pipeline(
        rag.answer_question,
        request.question,
        request.top_k or rag.DEFAULT_TOP_K,
        collection=collection,
        model=model,
    )
    return {
        "question": result["question"],
        "answer": result["answer"],
        "sources": _map_sources(result.get("sources")),
        "insufficient_evidence": bool(result.get("insufficient_evidence")),
    }


@app.post("/api/crop-advisory")
def crop_advisory(request: CropAdvisoryRequest) -> dict:
    """Answer a crop question using the existing crop-advisory logic."""
    if request.crop not in features.CROP_OPTIONS:
        raise HTTPException(status_code=422, detail="निवडलेले पीक अयोग्य आहे.")
    growth_stage = (request.growth_stage or "").strip()
    if growth_stage and growth_stage not in features.GROWTH_STAGES:
        raise HTTPException(status_code=422, detail="निवडलेली वाढीची अवस्था अयोग्य आहे.")

    collection, model = _load_resources_or_fail()
    result = _run_pipeline(
        features.advise_crop,
        request.crop,
        growth_stage,
        request.problem,
        collection=collection,
        model=model,
        top_k=request.top_k or rag.DEFAULT_TOP_K,
    )
    return {
        "question": result["question"],
        "answer": result["answer"],
        "sources": _map_sources(result.get("sources")),
        "insufficient_evidence": bool(result.get("insufficient_evidence")),
    }


@app.post("/api/eligibility")
def eligibility(request: EligibilityRequest) -> dict:
    """Run the existing scheme-eligibility check and return structured results.

    The buckets preserve the project's satisfied / not_satisfied / unverified
    distinction. No criterion is invented: ``features.assess_eligibility`` drops
    any criterion that is not backed by a real retrieved source.
    """
    scheme = request.scheme.strip()
    if not scheme:
        raise HTTPException(status_code=422, detail="कृपया योजनेचे नाव द्या.")

    answers = features.build_answers(
        state=request.state,
        district=request.district,
        landholding=request.landholding,
        category=request.category,
        other=request.other,
    )

    collection, model = _load_resources_or_fail()
    result = _run_pipeline(
        features.assess_eligibility,
        scheme,
        answers,
        collection=collection,
        model=model,
        top_k=request.top_k or rag.DEFAULT_TOP_K,
    )
    return {
        "scheme": result["scheme"],
        "answers": dict(result.get("answers", {})),
        "satisfied": _map_criteria(result.get("satisfied")),
        "not_satisfied": _map_criteria(result.get("not_satisfied")),
        "unverified": _map_criteria(result.get("unverified")),
        "insufficient_information": bool(result.get("insufficient_information")),
        "message": result.get("message", ""),
        "retrieved_sources": _map_sources(result.get("retrieved_sources")),
        "fictional_sources": bool(result.get("fictional_sources")),
        "preliminary": bool(result.get("preliminary", True)),
    }


# Serve the static frontend from the same origin, mounted LAST so the /api
# routes above always win. Only the frontend folder is exposed; the project
# root, PDFs, ChromaDB store and any .env file are never reachable.
if not FRONTEND_DIR.is_dir():
    raise RuntimeError(
        f"Frontend directory not found at {FRONTEND_DIR}. The HTML/CSS/JS "
        "frontend must be present next to the project root."
    )

app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
