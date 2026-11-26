# KrishiSahayak — FastAPI backend + standalone HTML/CSS/JS frontend
# Build from the project root:
#   docker build -t krishisahayak:latest .
#
# Run (uses Ollama already running on the host):
#   docker run --rm -p 8000:8000 \
#     --add-host=host.docker.internal:host-gateway \
#     krishisahayak:latest
#
# The image already contains the ingested chunks and the ChromaDB index, so
# ingest.py / index_documents.py do NOT need to be run inside the container.

FROM python:3.12-slim

# Python 3.12 is the recommended version in requirements.txt.
# HF_HOME makes the sentence-transformers cache live in a known directory so a
# non-root user can read it. OLLAMA_HOST uses Docker's host alias; override it
# with -e OLLAMA_HOST=... (e.g. http://ollama:11434 for a containerised Ollama).
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    ANONYMIZED_TELEMETRY=false \
    OLLAMA_HOST=http://host.docker.internal:11434 \
    OLLAMA_MODEL=llama3.1:8b \
    EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first so a code change does not re-install torch every build.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the multilingual embedding model at build time. This keeps the
# app usable offline at run time. Set --build-arg PRELOAD_EMBEDDING_MODEL=0 if
# the build machine has no internet access (the model is then fetched on first
# request instead).
ARG PRELOAD_EMBEDDING_MODEL=1
RUN if [ "$PRELOAD_EMBEDDING_MODEL" = "1" ]; then \
        python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['EMBEDDING_MODEL'])"; \
    fi

# Source, static frontend, ingested data and the built vector index.
# NOTE: .dockerignore deliberately does NOT exclude data/processed or chroma_db.
COPY . .

# Run as a non-root user; ChromaDB needs write access to /app/chroma_db.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app /opt/hf-cache
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).getcode() == 200 else 1)"

CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
