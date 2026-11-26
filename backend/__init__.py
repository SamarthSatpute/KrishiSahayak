"""KrishiSahayak web backend package.

This package contains the thin FastAPI layer that exposes the existing Python
logic (``rag.py``, ``features.py``, ``index_documents.py``) to the static
HTML/CSS/JavaScript frontend in ``krishisahayak_frontend/``.

It deliberately contains no retrieval, prompting, eligibility or embedding
logic of its own: every endpoint only adapts request/response shapes and calls
the functions that already exist in the project.

Entrypoint: ``backend.api:app`` (run with uvicorn).
"""
