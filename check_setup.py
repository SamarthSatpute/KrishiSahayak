#!/usr/bin/env python3
"""KrishiSahayak environment verification (Day 1).

This script checks that the local machine can run the project. It reports a
clear PASS / WARN / FAIL status for each check.

It is completely safe to run:
  * it NEVER installs packages,
  * it NEVER downloads models,
  * it NEVER changes system settings.

It only looks at what is already available and tells you what to do next.

Usage:

    python check_setup.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# The project needs Python 3.11 or newer (3.12 is recommended).
MINIMUM_PYTHON = (3, 11)

# Each entry: (display name, possible import names, pip package name).
# PyMuPDF can be imported as "pymupdf" (recommended) or the older "fitz".
REQUIRED_PACKAGES = (
    ("FastAPI", ("fastapi",), "fastapi"),
    ("Uvicorn", ("uvicorn",), "uvicorn"),
    ("PyMuPDF", ("pymupdf", "fitz"), "pymupdf"),
    ("ChromaDB", ("chromadb",), "chromadb"),
    ("Sentence Transformers", ("sentence_transformers",), "sentence-transformers"),
    ("Requests", ("requests",), "requests"),
)

# Ollama is only needed in later phases, so a missing Ollama is a warning.
OLLAMA_API_URL = "http://localhost:11434/api/tags"
OLLAMA_TIMEOUT_SECONDS = 3

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def report(status: str, message: str, detail: str = "") -> None:
    """Print a single formatted check result line."""
    line = f"[{status}] {message}"
    if detail:
        line += f"  ->  {detail}"
    print(line)


def module_available(import_names: tuple[str, ...]) -> bool:
    """Return True if any of the given module names can be found.

    Uses importlib.util.find_spec so that heavy packages (such as PyTorch,
    pulled in by Sentence Transformers) are NOT imported, keeping this script
    fast and side-effect free.
    """
    for name in import_names:
        try:
            if importlib.util.find_spec(name) is not None:
                return True
        except (ImportError, ValueError):
            # A missing parent package or a broken module path.
            continue
    return False


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_python_version() -> bool:
    """Check the running Python version."""
    version = sys.version_info
    version_text = f"{version.major}.{version.minor}.{version.micro}"
    if version[:2] >= MINIMUM_PYTHON:
        report(PASS, f"Python version {version_text}", "supported")
        return True
    required = f"{MINIMUM_PYTHON[0]}.{MINIMUM_PYTHON[1]}"
    report(
        FAIL,
        f"Python version {version_text}",
        f"Python {required} or newer is required",
    )
    return False


def check_python_packages() -> bool:
    """Check that every required package is importable."""
    all_present = True
    for display_name, import_names, pip_name in REQUIRED_PACKAGES:
        if module_available(import_names):
            report(PASS, f"Python package '{display_name}' is importable")
        else:
            all_present = False
            report(
                FAIL,
                f"Python package '{display_name}' is NOT importable",
                f"install it with: pip install {pip_name}",
            )
    return all_present


def check_ollama_executable() -> bool:
    """Check whether the Ollama command-line tool is on the PATH."""
    path = shutil.which("ollama")
    if path:
        report(PASS, "Ollama executable found", path)
        return True
    report(
        WARN,
        "Ollama executable NOT found",
        "install Ollama from https://ollama.com/download and make sure it is on your PATH",
    )
    return False


def check_ollama_api() -> bool:
    """Check whether the local Ollama HTTP API responds."""
    try:
        import requests
    except ImportError:
        report(
            WARN,
            "Ollama HTTP API check skipped",
            "the 'requests' package is not installed",
        )
        return False

    try:
        response = requests.get(OLLAMA_API_URL, timeout=OLLAMA_TIMEOUT_SECONDS)
    except requests.RequestException:
        report(
            WARN,
            "Ollama HTTP API is not reachable",
            "start Ollama (run: ollama serve) and make sure it is running",
        )
        return False

    if response.status_code != 200:
        report(
            WARN,
            "Ollama HTTP API returned an unexpected response",
            f"HTTP status {response.status_code}",
        )
        return False

    model_count = 0
    try:
        payload = json.loads(response.text)
        models = payload.get("models", [])
        if isinstance(models, list):
            model_count = len(models)
    except (ValueError, AttributeError):
        # The API responded but the body was not the expected JSON.
        pass

    report(
        PASS,
        "Ollama HTTP API responded",
        f"{model_count} model(s) installed (run 'ollama list' to see them)",
    )
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    """Run all checks. Return 0 if nothing FAILed, otherwise 1."""
    print("=" * 70)
    print("KrishiSahayak - environment verification")
    print("=" * 70)

    print("\nPython:")
    python_ok = check_python_version()

    print("\nRequired Python packages:")
    packages_ok = check_python_packages()

    print("\nOllama (needed in later phases):")
    check_ollama_executable()
    check_ollama_api()

    print("\n" + "=" * 70)
    if python_ok and packages_ok:
        print("Result: REQUIRED SETUP OK - the Python environment is ready.")
        print("Note: Ollama is only needed for the later phases. Warnings above")
        print("      about Ollama can be ignored for Day 1.")
        return 0

    print("Result: SETUP INCOMPLETE - please fix the FAIL items above.")
    if not python_ok:
        print("  * Use Python 3.11 or newer (3.12 recommended).")
    if not packages_ok:
        print("  * Activate your virtual environment, then run:")
        print("        pip install -r requirements.txt")
    print("  * Then run this script again: python check_setup.py")
    print("=" * 70)
    return 1


if __name__ == "__main__":
    sys.exit(main())
