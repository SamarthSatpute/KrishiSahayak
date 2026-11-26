# KrishiSahayak — कृषिसहायक (Marathi Farmer Advisory System)

KrishiSahayak (कृषिसहायक) is a capstone project that helps farmers in Maharashtra
find information about **government schemes (शासकीय योजना), subsidies (अनुदान),
agricultural policies and crop advisories**, in **Marathi**.

The application uses **Retrieval-Augmented Generation (RAG)**: it reads the real
Marathi government PDF documents in `data/pdfs/`, finds the parts most relevant
to a farmer's question, and uses a **locally running language model** to write a
simple Marathi answer *with references to the original source PDF and page*.

> **Current status: complete and Marathi-only.**
> The 15 real Marathi government PDFs in `data/pdfs/` are ingested, embedded
> with a **multilingual** Sentence Transformers model, stored in a local ChromaDB
> collection, and answered through a Marathi Streamlit dashboard with four
> sections: *प्रश्न विचारा* (Ask a question), *पीक सल्ला* (Crop Advisory),
> *योजना पात्रता तपासा* (Scheme Eligibility) and *माहिती व मर्यादा*
> (Information and limitations).
>
> The project also ships a standalone vanilla **HTML/CSS/JavaScript** frontend
> (`krishisahayak_frontend/`) that is served by a small **FastAPI** backend
> (`backend/api.py`) exposing the same pipeline over `/api`. Both interfaces call
> the **same** `rag.py` / `features.py` functions; nothing is re-implemented. See
> section 11.

---

## 1. Project Objective

Build a simple, offline-capable question-answering assistant that gives farmers
trustworthy **Marathi** answers about:

- Government schemes and eligibility (योजना व पात्रता)
- Subsidies and financial assistance (अनुदान)
- Agricultural policies and procedures
- Crop advisories (पीक सल्ला)

Answers must be grounded in the original Marathi documents, must never invent
amounts, eligibility rules, deadlines, FRP (एफ.आर.पी.) or treatments, and must
always show the source PDF and page so a farmer can verify the information.

---

## 2. Features

- Import the folder of real Marathi government PDFs (`data/pdfs/`).
- Extract their text automatically, repairing the legacy-font text layer that
  some of these PDFs use (see section 7).
- Build a searchable multilingual vector index of the document text.
- Ask a question in Marathi and get a grounded Marathi answer.
- Cite the original source document and page for every answer.
- A Marathi Streamlit dashboard with four sections:
  1. Ask a question (प्रश्न विचारा) — grounded answer with citations
  2. Crop Advisory (पीक सल्ला)
  3. Scheme Eligibility Checker (योजना पात्रता तपासणी)
  4. Information and limitations (माहिती व मर्यादा)
- A standalone farmer-facing dashboard (`krishisahayak_frontend/`, plain
  HTML/CSS/JS) served by a small **FastAPI** backend (`backend/api.py`) on the
  same origin, with the same grounded answers, real citations and eligibility
  logic as the Streamlit app.

---

## 3. Technology Stack

| Purpose                 | Technology                                            |
| ----------------------- | ----------------------------------------------------- |
| Programming language    | Python (3.11 – 3.13; 3.12 recommended)                |
| Web interface           | Streamlit                                             |
| PDF text extraction     | PyMuPDF (`pymupdf`)                                   |
| Text embeddings         | Sentence Transformers (multilingual)                  |
| Embedding model         | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Vector storage / search | ChromaDB (local, persistent)                          |
| Local language model    | Llama 3.1 8B via Ollama                               |
| Calling the Ollama API  | Requests                                              |
| JSON API for the frontend | FastAPI + Uvicorn (`backend/api.py`)                |
| Standalone frontend     | Vanilla HTML / CSS / JavaScript (no framework)        |

The Streamlit interface (section 10) and the standalone frontend + FastAPI
backend (section 11) are two thin interfaces over the **same** Python pipeline;
they share `rag.py`, `features.py` and `index_documents.py`.

No LangChain, LangGraph, React, PostgreSQL, cloud service or authentication is
used. FastAPI is used **only** for the small JSON adapter described in section
11. Docker packaging is optional (section 16). This keeps the project small,
offline-capable and easy to understand for a college capstone.

---

## 4. Folder Structure

```
KrishiSahayak/
├── app.py                 # Streamlit web interface (Marathi UI)
├── backend/
│   ├── __init__.py
│   └── api.py             # FastAPI backend for the standalone frontend (/api)
├── krishisahayak_frontend/
│   ├── index.html         # standalone HTML/CSS/JS dashboard
│   ├── css/style.css
│   ├── js/app.js
│   └── README.md
├── .streamlit/
│   └── config.toml        # Streamlit theme (forest green / cream palette)
├── features.py            # Crop Advisory + Scheme Eligibility logic
├── ingest.py              # extraction, Devanagari repair, cleaning, chunking
├── index_documents.py     # multilingual embeddings + ChromaDB indexing/search
├── rag.py                 # RAG pipeline: retrieve + Marathi answer via Ollama
├── check_setup.py         # verifies the environment is ready
├── requirements.txt       # Python dependencies
├── .gitignore             # files that must not be committed
├── .env.example           # example (non-secret) configuration
├── README.md              # this file
├── data/
│   ├── pdfs/              # the 15 real Marathi government PDFs (1.pdf … 15.pdf)
│   ├── sample_docs/       # fictional English samples (kept for early testing)
│   └── processed/         # ingest.py output (chunks.jsonl, ingest_summary.json)
├── chroma_db/             # local vector database (created by index_documents.py)
└── tests/                 # automated tests + test_search.py demo
```

The real collection lives **only** in `data/pdfs/`. The fictional samples in
`data/sample_docs/` are kept separate and are never mixed into the real index.

---

## 5. Prerequisites

1. **Python 3.11, 3.12 or 3.13** (3.12 recommended).
2. **pip** (included with Python).
3. **Ollama** with the model pulled (see section 9).
4. Enough hardware to run a local language model.

### Virtual environment (Windows PowerShell)

```powershell
cd KrishiSahayak
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activation script (*“running scripts is disabled”*),
either run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
once, or skip activation and call `.venv\Scripts\python.exe` directly (this is
the form used throughout this README).

### Virtual environment (Ubuntu / WSL)

```bash
cd KrishiSahayak
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`pip install -r requirements.txt` installs `streamlit`, `fastapi`, `uvicorn`,
`pymupdf`, `chromadb`, `sentence-transformers` (which pulls PyTorch, several
hundred MB) and `requests`. This is a one-time download.

---

## 6. Environment Verification

```bash
.venv\Scripts\python.exe check_setup.py
```

It prints `PASS` / `WARN` / `FAIL` for each item and **never** installs anything
or downloads a model.

---

## 7. Document Ingestion (Marathi)

`ingest.py` reads the PDFs/TXTs in an input folder (default **`data/pdfs`**),
extracts the text page by page, cleans it lightly, splits it into overlapping
chunks (default **1000 characters** with **150 characters** of overlap) and
writes the result to `data/processed/`.

### A note about the legacy Marathi fonts (important)

Some Maharashtra government PDFs are produced with a **legacy (non-Unicode)
Devanagari font** (for example `DVOT-Surekh` / `DVOT-SurekhMR`). Their text
layer is **scrambled**: the vowel sign `ि` and letters such as `व` / `प` are
swapped, and some combining marks are duplicated. For example the correct word
`ठरविणे` is stored as `ठरपिणे`.

The glyphs actually drawn on the page are correct, so `ingest.py` **repairs**
the text by reading each glyph's ID and mapping it back to Unicode through the
embedded font's own `cmap` table (the PDF's `ToUnicode` table is the part that
is wrong). It moves the leading `ि` back after its consonant and collapses
duplicated marks. The repair is best-effort:

- it is only applied when a page contains Devanagari **and** at least three
  glyph/Unicode mismatches, and only when the repaired text keeps at least half
  of the page's content;
- otherwise the normal PyMuPDF extraction is used unchanged (this keeps plain
  ASCII/Helvetica documents byte-identical);
- pages that still look unreliable are reported for **manual review**.

**Known limitation.** Because the subset fonts in these PDFs do not contain
every conjunct/ligature glyph, a few reph/ligature artefacts remain in the
extracted Marathi (for example `निणधय` for `निर्णय` or `विभभाग` for `विभाग`).
The text is fully searchable and the key terms (`कापूस`, `सोयाबीन`, `ऊस`, `योजना`,
`शेतकरी`, `अनुदान`, `महाराष्ट्र`, `शासन`, …) are intact, but the affected pages
are flagged so a human can double-check quoted figures.

**No OCR was performed.** Every page of all 15 PDFs has a real (repairable) text
layer, so no page was detected as scanned/image-only. OCR is optional and *not*
installed; if you later add scanned PDFs, those pages are **detected and
reported** as “pages with no usable text” instead of being silently trusted.

### Run it

```bash
.venv\Scripts\python.exe ingest.py --input-dir data/pdfs --output-dir data/processed
```

Useful options:

```bash
.venv\Scripts\python.exe ingest.py                     # defaults to data/pdfs
.venv\Scripts\python.exe ingest.py --chunk-size 800 --chunk-overlap 120
.venv\Scripts\python.exe ingest.py --help
```

### Actual ingestion result on this machine

```
Files processed : 15
Total chunks    : 154
Skipped (unsupported format): 0
Files with errors: 0
Pages           : 59 (all with extractable, repaired Marathi text)
Pages with no usable text: 0
Documents flagged for manual review (legacy fonts): 6.pdf, 13.pdf
```

Every original filename (`1.pdf` … `15.pdf`) and 1-based page number is
preserved in each chunk's metadata.

### Output files

| File | Contents |
| ---- | -------- |
| `chunks.jsonl` | one JSON object per line — one line per chunk |
| `ingest_summary.json` | per-document counts, pages, legacy fonts, pages needing review, errors |

Each line in `chunks.jsonl` looks like this:

```json
{"document": "4.pdf", "page": 1, "chunk_index": 0, "char_count": 998, "text": "कापूस, सोयाबीन व इतर तेलबिया ..."}
```

- `document` — original source file name
- `page` — 1-based PDF page number, or `null` for TXT files
- `chunk_index` — 0-based position of the chunk within that document
- `char_count` — length of the chunk text
- `text` — the chunk itself

### Robustness

The batch never stops because of one bad file: empty files are reported as “no
extractable text”, unsupported formats (for example `.docx`) are listed as
skipped, a corrupt PDF is recorded as an error while other files are still
processed, and hidden files such as `.gitkeep` are ignored.

---

## 8. Embeddings and ChromaDB Indexing

`index_documents.py` reads `data/processed/chunks.jsonl` and makes the chunks
**searchable by meaning**. Each chunk is embedded with the multilingual model
`paraphrase-multilingual-MiniLM-L12-v2` and stored in a local ChromaDB
collection `krishisahayak_documents` inside `chroma_db/`.

**Key points**

1. The model is **multilingual** so it understands Marathi text (the previous
   English `all-MiniLM-L6-v2` model is no longer used).
2. The **same** model must be used for indexing and searching. The model name is
   stored in the collection metadata; if you ask for a different model against a
   non-empty collection, indexing **stops with a clear error** instead of mixing
   vectors from two models (which would make search meaningless).
3. Every chunk gets a **stable ID** derived from its document, page and chunk
   index, so re-running never creates duplicates.
4. `--reset` deletes and recreates **only** the `krishisahayak_documents`
   collection.

### Step 1 — Build / rebuild the index

```bash
.venv\Scripts\python.exe index_documents.py --reset
```

`--reset` is required the first time you switch to the multilingual model, or
whenever you re-run `ingest.py` with changed documents. The first run downloads
the multilingual model (about 470 MB) and caches it; it downloads at **index
time only**, never when a farmer opens the app.

### Step 2 — Search the collection

```bash
.venv\Scripts\python.exe index_documents.py --search "ऊसाची एफ.आर.पी. किती आहे?" --top-k 5
```

Each result shows:

- `document` — source file name,
- `page` — PDF page number (omitted for TXT files),
- `chunk_index` — position of the chunk in its document,
- `similarity` — higher is closer (roughly `1 - distance`),
- `distance` — the cosine distance reported by ChromaDB (lower is closer),
- `lexical_score` — fraction of the question's content words found in the chunk,
- `rerank_score` — `similarity + 0.3 × lexical_score`, the value used to order
  the results.

### Marathi query normalization and transparent re-ranking

Farmers type Marathi digits (`२०२४`, `१०.२५`, `०.१`) while the PDFs use ASCII
digits (`2024-2025`, `10.25`, `0.1`), and abbreviations such as `एफ.आर.पी.`
appear with or without dots. Before searching, `index_documents.py` normalizes
the **question** (Marathi digits → ASCII, en/em dashes → `-`, dotted Marathi
acronyms merged) and then re-orders a wider candidate pool (60 chunks) by
`similarity + 0.3 × lexical_overlap`, where `lexical_overlap` is the fraction of
the question's content words that occur in the chunk. This is a small,
transparent, offline step: it adds **no** new dependency, **no** new model and
changes **no** stored embeddings, and it lifts distinctive terms such as
`तोडणी यंत्र` or `एफआरपी` that the embedding model alone under-weights.

### Configuration

The embedding model is read from the `EMBEDDING_MODEL` environment variable
(see `.env.example`) and defaults to the multilingual model above. You can also
pass `--model` for a single run. If you change the model after indexing, rebuild
the collection with `--reset`.

---

## 9. RAG Question Answering (Marathi)

`rag.py` implements the RAG pipeline:

1. It embeds your Marathi question with the **same** model used for indexing.
2. It retrieves the most relevant chunks from the ChromaDB collection.
3. It sends the question **and that context** to a local Llama model through the
   Ollama HTTP API.
4. It returns a Marathi answer grounded in the context, together with the
   **real** source metadata from ChromaDB.

### Prerequisites

```bash
ollama serve              # start the local server (if not already running)
ollama pull llama3.1:8b   # download the model once (about 4.7 GB) - do this yourself
```

The project never downloads models automatically.

### Ask a question

```bash
.venv\Scripts\python.exe rag.py --question "ऊसाच्या एफ.आर.पी.बद्दल या शासन निर्णयात काय सांगितले आहे?" --top-k 3
```

### How answers are grounded

The Marathi system prompt instructs the model to:

- answer **only** using the retrieved context, in simple Marathi,
- never invent scheme names, eligibility conditions, amounts, dates, deadlines,
  FRP rates or treatments,
- say clearly (in Marathi) when the documents do not contain enough information,
- cite the sources it used with their bracketed numbers,
- not claim that a farmer is approved, eligible or entitled,
- **not present an old government order (शासन निर्णय / GR) as currently in
  force** — it says “according to this order” and advises checking the current
  status with the official office.

Citations are **not** taken from the model. `rag.py` keeps the source metadata
returned by ChromaDB independently, so a citation always points to a real
retrieved chunk (original PDF name + page). If retrieval finds **no** evidence,
`rag.py` does not ask the model to answer from its own knowledge — it returns a
clear Marathi insufficient-evidence response instead.

### The response structure (unchanged interface)

```python
{
    "question": "...",
    "answer": "...",
    "sources": [
        {"document": "4.pdf", "page": 1, "chunk_index": 0, "distance": 0.5249}
    ],
    "insufficient_evidence": False,
}
```

`answer_question(...)` keeps the same signature and return shape, so existing
callers continue to work. Embedding vectors are never included in the response.

### Configuration

- `OLLAMA_HOST` = `http://localhost:11434`
- `OLLAMA_MODEL` = `llama3.1:8b`
- `EMBEDDING_MODEL` = `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

You can override the chat model for one run with `--model llama3.2:3b`.

---

## 10. Streamlit Web Interface (Marathi)

`app.py` is the farmer-facing Marathi web page. It calls the existing RAG
pipeline in `rag.py`; the Crop Advisory and Scheme Eligibility logic lives in
`features.py`, which also reuses `rag.py`. **All user-facing text is in
Marathi.**

### Start the app

From the project folder:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501). Stop the
server with `Ctrl+C`.

### Required setup before starting

1. The virtual environment and dependencies are installed (section 5).
2. The documents are ingested: `ingest.py --input-dir data/pdfs`.
3. The documents are indexed: `index_documents.py --reset`.
4. Ollama is running and the model is available.

If Ollama is not running, the page still opens but shows a clear Marathi error
when you ask a question.

### Dashboard layout

Each run opens with a forest-green **hero banner** showing the brand title
**कृषिसहायक** with the subtitle *महाराष्ट्रातील शेतकऱ्यांसाठी स्मार्ट सल्लागार*
and a short "what it does" line, followed by the fictional-samples notice and a
compact **dashboard grid** of facts read from the real ingestion summary
(number of indexed documents, chunks, available crops). The left **sidebar**
holds the settings (how many source chunks to retrieve and the active language
model) and a small **document-library overview** whose counts come from
`data/processed/ingest_summary.json` (they are never hard-coded).

The four sections are shown as tabs so the page stays uncluttered:

#### प्रश्न विचारा — Ask a question (सामान्य सहाय्यक)

- **उदाहरण प्रश्न** — three example Marathi question buttons; clicking one asks
  it immediately.
- **तुमचा प्रश्न** — a question box and the **विचारा** button.
- Answers appear in a chat-style layout (your question, then the answer) and
  earlier answers stay on screen for the rest of the session.
- **स्रोत दस्तऐवज** — each cited source listed as `4.pdf — तुकडा 3, पृष्ठ 1`,
  with the chunk index and distance kept in a **तपशील** expander.
- If nothing relevant is retrieved, the calm Marathi *insufficient evidence*
  message is shown instead of a guess.

#### पीक सल्ला — Crop Advisory

- **पीक** — कापूस, सोयाबीन, ऊस or कांदा.
- **वाढीची अवस्था** — पेरणीपूर्वी, पेरणी, वाढीचा काळ, फुलोरा / प्रजनन अवस्था,
  कापणी, or माहीत नाही.
- **तुमचा प्रश्न किंवा समस्या** — a free-text description (blank is rejected).
- **सल्ला विचारा** — builds a focused Marathi question that includes the crop
  and growth stage, then calls the RAG pipeline.
- **उदाहरण प्रश्न** — four demonstration questions (their answers are generated
  from the indexed documents, not pre-written).

If retrieval finds nothing relevant, the app shows the Marathi *insufficient
evidence* message instead of inventing pesticide dosages, fertiliser quantities,
irrigation schedules or disease diagnoses.

#### योजना पात्रता तपासा — Scheme Eligibility

A short questionnaire (योजना, राज्य, जिल्हा, जमीन धारण, शेतकरी वर्ग and an
optional note) whose answers are compared **criterion by criterion** with the
scheme's indexed documents. It does **not** ask for Aadhaar numbers, bank
account numbers or OTPs.

Results are shown in three Marathi categories, each with a short explanation and
the supporting source chunks:

- **बहुधा पूर्ण होणाऱ्या अटी** (apparently satisfied)
- **बहुधा पूर्ण न होणाऱ्या अटी** (apparently not satisfied)
- **तपासता न आलेल्या अटी** (could not be verified)

Safety rules built into this feature:

- Eligibility rules must come from the indexed documents. Criteria not backed by
  a real retrieved source are **dropped**, so an invented rule can never be
  presented.
- Unknown answers (blank, “माहीत नाही”) are never treated as satisfied; those
  criteria become *तपासता न आलेल्या अटी*.
- If no relevant documents are found, or the documents contain no eligibility
  criteria, the app reports a Marathi **“पुरेशी माहिती नाही …”** warning and asks
  you to add the official documents.
- The result is only a **preliminary information check** (प्राथमिक). It never
  labels a farmer “officially eligible”, “approved” or “guaranteed” to receive
  benefits.

#### माहिती व मर्यादा — Information and limitations

A short, plain-Marathi page built from **information cards** that explains how
the app works, that answers come only from the indexed documents, that citations
must be checked before financial or agricultural decisions, that some
resolutions are historical, that missing evidence means *unknown* (not eligible
and not ineligible), and that current scheme details must be confirmed with the
official department.

### Theme and styling

The palette (forest-green primary, warm cream background, white cards, amber
notices) is set with the standard Streamlit theme options in
`.streamlit/config.toml`. A small style block in `app.py` adds the brand
subtitle, cards and status badges. No remote font service is used: the app asks
for Devanagari-friendly system fonts (`Nirmala UI`, `Mangal`, `Noto Sans
Devanagari`) with a normal `sans-serif` fallback, so it works offline.

---

## 11. Standalone Frontend + FastAPI Backend

The project also ships a standalone farmer-facing dashboard
(`krishisahayak_frontend/`, plain **HTML/CSS/JS**) served by a small **FastAPI**
backend (`backend/api.py`) on the same origin. Both interfaces call the **same**
`rag.py` / `features.py` functions; no pipeline logic is re-implemented.

### Start the API (and the frontend)

From the project folder:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000/>. Interactive API docs are at
<http://127.0.0.1:8000/api/docs>. Stop the server with `Ctrl+C`.

Prerequisites are the same as the Streamlit app: documents ingested, index built
(section 8) and Ollama running with the model pulled (section 9). If Ollama is
not running the page still opens; `/api/health` reports `"reachable": false` and
a question returns a clear Marathi error. The first answer after starting may
take up to ~3 minutes because the embedding model and the language model are
both loaded on first use (a ceiling, not the normal time).

### Endpoints

| Method | Path | Purpose |
| ------ | ---- | ------- |
| `GET`  | `/api/health` | API status, Ollama availability, indexed-library counts |
| `GET`  | `/api/options` | real crop / stage / scheme / category option lists |
| `POST` | `/api/ask` | `rag.answer_question` (general question) |
| `POST` | `/api/crop-advisory` | `features.advise_crop` (crop + stage + problem) |
| `POST` | `/api/eligibility` | `features.assess_eligibility` (structured buckets) |

The static frontend is mounted at `/` and the API lives under `/api`, so both are
served from the **same origin** (no CORS). Only `krishisahayak_frontend/` is
exposed as static files; the project root, `chroma_db/`, `data/pdfs/` and any
`.env` file are never reachable (verified: `GET /rag.py` → `404`).

Design rules:

- **No duplicated logic.** Each endpoint validates input and then calls the
  existing `rag.py` / `features.py` functions.
- **Real citations only.** ChromaDB metadata is mapped from `document` → the
  frontend's `filename`; page and chunk index pass through unchanged (pages are
  1-based). Nothing is invented.
- **Honest errors.** Unreachable Ollama → `503`, slow generation → `504`, other
  model error → `502`, the project's own validation messages → `400`. All are
  safe **Marathi** messages; internal details stay in the server log.
- **No hard-coding in the frontend.** Option lists come from `/api/options`; the
  header's document counts come from `/api/health`. Server/user text is written
  with `textContent` only, so model or document text cannot execute in the page.

### Request / response examples

`POST /api/ask` — request `{"question": "...", "top_k": 5}`:

```json
{
  "question": "गाळप हंगाम २०२४–२५ साठी ऊसाचा एफआरपी दर किती आहे?",
  "answer": "… 315.10 … [5] …",
  "sources": [{"filename": "9.pdf", "page": 1, "chunk_index": 0, "distance": 0.525}],
  "insufficient_evidence": false
}
```

`POST /api/crop-advisory` — `{"crop": "कापूस", "growth_stage": "वाढीचा काळ",
"problem": "…"}`; returns the same shape as `/api/ask` (its `question` is the
focused crop question built by `features.build_crop_advisory_question`).

`POST /api/eligibility` — `{"scheme": "...", "state": "...", "district": "...",
"landholding": "...", "category": "...", "other": "..."}`:

```json
{
  "scheme": "…",
  "answers": {"State": "महाराष्ट्र"},
  "satisfied": [{"criterion": "…", "explanation": "…", "sources": [{"filename": "4.pdf", "page": 2}]}],
  "not_satisfied": [],
  "unverified": [{"criterion": "…", "explanation": "…", "sources": [{"filename": "4.pdf", "page": 2}]}],
  "insufficient_information": false,
  "message": "",
  "retrieved_sources": [{"filename": "4.pdf", "page": 2}],
  "fictional_sources": false,
  "preliminary": true
}
```

`GET /api/health` → `{"status": "ok", "api": {"available": true}, "ollama":
{"reachable": true, "model": "llama3.1:8b", "model_present": true}, "library":
{"documents": 15, "chunks": 154, "pages": 59}}`.

### Frontend wiring notes

`krishisahayak_frontend/js/app.js` uses a relative base (`const API_URL = "/api"`)
so it works on any host/port when the backend serves it. The eligibility form was
changed from the earlier crop/area/e-Pik survey mock-up to the inputs the backend
actually supports (योजना, राज्य, जिल्हा, जमीन धारण, शेतकरी वर्ग, इतर तपशील). A crop
advisory panel was added (crop, growth stage, problem), matching the existing
design. The three result buckets keep the project's distinction between
**बहुधा पूर्ण** / **बहुधा पूर्ण नाही** / **तपासता आले नाही** and always show the
"प्राथमिक तपासणी, अधिकृत पात्रता निश्चिती नाही" disclaimer.

> Note: `krishisahayak_frontend/css/style.css` keeps the original design and its
> one remote Google Fonts `@import` for *Noto Sans Devanagari*. It has local
> Devanagari fallbacks (`Nirmala UI`, `Mangal`, system fonts), so it renders
> offline; remove that one `@import` line if a fully offline asset policy is
> required.

---

## 12. Running the Tests

Run the automated suite from the project root:

```bash
.venv\Scripts\python.exe -m unittest discover tests
```

The suite covers:

- ingestion, Devanagari repair and empty-page detection (`test_ingest.py`),
- indexing helpers and the embedding-model guard (`test_index_documents.py`),
- the RAG pipeline and Marathi prompts (`test_rag.py`),
- Crop Advisory and Scheme Eligibility logic (`test_features.py`),
- the UI helpers plus the rendered Marathi page (`test_app.py`),
- Marathi-specific unit, configuration and real-PDF integration tests
  (`test_marathi.py`),
- the query-normalization and re-ranking helpers (`test_retrieval_rerank.py`),
- real-collection retrieval regressions for the sugarcane FRP and
  harvester-subsidy questions, plus the insufficient-evidence behaviour
  (`test_retrieval_regression.py`),
- the FastAPI backend — validation, Marathi error mapping, citation mapping,
  eligibility buckets and static-asset serving, all with mocked RAG
  (`test_api.py`).

All RAG/Ollama calls are mocked and the render test does not call the model, so
the whole suite runs **without** a language model. The real-PDF and real-index
integration tests are skipped automatically when `data/pdfs/` or `chroma_db/`
is absent.

You can also watch the vector search on its own (no LLM needed):

```bash
.venv\Scripts\python.exe tests\test_search.py
```

### Retrieval evaluation (no LLM needed)

`tests/evaluation_questions.json` is a labelled set of Marathi questions across
cotton/soybean assistance, the special action plan, onion, sugarcane FRP,
harvester subsidy, procurement/price, historical GRs, and unsupported questions.
`tests/evaluate_retrieval.py` runs retrieval for every question and reports the
top-k sources, whether an expected source was retrieved, whether expected pages
matched, and which labels still need manual review:

```bash
.venv\Scripts\python.exe tests\evaluate_retrieval.py
```

It prints an ASCII table and writes a UTF-8 JSON report (`evaluation_report.json`),
and it never calls Ollama. Page labels are filled in only where they were
verified against the source PDFs; entries with `needs_manual_review: true` are
uncertain and must be confirmed by a human.

---

## 13. Known Limitations and Manual Review

- **Ligature/reph artefacts.** A small number of extracted words contain
  reph/ligature artefacts because the PDF subset fonts lack some conjunct
  glyphs. The text is searchable and key terms are correct, but `6.pdf` and
  `13.pdf` (legacy `DVOT-Surekh` fonts) are flagged for manual review.
- **`ingest_summary.json`** lists `documents_needing_review`; check it after any
  re-ingestion.
- **No OCR.** Only pages that actually lack usable text are reported; none were
  found in the current 15 PDFs.
- **Preliminary eligibility.** The eligibility comparison is an information aid,
  not an official determination.
- **Historical GRs.** Some documents are older government orders; the assistant
  is instructed not to present them as currently active, but always confirm
  today’s status with the official office.
- **Retrieval evaluation misses.** On the labelled evaluation set each retrieval
  finds a correct source in the top 5 for most questions, but a few stay hard:
  a question that spells a date with a Marathi month name (for example
  `२७ नोव्हेंबर २०२४`) does not match the PDFs' `27 /11/2024` form, and a question
  asking for one exact figure (for example the total fund released) can return a
  related document instead of the one carrying that figure.

---

## 14. Command Summary

```powershell
# 1. Environment
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe check_setup.py

# 2. Ingest the real Marathi PDFs
.venv\Scripts\python.exe ingest.py --input-dir data/pdfs --output-dir data/processed

# 3. Build the multilingual index (rebuild whenever documents change)
.venv\Scripts\python.exe index_documents.py --reset

# 4. Ask from the command line (optional)
.venv\Scripts\python.exe rag.py --question "योजनेची पात्रता काय आहे?" --top-k 3

# 5. Start the Marathi web app (Streamlit)
.venv\Scripts\python.exe -m streamlit run app.py

# 6. Start the FastAPI backend + standalone frontend (same pipeline)
.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000

# 7. Tests
.venv\Scripts\python.exe -m unittest discover tests

# 8. Retrieval evaluation (no LLM needed)
.venv\Scripts\python.exe tests\evaluate_retrieval.py
```

---

## 15. Roadmap

**Done**

- **Phase 1:** environment setup and verification.
- **Phase 2:** ingestion — `ingest.py` extracts, repairs, cleans and chunks PDF/TXT.
- **Phase 3:** embeddings and indexing — multilingual Sentence Transformers + ChromaDB.
- **Phase 4:** RAG pipeline — grounded Marathi answers via Ollama Llama 3.1 8B.
- **Phase 5:** Marathi Streamlit interface.
- **Extra features:** Marathi Crop Advisory and Scheme Eligibility Checker, both
  reusing the same RAG pipeline through `features.py`.
- **Marathi migration:** multilingual embeddings, Marathi prompts/UI, Devanagari
  text repair, and updated tests.
- **Retrieval quality:** Marathi digit/acronym query normalization, a transparent
  lexical re-ranking step, retrieval regression tests and a labelled retrieval
  evaluation set.
- **Phase 6 — Web frontend + API:** a standalone HTML/CSS/JS dashboard
  (`krishisahayak_frontend/`) served by a thin FastAPI backend
  (`backend/api.py`) over the same pipeline, with mocked-backend tests
  (`test_api.py`) and a real integration check against Ollama.

**Future improvements (optional)**

- Add a conversation history / multi-turn chat.
- Add optional Marathi OCR for scanned PDFs.
- Add more Indian languages.

---

## 16. Docker

The project can also run as containers. The image contains the Python 3.12
environment, the pre-built multilingual embedding cache, the ingested chunks,
the ChromaDB index and the static frontend — so `ingest.py` and
`index_documents.py` do **not** need to be run inside a container.

### Quick start

From the project folder:

```powershell
docker compose up -d --build
```

| Service | URL | Contents |
|---|---|---|
| `app` | http://localhost:8000/ | FastAPI backend + standalone frontend (`/api/docs` for API docs) |
| `streamlit` | http://localhost:8501/ | Streamlit fallback dashboard |

Check readiness with `docker compose ps` (both should be **healthy** / running)
or `curl http://localhost:8000/api/health`.

Stop with `docker compose down`.

### Ollama (choose one)

By default the containers call **Ollama already running on your laptop** at
`http://host.docker.internal:11434`. Make sure `ollama serve` is running and
`llama3.1:8b` is pulled. `docker-compose.yml` already adds
`host.docker.internal:host-gateway` for Linux.

To run Ollama itself in Docker instead (downloads ~4.7 GB once):

```powershell
docker compose --profile ollama up -d --build
docker compose --profile ollama exec ollama ollama pull llama3.1:8b
$env:OLLAMA_HOST = "http://ollama:11434"
docker compose --profile ollama up -d
```

### Build and run without Compose

```powershell
docker build -t krishisahayak:latest .
docker run --rm -p 8000:8000 --add-host=host.docker.internal:host-gateway krishisahayak:latest
```

If the build machine has no internet access for the embedding model, use
`docker build --build-arg PRELOAD_EMBEDDING_MODEL=0 -t krishisahayak:latest .`
(the model is then downloaded on the first request instead).

### Notes

- The first image build is large (~2–3 GB) because PyTorch is a dependency of
  `sentence-transformers`; later builds are fast thanks to layer caching.
- The first question in a fresh container can take 1–3 minutes while Llama 3.1
  8B loads on the Ollama side.
- `chroma_db/` and `data/processed/` are bind-mounted in Compose, so any
  re-indexing on the host is visible to the containers immediately.
- The Streamlit container uses the same image with a different `command`, so
  both interfaces share exactly the same code and data.
