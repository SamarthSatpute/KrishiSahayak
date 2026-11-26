# KrishiSahayak frontend prototype

This is a standalone HTML/CSS/JavaScript recreation of the provided dashboard reference. The reference screenshot is **not** used as a background image: each major element is implemented individually, including the sidebar, hero text, locally drawn CSS landscape, feature cards, question form, example questions, and notices.

## Run locally

This frontend is now served by the project's FastAPI backend on the **same
origin**, which is the recommended way to run it (no CORS, real answers and real
citations). From the project root:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000/>. Make sure the documents are indexed and
Ollama is running (see the project README).

You can still open `index.html` directly or serve the folder with
`python -m http.server 5500`, but the page needs the API, so that only works if
the backend is reachable at the same origin.

## Backend integration (live)

The frontend is wired to the FastAPI backend in `backend/api.py`. It uses a
**relative** base (`const API_URL = "/api"` near the top of `js/app.js`), so it
works on any host/port when the backend serves it.

Endpoints used:

| UI action | Endpoint |
| --------- | -------- |
| Load option lists (crops, stages, schemes, categories) | `GET /api/options` |
| Header document counts + Ollama status | `GET /api/health` |
| Ask a general question | `POST /api/ask` |
| Crop advisory | `POST /api/crop-advisory` |
| Scheme eligibility check | `POST /api/eligibility` |

`POST /api/ask` request:

```json
{"question": "गाळप हंगाम २०२४–२५ साठी ऊसाचा एफआरपी दर किती आहे?"}
```

Response shape:

```json
{
  "question": "...",
  "answer": "मराठी उत्तर... [5]",
  "sources": [{"filename": "9.pdf", "page": 1, "chunk_index": 0, "distance": 0.525}],
  "insufficient_evidence": false
}
```

`POST /api/crop-advisory` takes `{"crop", "growth_stage", "problem"}` and
`POST /api/eligibility` takes `{"scheme", "state", "district", "landholding",
"category", "other"}`; both return grounded results with real sources. Errors
(Ollama down → `503`, timeout → `504`, other model error → `502`, validation →
`400`/`422`) are shown as safe Marathi messages.

All displayed text is written with `textContent`, so answer/document text is never
rendered as HTML.

## Structure

- `index.html`: semantic structure and each dashboard element
- `css/style.css`: colors, layout, responsive styling, CSS-drawn landscape
- `js/app.js`: navigation, example-question interactions, optional API request
- No screenshot used as the page background
