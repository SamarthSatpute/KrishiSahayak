# KrishiSahayak — evidence pack

Real artifacts captured from the running project on **27 Nov 2026**. Nothing here
is hand-written sample output: the screenshots come from the live browser UI and
the text/JSON files come from the actual commands and API calls.

## Checklist → evidence

| # | Checklist item | Evidence file |
|---|---|---|
| 1 | KrishiSahayak home page | `01_home_page.png` |
| 2 | Marathi question input and generated response | `02_question_input_and_response.png` |
| 3 | Response displaying source citations | `03_response_with_citations.png` (also `09_api_ask_response.json`) |
| 4 | Document ingestion and indexing output | `04_ingestion_output.txt`, `05_indexing_output.txt` |
| 5 | ChromaDB collection / indexing evidence | `05_chromadb_evidence.txt` (also `05_indexing_output.txt`) |
| 6 | Crop advisory workflow | `06_crop_advisory.png`, `09_api_crop_response.json` |
| 7 | Scheme eligibility workflow | `07_scheme_eligibility.png`, `09_api_eligibility_response.json` |
| 8 | FastAPI Swagger / API documentation | `08_swagger_docs.png` |
| 9 | API response from a successful request | `09_api_health_response.json`, `09_api_options_response.json`, `09_api_ask_response.json`, `09_api_crop_response.json`, `09_api_eligibility_response.json` |
| 10 | Streamlit interface, if demonstrated | **Not applicable — Streamlit was removed.** The app is now the single FastAPI + HTML/CSS/JS frontend. |
| 11 | Successful automated test execution | `11_test_output.txt` (197 tests, `OK`) |
| 12 | Retrieval evaluation output with actual results | `12_retrieval_evaluation.txt` (26 labelled questions) and `../evaluation_report.json` (full UTF-8 report) |

## Live URLs used

- Frontend: <http://127.0.0.1:8000/>
- Swagger: <http://127.0.0.1:8000/api/docs>
- Health: <http://127.0.0.1:8000/api/health>

## Regenerating everything

Start the server first:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.api:app --host 0.0.0.0 --port 8000
```

Then, from the project root:

```powershell
# Text evidence (ingestion, ChromaDB, tests, evaluation)
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
.venv\Scripts\python.exe ingest.py --input-dir data/pdfs --output-dir data/processed *> evidence/04_ingestion_output.txt
.venv\Scripts\python.exe index_documents.py --reset *> evidence/05_indexing_output.txt
.venv\Scripts\python.exe -m unittest discover tests *> evidence/11_test_output.txt
.venv\Scripts\python.exe tests\evaluate_retrieval.py *> evidence/12_retrieval_evaluation.txt
```

Screenshots can be taken directly in the browser at the URLs above, or replayed
with a headless browser script that fills the three forms and waits for the
generated result panels.

## Notes

- The first answer after starting the server can take 1–3 minutes while the
  embedding model and Llama 3.1 8B load; later answers are faster.
- Sources in the answer screenshots are real ChromaDB metadata (`filename`,
  `page`, `chunk_index`) — never text invented by the language model.
- The retrieval evaluation does not call Ollama; it measures retrieval only.
