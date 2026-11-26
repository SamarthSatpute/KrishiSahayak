"""Tests for the thin FastAPI backend in ``backend/api.py``.

These are **mocked unit tests**: the RAG / crop / eligibility functions are
replaced with fakes, and the embedding model and ChromaDB collection are never
loaded (``_get_resources`` is patched). No Ollama server and no real
integration is required. A separate, clearly-labelled real integration check is
documented in the project README and was run manually.

Run them with:

    python -m unittest discover tests
"""

import json
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import backend.api as api
import features
import rag

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ApiTestBase(unittest.TestCase):
    """Shared setup: a TestClient with resource loading stubbed out."""

    def setUp(self) -> None:
        self.client = TestClient(api.app)
        # Never load the real embedding model / ChromaDB collection in tests.
        patcher = mock.patch.object(api, "_get_resources", return_value=(object(), object()))
        self.get_resources = patcher.start()
        self.addCleanup(patcher.stop)


class HealthTests(ApiTestBase):
    def test_health_reports_api_and_ollama(self) -> None:
        probe = {"host": "http://localhost:11434", "model": "llama3.1:8b",
                 "reachable": True, "model_present": True}
        with mock.patch.object(api, "_probe_ollama", return_value=probe):
            response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["api"]["available"])
        self.assertTrue(body["ollama"]["reachable"])
        self.assertTrue(body["ollama"]["model_present"])
        self.assertIn("library", body)

    def test_health_reports_ollama_down_without_failing(self) -> None:
        with mock.patch.object(
            api, "_probe_ollama",
            return_value={"host": "h", "model": "m", "reachable": False, "model_present": None},
        ):
            response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["ollama"]["reachable"])

    def test_library_counts_come_from_ingest_summary(self) -> None:
        summary_path = PROJECT_ROOT / "data" / "processed" / "ingest_summary.json"
        self.assertTrue(summary_path.is_file(), "ingest_summary.json must exist for this test")
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_pages = sum(int(d.get("pages_total") or 0) for d in raw["documents"])

        library = api._load_library_summary()

        self.assertEqual(library["documents"], raw["files_processed"])
        self.assertEqual(library["chunks"], raw["total_chunks"])
        self.assertEqual(library["pages"], expected_pages)

    def test_probe_ollama_detects_model(self) -> None:
        fake = mock.Mock()
        fake.raise_for_status.return_value = None
        fake.json.return_value = {"models": [{"name": "llama3.1:8b"}, {"name": "mistral:7b"}]}
        with mock.patch.object(api.requests, "get", return_value=fake):
            info = api._probe_ollama()

        self.assertTrue(info["reachable"])
        self.assertTrue(info["model_present"])

    def test_probe_ollama_handles_connection_error(self) -> None:
        with mock.patch.object(api.requests, "get", side_effect=OSError("refused")):
            info = api._probe_ollama()

        self.assertFalse(info["reachable"])
        self.assertIsNone(info["model_present"])


class OptionsTests(ApiTestBase):
    def test_options_expose_real_config_lists(self) -> None:
        response = self.client.get("/api/options")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["crops"], list(features.CROP_OPTIONS))
        self.assertEqual(body["growth_stages"], list(features.GROWTH_STAGES))
        self.assertEqual(body["schemes"], list(features.SCHEME_OPTIONS))
        self.assertEqual(body["other_scheme"], features.OTHER_SCHEME)
        self.assertEqual(body["farmer_categories"], list(features.FARMER_CATEGORIES))
        self.assertIsInstance(body["max_question_length"], int)


class ValidationTests(ApiTestBase):
    def test_empty_body_is_rejected_with_marathi_message(self) -> None:
        response = self.client.post("/api/ask", json={})

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], api.VALIDATION_MESSAGE)

    def test_whitespace_question_is_rejected(self) -> None:
        response = self.client.post("/api/ask", json={"question": "   "})

        self.assertEqual(response.status_code, 422)

    def test_oversized_question_is_rejected(self) -> None:
        response = self.client.post("/api/ask", json={"question": "क" * (api.MAX_QUESTION_LENGTH + 1)})

        self.assertEqual(response.status_code, 422)

    def test_invalid_top_k_is_rejected(self) -> None:
        for value in (0, -1, api.MAX_TOP_K + 1):
            with self.subTest(top_k=value):
                response = self.client.post("/api/ask", json={"question": "प्रश्न?", "top_k": value})
                self.assertEqual(response.status_code, 422)

    def test_missing_required_field_is_rejected(self) -> None:
        response = self.client.post("/api/crop-advisory", json={"Crop": "कापूस"})

        self.assertEqual(response.status_code, 422)


class AskTests(ApiTestBase):
    def _fake_result(self) -> dict:
        return {
            "question": "ऊसाचा दर?",
            "answer": "एफआरपी दर ३१५.१० रुपये [1].",
            "sources": [
                {"document": "9.pdf", "page": 1, "chunk_index": 0, "distance": 0.1234},
                {"document": "5.pdf", "page": 3, "chunk_index": 2},
            ],
            "insufficient_evidence": False,
        }

    def test_ask_returns_answer_and_real_citations(self) -> None:
        with mock.patch.object(api.rag, "answer_question", return_value=self._fake_result()) as fake:
            response = self.client.post("/api/ask", json={"question": "ऊसाचा दर?"})

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], self._fake_result()["answer"])
        self.assertFalse(body["insufficient_evidence"])
        self.assertEqual(body["sources"][0]["filename"], "9.pdf")
        self.assertEqual(body["sources"][0]["page"], 1)
        self.assertEqual(body["sources"][0]["chunk_index"], 0)
        self.assertAlmostEqual(body["sources"][0]["distance"], 0.1234)
        self.assertEqual(body["sources"][1]["filename"], "5.pdf")
        self.assertEqual(body["sources"][1]["page"], 3)
        # Default top_k is forwarded when the client does not send one
        # (answer_question is called as answer_question(question, top_k, ...)).
        self.assertEqual(fake.call_args.args[0], "ऊसाचा दर?")
        self.assertEqual(fake.call_args.args[1], rag.DEFAULT_TOP_K)

    def test_ask_forwards_explicit_top_k(self) -> None:
        with mock.patch.object(api.rag, "answer_question", return_value=self._fake_result()) as fake:
            response = self.client.post("/api/ask", json={"question": "प्रश्न?", "top_k": 3})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake.call_args.args[1], 3)

    def test_ask_insufficient_evidence_has_no_sources(self) -> None:
        fake_result = {
            "question": "अज्ञात?",
            "answer": rag.INSUFFICIENT_EVIDENCE_MESSAGE,
            "sources": [],
            "insufficient_evidence": True,
        }
        with mock.patch.object(api.rag, "answer_question", return_value=fake_result):
            response = self.client.post("/api/ask", json={"question": "अज्ञात?"})

        body = response.json()
        self.assertTrue(body["insufficient_evidence"])
        self.assertEqual(body["sources"], [])
        self.assertEqual(body["answer"], rag.INSUFFICIENT_EVIDENCE_MESSAGE)

    def test_ask_ollama_unavailable_returns_503(self) -> None:
        with mock.patch.object(api.rag, "answer_question",
                               side_effect=rag.OllamaUnavailableError("boom")):
            response = self.client.post("/api/ask", json={"question": "प्रश्न?"})

        self.assertEqual(response.status_code, 503)
        self.assertIn(rag.get_ollama_model(), response.json()["detail"])

    def test_ask_ollama_timeout_returns_504(self) -> None:
        with mock.patch.object(api.rag, "answer_question",
                               side_effect=rag.OllamaTimeoutError("slow")):
            response = self.client.post("/api/ask", json={"question": "प्रश्न?"})

        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json()["detail"], api.OLLAMA_TIMEOUT_MESSAGE)

    def test_ask_ollama_error_returns_502(self) -> None:
        with mock.patch.object(api.rag, "answer_question",
                               side_effect=rag.OllamaError("bad")):
            response = self.client.post("/api/ask", json={"question": "प्रश्न?"})

        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["detail"], api.OLLAMA_ERROR_MESSAGE)

    def test_ask_value_error_returns_400_with_message(self) -> None:
        with mock.patch.object(api.rag, "answer_question",
                               side_effect=ValueError("कृपया प्रश्न लिहा.")):
            response = self.client.post("/api/ask", json={"question": "प्रश्न?"})

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "कृपया प्रश्न लिहा.")


class CropAdvisoryTests(ApiTestBase):
    def test_valid_crop_request_is_mapped(self) -> None:
        fake_result = {
            "question": "पीक: कापूस. वाढीचा काळ. पाने पिवळी.",
            "answer": "सल्ला [1]",
            "sources": [{"document": "2.pdf", "page": 4, "chunk_index": 1}],
            "insufficient_evidence": False,
        }
        with mock.patch.object(api.features, "advise_crop", return_value=fake_result) as fake:
            response = self.client.post(
                "/api/crop-advisory",
                json={"crop": "कापूस", "growth_stage": "वाढीचा काळ", "problem": "पाने पिवळी"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sources"][0]["filename"], "2.pdf")
        self.assertEqual(response.json()["sources"][0]["page"], 4)
        # The crop, stage and problem are forwarded unchanged to existing logic.
        args = fake.call_args.args
        self.assertEqual(args[0], "कापूस")
        self.assertEqual(fake.call_args.kwargs["top_k"], rag.DEFAULT_TOP_K)

    def test_invalid_crop_is_rejected(self) -> None:
        response = self.client.post(
            "/api/crop-advisory",
            json={"crop": "गहू", "growth_stage": "पेरणी", "problem": "प्रश्न"},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], "निवडलेले पीक अयोग्य आहे.")

    def test_invalid_growth_stage_is_rejected(self) -> None:
        response = self.client.post(
            "/api/crop-advisory",
            json={"crop": "कापूस", "growth_stage": "बनावट अवस्था", "problem": "प्रश्न"},
        )

        self.assertEqual(response.status_code, 422)


class EligibilityTests(ApiTestBase):
    def _fake_result(self, insufficient: bool = False) -> dict:
        criterion = {
            "criterion": "जमीन धारण मर्यादा",
            "explanation": "स्रोतानुसार अट स्पष्ट आहे.",
            "sources": [{"document": "4.pdf", "page": 2, "chunk_index": 3, "distance": 0.5}],
        }
        return {
            "scheme": "कापूस योजना",
            "answers": {"State": "महाराष्ट्र"},
            "satisfied": [] if insufficient else [criterion],
            "not_satisfied": [],
            "unverified": [],
            "insufficient_information": insufficient,
            "message": "पुरेशी माहिती नाही." if insufficient else "",
            "retrieved_sources": [{"document": "4.pdf", "page": 2, "chunk_index": 3}],
            "fictional_sources": False,
            "preliminary": True,
        }

    def test_eligibility_maps_criteria_and_sources(self) -> None:
        with mock.patch.object(api.features, "assess_eligibility",
                               return_value=self._fake_result()) as fake:
            response = self.client.post(
                "/api/eligibility",
                json={"scheme": "कापूस योजना", "state": "महाराष्ट्र"},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["scheme"], "कापूस योजना")
        self.assertEqual(len(body["satisfied"]), 1)
        self.assertEqual(body["satisfied"][0]["criterion"], "जमीन धारण मर्यादा")
        self.assertEqual(body["satisfied"][0]["sources"][0]["filename"], "4.pdf")
        self.assertEqual(body["satisfied"][0]["sources"][0]["page"], 2)
        self.assertFalse(body["insufficient_information"])
        self.assertTrue(body["preliminary"])
        # build_answers produced the answers dict that was passed through.
        self.assertEqual(fake.call_args.args[0], "कापूस योजना")
        self.assertEqual(fake.call_args.args[1], {"State": "महाराष्ट्र"})

    def test_eligibility_insufficient_information_is_preserved(self) -> None:
        with mock.patch.object(api.features, "assess_eligibility",
                               return_value=self._fake_result(insufficient=True)):
            response = self.client.post("/api/eligibility", json={"scheme": "कापूस योजना"})

        body = response.json()
        self.assertTrue(body["insufficient_information"])
        self.assertEqual(body["message"], "पुरेशी माहिती नाही.")
        self.assertEqual(body["satisfied"], [])

    def test_eligibility_missing_scheme_is_rejected(self) -> None:
        response = self.client.post("/api/eligibility", json={})

        self.assertEqual(response.status_code, 422)


class StaticServingTests(ApiTestBase):
    def test_index_page_is_served_at_root(self) -> None:
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("कृषिसहायक", response.text)

    def test_css_and_js_assets_are_served(self) -> None:
        css = self.client.get("/css/style.css")
        js = self.client.get("/js/app.js")

        self.assertEqual(css.status_code, 200)
        self.assertIn("text/css", css.headers["content-type"])
        self.assertEqual(js.status_code, 200)

    def test_private_files_are_not_exposed(self) -> None:
        for path in ("/rag.py", "/features.py", "/requirements.txt", "/chroma_db", "/data/pdfs/1.pdf"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)


if __name__ == "__main__":
    unittest.main()
