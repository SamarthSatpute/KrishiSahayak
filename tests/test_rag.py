"""Unit tests for the Day 4 RAG pipeline in ``rag.py``.

These tests never require a running language model: Ollama HTTP requests are
replaced with mocks, and retrieval uses a tiny fake embedding model against a
temporary ChromaDB collection.

Run them with:

    python -m unittest discover tests
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import requests

import index_documents as idx
import rag


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------

class FakeModel:
    """A tiny stand-in for ``SentenceTransformer.encode``.

    It produces short deterministic vectors so the tests are fast and do not
    download or load a real embedding model. The vectors are normalised, just
    like the real pipeline uses them.
    """

    def __init__(self, dimension: int = 4) -> None:
        self.dimension = dimension

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        vectors = []
        for text in texts:
            vector = np.zeros(self.dimension, dtype=float)
            for position, character in enumerate(text):
                vector[position % self.dimension] += float(ord(character) % 7) + 1.0
            norm = float(np.linalg.norm(vector)) or 1.0
            vectors.append(vector / norm)
        return np.array(vectors)


class FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, status_code: int = 200, json_data=None, text: str = "") -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.text = text

    def json(self):
        if self._json_data is None:
            raise ValueError("No JSON could be decoded")
        return self._json_data


def sample_chunk(document="a.txt", page=None, chunk_index=0, distance=0.5, text="Some text."):
    """Build one item shaped like ``rag.retrieve`` output."""
    return {
        "text": text,
        "document": document,
        "page": page,
        "chunk_index": chunk_index,
        "distance": distance,
    }


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

class RetrievalTests(unittest.TestCase):
    """Retrieval against a temporary, populated ChromaDB collection."""

    def setUp(self) -> None:
        # ChromaDB keeps the SQLite file open on Windows, so cleaning the
        # temporary folder is best-effort (ignore_cleanup_errors).
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.chroma_dir = Path(self._tmp.name) / "chroma"
        self.client = idx.make_client(self.chroma_dir)
        self.collection = idx.get_collection(self.client, reset=True)
        self.model = FakeModel()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _populate(self, records) -> None:
        """records: list of (id, text, metadata dict)."""
        ids = [record[0] for record in records]
        texts = [record[1] for record in records]
        metadatas = [record[2] for record in records]
        embeddings = idx.embed_texts(self.model, texts)
        self.collection.upsert(
            ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas
        )

    def test_retrieve_returns_flat_expected_keys(self) -> None:
        self._populate(
            [
                ("c1", "Farmers should sow the crop in June.", {"document": "crop.txt", "chunk_index": 0}),
                ("c2", "The subsidy is available to small farmers.", {"document": "subsidy.txt", "chunk_index": 1}),
            ]
        )

        results = rag.retrieve("when to sow", top_k=5, collection=self.collection, model=self.model)

        self.assertEqual(len(results), 2)
        for item in results:
            self.assertEqual(
                set(item.keys()),
                {"text", "document", "page", "chunk_index", "distance"},
            )

    def test_retrieve_never_returns_more_than_available(self) -> None:
        self._populate([("c1", "one chunk only", {"document": "a.txt", "chunk_index": 0})])

        results = rag.retrieve("anything", top_k=5, collection=self.collection, model=self.model)

        self.assertEqual(len(results), 1)

    def test_retrieve_respects_top_k(self) -> None:
        self._populate(
            [
                ("c1", "alpha text", {"document": "a.txt", "chunk_index": 0}),
                ("c2", "beta text", {"document": "a.txt", "chunk_index": 1}),
                ("c3", "gamma text", {"document": "a.txt", "chunk_index": 2}),
            ]
        )

        results = rag.retrieve("text", top_k=2, collection=self.collection, model=self.model)

        self.assertEqual(len(results), 2)

    def test_empty_collection_returns_empty_list_without_model(self) -> None:
        # No model is supplied on purpose: an empty collection must not force a
        # (slow) embedding-model download.
        results = rag.retrieve("anything", collection=self.collection, model=None)

        self.assertEqual(results, [])

    def test_missing_metadata_does_not_crash(self) -> None:
        # Record deliberately missing 'document' and 'page'.
        self._populate([("c1", "bare record", {"chunk_index": 0})])

        results = rag.retrieve("record", top_k=1, collection=self.collection, model=self.model)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["document"], "unknown")
        self.assertIsNone(results[0]["page"])
        self.assertEqual(results[0]["chunk_index"], 0)

    def test_empty_question_raises(self) -> None:
        with self.assertRaises(ValueError):
            rag.retrieve("   ", collection=self.collection, model=self.model)


# ---------------------------------------------------------------------------
# Sources and formatting
# ---------------------------------------------------------------------------

class SourceTests(unittest.TestCase):
    def test_build_sources_keeps_available_fields(self) -> None:
        retrieved = [sample_chunk(document="crop.txt", page=2, chunk_index=1, distance=0.42)]

        sources = rag.build_sources(retrieved)

        self.assertEqual(sources[0]["document"], "crop.txt")
        self.assertEqual(sources[0]["page"], 2)
        self.assertEqual(sources[0]["chunk_index"], 1)
        self.assertAlmostEqual(sources[0]["distance"], 0.42)

    def test_build_sources_omits_missing_page(self) -> None:
        retrieved = [sample_chunk(document="a.txt", page=None, chunk_index=0, distance=0.5)]

        sources = rag.build_sources(retrieved)

        self.assertNotIn("page", sources[0])
        self.assertIn("chunk_index", sources[0])

    def test_build_sources_never_exposes_text_or_embeddings(self) -> None:
        retrieved = [sample_chunk(document="a.txt", page=1, chunk_index=0, distance=0.5)]

        sources = rag.build_sources(retrieved)

        self.assertNotIn("text", sources[0])
        self.assertNotIn("embedding", sources[0])

    def test_format_source_with_details(self) -> None:
        text = rag.format_source(
            {"document": "crop.pdf", "page": 2, "chunk_index": 1, "distance": 0.12345}
        )

        self.assertIn("crop.pdf", text)
        self.assertIn("page 2", text)
        self.assertIn("chunk 1", text)
        self.assertIn("0.1235", text)

    def test_format_source_minimal(self) -> None:
        self.assertEqual(rag.format_source({"document": "a.txt"}), "a.txt")


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

class PromptTests(unittest.TestCase):
    def test_build_context_numbers_the_chunks(self) -> None:
        retrieved = [
            sample_chunk(document="a.txt", page=None, chunk_index=0, text="First body."),
            sample_chunk(document="b.pdf", page=3, chunk_index=1, text="Second body."),
        ]

        context = rag.build_context(retrieved)

        self.assertIn("[1] document=a.txt", context)
        self.assertIn("[2] document=b.pdf, page=3", context)
        self.assertIn("First body.", context)
        self.assertIn("Second body.", context)

    def test_build_user_message_contains_question_and_context(self) -> None:
        retrieved = [sample_chunk(document="a.txt", chunk_index=0, text="Body text.")]

        message = rag.build_user_message("What about sowing?", retrieved)

        self.assertIn("What about sowing?", message)
        self.assertIn("Body text.", message)

    def test_build_user_message_without_context_is_just_question(self) -> None:
        self.assertEqual(rag.build_user_message("Plain question?", []), "Plain question?")


# ---------------------------------------------------------------------------
# Ollama interaction (mocked)
# ---------------------------------------------------------------------------

class OllamaTests(unittest.TestCase):
    CHUNK = sample_chunk(document="a.txt", chunk_index=0, text="Body text.")

    def test_successful_call_returns_trimmed_content(self) -> None:
        response = FakeResponse(200, {"message": {"content": "  Sow in June.  "}})

        with mock.patch("rag.requests.post", return_value=response) as post:
            answer = rag.call_ollama("When to sow?", [self.CHUNK], model_name="llama3.1:8b")

        self.assertEqual(answer, "Sow in June.")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "llama3.1:8b")
        self.assertFalse(payload["stream"])
        # A low temperature keeps the answer tied to the retrieved context.
        self.assertEqual(payload["options"]["temperature"], rag.DEFAULT_TEMPERATURE)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][1]["role"], "user")
        self.assertIn("When to sow?", payload["messages"][1]["content"])

    def test_connection_failure_raises_unavailable(self) -> None:
        with mock.patch("rag.requests.post", side_effect=requests.ConnectionError("refused")):
            with self.assertRaises(rag.OllamaUnavailableError):
                rag.call_ollama("q", [self.CHUNK])

    def test_timeout_raises_unavailable(self) -> None:
        with mock.patch("rag.requests.post", side_effect=requests.Timeout("slow")):
            with self.assertRaises(rag.OllamaUnavailableError):
                rag.call_ollama("q", [self.CHUNK])

    def test_read_timeout_is_not_reported_as_unavailable(self) -> None:
        # Regression: a local model that is still generating when the read
        # timeout hits must NOT be reported as "cannot reach Ollama". This was
        # the exact cause of the false connection error on a slow CPU.
        with mock.patch(
            "rag.requests.post",
            side_effect=requests.exceptions.ReadTimeout("slow"),
        ):
            with self.assertRaises(rag.OllamaTimeoutError) as context:
                rag.call_ollama("q", [self.CHUNK])

        self.assertNotIsInstance(context.exception, rag.OllamaUnavailableError)
        self.assertIsInstance(context.exception, rag.OllamaError)
        self.assertIn("reached", str(context.exception))

    def test_connect_timeout_is_reported_as_unavailable(self) -> None:
        with mock.patch(
            "rag.requests.post",
            side_effect=requests.exceptions.ConnectTimeout("slow"),
        ):
            with self.assertRaises(rag.OllamaUnavailableError):
                rag.call_ollama("q", [self.CHUNK])

    def test_read_timeout_keeps_the_message_actionable(self) -> None:
        with mock.patch(
            "rag.requests.post",
            side_effect=requests.exceptions.ReadTimeout("slow"),
        ):
            with self.assertRaises(rag.OllamaTimeoutError) as context:
                rag.call_ollama("q", [self.CHUNK], timeout=45)

        self.assertIn("45", str(context.exception))

    def test_default_timeout_allows_slow_cpu_models(self) -> None:
        # The false connection error happened because the old 120 s limit cut
        # off a ~130 s generation. Keep the default comfortably above that.
        self.assertGreaterEqual(rag.DEFAULT_OLLAMA_TIMEOUT, 300.0)

    def test_server_error_raises_ollama_error(self) -> None:
        response = FakeResponse(500, text="internal error")

        with mock.patch("rag.requests.post", return_value=response):
            with self.assertRaises(rag.OllamaError):
                rag.call_ollama("q", [self.CHUNK])

    def test_missing_model_reports_pull_hint(self) -> None:
        response = FakeResponse(404, text="model not found")

        with mock.patch("rag.requests.post", return_value=response):
            with self.assertRaises(rag.OllamaError) as context:
                rag.call_ollama("q", [self.CHUNK], model_name="llama3.1:8b")

        self.assertIn("ollama pull", str(context.exception))

    def test_invalid_json_raises_ollama_error(self) -> None:
        response = FakeResponse(200, json_data=None)  # .json() raises ValueError

        with mock.patch("rag.requests.post", return_value=response):
            with self.assertRaises(rag.OllamaError):
                rag.call_ollama("q", [self.CHUNK])

    def test_empty_answer_raises_ollama_error(self) -> None:
        response = FakeResponse(200, {"message": {"content": "   "}})

        with mock.patch("rag.requests.post", return_value=response):
            with self.assertRaises(rag.OllamaError):
                rag.call_ollama("q", [self.CHUNK])


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

class AnswerQuestionTests(unittest.TestCase):
    def test_insufficient_evidence_skips_the_model(self) -> None:
        with mock.patch("rag.retrieve", return_value=[]), \
                mock.patch("rag.requests.post") as post:
            result = rag.answer_question("A question with no matching documents?")

        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["sources"], [])
        self.assertIn("पुरेशी माहिती", result["answer"])
        post.assert_not_called()

    def test_successful_pipeline_shape_and_sources(self) -> None:
        retrieved = [sample_chunk(document="crop.txt", page=None, chunk_index=1, distance=0.31)]
        response = FakeResponse(200, {"message": {"content": "Sow in June."}})

        with mock.patch("rag.retrieve", return_value=retrieved), \
                mock.patch("rag.requests.post", return_value=response):
            result = rag.answer_question("When to sow?")

        self.assertEqual(
            set(result.keys()),
            {"question", "answer", "sources", "insufficient_evidence"},
        )
        self.assertEqual(result["question"], "When to sow?")
        self.assertEqual(result["answer"], "Sow in June.")
        self.assertFalse(result["insufficient_evidence"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertNotIn("text", result["sources"][0])
        self.assertNotIn("embedding", result["sources"][0])

    def test_ollama_failure_propagates(self) -> None:
        retrieved = [sample_chunk()]

        with mock.patch("rag.retrieve", return_value=retrieved), \
                mock.patch("rag.requests.post", side_effect=requests.ConnectionError("refused")):
            with self.assertRaises(rag.OllamaUnavailableError):
                rag.answer_question("When to sow?")

    def test_empty_question_raises(self) -> None:
        with self.assertRaises(ValueError):
            rag.answer_question("   ")

    def test_only_cited_sources_are_returned(self) -> None:
        retrieved = [
            sample_chunk(document="a.txt", page=None, chunk_index=0, distance=0.1),
            sample_chunk(document="b.pdf", page=3, chunk_index=1, distance=0.2),
        ]
        response = FakeResponse(200, {"message": {"content": "See [2] for the details."}})

        with mock.patch("rag.retrieve", return_value=retrieved), \
                mock.patch("rag.requests.post", return_value=response):
            result = rag.answer_question("q")

        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["document"], "b.pdf")
        self.assertEqual(result["sources"][0]["page"], 3)

    def test_falls_back_to_retrieved_when_nothing_cited(self) -> None:
        retrieved = [sample_chunk(document="a.txt", chunk_index=0)]
        response = FakeResponse(200, {"message": {"content": "A plain answer."}})

        with mock.patch("rag.retrieve", return_value=retrieved), \
                mock.patch("rag.requests.post", return_value=response):
            result = rag.answer_question("q")

        self.assertEqual(len(result["sources"]), 1)


class SelectUsedSourcesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.retrieved = [
            sample_chunk(document="a.txt", page=None, chunk_index=0, distance=0.1),
            sample_chunk(document="b.pdf", page=3, chunk_index=1, distance=0.2),
            sample_chunk(document="c.txt", page=None, chunk_index=2, distance=0.3),
        ]

    def test_selects_only_cited_chunks(self) -> None:
        sources = rag.select_used_sources("Answer [1] and [3].", self.retrieved)

        self.assertEqual([source["document"] for source in sources], ["a.txt", "c.txt"])

    def test_deduplicates_repeated_citations(self) -> None:
        sources = rag.select_used_sources("[2] again [2] and [2]", self.retrieved)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["document"], "b.pdf")

    def test_ignores_out_of_range_numbers(self) -> None:
        sources = rag.select_used_sources("Bad [0] and [99].", self.retrieved)

        self.assertEqual(sources, [])

    def test_returns_empty_when_no_citations(self) -> None:
        self.assertEqual(rag.select_used_sources("No citations here.", self.retrieved), [])
        self.assertEqual(rag.select_used_sources("", self.retrieved), [])

    def test_citations_use_real_metadata(self) -> None:
        sources = rag.select_used_sources("See [2].", self.retrieved)

        self.assertEqual(sources[0]["document"], "b.pdf")
        self.assertEqual(sources[0]["page"], 3)
        self.assertEqual(sources[0]["chunk_index"], 1)
        self.assertAlmostEqual(sources[0]["distance"], 0.2)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class ConfigTests(unittest.TestCase):
    def test_default_model_is_configurable_via_environment(self) -> None:
        with mock.patch.dict("os.environ", {"OLLAMA_MODEL": "llama3.2:3b"}):
            self.assertEqual(rag.get_ollama_model(), "llama3.2:3b")

    def test_default_host_is_localhost(self) -> None:
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(rag.get_ollama_host(), rag.DEFAULT_OLLAMA_HOST)

    def test_chat_url_has_no_double_slash(self) -> None:
        with mock.patch.dict("os.environ", {"OLLAMA_HOST": "http://localhost:11434/"}):
            self.assertEqual(rag.get_ollama_chat_url(), "http://localhost:11434/api/chat")


if __name__ == "__main__":
    unittest.main()
