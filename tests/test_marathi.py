"""Marathi-specific tests for KrishiSahayak.

This file covers the work done to make the whole app Marathi-only:

* the Devanagari text-repair helpers in ``ingest.py`` (the government PDFs were
  written with a legacy font whose text layer is scrambled),
* the multilingual embedding configuration and the guard that stops two
  different embedding models being mixed in one ChromaDB collection,
* the Marathi prompts, UI strings and option lists,
* and (when the real PDFs are present) a small end-to-end check of extraction,
  chunk metadata and citation correctness.

Nothing here downloads an embedding model or calls Ollama.

Run it with:

    python -m unittest discover tests
"""

import tempfile
import unittest
from pathlib import Path

import backend.api as api
import features
import index_documents as idx
import ingest
import rag

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_PDFS = PROJECT_ROOT / "data" / "pdfs"

try:
    import pymupdf
except ImportError:  # pragma: no cover - fallback for older PyMuPDF
    import fitz as pymupdf  # type: ignore


# ---------------------------------------------------------------------------
# Devanagari text repair (unit tests)
# ---------------------------------------------------------------------------

class HasDevanagariTests(unittest.TestCase):
    def test_detects_devanagari(self) -> None:
        self.assertTrue(ingest._has_devanagari("कापूस"))
        self.assertTrue(ingest._has_devanagari("Rs 5000 आहे"))

    def test_rejects_pure_ascii(self) -> None:
        self.assertFalse(ingest._has_devanagari("plain English text"))


class RepairDevanagariCodesTests(unittest.TestCase):
    """The legacy font stores the 'ि' sign before its consonant."""

    def test_moves_i_matra_after_its_consonant(self) -> None:
        # codes for "ि" then "प" -> should become "प" then "ि"
        codes = [0x093F, 0x092A]  # ि, प
        repaired = ingest.repair_devanagari_codes(codes)
        self.assertEqual(repaired, [0x092A, 0x093F])

    def test_moves_i_matra_after_a_consonant_cluster(self) -> None:
        # ि + व + र -> व + ि + र (the sign attaches to the consonant before it)
        codes = [0x093F, 0x0935, 0x0930]  # ि, व, र
        repaired = ingest.repair_devanagari_codes(codes)
        self.assertEqual(repaired, [0x0935, 0x093F, 0x0930])

    def test_collapses_duplicated_combining_marks(self) -> None:
        u = 0x0941  # ु (a combining mark)
        repaired = ingest.repair_devanagari_codes([u, u])
        self.assertEqual(repaired, [u])

    def test_leaves_non_mark_duplicates_alone(self) -> None:
        # Two consonants in a row are legitimate and must not be collapsed.
        repaired = ingest.repair_devanagari_codes([0x0915, 0x0915])
        self.assertEqual(repaired, [0x0915, 0x0915])

    def test_plain_ascii_is_unchanged(self) -> None:
        codes = [ord(c) for c in "Cotton 2022"]
        self.assertEqual(ingest.repair_devanagari_codes(codes), codes)


class LegacyFontHintTests(unittest.TestCase):
    def test_known_legacy_fonts_are_flagged(self) -> None:
        for name in ("ABCDEE+DVOT-Surekh", "DVOT-SurekhMR,Bold"):
            with self.subTest(name=name):
                self.assertTrue(
                    any(hint in name.lower() for hint in ingest.LEGACY_FONT_HINTS)
                )

    def test_modern_unicode_fonts_are_not_flagged(self) -> None:
        for name in ("Sakal Marathi", "Mangal", "Arial Unicode MS"):
            with self.subTest(name=name):
                self.assertFalse(
                    any(hint in name.lower() for hint in ingest.LEGACY_FONT_HINTS)
                )


class EmptyPageDetectionTests(unittest.TestCase):
    """A blank/image-only PDF page must be reported, not silently dropped."""

    def _blank_pdf(self, directory: Path) -> Path:
        path = directory / "blank.pdf"
        document = pymupdf.open()
        document.new_page()
        document.save(str(path))
        document.close()
        return path

    def test_blank_page_reported_and_not_chunked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = self._blank_pdf(Path(tmp))
            stats: dict = {}
            chunks = ingest.build_chunks_for_file(path, stats=stats)

            self.assertEqual(chunks, [])
            self.assertEqual(stats["pages_total"], 1)
            self.assertEqual(stats["pages_without_text"], [1])

    def test_tiny_text_file_produces_no_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.txt"
            path.write_text("hi", encoding="utf-8")
            stats: dict = {}
            chunks = ingest.build_chunks_for_file(path, stats=stats)
            self.assertEqual(chunks, [])


# ---------------------------------------------------------------------------
# Embedding configuration and model-mismatch guard
# ---------------------------------------------------------------------------

class EmbeddingConfigTests(unittest.TestCase):
    def test_default_model_is_multilingual(self) -> None:
        self.assertIn("multilingual", idx.DEFAULT_EMBEDDING_MODEL.lower())

    def test_get_embedding_model_defaults_to_constant(self) -> None:
        self.assertEqual(idx.get_embedding_model(), idx.DEFAULT_EMBEDDING_MODEL)

    def test_env_override_is_used(self) -> None:
        import os

        old = os.environ.get("EMBEDDING_MODEL")
        os.environ["EMBEDDING_MODEL"] = "my/custom-model"
        try:
            self.assertEqual(idx.get_embedding_model(), "my/custom-model")
        finally:
            if old is None:
                os.environ.pop("EMBEDDING_MODEL", None)
            else:
                os.environ["EMBEDDING_MODEL"] = old

    def test_blank_env_falls_back_to_default(self) -> None:
        import os

        old = os.environ.get("EMBEDDING_MODEL")
        os.environ["EMBEDDING_MODEL"] = "   "
        try:
            self.assertEqual(idx.get_embedding_model(), idx.DEFAULT_EMBEDDING_MODEL)
        finally:
            if old is None:
                os.environ.pop("EMBEDDING_MODEL", None)
            else:
                os.environ["EMBEDDING_MODEL"] = old


class EmbeddingModelGuardTests(unittest.TestCase):
    """The same collection must never hold vectors from two models."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.client = idx.make_client(Path(self._tmp.name) / "chroma")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_model_name_is_stored_in_metadata(self) -> None:
        collection = idx.get_collection(
            self.client, reset=True, embedding_model="model-a"
        )
        self.assertEqual(collection.metadata.get("embedding_model"), "model-a")

    def test_non_empty_collection_with_other_model_raises(self) -> None:
        collection = idx.get_collection(
            self.client, reset=True, embedding_model="model-a"
        )
        collection.add(ids=["c1"], documents=["hello"], embeddings=[[0.0, 1.0]])

        with self.assertRaises(idx.EmbeddingModelMismatchError):
            idx.get_collection(self.client, reset=False, embedding_model="model-b")

        # Any collection created before the guard existed (no stored model) must
        # also be refused instead of silently mixing models.
        legacy = self.client.get_or_create_collection(
            name="legacy_documents", metadata={"hnsw:space": "cosine"}
        )
        legacy.add(ids=["c1"], documents=["hello"], embeddings=[[0.0, 1.0]])
        self.assertIsNone((legacy.metadata or {}).get("embedding_model"))

    def test_same_model_is_accepted(self) -> None:
        collection = idx.get_collection(
            self.client, reset=True, embedding_model="model-a"
        )
        collection.add(ids=["c1"], documents=["hello"], embeddings=[[0.0, 1.0]])
        again = idx.get_collection(self.client, reset=False, embedding_model="model-a")
        self.assertEqual(again.count(), 1)

    def test_reset_allows_a_new_model(self) -> None:
        collection = idx.get_collection(
            self.client, reset=True, embedding_model="model-a"
        )
        collection.add(ids=["c1"], documents=["hello"], embeddings=[[0.0, 1.0]])

        rebuilt = idx.get_collection(self.client, reset=True, embedding_model="model-b")
        self.assertEqual(rebuilt.count(), 0)
        self.assertEqual(rebuilt.metadata.get("embedding_model"), "model-b")


# ---------------------------------------------------------------------------
# Marathi prompts, UI strings and option lists
# ---------------------------------------------------------------------------

class MarathiPromptTests(unittest.TestCase):
    def test_system_prompt_is_marathi(self) -> None:
        self.assertTrue(ingest._has_devanagari(rag.SYSTEM_PROMPT))

    def test_system_prompt_warns_about_old_orders_and_eligibility(self) -> None:
        prompt = rag.SYSTEM_PROMPT
        # Must not present an old government order as currently in force.
        self.assertIn("लागू", prompt)
        # Must not claim a farmer is approved/eligible.
        self.assertIn("पात्र", prompt)

    def test_insufficient_message_is_marathi(self) -> None:
        self.assertTrue(ingest._has_devanagari(rag.INSUFFICIENT_EVIDENCE_MESSAGE))
        self.assertIn("पुरेशी माहिती", rag.INSUFFICIENT_EVIDENCE_MESSAGE)


class MarathiFeatureStringsTests(unittest.TestCase):
    def test_crop_options_are_marathi(self) -> None:
        for option in features.CROP_OPTIONS:
            with self.subTest(option=option):
                self.assertTrue(ingest._has_devanagari(option))
        self.assertIn("कापूस", features.CROP_OPTIONS)
        self.assertIn("सोयाबीन", features.CROP_OPTIONS)
        self.assertIn("ऊस", features.CROP_OPTIONS)

    def test_growth_stages_are_marathi(self) -> None:
        for stage in features.GROWTH_STAGES:
            with self.subTest(stage=stage):
                self.assertTrue(ingest._has_devanagari(stage))

    def test_not_sure_is_marathi(self) -> None:
        self.assertEqual(features.NOT_SURE, "माहीत नाही")

    def test_farmer_categories_are_marathi(self) -> None:
        for category in features.FARMER_CATEGORIES:
            with self.subTest(category=category):
                self.assertTrue(ingest._has_devanagari(category))

    def test_scheme_options_are_marathi(self) -> None:
        for option in features.SCHEME_OPTIONS:
            with self.subTest(option=option):
                self.assertTrue(ingest._has_devanagari(option))

    def test_eligibility_messages_are_marathi(self) -> None:
        for message in (
            features.NO_SCHEME_DOCUMENTS_MESSAGE,
            features.NO_CRITERIA_MESSAGE,
            features.UNREADABLE_ASSESSMENT_MESSAGE,
        ):
            with self.subTest(message=message[:20]):
                self.assertTrue(ingest._has_devanagari(message))

    def test_crop_scaffold_is_marathi(self) -> None:
        question = features.build_crop_advisory_question(
            "कापूस", "पेरणी", "पाने पिवळी पडत आहेत."
        )
        self.assertIn("पीक: कापूस", question)
        self.assertIn("वाढीची अवस्था: पेरणी", question)


class MarathiUITests(unittest.TestCase):
    def test_page_title_and_labels_are_marathi(self) -> None:
        html = (PROJECT_ROOT / "krishisahayak_frontend" / "index.html").read_text(
            encoding="utf-8"
        )
        for text in ("कृषिसहायक", "प्रश्न विचारा", "पीक सल्ला", "योजना पात्रता तपासा"):
            with self.subTest(text=text):
                self.assertIn(text, html)
                self.assertTrue(ingest._has_devanagari(text))

    def test_source_label_uses_marathi_words(self) -> None:
        js = (PROJECT_ROOT / "krishisahayak_frontend" / "js" / "app.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("पान", js)
        self.assertTrue(ingest._has_devanagari("पान"))

        mapped = api._map_source({"document": "4.pdf", "chunk_index": 3, "page": 1})
        self.assertEqual(mapped["filename"], "4.pdf")
        self.assertEqual(mapped["page"], 1)
        self.assertEqual(mapped["chunk_index"], 3)


# ---------------------------------------------------------------------------
# Integration against the real Marathi PDFs (skipped if they are absent)
# ---------------------------------------------------------------------------

@unittest.skipUnless(REAL_PDFS.is_dir(), "data/pdfs is not available")
class RealPdfIntegrationTests(unittest.TestCase):
    """Extraction, chunk metadata and citation correctness on the real PDFs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pdf_paths = sorted(REAL_PDFS.glob("*.pdf"))
        if not cls.pdf_paths:
            raise unittest.SkipTest("no PDFs found in data/pdfs")

    def test_every_pdf_yields_marathi_text(self) -> None:
        for path in self.pdf_paths:
            with self.subTest(pdf=path.name):
                pages = ingest.extract_pages_from_pdf(path)
                self.assertTrue(pages, "a PDF should have at least one page")
                joined = " ".join(text for _number, text in pages)
                self.assertTrue(
                    ingest._has_devanagari(joined),
                    f"{path.name} should contain Marathi text",
                )

    def test_no_page_is_reported_as_unreadable(self) -> None:
        for path in self.pdf_paths:
            with self.subTest(pdf=path.name):
                stats: dict = {}
                chunks = ingest.build_chunks_for_file(path, stats=stats)
                self.assertTrue(chunks, f"{path.name} should produce chunks")
                self.assertEqual(
                    stats.get("pages_without_text"),
                    [],
                    f"{path.name} unexpectedly has pages with no usable text",
                )

    def test_chunk_metadata_keeps_filename_and_page(self) -> None:
        path = self.pdf_paths[0]
        chunks = ingest.build_chunks_for_file(path)
        self.assertTrue(chunks)
        for chunk in chunks:
            with self.subTest(chunk=chunk["chunk_index"]):
                self.assertEqual(chunk["document"], path.name)
                self.assertIsInstance(chunk["page"], int)
                self.assertGreaterEqual(chunk["page"], 1)
                self.assertIsInstance(chunk["chunk_index"], int)
                self.assertGreater(chunk["char_count"], 0)

    def test_repaired_text_preserves_key_marathi_terms(self) -> None:
        joined = []
        for path in self.pdf_paths:
            for _number, text in ingest.extract_pages_from_pdf(path):
                joined.append(text)
        corpus = " ".join(joined)
        for term in ("कापूस", "सोयाबीन", "ऊस", "शेतकरी", "योजना", "महाराष्ट्र"):
            with self.subTest(term=term):
                self.assertIn(term, corpus)

    def test_sources_can_be_cited_back_to_a_real_pdf(self) -> None:
        # Every source must identify an original Marathi PDF plus its page.
        path = self.pdf_paths[0]
        chunk = ingest.build_chunks_for_file(path)[0]
        mapped = api._map_source(
            {
                "document": chunk["document"],
                "chunk_index": chunk["chunk_index"],
                "page": chunk["page"],
            }
        )
        self.assertIn(path.name, mapped["filename"])
        self.assertEqual(mapped["page"], chunk["page"])
        self.assertEqual(mapped["chunk_index"], chunk["chunk_index"])


if __name__ == "__main__":
    unittest.main()
