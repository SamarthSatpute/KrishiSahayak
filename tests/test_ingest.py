"""Tests for the KrishiSahayak document-ingestion module (Phase 2).

Run them from the project folder with:

    python -m unittest discover tests
    python -m unittest tests.test_ingest -v
"""

import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

import ingest


def make_test_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a small multi-page PDF for testing."""
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        page.insert_text((72, 72), text)
    document.save(str(path))
    document.close()


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

class CleanTextTests(unittest.TestCase):
    """The cleaner must tidy whitespace but never drop meaning."""

    def test_collapses_spaces_and_tabs(self) -> None:
        self.assertEqual(ingest.clean_text("Seed\t  quantity   is 20 kg"), "Seed quantity is 20 kg")

    def test_preserves_dates_numbers_conditions_and_negations(self) -> None:
        raw = (
            "Sowing starts on 15 June 2025.\n"
            "Farmers with more than 2 hectares are not eligible.\n"
            "No fee is required and only one application is allowed.\n"
            "The amount is Rs. 6000 per season."
        )
        cleaned = ingest.clean_text(raw)
        for fragment in (
            "15 June 2025",
            "2 hectares",
            "not eligible",
            "No fee",
            "only one",
            "Rs. 6000",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, cleaned)

    def test_empty_and_whitespace_only(self) -> None:
        self.assertEqual(ingest.clean_text(""), "")
        self.assertEqual(ingest.clean_text("   \n\t \n  "), "")

    def test_uniform_line_endings(self) -> None:
        self.assertEqual(ingest.clean_text("a\r\nb\rc"), "a\nb\nc")

    def test_collapses_many_blank_lines(self) -> None:
        self.assertEqual(ingest.clean_text("a\n\n\n\n\nb"), "a\n\nb")


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

class ChunkTextTests(unittest.TestCase):
    """Chunking must respect size, overlap and invalid settings."""

    def test_empty_text_returns_empty_list(self) -> None:
        self.assertEqual(ingest.chunk_text(""), [])
        self.assertEqual(ingest.chunk_text("     "), [])

    def test_short_text_is_one_chunk(self) -> None:
        self.assertEqual(ingest.chunk_text("short demo text", chunk_size=100, chunk_overlap=10),
                         ["short demo text"])

    def test_chunks_respect_size_limit(self) -> None:
        text = " ".join(f"word{index}" for index in range(400))
        chunks = ingest.chunk_text(text, chunk_size=100, chunk_overlap=20)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 100)

    def test_neighbouring_chunks_overlap(self) -> None:
        text = " ".join(f"w{index}" for index in range(200))
        chunks = ingest.chunk_text(text, chunk_size=100, chunk_overlap=30)
        self.assertGreaterEqual(len(chunks), 2)
        overlap_tail = chunks[0][-15:]
        self.assertIn(overlap_tail, chunks[1])

    def test_invalid_settings_raise_value_error(self) -> None:
        for size, overlap in ((0, 0), (100, 100), (100, 150), (100, -1)):
            with self.subTest(chunk_size=size, chunk_overlap=overlap):
                with self.assertRaises(ValueError):
                    ingest.chunk_text("hello world", chunk_size=size, chunk_overlap=overlap)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

class ExtractionTests(unittest.TestCase):
    """TXT and PDF extraction, including page-number preservation."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_extract_txt_has_no_page_number(self) -> None:
        path = self.tmp_path / "note.txt"
        path.write_text("Hello farmers.", encoding="utf-8")
        self.assertEqual(ingest.extract_pages(path), [(None, "Hello farmers.")])

    def test_extract_pdf_keeps_page_numbers(self) -> None:
        path = self.tmp_path / "doc.pdf"
        make_test_pdf(path, ["First page text", "Second page text", "Third page text"])

        pages = ingest.extract_pages(path)

        self.assertEqual([number for number, _ in pages], [1, 2, 3])
        self.assertIn("First page text", pages[0][1])
        self.assertIn("Third page text", pages[2][1])

    def test_unsupported_extension_raises(self) -> None:
        path = self.tmp_path / "data.csv"
        path.write_text("a,b,c", encoding="utf-8")
        with self.assertRaises(ingest.UnsupportedFormatError):
            ingest.extract_pages(path)


# ---------------------------------------------------------------------------
# Chunk building for a single file
# ---------------------------------------------------------------------------

class BuildChunksTests(unittest.TestCase):
    """Chunk metadata must be complete and page numbers preserved."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_txt_chunk_metadata(self) -> None:
        path = self.tmp_path / "advisory.txt"
        path.write_text("Demo advisory on 15 June 2025 about 2 hectares.", encoding="utf-8")

        chunks = ingest.build_chunks_for_file(path, chunk_size=100, chunk_overlap=10)

        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk["document"], "advisory.txt")
        self.assertIsNone(chunk["page"])
        self.assertEqual(chunk["chunk_index"], 0)
        self.assertEqual(chunk["char_count"], len(chunk["text"]))

    def test_pdf_chunks_keep_page_numbers(self) -> None:
        path = self.tmp_path / "scheme.pdf"
        make_test_pdf(path, ["Page one text about eligibility", "Page two text about deadline"])

        chunks = ingest.build_chunks_for_file(path, chunk_size=1000, chunk_overlap=100)
        pages = [chunk["page"] for chunk in chunks]

        self.assertEqual(pages, [1, 2])
        self.assertEqual([chunk["chunk_index"] for chunk in chunks], [0, 1])

    def test_empty_file_produces_no_chunks(self) -> None:
        path = self.tmp_path / "empty.txt"
        path.write_text("", encoding="utf-8")
        self.assertEqual(ingest.build_chunks_for_file(path), [])


# ---------------------------------------------------------------------------
# Full batch run
# ---------------------------------------------------------------------------

class RunIngestionTests(unittest.TestCase):
    """The batch must survive empty files, bad files and unsupported files."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.input_dir = base / "input"
        self.output_dir = base / "output"
        self.input_dir.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_processes_txt_and_reports_unsupported(self) -> None:
        (self.input_dir / "good.txt").write_text(
            "Sowing must start on 15 June 2025. No fee is required.", encoding="utf-8"
        )
        (self.input_dir / "notes.md").write_text("# not supported", encoding="utf-8")

        summary = ingest.run_ingestion(self.input_dir, self.output_dir, chunk_size=100, chunk_overlap=20)

        self.assertEqual(summary["files_processed"], 1)
        self.assertEqual(summary["total_chunks"], 1)
        self.assertEqual(summary["files_skipped_unsupported"], 1)
        self.assertIn("notes.md", summary["skipped_unsupported"])
        self.assertTrue((self.output_dir / "chunks.jsonl").is_file())
        self.assertTrue((self.output_dir / "ingest_summary.json").is_file())

    def test_empty_file_is_reported_not_crashed(self) -> None:
        (self.input_dir / "empty.txt").write_text("   ", encoding="utf-8")

        summary = ingest.run_ingestion(self.input_dir, self.output_dir, chunk_size=100, chunk_overlap=20)

        self.assertEqual(summary["files_processed"], 0)
        self.assertEqual(summary["files_with_errors"], 0)
        self.assertEqual(summary["documents"][0]["note"], "no extractable text")

    def test_broken_pdf_does_not_stop_the_batch(self) -> None:
        (self.input_dir / "broken.pdf").write_bytes(b"this is definitely not a pdf")
        (self.input_dir / "good.txt").write_text("Valid demo text here.", encoding="utf-8")

        summary = ingest.run_ingestion(self.input_dir, self.output_dir, chunk_size=100, chunk_overlap=20)

        self.assertEqual(summary["files_with_errors"], 1)
        self.assertEqual(summary["files_processed"], 1)
        self.assertIn("broken.pdf", summary["errors"][0]["file"])

    def test_hidden_files_are_ignored(self) -> None:
        (self.input_dir / ".gitkeep").write_text("", encoding="utf-8")
        (self.input_dir / "real.txt").write_text("Real demo text.", encoding="utf-8")

        summary = ingest.run_ingestion(self.input_dir, self.output_dir, chunk_size=100, chunk_overlap=20)

        self.assertEqual(summary["files_skipped_unsupported"], 0)
        self.assertEqual(summary["files_processed"], 1)

    def test_chunks_jsonl_is_valid(self) -> None:
        (self.input_dir / "doc.txt").write_text("First sentence. Second sentence.", encoding="utf-8")

        ingest.run_ingestion(self.input_dir, self.output_dir, chunk_size=100, chunk_overlap=10)

        lines = (self.output_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(lines), 1)
        for line in lines:
            record = json.loads(line)
            self.assertIn("document", record)
            self.assertIn("page", record)
            self.assertIn("chunk_index", record)
            self.assertIn("text", record)

    def test_missing_input_directory_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            ingest.run_ingestion(self.input_dir / "does-not-exist", self.output_dir)

    def test_invalid_chunk_settings_raise(self) -> None:
        with self.assertRaises(ValueError):
            ingest.run_ingestion(self.input_dir, self.output_dir, chunk_size=100, chunk_overlap=100)


if __name__ == "__main__":
    unittest.main()
