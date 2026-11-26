"""Unit tests for the Day 3 indexing helpers.

These tests only exercise the pure/parsing helpers, so they are fast and do
not need to download or load an embedding model.

Run them with:

    python -m unittest discover tests
"""

import json
import tempfile
import unittest
from pathlib import Path

import index_documents as idx


class LoadChunksTests(unittest.TestCase):
    """Malformed JSONL must be skipped, not crash the run."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            idx.load_chunks(self.tmp_path / "nope.jsonl")

    def test_skips_malformed_and_empty_records(self) -> None:
        path = self.tmp_path / "chunks.jsonl"
        lines = [
            json.dumps({"document": "a.txt", "text": "good one", "page": None, "chunk_index": 0}),
            "",                                             # blank line
            "{not valid json",                              # malformed JSON
            json.dumps(["not", "an", "object"]),            # not a dict
            json.dumps({"document": "b.txt", "text": ""}),  # empty text
            json.dumps({"document": "c.txt", "chunk_index": 1}),  # missing text
            json.dumps({"document": "d.txt", "text": "good two"}),
        ]
        path.write_text("\n".join(lines), encoding="utf-8")

        valid, skipped, problems = idx.load_chunks(path)

        self.assertEqual(len(valid), 2)
        self.assertEqual(skipped, 4)
        self.assertEqual(len(problems), 4)


class MakeChunkIdTests(unittest.TestCase):
    """IDs must be deterministic, unique and safe to re-use."""

    def test_same_chunk_gives_same_id(self) -> None:
        chunk = {"document": "a.txt", "page": None, "chunk_index": 0, "text": "hello"}
        self.assertEqual(idx.make_chunk_id(chunk), idx.make_chunk_id(dict(chunk)))

    def test_different_positions_give_different_ids(self) -> None:
        base = {"document": "a.txt", "page": 1, "text": "hello"}
        id_one = idx.make_chunk_id({**base, "chunk_index": 0})
        id_two = idx.make_chunk_id({**base, "chunk_index": 1})
        id_other_page = idx.make_chunk_id({**base, "page": 2, "chunk_index": 0})
        self.assertNotEqual(id_one, id_two)
        self.assertNotEqual(id_one, id_other_page)

    def test_id_is_a_non_empty_string(self) -> None:
        chunk_id = idx.make_chunk_id({"document": "a.txt", "text": "hi"})
        self.assertIsInstance(chunk_id, str)
        self.assertTrue(chunk_id.startswith("chunk_"))


class BuildMetadataTests(unittest.TestCase):
    """Metadata must be flat and must omit missing page numbers."""

    def test_omits_page_when_none(self) -> None:
        metadata = idx.build_metadata(
            {"document": "a.txt", "page": None, "chunk_index": 2, "char_count": 10}
        )
        self.assertEqual(metadata["document"], "a.txt")
        self.assertEqual(metadata["chunk_index"], 2)
        self.assertEqual(metadata["char_count"], 10)
        self.assertNotIn("page", metadata)

    def test_includes_integer_page(self) -> None:
        metadata = idx.build_metadata({"document": "b.pdf", "page": 3, "chunk_index": 0})
        self.assertEqual(metadata["page"], 3)

    def test_defaults_document_when_missing(self) -> None:
        metadata = idx.build_metadata({"chunk_index": 0})
        self.assertEqual(metadata["document"], "unknown")

    def test_metadata_values_are_scalars(self) -> None:
        metadata = idx.build_metadata({"document": "a.txt", "page": 1, "chunk_index": 0})
        for value in metadata.values():
            self.assertIsInstance(value, (str, int, float, bool))


if __name__ == "__main__":
    unittest.main()
