"""Placeholder tests for KrishiSahayak (Day 1).

These tests only check that the project skeleton exists. Real tests for PDF
ingestion, embeddings, retrieval and answer generation will be added in later
phases.

Run them with:

    python -m unittest discover tests
"""

import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ProjectStructureTest(unittest.TestCase):
    """Verify that the Day 1 project skeleton is in place."""

    def test_core_files_exist(self) -> None:
        for name in ("ingest.py", "rag.py", "features.py", "backend/api.py", "requirements.txt", "README.md"):
            with self.subTest(file=name):
                self.assertTrue(
                    (PROJECT_ROOT / name).is_file(),
                    msg=f"Expected file is missing: {name}",
                )

    def test_project_folders_exist(self) -> None:
        for name in ("data/pdfs", "data/sample_docs", "data/processed", "chroma_db", "tests"):
            with self.subTest(folder=name):
                self.assertTrue(
                    (PROJECT_ROOT / name).is_dir(),
                    msg=f"Expected folder is missing: {name}",
                )


if __name__ == "__main__":
    unittest.main()
