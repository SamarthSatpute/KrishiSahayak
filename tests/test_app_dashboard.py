"""Tests for the dashboard UI additions in ``app.py``.

These tests cover only the new, purely-offline UI behaviour:

  * the document-library overview helper, and
  * the rendered dashboard (tabs, subtitle, information section), plus the
    friendly empty-input validation.

They never start a Streamlit server, never load the embedding model and never
contact Ollama.

Run them with:

    python -m unittest discover tests
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import app

try:  # Streamlit ships its own test harness; skip if unavailable.
    from streamlit.testing.v1 import AppTest
except Exception:  # pragma: no cover - only for very old Streamlit versions
    AppTest = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class LibrarySummaryTests(unittest.TestCase):
    """The overview counts must come from the real ingestion summary."""

    def test_counts_match_the_ingest_summary_file(self) -> None:
        path = app.LIBRARY_SUMMARY_PATH
        if not Path(path).is_file():
            self.skipTest("ingest_summary.json is not available")

        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        summary = app.load_library_summary()

        self.assertIsNotNone(summary)
        self.assertEqual(summary["document_count"], len(raw["documents"]))
        self.assertEqual(summary["total_chunks"], raw["total_chunks"])
        self.assertEqual(
            summary["documents_needing_review"],
            raw.get("documents_needing_review", []),
        )

    def test_missing_file_returns_none(self) -> None:
        missing = Path(tempfile.gettempdir()) / "ks_missing_summary_xyz.json"
        if missing.exists():
            missing.unlink()
        with mock.patch.object(app, "LIBRARY_SUMMARY_PATH", missing):
            self.assertIsNone(app.load_library_summary())

    def test_broken_file_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            broken = Path(folder) / "broken.json"
            broken.write_text("{not valid json", encoding="utf-8")
            with mock.patch.object(app, "LIBRARY_SUMMARY_PATH", broken):
                self.assertIsNone(app.load_library_summary())


@unittest.skipIf(AppTest is None, "streamlit.testing.v1.AppTest is unavailable")
class DashboardRenderTests(unittest.TestCase):
    """Render the page with Streamlit's harness (no server, no LLM call)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()

    def test_page_renders_without_error(self) -> None:
        self.assertEqual(len(self.at.exception), 0)

    def test_the_four_navigation_tabs_are_present(self) -> None:
        labels = [tab.label for tab in self.at.tabs]
        for label in (app.TAB_ASK, app.TAB_CROP, app.TAB_ELIGIBILITY, app.TAB_INFO):
            with self.subTest(label=label):
                self.assertIn(label, labels)

    def test_subtitle_is_shown(self) -> None:
        markdown = " ".join(item.value for item in self.at.markdown)
        self.assertIn(app.PAGE_SUBTITLE, markdown)

    def test_library_overview_shows_reliable_counts(self) -> None:
        labels = [metric.label for metric in self.at.sidebar.metric]
        self.assertIn("दस्तऐवज", labels)
        self.assertIn("मजकूर तुकडे", labels)

    def test_information_section_is_rendered(self) -> None:
        subheaders = [item.value for item in self.at.subheader]
        self.assertIn(app.TAB_INFO, subheaders)

    def test_crop_and_eligibility_sections_still_render(self) -> None:
        subheaders = [item.value for item in self.at.subheader]
        self.assertIn("पीक सल्ला सहाय्यक", subheaders)
        self.assertIn("शासकीय योजना पात्रता तपासणी", subheaders)


@unittest.skipIf(AppTest is None, "streamlit.testing.v1.AppTest is unavailable")
class EmptyInputValidationTests(unittest.TestCase):
    """Empty submissions must show a friendly Marathi message, not crash."""

    def test_empty_question_shows_warning(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        submit = next(button for button in at.button if button.label == app.ASK_BUTTON)

        submit.click().run()

        self.assertEqual(len(at.exception), 0)
        warnings = " ".join(item.value for item in at.warning)
        self.assertIn("प्रश्न", warnings)

    def test_empty_crop_problem_shows_warning(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        submit = next(button for button in at.button if button.label == app.CROP_ASK_BUTTON)

        submit.click().run()

        self.assertEqual(len(at.exception), 0)
        warnings = " ".join(item.value for item in at.warning)
        self.assertIn("प्रश्न किंवा समस्या", warnings)


if __name__ == "__main__":
    unittest.main()
