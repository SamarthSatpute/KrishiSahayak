"""Unit tests for the Streamlit UI helpers in ``app.py``.

These tests exercise only the small pure helper functions. They never start a
Streamlit server and never contact Ollama.

Run them with:

    python -m unittest discover tests
"""

import unittest
from pathlib import Path

import app

try:  # Streamlit ships its own test harness; skip if unavailable.
    from streamlit.testing.v1 import AppTest
except Exception:  # pragma: no cover - only for very old Streamlit versions
    AppTest = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ExampleQuestionsTests(unittest.TestCase):
    def test_three_examples_are_offered(self) -> None:
        self.assertEqual(len(app.EXAMPLE_QUESTIONS), 3)

    def test_examples_are_non_empty_questions(self) -> None:
        for question in app.EXAMPLE_QUESTIONS:
            with self.subTest(question=question):
                self.assertIsInstance(question, str)
                self.assertTrue(question.strip())
                self.assertTrue(question.strip().endswith("?"))


class FormatSourceLabelTests(unittest.TestCase):
    def test_document_and_chunk_without_page(self) -> None:
        label = app.format_source_label({"document": "a.txt", "chunk_index": 2})

        self.assertEqual(label, "a.txt — तुकडा 2")
        self.assertNotIn("पृष्ठ", label)

    def test_includes_page_only_when_present(self) -> None:
        label = app.format_source_label({"document": "a.pdf", "chunk_index": 1, "page": 4})

        self.assertIn("a.pdf", label)
        self.assertIn("तुकडा 1", label)
        self.assertIn("पृष्ठ 4", label)

    def test_missing_document_uses_unknown(self) -> None:
        self.assertEqual(app.format_source_label({"chunk_index": 0}), "अज्ञात — तुकडा 0")

    def test_no_metadata_returns_unknown(self) -> None:
        self.assertEqual(app.format_source_label({}), "अज्ञात")

    def test_build_source_labels(self) -> None:
        labels = app.build_source_labels(
            [
                {"document": "a.txt", "chunk_index": 0},
                {"document": "b.pdf", "chunk_index": 1, "page": 2},
            ]
        )

        self.assertEqual(labels, ["a.txt — तुकडा 0", "b.pdf — तुकडा 1, पृष्ठ 2"])

    def test_build_source_labels_handles_empty_list(self) -> None:
        self.assertEqual(app.build_source_labels([]), [])


class DisclaimerTests(unittest.TestCase):
    def test_disclaimer_mentions_fictional_samples_and_official_guidance(self) -> None:
        text = app.DISCLAIMER

        self.assertIn("काल्पनिक", text)
        self.assertIn("अधिकृत", text)

    def test_crop_disclaimer_mentions_fictional_documents(self) -> None:
        text = app.CROP_DISCLAIMER

        self.assertIn("काल्पनिक", text)
        self.assertIn("कृषी", text)

    def test_eligibility_disclaimer_is_preliminary_and_not_official(self) -> None:
        text = app.ELIGIBILITY_DISCLAIMER

        self.assertIn("प्राथमिक", text)
        self.assertIn("अधिकृत पात्रता", text)
        self.assertIn("काल्पनिक", text)


@unittest.skipIf(AppTest is None, "streamlit.testing.v1.AppTest is unavailable")
class AppRenderTests(unittest.TestCase):
    """Render the page with Streamlit's harness (no server, no LLM call)."""

    def test_page_renders_without_error(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.title[0].value, app.PAGE_TITLE)

        button_labels = [button.label for button in at.button]
        for example in app.EXAMPLE_QUESTIONS:
            with self.subTest(example=example):
                self.assertIn(example, button_labels)
        self.assertIn(app.ASK_BUTTON, button_labels)

        self.assertTrue(
            any("काल्पनिक" in warning.value for warning in at.warning),
            msg="the fictional-samples disclaimer should be visible",
        )


@unittest.skipIf(AppTest is None, "streamlit.testing.v1.AppTest is unavailable")
class NewFeatureRenderTests(unittest.TestCase):
    """Check that the two new feature sections render (no server, no LLM call)."""

    def test_crop_and_eligibility_sections_render(self) -> None:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()

        self.assertEqual(len(at.exception), 0)

        subheaders = [item.value for item in at.subheader]
        self.assertIn("पीक सल्ला सहाय्यक", subheaders)
        self.assertIn("शासकीय योजना पात्रता तपासणी", subheaders)

        button_labels = [button.label for button in at.button]
        self.assertIn(app.CROP_ASK_BUTTON, button_labels)
        self.assertIn(app.ELIGIBILITY_BUTTON, button_labels)
        for example in app.features.CROP_EXAMPLE_QUESTIONS:
            with self.subTest(example=example):
                self.assertIn(example, button_labels)

        selectbox_labels = [box.label for box in at.selectbox]
        for label in ("पीक", "वाढीची अवस्था", "योजना", "शेतकरी वर्ग"):
            with self.subTest(label=label):
                self.assertIn(label, selectbox_labels)

    def test_crop_example_questions_are_three_or_four(self) -> None:
        count = len(app.features.CROP_EXAMPLE_QUESTIONS)
        self.assertGreaterEqual(count, 3)
        self.assertLessEqual(count, 4)


if __name__ == "__main__":
    unittest.main()
