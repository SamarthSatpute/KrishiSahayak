"""Unit tests for the Crop Advisory and Scheme Eligibility logic.

These tests never start a Streamlit server and never contact Ollama. The RAG
pipeline calls (``rag.retrieve`` / ``rag.ask_ollama`` / ``rag.answer_question``)
are mocked, so the tests run fully offline.

Run them with:

    python -m unittest discover tests
"""

import json
import unittest
from unittest import mock

import features


def make_chunk(
    document: str = "scheme.txt",
    page=None,
    chunk_index: int = 0,
    distance: float = 0.2,
    text: str = "Small farmers with up to 2 hectares are eligible.",
) -> dict:
    """Build one retrieved chunk with the same shape ``rag.retrieve`` returns."""
    return {
        "text": text,
        "document": document,
        "page": page,
        "chunk_index": chunk_index,
        "distance": distance,
    }


# ---------------------------------------------------------------------------
# Feature A - Crop Advisory
# ---------------------------------------------------------------------------

class BuildCropAdvisoryQuestionTests(unittest.TestCase):
    def test_includes_crop_stage_and_problem(self) -> None:
        question = features.build_crop_advisory_question(
            "Cotton", "Sowing", "When should I sow?"
        )
        self.assertIn("Cotton", question)
        self.assertIn("वाढीची अवस्था: Sowing", question)
        self.assertIn("When should I sow?", question)

    def test_not_sure_stage_is_omitted(self) -> None:
        question = features.build_crop_advisory_question("Onion", "Not sure", "Any tips?")
        self.assertNotIn("वाढीची अवस्था", question)
        self.assertIn("Onion", question)

    def test_not_sure_in_marathi_is_also_omitted(self) -> None:
        question = features.build_crop_advisory_question(
            "कांदा", features.NOT_SURE, "कोणती काळजी घ्यावी?"
        )
        self.assertNotIn("वाढीची अवस्था", question)
        self.assertIn("कांदा", question)

    def test_empty_problem_raises(self) -> None:
        with self.assertRaises(ValueError):
            features.build_crop_advisory_question("Cotton", "Sowing", "   ")


class AdviseCropTests(unittest.TestCase):
    def test_calls_rag_with_focused_question(self) -> None:
        fake_result = {
            "question": "focused",
            "answer": "an answer",
            "sources": [],
            "insufficient_evidence": False,
        }
        with mock.patch("rag.answer_question", return_value=fake_result) as answer:
            result = features.advise_crop(
                "Soybean",
                "Flowering or reproductive stage",
                "The pods are small.",
                top_k=3,
            )

        self.assertEqual(result, fake_result)
        asked_question = answer.call_args.args[0]
        self.assertIn("Soybean", asked_question)
        self.assertIn("Flowering or reproductive stage", asked_question)
        self.assertEqual(answer.call_args.kwargs.get("top_k"), 3)

    def test_passes_collection_and_model_through(self) -> None:
        with mock.patch("rag.answer_question", return_value={}) as answer:
            features.advise_crop(
                "Cotton", "Sowing", "Help", collection="COL", model="MODEL"
            )
        self.assertEqual(answer.call_args.kwargs.get("collection"), "COL")
        self.assertEqual(answer.call_args.kwargs.get("model"), "MODEL")

    def test_empty_problem_does_not_call_rag(self) -> None:
        with mock.patch("rag.answer_question") as answer:
            with self.assertRaises(ValueError):
                features.advise_crop("Cotton", "Sowing", "")
            answer.assert_not_called()

    def test_insufficient_evidence_is_preserved(self) -> None:
        fake_result = {
            "question": "focused",
            "answer": "not enough info",
            "sources": [],
            "insufficient_evidence": True,
        }
        with mock.patch("rag.answer_question", return_value=fake_result):
            result = features.advise_crop("Cotton", "Sowing", "Unknown thing?")
        self.assertTrue(result["insufficient_evidence"])


# ---------------------------------------------------------------------------
# Helpers shared by the eligibility tests
# ---------------------------------------------------------------------------

class ParseJsonObjectTests(unittest.TestCase):
    def test_plain_object(self) -> None:
        self.assertEqual(features.parse_json_object('{"a": 1}'), {"a": 1})

    def test_fenced_object(self) -> None:
        text = '```json\n{"a": 1}\n```'
        self.assertEqual(features.parse_json_object(text), {"a": 1})

    def test_object_with_surrounding_text(self) -> None:
        text = 'Sure! {"a": 1} Hope that helps.'
        self.assertEqual(features.parse_json_object(text), {"a": 1})

    def test_invalid_returns_none(self) -> None:
        self.assertIsNone(features.parse_json_object("not json"))
        self.assertIsNone(features.parse_json_object(""))
        self.assertIsNone(features.parse_json_object(None))

    def test_json_list_is_not_an_object(self) -> None:
        self.assertIsNone(features.parse_json_object("[1, 2]"))


class SourcesFromNumbersTests(unittest.TestCase):
    def test_valid_numbers_map_to_real_metadata(self) -> None:
        retrieved = [
            make_chunk(document="a.pdf", page=2, chunk_index=1),
            make_chunk(document="b.txt", chunk_index=4),
        ]
        sources = features.sources_from_numbers([1, 2], retrieved)
        self.assertEqual(sources[0]["document"], "a.pdf")
        self.assertEqual(sources[0]["page"], 2)
        self.assertEqual(sources[1]["document"], "b.txt")
        self.assertNotIn("page", sources[1])

    def test_out_of_range_numbers_are_dropped(self) -> None:
        retrieved = [make_chunk(document="a.txt")]
        self.assertEqual(features.sources_from_numbers([2, 0, -1, 99], retrieved), [])

    def test_string_numbers_are_accepted(self) -> None:
        retrieved = [make_chunk(document="a.txt")]
        sources = features.sources_from_numbers(["1"], retrieved)
        self.assertEqual(len(sources), 1)

    def test_duplicates_are_removed(self) -> None:
        retrieved = [make_chunk(document="a.txt")]
        sources = features.sources_from_numbers([1, 1, 1], retrieved)
        self.assertEqual(len(sources), 1)


class BuildAnswersTests(unittest.TestCase):
    def test_keeps_provided_values(self) -> None:
        answers = features.build_answers(
            state="Maharashtra",
            district="Pune",
            landholding="1.5 hectares",
            category="Small / marginal",
            other="",
        )
        self.assertEqual(answers["State"], "Maharashtra")
        self.assertEqual(answers["District"], "Pune")
        self.assertEqual(answers["Landholding"], "1.5 hectares")
        self.assertEqual(answers["Farmer category"], "Small / marginal")
        self.assertNotIn("Other details", answers)

    def test_drops_empty_and_unknown_values(self) -> None:
        answers = features.build_answers(
            state="",
            district="   ",
            landholding="not sure",
            category="Not sure",
            other="n/a",
        )
        self.assertEqual(answers, {})


class FictionalMarkerTests(unittest.TestCase):
    def test_detects_markers(self) -> None:
        self.assertTrue(features.is_fictional_text("This is a FICTIONAL sample document."))
        self.assertTrue(features.is_fictional_text("FOR TESTING ONLY"))

    def test_real_text_is_not_fictional(self) -> None:
        self.assertFalse(features.is_fictional_text("Official government scheme."))

    def test_any_fictional_sources(self) -> None:
        retrieved = [make_chunk(text="normal"), make_chunk(text="fictional sample")]
        self.assertTrue(features.any_fictional_sources(retrieved))
        self.assertFalse(features.any_fictional_sources([make_chunk(text="normal")]))


# ---------------------------------------------------------------------------
# Feature B - Eligibility checking
# ---------------------------------------------------------------------------

def make_llm_reply(criteria: list, note: str = "") -> str:
    return json.dumps({"criteria": criteria, "note": note})


class AssessEligibilityTests(unittest.TestCase):
    def run_check(self, retrieved, reply, answers=None):
        answers = answers if answers is not None else {"Landholding": "1 hectare"}
        with mock.patch("rag.retrieve", return_value=retrieved), \
                mock.patch("rag.ask_ollama", return_value=reply) as ask:
            result = features.assess_eligibility("Test Scheme", answers)
        return result, ask

    # -- criteria classification ------------------------------------------

    def test_criterion_satisfied(self) -> None:
        retrieved = [make_chunk(document="scheme.txt", chunk_index=0)]
        reply = make_llm_reply([
            {"criterion": "Owns up to 2 hectares", "status": "satisfied",
             "explanation": "Applicant has 1 hectare", "sources": [1]},
        ])
        result, _ = self.run_check(retrieved, reply)
        self.assertFalse(result["insufficient_information"])
        self.assertEqual(len(result["satisfied"]), 1)
        self.assertEqual(result["satisfied"][0]["criterion"], "Owns up to 2 hectares")

    def test_criterion_not_satisfied(self) -> None:
        retrieved = [make_chunk()]
        reply = make_llm_reply([
            {"criterion": "Owns more than 5 hectares", "status": "not_satisfied",
             "explanation": "Applicant has 1 hectare", "sources": [1]},
        ])
        result, _ = self.run_check(retrieved, reply)
        self.assertEqual(len(result["not_satisfied"]), 1)
        self.assertEqual(result["satisfied"], [])

    def test_criterion_unverified(self) -> None:
        retrieved = [make_chunk()]
        reply = make_llm_reply([
            {"criterion": "Must live in a drought-prone district",
             "status": "unverified", "explanation": "District not provided",
             "sources": [1]},
        ])
        result, _ = self.run_check(retrieved, reply)
        self.assertEqual(len(result["unverified"]), 1)

    def test_unknown_status_becomes_unverified(self) -> None:
        retrieved = [make_chunk()]
        reply = make_llm_reply([
            {"criterion": "Some rule", "status": "maybe", "explanation": "",
             "sources": [1]},
        ])
        result, _ = self.run_check(retrieved, reply)
        self.assertEqual(len(result["unverified"]), 1)

    # -- grounding / no fabrication ---------------------------------------

    def test_ungrounded_criterion_is_dropped(self) -> None:
        retrieved = [make_chunk()]
        reply = make_llm_reply([
            {"criterion": "Invented rule", "status": "satisfied",
             "explanation": "no source", "sources": [99]},
        ])
        result, _ = self.run_check(retrieved, reply)
        # The only criterion had no valid source, so nothing is shown.
        self.assertTrue(result["insufficient_information"])
        self.assertEqual(result["satisfied"], [])

    def test_empty_criteria_is_insufficient(self) -> None:
        retrieved = [make_chunk()]
        reply = make_llm_reply([])
        result, _ = self.run_check(retrieved, reply)
        self.assertTrue(result["insufficient_information"])
        self.assertIn("पुरेशी माहिती", result["message"])

    def test_no_documents_skips_llm(self) -> None:
        with mock.patch("rag.retrieve", return_value=[]), \
                mock.patch("rag.ask_ollama") as ask:
            result = features.assess_eligibility("Test Scheme", {})
        self.assertTrue(result["insufficient_information"])
        self.assertIn("आढळले नाहीत", result["message"])
        ask.assert_not_called()

    def test_unreadable_reply_is_insufficient(self) -> None:
        retrieved = [make_chunk()]
        result, _ = self.run_check(retrieved, "sorry, I cannot help")
        self.assertTrue(result["insufficient_information"])
        self.assertEqual(result["satisfied"], [])

    # -- source attribution ------------------------------------------------

    def test_source_attribution_uses_real_metadata(self) -> None:
        retrieved = [make_chunk(document="rules.pdf", page=3, chunk_index=7, distance=0.11)]
        reply = make_llm_reply([
            {"criterion": "Rule", "status": "satisfied", "explanation": "ok",
             "sources": [1]},
        ])
        result, _ = self.run_check(retrieved, reply)
        source = result["satisfied"][0]["sources"][0]
        self.assertEqual(source["document"], "rules.pdf")
        self.assertEqual(source["page"], 3)
        self.assertEqual(source["chunk_index"], 7)

    def test_retrieved_sources_are_included(self) -> None:
        retrieved = [make_chunk(document="a.txt"), make_chunk(document="b.txt", chunk_index=1)]
        reply = make_llm_reply([
            {"criterion": "Rule", "status": "satisfied", "explanation": "", "sources": [1]},
        ])
        result, _ = self.run_check(retrieved, reply)
        self.assertEqual(len(result["retrieved_sources"]), 2)

    # -- safety / wording --------------------------------------------------

    def test_result_is_marked_preliminary(self) -> None:
        retrieved = [make_chunk()]
        reply = make_llm_reply([
            {"criterion": "Rule", "status": "satisfied", "explanation": "", "sources": [1]},
        ])
        result, _ = self.run_check(retrieved, reply)
        self.assertTrue(result["preliminary"])

    def test_no_official_eligibility_verdict_key(self) -> None:
        retrieved = [make_chunk()]
        reply = make_llm_reply([
            {"criterion": "Rule", "status": "satisfied", "explanation": "", "sources": [1]},
        ])
        result, _ = self.run_check(retrieved, reply)
        for forbidden in ("eligible", "approved", "selected", "guaranteed"):
            self.assertNotIn(forbidden, result)

    def test_answers_are_echoed_back(self) -> None:
        retrieved = [make_chunk()]
        reply = make_llm_reply([
            {"criterion": "Rule", "status": "unverified", "explanation": "", "sources": [1]},
        ])
        answers = {"State": "Maharashtra", "Landholding": "1 hectare"}
        result, _ = self.run_check(retrieved, reply, answers=answers)
        self.assertEqual(result["answers"], answers)

    def test_empty_answers_are_allowed(self) -> None:
        retrieved = [make_chunk()]
        reply = make_llm_reply([
            {"criterion": "Rule", "status": "unverified", "explanation": "", "sources": [1]},
        ])
        result, _ = self.run_check(retrieved, reply, answers={})
        self.assertFalse(result["insufficient_information"])
        self.assertEqual(result["answers"], {})

    def test_fictional_sources_are_flagged(self) -> None:
        retrieved = [make_chunk(text="SAMPLE DOCUMENT - FOR TESTING ONLY, fictional")]
        reply = make_llm_reply([
            {"criterion": "Rule", "status": "satisfied", "explanation": "", "sources": [1]},
        ])
        result, _ = self.run_check(retrieved, reply)
        self.assertTrue(result["fictional_sources"])

    def test_llm_is_asked_for_json(self) -> None:
        retrieved = [make_chunk()]
        reply = make_llm_reply([
            {"criterion": "Rule", "status": "satisfied", "explanation": "", "sources": [1]},
        ])
        _, ask = self.run_check(retrieved, reply)
        self.assertTrue(ask.call_args.kwargs.get("json_mode"))


if __name__ == "__main__":
    unittest.main()
