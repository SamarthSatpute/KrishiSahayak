"""Unit tests for the transparent query-normalization + reranking helpers.

These exercise plain data only: no embedding model and no ChromaDB, so they run
fast and always. The behaviour they lock in is what lets a Marathi question with
Marathi digits ("१०.२५") match a PDF that uses ASCII digits ("10.25").

Run them with:

    python -m unittest discover tests
"""

import unittest

import index_documents as idx


class NormalizeQueryTests(unittest.TestCase):
    def test_marathi_digits_become_ascii(self) -> None:
        self.assertEqual(idx.normalize_query("२०२४"), "2024")
        self.assertEqual(idx.normalize_query("१०.२५"), "10.25")
        self.assertEqual(idx.normalize_query("०.१"), "0.1")

    def test_dotted_marathi_acronym_is_merged(self) -> None:
        self.assertEqual(idx.normalize_query("एफ.आर.पी."), "एफआरपी")

    def test_numeric_decimals_keep_their_dot(self) -> None:
        # Only dots *between Devanagari letters* are removed.
        self.assertEqual(idx.normalize_query("10.25"), "10.25")

    def test_en_dash_becomes_hyphen(self) -> None:
        self.assertEqual(idx.normalize_query("२०२४–२५"), "2024-25")

    def test_empty_question_is_safe(self) -> None:
        self.assertEqual(idx.normalize_query(""), "")


class QueryTermsTests(unittest.TestCase):
    def test_drops_stopwords_and_keeps_content_words(self) -> None:
        terms = idx.query_terms(
            "गाळप हंगाम २०२४–२५ साठी ऊसाचा एफआरपी दर किती आहे?"
        )
        for expected in ("गाळप", "हंगाम", "2024", "एफआरपी", "दर"):
            self.assertIn(expected, terms)
        for stopword in ("किती", "आहे", "साठी"):
            self.assertNotIn(stopword, terms)

    def test_terms_are_unique(self) -> None:
        terms = idx.query_terms("ऊस ऊस ऊस दर")
        self.assertEqual(terms.count("ऊस"), 1)

    def test_empty_question_has_no_terms(self) -> None:
        self.assertEqual(idx.query_terms(""), [])


class LexicalOverlapTests(unittest.TestCase):
    def test_all_terms_present_gives_one(self) -> None:
        terms = ["ऊस", "तोडणी", "यंत्र"]
        self.assertEqual(idx.lexical_overlap(terms, "ऊस तोडणी यंत्र अनुदान"), 1.0)

    def test_half_the_terms_present(self) -> None:
        self.assertEqual(idx.lexical_overlap(["ऊस", "तोडणी"], "फक्त ऊस आहे"), 0.5)

    def test_substring_matches_inflected_forms(self) -> None:
        # The question's "खरेदी" must match the document's "खरेदीसाठी".
        self.assertEqual(
            idx.lexical_overlap(["खरेदी"], "यंत्र खरेदीसाठी अनुदान"), 1.0
        )

    def test_marathi_digits_match_ascii_digits(self) -> None:
        self.assertEqual(idx.lexical_overlap(["10", "25"], "उतारा 10.25 %"), 1.0)

    def test_no_terms_is_zero(self) -> None:
        self.assertEqual(idx.lexical_overlap([], "anything"), 0.0)


class RerankMatchesTests(unittest.TestCase):
    def _match(self, document: str, similarity: float, text: str) -> dict:
        return {
            "document": document,
            "similarity": similarity,
            "distance": 1 - similarity,
            "text": text,
        }

    def test_lexical_boost_lifts_a_lower_similarity_chunk(self) -> None:
        matches = [
            self._match("generic.pdf", 0.60, "सामान्य माहिती"),
            self._match("harvester.pdf", 0.50, "ऊस तोडणी यंत्र अनुदान खरेदी"),
        ]
        ranked = idx.rerank_matches(
            matches, "ऊस तोडणी यंत्र खरेदी अनुदान किती?", top_k=2
        )
        self.assertEqual(ranked[0]["document"], "harvester.pdf")

    def test_returns_at_most_top_k(self) -> None:
        matches = [self._match(f"d{i}.pdf", 0.5, "text") for i in range(10)]
        self.assertEqual(len(idx.rerank_matches(matches, "text", top_k=3)), 3)

    def test_records_scores_on_each_match(self) -> None:
        ranked = idx.rerank_matches([self._match("a.pdf", 0.5, "ऊस दर")], "ऊस दर", top_k=1)
        self.assertIn("lexical_score", ranked[0])
        self.assertIn("rerank_score", ranked[0])

    def test_ties_keep_the_vector_order(self) -> None:
        matches = [self._match("a.pdf", 0.5, "x"), self._match("b.pdf", 0.5, "y")]
        ranked = idx.rerank_matches(matches, "zzz", top_k=2)
        self.assertEqual([m["document"] for m in ranked], ["a.pdf", "b.pdf"])


if __name__ == "__main__":
    unittest.main()
