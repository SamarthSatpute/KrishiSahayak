"""Marathi retrieval regression tests against the REAL indexed PDF collection.

These tests guard the retrieval quality issues that were observed on the real
documents:

* the sugarcane FRP resolution (``9.pdf``) must come back for FRP questions,
  even when the question uses Marathi digits ("२०२४–२५", "१०.२५", "०.१");
* a sugarcane-harvester-subsidy question must retrieve a harvester document
  (``11.pdf`` / ``14.pdf`` / ``15.pdf``), not an unrelated onion-subsidy GR;
* an unsupported question must not be answered as if the corpus contained it.

They only exercise retrieval, so **no Ollama / language model is required**.
They are skipped automatically when the ChromaDB collection or the real PDFs
are not present (for example on a fresh checkout), so the fast unit suite keeps
working. Run everything with:

    python -m unittest discover tests
"""

import unittest
from pathlib import Path

import index_documents as idx
import rag

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
PDF_DIR = PROJECT_ROOT / "data" / "pdfs"

# The exact questions the regression suite must cover.
FRP_2024_25_QUESTION = "गाळप हंगाम २०२४–२५ साठी ऊसाचा एफआरपी दर किती आहे?"
FRP_10_25_QUESTION = "१०.२५ टक्के साखर उताऱ्यासाठी ऊसाचा दर किती?"
FRP_PRICE_STEP_QUESTION = "साखर उताऱ्यात प्रत्येक ०.१ टक्के वाढ झाल्यास दरात किती फरक पडतो?"
HARVESTER_SUBSIDY_QUESTION = "ऊस तोडणी यंत्र खरेदीसाठी अनुदान किती मिळते?"

# Wheat is not part of the indexed corpus (verified against data/processed/
# chunks.jsonl), so this question has no real evidence.
UNSUPPORTED_QUESTION = "गहू पिकाचा किमान आधारभाव (हमीभाव) किती आहे?"

FRP_DOCUMENT = "9.pdf"
HARVESTER_DOCUMENTS = {"11.pdf", "14.pdf", "15.pdf"}
MISSING_ENTITY = "गहू"
TOP_K = 5


def _real_collection_available() -> bool:
    return PDF_DIR.is_dir() and (CHROMA_DIR / "chroma.sqlite3").is_file()


@unittest.skipUnless(
    _real_collection_available(),
    "the real indexed collection (chroma_db/) is not available",
)
class RealRetrievalRegressionTests(unittest.TestCase):
    """Retrieval against the real, already-indexed Marathi PDF collection."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model_name = idx.get_embedding_model()
        try:
            cls.client = idx.make_client(CHROMA_DIR)
            cls.collection = idx.get_collection(
                cls.client, reset=False, embedding_model=cls.model_name
            )
        except idx.EmbeddingModelMismatchError as error:  # pragma: no cover
            raise unittest.SkipTest(str(error))
        if cls.collection.count() == 0:  # pragma: no cover
            raise unittest.SkipTest("collection is empty; run index_documents.py first")

        # Loaded once for the whole class (the model is cached locally).
        from sentence_transformers import SentenceTransformer

        cls.model = SentenceTransformer(cls.model_name)

    def _documents(self, question: str) -> list[str]:
        results = rag.retrieve(
            question,
            TOP_K,
            collection=self.collection,
            model=self.model,
        )
        return [item["document"] for item in results]

    def test_frp_2024_25_question_finds_the_frp_resolution(self) -> None:
        documents = self._documents(FRP_2024_25_QUESTION)
        self.assertIn(FRP_DOCUMENT, documents)
        self.assertEqual(documents[0], FRP_DOCUMENT)

    def test_frp_10_25_question_finds_the_frp_resolution(self) -> None:
        documents = self._documents(FRP_10_25_QUESTION)
        self.assertIn(FRP_DOCUMENT, documents)
        self.assertEqual(documents[0], FRP_DOCUMENT)

    def test_frp_price_step_question_finds_the_frp_resolution(self) -> None:
        documents = self._documents(FRP_PRICE_STEP_QUESTION)
        self.assertIn(FRP_DOCUMENT, documents)
        self.assertEqual(documents[0], FRP_DOCUMENT)

    def test_harvester_subsidy_question_finds_a_harvester_document(self) -> None:
        documents = self._documents(HARVESTER_SUBSIDY_QUESTION)
        self.assertTrue(
            HARVESTER_DOCUMENTS & set(documents),
            f"no harvester document in top {TOP_K}: {documents}",
        )
        # A harvester subsidy GR should be the top hit, not an onion subsidy GR.
        self.assertIn(documents[0], HARVESTER_DOCUMENTS)

    def test_unsupported_question_has_no_evidence_chunk(self) -> None:
        # Retrieval returns plausible documents, but none of them is about the
        # missing crop, so nothing here can be presented as a real answer.
        results = rag.retrieve(
            UNSUPPORTED_QUESTION,
            TOP_K,
            collection=self.collection,
            model=self.model,
        )
        self.assertTrue(results)
        for item in results:
            self.assertNotIn(MISSING_ENTITY, item["text"])


class InsufficientEvidenceBehaviourTests(unittest.TestCase):
    """The pipeline must not fabricate an answer when nothing is retrieved.

    This is the existing behaviour of ``rag.answer_question`` and does not need
    Ollama: with no evidence it returns before any language-model call.
    """

    class _EmptyCollection:
        def count(self) -> int:
            return 0

    def test_empty_retrieval_returns_the_insufficient_evidence_message(self) -> None:
        result = rag.answer_question(
            UNSUPPORTED_QUESTION,
            collection=self._EmptyCollection(),
            model=None,
        )
        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["answer"], rag.INSUFFICIENT_EVIDENCE_MESSAGE)
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
