"""Small end-to-end test for KrishiSahayak indexing and search (Day 3).

It does three things:

  1. indexes the sample chunks into the local ChromaDB collection,
  2. indexes them a second time to show the collection is not duplicated,
  3. searches for a question and prints the top matches.

Run it from the project folder with:

    python tests/test_search.py
"""

import sys
from pathlib import Path

# Make the project root importable when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import index_documents as idx  # noqa: E402  (import after sys.path change)
from sentence_transformers import SentenceTransformer  # noqa: E402

CHUNKS_FILE = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
QUESTION = "सोयाबीन उत्पादक शेतकऱ्यांसाठी अर्थसहाय्याची गणना कशी केली होती?"


def main() -> int:
    print("Loading chunks and embedding model...")
    chunks, skipped, problems = idx.load_chunks(CHUNKS_FILE)
    print(f"Loaded {len(chunks)} chunk(s); skipped {skipped}.")
    for problem in problems:
        print(f"  - {problem}")

    client = idx.make_client(CHROMA_DIR)
    collection = idx.get_collection(client, reset=False, embedding_model=idx.get_embedding_model())
    model = SentenceTransformer(idx.get_embedding_model())

    print("\nFirst indexing run...")
    idx.index_chunks(chunks, collection, model)
    count_after_first = collection.count()
    print(f"Collection count: {count_after_first}")

    print("\nSecond indexing run (idempotency check)...")
    idx.index_chunks(chunks, collection, model)
    count_after_second = collection.count()
    print(f"Collection count: {count_after_second}")

    if count_after_first != count_after_second:
        print("FAIL: a second run changed the number of records (duplicates!).")
        return 1
    print("PASS: re-indexing created no duplicates.")

    print(f"\nSearching for: {QUESTION}")
    matches = idx.search(collection, model, QUESTION, top_k=5)
    idx.print_search_results(QUESTION, matches)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
