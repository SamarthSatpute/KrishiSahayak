"""Offline retrieval evaluation for KrishiSahayak (no language model needed).

Runs the retrieval stage only (embedding search + the transparent reranking in
``index_documents``) for every question in ``tests/evaluation_questions.json``
against the real ChromaDB collection and reports:

* the top-k source documents retrieved for each question,
* whether an expected source document was retrieved (and at which rank),
* whether an expected page was among the hits (when a page label exists),
* the labels that still need manual review, and
* an overall hit@k summary.

It never calls Ollama and never generates an answer, so it is safe to run
offline. The console table is pure ASCII (Windows consoles cannot print
Devanagari); the JSON report is UTF-8 and contains the full Marathi questions.

Usage (from the project root):

    .venv\\Scripts\\python.exe tests\\evaluate_retrieval.py
    .venv\\Scripts\\python.exe tests\\evaluate_retrieval.py --top-k 8 --out report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import index_documents as idx  # noqa: E402  (import after sys.path change)
import rag  # noqa: E402

DEFAULT_QUESTIONS = PROJECT_ROOT / "tests" / "evaluation_questions.json"
DEFAULT_OUT = PROJECT_ROOT / "evaluation_report.json"


def load_questions(path: Path) -> list[dict]:
    """Read the evaluation questions (a JSON list or an object with 'questions')."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        questions = data.get("questions", [])
    else:
        questions = data
    if not isinstance(questions, list):
        raise ValueError(
            "evaluation questions must be a JSON list or an object with a "
            "'questions' list"
        )
    return questions


def evaluate(questions: list[dict], collection, model, top_k: int) -> list[dict]:
    rows: list[dict] = []
    for question in questions:
        results = rag.retrieve(
            question["question"], top_k, collection=collection, model=model
        )
        retrieved = [
            {"document": r["document"], "page": r["page"], "distance": r["distance"]}
            for r in results
        ]

        expected = list(question.get("expected_documents") or [])
        expected_pages = list(question.get("expected_pages") or [])
        expect_evidence = bool(question.get("expect_evidence", bool(expected)))

        hit: bool | None = None
        rank: int | None = None
        page_hit: bool | None = None
        if expect_evidence and expected:
            hit = False
            for position, item in enumerate(retrieved, start=1):
                if item["document"] in expected:
                    hit = True
                    rank = position
                    break
            if expected_pages:
                page_hit = any(
                    item["document"] in expected and item["page"] in expected_pages
                    for item in retrieved
                )

        rows.append(
            {
                "id": question["id"],
                "category": question.get("category", ""),
                "question": question["question"],
                "expected_documents": expected,
                "expected_pages": expected_pages,
                "expect_evidence": expect_evidence,
                "notes": question.get("notes", ""),
                "needs_manual_review": bool(question.get("needs_manual_review", False)),
                "retrieved": retrieved,
                "hit": hit,
                "rank": rank,
                "page_hit": page_hit,
            }
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    evidence = [r for r in rows if r["expect_evidence"]]
    unsupported = [r for r in rows if not r["expect_evidence"]]
    hits = [r for r in evidence if r["hit"]]
    page_checked = [r for r in evidence if r["page_hit"] is not None]
    page_hits = [r for r in page_checked if r["page_hit"]]
    return {
        "total_questions": len(rows),
        "evidence_questions": len(evidence),
        "evidence_retrieved": len(hits),
        "hit_rate": (len(hits) / len(evidence)) if evidence else 0.0,
        "pages_checked": len(page_checked),
        "pages_matched": len(page_hits),
        "unsupported_questions": len(unsupported),
        "missing": [
            {
                "id": r["id"],
                "expected_documents": r["expected_documents"],
                "retrieved_documents": [x["document"] for x in r["retrieved"]],
            }
            for r in evidence
            if not r["hit"]
        ],
        "manual_review": [
            {"id": r["id"], "category": r["category"], "notes": r["notes"]}
            for r in rows
            if r["needs_manual_review"]
        ],
    }


def print_table(rows: list[dict]) -> None:
    header = (
        f"{'QID':<8} {'CATEGORY':<28} {'HIT':<4} {'RANK':<5} "
        f"{'EXPECTED':<22} RETRIEVED"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        if not row["expect_evidence"]:
            hit, rank = "n/a", "-"
        else:
            hit = "yes" if row["hit"] else "NO"
            rank = str(row["rank"]) if row["rank"] else "-"
        expected = ",".join(row["expected_documents"]) or "(none expected)"
        retrieved = ",".join(item["document"] for item in row["retrieved"]) or "(none)"
        print(
            f"{row['id']:<8} {row['category']:<28} {hit:<4} {rank:<5} "
            f"{expected:<22} {retrieved}"
        )


def print_summary(summary: dict, top_k: int) -> None:
    print()
    if summary["missing"]:
        print("MISSING EXPECTED SOURCE:")
        for miss in summary["missing"]:
            print(
                f"  - {miss['id']}: expected {miss['expected_documents']} "
                f"| got {miss['retrieved_documents']}"
            )
    else:
        print("MISSING EXPECTED SOURCE: none")

    print(
        f"\nhit@{top_k}: {summary['evidence_retrieved']}/"
        f"{summary['evidence_questions']} ({summary['hit_rate']:.0%})"
    )
    print(f"unsupported questions (no source expected): {summary['unsupported_questions']}")
    print(
        f"page labels checked: {summary['pages_checked']} "
        f"(matched {summary['pages_matched']})"
    )
    print(f"labels needing manual review: {len(summary['manual_review'])}")
    for item in summary["manual_review"]:
        print(f"  - {item['id']} ({item['category']})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate KrishiSahayak retrieval against the labelled questions."
    )
    parser.add_argument(
        "--questions",
        default=str(DEFAULT_QUESTIONS),
        help="evaluation questions JSON (default: tests/evaluation_questions.json)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="results per question (default: the 'top_k' field, else 5)",
    )
    parser.add_argument(
        "--chroma-dir",
        default=str(PROJECT_ROOT / idx.DEFAULT_CHROMA_DIR),
        help="local ChromaDB folder (default: chroma_db)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="embedding model (default: EMBEDDING_MODEL env var or the default model)",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help="path of the JSON report (default: evaluation_report.json)",
    )
    args = parser.parse_args(argv)

    questions_path = Path(args.questions)
    questions = load_questions(questions_path)

    top_k = args.top_k
    if top_k is None:
        data = json.loads(questions_path.read_text(encoding="utf-8"))
        top_k = data.get("top_k", idx.DEFAULT_TOP_K) if isinstance(data, dict) else idx.DEFAULT_TOP_K

    model_name = args.model or idx.get_embedding_model()

    print("KrishiSahayak retrieval evaluation")
    print(f"questions : {questions_path} ({len(questions)} questions)")
    print(f"chroma_db : {args.chroma_dir}")
    print(f"model     : {model_name}")
    print(f"top-k     : {top_k}")
    print()

    client = idx.make_client(args.chroma_dir)
    try:
        collection = idx.get_collection(client, reset=False, embedding_model=model_name)
    except idx.EmbeddingModelMismatchError as error:
        print(f"ERROR: {error}")
        return 2
    if collection.count() == 0:
        print("ERROR: the collection is empty. Run: python index_documents.py")
        return 2

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    rows = evaluate(questions, collection, model, top_k)
    summary = summarize(rows)

    print_table(rows)
    print_summary(summary, top_k)

    report = {
        "questions_file": str(questions_path),
        "chroma_dir": str(args.chroma_dir),
        "embedding_model": model_name,
        "top_k": top_k,
        "collection_count": collection.count(),
        "summary": summary,
        "results": rows,
    }
    out_path = Path(args.out)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nJSON report written to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
