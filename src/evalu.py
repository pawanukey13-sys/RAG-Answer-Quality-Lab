"""
Evaluate retrieval evidence coverage and lexical answer coverage.

Important:
- Hit Rate@K and MRR use relevant chunks defined by expected_terms or expected_sources.
- Retrieval coverage measures expected-term coverage across all top-K retrieved chunks.
- Answer coverage is lexical overlap with expected_terms; it is NOT faithfulness.
- Faithfulness requires claim-level support review and is intentionally not fabricated here.
"""
import csv
import json
from pathlib import Path
from statistics import mean

from src.retrivqal import load_embedding_model, load_vector_database, retrieve_chunks
from src.generation import generate_answer

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "evaluation" / "eval.json"
RESULTS_PATH = ROOT / "evaluation" / "results.csv"
SUMMARY_PATH = ROOT / "evaluation" / "summary.json"
TOP_K = 3


def calculate_metrics(retrieved_chunks, expected_terms, answer, expected_sources=None):
    terms = [str(t).casefold() for t in (expected_terms or [])]
    sources = {str(s).casefold() for s in (expected_sources or [])}

    chunk_texts = [str(c.get("text", "")).casefold() for c in retrieved_chunks]
    chunk_sources = [
        str(c.get("metadata", {}).get("source", "")).casefold()
        for c in retrieved_chunks
    ]
    combined = " ".join(chunk_texts)

    found_terms = [t for t in terms if t in combined]
    retrieval_coverage = len(found_terms) / len(terms) if terms else None

    # A chunk is relevant if it contains at least one annotated expected term
    # OR its source is explicitly annotated as relevant.
    relevant_ranks = []
    for rank, (txt, src) in enumerate(zip(chunk_texts, chunk_sources), start=1):
        term_match = any(term in txt for term in terms)
        source_match = bool(sources and src in sources)
        if term_match or source_match:
            relevant_ranks.append(rank)

    hit_rate = int(bool(relevant_ranks))
    mrr = 1 / relevant_ranks[0] if relevant_ranks else 0.0

    answer_lower = str(answer).casefold()
    answer_found = [t for t in terms if t in answer_lower]
    answer_coverage = len(answer_found) / len(terms) if terms else None

    return {
        "hit_rate_at_k": hit_rate,
        "mrr": round(mrr, 4),
        "retrieval_term_coverage": round(retrieval_coverage, 4) if retrieval_coverage is not None else "",
        "answer_term_coverage": round(answer_coverage, 4) if answer_coverage is not None else "",
        "retrieved_terms": "; ".join(found_terms),
        "missing_terms": "; ".join(t for t in terms if t not in found_terms),
        "first_relevant_rank": relevant_ranks[0] if relevant_ranks else "",
        "retrieved_sources": "; ".join(dict.fromkeys(
            c.get("metadata", {}).get("source", "Unknown") for c in retrieved_chunks
        )),
    }


def run_evaluation():
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {QUESTIONS_PATH}")

    cases = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("Evaluation dataset is empty.")

    print("Loading embedding model and ChromaDB...")
    model = load_embedding_model()
    collection = load_vector_database()
    print(f"Indexed chunks: {collection.count()}")
    if collection.count() == 0:
        raise RuntimeError("ChromaDB is empty. Process the PDF collection first.")

    rows = []
    for i, case in enumerate(cases, 1):
        question = case["question"]
        print(f"\n[{i}/{len(cases)}] {question}")
        chunks = retrieve_chunks(question, model, collection, top_k=TOP_K)
        response = generate_answer(question, chunks)
        answer = response.get("answer", "")
        metrics = calculate_metrics(
            chunks, case.get("expected_terms", []), answer,
            case.get("expected_sources", [])
        )
        row = {
            "question": question,
            "answer": answer,
            **metrics,
            "faithfulness": "",  # Fill only after human claim-support review.
            "notes": case.get("notes", ""),
        }
        rows.append(row)
        print(f"Hit Rate@{TOP_K}: {metrics['hit_rate_at_k']}")
        print(f"MRR: {metrics['mrr']:.4f}")
        print(f"Retrieval term coverage: {metrics['retrieval_term_coverage']}")
        print(f"Answer term coverage: {metrics['answer_term_coverage']}")
        print("Faithfulness: NOT AUTOMATICALLY SCORED (manual review required)")

    fields = list(rows[0].keys())
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def avg(key):
        vals = [float(r[key]) for r in rows if r[key] != ""]
        return round(mean(vals), 4) if vals else None

    summary = {
        "question_count": len(rows),
        "top_k": TOP_K,
        "indexed_chunk_count": collection.count(),
        "mean_hit_rate_at_k": avg("hit_rate_at_k"),
        "mean_mrr": avg("mrr"),
        "mean_retrieval_term_coverage": avg("retrieval_term_coverage"),
        "mean_answer_term_coverage": avg("answer_term_coverage"),
        "faithfulness": "Not measured; requires manual claim-level support review.",
        "interpretation": "Lexical coverage is not semantic correctness or faithfulness."
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary:")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {RESULTS_PATH}")
    print(f"Saved: {SUMMARY_PATH}")


if __name__ == "__main__":
    run_evaluation()
