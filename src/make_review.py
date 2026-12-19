"""Build a pre-filled faithfulness review sheet, then score it after you review it.

Step 1 (make the sheet):
    python -m src.make_review            # 8 evenly spaced questions
    python -m src.make_review 1 5 12     # or pick question numbers (1-based)

Step 2: open evaluation/faithfulness_review.csv in Excel. For every row, read
answer_claim and supporting_quote and type yes / partial / no in the
supported_yes_no_partial column. The quote is only a SUGGESTION found by word
overlap; if it does not really support the claim, fix it or mark no.

Step 3 (score it):
    python -m src.make_review --score
"""
import csv
import json
import re
import sys
from pathlib import Path

from src.generation import generate_answer
from src.retrivqal import (
    load_embedding_model,
    load_vector_database,
    retrieve_chunks,
    tokenize,
)

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "evaluation" / "eval.json"
REVIEW = ROOT / "evaluation" / "faithfulness_review.csv"
FIELDS = [
    "question", "answer_claim", "retrieved_source", "page",
    "supporting_quote", "supported_yes_no_partial", "reviewer_notes",
]
TOP_K = 3


def split_claims(answer):
    """Break an answer into one-line claims (bullets / sentences)."""
    claims = []
    for line in re.split(r"\n+", answer):
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        for part in re.split(r"(?<=[.!?])\s+", line):
            part = part.strip()
            if len(part) >= 8:
                claims.append(part)
    return claims


def best_quote(claim, chunks):
    """Find the retrieved sentence sharing the most words with the claim."""
    claim_tokens = set(tokenize(re.sub(r"\[Source \d+\]", "", claim)))
    best = (0.0, "", "", "")
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", chunk["text"]):
            sentence = " ".join(sentence.split())
            if len(sentence) < 8:
                continue
            tokens = set(tokenize(sentence))
            if not claim_tokens or not tokens:
                continue
            score = len(claim_tokens & tokens) / len(claim_tokens)
            if score > best[0]:
                best = (score, sentence[:300], meta.get("source", ""), meta.get("page", ""))
    return best


def make_sheet(picks):
    cases = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if not picks:
        step = max(1, len(cases) // 8)
        picks = list(range(1, len(cases) + 1, step))[:8]
    model = load_embedding_model()
    collection = load_vector_database()

    rows = []
    for n in picks:
        question = cases[n - 1]["question"]
        print(f"[{n}] {question}")
        chunks = retrieve_chunks(question, model, collection, top_k=TOP_K)
        answer = generate_answer(question, chunks)["answer"]
        for claim in split_claims(answer):
            score, quote, source, page = best_quote(claim, chunks)
            rows.append({
                "question": question,
                "answer_claim": claim,
                "retrieved_source": source,
                "page": page,
                "supporting_quote": quote,
                "supported_yes_no_partial": "",
                "reviewer_notes": f"auto word-overlap {score:.0%}: verify by reading",
            })
    with REVIEW.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} claims to {REVIEW}")
    print("Now fill the supported_yes_no_partial column, then run: python -m src.make_review --score")


def score_sheet():
    with REVIEW.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    counts = {"yes": 0, "partial": 0, "no": 0}
    blank = 0
    for row in rows:
        verdict = row["supported_yes_no_partial"].strip().lower()
        if verdict in counts:
            counts[verdict] += 1
        else:
            blank += 1
    total = sum(counts.values())
    if total == 0:
        print("No rows reviewed yet.")
        return
    print(f"Reviewed claims: {total} (still blank: {blank})")
    print(f"yes={counts['yes']}  partial={counts['partial']}  no={counts['no']}")
    print(f"Faithfulness (strict, yes only): {counts['yes'] / total:.1%}")
    print(f"Faithfulness (yes + half of partial): {(counts['yes'] + 0.5 * counts['partial']) / total:.1%}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--score":
        score_sheet()
    else:
        make_sheet([int(a) for a in args])