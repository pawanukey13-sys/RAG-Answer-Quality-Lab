
import json
import csv
from pathlib import Path
from statistics import mean

from src.retrivqal import (
    load_embedding_model,
    load_vector_database,
    retrieve_chunks
)

from src.generation import generate_answer


def calculate_metrics(retrieved_chunks, expected_terms, answer, top_k):
    """
    Calculate retrieval and answer coverage metrics.
    """

    expected_terms = [
        term.lower() for term in expected_terms
    ]

    # Collect retrieved text
    retrieved_texts = [
        chunk["text"].lower()
        for chunk in retrieved_chunks
    ]

    combined_text = " ".join(retrieved_texts)

    # Check which expected terms were retrieved
    found_terms = [
        term for term in expected_terms
        if term in combined_text
    ]

    retrieval_coverage = (
        len(found_terms) / len(expected_terms)
        if expected_terms else 0
    )

    # Find the rank of the first fully relevant chunk
    relevant_ranks = []

    for rank, text in enumerate(retrieved_texts, start=1):
        if all(term in text for term in expected_terms):
            relevant_ranks.append(rank)

    # Hit Rate@K: Did we retrieve the expected evidence?
    hit_rate = int(bool(relevant_ranks))

    # MRR: Reciprocal rank of the first relevant chunk
    mrr = (
        1 / relevant_ranks[0]
        if relevant_ranks else 0
    )

    # Check expected terms in generated answer
    answer_lower = answer.lower()

    answer_found_terms = [
        term for term in expected_terms
        if term in answer_lower
    ]

    answer_coverage = (
        len(answer_found_terms) / len(expected_terms)
        if expected_terms else 0
    )

    return {
        "hit_rate": hit_rate,
        "mrr": mrr,
        "retrieval_coverage": retrieval_coverage,
        "answer_coverage": answer_coverage,
        "retrieved_terms": ", ".join(found_terms),
        "missing_terms": ", ".join(
            term for term in expected_terms
            if term not in found_terms
        )
    }


def run_evaluation():

    # Step 1: Load test questions
    questions_path = Path("evaluation/eval.json")

    with open(questions_path, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    # Step 2: Load models and database once
    print("Loading embedding model...")
    model = load_embedding_model()

    collection = load_vector_database()

    print("Total database chunks:", collection.count())

    results = []

    # Step 3: Evaluate every test question
    for index, test_case in enumerate(test_cases, start=1):

        query = test_case["question"]
        expected_terms = test_case["expected_terms"]

        print(f"\n{'=' * 50}")
        print(f"Test Case {index}: {query}")

        # Retrieve relevant document chunks
        retrieved_chunks = retrieve_chunks(
            query,
            model,
            collection,
            top_k=3
        )

        # Generate an answer using retrieved context
        response = generate_answer(
            query,
            retrieved_chunks
        )

        answer = response["answer"]

        # Calculate metrics
        metrics = calculate_metrics(
            retrieved_chunks,
            expected_terms,
            answer,
            top_k=3
        )

        print("\nGenerated Answer:")
        print(answer)

        print("\nEvaluation Metrics:")
        print(f"Hit Rate@3: {metrics['hit_rate']}")
        print(f"MRR: {metrics['mrr']:.2f}")
        print(
            f"Retrieval Coverage: "
            f"{metrics['retrieval_coverage']:.2%}"
        )
        print(
            f"Answer Coverage: "
            f"{metrics['answer_coverage']:.2%}"
        )

        results.append({
            "question": query,
            "answer": answer,
            **metrics
        })

    # Step 4: Calculate average metrics
    print(f"\n{'=' * 50}")
    print("OVERALL EVALUATION RESULTS")

    average_hit_rate = mean(
        result["hit_rate"] for result in results
    )

    average_mrr = mean(
        result["mrr"] for result in results
    )

    average_retrieval_coverage = mean(
        result["retrieval_coverage"] for result in results
    )

    average_answer_coverage = mean(
        result["answer_coverage"] for result in results
    )

    print(f"Average Hit Rate@3: {average_hit_rate:.2%}")
    print(f"Average MRR: {average_mrr:.2f}")
    print(
        f"Average Retrieval Coverage: "
        f"{average_retrieval_coverage:.2%}"
    )
    print(
        f"Average Answer Coverage: "
        f"{average_answer_coverage:.2%}"
    )

    # Step 5: Save results to CSV
    output_path = Path("evaluation/results.csv")

    fieldnames = [
        "question",
        "answer",
        "hit_rate",
        "mrr",
        "retrieval_coverage",
        "answer_coverage",
        "retrieved_terms",
        "missing_terms"
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    run_evaluation()
