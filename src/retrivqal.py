# from pathlib import Path
# from sentence_transformers import SentenceTransformer

# from src.vectorDB import get_collection

# MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# def load_embedding_model():
#     model_cache = Path("model_cache")
#     model_cache.mkdir(parents=True, exist_ok=True)
#     return SentenceTransformer(MODEL_NAME, device="cpu", cache_folder=str(model_cache))


# def load_vector_database():
#     """Connect to the index (creates an empty one on first run)."""
#     return get_collection()


# def retrieve_chunks(query, model, collection, top_k=6, max_distance=None):
#     """
#     Return the top_k most similar chunks across ALL indexed documents.
#     max_distance (cosine, 0..2) drops weak matches; e.g. 0.8. None keeps all.
#     """
#     if not query.strip():
#         raise ValueError("Query cannot be empty.")
#     total = collection.count()
#     if total == 0:
#         raise ValueError("The vector database is empty.")

#     q = model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
#     res = collection.query(
#         query_embeddings=[q.tolist()],
#         n_results=min(top_k, total),
#         include=["documents", "metadatas", "distances"],
#     )

#     out = []
#     for i in range(len(res["ids"][0])):
#         if max_distance is not None and res["distances"][0][i] > max_distance:
#             continue
#         out.append({
#             "text": res["documents"][0][i],
#             "metadata": res["metadatas"][0][i],
#             "distance": res["distances"][0][i],
#             "id": res["ids"][0][i],
#         })
#     return out
"""Hybrid retrieval for the RAG Answer Quality Lab.

Combines Chroma semantic search with BM25 lexical search using Reciprocal
Rank Fusion (RRF). RRF combines ranks rather than mixing incomparable raw
cosine-distance and lexical-score scales.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "resume_chunk"
DEFAULT_CANDIDATE_K = 100
RRF_K = 60

# Keep technical tokens such as C++, C#, Node.js, and .NET intact.
_TOKEN_PATTERN = re.compile(r"\.?[a-z0-9]+(?:[+#.][a-z0-9+#.]*)*", re.IGNORECASE)
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being",
    "but", "by", "can", "could", "did", "do", "does", "for", "from",
    "had", "has", "have", "how", "i", "in", "into", "is", "it", "its",
    "may", "might", "of", "on", "or", "our", "please", "should", "that",
    "the", "their", "them", "there", "these", "they", "this", "those",
    "to", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you", "your", "s",
}


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving common programming-language symbols."""
    if not text:
        return []
    return [
        token.casefold()
        for token in _TOKEN_PATTERN.findall(str(text))
        if token.casefold() not in _STOP_WORDS
    ]


def load_embedding_model():
    """Load the CPU embedding model. Import heavy dependencies only on demand."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "sentence-transformers is not installed. Run: pip install -r requirements.txt"
        ) from error

    model_cache = Path("model_cache")
    model_cache.mkdir(parents=True, exist_ok=True)
    return SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        cache_folder=str(model_cache),
    )


def load_vector_database():
    """Open or create the persistent ChromaDB collection."""
    try:
        import chromadb
    except ImportError as error:
        raise RuntimeError(
            "chromadb is not installed. Run: pip install -r requirements.txt"
        ) from error

    client = chromadb.PersistentClient(path="chromadb")
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )


def _bm25_scores(query_tokens: list[str], documents: list[str]) -> list[float]:
    """Return BM25 scores for a query against a small local document corpus."""
    if not documents or not query_tokens:
        return [0.0] * len(documents)

    tokenized_docs = [tokenize(document) for document in documents]
    doc_lengths = [len(tokens) for tokens in tokenized_docs]
    document_count = len(tokenized_docs)
    average_length = sum(doc_lengths) / document_count if document_count else 0.0
    if average_length == 0:
        return [0.0] * document_count

    document_frequencies: Counter[str] = Counter()
    term_frequencies: list[Counter[str]] = []
    for tokens in tokenized_docs:
        frequencies = Counter(tokens)
        term_frequencies.append(frequencies)
        document_frequencies.update(frequencies.keys())

    k1 = 1.5
    b = 0.75
    scores = [0.0] * document_count

    for term in set(query_tokens):
        df = document_frequencies.get(term, 0)
        if df == 0:
            continue
        inverse_document_frequency = math.log(
            1.0 + (document_count - df + 0.5) / (df + 0.5)
        )
        for index, frequencies in enumerate(term_frequencies):
            term_frequency = frequencies.get(term, 0)
            if term_frequency == 0:
                continue
            length_normalizer = 1.0 - b + b * doc_lengths[index] / average_length
            denominator = term_frequency + k1 * length_normalizer
            scores[index] += inverse_document_frequency * (
                term_frequency * (k1 + 1.0) / denominator
            )
    return scores


def _ranked_ids(ids: list[str], scores: list[float], limit: int) -> list[tuple[str, int, float]]:
    ranked = sorted(
        zip(ids, scores),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return [
        (item_id, rank, float(score))
        for rank, (item_id, score) in enumerate(ranked[:limit], start=1)
    ]


def retrieve_chunks(
    query: str,
    model: Any,
    collection: Any,
    top_k: int = 3,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rrf_k: int = RRF_K,
) -> list[dict[str, Any]]:
    """Retrieve chunks by fusing semantic and BM25 rankings.

    The lexical side searches all stored chunks, which allows exact terms in a
    document (including source filenames) to surface even when vector search
    ranks similar but less useful passages above them.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if candidate_k <= 0:
        raise ValueError("candidate_k must be greater than zero.")

    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    candidate_k = min(candidate_k, total_chunks)
    query_vector = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    if hasattr(query_vector, "tolist"):
        query_vector = query_vector.tolist()

    semantic_results = collection.query(
        query_embeddings=[query_vector],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    semantic_ids = semantic_results.get("ids", [[]])[0] or []
    semantic_documents = semantic_results.get("documents", [[]])[0] or []
    semantic_metadatas = semantic_results.get("metadatas", [[]])[0] or []
    semantic_distances = semantic_results.get("distances", [[]])[0] or []

    records: dict[str, dict[str, Any]] = {}
    semantic_scores: dict[str, float] = {}
    for index, item_id in enumerate(semantic_ids):
        metadata = semantic_metadatas[index] or {}
        document = semantic_documents[index] or ""
        distance = semantic_distances[index] if index < len(semantic_distances) else None
        records[item_id] = {
            "text": document,
            "metadata": metadata,
            "distance": distance,
            "id": item_id,
        }
        semantic_scores[item_id] = 1.0 / (rrf_k + index + 1)

    # Lexical search over the entire indexed corpus; includes filenames so a
    # query such as "Pawan's resume" can discriminate the resume from books.
    corpus = collection.get(include=["documents", "metadatas"])
    corpus_ids = corpus.get("ids", []) or []
    corpus_documents = corpus.get("documents", []) or []
    corpus_metadatas = corpus.get("metadatas", []) or []

    corpus_texts: list[str] = []
    for index, document in enumerate(corpus_documents):
        metadata = corpus_metadatas[index] or {}
        source_name = metadata.get("source", "")
        corpus_texts.append(f"{document or ''} {source_name}")

    query_tokens = tokenize(query)
    lexical_raw_scores = _bm25_scores(query_tokens, corpus_texts)
    lexical_order = [
        index
        for index, score in sorted(
            enumerate(lexical_raw_scores), key=lambda pair: pair[1], reverse=True
        )
        if score > 0
    ][: max(candidate_k, top_k)]

    lexical_scores: dict[str, float] = {}
    for rank, index in enumerate(lexical_order, start=1):
        item_id = corpus_ids[index]
        metadata = corpus_metadatas[index] or {}
        if item_id not in records:
            records[item_id] = {
                "text": corpus_documents[index] or "",
                "metadata": metadata,
                "distance": None,
                "id": item_id,
            }
        lexical_scores[item_id] = 1.0 / (rrf_k + rank)
        records[item_id]["bm25_score"] = float(lexical_raw_scores[index])

    # Reciprocal Rank Fusion: no hand-tuned comparison of distance and BM25
    # magnitudes. Both retrievers contribute according to their rank.
    for item_id, record in records.items():
        record["semantic_rank_score"] = semantic_scores.get(item_id, 0.0)
        record["lexical_rank_score"] = lexical_scores.get(item_id, 0.0)
        record["hybrid_score"] = (
            record["semantic_rank_score"] + record["lexical_rank_score"]
        )

    return sorted(
        records.values(),
        key=lambda record: (
            record["hybrid_score"],
            record.get("bm25_score", 0.0),
        ),
        reverse=True,
    )[:top_k]


if __name__ == "__main__":
    embedding_model = load_embedding_model()
    vector_collection = load_vector_database()
    print("Total stored chunks:", vector_collection.count())
    user_query = input("\nAsk a question about your documents: ").strip()
    results = retrieve_chunks(user_query, embedding_model, vector_collection, top_k=3)

    print("\nRetrieved Results:")
    for index, result in enumerate(results, start=1):
        metadata = result["metadata"]
        print(f"\n--- Result {index} ---")
        print("Source:", metadata.get("source", "Unknown"))
        print("Page:", metadata.get("page", "Unknown"))
        print("Semantic distance:", result.get("distance"))
        print("BM25 score:", result.get("bm25_score", 0.0))
        print("Hybrid score:", result.get("hybrid_score", 0.0))
        print("Text:", result["text"])
