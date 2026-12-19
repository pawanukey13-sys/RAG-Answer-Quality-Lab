# import chromadb

# PERSIST_DIR = "chromadb"
# COLLECTION_NAME = "documents"


# def get_collection(persist_directory=PERSIST_DIR, collection_name=COLLECTION_NAME):
#     client = chromadb.PersistentClient(path=str(persist_directory))
#     return client.get_or_create_collection(
#         name=collection_name,
#         configuration={"hnsw": {"space": "cosine"}},
#     )


# def reset_collection(persist_directory=PERSIST_DIR, collection_name=COLLECTION_NAME):
#     """Delete everything and start a clean index."""
#     client = chromadb.PersistentClient(path=str(persist_directory))
#     try:
#         client.delete_collection(collection_name)
#     except Exception:
#         pass
#     return get_collection(persist_directory, collection_name)


# def store_embedding(embedded_chunks, persist_directory=PERSIST_DIR,
#                     collection_name=COLLECTION_NAME, batch_size=500):
#     """
#     Store chunks. Old chunks of any re-uploaded file are removed first,
#     so replacing a PDF never leaves stale chunks behind.
#     """
#     collection = get_collection(persist_directory, collection_name)

#     for source in {c["source"] for c in embedded_chunks}:
#         collection.delete(where={"source": source})

#     total = len(embedded_chunks)
#     for start in range(0, total, batch_size):
#         batch = embedded_chunks[start:start + batch_size]
#         collection.upsert(
#             ids=[f"{c['source']}_{c['page']}_{c['chunk_index']}" for c in batch],
#             documents=[c["text"] for c in batch],
#             embeddings=[c["embedding"] for c in batch],
#             metadatas=[{"source": c["source"], "page": c["page"],
#                         "chunk_index": c["chunk_index"]} for c in batch],
#         )
#         print(f"Stored {min(start + batch_size, total)}/{total} chunks")
#     return collection


# def list_sources(collection):
#     """Names of the documents currently indexed."""
#     metas = collection.get(include=["metadatas"])["metadatas"]
#     return sorted({m["source"] for m in metas})

"""Persistent ChromaDB storage helpers."""
from __future__ import annotations

from pathlib import Path
import hashlib

from src.retrivqal import COLLECTION_NAME


def _chunk_id(item: dict) -> str:
    document_id = item.get("document_id")
    if not document_id:
        # Backward-compatible deterministic key for chunks from older code.
        raw = f"{item.get('source', 'unknown')}|{item.get('page', 0)}"
        document_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{document_id}_{int(item['page'])}_{int(item['chunk_index'])}"


def store_embedding(
    embedded_chunks,
    persist_directory="chromadb",
    collection_name=COLLECTION_NAME,
    batch_size=500,
):
    """Upsert embedded chunks and remove stale chunks for reprocessed sources."""
    if not embedded_chunks:
        raise ValueError("No embedded chunks received.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    try:
        import chromadb
    except ImportError as error:
        raise RuntimeError(
            "chromadb is not installed. Run: pip install -r requirements.txt"
        ) from error

    client = chromadb.PersistentClient(path=str(Path(persist_directory)))
    collection = client.get_or_create_collection(
        name=collection_name,
        configuration={"hnsw": {"space": "cosine"}},
    )

    ids = [_chunk_id(item) for item in embedded_chunks]
    documents = [item["text"] for item in embedded_chunks]
    embeddings = [item["embedding"] for item in embedded_chunks]
    metadatas = []
    for item in embedded_chunks:
        metadata = {
            "source": str(item["source"]),
            "page": int(item["page"]),
            "chunk_index": int(item["chunk_index"]),
        }
        if item.get("document_id"):
            metadata["document_id"] = str(item["document_id"])
        metadatas.append(metadata)

    # First upsert all current chunks; stale records are removed only after the
    # new content is safely stored.
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"Stored {min(end, len(ids))}/{len(ids)} chunks")

    # Remove old IDs for sources included in this processing run, while
    # preserving all currently uploaded same-name files in this batch.
    current_ids_by_source: dict[str, set[str]] = {}
    for item, item_id in zip(embedded_chunks, ids):
        current_ids_by_source.setdefault(str(item["source"]), set()).add(item_id)

    stale_ids = []
    for source, current_ids in current_ids_by_source.items():
        existing = collection.get(
            where={"source": source},
            include=["metadatas"],
        )
        for existing_id in existing.get("ids", []):
            if existing_id not in current_ids:
                stale_ids.append(existing_id)

    for start in range(0, len(stale_ids), batch_size):
        collection.delete(ids=stale_ids[start:start + batch_size])

    print(f"Successfully stored {len(ids)} chunks; removed {len(stale_ids)} stale chunks.")
    return collection
