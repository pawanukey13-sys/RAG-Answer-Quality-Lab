# from pathlib import Path
# import chromadb


# def store_embedding(
#     embedded_chunks, persist_directory="chromadb", collection_name="resume_chunk"
# ):
#     """store embedded chunks in chromadb"""

#     if not embedded_chunks:
#         raise ValueError("No embedded chunks received")
#     # Create persist clinet of chroma
#     client = chromadb.PersistentClient(path=str(persist_directory))

#     # Access collection
#     collection = client.get_or_create_collection(
#         name=collection_name, configuration={"hnsw": {"space": "cosine"}}
#     )
#     ids =[]
#     documents = []
#     embedding = []
#     metadata=[]
#     print(type(ids))
#     print(type(documents))
#     print(type(embedding))
#     print(type(metadata))

#      # Prepare the data
#     for index, chunk in enumerate(embedded_chunks):

#         source = chunk["source"]
#         page = int(chunk["page"])
#         chunk_index = int(chunk.get("chunk_index", index))

#         unique_id = (
#             f"{Path(source).stem}-page-{page}-chunk-{chunk_index}"
#         )

#         ids.append(unique_id)
#         documents.append(chunk["text"])
#         embedding.append(chunk["embedding"])

#         metadata.append({
#             "source": source,
#             "page": page,
#             "chunk_index": chunk_index
#         })

#     #Store the data
#     collection.upsert(
#         ids=ids,
#         documents=documents,
#         embeddings=embedding,
#         metadatas=metadata
#     )

#     print(f"Successfully stored {len(ids)} chunks.")

#     return collection


# if __name__ == "__main__":

#     from src.ingestion import extract_txt_from_pdf
#     from src.chunking import createChunk
#     from src.embedding import generateEmbeddings

#     pdf_file = Path("data/raw/pawankumarukey_resume.pdf")

#     # Extract text
#     pages = extract_txt_from_pdf(pdf_file)

#     # Create chunks
#     chunks = createChunk(
#         pages,
#         chunkSize=800,
#         overlap=100
#     )

#     #  Generate embeddings
#     embedded_chunks = generateEmbeddings(chunks)

#     #  Store in ChromaDB
#     collection = store_embedding(embedded_chunks)

#     print("Total records in database:", collection.count())

from pathlib import Path
import chromadb


def store_embedding(
    embedded_chunks,
    persist_directory="chromadb",
    collection_name="resume_chunk",
    batch_size=500
):
    """
    Store embedded document chunks in ChromaDB
    using smaller batches to avoid maximum batch-size errors.
    """

    client = chromadb.PersistentClient(
        path=str(persist_directory)
    )

    collection = client.get_or_create_collection(
        name=collection_name,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        }
    )

    total_chunks = len(embedded_chunks)

    for start in range(0, total_chunks, batch_size):

        batch = embedded_chunks[start:start + batch_size]

        ids = [
            f"{item['source']}_{item['page']}_{item['chunk_index']}"
            for item in batch
        ]

        documents = [
            item["text"]
            for item in batch
        ]

        embeddings = [
            item["embedding"]
            for item in batch
        ]

        metadatas = [
            {
                "source": item["source"],
                "page": item["page"],
                "chunk_index": item["chunk_index"]
            }
            for item in batch
        ]

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(
            f"Stored {min(start + batch_size, total_chunks)}"
            f"/{total_chunks} chunks"
        )

    print(f"Successfully stored {total_chunks} chunks.")

    return collection
