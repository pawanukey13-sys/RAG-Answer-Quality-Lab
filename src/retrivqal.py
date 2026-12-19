from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
def load_embedding_model():
    """
    Load the embedding model.
    """

    model_cache = Path("model_cache")
    model_cache.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        cache_folder=str(model_cache)
    )
    return model
def load_vector_database():
    """
    Connect to the existing persistent ChromaDB database.
    """
    client = chromadb.PersistentClient(path="chromadb")
    collection = client.get_collection(name="resume_chunk")
    return collection
def retrieve_chunks(query, model, collection, top_k=3):
    """
    Find the most relevant document chunks for a query.
    """
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    total_chunks = collection.count()

    if total_chunks == 0:
        raise ValueError("The vector database is empty.")

    
    top_k = min(top_k, total_chunks)

    # Convert  user question into  embedding
    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Search ChromaDB for similar vectors
    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    # Extract search result
    for i in range(len(results["ids"][0])):

        retrieved_chunks.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
            "id": results["ids"][0][i]
        })
    return retrieved_chunks
if __name__ == "__main__":

    # Load embedding model
    model = load_embedding_model()

    # Connect to chromadb
    collection = load_vector_database()

    print("Total stored chunks:", collection.count())

    # ask a question
    user_query = "What programming languages does Pawan know?"

    # Retrieve relevant chunks
    results = retrieve_chunks(
        user_query,
        model,
        collection,
        top_k=3
    )

    # Displayu
    print("\nUser Question:", user_query)
    print("\nRetrieved Results:")

    for index, result in enumerate(results, start=1):

        print(f"\n--- Result {index} ---")
        print("Chunk ID:", result["id"])
        print("Source:", result["metadata"]["source"])
        print("Page:", result["metadata"]["page"])
        print("Cosine Distance:", result["distance"])
        print("Text:", result["text"])
