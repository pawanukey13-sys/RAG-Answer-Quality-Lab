from pathlib import Path
from sentence_transformers import SentenceTransformer

#MODEL
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def generateEmbeddings(chunks,model_name = MODEL):
    """
    convert text chunks into numerical embedding and preserve the original text and metadata  
    """
    if not chunks:
        return []
    
    texts = [chunk["text"]for chunk in chunks]
    model_cache = Path("model_cache")
    model_cache.mkdir(parents=True,exist_ok=True)
    # Load the model
    model = SentenceTransformer(
        model_name,
        device="cpu",
        cache_folder=str(model_cache)
    )
    #convert into numerical
    vector = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    # combined vector with original metadta
    embedded_chunks = []
    for chunk,vector in zip(chunks,vector):
        embedded_chunks.append({
            **chunk,
            "embedding":vector.tolist()
        })
    return embedded_chunks

if __name__ == "__main__":
    from src.ingestion import extract_txt_from_pdf
    from src.chunking import createChunk
    pages = extract_txt_from_pdf("data/raw/pawankumarukey_resume.pdf")
    chunks = createChunk(pages,chunkSize=800,overlap=100)
    embedded_chunks = generateEmbeddings(chunks)
    print(f"Toal chunks: {len(embedded_chunks)}")
    
    if embedded_chunks:
        first_embedding = embedded_chunks[0]["embedding"]

        print(f"Embedding dimensions: {len(first_embedding)}")
        print(f"First 5 vector values: {first_embedding[:5]}")
        print(f"Source: {embedded_chunks[0]['source']}")
        print(f"Page: {embedded_chunks[0]['page']}")    