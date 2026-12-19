from pathlib import Path
from src.ingestion import extract_txt_from_pdf
def createChunk(pages,chunkSize = 800,overlap = 100):
    """ 
    Divide extracted text into smaller chunks so that i can be given to llm for reterival  
    """
    if chunkSize <= 0:
        raise ValueError("Chunks should be more than 1")
    if overlap<0 or overlap>= chunkSize:
        raise ValueError("Overlap must be non negative and smaller then chunk size.")
    
    chunks = []
    for page_data in pages:
        page_text = page_data["text"]
        start = 0
        chunk_index = 0
        while start < len(page_text):
            end = start+chunkSize
            chunk_text = page_text[start:end].strip()
            
            if chunk_text:
                chunks.append({
                    "text":chunk_text,
                    "source":page_data["source"],
                    "page":page_data["page"],
                    "chunk_index":chunk_index
                })
                
                chunk_index += 1
            start += chunkSize - overlap
    return chunks

if __name__ == "__main__":
    pdf_file = Path("data/raw/pawankumarukey_resume.pdf")        
    pages = extract_txt_from_pdf(pdf_file)
    chunks = createChunk(
        pages,
        chunkSize=800,
        overlap=100
    )
    
    print(f"Total pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks:
        print(
            f"\nPage: {chunk['page']} | "
            f"Chunk: {chunk['chunk_index']}"
        )
        print(chunk["text"])