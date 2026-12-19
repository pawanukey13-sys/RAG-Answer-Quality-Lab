# import re

# # Split on sentence ends, blank lines, and bullet starts so chunks don't cut mid-sentence.
# _SPLIT = re.compile(r"(?<=[.!?])\s+|\n\s*\n|\n(?=[•●▪\-\*]\s)")


# def _pieces(text, size):
#     """Yield sentence-like pieces, none longer than `size`."""
#     for part in _SPLIT.split(text):
#         part = " ".join(part.split())
#         while len(part) > size:
#             cut = part.rfind(" ", 0, size)
#             cut = cut if cut > 0 else size
#             yield part[:cut]
#             part = part[cut:].lstrip()
#         if part:
#             yield part


# def createChunk(pages, chunkSize=800, overlap=100):
#     """
#     Sentence-aware chunking. Each chunk is <= chunkSize characters and
#     starts with up to `overlap` characters carried over from the previous chunk.
#     """
#     if chunkSize <= 0:
#         raise ValueError("chunkSize must be positive.")
#     if overlap < 0 or overlap >= chunkSize:
#         raise ValueError("Overlap must be non-negative and smaller than chunkSize.")

#     chunks = []
#     for page_data in pages:
#         buf, buf_len, idx = [], 0, 0

#         def emit():
#             nonlocal idx
#             text = " ".join(buf).strip()
#             if text:
#                 chunks.append({
#                     "text": text,
#                     "source": page_data["source"],
#                     "page": page_data["page"],
#                     "chunk_index": idx,
#                 })
#                 idx += 1

#         for piece in _pieces(page_data["text"], chunkSize):
#             if buf and buf_len + len(piece) + 1 > chunkSize:
#                 emit()
#                 keep, kl = [], 0
#                 for p in reversed(buf):
#                     if kl + len(p) + 1 > overlap:
#                         break
#                     keep.insert(0, p)
#                     kl += len(p) + 1
#                 buf, buf_len = keep, kl
#             buf.append(piece)
#             buf_len += len(piece) + 1
#         if buf:
#             emit()
#     return chunks

"""Character-based PDF text chunking with overlap."""


def createChunk(pages, chunkSize=800, overlap=100):
    """Split page text into overlapping chunks and preserve metadata."""
    if chunkSize <= 0:
        raise ValueError("chunkSize must be greater than zero.")
    if overlap < 0 or overlap >= chunkSize:
        raise ValueError("overlap must be non-negative and smaller than chunkSize.")

    chunks = []
    step = chunkSize - overlap
    for page_data in pages:
        page_text = str(page_data.get("text", ""))
        start = 0
        chunk_index = 0
        while start < len(page_text):
            chunk_text = page_text[start:start + chunkSize].strip()
            if chunk_text:
                chunk = {
                    "text": chunk_text,
                    "source": page_data["source"],
                    "page": int(page_data["page"]),
                    "chunk_index": chunk_index,
                }
                if page_data.get("document_id"):
                    chunk["document_id"] = str(page_data["document_id"])
                chunks.append(chunk)
                chunk_index += 1
            start += step
    return chunks


if __name__ == "__main__":
    from src.ingestion import extract_txt_from_pdf

    pages = extract_txt_from_pdf("data/raw/pawankumarukey_resume.pdf")
    chunks = createChunk(pages, chunkSize=800, overlap=100)
    print(f"Total text pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")
    for chunk in chunks:
        print(f"\nPage: {chunk['page']} | Chunk: {chunk['chunk_index']}")
        print(chunk["text"])
