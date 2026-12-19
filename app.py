
# from pathlib import Path
# import hashlib
# import streamlit as st

# from src.ingestion import extract_txt_from_pdf
# from src.chunking import createChunk
# from src.embedding import generateEmbeddings
# from src.vectorDB import store_embedding
# from src.retrivqal import (
#     load_embedding_model,
#     load_vector_database,
#     retrieve_chunks
# )
# from src.generation import generate_answer


# # ==========================================
# # 1. CONFIGURATION
# # ==========================================

# st.set_page_config(
#     page_title="RAG Answer Quality Lab",
#     page_icon="📚",
#     layout="wide"
# )

# DATA_DIR = Path("data/raw")
# DATA_DIR.mkdir(parents=True, exist_ok=True)

# CHUNK_SIZE = 800
# CHUNK_OVERLAP = 100
# TOP_K = 6

# st.title("📚 RAG Answer Quality Lab")
# st.caption(
#     "Retrieval-Augmented Question Answering "
#     "over multiple documents"
# )


# # ==========================================
# # 2. LOAD MODELS
# # ==========================================

# @st.cache_resource
# def get_embedding_model():
#     return load_embedding_model()


# # ==========================================
# # 3. SESSION STATE
# # ==========================================

# if "processed_documents" not in st.session_state:
#     st.session_state.processed_documents = []

# if "total_chunks" not in st.session_state:
#     st.session_state.total_chunks = 0

# if "processing_complete" not in st.session_state:
#     st.session_state.processing_complete = False


# # ==========================================
# # 4. SIDEBAR - DOCUMENT UPLOAD
# # ==========================================

# st.sidebar.header("📄 Document Management")

# uploaded_files = st.sidebar.file_uploader(
#     "Upload PDF documents",
#     type=["pdf"],
#     accept_multiple_files=True,
#     help="Upload one or more PDF files. Supports 20+ documents."
# )

# if uploaded_files:
#     st.sidebar.write(
#         f"**Selected documents:** {len(uploaded_files)}"
#     )

#     if len(uploaded_files) < 20:
#         st.sidebar.info(
#             "You can upload 20 or more documents for the assignment."
#         )

#     for file in uploaded_files:
#         st.sidebar.write(f"📄 {file.name}")


# # ==========================================
# # 5. PROCESS MULTIPLE DOCUMENTS
# # ==========================================

# if st.sidebar.button(
#     "Process Documents",
#     type="primary",
#     use_container_width=True
# ):

#     if not uploaded_files:
#         st.sidebar.warning("Please upload at least one PDF.")

#     else:
#         all_chunks = []
#         successful_documents = []
#         failed_documents = []

#         progress_bar = st.progress(0)
#         status_text = st.empty()

#         try:
#             total_files = len(uploaded_files)

#             for index, uploaded_file in enumerate(uploaded_files):

#                 status_text.write(
#                     f"Processing {index + 1}/{total_files}: "
#                     f"{uploaded_file.name}"
#                 )

#                 # Create a safe, unique filename
#                 file_hash = hashlib.sha256(
#                     uploaded_file.getvalue()
#                 ).hexdigest()[:12]

#                 safe_filename = (
#                     f"{file_hash}_{Path(uploaded_file.name).name}"
#                 )

#                 pdf_path = DATA_DIR / safe_filename

#                 # Save uploaded PDF
#                 pdf_path.write_bytes(uploaded_file.getvalue())

#                 try:
#                     # Extract text from PDF
#                     pages = extract_txt_from_pdf(pdf_path)

#                     if not pages:
#                         failed_documents.append(
#                             (uploaded_file.name, "No extractable text found")
#                         )
#                         continue

#                     # Preserve original filename in metadata
#                     for page in pages:
#                         page["source"] = uploaded_file.name

#                     # Create chunks
#                     chunks = createChunk(
#                         pages,
#                         chunkSize=CHUNK_SIZE,
#                         overlap=CHUNK_OVERLAP
#                     )

#                     if not chunks:
#                         failed_documents.append(
#                             (uploaded_file.name, "No chunks generated")
#                         )
#                         continue

#                     all_chunks.extend(chunks)

#                     successful_documents.append(
#                         uploaded_file.name
#                     )

#                 except Exception as document_error:
#                     failed_documents.append(
#                         (uploaded_file.name, str(document_error))
#                     )

#                 progress_bar.progress(
#                     (index + 1) / total_files
#                 )

#             # Generate and store embeddings
#             if all_chunks:

#                 status_text.write(
#                     "Generating embeddings for all documents..."
#                 )

#                 embedded_chunks = generateEmbeddings(all_chunks)

#                 status_text.write(
#                     "Storing document embeddings in ChromaDB..."
#                 )

#                 store_embedding(embedded_chunks)

#                 # Update session state
#                 st.session_state.processed_documents = (
#                     successful_documents
#                 )

#                 st.session_state.total_chunks = len(all_chunks)

#                 st.session_state.processing_complete = True

#                 status_text.success(
#                     "Document processing completed!"
#                 )

#                 st.sidebar.success(
#                     f"Processed {len(successful_documents)} documents "
#                     f"and generated {len(all_chunks)} chunks."
#                 )

#             else:
#                 status_text.error(
#                     "No documents could be processed successfully."
#                 )

#             if failed_documents:
#                 st.warning("Some documents could not be processed.")

#                 for filename, error in failed_documents:
#                     st.write(f"**{filename}:** {error}")

#         except Exception as error:
#             st.error(f"Processing failed: {error}")


# # ==========================================
# # 6. DISPLAY DATABASE INFORMATION
# # ==========================================

# st.divider()
# st.subheader("📊 Knowledge Base Status")

# try:
#     collection = load_vector_database()
#     total_stored_chunks = collection.count()

#     col1, col2, col3 = st.columns(3)

#     col1.metric(
#         "Documents processed this session",
#         len(st.session_state.processed_documents)
#     )

#     col2.metric(
#         "Chunks created this session",
#         st.session_state.total_chunks
#     )

#     col3.metric(
#         "Total chunks in database",
#         total_stored_chunks
#     )

# except Exception as error:
#     st.warning(f"Could not load database information: {error}")
#     collection = None


# # ==========================================
# # 7. QUESTION ANSWERING
# # ==========================================

# st.divider()
# st.subheader("💬 Ask Questions")

# question = st.text_input(
#     "Enter your question",
#     placeholder="Ask something about your uploaded documents..."
# )

# if st.button("Generate Answer", type="primary"):

#     if not question.strip():
#         st.warning("Please enter a question.")

#     elif collection is None:
#         st.error("Database is not available. Process documents first.")

#     elif collection.count() == 0:
#         st.warning("No documents found in the knowledge base.")

#     else:
#         try:
#             with st.spinner("Retrieving relevant information..."):

#                 embedding_model = get_embedding_model()

#                 retrieved_chunks = retrieve_chunks(
#                     query=question,
#                     model=embedding_model,
#                     collection=collection,
#                     top_k=TOP_K
#                 )

#             if not retrieved_chunks:
#                 st.warning(
#                     "No relevant information was retrieved."
#                 )

#             else:
#                 with st.spinner("Generating answer using Ollama..."):

#                     response = generate_answer(
#                         question,
#                         retrieved_chunks
#                     )

#                 st.subheader("Generated Answer")

#                 st.write(response["answer"])

#                 st.subheader("📚 Sources")

#                 sources = response.get("sources", [])

#                 if sources:
#                     for source in sources:
#                         st.write(f"📄 {source}")
#                 else:
#                     st.info(
#                         "No source labels were returned by the generator."
#                     )

#                 with st.expander("View retrieved context"):

#                     for index, chunk in enumerate(
#                         retrieved_chunks,
#                         start=1
#                     ):

#                         st.markdown(
#                             f"**Retrieved Chunk {index}**"
#                         )

#                         if isinstance(chunk, dict):
#                             st.write(
#                                 chunk.get("text", str(chunk))
#                             )

#                             metadata = chunk.get("metadata", {})

#                             if metadata:
#                                 st.caption(
#                                     f"Source: {metadata.get('source', 'Unknown')} "
#                                     f"| Page: {metadata.get('page', 'Unknown')}"
#                                 )
#                         else:
#                             st.write(chunk)

#                         st.divider()

#         except Exception as error:
#             st.error(
#                 f"Answer generation failed: {error}"
#             )

# st.divider()

# st.caption(
#     "RAG Answer Quality Lab | "
#     "Built with Streamlit, Sentence Transformers, "
#     "ChromaDB and Ollama"
# )

from __future__ import annotations

import hashlib
from pathlib import Path

import streamlit as st

from src.chunking import createChunk
from src.embedding import generateEmbeddings
from src.generation import generate_answer
from src.ingestion import extract_txt_from_pdf
from src.retrivqal import load_embedding_model, load_vector_database, retrieve_chunks
from src.vectorDB import store_embedding


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Answer Quality Lab",
    page_icon="📚",
    layout="wide",
)

DATA_DIR = Path("data") / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 3

st.title("📚 RAG Answer Quality Lab")
st.caption("Retrieval-Augmented Question Answering over multiple PDF documents")


@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embedding_model():
    return load_embedding_model()


if "processed_documents" not in st.session_state:
    st.session_state.processed_documents = []
if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0


# -----------------------------------------------------------------------------
# Document ingestion
# -----------------------------------------------------------------------------
st.sidebar.header("📄 Document Management")
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help="Select multiple PDF files in one upload.",
)

if uploaded_files:
    st.sidebar.caption(f"Selected documents: {len(uploaded_files)}")
    for uploaded_file in uploaded_files:
        st.sidebar.write(f"📄 {uploaded_file.name}")

if st.sidebar.button("Process Documents", type="primary", use_container_width=True):
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one PDF.")
    else:
        all_chunks = []
        successful_documents = []
        failed_documents = []
        progress = st.progress(0.0)
        status = st.empty()
        total_files = len(uploaded_files)

        for index, uploaded_file in enumerate(uploaded_files, start=1):
            status.write(f"Processing {index}/{total_files}: {uploaded_file.name}")
            try:
                file_bytes = uploaded_file.getvalue()
                if not file_bytes:
                    raise ValueError("The uploaded file is empty.")

                # A content hash gives every uploaded version a deterministic ID.
                safe_name = Path(uploaded_file.name.replace("\\", "/")).name
                hash_input = file_bytes + safe_name.encode("utf-8")
                document_id = hashlib.sha256(hash_input).hexdigest()[:24]
                pdf_path = DATA_DIR / f"{document_id}_{safe_name}"
                pdf_path.write_bytes(file_bytes)

                pages = extract_txt_from_pdf(pdf_path)
                if not pages:
                    raise ValueError(
                        "No extractable text found. The PDF may be scanned or image-only."
                    )

                for page in pages:
                    page["source"] = uploaded_file.name
                    page["document_id"] = document_id

                chunks = createChunk(
                    pages,
                    chunkSize=CHUNK_SIZE,
                    overlap=CHUNK_OVERLAP,
                )
                if not chunks:
                    raise ValueError("No text chunks were created from this PDF.")

                all_chunks.extend(chunks)
                successful_documents.append(uploaded_file.name)

            except Exception as error:
                failed_documents.append((uploaded_file.name, str(error)))

            progress.progress(index / total_files)

        if all_chunks:
            try:
                status.write("Generating embeddings...")
                embedding_model = get_embedding_model()
                embedded_chunks = generateEmbeddings(
                    all_chunks,
                    model=embedding_model,
                )

                status.write("Saving document chunks to ChromaDB...")
                store_embedding(embedded_chunks)

                st.session_state.processed_documents = successful_documents
                st.session_state.total_chunks = len(all_chunks)
                status.success("Document processing completed.")
                st.sidebar.success(
                    f"Processed {len(successful_documents)} document(s) and "
                    f"stored {len(all_chunks)} chunk(s)."
                )
            except Exception as error:
                status.error(f"Indexing failed: {error}")
        else:
            status.error("No documents could be processed successfully.")

        if failed_documents:
            st.warning("Some documents could not be processed:")
            for filename, error in failed_documents:
                st.write(f"**{filename}:** {error}")


# -----------------------------------------------------------------------------
# Knowledge base status
# -----------------------------------------------------------------------------
st.divider()
st.subheader("📊 Knowledge Base Status")
try:
    collection = load_vector_database()
    total_stored_chunks = collection.count()
    col1, col2, col3 = st.columns(3)
    col1.metric("Documents processed this session", len(st.session_state.processed_documents))
    col2.metric("Chunks created this session", st.session_state.total_chunks)
    col3.metric("Total chunks in database", total_stored_chunks)
except Exception as error:
    st.error(f"Could not open the vector database: {error}")
    collection = None


# -----------------------------------------------------------------------------
# Question answering
# -----------------------------------------------------------------------------
st.divider()
st.subheader("💬 Ask Questions")
question = st.text_input(
    "Enter your question",
    placeholder="Ask something about your indexed PDF documents...",
)

if st.button("Generate Answer", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    elif collection is None:
        st.error("The vector database is unavailable. Check the error above.")
    elif collection.count() == 0:
        st.warning("The knowledge base is empty. Upload and process PDFs first.")
    else:
        try:
            with st.spinner("Searching the documents..."):
                embedding_model = get_embedding_model()
                retrieved_chunks = retrieve_chunks(
                    query=question,
                    model=embedding_model,
                    collection=collection,
                    top_k=TOP_K,
                )

            if not retrieved_chunks:
                st.warning("No matching evidence was found in the indexed documents.")
            else:
                with st.spinner("Generating a grounded answer with Ollama..."):
                    response = generate_answer(question, retrieved_chunks)

                st.subheader("Generated Answer")
                st.write(response["answer"])

                st.subheader("📚 Sources")
                sources = response.get("sources", [])
                if sources:
                    for source in sources:
                        st.write(
                            f"📄 {source.get('source', 'Unknown')} "
                            f"(page {source.get('page', 'Unknown')})"
                        )
                else:
                    st.info("No source metadata was returned.")

                with st.expander("View retrieved context and retrieval scores"):
                    for index, chunk in enumerate(retrieved_chunks, start=1):
                        metadata = chunk.get("metadata", {})
                        st.markdown(f"**Retrieved Chunk {index}**")
                        st.write(chunk.get("text", ""))
                        st.caption(
                            f"Source: {metadata.get('source', 'Unknown')} | "
                            f"Page: {metadata.get('page', 'Unknown')} | "
                            f"Semantic distance: {chunk.get('distance', 'n/a')} | "
                            f"BM25: {chunk.get('bm25_score', 0.0):.4f} | "
                            f"RRF: {chunk.get('hybrid_score', 0.0):.4f}"
                        )
                        st.divider()
        except Exception as error:
            st.error(f"Answer generation failed: {error}")

st.divider()
st.caption("Built with Streamlit, Sentence Transformers, ChromaDB and Ollama.")
