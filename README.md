# 📚 RAG Answer Quality Lab

A local, privacy-friendly Retrieval-Augmented Generation (RAG) system that answers questions over your own PDF documents, with source citations and a small evaluation harness to measure how good the retrieval and answers actually are.

Everything runs on your machine: PDFs are parsed with PyMuPDF, embedded with Sentence Transformers, stored in ChromaDB, and answered by a local LLM served through Ollama. A Streamlit app provides the user interface.

---

## 1. Project Overview and Problem Statement

**Problem.** Large language models answer fluently but can invent facts, and they know nothing about your private documents. Pasting whole PDFs into a prompt does not scale, and a small local model has a limited context window.

**Approach.** Retrieval-Augmented Generation fixes this by retrieving only the few passages relevant to a question and instructing the model to answer *only* from those passages.

**What this project does**

- Upload one or many PDF files through a web UI.
- Extract text page by page, split it into overlapping chunks, and embed each chunk.
- Store chunks and their metadata (file name, page number, chunk index) in a persistent vector database.
- For each question, retrieve the top-3 most similar chunks and generate a grounded answer with a local LLM.
- Show the answer, its source file and page, and the exact retrieved context so you can verify it.
- Measure retrieval and answer quality against a small test set (`evaluation/eval.json`) using Hit Rate@3, MRR, and term-coverage metrics.

The "Quality Lab" part of the name is the point: the project is meant to make it easy to see *when* a RAG pipeline works and when it fails, not just to demo it.

---

## 2. Architecture and RAG Workflow

```mermaid
flowchart TD
    subgraph Indexing["Indexing (Process Documents button)"]
        A[PDF upload] --> B[Text extraction<br/>PyMuPDF, per page]
        B --> C[Chunking<br/>800 chars, 100 overlap]
        C --> D[Embedding<br/>all-MiniLM-L6-v2, 384-dim, normalized]
        D --> E[(ChromaDB<br/>cosine space, persistent)]
    end

    subgraph Query["Question answering (Generate Answer button)"]
        Q[User question] --> R[Embed question<br/>same model]
        R --> S[Top-3 similarity search]
        E --> S
        S --> T[Build context with<br/>source and page labels]
        T --> U[Ollama llama3.2:1b<br/>temperature 0]
        U --> V[Answer + sources +<br/>retrieved context]
    end
```

### Pipeline stages

| Stage | File | What it does |
|---|---|---|
| Ingestion | `src/ingestion.py` | Opens each PDF with PyMuPDF and returns one record per page that contains text: `text`, `page`, `source`. Pages with no extractable text are skipped. |
| Chunking | `src/chunking.py` | Splits each page into fixed-size character windows (default 800 characters, 100 overlap). Chunks never cross page boundaries. Each chunk keeps `source`, `page`, and `chunk_index`. |
| Embedding | `src/embedding.py` | Encodes chunks with `sentence-transformers/all-MiniLM-L6-v2` on CPU, batch size 16, with normalized vectors. The model is cached in `model_cache/`. |
| Vector store | `src/vectorDB.py` | Upserts chunks into a persistent ChromaDB collection named `resume_chunk` in the `chromadb/` folder, using cosine distance. IDs are `{source}_{page}_{chunk_index}`, and writes are batched in groups of 500. |
| Retrieval | `src/retrivqal.py` | Embeds the question with the same model and queries ChromaDB for the top-k nearest chunks (default 3), returning text, metadata, and cosine distance. |
| Generation | `src/generation.py` | Labels each retrieved chunk as `[Source n: file, Page p]`, sends the context and question to a local Ollama model with a strict "answer only from the context" system prompt, and returns the answer plus de-duplicated sources. |
| Evaluation | `src/evalu.py` | Runs every question in `evaluation/eval.json` through retrieval and generation, computes metrics, and writes `evaluation/results.csv`. |
| UI | `app.py` | Streamlit front end: upload, process, status metrics, question box, answer, sources, and an expandable view of the retrieved chunks. |

### Key design choices

- **Local-first.** No API keys and no data leaves the machine.
- **Same embedding model for documents and queries**, with normalized vectors and a cosine index, so distances are comparable.
- **Citations by construction.** Every chunk carries its file and page into the prompt and into the UI.
- **Deterministic generation.** `temperature` is set to 0 so the same question and context give repeatable answers.

---

## 3. Tech Stack

| Layer | Technology |
|---|---|
| Language | Python |
| UI | [Streamlit](https://streamlit.io/) |
| PDF parsing | [PyMuPDF](https://pymupdf.readthedocs.io/) (`pymupdf`) |
| Embeddings | [Sentence Transformers](https://www.sbert.net/) with `all-MiniLM-L6-v2` |
| Vector database | [ChromaDB](https://www.trychroma.com/) (persistent client, cosine space) |
| LLM runtime | [Ollama](https://ollama.com/) serving `llama3.2:1b` at `http://localhost:11434` |
| Evaluation / data | `pandas`, Python `csv` and `json` |

---

## 4. Installation and Setup

### Prerequisites

- Python 3.10 or newer (recommended)
- [Ollama](https://ollama.com/download) installed and running
- Roughly 1 to 2 GB of free disk space for the embedding model, the LLM, and Python packages

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/pawanukey13-sys/RAG-Answer-Quality-Lab.git
cd RAG-Answer-Quality-Lab

# 2. Create and activate a virtual environment
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows (PowerShell)
venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the local LLM used by the app
ollama pull llama3.2:1b
```

On first use, the embedding model (`all-MiniLM-L6-v2`) is downloaded automatically from Hugging Face into `model_cache/`, so the first run needs an internet connection.

### Project structure

```
RAG-Answer-Quality-Lab/
├── app.py                  # Streamlit application
├── requirements.txt
├── test.py                 # Minimal Streamlit sanity check
├── src/
│   ├── ingestion.py        # PDF -> page text
│   ├── chunking.py         # page text -> overlapping chunks
│   ├── embedding.py        # chunks -> vectors
│   ├── vectorDB.py         # store vectors in ChromaDB
│   ├── retrivqal.py        # query -> top-k chunks
│   ├── generation.py       # chunks + question -> answer (Ollama)
│   └── evalu.py            # evaluation runner
├── evaluation/
│   ├── eval.json           # test questions and expected terms
│   └── results.csv         # latest evaluation output
├── data/raw/               # uploaded PDFs (git-ignored, created at runtime)
├── chromadb/               # vector database (git-ignored, created at runtime)
└── model_cache/            # downloaded embedding model (git-ignored)
```

---

## 5. How to Run the Streamlit Application

1. Make sure Ollama is running (the desktop app, or `ollama serve` in a terminal) and `llama3.2:1b` has been pulled.
2. From the project root, start the app:

   ```bash
   streamlit run app.py
   ```

3. Open the URL Streamlit prints (usually <http://localhost:8501>).
4. In the sidebar, upload one or more PDF files and click **Process Documents**. The app extracts, chunks, embeds, and stores everything, then reports the number of documents and chunks.
5. Type a question and click **Generate Answer**. You get the answer, the source file and page, and a **View retrieved context** expander showing exactly which chunks the model saw.

Optional checks:

```bash
streamlit run test.py        # confirms Streamlit itself works
python -m src.retrivqal      # retrieval-only demo (needs an existing index)
python -m src.generation     # command-line question answering
```

Run these commands from the project root so the `src` imports and relative paths (`chromadb/`, `data/raw/`, `model_cache/`) resolve correctly.

---

## 6. Evaluation Methodology and Actual Results

### Methodology

The evaluation lives in `src/evalu.py` and reads test cases from `evaluation/eval.json`. Each case has a `question` and a list of `expected_terms` that a correct retrieval and answer should contain.

For each question the script retrieves the top 3 chunks (`top_k=3`), generates an answer, and computes:

| Metric | Definition |
|---|---|
| **Hit Rate@3** | 1 if at least one single retrieved chunk contains *all* expected terms, otherwise 0. |
| **MRR** | Reciprocal rank (1/rank) of the first retrieved chunk that contains all expected terms, or 0 if none does. |
| **Retrieval coverage** | Fraction of expected terms found anywhere in the combined retrieved text. |
| **Answer coverage** | Fraction of expected terms found in the generated answer. |

Matching is case-insensitive substring matching. Run it with:

```bash
python -m src.evalu
```

Results are printed to the console and written to `evaluation/results.csv`.

### Actual results

The committed test set has **2 questions**, run against a single indexed document (a resume PDF):

| # | Question | Expected terms | Hit@3 | MRR | Retrieval coverage | Answer coverage |
|---|---|---|---|---|---|---|
| 1 | List all programming languages explicitly mentioned in the resume | Python, C++, JavaScript | 1 | 0.50 | 100% | 100% |
| 2 | Which technologies are listed for the AI Learning Assistant project? | FastAPI, ChromaDB, Ollama, Llama 3.2 | 1 | 1.00 | 100% | 100% |
| | **Average** | | **100%** | **0.75** | **100%** | **100%** |

What this shows: for these two questions the right evidence was retrieved in the top 3, and every expected term appeared in the answer. For question 1 the first chunk containing all three languages was ranked second, not first, which is why MRR is 0.50.

**Please read these numbers with care.** Two questions on one document is a smoke test, not a benchmark. The scores show the pipeline works end to end; they do not support claims about accuracy in general.

---

## 7. Known Limitations and Failure Analysis

### Observed in the evaluation output

- **Over-inclusive answers.** For question 2 the model answered with a long list that included Python, data-science libraries, certifications, and a general "Programming Languages" section, rather than only the technologies listed for the AI Learning Assistant project. The question was about one project, but the answer mixed in material from other parts of the document. A small 1B-parameter model follows "only answer what was asked" less reliably than a larger one.
- **The metrics cannot see this failure.** Answer coverage only checks that the expected terms appear somewhere in the answer, so an answer that lists everything scores 100%. It rewards recall and never penalizes irrelevant additions. There is no precision, faithfulness, or citation-correctness metric yet.
- **Ranking is imperfect.** On question 1 the best chunk was ranked second (MRR 0.50), so retrieval order can matter even when the hit rate is perfect.

### Design limitations (from the code)

- **Fixed-size character chunking.** Chunks are 800 characters with 100 overlap and cut mid-sentence, mid-list, or mid-table. Information split across a boundary, or across two pages (chunks never span pages), can be retrieved incompletely.
- **Fixed top-3 retrieval with no reranking.** Questions that need many pieces of evidence ("list all ...") or that span several documents can exceed what three chunks hold. There is no similarity threshold, so a low-relevance question still gets three chunks.
- **Small local generator.** `llama3.2:1b` is fast and private but prone to padding, occasional ungrounded phrasing, and weaker instruction following. The "I could not find it" refusal behavior has not been tested with an out-of-scope question.
- **No OCR.** Scanned or image-only PDFs yield no text and are reported as "No extractable text found". Tables, columns, and multi-column layouts may be flattened in a confusing order.
- **Substring-based evaluation.** Matching is exact (case-insensitive) substring matching, so synonyms, abbreviations, or formatting differences (for example "Llama 3.2" vs "Llama3.2") count as misses.
- **Index management.**
  - The collection name is hard-coded as `resume_chunk` even though the app accepts any PDFs.
  - Chunk IDs are `{source}_{page}_{chunk_index}`, so two different files with the same name overwrite each other's chunks.
  - Re-processing upserts but never removes old chunks, so the database grows across sessions and answers can draw from documents uploaded earlier. The "chunks created this session" counter and the "total chunks in database" counter can therefore differ, and there is no in-app way to clear the index.
- **Source display.** Sources are returned as `{source, page}` dictionaries; the UI prints them as raw dictionaries rather than formatted citations, and the answer text does not always cite chunk labels even though the prompt asks it to.
- **Performance.** The embedding model is reloaded each time documents are processed, and everything runs on CPU, so large document sets will be slow.
- **Reproducibility.** `requirements.txt` has no pinned versions, so future releases of the dependencies may change behavior. The evaluation set contains questions specific to one resume that is not included in the repository (uploaded PDFs are git-ignored), so the reported results cannot be reproduced without that file.

### Ideas for improvement

- Grow the evaluation set (dozens of questions across several documents, including unanswerable questions).
- Add precision and faithfulness metrics, for example LLM-as-judge or checking that cited chunks support each claim.
- Sentence- or section-aware chunking, and compare chunk sizes and top-k values systematically.
- Add a reranker and a minimum-similarity cutoff.
- Try a larger Ollama model and compare answer quality.
- Add index management: per-document collections or IDs, delete or reset controls, and duplicate detection by content hash.

---

## License

No license has been specified yet. Add a `LICENSE` file if you want others to be able to reuse the code.
