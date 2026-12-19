# Failure Analysis — RAG Answer Quality Lab

## Scope and evidence available

The submitted source archive contains the Streamlit application, PDF ingestion, character-based chunking, MiniLM embedding generation, ChromaDB storage/retrieval, Ollama generation, and a two-question evaluation file. It does not contain the 20 source PDFs, the persistent ChromaDB index, or execution logs from the user's machine. Therefore, this document distinguishes code-level risks from measured failures. No new runtime scores are claimed.

## Observed evaluation design weaknesses

1. **Very small benchmark:** the supplied evaluation file has only two questions. It cannot establish performance across a collection of 20 or more documents.
2. **Overly strict relevance condition in the original evaluator:** the old MRR calculation treated a chunk as relevant only when that single chunk contained every expected term. Evidence split across chunks could be retrieved correctly but still be counted as irrelevant.
3. **Metric naming risk:** answer coverage is a keyword-overlap ratio. It does not measure whether each generated claim is supported by retrieved evidence. Calling it faithfulness would be incorrect.
4. **Potentially broad answer scope:** the saved answer to the AI Learning Assistant question includes many technologies and even certifications, programming languages, and general ML concepts. This indicates that the answer may not be tightly scoped to the asked project. It requires source-level human verification.
5. **No annotated relevant sources:** the current gold questions do not specify expected source filenames, making retrieval evaluation dependent on keyword annotations alone.

## Likely technical failure modes

- Image-only/scanned PDFs are skipped because ingestion extracts selectable text only; OCR is absent.
- Fixed character windows may split sentences, tables, or related facts across chunks.
- Top-3 retrieval may omit evidence when a question requires several documents or multiple chunks.
- A small local generation model can omit list items, mix adjacent sections, or make claims not supported by context.
- Persistent ChromaDB storage can retain stale chunks when documents are replaced or removed; the application does not implement a full index rebuild or deletion workflow.
- The prompt asks the model to cite source labels, but the application displays source metadata separately; answer text citations are not independently validated.

## Corrective actions included

- Reworked Hit Rate@K and MRR to identify a relevant chunk when it contains at least one expected term or belongs to an explicitly annotated relevant source.
- Kept retrieval term coverage and answer term coverage separate and clearly named them as lexical metrics.
- Left faithfulness unscored rather than presenting keyword overlap as faithfulness.
- Added aggregate JSON output and documented how to expand the benchmark.

## Required next validation

1. Confirm that at least 20 documents are successfully indexed, not merely selected in the uploader.
2. Create at least 20–30 manually checked questions across the documents, including multi-document and unanswerable questions.
3. Annotate expected terms and exact relevant source filenames for each question.
4. Run `python -m src.evalu` against the local index and retain the generated CSV/JSON.
5. Manually inspect each generated answer claim against its retrieved source passages; report faithfulness only after this review.
6. Test scanned PDFs, stale-index behavior, and questions whose evidence is split across multiple chunks.

## Conclusion

The project has a functioning basic RAG pipeline, but the original two-question lexical evaluation is not sufficient evidence of answer quality or faithfulness. The corrected evaluator improves the retrieval metric definition, but a representative quality claim still requires a larger gold-standard dataset and a real run against the user's indexed documents and Ollama instance.
