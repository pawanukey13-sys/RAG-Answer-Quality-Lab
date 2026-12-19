import unittest

from src.generation import build_context
from src.retrivqal import retrieve_chunks, tokenize


class FakeModel:
    def encode(self, text, **kwargs):
        return [0.1, 0.2, 0.3]


class FakeCollection:
    def __init__(self):
        self.ids = ["java-1", "java-2", "resume-1"]
        self.documents = [
            "Java is a programming language. The Java language has classes and methods.",
            "Programming languages include Java and many other languages. This book teaches Java.",
            "Pawan Kumar Ukey\nProgramming Languages: Python, C++, JavaScript.",
        ]
        self.metadatas = [
            {"source": "Java The Complete Reference.pdf", "page": 52},
            {"source": "Java Programming Book.pdf", "page": 16},
            {"source": "pawankumarukey_resume.pdf", "page": 1},
        ]

    def count(self):
        return len(self.ids)

    def query(self, **kwargs):
        # Intentionally place the correct resume chunk third in semantic rank.
        return {
            "ids": [["java-1", "java-2", "resume-1"]],
            "documents": [[self.documents[0], self.documents[1], self.documents[2]]],
            "metadatas": [[self.metadatas[0], self.metadatas[1], self.metadatas[2]]],
            "distances": [[0.10, 0.15, 0.25]],
        }

    def get(self, **kwargs):
        return {
            "ids": self.ids,
            "documents": self.documents,
            "metadatas": self.metadatas,
        }


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.collection = FakeCollection()
        self.model = FakeModel()

    def test_exact_source_terms_can_raise_resume_chunk(self):
        results = retrieve_chunks(
            "What programming languages are explicitly mentioned in Pawan's resume?",
            self.model,
            self.collection,
            top_k=3,
            candidate_k=3,
        )
        self.assertEqual(results[0]["id"], "resume-1")
        self.assertIn("Python", results[0]["text"])
        self.assertIn("bm25_score", results[0])
        self.assertIn("hybrid_score", results[0])

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            retrieve_chunks("   ", self.model, self.collection)

    def test_technical_tokens_are_preserved(self):
        tokens = tokenize("Python, C++, C#, Node.js and .NET")
        self.assertIn("c++", tokens)
        self.assertIn("c#", tokens)
        self.assertIn("node.js", tokens)
        self.assertIn(".net", tokens)

    def test_context_contains_source_page_labels(self):
        context, sources = build_context([
            {"text": "Python is listed.", "metadata": {"source": "resume.pdf", "page": 1}}
        ])
        self.assertIn("[Source 1: resume.pdf, Page 1]", context)
        self.assertEqual(sources, [{"source": "resume.pdf", "page": 1}])


class FakeStoreCollection:
    def __init__(self):
        self.rows = {
            "old-resume-id": {
                "document": "old chunk",
                "embedding": [0.0],
                "metadata": {"source": "resume.pdf", "page": 1},
            },
            "keep-other-doc": {
                "document": "other document",
                "embedding": [0.0],
                "metadata": {"source": "book.pdf", "page": 2},
            },
        }

    def upsert(self, ids, documents, embeddings, metadatas):
        for item_id, document, embedding, metadata in zip(ids, documents, embeddings, metadatas):
            self.rows[item_id] = {
                "document": document, "embedding": embedding, "metadata": metadata
            }

    def get(self, where=None, include=None):
        source = (where or {}).get("source")
        matching = [
            (item_id, row) for item_id, row in self.rows.items()
            if source is None or row["metadata"].get("source") == source
        ]
        return {"ids": [item_id for item_id, _ in matching]}

    def delete(self, ids):
        for item_id in ids:
            self.rows.pop(item_id, None)


class FakeStoreClient:
    def __init__(self, collection):
        self.collection = collection

    def get_or_create_collection(self, **kwargs):
        return self.collection


class StorageTests(unittest.TestCase):
    def test_reprocessing_source_removes_stale_chunks_only_for_that_source(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from src.vectorDB import store_embedding

        collection = FakeStoreCollection()
        fake_module = SimpleNamespace(
            PersistentClient=lambda path: FakeStoreClient(collection)
        )
        chunk = {
            "text": "current chunk",
            "source": "resume.pdf",
            "page": 1,
            "chunk_index": 0,
            "document_id": "newdocumenthash",
            "embedding": [0.1, 0.2],
        }
        with patch.dict(sys.modules, {"chromadb": fake_module}):
            store_embedding([chunk], persist_directory="unused-test-path")

        self.assertIn("newdocumenthash_1_0", collection.rows)
        self.assertNotIn("old-resume-id", collection.rows)
        self.assertIn("keep-other-doc", collection.rows)



class EmbeddingTests(unittest.TestCase):
    def test_embedding_uses_supplied_model_and_preserves_metadata(self):
        from src.embedding import generateEmbeddings

        class Model:
            def encode(self, texts, **kwargs):
                self.received = texts
                return [[0.1, 0.2], [0.3, 0.4]]

        model = Model()
        chunks = [
            {"text": "first", "source": "a.pdf", "page": 1, "chunk_index": 0},
            {"text": "second", "source": "b.pdf", "page": 2, "chunk_index": 0},
        ]
        embedded = generateEmbeddings(chunks, model=model)
        self.assertEqual(model.received, ["first", "second"])
        self.assertEqual(embedded[0]["embedding"], [0.1, 0.2])
        self.assertEqual(embedded[1]["source"], "b.pdf")


class ChunkingTests(unittest.TestCase):
    def test_chunking_preserves_document_identifier(self):
        from src.chunking import createChunk
        pages = [{
            "text": "x" * 1000, "source": "demo.pdf", "page": 3,
            "document_id": "doc123",
        }]
        chunks = createChunk(pages, chunkSize=800, overlap=100)
        self.assertEqual([len(chunk["text"]) for chunk in chunks], [800, 300])
        self.assertTrue(all(chunk["document_id"] == "doc123" for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
