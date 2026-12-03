import unittest
from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app


class HybridSemanticScoringTestCase(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        if hasattr(document_store, "_documents"):
            document_store._documents.clear()
        elif hasattr(document_store, "items"):
            document_store.items.clear()
        if hasattr(document_store, "_next_id"):
            document_store._next_id = 1
        rag_index._chunks.clear()
        rag_index._chunk_tokens.clear()
        rag_index._chunk_ngrams.clear()
        if hasattr(rag_index, "_chunk_embeddings"):
            rag_index._chunk_embeddings.clear()
        rag_index._idf.clear()

    def test_semantic_embeddings_kept_in_sync_on_upload_and_delete(self):
        created = self.client.post(
            "/documents",
            json={
                "title": "لائحة الإجازات",
                "content": "تستحق الموظفة إجازة وضع مدتها ستون يوما بأجر كامل",
            },
        )
        self.assertEqual(created.status_code, 201)
        doc_id = created.json()["id"]
        self.assertEqual(len(rag_index._chunk_embeddings), len(rag_index._chunks))
        self.assertGreater(len(rag_index._chunk_embeddings), 0)

        ask_res = self.client.post("/ask", json={"question": "كم مدة إجازة الوضع للموظفة؟"})
        self.assertEqual(ask_res.status_code, 200)
        self.assertTrue(ask_res.json()["grounded"])

        deleted = self.client.delete(f"/documents/{doc_id}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(len(rag_index._chunk_embeddings), len(rag_index._chunks))


if __name__ == "__main__":
    unittest.main()
