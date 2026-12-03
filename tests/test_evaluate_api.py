import unittest
from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app


class EvaluateAPITestCase(unittest.TestCase):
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
        rag_index._idf.clear()

    def test_post_evaluate_returns_metrics_for_indexed_document(self):
        self.client.post(
            "/documents",
            json={
                "title": "دليل الإجازات",
                "content": "تستحق الموظفة إجازة وضع مدتها ستون يوما بأجر كامل",
            },
        )
        res = self.client.post(
            "/evaluate",
            json={
                "top_k": 2,
                "cases": [
                    {
                        "question": "ما مدة إجازة الوضع؟",
                        "expected_title": "دليل الإجازات",
                        "expected_page": 1,
                    }
                ],
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["total_cases"], 1)
        self.assertEqual(data["top_k"], 2)
        self.assertEqual(data["page_hit_rate"], 1.0)
        self.assertEqual(data["title_hit_rate"], 1.0)
        self.assertEqual(data["mrr"], 1.0)

    def test_post_evaluate_empty_cases_returns_400(self):
        res = self.client.post("/evaluate", json={"cases": []})
        self.assertEqual(res.status_code, 400)


if __name__ == "__main__":
    unittest.main()
