import unittest

from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app


class RagAPITestCase(unittest.TestCase):
    def setUp(self):
        document_store._documents.clear()
        document_store._next_id = 1
        rag_index._chunks.clear()
        rag_index._chunk_tokens.clear()
        rag_index._idf.clear()
        self.client = TestClient(app)

    def test_upload_and_ask_with_page_citation(self):
        doc_payload = {
            "title": "اللائحة الداخلية",
            "content": (
                "الفصل الأول: ساعات الدوام تبدأ الساعة الثامنة صباحاً.\f"
                "الفصل الثاني: شروط الترقية والعلاوات السنوية للموظفين."
            ),
        }
        up_res = self.client.post("/documents", json=doc_payload)
        self.assertEqual(up_res.status_code, 201)
        self.assertGreaterEqual(up_res.json()["chunks_count"], 2)

        ask_res = self.client.post("/ask", json={"question": "ما شروط الترقية والعلاوات؟"})
        self.assertEqual(ask_res.status_code, 200)
        body = ask_res.json()
        self.assertTrue(body["grounded"])
        self.assertEqual(body["citations"][0]["page_number"], 2)
        self.assertEqual(body["citations"][0]["title"], "اللائحة الداخلية")

    def test_ask_unmatched_question_returns_ungrounded(self):
        res = self.client.post("/ask", json={"question": "ما عاصمة القمر؟"})
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.json()["grounded"])

    def test_ask_empty_question_returns_400(self):
        res = self.client.post("/ask", json={"question": "   "})
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.json()["error"]["status_code"], 400)


if __name__ == "__main__":
    unittest.main()
