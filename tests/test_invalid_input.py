import unittest

from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app


class InvalidInputTestCase(unittest.TestCase):
    def setUp(self):
        self._reset()
        self.addCleanup(self._reset)
        self.client = TestClient(app)

    def _reset(self):
        document_store._documents.clear()
        document_store._next_id = 1
        rag_index._chunks = []
        rag_index._rebuild_index()

    def _post_raw(self, path, raw):
        return self.client.post(path, content=raw, headers={"Content-Type": "application/json"})

    def test_create_rejects_bad_bodies(self):
        self.assertEqual(self._post_raw("/documents", "{bad").status_code, 400)
        self.assertEqual(self._post_raw("/documents", "[1, 2]").status_code, 400)
        self.assertEqual(self.client.post("/documents", json={"content": "text"}).status_code, 400)
        self.assertEqual(self.client.post("/documents", json={"title": "t", "content": ""}).status_code, 400)
        self.assertEqual(self.client.get("/documents").json()["count"], 0)

    def test_ask_rejects_bad_input(self):
        self.client.post("/documents", json={"title": "t", "content": "الابتزاز الإلكتروني جريمة"})
        for body in [
            {"question": ""},
            {"question": "الابتزاز", "top_k": -1},
            {"question": "الابتزاز", "top_k": "3"},
            {"question": "الابتزاز", "top_k": True},
        ]:
            self.assertEqual(self.client.post("/ask", json=body).status_code, 400, body)
        self.assertEqual(self._post_raw("/ask", "{bad").status_code, 400)

    def test_search_rejects_bad_params(self):
        self.assertEqual(self.client.get("/documents/search").status_code, 400)
        self.assertEqual(self.client.get("/documents/search", params={"q": "x", "limit": 0}).status_code, 400)
        self.assertEqual(self.client.get("/documents/search", params={"q": "x", "limit": "abc"}).status_code, 400)

    def test_delete_rejects_bad_or_missing_id(self):
        self.assertEqual(self.client.delete("/documents/abc").status_code, 404)
        self.assertEqual(self.client.delete("/documents/0").status_code, 400)
        self.assertEqual(self.client.delete("/documents/999").status_code, 404)

    def test_import_rejects_bad_payloads_and_keeps_store(self):
        self.client.post("/documents", json={"title": "t", "content": "نص قائم"})
        self.assertEqual(self.client.post("/documents/import", json={"documents": [], "replace": "yes"}).status_code, 400)
        self.assertEqual(self.client.post("/documents/import", json={"documents": [{"title": ""}]}).status_code, 400)
        self.assertEqual(self._post_raw("/documents/import", "[1]").status_code, 400)
        self.assertEqual(self.client.get("/documents").json()["count"], 1)


if __name__ == "__main__":
    unittest.main()
