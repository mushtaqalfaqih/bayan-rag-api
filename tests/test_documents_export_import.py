import unittest

from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app


class DocumentsExportImportAPITestCase(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        document_store._documents.clear()
        document_store._next_id = 1
        rag_index._chunks = []
        rag_index._rebuild_index()

    def test_export_empty(self):
        response = self.client.get("/documents/export")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"documents": [], "count": 0})

    def test_export_then_import_round_trip_is_searchable(self):
        self.client.post(
            "/documents",
            json={"title": "الابتزاز", "content": "صفحة أولى\fالابتزاز الإلكتروني جريمة في القانون اليمني"},
        )
        exported = self.client.get("/documents/export").json()
        self.assertEqual(exported["count"], 1)

        document_store._documents.clear()
        document_store._next_id = 1
        rag_index._chunks = []
        rag_index._rebuild_index()

        response = self.client.post(
            "/documents/import", json={"documents": exported["documents"]}
        )
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["imported"], 1)
        self.assertGreater(response.json()["chunks_count"], 0)

        search = self.client.get("/documents/search", params={"q": "الابتزاز الإلكتروني"})
        self.assertEqual(search.status_code, 200)
        self.assertGreater(search.json()["count"], 0)
        self.assertEqual(search.json()["results"][0]["page_number"], 2)

    def test_import_replace_clears_old_documents_and_chunks(self):
        self.client.post("/documents", json={"title": "قديم", "content": "نص قديم جدا"})
        items = [{"title": "جديد", "pages": [{"page_number": 5, "text": "نص جديد للاختبار"}]}]
        response = self.client.post(
            "/documents/import", json={"documents": items, "replace": True}
        )
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["total_documents"], 1)
        titles = [d["title"] for d in self.client.get("/documents").json()["documents"]]
        self.assertEqual(titles, ["جديد"])
        self.assertEqual({c.doc_id for c in rag_index._chunks}, {1})

    def test_invalid_import_returns_400_and_keeps_state(self):
        self.client.post("/documents", json={"title": "قائم", "content": "نص قائم"})
        bad = {"documents": [{"title": "", "pages": []}], "replace": True}
        response = self.client.post("/documents/import", json=bad)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.get("/documents").json()["count"], 1)

    def test_invalid_json_and_replace_type(self):
        response = self.client.post(
            "/documents/import", content=b"not json", headers={"content-type": "application/json"}
        )
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/documents/import", json={"documents": [], "replace": "yes"})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
