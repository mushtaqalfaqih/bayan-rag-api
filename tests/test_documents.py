import unittest

from starlette.testclient import TestClient

from app.api.documents import document_store
from app.main import app
from app.services.document_store import DocumentStore


class DocumentsAPITestCase(unittest.TestCase):
    def setUp(self):
        document_store._documents.clear()
        document_store._next_id = 1
        self.client = TestClient(app)

    def test_upload_and_list_arabic_document(self):
        payload = {
            "title": "قانون العمل",
            "content": "المادة 1: ساعات العمل\fالمادة 2: الإجازات السنوية",
        }
        res = self.client.post("/documents", json=payload)
        self.assertEqual(res.status_code, 201)
        body = res.json()
        self.assertEqual(body["id"], 1)
        self.assertEqual(body["title"], "قانون العمل")
        self.assertEqual(body["pages_count"], 2)

        listed = self.client.get("/documents")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()["count"], 1)

    def test_upload_empty_content_returns_400(self):
        res = self.client.post("/documents", json={"title": "فارغ", "content": "   "})
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.json()["error"]["status_code"], 400)

    def test_store_adds_and_retrieves_document(self):
        store = DocumentStore()
        doc = store.add_document("لائحة", "صفحة أولى\fصفحة ثانية")
        self.assertEqual(len(doc.pages), 2)
        self.assertIsNotNone(store.get_document(doc.doc_id))


if __name__ == "__main__":
    unittest.main()
