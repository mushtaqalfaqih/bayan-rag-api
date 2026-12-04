import json
import os
import tempfile
import unittest
from unittest import mock

from starlette.testclient import TestClient

from app.api.documents import document_store, load_state, rag_index
from app.main import app


class StatePersistenceAPITestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "state.json")
        patcher = mock.patch.dict(os.environ, {"BAYAN_STATE_PATH": self.path})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(app)
        self._reset()
        self.addCleanup(self._reset)

    def _reset(self):
        document_store._documents.clear()
        document_store._next_id = 1
        rag_index._chunks = []
        rag_index._rebuild_index()

    def _saved(self):
        with open(self.path, encoding="utf-8") as handle:
            return json.load(handle)

    def test_upload_writes_state_file(self):
        self.client.post("/documents", json={"title": "الابتزاز", "content": "نص عن الابتزاز الإلكتروني"})
        data = self._saved()
        self.assertEqual(len(data["documents"]), 1)
        self.assertEqual(data["documents"][0]["title"], "الابتزاز")

    def test_delete_updates_state_file(self):
        created = self.client.post("/documents", json={"title": "مؤقت", "content": "نص مؤقت"}).json()
        self.client.delete(f"/documents/{created['id']}")
        self.assertEqual(self._saved()["documents"], [])

    def test_import_updates_state_file(self):
        items = [{"title": "مستورد", "pages": [{"page_number": 4, "text": "نص مستورد"}]}]
        self.client.post("/documents/import", json={"documents": items, "replace": True})
        self.assertEqual(self._saved()["documents"][0]["pages"][0]["page_number"], 4)

    def test_load_state_restores_documents_and_search(self):
        self.client.post(
            "/documents",
            json={"title": "الابتزاز", "content": "صفحة أولى\fالابتزاز الإلكتروني جريمة في القانون اليمني"},
        )
        self._reset()
        self.assertEqual(self.client.get("/documents").json()["count"], 0)

        self.assertEqual(load_state(), 1)
        self.assertEqual(self.client.get("/documents").json()["count"], 1)
        search = self.client.get("/documents/search", params={"q": "الابتزاز الإلكتروني"})
        self.assertGreater(search.json()["count"], 0)
        self.assertEqual(search.json()["results"][0]["page_number"], 2)


if __name__ == "__main__":
    unittest.main()
