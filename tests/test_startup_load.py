import json
import os
import tempfile
import unittest
from unittest import mock

from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app


class StartupLoadTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "state.json")
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._reset()
        self.addCleanup(self._reset)

    def _reset(self):
        document_store._documents.clear()
        document_store._next_id = 1
        rag_index._chunks = []
        rag_index._rebuild_index()

    def test_startup_loads_saved_documents_with_original_ids(self):
        state = {
            "version": 1,
            "documents": [
                {
                    "doc_id": 3,
                    "title": "الابتزاز",
                    "pages": [{"page_number": 2, "text": "الابتزاز الإلكتروني جريمة في القانون اليمني"}],
                }
            ],
        }
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(state, handle, ensure_ascii=False)
        os.environ["BAYAN_STATE_PATH"] = self.path

        with TestClient(app) as client:
            listed = client.get("/documents").json()
            self.assertEqual(listed["count"], 1)
            self.assertEqual(listed["documents"][0]["id"], 3)
            search = client.get("/documents/search", params={"q": "الابتزاز الإلكتروني"})
            self.assertGreater(search.json()["count"], 0)
            self.assertEqual(search.json()["results"][0]["page_number"], 2)

    def test_startup_without_env_var_is_empty(self):
        os.environ.pop("BAYAN_STATE_PATH", None)
        with TestClient(app) as client:
            self.assertEqual(client.get("/documents").json()["count"], 0)

    def test_startup_with_missing_file_is_empty(self):
        os.environ["BAYAN_STATE_PATH"] = self.path
        with TestClient(app) as client:
            self.assertEqual(client.get("/documents").json()["count"], 0)


if __name__ == "__main__":
    unittest.main()
