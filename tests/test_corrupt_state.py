import glob
import json
import os
import tempfile
import unittest
from unittest import mock

from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app


class CorruptStateTestCase(unittest.TestCase):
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

    def _write(self, text):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.environ["BAYAN_STATE_PATH"] = self.path

    def _backups(self):
        return glob.glob(self.path + ".corrupt-*")

    def test_invalid_json_is_backed_up_and_server_starts_empty(self):
        self._write("{not json")
        with self.assertLogs("app.api.documents", level="WARNING"):
            with TestClient(app) as client:
                self.assertEqual(client.get("/documents").json()["count"], 0)
        self.assertFalse(os.path.exists(self.path))
        backups = self._backups()
        self.assertEqual(len(backups), 1)
        with open(backups[0], encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "{not json")

    def test_invalid_structure_is_backed_up(self):
        self._write(json.dumps({"documents": [{"title": "", "pages": []}]}))
        with TestClient(app) as client:
            self.assertEqual(client.get("/documents").json()["count"], 0)
        self.assertEqual(len(self._backups()), 1)

    def test_next_upload_does_not_overwrite_backup(self):
        self._write("{not json")
        with TestClient(app) as client:
            client.post("/documents", json={"title": "new", "content": "new text"})
        backups = self._backups()
        self.assertEqual(len(backups), 1)
        with open(backups[0], encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "{not json")
        with open(self.path, encoding="utf-8") as handle:
            self.assertEqual(len(json.load(handle)["documents"]), 1)


if __name__ == "__main__":
    unittest.main()
