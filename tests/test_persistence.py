import os
import tempfile
import unittest

from app.services.document_store import DocumentStore
from app.services.persistence import JsonStatePersistence


class JsonStatePersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "state.json")

    def test_save_then_load_round_trip(self):
        source = DocumentStore()
        source.add_document("الأول", "صفحة أولى\fصفحة ثانية")
        JsonStatePersistence(self.path).save(source)

        target = DocumentStore()
        loaded = JsonStatePersistence(self.path).load(target)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(target.export_state(), source.export_state())

    def test_load_missing_file_returns_empty(self):
        self.assertEqual(JsonStatePersistence(self.path).load(DocumentStore()), [])

    def test_load_corrupt_file_raises_and_keeps_store(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        store = DocumentStore()
        store.add_document("قائم", "نص")
        with self.assertRaises(ValueError):
            JsonStatePersistence(self.path).load(store)
        self.assertEqual(len(store.list_documents()), 1)

    def test_save_leaves_no_temp_files_and_keeps_arabic_readable(self):
        store = DocumentStore()
        store.add_document("عنوان", "نص عربي")
        JsonStatePersistence(self.path).save(store)
        self.assertEqual(os.listdir(self.tmp.name), ["state.json"])
        with open(self.path, encoding="utf-8") as handle:
            self.assertIn("نص عربي", handle.read())


if __name__ == "__main__":
    unittest.main()
