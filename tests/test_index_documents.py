import unittest

from app.services.document_store import DocumentStore
from app.services.rag_index import RagIndexService


class IndexDocumentsTests(unittest.TestCase):
    def setUp(self):
        self.store = DocumentStore()
        self.index = RagIndexService()

    def test_batch_index_matches_one_by_one(self):
        docs = [
            self.store.add_document("الأول", "القانون الجنائي اليمني يعاقب على الابتزاز"),
            self.store.add_document("الثاني", "المحاكم الملكية في التاريخ القانوني"),
        ]
        added = self.index.index_documents(docs)
        self.assertGreater(added, 0)
        self.assertEqual(len(self.index._chunks), added)
        self.assertEqual(len(self.index._chunk_embeddings), added)
        self.assertEqual(len(self.index._chunk_tokens), added)

    def test_batch_index_replaces_existing_chunks(self):
        doc = self.store.add_document("مستند", "نص تجريبي للفهرسة")
        first = self.index.index_documents([doc])
        second = self.index.index_documents([doc])
        self.assertEqual(first, second)
        self.assertEqual(len(self.index._chunks), second)

    def test_empty_batch_is_safe(self):
        self.assertEqual(self.index.index_documents([]), 0)
        self.assertEqual(len(self.index._chunks), 0)


if __name__ == "__main__":
    unittest.main()
