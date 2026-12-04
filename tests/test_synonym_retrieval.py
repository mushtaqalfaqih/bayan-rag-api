import unittest

from app.services.document_store import DocumentStore
from app.services.rag_index import RagIndexService


class SynonymRetrievalTestCase(unittest.TestCase):
    def setUp(self):
        doc = DocumentStore().add_document(
            "test", "الابتزاز الإلكتروني جريمة يعاقب عليها القانون."
        )
        self.index = RagIndexService()
        self.index.index_document(doc)

    def test_synonym_query_finds_chunk(self):
        for query in ["تشهير الكتروني", "التهديد الإلكتروني"]:
            matches = self.index.retrieve(query, top_k=1)
            self.assertEqual(len(matches), 1, query)

    def test_unrelated_query_returns_nothing(self):
        self.assertEqual(self.index.retrieve("الطقس في صنعاء", top_k=1), [])


if __name__ == "__main__":
    unittest.main()
