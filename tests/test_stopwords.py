import unittest

from app.services.document_store import DocumentStore
from app.services.rag_index import RagIndexService


class StopwordTestCase(unittest.TestCase):
    def setUp(self):
        text = "الذكاء الاصطناعي هو فرع من فروع علوم الحاسوب يهدف إلى بناء أنظمة قادرة."
        doc = DocumentStore().add_document("ai", text)
        self.index = RagIndexService()
        self.index.index_document(doc)

    def test_question_sharing_only_stopwords_returns_nothing(self):
        self.assertEqual(self.index.retrieve("من هو رئيس فرنسا", top_k=3), [])

    def test_real_question_still_matches(self):
        matches = self.index.retrieve("ايش الذكاء الاصطناعي", top_k=1)
        self.assertEqual(len(matches), 1)


if __name__ == "__main__":
    unittest.main()
