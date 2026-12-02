import unittest
from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app
from app.services.answer_generator import AnswerGenerator
from app.services.document_extractor import DocumentExtractor
from app.services.models import RetrievalMatch


class EdgeCasesTestCase(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        if hasattr(document_store, "_documents"):
            document_store._documents.clear()
        elif hasattr(document_store, "items"):
            document_store.items.clear()
        if hasattr(document_store, "_next_id"):
            document_store._next_id = 1
        rag_index._chunks.clear()
        rag_index._chunk_tokens.clear()
        rag_index._chunk_ngrams.clear()
        rag_index._idf.clear()

    def test_generator_includes_supporting_citations(self):
        gen = AnswerGenerator()
        matches = [
            RetrievalMatch(1, "قانون العمل", 1, 0, 0.70, "الإجازة السنوية ثلاثون يوما"),
            RetrievalMatch(2, "اللائحة الداخلية", 2, 0, 0.45, "الترقية والعلاوات السنوية"),
        ]
        text = gen.generate("ما الإجازات والترقيات؟", matches)
        self.assertIn("قانون العمل", text)
        self.assertIn("اللائحة الداخلية", text)
        self.assertIn("مصادر داعمة إضافية", text)

    def test_reindexing_same_document_replaces_old_chunks(self):
        doc = document_store.add_document("دليل الإجراءات", "الفقرة الأولى القديمة")
        first_count = rag_index.index_document(doc)
        self.assertEqual(first_count, 1)

        doc.content = "الفقرة الأولى المحدثة"
        doc.pages = DocumentExtractor().extract_text_pages("الفقرة الأولى المحدثة")
        second_count = rag_index.index_document(doc)
        self.assertEqual(second_count, 1)
        self.assertEqual(len(rag_index._chunks), 1)
        self.assertIn("المحدثة", rag_index._chunks[0].raw_text)

    def test_api_ask_out_of_scope_returns_ungrounded_without_hallucination(self):
        self.client.post(
            "/documents",
            json={"title": "لائحة الدوام", "content": "يبدأ الدوام الساعة الثامنة صباحا"},
        )
        res = self.client.post(
            "/ask",
            json={"question": "ما حكم عقود الفضاء الخارجي والنيازك؟", "top_k": 2},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertFalse(body["grounded"])
        self.assertEqual(body["citations"], [])


if __name__ == "__main__":
    unittest.main()
