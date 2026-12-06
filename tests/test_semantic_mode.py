import unittest

from app.services.document_store import DocumentStore
from app.services.rag_index import RagIndexService

CONCEPTS = [("الوضع", "الولادة", "الأم"), ("المرور", "السر", "كلمة")]


class FakeEmbedder:
    def __init__(self):
        self.embedded = []

    def _vector(self, text):
        counts = [float(sum(word in text for word in group)) for group in CONCEPTS]
        norm = sum(c * c for c in counts) ** 0.5
        return [c / norm for c in counts] if norm else counts

    def embed_passages(self, texts):
        self.embedded.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_queries(self, texts):
        return [self._vector(t) for t in texts]


class SemanticModeTestCase(unittest.TestCase):
    def build(self):
        fake = FakeEmbedder()
        index = RagIndexService(semantic=fake, semantic_min_score=0.5)
        store = DocumentStore()
        doc = store.add_document("دليل", "إجازة الوضع مدتها سبعون يوما\fكلمة المرور تغير كل تسعين يوما")
        index.index_document(doc)
        return index, store, fake

    def test_reports_embedding_similarity_as_score(self):
        index, _, _ = self.build()
        matches = index.retrieve("كم أسبوعا تغيب الأم بعد الولادة؟", top_k=2)
        scores = {m.page_number: m.score for m in matches}
        self.assertEqual(scores[1], 1.0)
        self.assertEqual(scores[2], 0.0)

    def test_rejects_question_without_semantic_match(self):
        index, _, _ = self.build()
        self.assertEqual(index.retrieve("ما عاصمة اليابان؟"), [])

    def test_new_document_does_not_reembed_old_chunks(self):
        index, store, fake = self.build()
        before = len(fake.embedded)
        index.index_document(store.add_document("دليل ثان", "نص جديد مختلف تماما"))
        self.assertEqual(len(fake.embedded) - before, 1)
