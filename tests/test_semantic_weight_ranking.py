import unittest

from app.api.documents import document_store, rag_index


class SemanticWeightRankingTestCase(unittest.TestCase):
    def setUp(self):
        if hasattr(document_store, "_documents"):
            document_store._documents.clear()
        elif hasattr(document_store, "items"):
            document_store.items.clear()
        if hasattr(document_store, "_next_id"):
            document_store._next_id = 1
        rag_index._chunks.clear()
        rag_index._chunk_tokens.clear()
        rag_index._chunk_ngrams.clear()
        if hasattr(rag_index, "_chunk_embeddings"):
            rag_index._chunk_embeddings.clear()
        rag_index._idf.clear()

        doc_a = document_store.add_document(
            title="لائحة الموارد البشرية",
            content="تستحق الموظفة إجازة وضع مدتها ستون يوما بأجر كامل",
        )
        doc_b = document_store.add_document(
            title="تقرير الصيانة",
            content="فحص المضخات الحرارية وتبديل المرشحات في المبنى الإداري",
        )
        rag_index.index_document(doc_a)
        rag_index.index_document(doc_b)
        self.doc_a_id = doc_a.doc_id

    def test_semantic_weight_influences_score_and_top_match(self):
        rag_index._semantic_weight = 0.0
        low_weight_matches = rag_index.retrieve("مدة إجازة الوضع للموظفة", top_k=2)
        self.assertGreater(len(low_weight_matches), 0)
        self.assertEqual(low_weight_matches[0].doc_id, self.doc_a_id)

        rag_index._semantic_weight = 0.5
        high_weight_matches = rag_index.retrieve("مدة إجازة الوضع للموظفة", top_k=2)
        self.assertEqual(high_weight_matches[0].doc_id, self.doc_a_id)
        self.assertGreater(high_weight_matches[0].score, low_weight_matches[0].score)


if __name__ == "__main__":
    unittest.main()
