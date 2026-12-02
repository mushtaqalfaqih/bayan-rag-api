import unittest

from app.services.document_store import DocumentStore
from app.services.evaluator import RetrievalEvaluator
from app.services.rag_index import RagIndexService
from eval.benchmark_cases import EVAL_CASES, SAMPLE_DOCUMENTS


class SemanticRetrievalTestCase(unittest.TestCase):
    def test_hybrid_retrieval_improves_benchmark_accuracy(self):
        store = DocumentStore()
        index = RagIndexService()
        for title, content in SAMPLE_DOCUMENTS:
            index.index_document(store.add_document(title, content))

        report = RetrievalEvaluator(index).evaluate(EVAL_CASES, top_k=2)
        self.assertGreaterEqual(report.page_hit_rate, 0.875)
        self.assertGreaterEqual(report.title_hit_rate, 0.875)


if __name__ == "__main__":
    unittest.main()
