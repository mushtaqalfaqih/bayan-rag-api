import unittest

from app.services.document_store import DocumentStore
from app.services.evaluator import EvalCase, RetrievalEvaluator
from app.services.rag_index import RagIndexService


class EvaluatorTestCase(unittest.TestCase):
    def setUp(self):
        store = DocumentStore()
        doc = store.add_document(
            "النظام الأساسي",
            "الباب الأول: الأحكام العامة والهوية\fالباب الثاني: الحقوق والواجبات الأساسية",
        )
        self.index = RagIndexService()
        self.index.index_document(doc)
        self.evaluator = RetrievalEvaluator(self.index)

    def test_evaluator_metrics_on_matching_cases(self):
        cases = [
            EvalCase("ما الأحكام العامة والهوية؟", "النظام الأساسي", 1),
            EvalCase("ما الحقوق والواجبات الأساسية؟", "النظام الأساسي", 2),
        ]
        report = self.evaluator.evaluate(cases, top_k=2)
        self.assertEqual(report.total_cases, 2)
        self.assertEqual(report.page_hit_rate, 1.0)
        self.assertEqual(report.title_hit_rate, 1.0)
        self.assertEqual(report.mrr, 1.0)

    def test_evaluator_empty_cases(self):
        report = self.evaluator.evaluate([], top_k=3)
        self.assertEqual(report.total_cases, 0)
        self.assertEqual(report.page_hit_rate, 0.0)
        self.assertEqual(report.mrr, 0.0)


if __name__ == "__main__":
    unittest.main()
