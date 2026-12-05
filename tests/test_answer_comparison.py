import unittest

from app.api.documents import rag_index
from app.services.answer_generator import AnswerGenerator
from app.services.models import RetrievalMatch

TYPES = (
    "1. الذكاء الاصطناعي الضيق:\n   أنظمة متخصصة في مهمة محددة.\n"
    "2. الذكاء الاصطناعي العام:\n   نظام نظري يفهم أي مهمة فكرية.\n"
    "3. الذكاء الاصطناعي الفائق:\n   مرحلة مستقبلية."
)


class AnswerComparisonTestCase(unittest.TestCase):
    def test_comparison_includes_both_sides_only(self):
        match = RetrievalMatch(1, "دليل", 1, 0, 0.5, TYPES)
        out = AnswerGenerator().generate("ما الفرق بين الذكاء الضيق والعام؟", [match], tokenize=rag_index._tokenize)
        self.assertIn("مهمة محددة", out)
        self.assertIn("نظام نظري", out)
        self.assertNotIn("مرحلة مستقبلية", out)

    def test_ordinary_question_has_no_sides(self):
        self.assertIsNone(AnswerGenerator()._comparison_sides("ما هو الذكاء الضيق؟"))
