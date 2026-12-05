import unittest

from app.api.documents import rag_index
from app.services.answer_generator import AnswerGenerator
from app.services.models import RetrievalMatch


class AnswerExtractionTestCase(unittest.TestCase):
    def answer(self, question, excerpt):
        match = RetrievalMatch(1, "دليل", 1, 0, 0.5, excerpt)
        return AnswerGenerator().generate(question, [match], tokenize=rag_index._tokenize)

    def test_drops_unrelated_leading_sentence(self):
        out = self.answer(
            "ما هو الذكاء الاصطناعي الضيق؟",
            "تعمل الروبوتات في المصانع.\nالذكاء الاصطناعي الضيق ينفذ مهمة محددة.",
        )
        self.assertIn("مهمة محددة", out)
        self.assertNotIn("المصانع", out)

    def test_keeps_answer_after_question_line(self):
        out = self.answer(
            "ما هي الرؤية الحاسوبية؟",
            "تعمل الروبوتات في المصانع.\nما هي الرؤية الحاسوبية؟\nمجال لفهم الصور.",
        )
        self.assertIn("فهم الصور", out)
        self.assertNotIn("المصانع", out)
