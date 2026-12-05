import unittest

from app.api.documents import rag_index
from app.services.answer_generator import AnswerGenerator
from app.services.models import RetrievalMatch

INTRO = (
    "====================\n   دليل شامل: مدخل إلى عالم الذكاء الاصطناعي\n====================\n\n"
    "1. ما هو الذكاء الاصطناعي (AI)؟\n--------------------\n"
    "الذكاء الاصطناعي هو فرع من فروع علوم الحاسوب"
)
TYPES = (
    "أ) حسب القدرات:\n   1. الذكاء الاصطناعي الضيق (Narrow/Weak AI):\n"
    "      أنظمة متخصصة في مهمة محددة جداً."
)


class AnswerAcrossMatchesTestCase(unittest.TestCase):
    def answer(self, question):
        matches = [
            RetrievalMatch(1, "دليل", 1, 0, 0.73, INTRO),
            RetrievalMatch(1, "دليل", 1, 5, 0.57, TYPES),
        ]
        return AnswerGenerator().generate(question, matches, tokenize=rag_index._tokenize)

    def test_picks_best_sentence_from_any_match(self):
        out = self.answer("ما هو الذكاء الاصطناعي الضيق؟")
        self.assertIn("مهمة محددة", out)
        self.assertNotIn("دليل شامل", out)

    def test_title_does_not_replace_the_definition(self):
        out = self.answer("ما هو الذكاء الاصطناعي؟")
        self.assertIn("فرع من فروع", out)
        self.assertNotIn("دليل شامل", out)
