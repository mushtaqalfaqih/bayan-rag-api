import unittest

from app.services.answer_generator import AnswerGenerator
from app.services.rag_index import RetrievalMatch


class AnswerGeneratorTestCase(unittest.TestCase):
    def setUp(self):
        self.generator = AnswerGenerator()

    def test_generate_grounded_answer_includes_citation_and_excerpt(self):
        matches = [
            RetrievalMatch(
                doc_id=1,
                title="قانون العمل",
                page_number=2,
                chunk_index=1,
                score=0.52,
                excerpt="المادة 25: ساعات العمل الرسمية ثماني ساعات يوميا",
            )
        ]
        output = self.generator.generate("كم ساعات العمل الرسمية؟", matches)
        self.assertIn("قانون العمل", output)
        self.assertIn("2", output)
        self.assertIn("ثماني ساعات يوميا", output)

    def test_generate_ungrounded_message_when_no_matches(self):
        output = self.generator.generate("سؤال خارج النطاق", [])
        self.assertEqual(output, AnswerGenerator.UNGROUNDED_MESSAGE)


if __name__ == "__main__":
    unittest.main()
