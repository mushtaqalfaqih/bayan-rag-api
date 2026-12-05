import unittest
from types import SimpleNamespace

from app.api.documents import rag_index
from app.services.chunker import TextChunk
from app.services.models import RetrievalMatch

HEAD = "يشترط في العرف ركنان\nتكرار العمل بقاعدة فترة من"
TAIL = "بقاعدة فترة من\nالزمن، وركناً معنوياً."


class AnswerContinuationTestCase(unittest.TestCase):
    def extend(self, next_page):
        index = SimpleNamespace(_chunks=[TextChunk(1, "دليل", next_page, 1, TAIL, "")])
        match = RetrievalMatch(1, "دليل", 11, 0, 0.5, HEAD)
        result = type(rag_index)._with_continuation(index, match)
        self.assertEqual(match.excerpt, HEAD)
        return result.excerpt

    def test_appends_next_chunk_without_repeating_overlap(self):
        self.assertEqual(self.extend(11), HEAD + "\nالزمن، وركناً معنوياً.")

    def test_does_not_cross_into_another_page(self):
        self.assertEqual(self.extend(12), HEAD)
