import unittest

from app.api.documents import rag_index


class TokenizerPunctuationTestCase(unittest.TestCase):
    def test_arabic_punctuation_is_not_part_of_words(self):
        tokens = rag_index._tokenize("الضيق؟ العام، الفائق؛")
        for word in ("الضيق", "العام", "الفائق"):
            self.assertIn(word, tokens)
        self.assertFalse([t for t in tokens if set(t) & set("؟،؛")])
