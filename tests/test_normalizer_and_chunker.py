import unittest

from app.services.chunker import TextChunker
from app.services.document_store import DocumentStore
from app.services.text_normalizer import ArabicTextNormalizer


class NormalizerAndChunkerTestCase(unittest.TestCase):
    def setUp(self):
        self.normalizer = ArabicTextNormalizer()
        self.store = DocumentStore()

    def test_normalizer_removes_diacritics_and_unifies_alef(self):
        normalized = self.normalizer.normalize("إِجَازَاتٌ أَوَّلِيَّةٌ وَآخَرَى")
        self.assertEqual(normalized, "اجازات اولية واخري")

    def test_chunker_preserves_page_number_and_overlap(self):
        doc = self.store.add_document(
            "نظام العمل",
            ("أ" * 120) + "\f" + ("ب" * 80),
        )
        chunker = TextChunker(chunk_size=100, overlap=20, normalizer=self.normalizer)
        chunks = chunker.chunk_document(doc)

        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].page_number, 1)
        self.assertEqual(chunks[1].page_number, 1)
        self.assertEqual(chunks[2].page_number, 2)
        self.assertEqual(chunks[2].raw_text, "ب" * 80)


if __name__ == "__main__":
    unittest.main()
