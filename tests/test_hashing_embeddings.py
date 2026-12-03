import unittest

from app.services.embeddings import HashingEmbeddingProvider


class HashingEmbeddingsTestCase(unittest.TestCase):
    def setUp(self):
        self.provider = HashingEmbeddingProvider(dim=256)

    def test_embeddings_are_normalized_and_deterministic(self):
        v1 = self.provider.embed_text("إجازة الوضع للموظفات في النظام")
        v2 = self.provider.embed_text("إجازة الوضع للموظفات في النظام")
        self.assertEqual(len(v1), 256)
        self.assertEqual(v1, v2)
        norm = sum(x * x for x in v1) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_similar_arabic_texts_have_higher_similarity_than_unrelated(self):
        q = self.provider.embed_text("مدة إجازة الوضع للموظفة")
        related = self.provider.embed_text("تستحق الموظفة إجازة وضع مدتها ستون يوما")
        unrelated = self.provider.embed_text("معادلة التفاعل الكيميائي للأكسدة والاختزال")
        sim_rel = self.provider.cosine_similarity(q, related)
        sim_unrel = self.provider.cosine_similarity(q, unrelated)
        self.assertGreater(sim_rel, sim_unrel)


if __name__ == "__main__":
    unittest.main()
