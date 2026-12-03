import unittest
from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app


class DocumentSearchAPITestCase(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        if hasattr(document_store, '_documents'):
            document_store._documents.clear()
        elif hasattr(document_store, 'items'):
            document_store.items.clear()
        if hasattr(document_store, '_next_id'):
            document_store._next_id = 1
        rag_index._chunks.clear()
        rag_index._chunk_tokens.clear()
        rag_index._chunk_ngrams.clear()
        rag_index._idf.clear()

    def test_search_documents_returns_matching_page_and_excerpt(self):
        self.client.post(
            '/documents',
            json={'title': 'دليل العقود', 'content': 'يلتزم الطرفان بتسليم البضاعة خلال خمسة عشر يوما'},
        )
        res = self.client.get('/documents/search', params={'q': 'تسليم البضاعة', 'limit': 3})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertGreaterEqual(body['count'], 1)
        self.assertEqual(body['results'][0]['title'], 'دليل العقود')
        self.assertEqual(body['results'][0]['page_number'], 1)

    def test_search_documents_without_query_returns_400(self):
        res = self.client.get('/documents/search')
        self.assertEqual(res.status_code, 400)


if __name__ == '__main__':
    unittest.main()
