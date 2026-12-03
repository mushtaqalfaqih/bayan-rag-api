import unittest
from starlette.testclient import TestClient

from app.api.documents import document_store, rag_index
from app.main import app


class DeleteDocumentAPITestCase(unittest.TestCase):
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

    def test_delete_existing_document_removes_chunks_and_returns_200(self):
        created = self.client.post(
            '/documents',
            json={'title': 'وثيقة مؤقتة', 'content': 'محتوى اختباري للحذف'},
        )
        self.assertEqual(created.status_code, 201)
        doc_id = created.json()['id']
        self.assertGreaterEqual(len(rag_index._chunks), 1)

        deleted = self.client.delete(f'/documents/{doc_id}')
        self.assertEqual(deleted.status_code, 200)
        body = deleted.json()
        self.assertTrue(body['deleted'])
        self.assertEqual(body['doc_id'], doc_id)
        self.assertEqual(len(rag_index._chunks), 0)

    def test_delete_missing_document_returns_404(self):
        res = self.client.delete('/documents/9999')
        self.assertEqual(res.status_code, 404)


if __name__ == '__main__':
    unittest.main()
