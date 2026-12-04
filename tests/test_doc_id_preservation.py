import unittest

from app.services.document_store import DocumentStore


def item(title, doc_id=None):
    entry = {"title": title, "pages": [{"page_number": 1, "text": "نص " + title}]}
    if doc_id is not None:
        entry["doc_id"] = doc_id
    return entry


class DocIdPreservationTests(unittest.TestCase):
    def test_export_includes_doc_id(self):
        store = DocumentStore()
        store.add_document("أ", "نص")
        self.assertEqual(store.export_state()[0]["doc_id"], 1)

    def test_replace_preserves_ids_and_continues_after_max(self):
        store = DocumentStore()
        created = store.import_state([item("ب", 2), item("د", 5)], replace=True)
        self.assertEqual([d.doc_id for d in created], [2, 5])
        self.assertEqual(store.add_document("جديد", "نص").doc_id, 6)

    def test_append_ignores_incoming_ids(self):
        store = DocumentStore()
        store.add_document("قائم", "نص")
        created = store.import_state([item("مضاف", 1)])
        self.assertEqual(created[0].doc_id, 2)

    def test_invalid_or_duplicate_ids_raise_and_keep_store(self):
        store = DocumentStore()
        store.add_document("قائم", "نص")
        cases = [
            [item("أ", 1), item("ب", 1)],
            [item("أ", 1), item("ب")],
            [item("أ", 0)],
        ]
        for bad in cases:
            with self.assertRaises(ValueError):
                store.import_state(bad, replace=True)
        self.assertEqual([d.title for d in store.list_documents()], ["قائم"])

    def test_replace_without_ids_renumbers(self):
        store = DocumentStore()
        created = store.import_state([item("أ"), item("ب")], replace=True)
        self.assertEqual([d.doc_id for d in created], [1, 2])


if __name__ == "__main__":
    unittest.main()
