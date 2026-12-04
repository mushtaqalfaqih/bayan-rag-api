import unittest

from app.services.document_store import DocumentStore


class StoreExportImportTests(unittest.TestCase):
    def test_round_trip_preserves_page_numbers(self):
        source = DocumentStore()
        source.add_document("الأول", "صفحة أولى\fصفحة ثانية\f\fصفحة رابعة")
        exported = source.export_state()

        target = DocumentStore()
        created = target.import_state(exported)
        self.assertEqual(len(created), 1)
        numbers = [p.page_number for p in created[0].pages]
        self.assertEqual(numbers, [1, 2, 4])
        self.assertEqual(target.export_state(), exported)

    def test_invalid_item_leaves_store_untouched(self):
        store = DocumentStore()
        store.add_document("قائم", "نص موجود")
        bad = [
            {"title": "جيد", "pages": [{"page_number": 1, "text": "نص"}]},
            {"title": "", "pages": [{"page_number": 1, "text": "نص"}]},
        ]
        with self.assertRaises(ValueError):
            store.import_state(bad, replace=True)
        self.assertEqual(len(store.list_documents()), 1)
        self.assertEqual(store.list_documents()[0].title, "قائم")

    def test_replace_resets_ids(self):
        store = DocumentStore()
        store.add_document("قديم", "نص قديم")
        items = [{"title": "جديد", "pages": [{"page_number": 1, "text": "نص جديد"}]}]
        created = store.import_state(items, replace=True)
        self.assertEqual([d.doc_id for d in created], [1])
        self.assertEqual(len(store.list_documents()), 1)

    def test_append_keeps_existing_and_continues_ids(self):
        store = DocumentStore()
        store.add_document("قائم", "نص موجود")
        items = [{"title": "مضاف", "pages": [{"page_number": 3, "text": "نص مضاف"}]}]
        created = store.import_state(items)
        self.assertEqual(created[0].doc_id, 2)
        self.assertEqual(len(store.list_documents()), 2)

    def test_rejects_non_list_and_bad_pages(self):
        store = DocumentStore()
        with self.assertRaises(ValueError):
            store.import_state({"title": "x"})
        with self.assertRaises(ValueError):
            store.import_state([{"title": "x", "pages": []}])
        with self.assertRaises(ValueError):
            store.import_state([{"title": "x", "pages": [{"page_number": 0, "text": "نص"}]}])


if __name__ == "__main__":
    unittest.main()
