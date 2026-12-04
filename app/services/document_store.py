from dataclasses import dataclass, field
from typing import Dict, List

from app.services.document_extractor import DocumentExtractor, ExtractedPage


@dataclass
class StoredDocument:
    doc_id: int
    title: str
    pages: List[ExtractedPage] = field(default_factory=list)


class DocumentStore:
    def __init__(self, extractor: DocumentExtractor | None = None):
        self.extractor = extractor or DocumentExtractor()
        self._documents: Dict[int, StoredDocument] = {}
        self._next_id = 1

    def add_document(self, title: str, content: str) -> StoredDocument:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Document 'title' must be a non-empty string")

        pages = self.extractor.extract_text_pages(content)
        doc = StoredDocument(
            doc_id=self._next_id,
            title=title.strip(),
            pages=pages,
        )
        self._documents[self._next_id] = doc
        self._next_id += 1
        return doc

    def list_documents(self) -> List[StoredDocument]:
        return list(self._documents.values())

    def get_document(self, doc_id: int) -> StoredDocument | None:
        return self._documents.get(doc_id)

    def delete_document(self, doc_id: int) -> bool:
        if hasattr(self, '_documents') and isinstance(self._documents, dict):
            return self._documents.pop(doc_id, None) is not None
        if hasattr(self, 'items') and isinstance(self.items, dict):
            return self.items.pop(doc_id, None) is not None
        return False

    def export_state(self) -> List[dict]:
        return [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "pages": [
                    {"page_number": p.page_number, "text": p.text}
                    for p in doc.pages
                ],
            }
            for doc in self._documents.values()
        ]

    def import_state(self, items: List[dict], replace: bool = False) -> List[StoredDocument]:
        if not isinstance(items, list):
            raise ValueError("'documents' must be a list")

        validated = []
        for position, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Document #{position} must be an object")
            title = item.get("title")
            if not isinstance(title, str) or not title.strip():
                raise ValueError(f"Document #{position} has an invalid title")
            raw_pages = item.get("pages")
            if not isinstance(raw_pages, list) or not raw_pages:
                raise ValueError(f"Document #{position} must have a non-empty 'pages' list")
            pages = []
            for page in raw_pages:
                if not isinstance(page, dict):
                    raise ValueError(f"Document #{position} has an invalid page")
                number = page.get("page_number")
                text = page.get("text")
                if not isinstance(number, int) or isinstance(number, bool) or number <= 0:
                    raise ValueError(f"Document #{position} has an invalid page number")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Document #{position} has an empty page text")
                pages.append(ExtractedPage(page_number=number, text=text.strip()))
            validated.append((title.strip(), pages, item.get("doc_id")))

        keep_ids = False
        if replace and any(entry[2] is not None for entry in validated):
            ids = [entry[2] for entry in validated]
            if any(not isinstance(i, int) or isinstance(i, bool) or i <= 0 for i in ids):
                raise ValueError("Every document must have a positive integer 'doc_id'")
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate 'doc_id' values")
            keep_ids = True

        if replace:
            self._documents.clear()
            self._next_id = 1

        created = []
        for title, pages, original_id in validated:
            doc_id = original_id if keep_ids else self._next_id
            doc = StoredDocument(doc_id=doc_id, title=title, pages=pages)
            self._documents[doc_id] = doc
            self._next_id = max(self._next_id, doc_id + 1)
            created.append(doc)
        return created
