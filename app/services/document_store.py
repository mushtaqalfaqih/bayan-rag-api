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
