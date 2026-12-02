from dataclasses import dataclass
from typing import List

from app.services.document_store import StoredDocument
from app.services.text_normalizer import ArabicTextNormalizer


@dataclass
class TextChunk:
    doc_id: int
    title: str
    page_number: int
    chunk_index: int
    raw_text: str
    normalized_text: str


class TextChunker:
    """Splits document pages into overlapping chunks while preserving citations."""

    def __init__(
        self,
        chunk_size: int = 300,
        overlap: int = 50,
        normalizer: ArabicTextNormalizer | None = None,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.normalizer = normalizer or ArabicTextNormalizer()

    def chunk_document(self, document: StoredDocument) -> List[TextChunk]:
        chunks: List[TextChunk] = []
        step = self.chunk_size - self.overlap
        global_index = 0

        for page in document.pages:
            text = page.text.strip()
            if not text:
                continue

            start = 0
            text_len = len(text)
            while start < text_len:
                end = min(start + self.chunk_size, text_len)
                slice_text = text[start:end].strip()
                if slice_text:
                    chunks.append(
                        TextChunk(
                            doc_id=document.doc_id,
                            title=document.title,
                            page_number=page.page_number,
                            chunk_index=global_index,
                            raw_text=slice_text,
                            normalized_text=self.normalizer.normalize(slice_text),
                        )
                    )
                    global_index += 1

                if end >= text_len:
                    break
                start += step

        return chunks
