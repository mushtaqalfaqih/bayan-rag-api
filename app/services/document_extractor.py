from dataclasses import dataclass
from typing import List


@dataclass
class ExtractedPage:
    page_number: int
    text: str


class DocumentExtractor:
    """Extracts page-indexed text from supported document payloads."""

    def extract_text_pages(self, raw_text: str) -> List[ExtractedPage]:
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("Document content cannot be empty")

        raw_pages = raw_text.split("\f")
        pages: List[ExtractedPage] = []
        for idx, chunk in enumerate(raw_pages, start=1):
            cleaned = chunk.strip()
            if cleaned:
                pages.append(ExtractedPage(page_number=idx, text=cleaned))

        if not pages:
            raise ValueError("No readable text found in document")

        return pages
