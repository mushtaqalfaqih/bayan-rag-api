from dataclasses import dataclass
from typing import List


@dataclass
class RetrievalMatch:
    doc_id: int
    title: str
    page_number: int
    chunk_index: int
    score: float
    excerpt: str


@dataclass
class RagAnswer:
    question: str
    answer: str
    citations: List[RetrievalMatch]
    grounded: bool
