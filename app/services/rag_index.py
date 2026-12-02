from dataclasses import dataclass
import math
import re
from typing import Dict, List

from app.services.chunker import TextChunk, TextChunker
from app.services.document_store import StoredDocument
from app.services.text_normalizer import ArabicTextNormalizer

_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+")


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


class RagIndexService:
    """Indexes chunks and retrieves cited passages for Arabic questions."""

    def __init__(
        self,
        chunker: TextChunker | None = None,
        normalizer: ArabicTextNormalizer | None = None,
    ):
        self.normalizer = normalizer or ArabicTextNormalizer()
        self.chunker = chunker or TextChunker(normalizer=self.normalizer)
        self._chunks: List[TextChunk] = []
        self._chunk_tokens: List[Dict[str, int]] = []
        self._idf: Dict[str, float] = {}

    def _strip_arabic_prefixes(self, token: str) -> str:
        prefixes = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ك")
        current = token
        for p in prefixes:
            if current.startswith(p) and len(current) - len(p) >= 2:
                current = current[len(p):]
                break
        return current

    def _tokenize(self, text: str) -> Dict[str, int]:
        norm = self.normalizer.normalize(text)
        counts: Dict[str, int] = {}
        for tok in _TOKEN_RE.findall(norm):
            if len(tok) > 1:
                stemmed = self._strip_arabic_prefixes(tok)
                for term in {tok, stemmed}:
                    if len(term) > 1:
                        counts[term] = counts.get(term, 0) + 1
        return counts

    def _rebuild_index(self) -> None:
        total_docs = len(self._chunks)
        self._chunk_tokens = [self._tokenize(c.normalized_text) for c in self._chunks]
        self._idf = {}
        if total_docs == 0:
            return

        df: Dict[str, int] = {}
        for tf_map in self._chunk_tokens:
            for term in tf_map:
                df[term] = df.get(term, 0) + 1

        for term, doc_freq in df.items():
            self._idf[term] = math.log((1.0 + total_docs) / (1.0 + doc_freq)) + 1.0

    def index_document(self, document: StoredDocument) -> int:
        # Remove any previous chunks for the same document ID to stay idempotent
        self._chunks = [c for c in self._chunks if c.doc_id != document.doc_id]
        new_chunks = self.chunker.chunk_document(document)
        self._chunks.extend(new_chunks)
        self._rebuild_index()
        return len(new_chunks)

    def retrieve(self, question: str, top_k: int = 3) -> List[RetrievalMatch]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self._chunks:
            return []

        q_tokens = self._tokenize(question)
        if not q_tokens:
            return []

        q_weights: Dict[str, float] = {
            term: tf * self._idf.get(term, 1.0) for term, tf in q_tokens.items()
        }
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

        scored: List[RetrievalMatch] = []
        for chunk, c_tokens in zip(self._chunks, self._chunk_tokens):
            if not c_tokens:
                continue
            c_weights: Dict[str, float] = {
                term: tf * self._idf.get(term, 1.0) for term, tf in c_tokens.items()
            }
            c_norm = math.sqrt(sum(w * w for w in c_weights.values())) or 1.0

            dot = sum(
                q_weights[t] * c_weights[t]
                for t in q_weights
                if t in c_weights
            )
            score = dot / (q_norm * c_norm)
            if score > 0.0:
                scored.append(
                    RetrievalMatch(
                        doc_id=chunk.doc_id,
                        title=chunk.title,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        score=round(score, 4),
                        excerpt=chunk.raw_text,
                    )
                )

        scored.sort(key=lambda m: (-m.score, m.doc_id, m.page_number, m.chunk_index))
        return scored[:top_k]

    def answer_question(self, question: str, top_k: int = 3) -> RagAnswer:
        matches = self.retrieve(question=question, top_k=top_k)
        if not matches:
            return RagAnswer(
                question=question.strip(),
                answer="لم يتم العثور على معلومة كافية في المستندات المرفوعة للإجابة عن هذا السؤال.",
                citations=[],
                grounded=False,
            )

        best = matches[0]
        summary_lines = [
            f"بناءً على المستند ({best.title} - صفحة {best.page_number}): {best.excerpt}"
        ]
        if len(matches) > 1:
            extra_refs = "، ".join(
                f"{m.title} (ص {m.page_number})" for m in matches[1:]
            )
            summary_lines.append(f"مراجع إضافية ذات صلة: {extra_refs}.")

        return RagAnswer(
            question=question.strip(),
            answer="\n".join(summary_lines),
            citations=matches,
            grounded=True,
        )
