from app.services.embeddings import HashingEmbeddingProvider
from dataclasses import dataclass
import math
import re
from typing import Dict, List, Set

import dataclasses
from app.services.answer_generator import AnswerGenerator
from app.services.models import RagAnswer, RetrievalMatch
from app.services.chunker import TextChunk, TextChunker
from app.services.document_store import StoredDocument
from app.services.text_normalizer import ArabicTextNormalizer
from app.services.semantic import SemanticEmbedder, dot

_TOKEN_RE = re.compile(r"\w+")
_RRF_K = 60
_STOPWORDS = frozenset(
    "من هو هي هم هذا هذه ذلك تلك ما ماذا هل كيف لماذا اين متي "
    "في علي الي عن مع التي الذي الذين كان كانت يكون ان او ثم قد لا لم لن "
    "ايش شنو وش".split()
)
_AR_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ك")
_SYNONYM_GROUPS: List[Set[str]] = [
    {"سريه", "كتمان", "حفاظ", "حفظ", "التزام", "يلتزم", "اسرار"},
    {"منشاه", "مؤسسه", "شركه", "عمل", "جهه"},
    {"مكافاه", "تعويض", "نهايه", "خدمه", "مستحقات"},
    {"عقوبه", "جزاء", "مخالفه", "انذار", "خصم", "غياب"},
    {"مده", "فتره", "ساعات", "دوام", "اجازه"},
    {"ابتزاز", "تهديد", "تشهير", "مساومه"},
    {"جريمه", "جنايه", "جنحه", "مخالفه"},
]


class RagIndexService:
    """Hybrid lexical TF-IDF + Arabic prefix/synonym + char n-gram retrieval."""

    def __init__(
        self,
        chunker: TextChunker | None = None,
        normalizer: ArabicTextNormalizer | None = None,
        semantic: SemanticEmbedder | None = None,
        semantic_min_score: float = 0.8,
    ):
        self.normalizer = normalizer or ArabicTextNormalizer()
        self.chunker = chunker or TextChunker(normalizer=self.normalizer)
        self.generator = AnswerGenerator()
        self._chunks: List[TextChunk] = []
        self._chunk_tokens: List[Dict[str, float]] = []
        self._chunk_ngrams: List[Set[str]] = []
        self._idf: Dict[str, float] = {}
        self._synonym_map: Dict[str, Set[str]] = self._build_synonym_map()
        self._embedder = HashingEmbeddingProvider(dim=256)
        self._semantic_weight = 0.25
        self._tfidf_weight = 0.85
        self._ngram_weight = 0.15
        self._min_score = 0.08
        self._expand_synonyms = True
        self._chunk_embeddings = []
        self._semantic = semantic
        self._semantic_min_score = semantic_min_score
        self._semantic_vectors: Dict[str, List[float]] = {}

    @staticmethod
    def _build_synonym_map() -> Dict[str, Set[str]]:
        mapping: Dict[str, Set[str]] = {}
        for group in _SYNONYM_GROUPS:
            for term in group:
                mapping.setdefault(term, set()).update(group - {term})
        return mapping

    @staticmethod
    def _strip_arabic_prefixes(token: str) -> str:
        for p in _AR_PREFIXES:
            if token.startswith(p) and len(token) - len(p) >= 2:
                return token[len(p):]
        return token

    def _char_ngrams(self, text: str, n: int = 3) -> Set[str]:
        compact = "".join(re.findall(r"[\u0600-\u06FF]", text))
        if len(compact) < n:
            return {compact} if compact else set()
        return {compact[i : i + n] for i in range(len(compact) - n + 1)}

    def _tokenize(self, text: str, *, expand_synonyms: bool = False) -> Dict[str, float]:
        norm = self.normalizer.normalize(text, normalize_taa_marbuta=True)
        weights: Dict[str, float] = {}
        for tok in _TOKEN_RE.findall(norm):
            if len(tok) <= 1 or tok in _STOPWORDS:
                continue
            stemmed = self._strip_arabic_prefixes(tok)
            for term in {tok, stemmed}:
                if len(term) > 1:
                    weights[term] = weights.get(term, 0.0) + 1.0
            if expand_synonyms:
                for syn in self._synonym_map.get(stemmed, set()) | self._synonym_map.get(tok, set()):
                    if len(syn) > 1:
                        weights[syn] = weights.get(syn, 0.0) + 0.45
        return weights

    def _rebuild_index(self) -> None:
        total_docs = len(self._chunks)
        self._chunk_tokens = [self._tokenize(c.normalized_text) for c in self._chunks]
        self._chunk_ngrams = [self._char_ngrams(c.normalized_text) for c in self._chunks]
        if not hasattr(self, '_embedder'):
            self._embedder = HashingEmbeddingProvider(dim=256)
        self._chunk_embeddings = [self._embedder.embed_text(c.normalized_text) for c in self._chunks]
        self._embed_new_chunks()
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
        self._chunks = [c for c in self._chunks if c.doc_id != document.doc_id]
        new_chunks = self.chunker.chunk_document(document)
        self._chunks.extend(new_chunks)
        self._rebuild_index()
        return len(new_chunks)

    def index_documents(self, documents: List[StoredDocument]) -> int:
        incoming_ids = {d.doc_id for d in documents}
        self._chunks = [c for c in self._chunks if c.doc_id not in incoming_ids]
        added = 0
        for document in documents:
            new_chunks = self.chunker.chunk_document(document)
            self._chunks.extend(new_chunks)
            added += len(new_chunks)
        self._rebuild_index()
        return added

    def retrieve(self, question: str, top_k: int = 3) -> List[RetrievalMatch]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if self._semantic is None:
            return self._lexical_matches(question, self._min_score)[:top_k]
        return self._hybrid_matches(question, top_k)

    def _lexical_matches(self, question: str, min_score: float) -> List[RetrievalMatch]:
        if not self._chunks:
            return []

        q_tokens = self._tokenize(question, expand_synonyms=self._expand_synonyms)
        if not q_tokens:
            return []

        q_norm_text = self.normalizer.normalize(question, normalize_taa_marbuta=True)
        q_ngrams = self._char_ngrams(q_norm_text)

        q_weights: Dict[str, float] = {
            term: tf * self._idf.get(term, 1.0) for term, tf in q_tokens.items()
        }
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

        scored: List[RetrievalMatch] = []
        q_vec = self._embedder.embed_text(question) if self._chunk_embeddings else []
        for idx, (chunk, c_tokens, c_ngrams) in enumerate(zip(self._chunks, self._chunk_tokens, self._chunk_ngrams)):
            if not c_tokens:
                continue
            c_weights: Dict[str, float] = {
                term: tf * self._idf.get(term, 1.0) for term, tf in c_tokens.items()
            }
            c_norm = math.sqrt(sum(w * w for w in c_weights.values())) or 1.0
            dot = sum(q_weights[t] * c_weights[t] for t in q_weights if t in c_weights)
            tfidf_score = dot / (q_norm * c_norm)
            if q_vec and idx < len(self._chunk_embeddings):
                tfidf_score += self._semantic_weight * self._embedder.cosine_similarity(q_vec, self._chunk_embeddings[idx])

            ngram_overlap = 0.0
            if q_ngrams and c_ngrams:
                ngram_overlap = len(q_ngrams & c_ngrams) / len(q_ngrams)

            combined = (self._tfidf_weight * tfidf_score) + (self._ngram_weight * ngram_overlap)
            if combined >= min_score:
                scored.append(
                    RetrievalMatch(
                        doc_id=chunk.doc_id,
                        title=chunk.title,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        score=round(combined, 4),
                        excerpt=chunk.raw_text,
                    )
                )

        scored.sort(key=lambda m: (-m.score, m.doc_id, m.page_number, m.chunk_index))
        return scored

    def _embed_new_chunks(self) -> None:
        if self._semantic is None:
            return
        current = {c.raw_text for c in self._chunks}
        self._semantic_vectors = {t: v for t, v in self._semantic_vectors.items() if t in current}
        texts = list(dict.fromkeys(c.raw_text for c in self._chunks if c.raw_text not in self._semantic_vectors))
        if texts:
            for text, vector in zip(texts, self._semantic.embed_passages(texts)):
                self._semantic_vectors[text] = vector

    def _hybrid_matches(self, question: str, top_k: int) -> List[RetrievalMatch]:
        if not self._chunks:
            return []
        self._embed_new_chunks()
        q_vec = self._semantic.embed_queries([question])[0]
        sims = [dot(q_vec, self._semantic_vectors[c.raw_text]) for c in self._chunks]
        if max(sims) < self._semantic_min_score:
            return []
        position = {(c.doc_id, c.page_number, c.chunk_index): i for i, c in enumerate(self._chunks)}
        lexical = self._lexical_matches(question, 0.0)
        lexical_order = [position[(m.doc_id, m.page_number, m.chunk_index)] for m in lexical]
        dense_order = sorted(range(len(self._chunks)), key=lambda i: -sims[i])
        fused: Dict[int, float] = {}
        for order in (lexical_order, dense_order):
            for rank, i in enumerate(order, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (_RRF_K + rank)
        best_first = sorted(fused, key=lambda i: -fused[i])
        return [
            RetrievalMatch(
                doc_id=c.doc_id,
                title=c.title,
                page_number=c.page_number,
                chunk_index=c.chunk_index,
                score=round(sims[i], 4),
                excerpt=c.raw_text,
            )
            for i in best_first[:top_k]
            for c in [self._chunks[i]]
        ]

    def _with_continuation(self, match):
        """Append the next chunk of the same page, without the overlapping text."""
        wanted = (match.doc_id, match.page_number, match.chunk_index + 1)
        for chunk in self._chunks:
            if (chunk.doc_id, chunk.page_number, chunk.chunk_index) == wanted:
                head, tail = match.excerpt, chunk.raw_text
                sizes = range(min(len(head), len(tail)), 0, -1)
                overlap = next((n for n in sizes if head.endswith(tail[:n])), 0)
                joint = "" if overlap else "\n"
                return dataclasses.replace(match, excerpt=head + joint + tail[overlap:])
        return match

    def answer_question(self, question: str, top_k: int = 3) -> RagAnswer:
        matches = self.retrieve(question=question, top_k=top_k)
        grounded = bool(matches)
        answer_text = self.generator.generate(question=question, matches=[self._with_continuation(m) for m in matches], tokenize=self._tokenize)
        return RagAnswer(
            question=question.strip(),
            answer=answer_text,
            citations=matches,
            grounded=grounded,
        )

    def remove_document(self, doc_id: int) -> int:
        before = len(self._chunks)
        kept_indices = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
        if len(kept_indices) == before:
            return 0
        self._chunks = [self._chunks[i] for i in kept_indices]
        self._chunk_tokens = [self._chunk_tokens[i] for i in kept_indices]
        self._chunk_ngrams = [self._chunk_ngrams[i] for i in kept_indices]
        self._chunk_embeddings = [self._chunk_embeddings[i] for i in kept_indices]
        import math
        from collections import Counter
        n_docs = len(self._chunk_tokens)
        if n_docs == 0:
            self._idf = {}
        else:
            df = Counter()
            for toks in self._chunk_tokens:
                for t in set(toks):
                    df[t] += 1
            self._idf = {
                term: math.log((1.0 + n_docs) / (1.0 + count)) + 1.0
                for term, count in df.items()
            }
        return before - len(self._chunks)

    def _sync_embeddings(self) -> None:
        if not hasattr(self, '_embedder'):
            self._embedder = HashingEmbeddingProvider(dim=256)
        target_len = len(self._chunks)
        if len(self._chunk_embeddings) > target_len:
            self._chunk_embeddings = self._chunk_embeddings[:target_len]
        while len(self._chunk_embeddings) < target_len:
            c = self._chunks[len(self._chunk_embeddings)]
            txt = getattr(c, 'normalized_text', None) or getattr(c, 'raw_text', '') or getattr(c, 'text', '')
            self._chunk_embeddings.append(self._embedder.embed_text(txt))
