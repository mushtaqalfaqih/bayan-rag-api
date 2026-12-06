import os
from typing import List, Protocol, Sequence


class SemanticEmbedder(Protocol):
    """Anything that turns texts into unit-length vectors, one set for passages and one for queries."""

    def embed_passages(self, texts: Sequence[str]) -> List[List[float]]: ...

    def embed_queries(self, texts: Sequence[str]) -> List[List[float]]: ...


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model; E5 models get their query/passage prefixes."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        is_e5 = "e5" in model_name.lower()
        self._query_prefix = "query: " if is_e5 else ""
        self._passage_prefix = "passage: " if is_e5 else ""

    def _encode(self, texts: Sequence[str], prefix: str) -> List[List[float]]:
        return self._model.encode([prefix + t for t in texts], normalize_embeddings=True).tolist()

    def embed_passages(self, texts: Sequence[str]) -> List[List[float]]:
        return self._encode(texts, self._passage_prefix)

    def embed_queries(self, texts: Sequence[str]) -> List[List[float]]:
        return self._encode(texts, self._query_prefix)


def semantic_from_env():
    """Return an embedder when BAYAN_SEMANTIC_MODEL is set, otherwise None (lexical mode)."""
    model_name = os.environ.get("BAYAN_SEMANTIC_MODEL", "").strip()
    return SentenceTransformerEmbedder(model_name) if model_name else None
