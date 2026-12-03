import hashlib
import math
from typing import List, Sequence

from app.services.chunker import ArabicTextNormalizer


class HashingEmbeddingProvider:
    """Lightweight, deterministic character/token hashing embedding provider."""

    def __init__(self, dim: int = 256, normalizer: ArabicTextNormalizer | None = None) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.normalizer = normalizer or ArabicTextNormalizer()

    def _extract_tokens(self, text: str) -> List[str]:
        for method_name in ("tokenize", "tokens", "split_tokens"):
            fn = getattr(self.normalizer, method_name, None)
            if callable(fn):
                res = fn(text)
                if isinstance(res, (list, tuple)):
                    return [str(t) for t in res if str(t).strip()]
        for method_name in ("normalize", "clean", "normalize_text"):
            fn = getattr(self.normalizer, method_name, None)
            if callable(fn):
                cleaned = str(fn(text))
                return [t for t in cleaned.split() if t]
        return [t for t in str(text).split() if t]

    def _bucket_index(self, feature: str) -> int:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.dim

    def _sign(self, feature: str) -> float:
        digest = hashlib.blake2b(f"s:{feature}".encode("utf-8"), digest_size=1).digest()
        return 1.0 if (digest[0] & 1) == 0 else -1.0

    def embed_text(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = self._extract_tokens(text)
        for tok in tokens:
            idx = self._bucket_index(f"tok:{tok}")
            vec[idx] += self._sign(tok)
            compact = tok.replace(" ", "")
            if len(compact) >= 3:
                for i in range(len(compact) - 2):
                    ng = compact[i : i + 3]
                    n_idx = self._bucket_index(f"ng3:{ng}")
                    vec[n_idx] += 0.5 * self._sign(ng)
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    @staticmethod
    def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        return max(0.0, min(1.0, dot))
