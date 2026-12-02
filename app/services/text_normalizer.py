import re

_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
_WHITESPACE_RE = re.compile(r"\s+")


class ArabicTextNormalizer:
    """Normalizes Arabic text for consistent indexing and retrieval."""

    def normalize(self, text: str, *, normalize_taa_marbuta: bool = False) -> str:
        if not isinstance(text, str):
            raise ValueError("Text to normalize must be a string")

        cleaned = _DIACRITICS_RE.sub("", text)
        cleaned = re.sub(r"[إأآا]", "ا", cleaned)
        cleaned = cleaned.replace("ى", "ي")
        if normalize_taa_marbuta:
            cleaned = cleaned.replace("ة", "ه")

        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
        return cleaned
