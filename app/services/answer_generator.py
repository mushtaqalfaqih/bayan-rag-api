import re
from typing import List

from app.services.models import RetrievalMatch


class AnswerGenerator:
    """Synthesizes concise, strictly grounded Arabic answers from retrieved passages."""

    UNGROUNDED_MESSAGE = (
        "لم يتم العثور على معلومة كافية في المستندات المرفوعة للإجابة عن هذا السؤال."
    )

    MAX_ANSWER_CHARS = 300

    def _units(self, text):
        """Split into lines and sentences, dropping separator lines."""
        parts = re.split(r"(?<=[.!؟])(?<![ \n]\d\.)[ \t]+|\n+", "\n" + text)
        return [p.strip() for p in parts if p.strip().strip("=-_* ")]

    def _focus(self, question, matches, tokenize):
        """Pick the match and the text part closest to the question."""
        if tokenize is None:
            return matches[0], matches[0].excerpt
        q = tokenize(question, expand_synonyms=True)
        best_key, best = (0, False), None
        for match in matches:
            units = self._units(match.excerpt)
            for i, unit in enumerate(units):
                key = (sum(q[t] for t in q.keys() & tokenize(unit).keys()), unit.endswith("؟"))
                if key[0] > 0 and key > best_key:
                    best_key, best = key, (match, units[i:])
        if best is None:
            return matches[0], matches[0].excerpt
        match, units = best
        numbered = re.compile(r"\d+[.)] ")
        picked = [units[0]]
        for unit in units[1:]:
            if unit.endswith("؟") or (numbered.match(units[0]) and numbered.match(unit)):
                break
            if len("\n".join(picked + [unit])) > self.MAX_ANSWER_CHARS:
                break
            picked.append(unit)
        return match, "\n".join(picked)

    def _comparison_sides(self, question):
        """Return the two compared terms of a "difference between" question."""
        found = re.search(r"(?:فرق|قارن|مقارنة|المقارنة)\s+(?:ما\s+)?بين\s+(.+?)\s+و(?:بين\s+)?\s*(.+?)[\s؟?.]*$", question)
        if not found:
            return None
        first, second = found.group(1), found.group(2)
        if len(second.split()) == 1 and len(first.split()) > 1:
            second = f"{first.split()[0]} {second}"
        return first, second

    def generate(self, question: str, matches: List[RetrievalMatch], tokenize=None) -> str:
        cleaned_q = question.strip()
        if not matches:
            return self.UNGROUNDED_MESSAGE

        sides = self._comparison_sides(question) or [question]
        focused = [self._focus(side, matches, tokenize) for side in sides]
        primary = focused[0][0]
        body = "\n".join(dict.fromkeys(text for _, text in focused))
        lines = [
            f"بناءً على ({primary.title} — ص {primary.page_number}): {body}"
        ]

        if len(matches) > 1:
            secondary_refs = "، ".join(
                f"{m.title} (ص {m.page_number})"
                for m in matches
                if (m.title, m.page_number) != (primary.title, primary.page_number)
            )
            if secondary_refs:
                lines.append(f"مصادر داعمة إضافية: {secondary_refs}.")

        lines.append(f"المرجع الأساسي للسؤال \"{cleaned_q}\": {primary.title}، الصفحة {primary.page_number}.")
        return "\n".join(lines)
