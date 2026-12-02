from typing import List

from app.services.models import RetrievalMatch


class AnswerGenerator:
    """Synthesizes concise, strictly grounded Arabic answers from retrieved passages."""

    UNGROUNDED_MESSAGE = (
        "لم يتم العثور على معلومة كافية في المستندات المرفوعة للإجابة عن هذا السؤال."
    )

    def generate(self, question: str, matches: List[RetrievalMatch]) -> str:
        cleaned_q = question.strip()
        if not matches:
            return self.UNGROUNDED_MESSAGE

        primary = matches[0]
        lines = [
            f"بناءً على ({primary.title} — ص {primary.page_number}): {primary.excerpt}"
        ]

        if len(matches) > 1:
            secondary_refs = "، ".join(
                f"{m.title} (ص {m.page_number})"
                for m in matches[1:]
                if (m.title, m.page_number) != (primary.title, primary.page_number)
            )
            if secondary_refs:
                lines.append(f"مصادر داعمة إضافية: {secondary_refs}.")

        lines.append(f"المرجع الأساسي للسؤال \"{cleaned_q}\": {primary.title}، الصفحة {primary.page_number}.")
        return "\n".join(lines)
