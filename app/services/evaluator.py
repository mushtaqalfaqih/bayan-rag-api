from dataclasses import dataclass
from typing import List

from app.services.rag_index import RagIndexService


@dataclass
class EvalCase:
    question: str
    expected_title: str
    expected_page: int


@dataclass
class EvalReport:
    total_cases: int
    top_k: int
    page_hit_rate: float
    title_hit_rate: float
    mrr: float


class RetrievalEvaluator:
    """Evaluates retrieval accuracy (Hit@K and MRR) on labeled Arabic QA cases."""

    def __init__(self, rag_index: RagIndexService):
        self.rag_index = rag_index

    def evaluate(self, cases: List[EvalCase], top_k: int = 3) -> EvalReport:
        if not cases:
            return EvalReport(
                total_cases=0,
                top_k=top_k,
                page_hit_rate=0.0,
                title_hit_rate=0.0,
                mrr=0.0,
            )

        page_hits = 0
        title_hits = 0
        reciprocal_ranks: List[float] = []

        for case in cases:
            matches = self.rag_index.retrieve(case.question, top_k=top_k)
            title_matched = any(m.title == case.expected_title for m in matches)
            if title_matched:
                title_hits += 1

            rr = 0.0
            page_matched = False
            for rank, m in enumerate(matches, start=1):
                if m.title == case.expected_title and m.page_number == case.expected_page:
                    page_matched = True
                    rr = 1.0 / rank
                    break

            if page_matched:
                page_hits += 1
            reciprocal_ranks.append(rr)

        total = len(cases)
        return EvalReport(
            total_cases=total,
            top_k=top_k,
            page_hit_rate=round(page_hits / total, 4),
            title_hit_rate=round(title_hits / total, 4),
            mrr=round(sum(reciprocal_ranks) / total, 4),
        )
