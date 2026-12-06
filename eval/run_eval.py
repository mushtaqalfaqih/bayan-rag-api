import argparse

from app.services.document_store import DocumentStore
from app.services.evaluator import RetrievalEvaluator
from app.services.rag_index import RagIndexService
from eval.benchmark_cases import EVAL_CASES, SAMPLE_DOCUMENTS
from eval.benchmark_hard import HARD_CASES, HARD_DOCUMENTS

SUITES = {"basic": (SAMPLE_DOCUMENTS, EVAL_CASES), "hard": (HARD_DOCUMENTS, HARD_CASES)}


def run_benchmark(top_k: int = 2, verbose: bool = False, suite: str = 'basic') -> None:
    documents, cases = SUITES[suite]
    store = DocumentStore()
    index = RagIndexService()

    for title, content in documents:
        doc = store.add_document(title, content)
        index.index_document(doc)

    evaluator = RetrievalEvaluator(index)
    report = evaluator.evaluate(cases, top_k=top_k)

    if verbose:
        for idx, case in enumerate(cases, start=1):
            matches = index.retrieve(case.question, top_k=top_k)
            hit = any(
                m.title == case.expected_title and m.page_number == case.expected_page
                for m in matches
            )
            top1 = (matches[0].title, matches[0].page_number, matches[0].score) if matches else None
            label = 'HIT' if hit else 'MISS'
            print(f"{idx}. [{label}] {case.question} -> expected=({case.expected_title}, p.{case.expected_page}) top1={top1}")

    print(
        f"Cases={report.total_cases} | TopK={report.top_k} | "
        f"PageHit={report.page_hit_rate:.4f} | "
        f"TitleHit={report.title_hit_rate:.4f} | "
        f"MRR={report.mrr:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Run Bayan RAG retrieval benchmark.')
    parser.add_argument('--top-k', type=int, default=2, help='Number of top passages to evaluate')
    parser.add_argument('--verbose', action='store_true', help='Print per-case retrieval results')
    parser.add_argument('--suite', choices=['basic', 'hard'], default='basic', help='Benchmark suite to run')
    args = parser.parse_args()
    run_benchmark(top_k=args.top_k, verbose=args.verbose, suite=args.suite)


if __name__ == '__main__':
    main()
