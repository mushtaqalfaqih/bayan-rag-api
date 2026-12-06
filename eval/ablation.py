import argparse

from app.services.document_store import DocumentStore
from app.services.rag_index import RagIndexService
from eval.run_eval import SUITES

DEFAULTS = {
    "_semantic_weight": 0.25,
    "_tfidf_weight": 0.85,
    "_ngram_weight": 0.15,
    "_min_score": 0.08,
    "_expand_synonyms": True,
}

CONFIGS = [
    ("full (current)", {}),
    ("no hashing embedding", {"_semantic_weight": 0.0}),
    ("no n-gram overlap", {"_ngram_weight": 0.0}),
    ("no synonym expansion", {"_expand_synonyms": False}),
    ("TF-IDF only", {"_semantic_weight": 0.0, "_ngram_weight": 0.0, "_expand_synonyms": False}),
    ("n-gram only", {"_tfidf_weight": 0.0, "_ngram_weight": 1.0}),
    ("no score threshold", {"_min_score": 0.0}),
]


def build_index(documents):
    store = DocumentStore()
    index = RagIndexService()
    for title, content in documents:
        index.index_document(store.add_document(title, content))
    return index


def evaluate(index, cases, top_k):
    hit1 = hit_k = empty = 0
    mrr = 0.0
    for case in cases:
        matches = index.retrieve(case.question, top_k=top_k)
        empty += not matches
        for rank, match in enumerate(matches, start=1):
            if match.title == case.expected_title and match.page_number == case.expected_page:
                hit1 += rank == 1
                hit_k += 1
                mrr += 1.0 / rank
                break
    total = len(cases)
    return hit1 / total, hit_k / total, mrr / total, empty


def main():
    parser = argparse.ArgumentParser(description="Ablate retrieval components on the benchmark suites.")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    indexes = {name: build_index(docs) for name, (docs, _) in SUITES.items()}
    k = args.top_k
    print(f"| config | basic Hit@1 | hard Hit@1 | hard Hit@{k} | hard MRR@{k} | hard empty |")
    print("|---|---|---|---|---|---|")
    for label, overrides in CONFIGS:
        results = {}
        for name, (_, cases) in SUITES.items():
            for key, value in {**DEFAULTS, **overrides}.items():
                setattr(indexes[name], key, value)
            results[name] = evaluate(indexes[name], cases, k)
        basic, hard = results["basic"], results["hard"]
        print(f"| {label} | {basic[0]:.4f} | {hard[0]:.4f} | {hard[1]:.4f} | {hard[2]:.4f} | {hard[3]} |")


if __name__ == "__main__":
    main()
