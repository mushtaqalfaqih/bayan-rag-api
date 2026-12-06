from eval.ablation import build_index
from eval.benchmark_hard import HARD_CASES, HARD_DOCUMENTS, OUT_OF_SCOPE_QUESTIONS

THRESHOLDS = [0.0, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35]


def top_match(index, question):
    matches = index.retrieve(question, top_k=1)
    return matches[0] if matches else None


def main():
    index = build_index(HARD_DOCUMENTS)
    index._min_score = 0.0

    answerable = []
    for case in HARD_CASES:
        match = top_match(index, case.question)
        correct = bool(match) and (match.title, match.page_number) == (case.expected_title, case.expected_page)
        answerable.append((match.score if match else 0.0, correct))

    negatives = sorted(
        ((match.score if match else 0.0, question) for question in OUT_OF_SCOPE_QUESTIONS
         for match in [top_match(index, question)]),
        reverse=True,
    )

    print("Out-of-scope questions, highest top score first:")
    for score, question in negatives:
        print(f"  {score:.4f}  {question}")
    print()
    print("| threshold | answered correctly | wrongly answered out-of-scope |")
    print("|---|---|---|")
    for threshold in THRESHOLDS:
        good = sum(1 for score, correct in answerable if correct and score >= threshold)
        bad = sum(1 for score, _ in negatives if score >= threshold)
        print(f"| {threshold:.2f} | {good}/{len(answerable)} | {bad}/{len(negatives)} |")


if __name__ == "__main__":
    main()
