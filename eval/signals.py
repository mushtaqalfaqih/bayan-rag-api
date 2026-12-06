from app.services.rag_index import _STOPWORDS, _TOKEN_RE
from eval.ablation import build_index
from eval.benchmark_hard import HARD_CASES, HARD_DOCUMENTS, OUT_OF_SCOPE_QUESTIONS

NAMES = ("score", "coverage", "margin")


def coverage(index, question, match):
    key = (match.doc_id, match.page_number, match.chunk_index)
    position = next(i for i, c in enumerate(index._chunks) if (c.doc_id, c.page_number, c.chunk_index) == key)
    terms = index._chunk_tokens[position]
    normalized = index.normalizer.normalize(question, normalize_taa_marbuta=True)
    words = [w for w in _TOKEN_RE.findall(normalized) if len(w) > 1 and w not in _STOPWORDS]
    if not words:
        return 0.0
    covered = sum(1 for w in words if w in terms or index._strip_arabic_prefixes(w) in terms)
    return covered / len(words)


def measure(index, question):
    matches = index.retrieve(question, top_k=2)
    if not matches:
        return {"score": 0.0, "coverage": 0.0, "margin": 0.0}, None
    top = matches[0]
    second = matches[1].score if len(matches) > 1 else 0.0
    values = {"score": top.score, "coverage": coverage(index, question, top), "margin": top.score - second}
    return values, top


def best_cut(good, bad):
    best = (-1.0, 0.0, 0, 0)
    for cut in sorted(set(good) | set(bad)):
        kept = sum(v >= cut for v in good)
        false = sum(v >= cut for v in bad)
        gain = kept / len(good) - false / len(bad)
        if gain > best[0]:
            best = (gain, cut, kept, false)
    return best


def show(rows):
    for values, question in rows:
        print(f"  {values['score']:.4f}  {values['coverage']:.2f}  {values['margin']:.4f}  {question}")


def main():
    index = build_index(HARD_DOCUMENTS)
    index._min_score = 0.0

    good, bad = [], []
    for case in HARD_CASES:
        values, top = measure(index, case.question)
        if top and (top.title, top.page_number) == (case.expected_title, case.expected_page):
            good.append((values, case.question))
    for question in OUT_OF_SCOPE_QUESTIONS:
        bad.append((measure(index, question)[0], question))

    print("score   cov   margin  | answered correctly")
    show(sorted(good, key=lambda r: -r[0]["score"]))
    print("\nscore   cov   margin  | out of scope")
    show(sorted(bad, key=lambda r: -r[0]["score"]))

    print("\n| signal | best cut | correct kept | false accepted | separation |")
    print("|---|---|---|---|---|")
    for name in NAMES:
        gain, cut, kept, false = best_cut([v[name] for v, _ in good], [v[name] for v, _ in bad])
        print(f"| {name} | {cut:.4f} | {kept}/{len(good)} | {false}/{len(bad)} | {gain:.2f} |")


if __name__ == "__main__":
    main()
