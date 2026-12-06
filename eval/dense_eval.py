import argparse

from eval.ablation import build_index
from eval.benchmark_hard import HARD_CASES, HARD_DOCUMENTS, OUT_OF_SCOPE_QUESTIONS
from eval.signals import best_cut

RRF_K = 60


def load_embedder(model_name):
    if model_name == "hashing":
        from app.services.embeddings import HashingEmbeddingProvider

        provider = HashingEmbeddingProvider(dim=256)
        return lambda texts, kind: [provider.embed_text(t) for t in texts]

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    if "e5" in model_name.lower():
        prefixes = {"query": "query: ", "passage": "passage: "}
    else:
        prefixes = {"query": "", "passage": ""}
    return lambda texts, kind: model.encode(
        [prefixes[kind] + t for t in texts], normalize_embeddings=True
    ).tolist()


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def rank_dense(question_vec, chunk_vecs, keys):
    scored = sorted(((dot(question_vec, v), key) for v, key in zip(chunk_vecs, keys)), key=lambda p: -p[0])
    return [key for _, key in scored], scored[0][0]


def rrf(*rankings):
    fused = {}
    for ranking in rankings:
        for position, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + position)
    return [key for key, _ in sorted(fused.items(), key=lambda p: -p[1])]


def metrics(rankings, expected, meta, k=3):
    hit1 = hit_k = 0
    mrr = 0.0
    for ranking, want in zip(rankings, expected):
        for rank, key in enumerate(ranking[:k], start=1):
            if meta[key] == want:
                hit1 += rank == 1
                hit_k += 1
                mrr += 1.0 / rank
                break
    total = len(expected)
    return hit1 / total, hit_k / total, mrr / total


def main():
    parser = argparse.ArgumentParser(description="Compare lexical, dense and fused retrieval.")
    parser.add_argument("--model", default="hashing", help="'hashing' or a sentence-transformers model name")
    args = parser.parse_args()

    index = build_index(HARD_DOCUMENTS)
    index._min_score = 0.0
    chunks = index._chunks
    keys = [(c.doc_id, c.page_number, c.chunk_index) for c in chunks]
    meta = {key: (c.title, c.page_number) for key, c in zip(keys, chunks)}

    embed = load_embedder(args.model)
    chunk_vecs = embed([c.raw_text for c in chunks], "passage")
    questions = [case.question for case in HARD_CASES]
    expected = [(case.expected_title, case.expected_page) for case in HARD_CASES]

    lexical, dense, fused, dense_top = [], [], [], []
    for question, vec in zip(questions, embed(questions, "query")):
        lex = [(m.doc_id, m.page_number, m.chunk_index) for m in index.retrieve(question, top_k=len(chunks))]
        den, top = rank_dense(vec, chunk_vecs, keys)
        lexical.append(lex)
        dense.append(den)
        fused.append(rrf(lex, den))
        dense_top.append(top)

    print(f"model: {args.model} | chunks: {len(chunks)} | questions: {len(questions)}")
    print("| method | Hit@1 | Hit@3 | MRR@3 |")
    print("|---|---|---|---|")
    for label, rankings in (("lexical (current, no threshold)", lexical), ("dense only", dense), ("lexical + dense (RRF)", fused)):
        h1, h3, mrr = metrics(rankings, expected, meta)
        print(f"| {label} | {h1:.4f} | {h3:.4f} | {mrr:.4f} |")

    negative_top = [rank_dense(vec, chunk_vecs, keys)[1] for vec in embed(OUT_OF_SCOPE_QUESTIONS, "query")]
    good = [dense_top[i] for i, ranking in enumerate(dense) if meta[ranking[0]] == expected[i]]
    gain, cut, kept, false = best_cut(good, negative_top)
    print()
    print(f"dense top score, answered correctly: min {min(good):.3f} max {max(good):.3f}")
    print(f"dense top score, out of scope:       min {min(negative_top):.3f} max {max(negative_top):.3f}")
    print(f"best cut {cut:.3f}: keeps {kept}/{len(good)} correct, accepts {false}/{len(negative_top)} out-of-scope, separation {gain:.2f}")


if __name__ == "__main__":
    main()
