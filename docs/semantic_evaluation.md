# Semantic retrieval evaluation (2026-12-06)

## Setup
- Hard suite: 4 synthetic documents (16 chunks, one per page), 29 answerable questions written as paraphrases or dialect, and 16 out-of-scope questions (5 unrelated, 11 close to the domain).
- "lexical" is the current retrieval with the score threshold disabled. The deployed system (threshold 0.08) scores Hit@1 0.8966 and Hit@3 0.9310 on the same questions and accepts 9 of 16 out-of-scope questions.
- Models were run on Colab with `python -m eval.dense_eval --model <name>`. E5 models use the `query:` and `passage:` prefixes.
- "RRF" fuses the lexical and dense rankings with reciprocal rank fusion (k = 60).

## Ranking

| model | method | Hit@1 | Hit@3 | MRR@3 |
|---|---|---|---|---|
| (current) | lexical, no threshold | 0.9655 | 1.0000 | 0.9770 |
| hashing (current embedder) | dense only | 0.6207 | 0.7931 | 0.7011 |
| hashing (current embedder) | lexical + dense (RRF) | 0.7586 | 0.8966 | 0.8161 |
| multilingual-e5-small | dense only | 0.8621 | 1.0000 | 0.9310 |
| multilingual-e5-small | lexical + dense (RRF) | 0.9655 | 1.0000 | 0.9770 |
| multilingual-e5-base | dense only | 0.9655 | 1.0000 | 0.9828 |
| multilingual-e5-base | lexical + dense (RRF) | 1.0000 | 1.0000 | 1.0000 |
| bge-m3 | dense only | 0.9655 | 1.0000 | 0.9828 |
| bge-m3 | lexical + dense (RRF) | 1.0000 | 1.0000 | 1.0000 |

## Rejecting out-of-scope questions (dense top-1 score)

| model | correct answers | out-of-scope | best cut | kept / false accepts |
|---|---|---|---|---|
| multilingual-e5-small | 0.819 - 0.905 | 0.695 - 0.839 | 0.819 | 25/25, 1/16 |
| multilingual-e5-base | 0.805 - 0.891 | 0.696 - 0.835 | 0.805 | 28/28, 1/16 |
| bge-m3 | 0.571 - 0.764 | 0.262 - 0.610 | 0.571 | 28/28, 2/16 |

For comparison, the best lexical signal (query-term coverage) separates the two groups with a score of 0.57 (1.00 is perfect), keeping 16/28 correct answers with 0/16 false accepts.

## Caveats
- Cuts were chosen on the same questions they are measured on, so they are optimistic and must be re-calibrated on held-out data.
- 16 chunks and 45 questions written by the author. One question is 3.4 points, so differences between e5-base and bge-m3 are within noise.
- Ranking among 16 chunks is easy. Real documents (hundreds of chunks, PDF text) are not covered yet.
- Model sizes from the download logs: e5-small about 471 MB, e5-base about 1.1 GB, bge-m3 about 2.3 GB. None runs on Termux; a semantic mode would need a server or PC. Latency was not measured.
