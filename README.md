# Bayan RAG API

[![CI](https://github.com/mushtaqalfaqih/bayan-rag-api/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mushtaqalfaqih/bayan-rag-api/actions)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Starlette](https://img.shields.io/badge/Starlette-ASGI-009688)
![Tests](https://img.shields.io/badge/Tests-69%20Passed-2ea44f)
![Platform](https://img.shields.io/badge/Environment-Android%20%7C%20Termux-3DDC84?logo=android&logoColor=white)

> **Cited Arabic Document Question-Answering API with page-level source citations — engineered iteratively on Android via Termux with `unittest` and GitHub Actions CI.**

---

## Overview

**Bayan RAG API** enables uploading Arabic documents (such as regulations, bylaws, and reference texts) and querying them in Arabic so responses are grounded in indexed passages with **document title and page number citations**, while declining to fabricate answers when matching evidence is absent.

```mermaid
flowchart LR
    Upload(Upload Document) --> Extract(Extract Pages)
    Extract --> Chunk(Chunk and Normalize Arabic)
    Chunk --> Index(TF-IDF Index)
    Ask(Ask Question) --> Index
    Index --> Answer(Cited Passage and Page)
```

---

## Key Features

- **Page-Aware Document Ingestion:** Extracts text by page (`\f` boundaries) and indexes chunks with `doc_id`, `title`, `page_number`, and `chunk_index`.
- **Arabic Text Normalization:** Strips diacritics, unifies Alef/Hamza (`أ`, `إ`, `آ` -> `ا`) and Alef Maksura (`ى` -> `ي`), and cleans whitespace.
- **Cited Retrieval & Grounding Guard:** Returns matching passages with source title, page number, score, and excerpt, or sets `grounded: false` when no relevant passage matches.
- **Automated Retrieval Evaluation (`RetrievalEvaluator`):** Computes `page_hit_rate`, `title_hit_rate`, and `MRR` on labeled Arabic QA test cases.
- **Unified JSON Error Contract:** Consistent error responses (`{"error": {"status_code": ..., "detail": ...}}`).
- **Grounded Answer Synthesis (`AnswerGenerator`):** Formats concise Arabic answers strictly from retrieved passages with primary and supporting page citations, or returns a clear ungrounded response when no match is found.
- **Optional Persistent State:** Set `BAYAN_STATE_PATH` to save documents to an atomically written JSON file and reload them on startup with original `doc_id` and page numbers.

---

## API Endpoints

| Method | Endpoint | Description | Status |
| :--- | :--- | :--- | :---: |
| `GET` | `/` | Root service metadata | `200` |
| `GET` | `/health` | Health probe (`{"status": "ok"}`) | `200` |
| `GET` | `/ui` | Mobile-friendly web page to upload, ask, and search | `200` |
| `POST` | `/documents` | Upload a document (`title`, `content`) and index its chunks | `201` / `400` |
| `GET` | `/documents` | List indexed documents and page counts | `200` |
| `POST` | `/ask` | Ask a question (`question`, optional `top_k`) and get grounded answer + citations | `200` / `400` |
| `POST` | `/evaluate` | Evaluate retrieval accuracy (`page_hit_rate`, `title_hit_rate`, `mrr`) across labeled cases | `200` / `400` |
| `DELETE` | `/documents/{doc_id}` | Delete a document and remove its indexed chunks | `200` / `400` / `404` |
| `GET` | `/documents/search` | Search indexed chunks by query string (`q` and optional `limit`) with page numbers and excerpts | `200` / `400` |
| `GET` | `/documents/export` | Export all documents as JSON (`title` and `pages` with original page numbers) | `200` |
| `POST` | `/documents/import` | Import exported documents (`documents`, optional boolean `replace`); validates everything first and rebuilds the index once | `201` / `400` |

---

## Retrieval Evaluation

Hybrid retrieval benchmark across 8 labeled Arabic QA cases and 3 sample documents (`top_k=2`):

| Metric | Value | Description |
| :--- | :---: | :--- |
| **Total Cases** | `8` | Number of labeled evaluation questions |
| **Top-K** | `2` | Retrieved passages considered per query |
| **Page Hit Rate** | `1.0000` | Share of queries matching expected `(title, page_number)` |
| **Title Hit Rate** | `1.0000` | Share of queries matching expected document `title` |
| **MRR** | `1.0000` | Mean Reciprocal Rank (`1 / rank`) of first matching page |

---

## Running Benchmark, Tests & Server

```bash
python -m eval.run_eval --top-k 2 --verbose
```

---

```bash
python -m unittest discover -s tests -v
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Web UI

Start the server and open `/ui` in any browser (for example Chrome on the same phone):

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
# then open http://127.0.0.1:8000/ui
```

- Upload a document (title and text, or a `.txt` file), list and delete documents.
- Ask a question and see the grounded answer with citations (title, page number, score, excerpt).
- Search chunks directly to understand why a question matched or failed.
- The page is a single static file (`app/static/index.html`) served by the API, with no build step.

### Persistent Storage

By default documents live in memory only. Set `BAYAN_STATE_PATH` to keep them across restarts:

```bash
BAYAN_STATE_PATH=state.json uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- State is written atomically after every upload, delete, and import, and loaded on startup with original `doc_id` values and page numbers.
- If the state file is invalid, it is moved to `<path>.corrupt-<timestamp>` and the server starts empty instead of crashing.
- `GET /documents/export` and `POST /documents/import` move the same JSON format between instances.

### Embeddings

- **Deterministic Hashing Embeddings (`HashingEmbeddingProvider`)**: Lightweight character/token hashing embeddings with cosine similarity and normalized Arabic text handling.
- **Index Embedding Synchronization**: `RagIndexService._rebuild_index` keeps `_chunk_embeddings` aligned with `_chunks` across uploads, reindexing, and document deletion.
- **Semantic Weight Scoring**: `RagIndexService.retrieve` applies cosine similarity from `HashingEmbeddingProvider` weighted by `_semantic_weight` alongside lexical and n-gram signals.
