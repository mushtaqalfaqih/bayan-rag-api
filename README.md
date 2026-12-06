<div align="center">

# Bayan RAG API

**Cited Arabic document question answering, with page-level source citations.**

Engineered iteratively on Android via Termux, with `unittest` and GitHub Actions CI.

[![CI](https://github.com/mushtaqalfaqih/bayan-rag-api/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mushtaqalfaqih/bayan-rag-api/actions)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Starlette](https://img.shields.io/badge/Starlette-ASGI-009688)
![Tests](https://img.shields.io/badge/Tests-73%20Passed-2ea44f)
![Platform](https://img.shields.io/badge/Environment-Android%20%7C%20Termux-3DDC84?logo=android&logoColor=white)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Quick Start](#quick-start)
- [Web UI](#web-ui)
- [API Reference](#api-reference)
- [Configuration & Persistent Storage](#configuration--persistent-storage)
- [How Retrieval Works](#how-retrieval-works)
- [Retrieval Evaluation](#retrieval-evaluation)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Known Limitations](#known-limitations)

---

## Overview

**Bayan RAG API** lets you upload Arabic documents (regulations, bylaws, reference texts) and query them in Arabic. Every answer is grounded in indexed passages and cited with the **document title and page number**. When no matching evidence exists, the API declines to answer instead of fabricating one.

```mermaid
flowchart LR
    Upload(Upload Document) --> Extract(Extract Pages)
    Extract --> Chunk(Chunk and Normalize Arabic)
    Chunk --> Index(Hybrid Index)
    Ask(Ask Question) --> Index
    Index --> Answer(Cited Passage and Page)
```

<p align="center">
  <img src="docs/diagrams/01-system-architecture.svg" alt="System architecture: clients, Starlette API routes, services and storage" width="100%">
</p>

---

## Key Features

- **Page-aware ingestion:** extracts text by page (`\f` boundaries) and indexes chunks with `doc_id`, `title`, `page_number`, and `chunk_index`.
- **PDF upload with real page numbers:** digital (text-based) PDFs are read with `pypdf`, so citations point to the actual PDF page.
- **Arabic text normalization:** strips diacritics, unifies Alef/Hamza (`أ`, `إ`, `آ` → `ا`) and Alef Maksura (`ى` → `ي`), and cleans whitespace.
- **Cited retrieval with a grounding guard:** returns matching passages with source title, page number, score, and excerpt, or sets `grounded: false` when no relevant passage matches.
- **Grounded answer synthesis (`AnswerGenerator`):** composes concise Arabic answers strictly from retrieved passages, with primary and supporting page citations, or a clear ungrounded response when nothing matches.
- **Automated retrieval evaluation (`RetrievalEvaluator`):** computes `page_hit_rate`, `title_hit_rate`, and `MRR` on labeled Arabic QA cases.
- **Unified JSON error contract:** consistent error responses (`{"error": {"status_code": ..., "detail": ...}}`).
- **Optional persistent state:** set `BAYAN_STATE_PATH` to save documents to an atomically written JSON file and reload them on startup with original `doc_id` and page numbers.
- **Built-in web UI:** a single static page for uploading, asking, and searching from a phone browser.

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/mushtaqalfaqih/bayan-rag-api.git
cd bayan-rag-api

# 2. Install dependencies (Starlette, Uvicorn, HTTPX, pypdf)
pip install -r requirements.txt

# 3. Run the server
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Upload a document and ask a question:

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"title": "Example", "content": "الابتزاز الإلكتروني جريمة يعاقب عليها القانون."}'

curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "ما عقوبة الابتزاز الإلكتروني؟", "top_k": 3}'
```

The `/ask` response has this shape:

```json
{
  "question": "...",
  "answer": "...",
  "grounded": true,
  "citations": [
    {
      "doc_id": 1,
      "title": "Example",
      "page_number": 1,
      "chunk_index": 0,
      "score": 0.6263,
      "excerpt": "..."
    }
  ]
}
```

---

## Web UI

Start the server and open `/ui` in any browser, for example Chrome on the same phone:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
# then open http://127.0.0.1:8000/ui
```

- Upload a document (title and text, a `.txt` file, or a text-based `.pdf` file), then list and delete documents.
- Ask a question and see the grounded answer with citations (title, page number, score, excerpt).
- Search chunks directly to understand why a question matched or failed.
- The page is a single static file (`app/static/index.html`) served by the API, with no build step.

> The API has no authentication. Keep the server bound to `127.0.0.1` unless you add access control.

### Uploading PDFs

Send the raw PDF bytes as the request body and the title as a query parameter:

```bash
curl -X POST "http://127.0.0.1:8000/documents/pdf?title=My%20Document" \
  -H "Content-Type: application/pdf" \
  --data-binary @document.pdf
```

- Each PDF page becomes a page in the index, so citations show the real page number.
- The maximum file size is 20 MB (larger files return `413`).
- Scanned PDFs (images without a text layer) are rejected with `400`, because they would require OCR.

<p align="center">
  <img src="docs/diagrams/02-ingestion-pipeline.svg" alt="Ingestion pipeline: upload, extract pages, normalize Arabic, chunk, tag and index, persist" width="100%">
</p>

---

## API Reference

| Method | Endpoint | Description | Status |
| :--- | :--- | :--- | :---: |
| `GET` | `/` | Root service metadata | `200` |
| `GET` | `/health` | Health probe (`{"status": "ok"}`) | `200` |
| `GET` | `/ui` | Mobile-friendly web page to upload, ask, and search | `200` |
| `POST` | `/documents` | Upload a document (`title`, `content`) and index its chunks | `201` / `400` |
| `POST` | `/documents/pdf` | Upload a text-based PDF (raw body, `title` query parameter) and index it with real page numbers | `201` / `400` / `413` |
| `GET` | `/documents` | List indexed documents and page counts | `200` |
| `DELETE` | `/documents/{doc_id}` | Delete a document and remove its indexed chunks | `200` / `400` / `404` |
| `GET` | `/documents/search` | Search indexed chunks (`q`, optional `limit`) with page numbers and excerpts | `200` / `400` |
| `POST` | `/ask` | Ask a question (`question`, optional `top_k`) and get a grounded answer with citations | `200` / `400` |
| `POST` | `/evaluate` | Evaluate retrieval accuracy (`page_hit_rate`, `title_hit_rate`, `mrr`) across labeled cases | `200` / `400` |
| `GET` | `/documents/export` | Export all documents as JSON (`title` and `pages` with original page numbers) | `200` |
| `POST` | `/documents/import` | Import exported documents (`documents`, optional boolean `replace`); validates everything first and rebuilds the index once | `201` / `400` |

---

## Configuration & Persistent Storage

| Variable | Default | Description |
| :--- | :--- | :--- |
| `BAYAN_STATE_PATH` | *(unset)* | Path of the JSON state file. When unset, documents live in memory only. |

By default documents are lost on restart. Set `BAYAN_STATE_PATH` to keep them:

```bash
BAYAN_STATE_PATH=state.json uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- State is written atomically after every upload, delete, and import, and loaded on startup with original `doc_id` values and page numbers.
- If the state file is invalid, it is moved to `<path>.corrupt-<timestamp>` and the server starts empty instead of crashing.
- `GET /documents/export` and `POST /documents/import` move the same JSON format between instances.

<p align="center">
  <img src="docs/diagrams/06-persistent-state.svg" alt="Persistent state lifecycle: startup loading, atomic writes, export and import" width="100%">
</p>

---

## How Retrieval Works

Retrieval is a **hybrid lexical pipeline** combined with lightweight embeddings:

- **Line-aware chunking:** pages are split into chunks of about 500 characters with an 80-character overlap, preferring to cut at line breaks so headings stay with their answers.
- **TF-IDF cosine similarity** over normalized Arabic tokens, with Arabic prefix stripping.
- **Stopword filtering:** common Arabic and dialect question words (for example `من`, `هو`, `ما`, `ايش`) are ignored, so unrelated questions that share only such words match nothing.
- **Synonym expansion** on the query side (curated groups, normalized spelling).
- **Character n-gram overlap** for robustness to spelling variation and short queries.
- **Deterministic hashing embeddings (`HashingEmbeddingProvider`)** with cosine similarity, weighted by `_semantic_weight`.
- **Index synchronization:** `RagIndexService._rebuild_index` keeps `_chunk_embeddings` aligned with `_chunks` across uploads, reindexing, and deletion.
- **Grounding guard:** passages scoring below the relevance threshold are dropped, so unrelated questions return `grounded: false`.

<p align="center">
  <img src="docs/diagrams/03-retrieval-pipeline.svg" alt="Retrieval pipeline: query processing, hybrid scoring, grounding guard, cited answer" width="100%">
</p>

<p align="center">
  <img src="docs/diagrams/04-ask-sequence.svg" alt="Sequence diagram of POST /ask for grounded and ungrounded answers" width="100%">
</p>

---

## Retrieval Evaluation

Hybrid retrieval benchmark across 8 labeled Arabic QA cases and 3 sample documents (`top_k=2`):

| Metric | Value | Description |
| :--- | :---: | :--- |
| **Total Cases** | `8` | Number of labeled evaluation questions |
| **Top-K** | `2` | Retrieved passages considered per query |
| **Page Hit Rate** | `1.0000` | Share of queries matching the expected `(title, page_number)` |
| **Title Hit Rate** | `1.0000` | Share of queries matching the expected document `title` |
| **MRR** | `1.0000` | Mean Reciprocal Rank (`1 / rank`) of the first matching page |

Run the benchmark:

```bash
python -m eval.run_eval --top-k 2 --verbose
```

<p align="center">
  <img src="docs/diagrams/05-retrieval-evaluation.svg" alt="Retrieval evaluation: labeled cases, RetrievalEvaluator, page hit rate, title hit rate and MRR" width="100%">
</p>

---

## Testing

```bash
python -m unittest discover -s tests -v
```

The suite covers ingestion, PDF upload, retrieval, synonyms, stopwords, persistence (including corrupt-state recovery), invalid input handling, the evaluation endpoint, and the web UI route.

---

## Project Structure

```text
app/
├── main.py              # App assembly, lifespan (state loading), /ui route
├── api/
│   ├── documents.py     # Document, PDF, search, ask, export/import routes
│   ├── evaluate.py      # /evaluate route
│   └── health.py        # /health route
├── services/            # Normalizer, chunker, extractor, PDF reader, store,
│                        # index, embeddings, persistence, answer generator
└── static/
    └── index.html       # Single-file web UI
eval/                    # Retrieval benchmark
tests/                   # unittest suite
requirements.txt         # Runtime and test dependencies
```

---

## Known Limitations

- Retrieval is primarily **lexical**. Hashing embeddings add character-level similarity, not true semantic understanding, so synonyms outside the curated groups may be missed.
- **PDF support covers digital (text-based) files only.** Scanned PDFs need OCR, which is not included. Arabic extraction quality depends on how the PDF was produced, and punctuation may appear out of order in extracted text.
- Persistence uses a **single JSON file**, which suits personal and small-scale use rather than large corpora or multiple concurrent processes.
- The API has **no authentication**; run it locally or behind your own access control.