# Bayan RAG API

[![CI](https://github.com/mushtaqalfaqih/bayan-rag-api/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mushtaqalfaqih/bayan-rag-api/actions)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Starlette](https://img.shields.io/badge/Starlette-ASGI-009688)
![Tests](https://img.shields.io/badge/Tests-13%20Passed-2ea44f)
![Platform](https://img.shields.io/badge/Environment-Android%20%7C%20Termux-3DDC84?logo=android&logoColor=white)

> **Arabic Document Question-Answering API with Retrieval-Augmented Generation (RAG) & Page Citations — engineered iteratively on Android via Termux with `unittest` and GitHub Actions CI.**

---

## Overview

**Bayan RAG API** enables uploading Arabic documents (such as regulations, bylaws, and reference texts) and querying them in Arabic so answers are grounded in indexed passages with **document title and page number citations**, while declining to fabricate answers when matching evidence is absent.

```mermaid
flowchart LR
    Upload["POST /documents"] --> Extract["DocumentExtractor (Pages)"]
    Extract --> Chunk["TextChunker + ArabicTextNormalizer"]
    Chunk --> Index["RagIndexService (TF-IDF / Lexical Scoring)"]
    Ask["POST /ask"] --> Index
    Index --> Answer["Grounded Answer + Page Citations"]
```

---

## Key Features

- **Page-Aware Document Ingestion:** Extracts text by page (`\f` boundaries) and indexes chunks with `doc_id`, `title`, `page_number`, and `chunk_index`.
- **Arabic Text Normalization:** Strips diacritics, unifies Alef/Hamza (`أ`, `إ`, `آ` -> `ا`) and Alef Maksura (`ى` -> `ي`), and cleans whitespace.
- **Cited Retrieval & Grounding Guard:** Returns matching passages with source title, page number, score, and excerpt, or sets `grounded: false` when no relevant passage matches.
- **Automated Retrieval Evaluation (`RetrievalEvaluator`):** Computes `page_hit_rate`, `title_hit_rate`, and `MRR` on labeled Arabic QA test cases.
- **Unified JSON Error Contract:** Consistent error responses (`{"error": {"status_code": ..., "detail": ...}}`).

---

## API Endpoints

| Method | Endpoint | Description | Status |
| :--- | :--- | :--- | :---: |
| `GET` | `/` | Root service metadata | `200` |
| `GET` | `/health` | Health probe (`{"status": "ok"}`) | `200` |
| `POST` | `/documents` | Upload a document (`title`, `content`) and index its chunks | `201` / `400` |
| `GET` | `/documents` | List indexed documents and page counts | `200` |
| `POST` | `/ask` | Ask a question (`question`, optional `top_k`) and get grounded answer + citations | `200` / `400` |

---

## Retrieval Evaluation

`RetrievalEvaluator` measures retrieval accuracy across `page_hit_rate`, `title_hit_rate`, and `MRR` (`1 / rank` of the first matching page).

---

## Running Tests & Server

```bash
python -m unittest discover -s tests -v
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
