import json
import logging
import os
import time

from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.services.document_store import DocumentStore
from app.services.pdf_reader import extract_pdf_text
from app.services.persistence import JsonStatePersistence
from app.services.rag_index import RagIndexService
from app.services.semantic import semantic_from_env

document_store = DocumentStore()
rag_index = RagIndexService(
    semantic=semantic_from_env(),
    semantic_min_score=float(os.environ.get("BAYAN_SEMANTIC_MIN_SCORE", "0.8")),
)


logger = logging.getLogger(__name__)


def _persistence():
    path = os.environ.get("BAYAN_STATE_PATH")
    return JsonStatePersistence(path) if path else None


def persist_state() -> None:
    persistence = _persistence()
    if persistence is not None:
        persistence.save(document_store)


def load_state() -> int:
    persistence = _persistence()
    if persistence is None:
        return 0
    try:
        created = persistence.load(document_store)
    except ValueError:
        backup = f"{persistence.path}.corrupt-{int(time.time())}"
        os.replace(persistence.path, backup)
        logger.warning("State file is invalid; moved to %s and starting empty", backup)
        return 0
    if created:
        rag_index.index_documents(created)
    return len(created)


async def create_document(request):
    try:
        payload = await request.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")

    title = payload.get("title")
    content = payload.get("content")

    try:
        doc = document_store.add_document(title=title, content=content)
        chunks_count = rag_index.index_document(doc)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    persist_state()

    return JSONResponse(
        {
            "id": doc.doc_id,
            "title": doc.title,
            "pages_count": len(doc.pages),
            "chunks_count": chunks_count,
        },
        status_code=201,
    )


MAX_PDF_BYTES = 20 * 1024 * 1024


async def create_document_from_pdf(request):
    title = request.query_params.get("title", "").strip()
    data = await request.body()
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF file is too large")
    try:
        content = extract_pdf_text(data)
        doc = document_store.add_document(title=title, content=content)
        chunks_count = rag_index.index_document(doc)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    persist_state()

    return JSONResponse(
        {
            "id": doc.doc_id,
            "title": doc.title,
            "pages_count": len(doc.pages),
            "chunks_count": chunks_count,
        },
        status_code=201,
    )


async def list_documents(request):
    docs = [
        {
            "id": doc.doc_id,
            "title": doc.title,
            "pages_count": len(doc.pages),
        }
        for doc in document_store.list_documents()
    ]
    return JSONResponse({"documents": docs, "count": len(docs)})


async def ask_question(request):
    try:
        payload = await request.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")

    question = payload.get("question")
    top_k = payload.get("top_k", 3)

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise HTTPException(status_code=400, detail="'top_k' must be a positive integer")

    try:
        result = rag_index.answer_question(question=question, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    citations = [
        {
            "doc_id": item.doc_id,
            "title": item.title,
            "page_number": item.page_number,
            "chunk_index": item.chunk_index,
            "score": item.score,
            "excerpt": item.excerpt,
        }
        for item in result.citations
    ]

    return JSONResponse(
        {
            "question": result.question,
            "answer": result.answer,
            "grounded": result.grounded,
            "citations": citations,
        }
    )



async def delete_document(request: Request) -> JSONResponse:
    doc_id = request.path_params.get('doc_id')
    if not isinstance(doc_id, int) or doc_id <= 0:
        return JSONResponse({'detail': 'Invalid document id'}, status_code=400)
    deleted = document_store.delete_document(doc_id)
    if not deleted:
        return JSONResponse({'detail': 'Document not found'}, status_code=404)
    removed_chunks = rag_index.remove_document(doc_id)
    rag_index._sync_embeddings()
    persist_state()
    return JSONResponse({'deleted': True, 'doc_id': doc_id, 'removed_chunks': removed_chunks}, status_code=200)


async def search_documents(request: Request) -> JSONResponse:
    query = (request.query_params.get('q') or '').strip()
    if not query:
        return JSONResponse({'detail': 'Query parameter \'q\' is required'}, status_code=400)
    raw_limit = request.query_params.get('limit', '5')
    try:
        limit = int(raw_limit)
    except ValueError:
        return JSONResponse({'detail': 'Query parameter \'limit\' must be an integer'}, status_code=400)
    if limit <= 0:
        return JSONResponse({'detail': 'Query parameter \'limit\' must be positive'}, status_code=400)
    matches = rag_index.retrieve(query, top_k=limit)
    results = [
        {
            'doc_id': m.doc_id,
            'title': m.title,
            'page_number': m.page_number,
            'chunk_index': m.chunk_index,
            'score': round(m.score, 4),
            'excerpt': getattr(m, 'excerpt', ''),
        }
        for m in matches
    ]
    return JSONResponse({'query': query, 'count': len(results), 'results': results}, status_code=200)

async def export_documents_state(request: Request) -> JSONResponse:
    documents = document_store.export_state()
    return JSONResponse({"documents": documents, "count": len(documents)})


async def import_documents_state(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")

    replace = payload.get("replace", False)
    if not isinstance(replace, bool):
        raise HTTPException(status_code=400, detail="'replace' must be a boolean")

    try:
        created = document_store.import_state(payload.get("documents"), replace=replace)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if replace:
        rag_index._chunks = []
    chunks_count = rag_index.index_documents(created)

    persist_state()

    return JSONResponse(
        {
            "imported": len(created),
            "chunks_count": chunks_count,
            "total_documents": len(document_store.list_documents()),
        },
        status_code=201,
    )


routes = [
    Route("/documents/export", export_documents_state, methods=["GET"]),
    Route("/documents/import", import_documents_state, methods=["POST"]),
    Route('/documents/search', endpoint=search_documents, methods=['GET']),
    Route('/documents/{doc_id:int}', endpoint=delete_document, methods=['DELETE']),
    Route("/documents/pdf", create_document_from_pdf, methods=["POST"]),
    Route("/documents", list_documents, methods=["GET"]),
    Route("/documents", create_document, methods=["POST"]),
    Route("/ask", ask_question, methods=["POST"]),
]
