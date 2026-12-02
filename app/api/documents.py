import json

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.services.document_store import DocumentStore
from app.services.rag_index import RagIndexService

document_store = DocumentStore()
rag_index = RagIndexService()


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


routes = [
    Route("/documents", list_documents, methods=["GET"]),
    Route("/documents", create_document, methods=["POST"]),
    Route("/ask", ask_question, methods=["POST"]),
]
