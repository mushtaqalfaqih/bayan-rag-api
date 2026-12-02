import json

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.services.document_store import DocumentStore

document_store = DocumentStore()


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
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return JSONResponse(
        {
            "id": doc.doc_id,
            "title": doc.title,
            "pages_count": len(doc.pages),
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


routes = [
    Route("/documents", list_documents, methods=["GET"]),
    Route("/documents", create_document, methods=["POST"]),
]
