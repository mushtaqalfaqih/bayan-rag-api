from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.api.documents import rag_index
from app.services.evaluator import EvalCase, RetrievalEvaluator


async def evaluate_retrieval(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"detail": "Invalid JSON payload"}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"detail": "Payload must be a JSON object"}, status_code=400)

    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or len(raw_cases) == 0:
        return JSONResponse({"detail": "Field 'cases' must be a non-empty list"}, status_code=400)

    top_k = payload.get("top_k", 2)
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        return JSONResponse({"detail": "Field 'top_k' must be a positive integer"}, status_code=400)

    cases = []
    for item in raw_cases:
        if not isinstance(item, dict):
            return JSONResponse({"detail": "Each item in 'cases' must be an object"}, status_code=400)
        question = item.get("question")
        expected_title = item.get("expected_title")
        expected_page = item.get("expected_page")
        if not isinstance(question, str) or not question.strip():
            return JSONResponse({"detail": "Each case requires a non-empty 'question'"}, status_code=400)
        if not isinstance(expected_title, str) or not expected_title.strip():
            return JSONResponse({"detail": "Each case requires a non-empty 'expected_title'"}, status_code=400)
        if not isinstance(expected_page, int) or isinstance(expected_page, bool) or expected_page <= 0:
            return JSONResponse({"detail": "Each case requires a positive integer 'expected_page'"}, status_code=400)
        cases.append(
            EvalCase(
                question=question.strip(),
                expected_title=expected_title.strip(),
                expected_page=expected_page,
            )
        )

    evaluator = RetrievalEvaluator(rag_index)
    report = evaluator.evaluate(cases, top_k=top_k)
    return JSONResponse(
        {
            "total_cases": report.total_cases,
            "top_k": report.top_k,
            "page_hit_rate": round(report.page_hit_rate, 4),
            "title_hit_rate": round(report.title_hit_rate, 4),
            "mrr": round(report.mrr, 4),
        },
        status_code=200,
    )


routes = [
    Route("/evaluate", endpoint=evaluate_retrieval, methods=["POST"]),
]
