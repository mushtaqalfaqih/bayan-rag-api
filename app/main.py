from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.api.health import routes as health_routes


async def root(request):
    return JSONResponse({"service": "bayan-rag-api", "status": "running"})


async def http_exception_handler(request, exc: HTTPException):
    return JSONResponse(
        {"error": {"status_code": exc.status_code, "detail": exc.detail}},
        status_code=exc.status_code,
    )


routes = [
    Route("/", root, methods=["GET"]),
    *health_routes,
]

exception_handlers = {
    HTTPException: http_exception_handler,
}

app = Starlette(routes=routes, exception_handlers=exception_handlers)
