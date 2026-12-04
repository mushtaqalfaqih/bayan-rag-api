from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.api.documents import load_state
from app.api.documents import routes as documents_routes
from app.api.evaluate import routes as evaluate_routes
from app.api.health import routes as health_routes


async def root(request):
    return JSONResponse({"service": "bayan-rag-api", "status": "running"})


async def http_exception_handler(request, exc: HTTPException):
    return JSONResponse(
        {"error": {"status_code": exc.status_code, "detail": exc.detail}},
        status_code=exc.status_code,
    )


@asynccontextmanager
async def lifespan(app):
    load_state()
    yield


routes = [
    *evaluate_routes,
    Route("/", root, methods=["GET"]),
    *health_routes,
    *documents_routes,
]

exception_handlers = {
    HTTPException: http_exception_handler,
}

app = Starlette(routes=routes, exception_handlers=exception_handlers, lifespan=lifespan)
