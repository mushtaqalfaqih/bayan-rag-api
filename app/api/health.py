from starlette.responses import JSONResponse
from starlette.routing import Route


async def health_check(request):
    return JSONResponse({"status": "ok"})


routes = [
    Route("/health", health_check, methods=["GET"]),
]
