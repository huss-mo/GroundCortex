"""Bearer-token check shared by the inference and MCP HTTP servers."""
from __future__ import annotations

import secrets

from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


def unauthorized_response(request: Request, api_key: str) -> JSONResponse | None:
    """Return a 401 response unless the request has `Authorization: Bearer <api_key>`.

    Returns None (request allowed) when api_key is empty.
    """
    if not api_key:
        return None
    auth = request.headers.get("Authorization", "")
    # compare_digest is constant-time but only accepts ASCII str, so compare UTF-8
    # bytes. Encoding both sides keeps the same result as comparing the strings.
    if auth.startswith("Bearer ") and secrets.compare_digest(auth[7:].encode(), api_key.encode()):
        return None
    return JSONResponse(
        {"error": "Unauthorized"},
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
    )


def add_bearer_auth(app: Starlette, api_key: str) -> Starlette:
    """Register the bearer check on a Starlette app. No-op when api_key is empty.

    Must be called before the app starts serving. Use this for apps whose key is
    known at startup (the MCP server). The inference server calls
    unauthorized_response() from its own middleware because it reads the key from
    the config set by init().
    """
    if api_key:
        async def _bearer_auth(request: Request, call_next):
            denied = unauthorized_response(request, api_key)
            if denied is not None:
                return denied
            return await call_next(request)

        app.add_middleware(BaseHTTPMiddleware, dispatch=_bearer_auth)
    return app
