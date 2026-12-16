"""Tests for wrap_trusted_hosts() (DNS rebinding) and auth.add_bearer_auth() (MCP API key)."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from groundcortex.__main__ import wrap_trusted_hosts
from groundcortex.auth import add_bearer_auth
from groundcortex.mcp_server import build_mcp_server


# ---------------------------------------------------------------------------
# Minimal ASGI app used as the wrapped target
# ---------------------------------------------------------------------------

def _ok(request: Request) -> PlainTextResponse:
    return PlainTextResponse("ok")


_base_app = Starlette(routes=[Route("/", _ok)])


def _client(allowed_hosts_cfg: str, base_url: str = "http://localhost") -> TestClient:
    return TestClient(
        wrap_trusted_hosts(_base_app, allowed_hosts_cfg),
        base_url=base_url,
        raise_server_exceptions=False,
    )


# ---------------------------------------------------------------------------
# No-op when allowed_hosts_cfg is empty
# ---------------------------------------------------------------------------

class TestEmptyConfig:
    def test_returns_original_app_when_empty(self):
        assert wrap_trusted_hosts(_base_app, "") is _base_app

    def test_returns_original_app_when_whitespace_only(self):
        assert wrap_trusted_hosts(_base_app, "  , , ") is _base_app

    def test_all_hosts_allowed_when_empty(self):
        # No middleware means any Host header is accepted
        client = TestClient(_base_app, base_url="http://arbitrary.host", raise_server_exceptions=False)
        assert client.get("/").status_code == 200


# ---------------------------------------------------------------------------
# Middleware applied when allowed_hosts_cfg is non-empty
# ---------------------------------------------------------------------------

class TestAllowedHosts:
    def test_localhost_always_allowed(self):
        r = _client("192.168.1.50:4343", base_url="http://localhost").get("/")
        assert r.status_code == 200

    def test_loopback_always_allowed(self):
        r = _client("192.168.1.50:4343", base_url="http://127.0.0.1").get("/")
        assert r.status_code == 200

    def test_configured_extra_host_allowed(self):
        r = _client("192.168.1.50", base_url="http://192.168.1.50").get("/")
        assert r.status_code == 200

    def test_unlisted_host_rejected(self):
        r = _client("192.168.1.50", base_url="http://192.168.1.99").get("/")
        assert r.status_code == 400

    def test_multiple_extra_hosts_all_allowed(self):
        cfg = "192.168.1.50,myserver.local"
        assert _client(cfg, base_url="http://192.168.1.50").get("/").status_code == 200
        assert _client(cfg, base_url="http://myserver.local").get("/").status_code == 200

    def test_unlisted_host_rejected_with_multiple_configured(self):
        cfg = "192.168.1.50,myserver.local"
        r = _client(cfg, base_url="http://attacker.evil").get("/")
        assert r.status_code == 400

    def test_extra_hosts_whitespace_stripped(self):
        r = _client("  192.168.1.50  ", base_url="http://192.168.1.50").get("/")
        assert r.status_code == 200

    def test_port_in_cfg_value_is_stripped_and_still_matches(self):
        # Users may write "192.168.1.50:4343" or "192.168.1.50" - both should work
        # because TrustedHostMiddleware compares hostname-only.
        r = _client("192.168.1.50:4343", base_url="http://192.168.1.50").get("/")
        assert r.status_code == 200


# ---------------------------------------------------------------------------
# add_bearer_auth
# ---------------------------------------------------------------------------

def _fresh_app() -> Starlette:
    # add_bearer_auth mutates the app, so never pass the shared _base_app.
    return Starlette(routes=[Route("/", _ok)])


class TestBearerAuth:
    def _get(self, headers: dict | None = None):
        client = TestClient(add_bearer_auth(_fresh_app(), "secret"), raise_server_exceptions=False)
        return client.get("/", headers=headers or {})

    def test_no_middleware_added_when_no_key(self):
        app = _fresh_app()
        assert add_bearer_auth(app, "") is app
        assert app.user_middleware == []

    def test_correct_token_accepted(self):
        assert self._get({"Authorization": "Bearer secret"}).status_code == 200

    def test_missing_token_rejected(self):
        r = self._get()
        assert r.status_code == 401
        assert r.headers["WWW-Authenticate"] == "Bearer"

    @pytest.mark.parametrize("value", ["Bearer wrong", "secret", "Basic secret", "Bearer sécret"])
    def test_invalid_header_rejected(self, value):
        assert self._get({"Authorization": value.encode("utf-8")}).status_code == 401


class TestMcpEndpointAuth:
    """Exercises the real FastMCP app, including its lifespan startup."""

    _INITIALIZE = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    _HEADERS = {"Accept": "application/json, text/event-stream"}

    def _post(self, config, auth: str | None):
        mcp = build_mcp_server(config, MagicMock(), MagicMock())
        app = add_bearer_auth(mcp.http_app(), "secret")
        headers = dict(self._HEADERS)
        if auth:
            headers["Authorization"] = auth
        with TestClient(app, base_url="http://localhost") as client:
            return client.post("/mcp", json=self._INITIALIZE, headers=headers)

    def test_unauthenticated_request_rejected(self, config):
        assert self._post(config, None).status_code == 401

    def test_wrong_token_rejected(self, config):
        assert self._post(config, "Bearer wrong").status_code == 401

    def test_authenticated_request_reaches_mcp(self, config):
        r = self._post(config, "Bearer secret")
        assert r.status_code == 200
        assert "GroundCortex" in r.text
