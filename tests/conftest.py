"""Shared pytest fixtures for the coastal_salt test suite.

The thread-pinning environment block lives in the repository-root
``conftest.py`` (loaded before any test module imports NumPy); this file adds
reusable HTTP-server fixtures.
"""

from __future__ import annotations

import json
from http.client import HTTPConnection
from threading import Thread

import pytest

from coastal_salt.server import build_server
from coastal_salt.service import SubmissionService


@pytest.fixture
def http_server():
    """A real stdlib HTTP server on an ephemeral port with the default
    (real PDE) worker runner.  Yields ``(base_url, service)``."""
    svc = SubmissionService(n_workers=1, max_jobs=32).start()
    httpd = build_server("127.0.0.1", 0, service=svc)
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    base = f"http://{host}:{port}"
    try:
        yield base, svc
    finally:
        httpd.shutdown()
        httpd.server_close()
        svc.shutdown()
        thread.join(timeout=5)


def http_get(base: str, path: str, timeout: float = 15.0):
    host = base.split("://", 1)[1]
    conn = HTTPConnection(host, timeout=timeout)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    return resp.status, body


def http_post_json(base: str, path: str, payload, timeout: float = 60.0,
                   raw: bytes | None = None, content_type: str = "application/json"):
    host = base.split("://", 1)[1]
    conn = HTTPConnection(host, timeout=timeout)
    if raw is not None:
        body = raw
    else:
        body = json.dumps(payload).encode("utf-8")
    conn.request("POST", path, body=body,
                 headers={"Content-Type": content_type})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data
