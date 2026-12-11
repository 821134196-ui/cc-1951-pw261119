"""HTTP service and in-process submission-service tests."""

from __future__ import annotations

import io
import json
import time

import numpy as np
import pytest

from coastal_salt.examples_scheme import closed_conservation_payload
from coastal_salt.service import SubmissionService
from coastal_salt.benchmark import http_submit_p99

from .conftest import http_get, http_post_json


TINY = closed_conservation_payload(nz=12, nx=18, steps=12, dt=20000.0)


def _wait_job(base, job_id, timeout=30.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        status, body = http_get(base, f"/api/v1/jobs/{job_id}")
        assert status == 200
        job = json.loads(body)
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


def test_health_and_index(http_server):
    base, _ = http_server
    status, body = http_get(base, "/health")
    assert status == 200
    assert json.loads(body)["status"] == "ok"

    status, body = http_get(base, "/")
    assert status == 200
    info = json.loads(body)
    assert "POST /api/v1/submit" in info["endpoints"]
    assert info["sla"]["submit_p99_ms"] == 65
    assert "sign-switch" in info["examples"]


def test_example_endpoint_and_unknown_example(http_server):
    base, _ = http_server
    status, body = http_get(base, "/api/v1/examples/sign-switch")
    assert status == 200
    assert json.loads(body)["name"] == "check-sign-switch"

    status, _ = http_get(base, "/api/v1/examples/nope")
    assert status == 404


def test_submit_job_poll_and_download_field(http_server):
    base, svc = http_server
    status, body = http_post_json(base, "/api/v1/submit", TINY)
    assert status == 202
    ack = json.loads(body)
    assert ack["job_id"] and ack["status"] == "accepted"
    assert ack["poll_url"] == f"/api/v1/jobs/{ack['job_id']}"

    job = _wait_job(base, ack["job_id"])
    assert job["status"] == "succeeded", job.get("error")
    assert job["result"]["mass_balance"]["closure_rel"] < 1e-8
    assert job["result"]["grid"]["shape"] == [12, 18]

    status, data = http_get(base, f"/api/v1/jobs/{ack['job_id']}/field.npy?name=concentration")
    assert status == 200
    assert data[:6] == b"\x93NUMPY"
    arr = np.load(io.BytesIO(data))
    assert arr.shape == (12, 18) and np.isfinite(arr).all()

    status, data = http_get(base, f"/api/v1/jobs/{ack['job_id']}/field.npy?name=head")
    assert status == 200
    assert np.load(io.BytesIO(data)).shape == (12, 18)


def test_unknown_job_and_field_404(http_server):
    base, _ = http_server
    status, body = http_get(base, "/api/v1/jobs/deadbeef")
    assert status == 404
    assert json.loads(body)["error"].startswith("job 'deadbeef'")


def test_submit_invalid_json_and_bad_scheme_return_400(http_server):
    base, _ = http_server
    status, body = http_post_json(base, "/api/v1/submit", None, raw=b"{not json")
    assert status == 400
    assert json.loads(body)["error"] == "validation_error"

    status, body = http_post_json(base, "/api/v1/submit",
                                  {"boundaries": {"south": {"flow": "no_flow"}}})
    assert status == 400
    assert json.loads(body)["error"] == "validation_error"

    status, body = http_post_json(base, "/api/v1/submit",
                                  {"grid": {"nz": 1, "nx": 9}})
    assert status == 400
    assert "invalid grid" in json.loads(body)["detail"]


def test_evaluate_sync_endpoint(http_server):
    base, _ = http_server
    status, body = http_post_json(
        base, "/api/v1/evaluate?include_field=0", TINY, timeout=60)
    assert status == 200
    report = json.loads(body)
    assert report["status"] == "ok"
    assert report["mass_balance"]["closure_rel"] < 1e-8
    assert report["grid"]["shape"] == [12, 18]
    assert "concentration" not in report   # include_field=0


def test_inprocess_service_fast_accept_and_stats():
    svc = SubmissionService(n_workers=1, runner=lambda p: ({"ok": True}, None)).start()
    try:
        ack = svc.submit(TINY)
        job = svc.wait_for(ack["job_id"], timeout=10)
        assert job.status == "succeeded"
        stats = svc.submit_latency_stats()
        assert stats["n"] >= 1 and stats["p99_ms"] < 65
    finally:
        svc.shutdown()


def test_http_submit_p99_sla_under_65ms():
    """The headline interactive SLA: real HTTP server, parse+validate+enqueue."""
    lat = http_submit_p99(n=40, warmup=5)
    assert lat["pass"] is True
    assert lat["p99_ms"] < 65.0
    assert lat["n"] == 40
