"""Zero-dependency HTTP service for interactive scheme submission.

Run::

    python -m coastal_salt.server --host 0.0.0.0 --port 8000

Endpoints
---------
``GET  /health``                         liveness
``GET  /``                               endpoint index
``POST /api/v1/submit``                  validate + enqueue (p99 SLA path) -> 202 job
``POST /api/v1/evaluate``                run synchronously, return report JSON
``GET  /api/v1/jobs/<id>``               job status + summary
``GET  /api/v1/jobs/<id>/field.npy``     download concentration/head as .npy
``GET  /api/v1/examples/<name>``         built-in scheme payloads

The submission endpoint only validates and queues; the PDE runs in daemon
worker threads, so the interactive submit latency stays in the millisecond
range even for the 300x900 task.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from .service import SubmissionService
from .schema import SchemeValidationError
from . import examples_scheme


EXAMPLES = {
    "canonical": examples_scheme.canonical_payload,
    "interactive": examples_scheme.interactive_payload,
    "closed": examples_scheme.closed_conservation_payload,
    "density-zero": examples_scheme.density_zero_payload,
    "sign-switch": examples_scheme.sign_switch_payload,
    "simultaneous": examples_scheme.simultaneous_payload,
    "missing": examples_scheme.missing_telemetry_payload,
}


def build_server(host: str = "127.0.0.1", port: int = 8000,
                 service: SubmissionService | None = None) -> ThreadingHTTPServer:
    svc = service or SubmissionService(n_workers=2, max_jobs=32).start()

    class Handler(BaseHTTPRequestHandler):
        server_version = "CoastalSaltEval/1.0"

        def log_message(self, fmt, *args):  # quiet by default
            if getattr(self.server, "verbose", False):
                super().log_message(fmt, *args)

        # -- helpers ---------------------------------------------------------
        def _send_json(self, code: int, obj: dict | list):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, code: int, data: bytes, ctype: str,
                        download: str | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length <= 0:
                return {}
            if length > 64 * 1024 * 1024:
                raise SchemeValidationError("request body too large (>64 MiB)")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SchemeValidationError(f"invalid JSON: {exc}") from exc
            if not isinstance(data, dict):
                raise SchemeValidationError("JSON body must be an object")
            return data

        # -- GET -------------------------------------------------------------
        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)
            try:
                if path == "/health":
                    self._send_json(200, {"status": "ok", "service": "coastal-salt-eval",
                                           "jobs": len(svc.jobs)})
                    return
                if path == "/":
                    self._send_json(200, {
                        "service": "coastal-salt-eval", "version": "1.0.0",
                        "endpoints": [
                            "POST /api/v1/submit", "POST /api/v1/evaluate",
                            "GET /api/v1/jobs/{id}", "GET /api/v1/jobs/{id}/field.npy",
                            "GET /api/v1/examples/{name}", "GET /health",
                        ],
                        "examples": sorted(EXAMPLES.keys()),
                        "sla": {"grid": [300, 900], "memory_mib": 520,
                                "submit_p99_ms": 65},
                    })
                    return
                if path.startswith("/api/v1/examples/"):
                    name = path.rsplit("/", 1)[-1]
                    factory = EXAMPLES.get(name)
                    if factory is None:
                        self._send_json(404, {"error": f"unknown example {name!r}",
                                               "available": sorted(EXAMPLES)})
                        return
                    self._send_json(200, factory())
                    return
                if path.startswith("/api/v1/jobs/"):
                    rest = path[len("/api/v1/jobs/"):]
                    parts = rest.split("/")
                    job = svc.get_job(parts[0])
                    if job is None:
                        self._send_json(404, {"error": f"job {parts[0]!r} not found"})
                        return
                    if len(parts) >= 2 and parts[1] == "field.npy":
                        name = qs.get("name", ["concentration"])[0]
                        try:
                            data = svc.field_npy(job.id, name)
                        except KeyError as exc:
                            self._send_json(409, {"error": str(exc),
                                                   "hint": "field retention disabled or job not done"})
                            return
                        self._send_bytes(200, data, "application/octet-stream",
                                         f"{job.id}_{name}.npy")
                        return
                    self._send_json(200, job.public())
                    return
                self._send_json(404, {"error": "not found", "path": path})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

        # -- POST ------------------------------------------------------------
        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/")
            qs = parse_qs(parsed.query)
            try:
                payload = self._read_json()
                if path == "/api/v1/submit":
                    ack = svc.submit(payload)
                    self._send_json(202, ack)
                    return
                if path == "/api/v1/evaluate":
                    include_field = qs.get("include_field", ["0"])[0] in ("1", "true", "yes")
                    report = svc.submit_sync(payload, include_field=include_field)
                    self._send_json(200, report)
                    return
                self._send_json(404, {"error": "not found", "path": path})
            except SchemeValidationError as exc:
                self._send_json(400, {"error": "validation_error", "detail": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.service = svc  # type: ignore[attr-defined]
    httpd.verbose = False  # type: ignore[attr-defined]
    return httpd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Coastal salt-wedge evaluation HTTP service")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    svc = SubmissionService(n_workers=args.workers, max_jobs=32).start()
    httpd = build_server(args.host, args.port, service=svc)
    httpd.verbose = args.verbose  # type: ignore[attr-defined]
    print(f"coastal-salt-eval listening on http://{args.host}:{args.port} "
          f"(workers={args.workers})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        httpd.server_close()
        svc.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
