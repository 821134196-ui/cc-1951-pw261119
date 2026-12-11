"""Performance and memory benchmarks for the acceptance constraints.

* :func:`http_submit_p99` measures the interactive HTTP submission path
  (POST /api/v1/submit) p99 against a real stdlib HTTP server;
* :func:`inproc_submit_p99` measures ``SubmissionService.submit`` directly;
* :func:`measure_peak_memory` runs the 300x900 memory probe in a subprocess;
* :func:`measure_evaluate_time` times a synchronous 300x900 evaluation.

Run with ``python -m coastal_salt.benchmark``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from http.client import HTTPConnection
from threading import Thread

import numpy as np

from .service import SubmissionService, benchmark_submit_latency
from .server import build_server
from .examples_scheme import interactive_payload, canonical_payload


def http_submit_p99(n: int = 100, warmup: int = 10, host: str = "127.0.0.1",
                    fast_runner: bool = True) -> dict:
    """POST ``n`` submissions to a live server and report latency percentiles."""
    if fast_runner:
        svc = SubmissionService(n_workers=1, runner=lambda p: ({"ok": True}, None)).start()
    else:
        svc = SubmissionService(n_workers=2, max_jobs=32).start()
    httpd = build_server(host, 0, service=svc)
    port = httpd.server_address[1]
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    payload = json.dumps(interactive_payload())
    times = []
    try:
        for k in range(warmup + n):
            conn = HTTPConnection(host, port, timeout=10)
            t0 = time.perf_counter()
            conn.request("POST", "/api/v1/submit", body=payload,
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            resp.read()
            dt = (time.perf_counter() - t0) * 1000.0
            conn.close()
            if k >= warmup:
                times.append(dt)
    finally:
        httpd.shutdown()
        httpd.server_close()
        svc.shutdown()
    a = np.asarray(times)
    return {
        "transport": "HTTP POST /api/v1/submit (localhost)",
        "n": len(a),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "max_ms": round(float(a.max()), 3),
        "mean_ms": round(float(a.mean()), 3),
        "sla_p99_ms": 65.0,
        "pass": bool(np.percentile(a, 99) < 65.0),
    }


def measure_peak_memory(timeout: float = 300.0) -> dict:
    """Run the memory probe subprocess and parse its JSON report."""
    # Pin BLAS/OMP threads for the child as well: the package __init__ does
    # this on import, but making it explicit keeps the measurement stable
    # even if the probe is launched against a different entry point.
    child_env = dict(os.environ)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        child_env.setdefault(_v, "1")
    proc = subprocess.run(
        [sys.executable, "-m", "coastal_salt._mem_probe"],
        capture_output=True, text=True, timeout=timeout,
        cwd=_repo_root(), env=child_env,
    )
    if proc.returncode != 0:
        return {"status": "failed", "stderr": proc.stderr[-2000:],
                "stdout": proc.stdout[-2000:], "pass": False}
    for line in proc.stdout.splitlines():
        if line.startswith("MEM_PROBE_JSON "):
            info = json.loads(line[len("MEM_PROBE_JSON "):])
            info["sla_mib"] = 520.0
            info["pass"] = bool(info["peak_rss_mib"] <= 520.0)
            return info
    return {"status": "failed", "stdout": proc.stdout[-2000:], "pass": False}


def measure_evaluate_time(profile: str = "interactive") -> dict:
    """Time one synchronous 300x900 evaluation in-process."""
    from .evaluate import evaluate_scheme
    payload = interactive_payload() if profile == "interactive" else canonical_payload()
    t0 = time.perf_counter()
    report = evaluate_scheme(payload, include_field=False)
    elapsed = time.perf_counter() - t0
    return {
        "profile": profile,
        "elapsed_s": round(elapsed, 3),
        "steps": report["time"]["steps"],
        "duration_days": round(report["time"]["duration_days"], 2),
        "toe_x_m": round(report["wedge"]["toe_x_m"], 2),
        "closure_rel": report["mass_balance"]["closure_rel"],
        "wells": [{"id": w["id"], "kind": w["kind"],
                   "produced_salinity_g_l": w["produced_salinity_g_l"]}
                  for w in report["wells"]],
    }


def _repo_root():
    from pathlib import Path
    return Path(__file__).resolve().parent.parent


def run_all_benchmarks() -> dict:
    print("== in-process submit latency ==")
    inproc = benchmark_submit_latency(n=200, warmup=20)
    print(json.dumps(inproc, indent=2, ensure_ascii=False))
    print("== HTTP submit latency ==")
    http = http_submit_p99(n=100, warmup=10)
    print(json.dumps(http, indent=2, ensure_ascii=False))
    print("== 300x900 peak memory (subprocess) ==")
    mem = measure_peak_memory()
    print(json.dumps(mem, indent=2, ensure_ascii=False))
    print("== synchronous 300x900 evaluation timing ==")
    ev = measure_evaluate_time("interactive")
    print(json.dumps(ev, indent=2, ensure_ascii=False))
    return {"inproc_submit": inproc, "http_submit": http,
            "memory_300x900": mem, "evaluate_interactive": ev}


def main() -> int:
    report = run_all_benchmarks()
    out = _repo_root() / "reports" / "benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nbenchmark report written to {out}")
    ok = report["http_submit"]["pass"] and report["memory_300x900"].get("pass", False)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
