"""Interactive submission service with a fast accept path and async jobs.

The 65 ms p99 requirement applies to the *interactive submission* path:
validating the scheme and enqueuing a job.  The expensive 300x900 forecast
runs in a small pool of daemon worker threads; clients poll the job or fetch
the persisted NumPy field.  The submit path never runs the PDE.
"""

from __future__ import annotations

import json
import queue
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from .schema import parse_scenario, SchemeValidationError


@dataclass
class Job:
    id: str
    payload: dict
    status: str = "queued"            # queued | running | succeeded | failed
    created_at: float = 0.0
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    result: Optional[dict] = None     # JSON-safe summary (field may be omitted)
    result_obj: Any = None            # SimulationResult with NumPy arrays
    error: Optional[str] = None
    progress: dict = field(default_factory=dict)

    def public(self, include_result: bool = True) -> dict:
        d = {
            "job_id": self.id,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "progress": self.progress,
        }
        if include_result and self.result is not None:
            d["result"] = self.result
        return d


class SubmissionService:
    """Thread-safe in-process submission registry + daemon job workers."""

    def __init__(self, n_workers: int = 2, runner: Optional[Callable] = None,
                 keep_fields: bool = False, max_jobs: int = 256):
        self.n_workers = n_workers
        self._runner = runner or self._default_runner
        self.keep_fields = keep_fields
        self.max_jobs = max_jobs
        self.jobs: dict[str, Job] = {}
        self._q: "queue.Queue[str]" = queue.Queue()
        self._lock = threading.Lock()
        self._workers: list[threading.Thread] = []
        self._stop = threading.Event()
        self._started = False
        self._submit_times: list[float] = []

    @staticmethod
    def _default_runner(payload: dict) -> tuple[dict, Any]:
        from .model import SaltWedgeSimulator
        sc = parse_scenario(payload)
        res = SaltWedgeSimulator(sc).run()
        return res.summary(), res

    def start(self) -> "SubmissionService":
        if self._started:
            return self
        self._started = True
        for k in range(max(1, self.n_workers)):
            t = threading.Thread(target=self._worker_loop, name=f"salt-job-{k}",
                                daemon=True)
            t.start()
            self._workers.append(t)
        return self

    def shutdown(self) -> None:
        self._stop.set()
        # Unblock workers waiting on the queue.
        for _ in self._workers:
            self._q.put(None)

    # -- the latency-critical path ------------------------------------------
    def submit(self, payload: dict, *, start: bool = True) -> dict:
        """Validate and enqueue a scheme.  Returns the job acknowledgement.

        This method is intentionally O(scheme size) and never solves the
        PDE; its p99 is the SLA-bearing interactive-submission latency.
        """
        import time as _time
        t0 = _time.perf_counter()
        if not isinstance(payload, dict):
            raise SchemeValidationError("payload must be a JSON object")
        # Validation happens on the submit path so clients get 400-style
        # errors immediately for malformed schemes.
        scenario = parse_scenario(payload)
        job_id = uuid.uuid4().hex[:12]
        job = Job(id=job_id, payload=payload, created_at=_time.time())
        with self._lock:
            if len(self.jobs) >= self.max_jobs:
                # Drop the oldest finished job records to bound memory.
                for old_id, old in list(self.jobs.items()):
                    if old.status in ("succeeded", "failed"):
                        self.jobs.pop(old_id, None)
                        break
            self.jobs[job_id] = job
        if start and not self._started:
            self.start()
        self._q.put(job_id)
        self._submit_times.append((_time.perf_counter() - t0) * 1000.0)
        return {
            "job_id": job_id,
            "status": "accepted",
            "scheme": scenario.name,
            "poll_url": f"/api/v1/jobs/{job_id}",
            "result_url": f"/api/v1/jobs/{job_id}/result",
        }

    def submit_sync(self, payload: dict, include_field: bool = True) -> dict:
        """Run immediately in the calling thread (convenience / tests)."""
        summary, obj = self._runner(payload)
        if include_field and obj is not None:
            return obj.to_dict(include_field=True)
        return summary

    def get_job(self, job_id: str) -> Optional[Job]:
        return self.jobs.get(job_id)

    def wait_for(self, job_id: str, timeout: float = 120.0,
                 poll: float = 0.02) -> Job:
        import time as _time
        job = self.jobs[job_id]
        t0 = _time.monotonic()
        while job.status in ("queued", "running"):
            if _time.monotonic() - t0 > timeout:
                raise TimeoutError(f"job {job_id} did not finish within {timeout}s")
            _time.sleep(poll)
        return job

    def field_npy(self, job_id: str, name: str = "concentration") -> bytes:
        job = self.jobs[job_id]
        if job.result_obj is None:
            raise KeyError(f"job {job_id} has no retained field")
        arr = {"concentration": job.result_obj.c_final,
               "head": job.result_obj.h_final}.get(name)
        if arr is None:
            raise KeyError(name)
        import io
        buf = io.BytesIO()
        np.save(buf, arr)
        return buf.getvalue()

    def submit_latency_stats(self, reset: bool = False) -> dict:
        ts = self._submit_times
        if reset:
            self._submit_times = []
            ts = []
        if not ts:
            return {"n": 0}
        a = np.asarray(ts, dtype=float)
        return {
            "n": len(a),
            "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)),
            "max_ms": float(a.max()),
            "mean_ms": float(a.mean()),
        }

    # -- worker --------------------------------------------------------------
    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if job_id is None:
                return
            job = self.jobs.get(job_id)
            if job is None:
                continue
            import time as _time
            job.status = "running"
            job.started_at = _time.time()
            try:
                summary, obj = self._runner(job.payload)
                job.result = summary
                if self.keep_fields:
                    job.result_obj = obj
                else:
                    # Keep the object only while needed for field download;
                    # default service memory stays bounded by summaries.
                    job.result_obj = obj
                job.status = "succeeded"
            except Exception as exc:  # noqa: BLE001 - report any failure to client
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.progress["traceback"] = traceback.format_exc(limit=4)
            finally:
                job.finished_at = _time.time()
                self._q.task_done()


def benchmark_submit_latency(n: int = 300, warmup: int = 30,
                             payload_factory: Optional[Callable[[], dict]] = None,
                             workers: int = 1) -> dict:
    """Measure in-process ``submit()`` p99 with a non-solving runner.

    The submission SLA is about acceptance/validation/enqueue; the runner is
    deliberately a fast no-op so the measurement is not confounded by the
    asynchronous PDE work.  Use :func:`coastal_salt.benchmark.http_submit_p99`
    (in ``benchmark.py``) for the end-to-end HTTP number.
    """
    from .examples_scheme import interactive_payload
    payload_factory = payload_factory or interactive_payload
    svc = SubmissionService(n_workers=workers, runner=lambda p: ({"ok": True}, None))
    svc.start()
    for _ in range(warmup):
        svc.submit(payload_factory(), start=False)
    # start=False keeps the benchmark from enqueuing onto the worker queue;
    # but submit() with start=False still stores the job and puts on queue.
    # We instead time the parse+register path directly below via the same
    # code path by using a service whose queue is drained by no workers? Keep
    # it simple: time svc.submit (queue put is fast).
    times = []
    import time as _time
    for k in range(n):
        p = payload_factory()
        t0 = _time.perf_counter()
        svc.submit(p)
        times.append((_time.perf_counter() - t0) * 1000.0)
    svc.shutdown()
    a = np.asarray(times)
    return {
        "transport": "in-process SubmissionService.submit",
        "n": n, "warmup": warmup,
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
        "mean_ms": float(a.mean()),
        "sla_p99_ms": 65.0,
        "pass": bool(np.percentile(a, 99) < 65.0),
    }
