"""Subprocess probe: run the canonical 300x900 task and report peak RSS.

Invoked as ``python -m coastal_salt._mem_probe``.  Prints one JSON line with
the ``MEM_PROBE_JSON`` prefix so the parent verifier can parse it.  The probe
imports only NumPy + the package (never SciPy) and runs the real engine on the
literal 300x900 grid.
"""

from __future__ import annotations

import json
import resource
import time

from .examples_scheme import interactive_payload
from .model import SaltWedgeSimulator
from .schema import parse_scenario


def main() -> int:
    payload = interactive_payload()
    # Keep the probe focused on memory footprint while still exercising the
    # full 300x900 allocations, MG hierarchy and a real time loop.
    payload["time"]["max_steps"] = 24
    payload["time"]["duration"] = 20.0 * 86400.0
    sc = parse_scenario(payload)
    sim = SaltWedgeSimulator(sc)
    t0 = time.perf_counter()
    result = sim.run()
    elapsed = time.perf_counter() - t0
    peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    info = {
        "grid_shape": list(result.c_final.shape),
        "steps": result.steps,
        "elapsed_s": round(elapsed, 3),
        "peak_rss_kib": int(peak_kib),
        "peak_rss_mib": round(peak_kib / 1024.0, 2),
        "closure_rel": result.ledger["closure_rel"],
        "toe_x_m": result.wedge.toe_x_m,
        "status": "ok",
    }
    print("MEM_PROBE_JSON " + json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
