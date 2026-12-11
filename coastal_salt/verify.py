"""Built-in acceptance verification for the coastal salt-eval delivery.

Run::

    python -m coastal_salt.verify            # full suite + memory + p99
    python -m coastal_salt.verify --quick   # conservation scenarios only

It exercises exactly the four conservation cases called out in the brief:

1. closed boundaries            -> total salt mass invariant;
2. density difference -> 0      -> buoyancy switches off and the transport
                                    kernel matches the Neumann diffusion
                                    analytic solution;
3. well flow sign switching     -> signed well salt accounting closes across
                                    pump->inject transition;
4. pumping + injection together -> simultaneous sources close the ledger;

plus the operational rule that missing pump-station telemetry never deletes
salt mass (hold-last reproduces the complete-data trajectory; zero policy
still closes the ledger).

A JSON report is written to ``reports/verification_report.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .examples_scheme import (
    closed_conservation_payload, density_zero_payload, sign_switch_payload,
    simultaneous_payload, missing_telemetry_payload,
)
from .model import SaltWedgeSimulator
from .schema import parse_scenario
from .transport import compute_salt_fluxes, transport_step
from .grid import Grid
from .schema import Physics, BoundarySpec


REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"


def _run(payload: dict):
    sc = parse_scenario(payload)
    return SaltWedgeSimulator(sc).run()


def _check(name: str, passed: bool, metrics: dict, detail: str = "") -> dict:
    return {"name": name, "passed": bool(passed), "metrics": metrics, "detail": detail}


# ---------------------------------------------------------------------------
# Check 1: closed boundaries
# ---------------------------------------------------------------------------

def check_closed_boundaries() -> dict:
    payload = closed_conservation_payload()
    t0 = time.perf_counter()
    res = _run(payload)
    cl = res.ledger
    dt_wall = time.perf_counter() - t0
    passed = (
        cl["closure_rel"] < 1e-8
        and cl["boundary_salt_out_kg"] == 0.0
        and abs(cl["delta_M_kg"]) <= 1e-8 * max(cl["M0_kg"], 1.0)
    )
    return _check(
        "1_closed_boundaries_conservation", passed,
        {"closure_rel": cl["closure_rel"], "closure_abs_kg": cl["closure_abs_kg"],
         "M0_kg": cl["M0_kg"], "M1_kg": cl["M1_kg"],
         "boundary_out_kg": cl["boundary_salt_out_kg"], "steps": cl["steps"],
         "wall_s": round(dt_wall, 3)},
        "All four faces no-flux: boundary salt export is exactly zero and "
        "M1-M0 equals the ledger prediction.",
    )


# ---------------------------------------------------------------------------
# Check 2: density contrast -> 0 + analytic diffusion
# ---------------------------------------------------------------------------

def check_density_zero() -> dict:
    payload = density_zero_payload()
    res = _run(payload)
    cl = res.ledger
    gamma = res and parse_scenario(payload).physics.density_coefficient()
    q_norm = float(max(np.abs(res.qx_final).max(), np.abs(res.qz_final).max()))
    uniform_err = float(np.max(np.abs(res.c_final - 10.0)))

    # Analytic Neumann diffusion, single cosine mode in x, uniform in z.
    nx, nz = 64, 8
    dx = dz = 1.0
    grid = Grid(nz=nz, nx=nx, dz=dz, dx=dx, porosity=1.0)
    phys = Physics(kx=1e-6, kz=1e-6, d_x=1.0e-4, d_z=1.0e-4,
                    density_coupling=False)
    bcs = {s: BoundarySpec(flow="no_flow", transport="closed")
           for s in ("left", "right", "bottom", "top")}
    xc = grid.x_centers
    k = 1
    L = grid.length_x
    amp, mean = 5.0, 10.0
    c = np.broadcast_to(mean + amp * np.cos(k * math.pi * xc / L),
                        (nz, nx)).copy()
    dt = 500.0
    nsteps = 200
    qx0 = np.zeros((nz, nx + 1))
    qz0 = np.zeros((nz + 1, nx))
    for _ in range(nsteps):
        fx, fz, _ = compute_salt_fluxes(c, qx0, qz0, grid, phys, bcs)
        c = transport_step(c, fx, fz, np.zeros_like(c), dt, grid)
    t_end = nsteps * dt
    c_exact = mean + amp * np.cos(k * math.pi * xc / L) * math.exp(
        -phys.d_x * (k * math.pi / L) ** 2 * t_end)
    # Compare along the middle row (z-uniform).
    err = float(np.max(np.abs(c[nz // 2, :] - c_exact)))
    scale = float(np.max(np.abs(c_exact - mean)))
    rel_analytic = err / max(scale, 1e-30)

    passed = (cl["closure_rel"] < 1e-8 and gamma == 0.0 and q_norm < 1e-15
              and uniform_err < 1e-10 and rel_analytic < 2.0e-3)
    return _check(
        "2_density_contrast_zero", passed,
        {"ledger_closure_rel": cl["closure_rel"],
         "density_coefficient_gamma": gamma,
         "max_face_speed_without_buoyancy_m_s": q_norm,
         "uniform_field_max_drift": uniform_err,
         "analytic_diffusion_max_abs_err": err,
         "analytic_diffusion_rel_err": rel_analytic,
         "analytic_test": "Neumann cosine mode, D=1e-4, t=1e5s, explicit FV"},
        "gamma=0 removes the buoyancy flux; with no forcing the field stays "
        "static, and the diffusion kernel reproduces the exact cosine-series "
        "solution within spatial/time discretisation error.",
    )


# ---------------------------------------------------------------------------
# Check 3: well flow sign switching
# ---------------------------------------------------------------------------

def check_sign_switch() -> dict:
    payload = sign_switch_payload(missing_gap=False)
    res = _run(payload)
    cl = res.ledger
    wr = res.wells[0]
    phases = [s["phase"] for s in wr.series]
    n_pump = phases.count("pumping")
    n_inj = phases.count("injection")

    # Independent recomputation of the signed well salt rate from the series.
    recomputed_well_salt = 0.0
    for s in wr.series:
        dt = res.dt_s
        Q = s["rate_m2_s"]
        if s["phase"] == "pumping":
            cw = s["wellhead_salinity_kg_m3"]
            recomputed_well_salt += dt * Q * cw  # Q<0 -> negative
        elif s["phase"] == "injection":
            recomputed_well_salt += dt * Q * s["inject_conc_kg_m3"]
    well_ledger_err = abs(recomputed_well_salt - cl["well_salt_in_kg_signed"]) \
        / max(abs(cl["well_salt_in_kg_signed"]), 1.0)

    # Variant: injection of seawater-like concentration must add salt.
    payload_sw = sign_switch_payload(inj_conc=35.0)
    res_sw = _run(payload_sw)
    cl_sw = res_sw.ledger
    inj_salt_added = res_sw.wells[0].injected_salt_kg

    passed = (cl["closure_rel"] < 1e-8 and wr.kind == "switching"
              and n_pump > 0 and n_inj > 0 and wr.total_salt_kg > 0
              and well_ledger_err < 1e-9
              and cl_sw["closure_rel"] < 1e-8 and inj_salt_added > 0)
    return _check(
        "3_well_flow_sign_switch", passed,
        {"closure_rel_pure_fresh_inj": cl["closure_rel"],
         "well_kind": wr.kind, "pumping_steps": n_pump, "injection_steps": n_inj,
         "salt_extracted_kg": wr.total_salt_kg,
         "produced_salinity_kg_m3": wr.produced_salinity_kg_m3,
         "well_ledger_recompute_rel_err": well_ledger_err,
         "seawater_injection_salt_kg": inj_salt_added,
         "closure_rel_seawater_inj": cl_sw["closure_rel"]},
        "The same well resolves pumping (Q<0, salt removed at screen C) then "
        "injection (Q>0, salt added at C_inj); the ledger tracks both signs "
        "and closes against an independent series recomputation.",
    )


# ---------------------------------------------------------------------------
# Check 4: pumping and injection at the same time
# ---------------------------------------------------------------------------

def check_simultaneous() -> dict:
    payload = simultaneous_payload()
    res = _run(payload)
    cl = res.ledger
    kinds = {w.id: w.kind for w in res.wells}
    p1 = next(w for w in res.wells if w.id == "P1")
    i1 = next(w for w in res.wells if w.id == "I1")

    recomputed = 0.0
    for w in res.wells:
        for s in w.series:
            dt = res.dt_s
            if s["phase"] == "pumping":
                recomputed += dt * s["rate_m2_s"] * s["wellhead_salinity_kg_m3"]
            elif s["phase"] == "injection":
                recomputed += dt * s["rate_m2_s"] * s["inject_conc_kg_m3"]
    rel = abs(recomputed - cl["well_salt_in_kg_signed"]) / max(
        abs(cl["well_salt_in_kg_signed"]), 1.0)

    # Both wells are active on the very first step with opposite signs.
    first_phases = {w.id: w.series[0]["phase"] for w in res.wells}
    passed = (cl["closure_rel"] < 1e-8 and kinds == {"P1": "pumping", "I1": "injection"}
              and first_phases == {"P1": "pumping", "I1": "injection"}
              and p1.total_salt_kg > 0 and i1.injected_salt_kg > 0 and rel < 1e-9)
    return _check(
        "4_pump_and_inject_simultaneously", passed,
        {"closure_rel": cl["closure_rel"], "kinds": kinds,
         "first_step_phases": first_phases,
         "P1_salt_extracted_kg": p1.total_salt_kg,
         "P1_produced_salinity_kg_m3": p1.produced_salinity_kg_m3,
         "I1_injected_salt_kg": i1.injected_salt_kg,
         "I1_injected_water_m3_per_m": i1.injected_water_m3_per_m,
         "well_ledger_recompute_rel_err": rel,
         "well_salt_signed_kg": cl["well_salt_in_kg_signed"]},
        "A pumping well and an injection well run concurrently from step one; "
        "both salt terms enter the same conservative ledger and close.",
    )


# ---------------------------------------------------------------------------
# Check 5: missing pump-station telemetry must not delete salt
# ---------------------------------------------------------------------------

def check_missing_telemetry() -> dict:
    full = _run(sign_switch_payload(missing_gap=False))
    held = _run(sign_switch_payload(missing_gap=True))
    zero = _run(missing_telemetry_payload("zero"))
    held_cl = held.ledger
    zero_cl = zero.ledger

    # hold-last across the gap must reproduce the complete-data trajectory
    # (the held rate is exactly the last known good rate).
    field_err = float(np.max(np.abs(held.c_final - full.c_final)))
    mass_err = abs(held.ledger["M1_kg"] - full.ledger["M1_kg"]) / max(
        abs(full.ledger["M1_kg"]), 1.0)
    missing_res = held.telemetry_report["ST-SW"]["missing_resolutions"]
    quality_statuses = {s["data_status"] for s in held.wells[0].series}

    # zero-policy gap still conserves and never creates negative mass.
    min_c = float(zero.c_final.min())
    passed = (held_cl["closure_rel"] < 1e-8 and zero_cl["closure_rel"] < 1e-8
              and field_err < 1e-10 and mass_err < 1e-12 and missing_res > 0
              and "held_last_known" in quality_statuses and min_c >= 0.0)
    return _check(
        "5_missing_pump_data_no_mass_deletion", passed,
        {"hold_last_closure_rel": held_cl["closure_rel"],
         "zero_policy_closure_rel": zero_cl["closure_rel"],
         "held_vs_complete_max_field_err": field_err,
         "held_vs_complete_mass_rel_err": mass_err,
         "missing_resolutions_recorded": missing_res,
         "statuses_seen": sorted(quality_statuses),
         "zero_policy_min_concentration": min_c,
         "zero_policy_M1_kg": zero_cl["M1_kg"]},
        "Missing samples are resolved by an explicit policy through the same "
        "rate->source->ledger path. hold-last is bit-for-bit equivalent to "
        "complete telemetry; zero-gap closes the ledger with no salt removal "
        "and no NaN/negative field.",
    )


# ---------------------------------------------------------------------------
# Constraint measurements
# ---------------------------------------------------------------------------

def check_memory_and_latency(run_bench: bool = True) -> list[dict]:
    out = []
    if not run_bench:
        return out
    from .benchmark import measure_peak_memory, http_submit_p99
    mem = measure_peak_memory()
    out.append(_check(
        "6_memory_300x900_under_520MiB", mem.get("pass", False),
        {k: mem.get(k) for k in ("grid_shape", "peak_rss_mib", "sla_mib",
                                  "elapsed_s", "steps", "closure_rel")},
        "Subprocess running the real 300x900 engine; peak RSS measured via "
        "getrusage(RUSAGE_SELF).",
    ))
    lat = http_submit_p99(n=80, warmup=10)
    out.append(_check(
        "7_interactive_submit_p99_under_65ms", lat.get("pass", False),
        {k: lat.get(k) for k in ("p50_ms", "p95_ms", "p99_ms", "max_ms",
                                  "mean_ms", "n", "sla_p99_ms")},
        "Real stdlib HTTP server, POST /api/v1/submit with the 300x900 "
        "scheme payload; latency covers JSON parse + validation + enqueue.",
    ))
    return out


def run_all_checks(quick: bool = False, write_report: bool = True) -> dict:
    started = time.perf_counter()
    checks = [
        check_closed_boundaries(),
        check_density_zero(),
        check_sign_switch(),
        check_simultaneous(),
        check_missing_telemetry(),
    ]
    if not quick:
        checks.extend(check_memory_and_latency(run_bench=True))
    report = {
        "tool": "coastal_salt.verify",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "quick": quick,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
    if write_report:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        path = REPORT_DIR / "verification_report.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        print(f"\nreport written to {path}")
    return report


def print_report(report: dict) -> None:
    print("\n" + "=" * 78)
    print("COASTAL SALT-WEDGE EVALUATION — ACCEPTANCE VERIFICATION")
    print("=" * 78)
    for c in report["checks"]:
        flag = "PASS" if c["passed"] else "FAIL"
        print(f"[{flag}] {c['name']}")
        m = c["metrics"]
        for k, v in m.items():
            if isinstance(v, float):
                print(f"        {k}: {v:.6g}")
            else:
                print(f"        {k}: {v}")
        if c.get("detail"):
            print(f"        -- {c['detail']}")
    print("-" * 78)
    print(f"ALL CHECKS PASSED: {report['all_passed']} "
          f"(elapsed {report['elapsed_s']}s)")
    print("=" * 78)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run coastal-salt acceptance checks")
    ap.add_argument("--quick", action="store_true",
                    help="only the five conservation/telemetry scenario checks")
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args(argv)
    report = run_all_checks(quick=args.quick, write_report=not args.no_report)
    print_report(report)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
