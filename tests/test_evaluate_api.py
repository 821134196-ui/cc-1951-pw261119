"""High-level evaluation API contract."""

from __future__ import annotations

import numpy as np

from coastal_salt import evaluate_scheme, run_simulation
from coastal_salt.examples_scheme import simultaneous_payload


def test_evaluate_scheme_report_contract_small_grid():
    payload = simultaneous_payload(nz=16, nx=24, steps=10, dt=20000.0)
    report = evaluate_scheme(payload, include_field=True)
    # JSON-serializable report with the three deliverables.
    assert report["status"] == "ok"
    assert report["grid"]["shape"] == [16, 24]
    assert report["wedge"]["toe_x_m"] >= 0.0
    assert report["mass_balance"]["closure_rel"] < 1e-8
    well_ids = {w["id"]: w for w in report["wells"]}
    assert set(well_ids) == {"P1", "I1"}
    assert well_ids["P1"]["produced_salinity_kg_m3"] is not None
    assert well_ids["P1"]["produced_salinity_g_l"] == \
        well_ids["P1"]["produced_salinity_kg_m3"]
    # Full field payload carries the exact grid shape.
    assert report["concentration"]["shape"] == [16, 24]
    assert len(report["concentration"]["data"]) == 16
    assert len(report["concentration"]["data"][0]) == 24


def test_run_simulation_returns_numpy_arrays_and_ledger():
    payload = simultaneous_payload(nz=12, nx=18, steps=8, dt=20000.0)
    result = run_simulation(payload)
    assert isinstance(result.c_final, np.ndarray)
    assert result.c_final.shape == (12, 18)
    assert result.h_final.shape == (12, 18)
    assert result.qx_final.shape == (12, 19)
    assert result.qz_final.shape == (13, 18)
    assert result.ledger["closure_rel"] < 1e-8
    assert result.flow_info["backend"] == "numpy_jacobi_pcg"
    assert result.steps == 8
