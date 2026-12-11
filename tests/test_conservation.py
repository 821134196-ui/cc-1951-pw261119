"""The four conservation scenarios mandated by the brief, plus the
missing-telemetry mass-retention rule.  These call the same check functions
that ``python -m coastal_salt.verify`` runs, so the pytest suite and the
delivered verification report cannot drift."""

from __future__ import annotations

import numpy as np

from coastal_salt import verify as v


def test_check1_closed_boundaries_mass_invariant():
    chk = v.check_closed_boundaries()
    m = chk["metrics"]
    assert chk["passed"] is True, chk["detail"]
    assert m["closure_rel"] < 1e-8
    assert m["boundary_out_kg"] == 0.0
    assert m["M0_kg"] == m["M1_kg"]
    assert m["steps"] == 80


def test_check2_density_contrast_zero_and_diffusion_analytic():
    chk = v.check_density_zero()
    m = chk["metrics"]
    assert chk["passed"] is True, chk["detail"]
    assert m["density_coefficient_gamma"] == 0.0
    assert m["max_face_speed_without_buoyancy_m_s"] < 1e-15
    assert m["uniform_field_max_drift"] < 1e-10
    assert m["analytic_diffusion_rel_err"] < 2e-3
    assert m["ledger_closure_rel"] < 1e-8


def test_check3_well_rate_sign_switch_conserves_both_phases():
    chk = v.check_sign_switch()
    m = chk["metrics"]
    assert chk["passed"] is True, chk["detail"]
    assert m["well_kind"] == "switching"
    assert m["pumping_steps"] > 0 and m["injection_steps"] > 0
    assert m["closure_rel_pure_fresh_inj"] < 1e-8
    assert m["closure_rel_seawater_inj"] < 1e-8
    assert m["well_ledger_recompute_rel_err"] < 1e-9
    # Produced salinity at the switching well is a finite, physical value.
    assert 0.0 < m["produced_salinity_kg_m3"] < 35.0


def test_check4_pumping_and_injection_simultaneous():
    chk = v.check_simultaneous()
    m = chk["metrics"]
    assert chk["passed"] is True, chk["detail"]
    assert m["kinds"] == {"P1": "pumping", "I1": "injection"}
    assert m["first_step_phases"] == {"P1": "pumping", "I1": "injection"}
    assert m["closure_rel"] < 1e-8
    assert m["P1_salt_extracted_kg"] > 0
    assert m["I1_injected_salt_kg"] > 0
    assert m["well_ledger_recompute_rel_err"] < 1e-9


def test_check5_missing_telemetry_never_deletes_salt():
    chk = v.check_missing_telemetry()
    m = chk["metrics"]
    assert chk["passed"] is True, chk["detail"]
    # Hold-last across the gap is bit-for-bit the complete-data trajectory.
    assert m["held_vs_complete_max_field_err"] == 0.0
    assert m["held_vs_complete_mass_rel_err"] == 0.0
    assert m["hold_last_closure_rel"] < 1e-8
    assert m["zero_policy_closure_rel"] < 1e-8
    assert m["missing_resolutions_recorded"] > 0
    assert "held_last_known" in m["statuses_seen"]
    assert m["zero_policy_min_concentration"] >= 0.0
    # The zero-policy run still carries its initial salt mass minus the
    # documented pumping removal -- never a silent reset.
    assert m["zero_policy_M1_kg"] > 0.0


def test_all_five_quick_checks_pass_together():
    report = v.run_all_checks(quick=True, write_report=False)
    assert report["all_passed"] is True
    assert len(report["checks"]) == 5
    assert all(c["passed"] for c in report["checks"])
