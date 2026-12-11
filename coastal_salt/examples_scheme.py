"""Ready-made scheme payloads used by demos, benchmarks and verification.

The canonical task payload is the literal ``300 x 900`` grid
(``C.shape == (300, 900)``: 300 vertical rows, 900 coast->inland columns)
with the coastal pump-and-injection layout described in the task brief.
"""

from __future__ import annotations

import copy


def canonical_payload(profile: str = "standard", duration_days: float = 120.0) -> dict:
    """Full coastal cross-section: sea boundary left, freshwater inland right."""
    return {
        "name": "coastal-pump-inject-300x900",
        "profile": profile,
        "grid": {"nz": 300, "nx": 900, "dx": 10.0, "dz": 2.0, "porosity": 0.30},
        "physics": {
            "kx": 1.5e-5, "kz": 1.5e-5,
            "d_x": 1.5e-5, "d_z": 1.5e-6,
            "rho_fresh": 1000.0, "rho_sea": 1025.0, "c_sea": 35.0,
            "density_coupling": True, "specific_storage": 1.0e-5,
        },
        "initial": {
            "kind": "wedge", "toe_x": 3000.0, "transition_width": 10.0,
        },
        "boundaries": {
            "left": {"flow": "head", "head": 595.0, "transport": "sea", "c": 35.0},
            "right": {"flow": "no_flow", "transport": "fresh", "c": 0.0},
            "bottom": {"flow": "no_flow", "transport": "closed"},
            "top": {"flow": "no_flow", "transport": "closed"},
        },
        "wells": [
            {
                "id": "P-01", "station": "PS-A",
                "x": 4200.0, "z": 250.0, "screen_cells": 12,
                "rate": -4.0e-5,            # pumping [m^2/s per m width]
            },
            {
                "id": "I-01", "station": "IS-B",
                "x": 1800.0, "z": 300.0, "screen_cells": 12,
                "rate": 3.0e-5,             # freshwater injection
                "inject_conc": 0.0,
            },
        ],
        "time": {"duration": duration_days * 86400.0, "dt_max": 5.0 * 86400.0,
                 "cfl": 0.5, "max_steps": 400},
        "options": {"wedge_threshold_frac": 0.5},
    }


def interactive_payload() -> dict:
    """300x900 payload tuned for a fast interactive forecast."""
    p = canonical_payload(profile="interactive", duration_days=60.0)
    p["name"] = "coastal-interactive-300x900"
    p["options"] = {
        "wedge_threshold_frac": 0.5,
        "flow_refresh_steps": 10,
        "mg_warm_cycles": 2,
        "mg_max_cycles": 8,
        "mg_tol": 1e-7,
    }
    p["time"] = {"duration": 60.0 * 86400.0, "dt_max": 5.0 * 86400.0,
                 "cfl": 0.5, "max_steps": 120}
    return p


def closed_conservation_payload(nz: int = 40, nx: int = 60, steps: int = 80,
                                dt: float = 20000.0) -> dict:
    """All boundaries closed; smooth salt field; no wells."""
    return {
        "name": "check-closed",
        "grid": {"nz": nz, "nx": nx, "dx": 10.0, "dz": 2.0, "porosity": 0.35},
        "physics": {"kx": 1.0e-5, "kz": 1.0e-5, "d_x": 2.0e-5, "d_z": 2.0e-6,
                    "rho_fresh": 1000.0, "rho_sea": 1025.0, "c_sea": 35.0},
        "initial": {"kind": "blob", "c0": 2.0},
        "boundaries": {
            "left": {"flow": "no_flow", "transport": "closed"},
            "right": {"flow": "no_flow", "transport": "closed"},
            "bottom": {"flow": "no_flow", "transport": "closed"},
            "top": {"flow": "no_flow", "transport": "closed"},
        },
        "wells": [],
        "time": {"duration": steps * dt, "dt": dt, "cfl": 0.5, "max_steps": steps + 5},
        "options": {"strict_ledger": True, "ledger_tol_rel": 1e-9,
                    "mg_tol": 1e-9, "mg_max_cycles": 20, "mg_warm_cycles": 6},
    }


def density_zero_payload(nz: int = 32, nx: int = 48, steps: int = 60,
                         dt: float = 40000.0) -> dict:
    """Density contrast exactly zero, closed box, diffusion-dominated."""
    p = closed_conservation_payload(nz, nx, steps, dt)
    p["name"] = "check-density-zero"
    p["physics"]["density_contrast"] = 0.0
    p["physics"]["density_coupling"] = False
    p["physics"]["d_x"] = 1.0e-5
    p["physics"]["d_z"] = 1.0e-5
    p["initial"] = {"kind": "uniform", "c0": 10.0}
    return p


def sign_switch_payload(nz: int = 24, nx: int = 48, dt: float = 20000.0,
                        half_steps: int = 40, inj_conc: float = 0.0,
                        missing_gap: bool = False) -> dict:
    """One well switches pumping -> injection at mid-time, closed boundaries."""
    t_half = half_steps * dt
    if missing_gap:
        # Telemetry gap during the pumping phase: a None sample at t=10*dt
        # with hold_last policy; mass accounting must stay closed.
        schedule = [[0.0, -2.0e-5],
                    [10 * dt, None],
                    [12 * dt, None],
                    [t_half, 2.0e-5]]
    else:
        schedule = [[0.0, -2.0e-5], [t_half, 2.0e-5]]
    return {
        "name": "check-sign-switch",
        "grid": {"nz": nz, "nx": nx, "dx": 10.0, "dz": 2.0, "porosity": 0.35},
        "physics": {"kx": 1.0e-5, "kz": 1.0e-5, "d_x": 1.0e-6, "d_z": 1.0e-6,
                    "density_contrast": 0.0, "c_sea": 35.0},
        "initial": {"kind": "uniform", "c0": 12.0},
        "boundaries": {s: {"flow": "no_flow", "transport": "closed"}
                       for s in ("left", "right", "bottom", "top")},
        "wells": [{
            "id": "W-SW", "station": "ST-SW", "x": 240.0, "z": 24.0,
            "screen_cells": 3, "schedule": schedule,
            "inject_conc": inj_conc, "missing_policy": "hold_last",
        }],
        "time": {"duration": 2 * half_steps * dt, "dt": dt, "cfl": 0.5,
                 "max_steps": 2 * half_steps + 5},
        "options": {"strict_ledger": True, "ledger_tol_rel": 1e-9,
                    "flow_refresh_steps": 1, "mg_tol": 1e-9,
                    "mg_max_cycles": 20, "mg_warm_cycles": 8},
    }


def simultaneous_payload(nz: int = 24, nx: int = 48, steps: int = 60,
                       dt: float = 20000.0) -> dict:
    """A pumping well and an injection well active at the same time."""
    return {
        "name": "check-simultaneous",
        "grid": {"nz": nz, "nx": nx, "dx": 10.0, "dz": 2.0, "porosity": 0.35},
        "physics": {"kx": 1.0e-5, "kz": 1.0e-5, "d_x": 1.0e-6, "d_z": 1.0e-6,
                    "density_contrast": 0.0, "c_sea": 35.0},
        "initial": {"kind": "uniform", "c0": 10.0},
        "boundaries": {s: {"flow": "no_flow", "transport": "closed"}
                       for s in ("left", "right", "bottom", "top")},
        "wells": [
            {"id": "P1", "x": 150.0, "z": 24.0, "screen_cells": 3,
             "rate": -2.0e-5},
            {"id": "I1", "x": 330.0, "z": 24.0, "screen_cells": 3,
             "rate": 1.5e-5, "inject_conc": 35.0},
        ],
        "time": {"duration": steps * dt, "dt": dt, "cfl": 0.5, "max_steps": steps + 5},
        "options": {"strict_ledger": True, "ledger_tol_rel": 1e-9,
                    "flow_refresh_steps": 1, "mg_tol": 1e-9,
                    "mg_max_cycles": 20, "mg_warm_cycles": 8},
    }


def missing_telemetry_payload(policy: str = "hold_last", nz: int = 24, nx: int = 48,
                             steps: int = 60, dt: float = 20000.0) -> dict:
    """Pump station feed drops samples for a window; policy selectable."""
    schedule = [[0.0, -2.0e-5],
                [20 * dt, None],
                [30 * dt, None],
                [steps * dt + 1, -2.0e-5]]
    p = sign_switch_payload(nz, nx, dt, half_steps=steps // 2, missing_gap=False)
    p["name"] = f"check-missing-{policy}"
    p["wells"] = [{
        "id": "W-MISS", "station": "PS-LOST", "x": 240.0, "z": 24.0,
        "screen_cells": 3, "schedule": schedule,
        "inject_conc": 0.0, "missing_policy": policy, "fallback_rate": 0.0,
    }]
    p["time"] = {"duration": steps * dt, "dt": dt, "cfl": 0.5, "max_steps": steps + 5}
    return p


def with_profile(payload: dict, profile: str) -> dict:
    p = copy.deepcopy(payload)
    p["profile"] = profile
    p.setdefault("options", {})["profile"] = profile
    return p
