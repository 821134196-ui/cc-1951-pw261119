"""High-level evaluation entry point used by the CLI, service and tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .model import SaltWedgeSimulator, SimulationResult, run_simulation
from .schema import Scenario, parse_scenario


def evaluate_scheme(scheme: dict | Scenario | str | Path,
                   include_field: bool = True) -> dict[str, Any]:
    """Run a pump-and-injection scheme evaluation.

    Parameters
    ----------
    scheme:
        A scheme dictionary, a :class:`Scenario`, or a path to a JSON file.
    include_field:
        Include the full 300x900 concentration/head arrays in the returned
        dictionary (as nested lists).  The Python result object with NumPy
        arrays is always available via :func:`run_simulation`.

    Returns
    -------
    dict
        JSON-serialisable evaluation report: wedge position, per-well
        wellhead salinity, mass-balance closure, telemetry quality and
        performance counters.
    """
    if isinstance(scheme, (str, Path)):
        path = Path(scheme)
        with open(path, "r", encoding="utf-8") as fh:
            scheme = json.load(fh)
    sc = parse_scenario(scheme)
    result: SimulationResult = SaltWedgeSimulator(sc).run()
    return result.to_dict(include_field=include_field)


def evaluate_to_files(scheme: dict | str | Path, out_dir: str | Path,
                       write_npy: bool = True) -> dict:
    """Run an evaluation and persist the report + optional NumPy fields."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if isinstance(scheme, (str, Path)):
        with open(scheme, "r", encoding="utf-8") as fh:
            scheme = json.load(fh)
    sc = parse_scenario(scheme)
    result = SaltWedgeSimulator(sc).run()
    report = result.to_dict(include_field=False)
    (out / "evaluation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if write_npy:
        np.save(out / "concentration.npy", result.c_final)
        np.save(out / "head.npy", result.h_final)
        wedge = result.wedge
        np.save(out / "wedge_interface_z.npy", wedge.interface_z)
    return report
