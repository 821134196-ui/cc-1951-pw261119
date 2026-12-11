"""coastal_salt — coastal pump-and-injection salt-wedge evaluation.

Public API:

* :func:`evaluate_scheme` — run a full evaluation from a dict/JSON scenario;
* :func:`run_simulation` — same, returning the rich :class:`SimulationResult`
  with NumPy concentration/head arrays;
* :class:`Grid`, :class:`Scenario`, :class:`WellSpec`, :class:`Physics` —
  configuration objects;
* :class:`SubmissionService` — fast interactive submission + async jobs;
* :func:`verify_all` — the built-in conservation / SLA verification suite.
"""

from __future__ import annotations

import os as _os

# The stencil arrays are at most 300*900 ~= 270k cells and the solver does
# many small reductions / line sweeps.  On constrained containers the default
# OpenBLAS/OMP thread pool makes those tiny ops pay tens of milliseconds of
# thread synchronisation, which dominated the 300x900 solve time.  Pin the
# numerical runtimes to one thread before NumPy is imported anywhere in the
# package; an explicit caller-provided value still wins (setdefault).
for _thread_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    _os.environ.setdefault(_thread_var, "1")

from .grid import Grid, grid_from_payload
from .schema import (
    Scenario, Physics, WellSpec, BoundarySpec, TimeConfig, InitialCondition,
    RunOptions, parse_scenario, SchemeValidationError,
)
from .telemetry import PumpDataFeed, StationFeed, ResolvedRate, TelemetryError
from .flow import FlowSolver, FlowBC
from .ledger import MassLedger
from .wedge import extract_wedge, WedgeReport
from .model import SaltWedgeSimulator, SimulationResult, WellResult, run_simulation
from .evaluate import evaluate_scheme, evaluate_to_files
from .service import SubmissionService, Job

__version__ = "1.0.0"

__all__ = [
    "evaluate_scheme", "evaluate_to_files", "run_simulation",
    "SaltWedgeSimulator", "SimulationResult", "WellResult",
    "Grid", "grid_from_payload",
    "Scenario", "Physics", "WellSpec", "BoundarySpec", "TimeConfig",
    "InitialCondition", "RunOptions", "parse_scenario", "SchemeValidationError",
    "PumpDataFeed", "StationFeed", "ResolvedRate", "TelemetryError",
    "FlowSolver", "FlowBC", "MassLedger",
    "extract_wedge", "WedgeReport",
    "SubmissionService", "Job", "verify_all", "__version__",
]


def verify_all(**kwargs):
    """Run the built-in verification suite (lazy import to keep imports light)."""
    from .verify import run_all_checks
    return run_all_checks(**kwargs)
