"""Scenario configuration objects and flexible dict/JSON parsing.

A scheme submission is a plain JSON-serialisable dictionary.  The parser is
deliberately tolerant of common naming variants (``rate``/``q``/``flow``,
``nz``/``rows``, Chinese-domain shorthand) while validating the物理上
essential invariants (positive grid, non-negative concentrations, finite
schedules).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .grid import Grid, grid_from_payload


class SchemeValidationError(ValueError):
    """Raised when a submitted scheme cannot be evaluated."""


@dataclass
class Physics:
    kx: float = 1.5e-5              # horizontal hydraulic conductivity [m/s]
    kz: float = 1.5e-5              # vertical hydraulic conductivity [m/s]
    porosity: float = 0.30
    d_x: float = 1.5e-5             # longitudinal/horizontal dispersion [m^2/s]
    d_z: float = 1.5e-6             # transverse/vertical dispersion [m^2/s]
    rho_fresh: float = 1000.0       # fresh water density [kg/m^3]
    rho_sea: float = 1025.0         # seawater density [kg/m^3]
    c_sea: float = 35.0             # seawater salt concentration [kg/m^3]
    density_coupling: bool = True
    specific_storage: float = 1.0e-5  # [1/m], S_s for the x-z continuity

    def density_coefficient(self) -> float:
        """``gamma`` such that ``(rho(C)-rho_f)/rho_f = gamma * C``."""
        if not self.density_coupling:
            return 0.0
        contrast = self.rho_sea - self.rho_fresh
        if contrast <= 0.0 or self.c_sea <= 0.0:
            return 0.0
        return contrast / (self.rho_fresh * self.c_sea)

    @property
    def density_contrast(self) -> float:
        return (self.rho_sea - self.rho_fresh) / self.rho_fresh


@dataclass
class BoundarySpec:
    """Transport + flow boundary condition for one side.

    side names: ``left`` (coast, x=x0), ``right`` (inland, x=x0+Lx),
    ``bottom`` (z=z0), ``top`` (z=z0+Lz).

    transport kind:
      * ``closed``  -> zero total salt flux (no advective/diffusive flux);
      * ``dirichlet`` / ``sea`` / ``fresh`` -> fixed face concentration ``c``.
    flow kind:
      * ``no_flow`` -> zero normal Darcy flux;
      * ``head``    -> prescribed freshwater head ``head`` [m].
    """

    flow: str = "no_flow"
    head: float = 0.0
    transport: str = "closed"
    c: float = 0.0

    def validate(self, side: str) -> None:
        if self.flow not in ("no_flow", "head"):
            raise SchemeValidationError(f"boundary {side}: bad flow BC {self.flow!r}")
        if self.transport not in ("closed", "dirichlet", "sea", "fresh"):
            raise SchemeValidationError(f"boundary {side}: bad transport BC {self.transport!r}")
        if not math.isfinite(self.head):
            raise SchemeValidationError(f"boundary {side}: head must be finite")
        if not math.isfinite(self.c) or self.c < 0:
            raise SchemeValidationError(f"boundary {side}: concentration must be >= 0 finite")

    @property
    def transport_value(self) -> float:
        if self.transport == "sea":
            return None  # filled from physics.c_sea by the model
        if self.transport == "fresh":
            return 0.0
        return float(self.c)


@dataclass
class WellSpec:
    id: str
    x: Optional[float] = None
    z: Optional[float] = None
    i: Optional[int] = None
    j: Optional[int] = None
    screen_cells: int = 1
    screen_height: Optional[float] = None  # [m]; overrides screen_cells*dz
    rate: Optional[float] = None          # signed [m^2/s per m width]: + inject, - pump
    schedule: Optional[list] = None       # [[t_s, rate|None], ...]
    inject_conc: float = 0.0              # [kg/m^3] concentration of injected water
    station: Optional[str] = None
    missing_policy: str = "hold_last"
    fallback_rate: float = 0.0

    def validate(self) -> None:
        if not self.id:
            raise SchemeValidationError("every well needs an id")
        if self.screen_cells < 1:
            raise SchemeValidationError(f"well {self.id}: screen_cells must be >= 1")
        if self.inject_conc < 0 or not math.isfinite(self.inject_conc):
            raise SchemeValidationError(f"well {self.id}: inject_conc must be finite >= 0")
        if self.rate is not None and not math.isfinite(float(self.rate)):
            raise SchemeValidationError(f"well {self.id}: rate must be finite")


@dataclass
class TimeConfig:
    duration: float = 90.0 * 86400.0     # [s]
    dt: Optional[float] = None            # fixed step [s]; None -> CFL auto
    dt_max: float = 5.0 * 86400.0
    cfl: float = 0.5
    max_steps: int = 400
    start_time: float = 0.0

    def validate(self) -> None:
        if self.duration <= 0:
            raise SchemeValidationError("time.duration must be positive")
        if self.dt is not None and self.dt <= 0:
            raise SchemeValidationError("time.dt must be positive")
        if not (0.0 < self.cfl <= 1.0):
            raise SchemeValidationError("time.cfl must be in (0, 1]")
        if self.max_steps < 1:
            raise SchemeValidationError("time.max_steps must be >= 1")


@dataclass
class InitialCondition:
    kind: str = "wedge"          # wedge | uniform | blob | array
    c0: float = 0.0              # uniform concentration [kg/m^3]
    toe_x: float = 3000.0        # initial wedge toe x [m]
    wedge_height: Optional[float] = None  # interface height at coast [m]; default ~ Lz
    transition_width: float = 12.0        # [m] tanh transition thickness (z)
    field: Optional[np.ndarray] = None     # explicit (nz, nx) concentration

    def validate(self, grid: Grid, c_sea: float) -> None:
        if self.kind not in ("wedge", "uniform", "blob", "array"):
            raise SchemeValidationError(f"unknown initial condition kind {self.kind!r}")
        if self.kind == "array":
            if self.field is None or np.asarray(self.field).shape != grid.shape:
                raise SchemeValidationError(
                    f"initial.field must have shape {grid.shape} for kind='array'")
        if self.c0 < 0 or not math.isfinite(self.c0):
            raise SchemeValidationError("initial.c0 must be finite >= 0")


@dataclass
class RunOptions:
    profile: str = "standard"          # standard | interactive | strict
    flow_refresh_steps: int = 5       # re-solve flow every N transport steps
    mg_tol: float = 1e-8
    mg_max_cycles: int = 12
    mg_warm_cycles: int = 3
    wedge_threshold_frac: float = 0.5  # fraction of c_sea for the toe
    keep_field: bool = True
    record_every: int = 1
    strict_ledger: bool = True         # raise on closure failure
    ledger_tol_rel: float = 1e-8


@dataclass
class Scenario:
    grid: Grid
    physics: Physics
    boundaries: dict[str, BoundarySpec]
    wells: list[WellSpec]
    time: TimeConfig
    initial: InitialCondition
    options: RunOptions
    name: str = "coastal-scheme"
    raw: dict[str, Any] = field(default_factory=dict)

    def boundary(self, side: str) -> BoundarySpec:
        return self.boundaries[side]


_SIDE_ALIASES = {
    "left": "left", "west": "left", "coast": "left", "sea": "left", "x0": "left",
    "right": "right", "east": "right", "inland": "right", "x1": "right",
    "bottom": "bottom", "base": "bottom", "bed": "bottom", "z0": "bottom", "lower": "bottom",
    "top": "top", "surface": "top", "water_table": "top", "z1": "top", "upper": "top",
}


def _as_float(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            try:
                return float(d[k])
            except (TypeError, ValueError):
                continue
    return default


def parse_scenario(payload: dict | Scenario) -> Scenario:
    """Parse a scheme dictionary into a validated :class:`Scenario`."""
    if isinstance(payload, Scenario):
        return payload
    if not isinstance(payload, dict):
        raise SchemeValidationError("scheme payload must be a JSON object")

    try:
        grid = grid_from_payload(payload)
    except (ValueError, TypeError) as exc:
        # Grid construction validates dimensions/cell sizes/porosity; surface
        # these as scheme validation errors (HTTP 400) rather than 500s.
        raise SchemeValidationError(f"invalid grid specification: {exc}") from exc

    p = payload.get("physics", payload)
    if not isinstance(p, dict):
        p = {}
    physics = Physics(
        kx=_as_float(p, "kx", "Kx", "k_h", "hydraulic_conductivity", default=1.5e-5),
        kz=_as_float(p, "kz", "Kz", "k_v", default=_as_float(p, "kx", "Kx", default=1.5e-5)),
        porosity=grid.porosity,
        d_x=_as_float(p, "d_x", "Dx", "dispersion_x", "diffusion_x", default=1.5e-5),
        d_z=_as_float(p, "d_z", "Dz", "dispersion_z", "diffusion_z", default=1.5e-6),
        rho_fresh=_as_float(p, "rho_fresh", "rho_f", "rho0", default=1000.0),
        rho_sea=_as_float(p, "rho_sea", "rho_s", "rho1", default=1025.0),
        c_sea=_as_float(p, "c_sea", "C_sea", "salinity_sea", "seawater_conc", default=35.0),
        density_coupling=bool(p.get("density_coupling", p.get("density_driven", True))),
        specific_storage=_as_float(p, "specific_storage", "Ss", "s_s", default=1.0e-5),
    )
    # Explicit density contrast override: density_contrast=0 disables buoyancy.
    if "density_contrast" in p and p["density_contrast"] is not None:
        dc = float(p["density_contrast"])
        if dc == 0.0:
            physics.density_coupling = False
            physics.rho_sea = physics.rho_fresh
        elif dc > 0:
            physics.rho_sea = physics.rho_fresh * (1.0 + dc)

    # Boundaries ----------------------------------------------------------------
    braw = payload.get("boundaries", {}) or {}
    if not isinstance(braw, dict):
        raise SchemeValidationError("boundaries must be an object keyed by side")
    defaults = {
        "left": BoundarySpec(flow="head", head=grid.z0 + grid.length_z - 5.0,
                             transport="sea", c=physics.c_sea),
        "right": BoundarySpec(flow="no_flow", transport="fresh", c=0.0),
        "bottom": BoundarySpec(flow="no_flow", transport="closed"),
        "top": BoundarySpec(flow="no_flow", transport="closed"),
    }
    boundaries: dict[str, BoundarySpec] = {}
    for raw_side, spec in braw.items():
        side = _SIDE_ALIASES.get(str(raw_side).lower(), str(raw_side).lower())
        if side not in defaults:
            raise SchemeValidationError(f"unknown boundary side {raw_side!r}")
        if spec is None:
            boundaries[side] = defaults[side]
            continue
        if isinstance(spec, str):
            fb = "head" if spec in ("head", "fixed_head") else "no_flow"
            tb = spec if spec in ("closed", "dirichlet", "sea", "fresh") else "closed"
            spec = {"flow": fb, "transport": tb}
        if not isinstance(spec, dict):
            raise SchemeValidationError(f"boundary {raw_side!r} must be an object or string")
        base = defaults[side]
        bs = BoundarySpec(
            flow=str(spec.get("flow", spec.get("flow_bc", base.flow))),
            head=_as_float(spec, "head", "h", "head_value", default=base.head),
            transport=str(spec.get("transport", spec.get("transport_bc",
                                                          spec.get("salt_bc", base.transport)))),
            c=_as_float(spec, "c", "concentration", "C", "value", default=base.c),
        )
        if bs.transport == "sea" and (spec.get("c") is None):
            bs.c = physics.c_sea
        bs.validate(side)
        boundaries[side] = bs
    for side, d in defaults.items():
        boundaries.setdefault(side, d)

    # Wells ---------------------------------------------------------------------
    wells: list[WellSpec] = []
    for wraw in payload.get("wells", []) or []:
        if not isinstance(wraw, dict):
            raise SchemeValidationError("each well must be an object")
        wid = str(wraw.get("id", wraw.get("name", f"well-{len(wells)+1}")))
        schedule = wraw.get("schedule", wraw.get("series"))
        rate = wraw.get("rate", wraw.get("q", wraw.get("flow", wraw.get("Q"))))
        if schedule is not None:
            schedule = [[float(seg[0]), None if seg[1] is None else float(seg[1])]
                        if isinstance(seg, (list, tuple)) else
                        [float(seg.get("t", 0.0)), seg.get("rate", seg.get("q"))]
                        for seg in schedule]
        screen = int(wraw.get("screen_cells", wraw.get("n_screen", wraw.get("screen", 1))))
        wh = wraw.get("screen_height", wraw.get("screen_length"))
        w = WellSpec(
            id=wid,
            x=wraw.get("x"), z=wraw.get("z"),
            i=wraw.get("i", wraw.get("col")), j=wraw.get("j", wraw.get("row")),
            screen_cells=screen,
            screen_height=float(wh) if wh is not None else None,
            rate=None if rate is None else float(rate),
            schedule=schedule,
            inject_conc=float(wraw.get("inject_conc", wraw.get("c_inj", wraw.get("cinj", 0.0)))),
            station=wraw.get("station", wraw.get("station_id")),
            missing_policy=str(wraw.get("missing_policy", "hold_last")),
            fallback_rate=float(wraw.get("fallback_rate", 0.0) or 0.0),
        )
        w.validate()
        wells.append(w)

    # Time ---------------------------------------------------------------------
    traw = payload.get("time", payload.get("time_config", {})) or {}
    if not isinstance(traw, dict):
        traw = {}
    time = TimeConfig(
        duration=_as_float(traw, "duration", "duration_s", "T", default=90.0 * 86400.0),
        dt=_as_float(traw, "dt", "dt_s", "time_step"),
        dt_max=_as_float(traw, "dt_max", "dt_max_s", default=5.0 * 86400.0),
        cfl=_as_float(traw, "cfl", default=0.5),
        max_steps=int(traw.get("max_steps", 400)),
        start_time=_as_float(traw, "start_time", "t0", default=0.0),
    )
    time.validate()

    # Initial condition ---------------------------------------------------------
    iraw = payload.get("initial", payload.get("initial_condition", {})) or {}
    if not isinstance(iraw, dict):
        iraw = {}
    field = iraw.get("field", iraw.get("C0_field"))
    if field is not None:
        field = np.asarray(field, dtype=float)
    initial = InitialCondition(
        kind=str(iraw.get("kind", "wedge")),
        c0=_as_float(iraw, "c0", "C0", "concentration", default=0.0),
        toe_x=_as_float(iraw, "toe_x", "toe", "wedge_toe_x", default=min(3000.0, grid.length_x * 0.4)),
        wedge_height=_as_float(iraw, "wedge_height", "coast_depth", "h_wedge"),
        transition_width=_as_float(iraw, "transition_width", "width", default=max(grid.dz * 2, 5.0)),
        field=field,
    )
    initial.validate(grid, physics.c_sea)

    oraw = payload.get("options", {}) or {}
    if not isinstance(oraw, dict):
        oraw = {}
    profile = str(oraw.get("profile", payload.get("profile", "standard")))
    if profile == "interactive":
        opt_defaults = dict(flow_refresh_steps=10, mg_warm_cycles=2, mg_max_cycles=8,
                            mg_tol=1e-7, max_steps_override=120)
    elif profile == "strict":
        opt_defaults = dict(flow_refresh_steps=1, mg_warm_cycles=8, mg_max_cycles=20,
                            mg_tol=1e-10, ledger_tol_rel=1e-10)
    else:
        opt_defaults = {}
    options = RunOptions(
        profile=profile,
        flow_refresh_steps=int(oraw.get("flow_refresh_steps", opt_defaults.get("flow_refresh_steps", 5))),
        mg_tol=float(oraw.get("mg_tol", opt_defaults.get("mg_tol", 1e-8))),
        mg_max_cycles=int(oraw.get("mg_max_cycles", opt_defaults.get("mg_max_cycles", 12))),
        mg_warm_cycles=int(oraw.get("mg_warm_cycles", opt_defaults.get("mg_warm_cycles", 3))),
        wedge_threshold_frac=float(oraw.get("wedge_threshold_frac", 0.5)),
        keep_field=bool(oraw.get("keep_field", True)),
        record_every=int(oraw.get("record_every", 1)),
        strict_ledger=bool(oraw.get("strict_ledger", True)),
        ledger_tol_rel=float(oraw.get("ledger_tol_rel", opt_defaults.get("ledger_tol_rel", 1e-8))),
    )
    if profile == "interactive" and "max_steps" not in traw:
        time.max_steps = min(time.max_steps, opt_defaults["max_steps_override"])

    name = str(payload.get("name", payload.get("scheme_name", "coastal-scheme")))
    return Scenario(grid=grid, physics=physics, boundaries=boundaries, wells=wells,
                    time=time, initial=initial, options=options, name=name, raw=payload)
