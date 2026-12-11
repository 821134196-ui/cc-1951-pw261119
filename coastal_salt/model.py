"""Coupled pump-and-injection salt-wedge simulator.

The time loop is a sequential coupling of:

1. telemetry resolution (missing-data gate; the resolved signed rate is the
   single source of truth for water *and* salt bookkeeping);
2. implicit-Euler variable-density Darcy flow solved by geometric multigrid
   (re-solved every ``flow_refresh_steps`` or whenever a well rate changes);
3. conservative explicit upwind + dispersion transport with well sources;
4. mass-ledger accumulation and wellhead salinity aggregation.

The simulation is deterministic given a scenario and uses float64 throughout.
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .flow import FlowSolver, FlowBC
from .ledger import MassLedger
from .telemetry import PumpDataFeed, ResolvedRate, STATUS_OK
from .transport import compute_salt_fluxes, transport_step
from .wedge import extract_wedge, WedgeReport


# ---------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------

def build_initial_concentration(scenario, grid) -> np.ndarray:
    ic = scenario.initial
    c_sea = scenario.physics.c_sea
    nz, nx = grid.nz, grid.nx
    if ic.kind == "array":
        c = np.array(ic.field, dtype=float, copy=True)
        return np.clip(c, 0.0, max(c_sea * 1.5, ic.c0))
    if ic.kind == "uniform":
        return np.full((nz, nx), float(ic.c0), dtype=float)
    if ic.kind == "blob":
        zc = grid.z_centers[:, None]
        xc = grid.x_centers[None, :]
        xb, zb = grid.length_x * 0.35, grid.length_z * 0.5
        c = ic.c0 + c_sea * np.exp(-(((xc - xb) / (grid.length_x * 0.18)) ** 2
                                     + ((zc - zb) / (grid.length_z * 0.22)) ** 2))
        return np.clip(c, 0.0, c_sea)
    # "wedge": tanh interface sloping from full depth at the coast to the toe.
    zc = grid.z_centers[:, None]
    xc = grid.x_centers[None, :]
    toe = float(ic.toe_x)
    h_coast = ic.wedge_height if ic.wedge_height is not None else grid.length_z + grid.dz
    xn = np.clip(xc / max(toe, 1e-9), 0.0, 1.5)
    z_interface = h_coast * (1.0 - xn)
    w = max(ic.transition_width, grid.dz)
    c = c_sea * 0.5 * (1.0 - np.tanh((zc - z_interface) / w))
    # Everything inland of the toe starts fresh at the bottom too.
    c = np.where(xc > toe, c * np.exp(-((xc - toe) / (grid.dx * 4.0)) ** 2), c)
    return np.clip(c, 0.0, c_sea)


# ---------------------------------------------------------------------------
# Well geometry / rate helpers
# ---------------------------------------------------------------------------

@dataclass
class WellGeometry:
    spec: object
    key: str
    iw: int
    rows: np.ndarray          # screen row indices
    screen_length: float      # [m]


def resolve_well_geometry(well, grid) -> WellGeometry:
    if well.i is not None:
        iw = int(np.clip(int(well.i), 0, grid.nx - 1))
    elif well.x is not None:
        iw = grid.snap_x(float(well.x))
    else:
        iw = grid.nx // 2

    if well.j is not None:
        jc = int(np.clip(int(well.j), 0, grid.nz - 1))
    elif well.z is not None:
        jc = grid.snap_z(float(well.z))
    else:
        jc = grid.nz // 2

    n = max(1, int(well.screen_cells))
    if well.screen_height is not None:
        n = max(1, int(round(float(well.screen_height) / grid.dz)))
    half = n // 2
    js = np.arange(jc - half, jc - half + n)
    js = js[(js >= 0) & (js < grid.nz)]
    if js.size == 0:
        js = np.array([jc], dtype=int)
    screen_length = float(js.size * grid.dz)
    key = str(well.station or well.id)
    return WellGeometry(spec=well, key=key, iw=iw, rows=js, screen_length=screen_length)


def _max_schedule_rate(well) -> float:
    """Conservative maximum |rate| reachable through the well's series."""
    candidates = []
    if well.rate is not None:
        candidates.append(abs(float(well.rate)))
    if well.schedule:
        for seg in well.schedule:
            if isinstance(seg, dict):
                q = seg.get("rate", seg.get("q"))
            else:
                q = seg[1] if isinstance(seg, (list, tuple)) and len(seg) > 1 else None
            if q is not None:
                try:
                    fq = float(q)
                    if np.isfinite(fq):
                        candidates.append(abs(fq))
                except (TypeError, ValueError):
                    pass
    return max(candidates, default=0.0)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class WellResult:
    id: str
    station: Optional[str]
    x: float
    z_center: float
    kind: str                      # pumping | injection | switching | idle
    total_water_m3_per_m: float = 0.0
    total_salt_kg: float = 0.0
    produced_salinity_kg_m3: Optional[float] = None
    injected_water_m3_per_m: float = 0.0
    injected_salt_kg: float = 0.0
    max_abs_rate: float = 0.0
    series: list[dict] = field(default_factory=list)
    data_quality: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "station": self.station,
            "x_m": self.x,
            "z_center_m": self.z_center,
            "kind": self.kind,
            "total_water_extracted_m3_per_m_width": self.total_water_m3_per_m,
            "total_salt_extracted_kg": self.total_salt_kg,
            "produced_salinity_kg_m3": self.produced_salinity_kg_m3,
            "produced_salinity_g_l": (None if self.produced_salinity_kg_m3 is None
                                      else self.produced_salinity_kg_m3),
            "injected_water_m3_per_m_width": self.injected_water_m3_per_m,
            "injected_salt_kg": self.injected_salt_kg,
            "max_abs_rate_m2_s": self.max_abs_rate,
            "series": self.series,
            "data_quality": self.data_quality,
        }


@dataclass
class SimulationResult:
    scenario_name: str
    grid_dict: dict
    c_final: np.ndarray
    h_final: np.ndarray
    qx_final: np.ndarray
    qz_final: np.ndarray
    dt_s: float
    steps: int
    duration_simulated_s: float
    ledger: dict
    wedge: WedgeReport
    wedge_history: list[dict]
    wells: list[WellResult]
    telemetry_report: dict
    performance: dict
    flow_info: dict
    initial_mass_kg: float
    final_mass_kg: float

    def summary(self) -> dict:
        """JSON-serialisable summary without the full concentration field."""
        return {
            "status": "ok",
            "scheme": self.scenario_name,
            "grid": self.grid_dict,
            "time": {
                "dt_s": self.dt_s,
                "steps": self.steps,
                "duration_s": self.duration_simulated_s,
                "duration_days": self.duration_simulated_s / 86400.0,
            },
            "wedge": self.wedge.to_dict(),
            "wells": [w.to_dict() for w in self.wells],
            "mass_balance": self.ledger,
            "telemetry": self.telemetry_report,
            "performance": self.performance,
            "flow": self.flow_info,
            "mass": {"M0_kg": self.initial_mass_kg, "M1_kg": self.final_mass_kg},
        }

    def to_dict(self, include_field: bool = True) -> dict:
        d = self.summary()
        if include_field:
            d["concentration"] = {
                "shape": list(self.c_final.shape),
                "units": "kg/m^3",
                "data": np.round(self.c_final, 9).tolist(),
            }
            d["head"] = {
                "shape": list(self.h_final.shape),
                "units": "m (freshwater head)",
                "data": np.round(self.h_final, 6).tolist(),
            }
        return d


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class SaltWedgeSimulator:
    """Run a :class:`~coastal_salt.schema.Scenario` to completion."""

    def __init__(self, scenario):
        self.sc = scenario
        self.grid = scenario.grid
        self.physics = scenario.physics
        self.opts = scenario.options
        self.geoms = [resolve_well_geometry(w, self.grid) for w in scenario.wells]
        self.feed = PumpDataFeed.from_wells(scenario.wells)
        self.ledger = MassLedger(porosity=self.grid.porosity,
                                cell_volume=self.grid.cell_area)
        self.well_results = {
            g.spec.id: WellResult(
                id=g.spec.id, station=g.spec.station,
                x=float(self.grid.x_centers[g.iw]),
                z_center=float(self.grid.z_centers[int(np.mean(g.rows))]),
                kind="idle")
            for g in self.geoms
        }

    # -- fixed CFL-safe step selection --------------------------------------
    def choose_dt(self, c0) -> float:
        tc = self.sc.time
        if tc.dt is not None:
            return float(tc.dt)
        g = self.grid
        # Initial flow field at t=start with t=0 resolved rates.
        flow_bc = self._flow_bc()
        solver_probe = FlowSolver(g, self.physics, flow_bc, dt=max(tc.dt_max, 1.0))
        qsrc0 = np.zeros(g.shape)
        q_est = []
        t0 = tc.start_time
        for geom in self.geoms:
            rr = self.feed.resolve(geom.key, t0)
            Q = rr.rate
            n = geom.rows.size
            q_cell = Q / (n * g.cell_area)
            qsrc0[geom.rows, geom.iw] += q_cell
            q_est.append((Q, n))
        try:
            _, qx0, qz0, _ = solver_probe.solve(
                c0, qsrc0, h_prev=None, tol=1e-6, max_cycles=6, warm_cycles=6)
        except np.linalg.LinAlgError:
            qx0 = np.zeros((g.nz, g.nx + 1))
            qz0 = np.zeros((g.nz + 1, g.nx))

        from .transport import cfl_timestep
        dt = cfl_timestep(c0, qx0, qz0, q_est, g, self.physics, tc)
        # Extra conservative well-screen velocity scale for later rate switches.
        cfl = tc.cfl
        for geom in self.geoms:
            qmax = _max_schedule_rate(geom.spec)
            v_well = qmax / max(geom.screen_length, 1e-9)
            dt = min(dt, cfl * g.dz / max(v_well, 1e-18),
                     cfl * g.dx / max(v_well, 1e-18))
        return max(min(dt, tc.dt_max), 1.0)

    def _flow_bc(self) -> FlowBC:
        b = self.sc.boundaries
        return FlowBC(
            left=b["left"].flow, h_left=b["left"].head,
            right=b["right"].flow, h_right=b["right"].head,
            bottom=b["bottom"].flow, h_bottom=b["bottom"].head,
            top=b["top"].flow, h_top=b["top"].head,
        )

    # -- main loop -----------------------------------------------------------
    def run(self) -> SimulationResult:
        t_wall0 = _time.perf_counter()
        sc, g = self.sc, self.grid
        tc, opts = sc.time, sc.options
        c = build_initial_concentration(sc, g)
        self.ledger.initialize(c)

        dt_target = self.choose_dt(c)
        n_steps = int(np.ceil(tc.duration / dt_target))
        if n_steps > tc.max_steps:
            if tc.dt is None:
                # Enlarge the auto step to honour the interactive step budget.
                dt = tc.duration / tc.max_steps
                n_steps = tc.max_steps
            else:
                raise ValueError(
                    f"configured dt={tc.dt} yields {n_steps} steps > max_steps="
                    f"{tc.max_steps}; increase time.max_steps or reduce duration")
        else:
            dt = tc.duration / n_steps
        dt = min(dt, tc.dt_max) if tc.dt is None else float(tc.dt)
        if tc.dt is not None:
            n_steps = int(round(tc.duration / dt))
            dt = tc.duration / n_steps if n_steps > 0 else dt

        flow_bc = self._flow_bc()
        solver = FlowSolver(g, self.physics, flow_bc, dt=dt)

        h = np.zeros(g.shape, dtype=float)
        qx = np.zeros((g.nz, g.nx + 1))
        qz = np.zeros((g.nz + 1, g.nx))
        last_rate_signature = None
        flow_info_last = {}
        wedge_history = []
        max_flow_res = 0.0

        for n in range(n_steps):
            t = tc.start_time + n * dt

            # --- resolve telemetry + assemble water/salt well sources --------
            qsrc = np.zeros(g.shape, dtype=float)
            sw = np.zeros(g.shape, dtype=float)
            rate_signature = []
            step_well_meta = {}
            for geom in self.geoms:
                w = geom.spec
                rr: ResolvedRate = self.feed.resolve(geom.key, t)
                Q = float(rr.rate)
                rate_signature.append((geom.key, round(Q, 12), rr.status))
                rows = geom.rows
                nscr = rows.size
                q_cell = Q / (nscr * g.cell_area)   # [1/s] per screen cell
                qsrc[rows, geom.iw] += q_cell

                wr = self.well_results[w.id]
                wr.max_abs_rate = max(wr.max_abs_rate, abs(Q))
                qc = None
                if Q > 0.0:
                    c_src = float(w.inject_conc)
                    for jj in rows:
                        sw[jj, geom.iw] += q_cell * c_src
                    wr.injected_water_m3_per_m += dt * Q
                    wr.injected_salt_kg += dt * Q * c_src
                    qc = c_src
                    phase = "injection"
                elif Q < 0.0:
                    c_screen = c[rows, geom.iw]
                    for k, jj in enumerate(rows):
                        sw[jj, geom.iw] += q_cell * float(c_screen[k])
                    salt_removed = float(np.sum((-Q / nscr) * c_screen))  # kg/s
                    wr.total_water_m3_per_m += dt * (-Q)
                    wr.total_salt_kg += dt * salt_removed
                    qc = float(np.mean(c_screen))
                    phase = "pumping"
                else:
                    qc = 0.0
                    phase = "idle"

                wr.series.append({
                    "t_s": float(t), "t_days": float(t / 86400.0),
                    "rate_m2_s": Q, "phase": phase,
                    "wellhead_salinity_kg_m3": qc if phase == "pumping" else None,
                    "inject_conc_kg_m3": float(w.inject_conc) if phase == "injection" else None,
                    "data_status": rr.status, "missing": bool(rr.missing),
                    "note": rr.note,
                })
                step_well_meta[w.id] = rr.as_dict()

            sig = tuple(rate_signature)
            need_flow = (n % max(1, opts.flow_refresh_steps) == 0) or (sig != last_rate_signature)
            if need_flow:
                h_prev = h if n > 0 else None
                h, qx, qz, info = solver.solve(
                    c, qsrc, h_prev=h_prev, tol=opts.mg_tol,
                    max_cycles=opts.mg_max_cycles, warm_cycles=opts.mg_warm_cycles)
                flow_info_last = info
                res_max, _ = solver.water_balance_residual(h, h_prev if n > 0 else None,
                                                           qx, qz, qsrc)
                max_flow_res = max(max_flow_res, res_max)
                last_rate_signature = sig

            # --- conservative salt transport ---------------------------------
            fx, fz, boundary_out_rate = compute_salt_fluxes(
                c, qx, qz, g, self.physics, sc.boundaries)
            well_salt_rate = float(np.sum(sw) * g.cell_area)  # signed kg/s domain

            c_new = transport_step(c, fx, fz, sw, dt, g)
            # Numerical guard: explicit scheme with CFL-compliant dt should
            # not overshoot; clamp only negative round-off/instability dust
            # and record the correction in the ledger meta for transparency.
            neg = c_new < 0.0
            clamp_mass = 0.0
            if np.any(neg):
                clamp_mass = float(np.sum(self.ledger.porosity * (-c_new[neg]) * g.cell_area))
                c_new = np.maximum(c_new, 0.0)
            c = c_new

            self.ledger.record_step(
                dt, c, boundary_out_rate, well_salt_rate,
                meta={"wells": step_well_meta, "clamped_negative_mass_kg": clamp_mass})

            if n % max(1, opts.record_every) == 0 or n == n_steps - 1:
                wrp = extract_wedge(c, g, self.physics.c_sea,
                                    threshold_frac=opts.wedge_threshold_frac)
                wedge_history.append({
                    "step": n + 1, "t_days": (tc.start_time + (n + 1) * dt) / 86400.0,
                    "toe_x_m": wrp.toe_x_m, "status": wrp.status,
                    "max_c": wrp.max_concentration,
                })

        elapsed = _time.perf_counter() - t_wall0
        closure = self.ledger.closure()

        # Final wedge + per-well integrated produced salinity / kind.
        wedge = extract_wedge(c, g, self.physics.c_sea,
                               threshold_frac=opts.wedge_threshold_frac)
        for w in sc.wells:
            wr = self.well_results[w.id]
            if wr.total_water_m3_per_m > 0:
                wr.produced_salinity_kg_m3 = wr.total_salt_kg / wr.total_water_m3_per_m
            phases = {s["phase"] for s in wr.series}
            if "pumping" in phases and "injection" in phases:
                wr.kind = "switching"
            elif "pumping" in phases:
                wr.kind = "pumping"
            elif "injection" in phases:
                wr.kind = "injection"
            else:
                wr.kind = "idle"
            wr.data_quality = self.feed.feeds[wr.station or wr.id].report() \
                if (wr.station or wr.id) in self.feed.feeds else {}

        if opts.strict_ledger and closure["closure_rel"] > opts.ledger_tol_rel:
            raise RuntimeError(
                f"mass ledger closure failed: rel={closure['closure_rel']:.3e} "
                f"(tol={opts.ledger_tol_rel:.0e}); abs={closure['closure_abs_kg']:.3e} kg")

        result = SimulationResult(
            scenario_name=sc.name, grid_dict=g.to_dict(), c_final=c, h_final=h,
            qx_final=qx, qz_final=qz, dt_s=dt, steps=n_steps,
            duration_simulated_s=n_steps * dt, ledger=closure, wedge=wedge,
            wedge_history=wedge_history,
            wells=[self.well_results[w.id] for w in sc.wells],
            telemetry_report=self.feed.report(),
            performance={"wall_seconds": elapsed, "steps_per_second": n_steps / max(elapsed, 1e-9),
                         "max_flow_balance_residual_1_s": max_flow_res},
            flow_info={**flow_info_last, "dt_s": dt},
            initial_mass_kg=self.ledger.m0, final_mass_kg=self.ledger.m_last,
        )
        return result


def run_simulation(scenario) -> SimulationResult:
    """Convenience wrapper: parse dict scenarios and run."""
    from .schema import parse_scenario
    sc = parse_scenario(scenario) if not hasattr(scenario, "grid") else scenario
    return SaltWedgeSimulator(sc).run()
