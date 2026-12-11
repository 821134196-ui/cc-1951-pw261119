"""Conservative transport and the mass ledger."""

from __future__ import annotations

import numpy as np

from coastal_salt.grid import Grid
from coastal_salt.schema import Physics, BoundarySpec
from coastal_salt.transport import compute_salt_fluxes, transport_step
from coastal_salt.ledger import MassLedger


def _closed_bcs():
    return {s: BoundarySpec(flow="no_flow", transport="closed")
            for s in ("left", "right", "bottom", "top")}


def test_closed_box_transport_preserves_total_salt_to_roundoff():
    g = Grid(nz=20, nx=30, dx=10.0, dz=2.0, porosity=0.35)
    phys = Physics(kx=1e-6, kz=1e-6, d_x=2e-5, d_z=2e-6,
                   density_coupling=False, c_sea=35.0)
    bcs = _closed_bcs()
    zc = g.z_centers[:, None]
    xc = g.x_centers[None, :]
    c = 2.0 + 5.0 * np.exp(-(((xc - 300.0) / 120.0) ** 2
                             + ((zc - 20.0) / 20.0) ** 2))
    ledger = MassLedger(porosity=g.porosity, cell_volume=g.cell_area)
    ledger.initialize(c)
    qx = np.zeros((g.nz, g.nx + 1))
    qz = np.zeros((g.nz + 1, g.nx))
    dt = 2000.0
    for _ in range(40):
        fx, fz, out_rate = compute_salt_fluxes(c, qx, qz, g, phys, bcs)
        assert out_rate == 0.0          # all faces closed -> no boundary export
        c = transport_step(c, fx, fz, np.zeros_like(c), dt, g)
        ledger.record_step(dt, c, out_rate, 0.0)
    cl = ledger.closure()
    assert cl["boundary_salt_out_kg"] == 0.0
    assert cl["closure_rel"] < 1e-12
    assert abs(cl["M1_kg"] - cl["M0_kg"]) / cl["M0_kg"] < 1e-12
    assert np.isfinite(c).all() and c.min() >= 0.0


def test_ledger_signed_well_balance_formula():
    g = Grid(nz=2, nx=2, dx=2.0, dz=2.0, porosity=0.5)  # cell_area=4
    ledger = MassLedger(porosity=g.porosity, cell_volume=g.cell_area)
    c0 = np.full((2, 2), 10.0)
    ledger.initialize(c0)
    assert ledger.m0 == 0.5 * 10.0 * 4.0 * 4.0 == 80.0
    dt = 10.0
    # A pumping step removes 20 kg: well_salt_rate = -2 kg/s * 10 s.
    # Lower every cell by 2.5 kg/m^3 -> mass drops by phi*V*sum(dC) = 2*10 = 20.
    c1 = c0 - 2.5
    ledger.record_step(dt, c1, boundary_out_rate=0.0, well_salt_rate=-2.0)
    cl = ledger.closure()
    assert cl["well_salt_in_kg_signed"] == -20.0
    assert cl["M1_kg"] == 60.0
    assert cl["closure_abs_kg"] < 1e-12
    assert cl["closure_rel"] < 1e-14


def test_ledger_detects_missing_mass_change():
    ledger = MassLedger(porosity=0.3, cell_volume=20.0)
    c = np.full((3, 3), 5.0)
    ledger.initialize(c)
    # Recording a well sink without the field actually losing mass must close
    # with a large residual (the ledger is an independent check, not a rubber
    # stamp).
    ledger.record_step(1.0, c, 0.0, well_salt_rate=-100.0)
    cl = ledger.closure()
    assert cl["closure_rel"] > 1e-3
