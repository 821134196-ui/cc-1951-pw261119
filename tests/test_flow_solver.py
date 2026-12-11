"""Flow operator and solver tests: symmetry, MG-vs-CG agreement, backend
selection by grid size, and half-cell Dirichlet boundary fluxes."""

from __future__ import annotations

import numpy as np

from coastal_salt.grid import Grid
from coastal_salt.schema import Physics, parse_scenario
from coastal_salt.examples_scheme import sign_switch_payload
from coastal_salt.model import SaltWedgeSimulator, build_initial_concentration
from coastal_salt.flow import (
    FlowSolver, FlowBC, line_mg_solve, numpy_cg_solve,
    _build_hierarchy, _dense_operator,
)


def _closed_bc():
    return FlowBC(left="no_flow", right="no_flow", bottom="no_flow", top="no_flow")


def _make_solver(nz, nx, dt=20000.0, **phys_kw):
    grid = Grid(nz=nz, nx=nx, dx=10.0, dz=2.0, porosity=0.35)
    phys = Physics(kx=1e-5, kz=1e-5, density_coupling=False, **phys_kw)
    return FlowSolver(grid, phys, _closed_bc(), dt=dt), grid, phys


def test_stencil_operator_is_symmetric_positive_diagonal():
    solver, grid, _ = _make_solver(6, 8)
    a = _dense_operator(solver.op)
    assert a.shape == (48, 48)
    assert np.allclose(a, a.T, atol=1e-12)
    assert np.all(np.diag(a) > 0.0)
    # Negative off-diagonal neighbour coefficients.
    assert solver.op["cw"][:, 1:].max() <= 0.0
    assert solver.op["cs"][1:, :].max() <= 0.0


def test_line_mg_agrees_with_jacobi_pcg_on_anisotropic_grid():
    solver, grid, _ = _make_solver(24, 48)
    rng = np.random.default_rng(7)
    rhs = rng.normal(0.0, 1.0, grid.shape) * 1e-6
    rhs[10, 20] += -3.0e-7  # localized pumping-like source

    h_cg, info_cg = numpy_cg_solve(solver.op, rhs, tol=1e-12, maxiter=5000)
    assert info_cg["rel_residual"] < 1e-9

    levels = _build_hierarchy(solver.op)
    coarse_a = _dense_operator(levels[-1])
    h_mg, info_mg = line_mg_solve(
        solver.op, rhs, h0=None, tol=1e-9, max_cycles=120,
        npre=2, npost=2, levels=levels, coarse_a=coarse_a, return_info=True)
    assert info_mg["rel_residual"] < 1e-8
    rel_diff = np.linalg.norm(h_mg - h_cg) / max(np.linalg.norm(h_cg), 1e-30)
    assert rel_diff < 1e-5


def test_small_production_call_uses_jacobi_pcg_and_returns_flux_shapes():
    sc = parse_scenario(sign_switch_payload())
    sim = SaltWedgeSimulator(sc)
    g = sim.grid
    c0 = build_initial_concentration(sc, g)
    solver = FlowSolver(g, sc.physics, sim._flow_bc(), dt=sc.time.dt)
    qsrc = np.zeros(g.shape)
    for geom in sim.geoms:
        rr = sim.feed.resolve(geom.key, sc.time.start_time)
        q_cell = float(rr.rate) / (geom.rows.size * g.cell_area)
        qsrc[geom.rows, geom.iw] += q_cell

    h, qx, qz, info = solver.solve(
        c0, qsrc, h_prev=None, tol=1e-9, max_cycles=20, warm_cycles=8)
    assert info["backend"] == "numpy_jacobi_pcg"
    assert info["accepted"] is True
    assert np.isfinite(h).all()
    assert qx.shape == (g.nz, g.nx + 1)
    assert qz.shape == (g.nz + 1, g.nx)
    assert info["rel_residual_final"] < 1e-7


def test_grid_above_threshold_uses_line_mg_backend():
    # 120*200 = 24000 cells > _PCG_SMALL_GRID_LIMIT (20000).
    solver, grid, _ = _make_solver(120, 200, dt=100000.0)
    qsrc = np.zeros(grid.shape)
    qsrc[60, 100] = -1.0e-7
    h, qx, qz, info = solver.solve(
        np.zeros(grid.shape), qsrc, h_prev=None,
        tol=1e-7, max_cycles=8, warm_cycles=2)
    assert info["backend"] == "line_zx_mg"
    assert info["accepted"] is True
    assert info["rel_residual_final"] < 1e-6
    assert np.isfinite(h).all() and np.isfinite(qx).all() and np.isfinite(qz).all()


def test_half_cell_head_bc_gives_correct_face_flux():
    grid = Grid(nz=10, nx=10, dx=10.0, dz=2.0)
    phys = Physics(kx=1e-5, kz=1e-5, density_coupling=False)
    bc = FlowBC(left="head", h_left=500.0,
                right="no_flow", bottom="no_flow", top="no_flow")
    solver = FlowSolver(grid, phys, bc, dt=1e9)
    eps_face = np.zeros((grid.nz - 1, grid.nx))
    h0 = np.zeros(grid.shape)
    _, qx, qz, _ = solver.solve(
        np.zeros(grid.shape), np.zeros(grid.shape), h_prev=None,
        tol=1e-10, max_cycles=20)
    # With h ~ 0 the left half-cell Dirichlet face injects
    # qx[:,0] = 2*Kx/dx*(h_left - h[:,0]) = 1e-3 m/s.
    # (The solve with storage ~0 and a 500 m head boundary yields h close to
    # 500 across the domain at steady state; instead check the reconstruct
    # formula directly on a zero head field.)
    qx_direct, _ = solver.face_velocities(h0, eps_face)
    assert np.allclose(qx_direct[:, 0], 2.0 * 1e-5 / 10.0 * 500.0)
    assert np.all(qx_direct[:, -1] == 0.0)   # right no-flow
    assert np.all(qz[0, :] == 0.0) and np.all(qz[-1, :] == 0.0)


def test_warm_start_refines_from_previous_head():
    solver, grid, _ = _make_solver(32, 48)
    rng = np.random.default_rng(11)
    rhs = rng.normal(0, 1, grid.shape) * 1e-7
    levels = _build_hierarchy(solver.op)
    coarse_a = _dense_operator(levels[-1])
    h1, i1 = line_mg_solve(solver.op, rhs, h0=None, tol=1e-7, max_cycles=100,
                            levels=levels, coarse_a=coarse_a, return_info=True)
    h2, i2 = line_mg_solve(solver.op, rhs, h0=h1, tol=1e-11, max_cycles=100,
                          levels=levels, coarse_a=coarse_a, return_info=True)
    assert i1["rel_residual"] < 1e-6
    assert i2["rel_residual"] < 1e-9
    # Refining an already-good warm guess moves the field only slightly.
    move = np.linalg.norm(h2 - h1) / max(np.linalg.norm(h2), 1e-30)
    assert move < 1e-3
    assert np.isfinite(h2).all()
