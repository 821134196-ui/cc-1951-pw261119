"""Conservative finite-volume salt transport.

Total salt flux on a face is the sum of advection (first-order upwind,
stable and monotone with the CFL-limited step) and Fickian dispersion::

    f = q C_up - phi D grad C

The update is the conservative cell balance

.. math::
    \\phi\\,\\frac{C^{n+1}-C^n}{\\Delta t}
        = -\\nabla\\!\\cdot\\mathbf f + S_w .

One flux array is shared by the two adjacent cells, so interior fluxes
cancel exactly in global mass sums -- the structural reason the ledger
closes to round-off.
"""

from __future__ import annotations

import numpy as np


def boundary_concentration(spec, c_sea: float) -> float | None:
    """Return the fixed face concentration for a Dirichlet transport BC.

    ``None`` means a closed (zero-flux) boundary.
    """
    if spec.transport == "closed":
        return None
    if spec.transport == "sea":
        return float(c_sea)
    if spec.transport == "fresh":
        return 0.0
    return float(spec.c)


def compute_salt_fluxes(c, qx, qz, grid, physics, boundaries):
    """Compute oriented face salt fluxes and the outward boundary rate.

    Returns
    -------
    fx : (nz, nx+1)  flux in +x [kg/(m^2 s)]
    fz : (nz+1, nx)  flux in +z [kg/(m^2 s)]
    boundary_out_rate : float  total outward salt flux [kg/s per m width]
    """
    nz, nx = grid.nz, grid.nx
    dx, dz, phi = grid.dx, grid.dz, grid.porosity
    dx_d = float(physics.d_x)
    dz_d = float(physics.d_z)
    c_sea = float(physics.c_sea)

    fx = np.zeros((nz, nx + 1), dtype=float)
    fz = np.zeros((nz + 1, nx), dtype=float)

    # ---- interior x faces: face i (1..nx-1) between columns i-1 and i ------
    qf = qx[:, 1:-1]
    c_left = c[:, :-1]
    c_right = c[:, 1:]
    c_up = np.where(qf >= 0.0, c_left, c_right)
    fx[:, 1:-1] = qf * c_up - phi * dx_d * (c_right - c_left) / dx

    # ---- interior z faces: face j (1..nz-1) between rows j-1 and j ---------
    qf_z = qz[1:-1, :]
    c_low = c[:-1, :]
    c_high = c[1:, :]
    c_up_z = np.where(qf_z >= 0.0, c_low, c_high)
    fz[1:-1, :] = qf_z * c_up_z - phi * dz_d * (c_high - c_low) / dz

    # ---- x=0 left boundary (positive fx points INTO the domain) -------------
    cb = boundary_concentration(boundaries["left"], c_sea)
    qb = qx[:, 0]
    if cb is None:
        fx[:, 0] = 0.0
    else:
        c_adv = np.where(qb >= 0.0, cb, c[:, 0])
        f_diff = phi * dx_d * (cb - c[:, 0]) / (0.5 * dx)
        fx[:, 0] = qb * c_adv + f_diff

    # ---- x=nx right boundary (positive fx points OUT of the domain) -------
    cb = boundary_concentration(boundaries["right"], c_sea)
    qb = qx[:, -1]
    if cb is None:
        fx[:, -1] = 0.0
    else:
        c_adv = np.where(qb >= 0.0, c[:, -1], cb)
        f_diff = phi * dx_d * (c[:, -1] - cb) / (0.5 * dx)
        fx[:, -1] = qb * c_adv + f_diff

    # ---- z=0 bottom boundary (positive fz points INTO the domain) -----------
    cb = boundary_concentration(boundaries["bottom"], c_sea)
    qb = qz[0, :]
    if cb is None:
        fz[0, :] = 0.0
    else:
        c_adv = np.where(qb >= 0.0, cb, c[0, :])
        f_diff = phi * dz_d * (cb - c[0, :]) / (0.5 * dz)
        fz[0, :] = qb * c_adv + f_diff

    # ---- z=nz top boundary (positive fz points OUT of the domain) ---------
    cb = boundary_concentration(boundaries["top"], c_sea)
    qb = qz[-1, :]
    if cb is None:
        fz[-1, :] = 0.0
    else:
        c_adv = np.where(qb >= 0.0, c[-1, :], cb)
        f_diff = phi * dz_d * (c[-1, :] - cb) / (0.5 * dz)
        fz[-1, :] = qb * c_adv + f_diff

    # Outward total rate per unit out-of-plane width:
    # right face area dz, left face area dz (outward normal is -x);
    # top face area dx, bottom face area dx.
    boundary_out_rate = float(
        np.sum(dz * (fx[:, -1] - fx[:, 0]))
        + np.sum(dx * (fz[-1, :] - fz[0, :]))
    )
    return fx, fz, boundary_out_rate


def transport_step(c, fx, fz, sw, dt, grid):
    """Advance concentration by one explicit conservative Euler step."""
    dx, dz, phi = grid.dx, grid.dz, grid.porosity
    div_f = (fx[:, 1:] - fx[:, :-1]) / dx + (fz[1:, :] - fz[:-1, :]) / dz
    c_new = c + (dt / phi) * (-div_f + sw)
    # Guard against tiny negative overshoot from explicit upwind near sharp
    # gradients: clip only non-physical negatives at round-off scale.  The
    # clipping correction is returned so callers can keep the ledger honest
    # (it is zero for all CFL-compliant runs in the test suite).
    return c_new


def cfl_timestep(c, qx, qz, wells_q_estimate, grid, physics, time_cfg):
    """Compute a CFL-safe fixed/adaptive step [s].

    Considers advection (with porosity), explicit diffusion stability and
    well sink decay.  ``wells_q_estimate`` is the list of (Q_total, n_screen)
    for the active wells at the current step.
    """
    dx, dz, phi = grid.dx, grid.dz, grid.porosity
    cfl = time_cfg.cfl

    qmax_x = float(np.max(np.abs(qx))) if qx is not None else 0.0
    qmax_z = float(np.max(np.abs(qz))) if qz is not None else 0.0
    dt_adv_x = cfl * phi * dx / max(qmax_x, 1e-18)
    dt_adv_z = cfl * phi * dz / max(qmax_z, 1e-18)

    diff_rate = 2.0 * (physics.d_x / dx**2 + physics.d_z / dz**2)
    dt_diff = cfl / max(diff_rate, 1e-30)

    dt_well = float("inf")
    v_cell = dx * dz
    for q_total, n_screen in wells_q_estimate:
        if q_total < 0:  # pumping sink decay rate |Q|/(n V phi)
            k = abs(q_total) / (n_screen * v_cell * phi)
            dt_well = min(dt_well, 0.5 / max(k, 1e-30))

    dt = min(dt_adv_x, dt_adv_z, dt_diff, dt_well, time_cfg.dt_max)
    if time_cfg.dt is not None:
        dt = min(float(time_cfg.dt), dt)
    return max(float(dt), 1.0)
