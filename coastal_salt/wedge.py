"""Salt-wedge geometry extraction from a concentration field.

The wedge toe is the inland-most point where the bottom-aquifer
concentration crosses the reporting threshold (default 50% of seawater).
A sub-cell linear interpolation gives a continuous toe coordinate.  The
per-column interface depth (threshold crossing in the vertical) is returned
as the wedge profile.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WedgeReport:
    threshold: float
    toe_x_m: float
    toe_row: int
    toe_col: int
    toe_interpolated: bool
    wedge_length_m: float
    coast_x_m: float
    interface_z: np.ndarray          # shape (nx,), NaN where no crossing
    interface_x: np.ndarray          # cell-center x coordinates
    bottom_concentration: np.ndarray
    max_concentration: float
    saline_cells: int
    seawater_equivalent_volume_m3_per_m: float
    status: str                      # ok | no_wedge | full_intrusion

    def to_dict(self) -> dict:
        return {
            "threshold_kg_m3": self.threshold,
            "toe_x_m": float(self.toe_x_m),
            "toe_cell": [int(self.toe_row), int(self.toe_col)],
            "toe_interpolated": bool(self.toe_interpolated),
            "wedge_length_m": float(self.wedge_length_m),
            "coast_x_m": float(self.coast_x_m),
            "status": self.status,
            "max_concentration_kg_m3": float(self.max_concentration),
            "saline_cells": int(self.saline_cells),
            "seawater_equivalent_volume_m3_per_m_width":
                float(self.seawater_equivalent_volume_m3_per_m),
            "interface_z_m": [None if not np.isfinite(v) else float(v)
                              for v in self.interface_z],
            "interface_x_m": [float(v) for v in self.interface_x],
            "bottom_concentration": [float(v) for v in self.bottom_concentration],
        }


def extract_wedge(c, grid, c_sea: float, threshold_frac: float = 0.5,
                   threshold_abs: float | None = None) -> WedgeReport:
    """Extract the salt wedge toe and interface from ``C[j, i]``."""
    c = np.asarray(c, dtype=float)
    thr = float(threshold_abs) if threshold_abs is not None else float(threshold_frac) * float(c_sea)
    xc = grid.x_centers
    zc = grid.z_centers
    nx, nz = grid.nx, grid.nz

    bottom = c[0, :].copy()
    saline_mask = c >= thr
    saline_cells = int(saline_mask.sum())
    max_c = float(c.max())

    # --- toe along the bottom row, scanning from the coast (i=0) inland ------
    toe_col = 0
    toe_x = float(xc[0])
    interpolated = False
    status = "ok"

    bottom_saline = bottom >= thr
    if not bottom_saline[0]:
        # No saline water at the coastal bottom: no developed wedge.
        status = "no_wedge"
        toe_col = 0
        toe_x = float(grid.x0)
    else:
        # Right-most bottom cell still above threshold.
        rightmost = int(np.max(np.where(bottom_saline)[0]))
        if rightmost >= nx - 1:
            status = "full_intrusion"
            toe_col = nx - 1
            toe_x = float(grid.x0 + grid.length_x)
        else:
            toe_col = rightmost
            c_lo, c_hi = bottom[rightmost], bottom[rightmost + 1]
            if c_lo == c_hi:
                toe_x = float(xc[rightmost])
            else:
                frac = (thr - c_lo) / (c_hi - c_lo)
                frac = float(np.clip(frac, 0.0, 1.0))
                toe_x = float(xc[rightmost] + frac * grid.dx)
                interpolated = 0.0 < frac < 1.0

    wedge_length = max(0.0, toe_x - float(grid.x0))

    # --- per-column vertical interface (highest crossing of threshold) -------
    interface_z = np.full(nx, np.nan, dtype=float)
    for i in range(nx):
        col = c[:, i]
        above = np.where(col >= thr)[0]
        if above.size == 0:
            continue
        j_top = int(above.max())  # highest (largest z) saline cell
        if j_top >= nz - 1:
            interface_z[i] = float(zc[-1] + 0.5 * grid.dz)  # reaches top face
            continue
        c_below = col[j_top]          # >= thr at j_top
        c_above = col[j_top + 1]      # < thr (by construction of max)
        z_lo, z_hi = zc[j_top], zc[j_top + 1]
        if c_above == c_below:
            interface_z[i] = z_lo
        else:
            f = (thr - c_below) / (c_above - c_below)
            f = float(np.clip(f, 0.0, 1.0))
            interface_z[i] = z_lo + f * grid.dz

    # Seawater-equivalent volume per unit width: sum phi*C/C_sea * V.
    v_sw = float(np.sum(grid.porosity * np.clip(c, 0.0, None) / max(c_sea, 1e-30)
                        * grid.cell_area))

    return WedgeReport(
        threshold=thr, toe_x_m=toe_x, toe_row=0, toe_col=toe_col,
        toe_interpolated=interpolated, wedge_length_m=wedge_length,
        coast_x_m=float(grid.x0), interface_z=interface_z, interface_x=xc,
        bottom_concentration=bottom, max_concentration=max_c,
        saline_cells=saline_cells,
        seawater_equivalent_volume_m3_per_m=v_sw, status=status,
    )
