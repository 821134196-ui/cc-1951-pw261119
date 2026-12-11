"""Salt-mass ledger: every mass change must be traceable to a face flux or well.

The ledger is the conservation backbone of the evaluation.  It accumulates,
from the *same* flux arrays and well source terms used by the discrete update:

* ``M0`` / ``M1``  -- total salt mass ``M = sum(phi * C * V_cell)`` [kg per m width];
* ``boundary_out`` -- integrated outward salt flux through domain faces [kg];
* ``well_salt``    -- integrated signed well salt source [kg]
                      (injection positive, pumping negative at produced C);

and checks the discrete balance

.. math::
    M_1 - M_0 = -\\text{boundary\\_out} + \\text{well\\_salt}.

Because the finite-volume update shares one flux array per interior face,
interior fluxes cancel exactly in the global sum and the closure residual is
at floating-point round-off for the tested scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MassLedger:
    porosity: float
    cell_volume: float  # dx*dz per unit width [m^2]
    m0: float = 0.0
    m_last: float = 0.0
    boundary_out: float = 0.0
    well_salt: float = 0.0
    steps: int = 0
    per_step: list[dict] = field(default_factory=list)

    def mass(self, c) -> float:
        return float(np.sum(self.porosity * np.asarray(c, dtype=float) * self.cell_volume))

    def initialize(self, c) -> None:
        self.m0 = self.mass(c)
        self.m_last = self.m0

    def record_step(self, dt, c_new, boundary_out_rate, well_salt_rate, meta=None):
        """Accumulate one step.

        ``boundary_out_rate`` and ``well_salt_rate`` are integrated rates
        [kg/s] for the whole 2-D domain (per metre out-of-plane width).
        """
        m_new = self.mass(c_new)
        b_add = float(dt) * float(boundary_out_rate)
        w_add = float(dt) * float(well_salt_rate)
        self.boundary_out += b_add
        self.well_salt += w_add
        self.steps += 1
        rec = {
            "step": self.steps,
            "dt_s": float(dt),
            "M": m_new,
            "boundary_out_rate": float(boundary_out_rate),
            "well_salt_rate": float(well_salt_rate),
            "boundary_out_delta": b_add,
            "well_salt_delta": w_add,
        }
        if meta:
            rec.update(meta)
        self.per_step.append(rec)
        self.m_last = m_new
        return rec

    def closure(self) -> dict:
        actual_delta = self.m_last - self.m0
        predicted_delta = -self.boundary_out + self.well_salt
        abs_err = abs(actual_delta - predicted_delta)
        scale = max(abs(self.m0), abs(self.m_last), abs(self.boundary_out),
                    abs(self.well_salt), 1.0e-30)
        return {
            "M0_kg": self.m0,
            "M1_kg": self.m_last,
            "delta_M_kg": actual_delta,
            "boundary_salt_out_kg": self.boundary_out,
            "well_salt_in_kg_signed": self.well_salt,
            "predicted_delta_M_kg": predicted_delta,
            "closure_abs_kg": abs_err,
            "closure_rel": abs_err / scale,
            "steps": self.steps,
        }
