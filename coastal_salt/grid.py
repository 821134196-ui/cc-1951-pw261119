"""Grid definitions for the coastal salt-wedge evaluation.

The solver works on a structured 2-D finite-volume grid whose concentration
array uses ``C[j, i]`` indexing:

* ``j`` is the vertical axis (``z``, bottom -> top), array axis 0, length ``nz``;
* ``i`` is the along-aquifer axis (``x``, coast -> inland), array axis 1, length ``nx``.

The canonical acceptance grid is the literal ``300 x 900`` task grid, i.e.
``C.shape == (300, 900)`` with ``nz=300`` vertical cells and ``nx=900``
coast-to-inland cells.  The transposed convention ``nx=300, ny=900`` is also
accepted for callers that think in ``(x, y)`` order.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Grid:
    """Uniform structured finite-volume grid.

    Parameters
    ----------
    nz, nx:
        Cell counts along the vertical (z) and coast->inland (x) axes.
    dz, dx:
        Cell sizes in metres.
    z0, x0:
        Coordinate of the bottom / coastal *face* in metres.
    porosity:
        Mobile (effective) porosity ``phi``, dimensionless.
    """

    nz: int
    nx: int
    dz: float = 2.0
    dx: float = 10.0
    z0: float = 0.0
    x0: float = 0.0
    porosity: float = 0.30

    def __post_init__(self) -> None:
        if self.nz < 2 or self.nx < 2:
            raise ValueError(f"grid dimensions must be >= 2, got nz={self.nz}, nx={self.nx}")
        if self.dz <= 0 or self.dx <= 0:
            raise ValueError("cell sizes dx/dz must be positive")
        if not (0.0 < self.porosity <= 1.0):
            raise ValueError("porosity must lie in (0, 1]")

    @property
    def shape(self) -> tuple[int, int]:
        """Array shape ``(nz, nx)``."""
        return (self.nz, self.nx)

    @property
    def n_cells(self) -> int:
        return self.nz * self.nx

    @property
    def x_centers(self) -> "object":
        import numpy as np

        return self.x0 + (np.arange(self.nx, dtype=float) + 0.5) * self.dx

    @property
    def z_centers(self) -> "object":
        import numpy as np

        return self.z0 + (np.arange(self.nz, dtype=float) + 0.5) * self.dz

    @property
    def x_faces(self) -> "object":
        import numpy as np

        return self.x0 + np.arange(self.nx + 1, dtype=float) * self.dx

    @property
    def z_faces(self) -> "object":
        import numpy as np

        return self.z0 + np.arange(self.nz + 1, dtype=float) * self.dz

    @property
    def length_x(self) -> float:
        return self.nx * self.dx

    @property
    def length_z(self) -> float:
        return self.nz * self.dz

    @property
    def cell_area(self) -> float:
        """Cell bulk area per unit out-of-plane width, ``dx * dz`` [m^2]."""
        return self.dx * self.dz

    def snap_x(self, x: float) -> int:
        """Nearest cell column index for an x coordinate (clamped)."""
        import numpy as np

        i = int(round((x - self.x0) / self.dx - 0.5))
        return int(np.clip(i, 0, self.nx - 1))

    def snap_z(self, z: float) -> int:
        """Nearest cell row index for a z coordinate (clamped)."""
        import numpy as np

        j = int(round((z - self.z0) / self.dz - 0.5))
        return int(np.clip(j, 0, self.nz - 1))

    @classmethod
    def task_300x900(cls, dx: float = 10.0, dz: float = 2.0, porosity: float = 0.30) -> "Grid":
        """Canonical acceptance grid: concentration array shape ``(300, 900)``."""
        return cls(nz=300, nx=900, dz=dz, dx=dx, porosity=porosity)

    @classmethod
    def from_shape(cls, shape: tuple[int, int] | list[int], **kwargs) -> "Grid":
        """Build from an array shape ``(rows=nz, cols=nx)``."""
        if len(shape) != 2:
            raise ValueError("shape must be a (nz, nx) pair")
        nz, nx = int(shape[0]), int(shape[1])
        return cls(nz=nz, nx=nx, **kwargs)

    def to_dict(self) -> dict:
        return {
            "nz": self.nz,
            "nx": self.nx,
            "shape": [self.nz, self.nx],
            "dz": self.dz,
            "dx": self.dx,
            "z0": self.z0,
            "x0": self.x0,
            "porosity": self.porosity,
            "length_x_m": self.length_x,
            "length_z_m": self.length_z,
        }


def grid_from_payload(payload: dict) -> Grid:
    """Flexible grid construction from a submitted scheme dictionary.

    Accepted forms::

        {"grid": {"nz": 300, "nx": 900, "dx": 10, "dz": 2}}
        {"grid": {"shape": [300, 900], ...}}          # (nz, nx) = array shape
        {"grid": {"ny": 300, "nx": 900, ...}}         # ny == nz (vertical rows)
        {"grid_shape": [300, 900], ...}
        {"nx": 300, "ny": 900, ...}                    # x-first convention -> C shape (900, 300)
    """
    import numpy as np  # noqa: F401  (kept import local-light; grid uses lazy imports)

    g = payload.get("grid", payload) if isinstance(payload, dict) else {}
    if not isinstance(g, dict):
        g = {}

    def pick(*keys, default=None):
        for k in keys:
            if k in g and g[k] is not None:
                return g[k]
            if k in payload and payload[k] is not None:
                return payload[k]
        return default

    shape = pick("shape", "grid_shape")
    if shape is not None:
        shape = tuple(int(v) for v in shape)
        nz, nx = shape[0], shape[1]
    else:
        # Support both (nz, nx) naming and the x-first (nx, ny) convention.
        if "nz" in g or "rows" in g or "ny" in g:
            nz = int(pick("nz", "rows", "ny", default=300))
            nx = int(pick("nx", "cols", "ncols", default=900))
        else:
            nx = int(pick("nx", default=900))
            ny = int(pick("ny", "nz", "rows", default=300))
            nz = ny

    dx = float(pick("dx", default=10.0))
    dz = float(pick("dz", default=2.0))
    x0 = float(pick("x0", default=0.0))
    z0 = float(pick("z0", default=0.0))
    porosity = float(pick("porosity", "phi", default=0.30))
    return Grid(nz=nz, nx=nx, dz=dz, dx=dx, z0=z0, x0=x0, porosity=porosity)
