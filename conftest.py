# Pytest configuration is in pyproject.toml ([tool.pytest.ini_options]).
# This file exists so that pytest, run from the repository root in any mode,
# treats the repository root as a sys.path entry and imports the local
# `coastal_salt` package instead of an installed copy.

import os as _os

# Keep the small-stencil solver fast and deterministic on constrained CI
# containers: the default BLAS thread pool makes tiny reductions pathologically
# slow (thread synchronisation dominates a 270k-cell array).  Must run before
# NumPy is imported by any test module.
for _thread_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    _os.environ.setdefault(_thread_var, "1")
