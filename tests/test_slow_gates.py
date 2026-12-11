"""Heavyweight acceptance gates on the literal 300x900 grid.

These are marked ``slow`` because the memory gate spawns the real engine in a
subprocess (~12-20 s).  They are still part of the default ``pytest`` run;
deselect with ``pytest -m "not slow"`` for a fast unit suite.
"""

from __future__ import annotations

import pytest

from coastal_salt.benchmark import measure_peak_memory


pytestmark = pytest.mark.slow


def test_300x900_memory_probe_under_520_mib():
    mem = measure_peak_memory(timeout=300.0)
    assert mem.get("status", "ok") == "ok", mem
    assert mem["grid_shape"] == [300, 900]
    assert mem["pass"] is True
    assert mem["peak_rss_mib"] <= 520.0
    # Wide safety margin over the cap is the design target (~100 MiB observed).
    assert mem["peak_rss_mib"] < 200.0
    assert mem["closure_rel"] < 1e-8
    assert mem["toe_x_m"] > 0.0
