"""Salt-wedge toe / interface extraction."""

from __future__ import annotations

import numpy as np

from coastal_salt.grid import Grid
from coastal_salt.wedge import extract_wedge
from coastal_salt.examples_scheme import interactive_payload
from coastal_salt.schema import parse_scenario
from coastal_salt.model import build_initial_concentration


def _grid_100():
    return Grid(nz=20, nx=100, dx=10.0, dz=2.0, porosity=0.3)


def test_toe_subcell_interpolation():
    g = _grid_100()
    c = np.zeros((g.nz, g.nx))
    # Vertical saline structure above the bottom row (set before the bottom
    # row so the explicit bottom concentrations are not overwritten).
    c[1:8, :42] = 18.0
    bottom = c[0, :]
    bottom[:41] = 35.0          # columns 0..40 fully saline at the bottom
    bottom[41] = 20.0           # rightmost cell >= thr=17.5
    bottom[42] = 10.0           # first cell below threshold
    bottom[43:] = 0.0
    rep = extract_wedge(c, g, c_sea=35.0, threshold_frac=0.5)
    # frac = (17.5 - 20)/(10 - 20) = 0.25; xc[41] = 415 m; toe = 415 + 2.5 = 417.5
    assert rep.status == "ok"
    assert rep.toe_interpolated is True
    assert np.isclose(rep.toe_x_m, 417.5, atol=1e-9)
    assert np.isclose(rep.wedge_length_m, 417.5)
    assert rep.toe_col == 41
    assert rep.threshold == 17.5
    assert rep.interface_z.shape == (100,)
    assert np.isfinite(rep.interface_z[:42]).all()


def test_no_wedge_when_bottom_is_fresh():
    g = _grid_100()
    c = np.full((g.nz, g.nx), 0.5)
    rep = extract_wedge(c, g, c_sea=35.0)
    assert rep.status == "no_wedge"
    assert rep.toe_x_m == g.x0
    assert rep.saline_cells == 0


def test_full_intrusion_when_salt_reaches_inland_edge():
    g = _grid_100()
    c = np.full((g.nz, g.nx), 35.0)
    rep = extract_wedge(c, g, c_sea=35.0)
    assert rep.status == "full_intrusion"
    assert rep.toe_x_m == g.length_x
    assert rep.toe_col == g.nx - 1
    assert rep.saline_cells == g.nz * g.nx


def test_canonical_initial_wedge_toe_near_configured_3000m():
    sc = parse_scenario(interactive_payload())
    g = sc.grid
    c0 = build_initial_concentration(sc, g)
    assert c0.shape == (300, 900)
    rep = extract_wedge(c0, g, sc.physics.c_sea,
                        threshold_frac=sc.options.wedge_threshold_frac)
    assert rep.status == "ok"
    # tanh interface + inland decay places the 50% crossing within a cell or
    # two of the configured toe_x = 3000 m.
    assert 2850.0 < rep.toe_x_m < 3150.0
    # Coastal columns have a deep interface; inland columns are NaN.
    assert np.isfinite(rep.interface_z[0])
    assert np.isnan(rep.interface_z[-1])
    assert rep.max_concentration <= sc.physics.c_sea + 1e-9
    # Seawater-equivalent volume is positive and bounded by the domain capacity.
    assert 0.0 < rep.seawater_equivalent_volume_m3_per_m < g.length_x * g.length_z
