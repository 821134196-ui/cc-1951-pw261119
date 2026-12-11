"""Grid indexing and tolerant schema parsing tests."""

from __future__ import annotations

import math

import pytest

from coastal_salt.examples_scheme import (
    canonical_payload, interactive_payload, density_zero_payload,
)
from coastal_salt.grid import Grid, grid_from_payload
from coastal_salt.schema import parse_scenario, SchemeValidationError


def test_canonical_task_grid_is_literal_300x900():
    g = Grid.task_300x900()
    assert g.shape == (300, 900)          # C[j, i]: nz rows z, nx cols x
    assert g.nz == 300 and g.nx == 900
    assert g.dx == 10.0 and g.dz == 2.0
    assert g.cell_area == 20.0            # dx*dz per unit out-of-plane width
    assert g.length_x == 9000.0
    assert g.length_z == 600.0
    assert g.x_centers.shape == (900,)
    assert g.z_centers.shape == (300,)


@pytest.mark.parametrize("payload,expected", [
    ({"grid": {"nz": 300, "nx": 900}}, (300, 900)),
    ({"grid": {"shape": [300, 900]}}, (300, 900)),
    ({"grid_shape": [300, 900]}, (300, 900)),
    ({"grid": {"rows": 12, "cols": 30}}, (12, 30)),
    # x-first caller convention: nx=300 (x), ny=900 (z rows) -> C shape (900,300)
    ({"grid": {"nx": 300, "ny": 900}}, (900, 300)),
    ({"nx": 50, "ny": 20}, (20, 50)),
])
def test_grid_from_payload_naming_variants(payload, expected):
    assert grid_from_payload(payload).shape == expected


def test_grid_rejects_bad_dimensions_and_porosity():
    with pytest.raises(ValueError):
        Grid(nz=1, nx=10)
    with pytest.raises(ValueError):
        Grid(nz=10, nx=10, dx=0.0)
    with pytest.raises(ValueError):
        Grid(nz=10, nx=10, porosity=0.0)
    with pytest.raises(ValueError):
        Grid(nz=10, nx=10, porosity=1.5)


def test_parse_interactive_payload_and_density_coefficient():
    sc = parse_scenario(interactive_payload())
    assert sc.grid.shape == (300, 900)
    gamma = sc.physics.density_coefficient()
    assert math.isclose(gamma, 25.0 / (1000.0 * 35.0), rel_tol=1e-12)
    assert sc.options.mg_tol == 1e-7
    assert sc.options.flow_refresh_steps == 10
    assert sc.time.max_steps == 120
    assert [w.id for w in sc.wells] == ["P-01", "I-01"]
    assert sc.boundaries["left"].flow == "head"
    assert sc.boundaries["left"].head == 595.0


def test_density_contrast_zero_disables_buoyancy():
    sc = parse_scenario(density_zero_payload())
    assert sc.physics.density_coupling is False
    assert sc.physics.rho_sea == sc.physics.rho_fresh
    assert sc.physics.density_coefficient() == 0.0
    assert sc.physics.density_contrast == 0.0


def test_canonical_payload_parses_with_full_physics():
    sc = parse_scenario(canonical_payload())
    assert sc.name == "coastal-pump-inject-300x900"
    assert sc.physics.specific_storage == 1e-5
    assert sc.initial.kind == "wedge" and sc.initial.toe_x == 3000.0


@pytest.mark.parametrize("bad", [
    {"grid": {"nz": 1, "nx": 900}},                      # Grid ValueError wrapped
    {"boundaries": {"south": {"flow": "no_flow"}}},     # unknown side
    {"boundaries": {"left": {"flow": "bogus"}}},         # bad flow BC
    {"boundaries": {"right": {"transport": "weird"}}},   # bad transport BC
    {"time": {"duration": -1}},                         # bad time
    {"time": {"cfl": 2.0}},                              # bad CFL
    {"initial": {"kind": "mystery"}},                   # bad IC kind
    {"wells": [{"id": "W", "screen_cells": 0}]},         # bad screen
    {"initial": {"kind": "array", "field": [[1, 2]]}},  # wrong field shape
])
def test_parse_rejects_invalid_schemes(bad):
    with pytest.raises(SchemeValidationError):
        parse_scenario(bad)


def test_parse_accepts_scenario_passthrough():
    sc = parse_scenario(interactive_payload())
    assert parse_scenario(sc) is sc
