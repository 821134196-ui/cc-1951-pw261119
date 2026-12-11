"""CLI end-to-end tests: ``run`` writes report + .npy fields; ``--version``."""

from __future__ import annotations

import json

import numpy as np
import pytest

from coastal_salt import cli
from coastal_salt.examples_scheme import closed_conservation_payload


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "coastal-salt" in out and "1.0.0" in out


def test_cli_run_writes_report_and_fields(tmp_path):
    payload = closed_conservation_payload(nz=12, nx=18, steps=12, dt=20000.0)
    scheme = tmp_path / "scheme.json"
    scheme.write_text(json.dumps(payload), encoding="utf-8")
    out_dir = tmp_path / "evaluation_output"

    rc = cli.main(["run", str(scheme), "--out", str(out_dir)])
    assert rc == 0

    report_path = out_dir / "evaluation_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["scheme"] == "check-closed"
    assert report["mass_balance"]["closure_rel"] < 1e-8

    c = np.load(out_dir / "concentration.npy")
    h = np.load(out_dir / "head.npy")
    zif = np.load(out_dir / "wedge_interface_z.npy")
    assert c.shape == (12, 18) and np.isfinite(c).all()
    assert h.shape == (12, 18)
    assert zif.shape == (18,)


def test_cli_demo_interactive_short_smoke(tmp_path, monkeypatch, capsys):
    # A one-day interactive-profile demo on the real 300x900 grid must finish
    # and print a closure line; kept as a normal (non-slow) smoke because the
    # auto step count is tiny.
    rc = cli.main(["demo", "--profile", "interactive", "--days", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "grid [300, 900] cells" in out
    assert "mass ledger closure rel=" in out
