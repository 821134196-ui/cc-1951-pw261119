"""Telemetry missing-data policies: no salt mass may vanish silently."""

from __future__ import annotations

import pytest

from coastal_salt.telemetry import (
    StationFeed, PumpDataFeed, TelemetryError,
    STATUS_OK, STATUS_HELD, STATUS_ZERO_GAP, STATUS_FALLBACK,
    _clean_rate,
)


def test_clean_rate_handles_missing_tokens():
    assert _clean_rate(None) is None
    assert _clean_rate(float("nan")) is None
    assert _clean_rate("NaN") is None
    assert _clean_rate("--") is None
    assert _clean_rate("missing") is None
    assert _clean_rate("-1.25e-5") == -1.25e-5
    assert _clean_rate(3) == 3.0


def test_constant_feed_resolves_ok():
    f = StationFeed.constant("S1", -4.0e-5)
    r = f.resolve(12345.0)
    assert r.rate == -4.0e-5 and r.status == STATUS_OK and r.missing is False


def test_hold_last_reproduces_last_known_rate_across_gap():
    dt = 20000.0
    feed = StationFeed("ST-SW", samples=[
        (0.0, -2.0e-5),
        (10 * dt, None),
        (12 * dt, None),
        (40 * dt, 2.0e-5),
    ], missing_policy="hold_last")
    r0 = feed.resolve(0.0)
    assert r0.status == STATUS_OK and r0.rate == -2.0e-5
    r_gap1 = feed.resolve(10 * dt)
    assert r_gap1.status == STATUS_HELD and r_gap1.rate == -2.0e-5
    assert r_gap1.source_sample_time == 0.0 and r_gap1.missing is True
    r_gap2 = feed.resolve(11 * dt)
    assert r_gap2.status == STATUS_HELD and r_gap2.rate == -2.0e-5
    # After the switch sample the new signed rate is live.
    r_switch = feed.resolve(40 * dt)
    assert r_switch.status == STATUS_OK and r_switch.rate == 2.0e-5
    assert feed.missing_step_count >= 2


def test_zero_policy_resolves_gap_to_zero_with_status():
    dt = 20000.0
    feed = StationFeed("S0", samples=[(0.0, -2e-5), (10 * dt, None)],
                       missing_policy="zero")
    r = feed.resolve(10 * dt)
    assert r.rate == 0.0 and r.status == STATUS_ZERO_GAP and r.missing is True


def test_raise_policy_surfaces_gap():
    feed = StationFeed("Sraise", samples=[(0.0, -1e-5), (10.0, None)],
                      missing_policy="raise")
    with pytest.raises(TelemetryError):
        feed.resolve(10.0)


def test_fallback_when_no_known_good_sample_exists():
    feed = StationFeed("Sfb", samples=[(5.0, None)],
                       missing_policy="hold_last", fallback_rate=0.001)
    r = feed.resolve(10.0)
    assert r.rate == 0.001 and r.status == STATUS_FALLBACK


def test_unknown_policy_rejected_at_construction():
    with pytest.raises(ValueError):
        StationFeed("X", samples=[(0.0, 1.0)], missing_policy="magic")


def test_pump_data_feed_from_dicts_and_unknown_station():
    feed = PumpDataFeed.from_wells([
        {"id": "W1", "station": "S1", "rate": -1e-5},
        {"id": "W2", "station": "S2", "schedule": [[0.0, 2e-5], [100.0, None]]},
    ])
    assert feed.resolve("S1", 0.0).rate == -1e-5
    assert feed.resolve("S2", 50.0).rate == 2e-5
    gap = feed.resolve("S2", 100.0)
    assert gap.missing and gap.rate == 2e-5 and gap.status == STATUS_HELD
    # Unknown station is an explicit, ledger-visible zero decision.
    unk = feed.resolve("GHOST", 1.0)
    assert unk.rate == 0.0 and unk.status == STATUS_FALLBACK
    report = feed.report()
    assert "S1" in report and report["S2"]["policy"] == "hold_last"
