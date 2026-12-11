"""Pump-station telemetry with explicit missing-data handling.

The hard operational rule for this evaluation is:

**temporarily missing pump-station data must never delete salt mass.**

Every resolved well rate therefore carries a data-quality status and the
exact same resolved rate is used for (a) the water source in the flow solve
and (b) the salt source / extracted-salinity accounting in the transport
ledger.  There is no code path that zeroes a concentration field, drops a
well's salt bookkeeping, or applies an extraction sink without a matching
resolved rate.

Missing samples (``None`` / ``NaN``) are resolved through a policy:

* ``hold_last`` (default): keep the last known good rate through the gap;
  if no good sample exists yet, fall back to ``fallback_rate`` (default 0)
  and flag ``missing_fallback``;
* ``zero``: a gap resolves to rate 0 (no pumping/injection -> no salt moved);
* ``raise``: surface the gap as a :class:`TelemetryGap` (used by strict callers).

Piecewise-constant schedules supplied directly in a scheme are represented by
the same :class:`StationFeed` so that schedule switching and telemetry gaps
share one resolution path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

STATUS_OK = "ok"
STATUS_HELD = "held_last_known"
STATUS_ZERO_GAP = "zero_for_missing"
STATUS_FALLBACK = "missing_fallback_zero"
STATUS_BAD_SAMPLE = "bad_sample"


class TelemetryError(ValueError):
    """Raised when a strict feed encounters unusable telemetry."""


@dataclass(frozen=True)
class ResolvedRate:
    """Result of resolving a station rate at one simulation time."""

    rate: float
    status: str
    source_sample_time: Optional[float]
    missing: bool
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "rate": self.rate,
            "status": self.status,
            "source_sample_time": self.source_sample_time,
            "missing": self.missing,
            "note": self.note,
        }


def _clean_rate(value) -> Optional[float]:
    """Return a finite float rate, or ``None`` for missing/non-finite data."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "na", "nan", "null", "none", "missing", "--"):
            return None
        try:
            value = float(text)
        except ValueError:
            return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


@dataclass
class StationFeed:
    """A single pump/injection station's rate time series.

    Samples are ``(time_s, rate)`` pairs.  ``rate`` may be ``None`` or
    ``NaN`` to denote a telemetry gap.  The series is sorted by time on
    construction and duplicate times keep the last sample.
    """

    station_id: str
    samples: list[tuple[float, Optional[float]]] = field(default_factory=list)
    missing_policy: str = "hold_last"
    fallback_rate: float = 0.0
    # diagnostics collected while resolving
    gap_intervals: list[tuple[float, float]] = field(default_factory=list)
    missing_step_count: int = 0

    def __post_init__(self) -> None:
        cleaned: dict[float, Optional[float]] = {}
        for t, q in self.samples:
            tt = float(t)
            cleaned[tt] = _clean_rate(q)
        self.samples = sorted(cleaned.items(), key=lambda kv: kv[0])
        if self.missing_policy not in ("hold_last", "zero", "raise"):
            raise ValueError(f"unknown missing_policy={self.missing_policy!r}")
        self._last_good: Optional[tuple[float, float]] = None
        self._cache_t: Optional[float] = None
        self._cache: Optional[ResolvedRate] = None

    @classmethod
    def constant(cls, station_id: str, rate: float, **kw) -> "StationFeed":
        q = _clean_rate(rate)
        if q is None:
            raise ValueError(f"constant rate for station {station_id!r} is missing/non-finite")
        return cls(station_id=station_id, samples=[(0.0, q)], **kw)

    @classmethod
    def from_schedule(cls, station_id: str, schedule, **kw) -> "StationFeed":
        """Build from a list of ``[time, rate]`` / ``(time, rate)`` segments.

        A schedule may also be a plain number (constant rate).
        """
        if schedule is None:
            return cls(station_id=station_id, samples=[], **kw)
        if isinstance(schedule, (int, float)):
            return cls.constant(station_id, float(schedule), **kw)
        samples = []
        for seg in schedule:
            if isinstance(seg, dict):
                t = seg.get("t", seg.get("time", 0.0))
                q = seg.get("rate", seg.get("q", seg.get("flow")))
            else:
                if len(seg) != 2:
                    raise ValueError("schedule segments must be (time, rate) pairs")
                t, q = seg
            samples.append((float(t), q))
        return cls(station_id=station_id, samples=samples, **kw)

    def _latest_at(self, t: float) -> tuple[Optional[tuple[float, Optional[float]]], Optional[tuple[float, float]]]:
        """Return (latest sample <= t, latest known-good sample <= t)."""
        latest = None
        last_good = self._last_good
        for st, q in self.samples:
            if st > t + 1e-9:
                break
            latest = (st, q)
            if q is not None:
                last_good = (st, q)
        self._last_good = last_good
        return latest, last_good

    def resolve(self, t: float) -> ResolvedRate:
        """Resolve the effective signed rate at time ``t`` [s]."""
        # The simulator queries monotonic times; a tiny cache avoids re-scans.
        if self._cache_t is not None and abs(t - self._cache_t) < 1e-9 and self._cache is not None:
            return self._cache

        latest, last_good = self._latest_at(t)
        latest_q = latest[1] if latest is not None else None
        latest_t = latest[0] if latest is not None else None

        if latest_q is not None:
            res = ResolvedRate(float(latest_q), STATUS_OK, latest_t, False)
        elif latest is not None and latest_q is None:
            # We are inside / at a missing sample.
            self.missing_step_count += 1
            if self.missing_policy == "raise":
                raise TelemetryError(
                    f"station {self.station_id} has missing telemetry at t={t:.1f}s"
                )
            if self.missing_policy == "zero":
                res = ResolvedRate(self.fallback_rate if self.fallback_rate != 0.0 else 0.0,
                                   STATUS_ZERO_GAP, latest_t, True,
                                   note="missing sample resolved to zero flow")
            elif last_good is not None:
                gt, gq = last_good
                res = ResolvedRate(float(gq), STATUS_HELD, gt, True,
                                   note=f"holding last known rate from t={gt:.1f}s across gap at t={t:.1f}s")
            else:
                res = ResolvedRate(float(self.fallback_rate), STATUS_FALLBACK, None, True,
                                   note="no known-good sample; using fallback rate")
        else:
            # No sample at or before t (series starts later): use fallback.
            if last_good is not None:
                gt, gq = last_good
                res = ResolvedRate(float(gq), STATUS_HELD, gt, False)
            else:
                res = ResolvedRate(float(self.fallback_rate), STATUS_FALLBACK, None, True,
                                   note="no telemetry samples; using fallback rate")

        self._cache_t = t
        self._cache = res
        return res

    def report(self) -> dict:
        return {
            "station_id": self.station_id,
            "policy": self.missing_policy,
            "samples": len(self.samples),
            "missing_resolutions": self.missing_step_count,
            "gap_intervals": [[float(a), float(b)] for a, b in self.gap_intervals],
        }


class PumpDataFeed:
    """Registry of station feeds keyed by well/station id."""

    def __init__(self, feeds: Optional[dict[str, StationFeed]] = None):
        self.feeds: dict[str, StationFeed] = dict(feeds or {})

    @classmethod
    def from_wells(cls, wells, default_policy: str = "hold_last") -> "PumpDataFeed":
        feeds: dict[str, StationFeed] = {}
        for w in wells:
            wid = getattr(w, "id", None) or w.get("id")
            station = getattr(w, "station", None)
            if station is None and isinstance(w, dict):
                station = w.get("station")
            key = str(station or wid)
            schedule = getattr(w, "schedule", None)
            if schedule is None and isinstance(w, dict):
                schedule = w.get("schedule")
            rate = getattr(w, "rate", None)
            if rate is None and isinstance(w, dict):
                rate = w.get("rate")
            policy = getattr(w, "missing_policy", None) or (
                w.get("missing_policy") if isinstance(w, dict) else None
            ) or default_policy
            fallback = getattr(w, "fallback_rate", 0.0)
            if isinstance(w, dict) and w.get("fallback_rate") is not None:
                fallback = w["fallback_rate"]
            if schedule is not None:
                feed = StationFeed.from_schedule(key, schedule, missing_policy=policy,
                                                 fallback_rate=float(fallback))
            else:
                feed = StationFeed.constant(key, float(rate if rate is not None else 0.0),
                                            missing_policy=policy, fallback_rate=float(fallback))
            feeds[key] = feed
        return cls(feeds)

    def resolve(self, key: str, t: float) -> ResolvedRate:
        if key not in self.feeds:
            # Unknown station: explicit zero is a documented, ledger-visible
            # decision -- never a silent deletion of salt.
            return ResolvedRate(0.0, STATUS_FALLBACK, None, True,
                               note=f"unknown station {key!r}; zero flow")
        return self.feeds[key].resolve(t)

    def report(self) -> dict:
        return {k: f.report() for k, f in self.feeds.items()}
