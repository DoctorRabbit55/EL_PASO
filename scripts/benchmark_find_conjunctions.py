# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: INP001, T201

"""Benchmark `find_conjunctions` on synthetic RBSP- and POES-like data at mission scale.

The two spacecraft are in-memory DataSets (no files), so only the conjunction search is timed:

- RBSP-like: 9 h elliptical orbit between L ~ 1.1 and 5.8 at 1 min resolution, apogee MLT precessing
  once every ~22 months.
- POES-like: 101 min polar orbit at 30 s resolution in a fixed MLT plane (09/21 MLT), L_m from
  1 up to open field lines (NaN above L = 15).

The search settings match `find_conjunctions_rbsp_poes_st_patricks_2013.py`.

Example:
    python scripts/benchmark_find_conjunctions.py --years 1 7.1
"""

import argparse
import logging
import resource
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import el_paso as ep
from el_paso.dataset import DataSet, MatchConstraint, RangeFilter, find_conjunctions

START = datetime(2012, 9, 1, tzinfo=timezone.utc)

CONSTRAINTS = [
    MatchConstraint("L_m", 0.25),
    MatchConstraint("MLT", 0.3, "circular", period=24),
]
FILTERS = [RangeFilter("L_m", min=3.0, max=7.0)]
CADENCE = timedelta(seconds=10)
MAX_TIME_LAG = timedelta(minutes=10)
MERGE_GAP = timedelta(minutes=2)


class _InMemoryStrategy(ep.saving_strategies.MonthlyRBStrategy):
    """Accepts every variable of the GFZ standard, so the synthetic arrays can be set directly."""

    def _get_output_file_entries(self) -> list:
        return list(self.data_standard.variable_infos.keys())


def _dataset(name: str, days: float, t: np.ndarray, l_m: np.ndarray, mlt: np.ndarray) -> DataSet:
    strategy = _InMemoryStrategy(
        "/nonexistent", "BENCH", name, "inst", "T89", data_standard=ep.data_standards.GFZStandard()
    )
    ds = DataSet(strategy, START - timedelta(days=1), START + timedelta(days=days + 1), verbose=False)
    ds.time = (t * ep.units.posixtime).to_value(ep.units.datenum)
    ds.Lm = np.stack([l_m, l_m], axis=1)  # two pitch-angle bins; find_conjunctions uses the last
    ds.MLT = mlt % 24
    return ds


def rbsp_like(days: float, rng: np.random.Generator) -> DataSet:
    """9 h orbit, perigee 1.1, apogee 5.8 R_E; MLT sweeps fast near perigee, slowly near apogee."""
    t = START.timestamp() + np.arange(0, days * 86400, 60.0)
    phase = 2 * np.pi * (t - t[0]) / (9 * 3600)  # 0 at perigee
    l_m = 3.45 - 2.35 * np.cos(phase) + rng.normal(0, 0.02, t.size)
    true_anomaly = phase + 1.3 * np.sin(phase)  # crude equation of the center for e ~ 0.68
    apogee_mlt = 12 - 24 * (t - t[0]) / (86400 * 365.25 * 22 / 12)
    mlt = apogee_mlt - 12 + true_anomaly * 12 / np.pi
    return _dataset("rbsp", days, t, l_m, mlt)


def poes_like(days: float, rng: np.random.Generator) -> DataSet:
    """101 min polar orbit; L_m = 1/cos^2(magnetic latitude), NaN on open field lines."""
    t = START.timestamp() + np.arange(0, days * 86400, 30.0)
    phase = 2 * np.pi * (t - t[0]) / (101 * 60)
    mlat = np.arcsin(np.sin(phase) * np.sin(np.radians(80)))
    l_m = 1 / np.cos(mlat) ** 2 + rng.normal(0, 0.02, t.size)
    l_m[l_m > 15] = np.nan
    mlt = np.where(np.cos(phase) > 0, 9.0, 21.0) + rng.normal(0, 0.3, t.size)
    return _dataset("poes", days, t, l_m, mlt)


def run(ds1: DataSet, ds2: DataSet) -> tuple[float, pd.DataFrame]:
    """Time one conjunction search."""
    t0 = time.perf_counter()
    catalog = find_conjunctions(
        ds1,
        ds2,
        CONSTRAINTS,
        filters=FILTERS,
        max_time_lag=MAX_TIME_LAG,
        cadence=CADENCE,
        merge_gap=MERGE_GAP,
    )
    return time.perf_counter() - t0, catalog


def main() -> None:
    """Time the search for one RBSP-POES pair for each requested data length."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=float, nargs="+", default=[0.25, 1.0, 7.1], help="Data lengths (RBSP: 7.1).")
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    n_lags = 2 * int(MAX_TIME_LAG / CADENCE) + 1
    print(f"One RBSP-POES pair, {CADENCE.total_seconds():.0f} s grid, {n_lags} lags")
    for years in args.years:
        days = years * 365.25
        rng = np.random.default_rng(0)
        rbsp, poes = rbsp_like(days, rng), poes_like(days, rng)
        elapsed, catalog = run(rbsp, poes)
        n_grid = int(days * 86400 / CADENCE.total_seconds())
        print(
            f"  {years:5.2f} years: {elapsed:6.1f} s ({1e3 * elapsed / days:.1f} ms/day), "
            f"{n_grid:,} grid steps, {len(catalog):,} events"
        )
    print(f"Peak memory: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:.1f} GB")


if __name__ == "__main__":
    main()
