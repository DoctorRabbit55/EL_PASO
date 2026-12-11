# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: INP001, T201

"""Find magnetic conjunctions between the Van Allen Probes and POES/MetOp during the March 2013 St. Patrick's Day storm.

Steps:

1. Process RBSP-A/B REPT and POES/MetOp MEPED electrons with EL-PASO, without L* (L_m only, much faster).
2. Pick the POES/MetOp satellites whose outer-belt crossings happen in the MLT sector the Van Allen
   Probes cover near apogee. POES satellites are in sun-synchronous orbits, so each one crosses the
   outer belt at two nearly fixed MLTs; only satellites in the same sector can have conjunctions.
3. Run `find_conjunctions` for every selected (RBSP, POES) pair and write the catalog to CSV.
4. Plot the orbits and conjunctions in MLT-R_Eq polar plots, one per Van Allen Probe.

Example:
    python scripts/find_conjunctions_rbsp_poes_st_patricks_2013.py --data-path /some/dir
"""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

import el_paso as ep
from el_paso.dataset import DataSet, MatchConstraint, RangeFilter, find_conjunctions
from el_paso.recipes.poes import poes_meped_strategy, process_poes_meped_electron
from el_paso.recipes.rbsp import process_rbsp_rept_electrons, rbsp_rept_electron_strategy

START = datetime(2013, 3, 16, tzinfo=timezone.utc)
END = datetime(2013, 3, 20, tzinfo=timezone.utc)
MAG_FIELD = "T89"

RBSP_SATELLITES = ("a", "b")
# POES/MetOp satellites with MEPED data in March 2013 (`el-paso list-satellites poes meped`).
POES_CANDIDATES = ("noaa15", "noaa16", "noaa18", "noaa19", "metop1", "metop2")

# A POES satellite is used if at least this fraction of its outer-belt samples lie within
# MLT_SECTOR_HALF_WIDTH of the MLT the Van Allen Probes cover near apogee.
MLT_SECTOR_HALF_WIDTH = 2.0  # hours
MIN_SECTOR_FRACTION = 0.1
OUTER_BELT_L = (3.0, 7.0)

# Conjunction definition: same drift shell (L_m) and MLT sector at (nearly) the same time.
CONSTRAINTS = [
    MatchConstraint("L_m", 0.5),
    MatchConstraint("MLT", 1.0, "circular", period=24),
]
FILTERS = [RangeFilter("L_m", min=OUTER_BELT_L[0], max=OUTER_BELT_L[1])]
# POES crosses the outer belt within minutes, so use a fine grid and allow a small time lag.
CADENCE = timedelta(seconds=10)
MAX_TIME_LAG = timedelta(minutes=5)
MERGE_GAP = timedelta(minutes=2)

# Plot: fixed categorical order per POES satellite, plus a marker shape so identity is not color alone.
POES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
POES_MARKERS = ("o", "s", "^", "D", "v", "P")
R_MAX = 8.0


def process(raw_path: Path, processed_path: Path, num_cores: int) -> None:
    """Run the EL-PASO recipes without L*."""
    for satellite in RBSP_SATELLITES:
        process_rbsp_rept_electrons(
            START,
            END,
            satellite=satellite,
            mag_field=MAG_FIELD,
            raw_data_path=raw_path / "RBSP",
            processed_data_path=processed_path,
            bin_cadence=timedelta(minutes=1),
            num_cores=num_cores,
            calculate_Lstar=False,
        )
    for satellite in POES_CANDIDATES:
        process_poes_meped_electron(
            START,
            END,
            satellite=satellite,
            mag_field=MAG_FIELD,
            raw_data_path=raw_path,
            processed_data_path=processed_path,
            bin_cadence=timedelta(seconds=30),
            num_cores=num_cores,
            calculate_Lstar=False,
        )


def load(processed_path: Path) -> tuple[dict[str, DataSet], dict[str, DataSet]]:
    """Load the processed data, skipping satellites without data in the interval."""

    def has_data(ds: DataSet) -> bool:
        return np.asarray(ds.get_by_internal_name("Epoch")).size > 1

    rbsp = {
        f"rbsp{sat}": DataSet(rbsp_rept_electron_strategy(processed_path, MAG_FIELD, sat), START, END, verbose=False)
        for sat in RBSP_SATELLITES
    }
    poes = {
        sat: DataSet(poes_meped_strategy(processed_path, MAG_FIELD, sat), START, END, verbose=False)
        for sat in POES_CANDIDATES
    }
    for name, ds in list(poes.items()):
        if not has_data(ds):
            print(f"{name}: no processed data, skipping.")
            del poes[name]
    return rbsp, poes


def circular_mean_mlt(mlt: np.ndarray) -> float:
    """Mean of MLT values on the 24 h circle, ignoring NaN."""
    angle = mlt[np.isfinite(mlt)] * np.pi / 12
    return float(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) * 12 / np.pi % 24)


def circular_delta_mlt(a: np.ndarray | float, b: float) -> np.ndarray:
    """Smallest MLT difference on the 24 h circle."""
    d = np.abs(np.asarray(a) - b) % 24
    return np.minimum(d, 24 - d)


def select_poes_by_mlt(rbsp: dict[str, DataSet], poes: dict[str, DataSet]) -> list[str]:
    """Return the POES satellites crossing the outer belt in the MLT sector of the Van Allen Probes' apogee."""
    apogee_mlt = {}
    for name, ds in rbsp.items():
        mlt = ds.get_by_internal_name("MLT")
        near_apogee = ds.get_by_internal_name("R_Eq") >= 5.0
        apogee_mlt[name] = circular_mean_mlt(mlt[near_apogee])
        print(f"{name}: apogee (R_Eq >= 5) at MLT {apogee_mlt[name]:.1f} h")

    selected = []
    print(f"\nFraction of POES outer-belt samples within ±{MLT_SECTOR_HALF_WIDTH} h of the RBSP apogee MLT:")
    for name, ds in poes.items():
        l_m = ds.get_by_internal_name("L_m")[:, -1]
        mlt = ds.get_by_internal_name("MLT")
        outer_belt = (l_m > OUTER_BELT_L[0]) & (l_m < OUTER_BELT_L[1]) & np.isfinite(mlt)
        fractions = {
            rbsp_name: float(np.mean(circular_delta_mlt(mlt[outer_belt], mlt0) <= MLT_SECTOR_HALF_WIDTH))
            for rbsp_name, mlt0 in apogee_mlt.items()
        }
        node_mlts = sorted(
            {
                round(circular_mean_mlt(mlt[outer_belt & (mlt < 12)]), 1),
                round(circular_mean_mlt(mlt[outer_belt & (mlt >= 12)]), 1),
            }
        )
        use = max(fractions.values()) >= MIN_SECTOR_FRACTION
        if use:
            selected.append(name)
        fraction_text = ", ".join(f"{k}: {v:.0%}" for k, v in fractions.items())
        print(f"  {name:7s} outer-belt MLTs ~{node_mlts} h | {fraction_text} | {'use' if use else 'skip'}")
    return selected


def posix_time(ds: DataSet) -> np.ndarray:
    """Epoch of a dataset as POSIX seconds, independent of its data standard."""
    epoch_unit = ds.saving_strategy.data_standard.variable_infos["Epoch"].unit
    return (np.asarray(ds.get_by_internal_name("Epoch"), dtype=float) * epoch_unit).to_value(ep.units.posixtime)


def r_mlt_at(ds: DataSet, times: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """R_Eq and MLT of a dataset at the sample nearest to each of `times`."""
    t = posix_time(ds)
    target = np.array([ts.timestamp() for ts in times])
    idx = np.abs(t[np.newaxis, :] - target[:, np.newaxis]).argmin(axis=1)
    return ds.get_by_internal_name("R_Eq")[idx], ds.get_by_internal_name("MLT")[idx]


def mlt_to_theta(mlt: np.ndarray) -> np.ndarray:
    """MLT to polar angle with noon at the top and dusk on the left (view from the north)."""
    return ((np.asarray(mlt) - 12) * np.pi / 12) % (2 * np.pi)


def plot_conjunctions(
    rbsp: dict[str, DataSet], poes: dict[str, DataSet], selected: list[str], catalog: pd.DataFrame, out_file: Path
) -> None:
    """One MLT-R_Eq panel per Van Allen Probe: orbits of all satellites and the conjunctions at closest approach."""
    mpl.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919"})
    fig, axes = plt.subplots(1, len(rbsp), subplot_kw={"projection": "polar"}, figsize=(6 * len(rbsp), 6.6))
    style = {name: (POES_COLORS[i], POES_MARKERS[i]) for i, name in enumerate(selected)}

    for ax, (rbsp_name, rbsp_ds) in zip(np.atleast_1d(axes), rbsp.items(), strict=True):
        ax.set_theta_zero_location("N")
        ax.set_rlim(0, R_MAX)
        ax.set_thetalim(0, 2 * np.pi)
        ax.set_xticks(mlt_to_theta(np.arange(0, 24, 6)))
        ax.set_xticklabels(["00", "06", "12", "18"])
        ax.set_rticks([2, 4, 6, 8])
        ax.set_rlabel_position(135)
        ax.grid(color="#d9d9d9", linewidth=0.6)
        ax.fill_between(np.linspace(0, 2 * np.pi, 100), 0, 1, color="#666666", zorder=5)  # Earth

        # mapped footprints of the POES orbits, faint, and the RBSP orbit as a thin line
        for name in selected:
            r_eq, mlt = poes[name].get_by_internal_name("R_Eq"), poes[name].get_by_internal_name("MLT")
            inside = r_eq <= R_MAX
            ax.scatter(mlt_to_theta(mlt[inside]), r_eq[inside], s=1, color=style[name][0], alpha=0.12, linewidths=0)
        ax.plot(
            mlt_to_theta(rbsp_ds.get_by_internal_name("MLT")),
            rbsp_ds.get_by_internal_name("R_Eq"),
            color="#191919",
            linewidth=0.6,
            alpha=0.5,
        )

        # conjunctions: RBSP at closest approach (filled), POES at the same moment plus lag (hollow)
        events = catalog[catalog["satellite_1"] == rbsp_name]
        for name in selected:
            ev = events[events["satellite_2"] == name]
            if ev.empty:
                continue
            color, marker = style[name]
            r1, m1 = r_mlt_at(rbsp_ds, ev["time_closest"])
            r2, m2 = r_mlt_at(poes[name], ev["time_closest"] + ev["lag_closest"])
            for a, b, c, d in zip(mlt_to_theta(m1), mlt_to_theta(m2), r1, r2, strict=True):
                ax.plot([a, b], [c, d], color=color, linewidth=1, zorder=6)
            ax.scatter(
                mlt_to_theta(m2),
                r2,
                s=40,
                marker=marker,
                facecolors="white",
                edgecolors=color,
                linewidths=1.5,
                zorder=7,
            )
            ax.scatter(
                mlt_to_theta(m1), r1, s=50, marker=marker, color=color, edgecolors="white", linewidths=1, zorder=8
            )

        ax.set_title(f"{rbsp_name.upper()}: {len(events)} conjunctions", color="#191919", pad=14)

    handles = [
        Line2D([], [], color=style[n][0], marker=style[n][1], linestyle="", markersize=8, label=n.upper())
        for n in selected
    ]
    handles += [
        Line2D([], [], color="#191919", linewidth=0.8, label="RBSP orbit"),
        Line2D([], [], color="#666666", marker="o", linestyle="", markersize=8, label="RBSP at closest approach"),
        Line2D(
            [],
            [],
            color="#666666",
            marker="o",
            markerfacecolor="white",
            linestyle="",
            markersize=8,
            label="POES at closest approach",
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(
        f"RBSP-POES conjunctions {START:%Y-%m-%d} to {END:%Y-%m-%d} "
        f"(|ΔL_m| ≤ 0.5, |ΔMLT| ≤ 1 h; radius: R_Eq [R_E], angle: MLT, noon up)",
        color="#191919",
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.92))
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    print(f"Plot written to {out_file}")


def main() -> None:
    """Process the data, select the POES satellites and write the conjunction catalog."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-path", type=Path, required=True, help="Directory for raw and processed data.")
    parser.add_argument("--num-cores", type=int, default=16)
    parser.add_argument("--skip-processing", action="store_true", help="Use already processed data.")
    args = parser.parse_args()

    raw_path = args.data_path / "raw"
    processed_path = args.data_path / "processed"

    if not args.skip_processing:
        process(raw_path, processed_path, args.num_cores)

    rbsp, poes = load(processed_path)
    selected = select_poes_by_mlt(rbsp, poes)

    catalogs = []
    for rbsp_name, rbsp_ds in rbsp.items():
        for poes_name in selected:
            catalog = find_conjunctions(
                rbsp_ds,
                poes[poes_name],
                CONSTRAINTS,
                filters=FILTERS,
                max_time_lag=MAX_TIME_LAG,
                cadence=CADENCE,
                merge_gap=MERGE_GAP,
            )
            print(f"{rbsp_name} - {poes_name}: {len(catalog)} conjunctions")
            catalogs.append(catalog)

    catalog = pd.concat(catalogs, ignore_index=True).sort_values("start", ignore_index=True)
    out_file = args.data_path / "conjunctions_rbsp_poes_2013-03-16_2013-03-20.csv"
    catalog.to_csv(out_file, index=False)

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(
            catalog[
                [
                    "satellite_1",
                    "satellite_2",
                    "start",
                    "duration",
                    "lag_closest",
                    "delta_L_m_closest",
                    "delta_MLT_closest",
                ]
            ].to_string()
        )
    print(f"\n{len(catalog)} conjunctions written to {out_file}")

    plot_conjunctions(rbsp, poes, selected, catalog, args.data_path / "conjunctions_rbsp_poes_mlt_r.png")


if __name__ == "__main__":
    main()
