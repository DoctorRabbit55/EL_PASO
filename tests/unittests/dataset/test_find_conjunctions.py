# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import el_paso as ep
import numpy as np
import pandas as pd
import pytest
from el_paso.dataset import DataSet, MatchConstraint, RangeFilter, find_conjunctions

if TYPE_CHECKING:
    from pathlib import Path

    from el_paso.typing import DataStandard, InternalName, MagneticFieldLiteral

START = datetime(2013, 3, 17, tzinfo=timezone.utc)
STEP = timedelta(minutes=5)

L_STAR = MatchConstraint("L_star", 0.5)


class _AllVariablesStrategy(ep.saving_strategies.MonthlyRBStrategy):
    """Monthly strategy that accepts every variable of its data standard, so tests can set any of them."""

    def _get_output_file_entries(self) -> list:
        return list(self.data_standard.variable_infos.keys())


def _make_dataset(
    tmp_path: Path,
    variables: dict[InternalName, np.ndarray],
    *,
    n: int | None = None,
    offset: timedelta = timedelta(0),
    step: timedelta = STEP,
    satellite: str = "a",
    mag_field: MagneticFieldLiteral = "T89",
    standard: type[DataStandard] = ep.data_standards.GFZStandard,
) -> DataSet:
    """Build an in-memory DataSet (no files) holding `variables` on a regular time axis."""
    n = n if n is not None else len(next(iter(variables.values())))
    strategy = _AllVariablesStrategy(
        tmp_path / satellite, "TEST", satellite, "inst", mag_field, data_standard=standard()
    )
    ds = DataSet(strategy, START - timedelta(days=1), START + timedelta(days=2), verbose=False)

    posix = np.array([(START + offset + i * step).timestamp() for i in range(n)])
    epoch_unit = strategy.data_standard.variable_infos["Epoch"].unit
    setattr(ds, strategy.data_standard.get_standard_name("Epoch"), (posix * ep.units.posixtime).to_value(epoch_unit))
    for name, values in variables.items():
        setattr(ds, strategy.data_standard.get_standard_name(name), np.asarray(values, dtype=float))
    return ds


def _times(n: int) -> pd.DatetimeIndex:
    return pd.date_range(START, periods=n, freq=STEP)


@pytest.mark.standard
@pytest.mark.parametrize("standard", [ep.data_standards.GFZStandard, ep.data_standards.PRBEMStandard])
def test_identical_trajectories_give_one_event_spanning_everything(
    tmp_path: Path, standard: type[DataStandard]
) -> None:
    n = 50
    variables = {"L_star": np.linspace(3, 6, n), "MLT": np.linspace(0, 10, n)}
    ds1 = _make_dataset(tmp_path, variables, satellite="a", standard=standard)
    ds2 = _make_dataset(tmp_path, variables, satellite="b", standard=standard)

    catalog = find_conjunctions(ds1, ds2, [L_STAR, MatchConstraint("MLT", 1.0, "circular", period=24)])

    assert len(catalog) == 1
    event = catalog.iloc[0]
    assert event["start"] == _times(n)[0]
    assert event["end"] == _times(n)[-1]
    assert event["duration"] == (n - 1) * STEP
    assert event["satellite_1"] == "a"
    assert event["satellite_2"] == "b"
    assert event["mag_field"] == "T89"
    assert event["norm_distance_closest"] == pytest.approx(0)
    assert event["lag_closest"] == timedelta(0)
    assert event["delta_L_star_min"] == pytest.approx(0)


@pytest.mark.standard
def test_circular_mlt_difference_wraps_at_midnight(tmp_path: Path) -> None:
    n = 10
    ds1 = _make_dataset(tmp_path, {"MLT_Eq": np.full(n, 23.8)}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"MLT_Eq": np.full(n, 0.1)}, satellite="b")

    catalog = find_conjunctions(ds1, ds2, [MatchConstraint("MLT_Eq", 0.5, "circular", period=24)])

    assert len(catalog) == 1
    assert catalog.iloc[0]["delta_MLT_Eq_closest"] == pytest.approx(0.3)
    assert catalog.iloc[0]["norm_distance_closest"] == pytest.approx(0.6)


@pytest.mark.standard
def test_circular_variables_are_interpolated_across_midnight(tmp_path: Path) -> None:
    """MLT 23.9 -> 0.1 between two samples is 0.0 halfway, not 12 as linear interpolation would give."""
    ds1 = _make_dataset(tmp_path, {"MLT_Eq": np.array([23.9, 0.1, 0.3])}, step=2 * STEP, satellite="a")
    ds2 = _make_dataset(tmp_path, {"MLT_Eq": np.array([23.8, 0.0, 0.2, 0.2, 0.3])}, satellite="b")

    catalog = find_conjunctions(ds1, ds2, [MatchConstraint("MLT_Eq", 0.15, "circular", period=24)])

    assert len(catalog) == 1
    assert catalog.iloc[0]["start"] == _times(1)[0]
    assert catalog.iloc[0]["end"] == _times(5)[-1]


@pytest.mark.standard
def test_event_boundaries_follow_the_matching_steps(tmp_path: Path) -> None:
    n = 40
    l_star_1 = np.full(n, 4.0)
    l_star_2 = np.full(n, 5.0)
    l_star_2[10:20] = 4.3
    l_star_2[30:33] = 4.1
    ds1 = _make_dataset(tmp_path, {"L_star": l_star_1}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_star": l_star_2}, satellite="b")

    catalog = find_conjunctions(ds1, ds2, [L_STAR])

    times = _times(n)
    assert list(catalog["start"]) == [times[10], times[30]]
    assert list(catalog["end"]) == [times[19], times[32]]
    assert catalog.iloc[1]["delta_L_star_closest"] == pytest.approx(0.1)
    assert catalog.iloc[1]["time_closest"] == times[30]


@pytest.mark.standard
def test_time_lag_is_found_only_within_max_time_lag(tmp_path: Path) -> None:
    """Trajectory 2 repeats trajectory 1 20 minutes later."""
    n = 60
    ramp = 3 + 0.25 * np.arange(n)  # 1.0 per 20 minutes, far above the tolerance
    ds1 = _make_dataset(tmp_path, {"L_star": ramp}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_star": ramp}, offset=timedelta(minutes=20), satellite="b")
    constraint = MatchConstraint("L_star", 0.1)

    assert find_conjunctions(ds1, ds2, [constraint]).empty
    assert find_conjunctions(ds1, ds2, [constraint], max_time_lag=timedelta(minutes=15)).empty

    catalog = find_conjunctions(ds1, ds2, [constraint], max_time_lag=timedelta(minutes=30))

    assert len(catalog) == 1
    event = catalog.iloc[0]
    assert event["lag_closest"] == timedelta(minutes=20)
    assert event["lag_min"] == timedelta(minutes=20)
    assert event["lag_max"] == timedelta(minutes=20)
    assert event["start"] == _times(n)[0]
    assert event["end"] == _times(n)[-1]


@pytest.mark.standard
def test_nan_values_never_match(tmp_path: Path) -> None:
    n = 30
    l_star = np.full(n, 4.0)
    l_star_nan = l_star.copy()
    l_star_nan[10:15] = np.nan
    ds1 = _make_dataset(tmp_path, {"L_star": l_star_nan}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_star": l_star}, satellite="b")

    catalog = find_conjunctions(ds1, ds2, [L_STAR])

    times = _times(n)
    assert list(catalog["end"]) == [times[9], times[n - 1]]
    assert list(catalog["start"]) == [times[0], times[15]]


@pytest.mark.standard
def test_data_gaps_longer_than_max_interp_gap_never_match(tmp_path: Path) -> None:
    ds1 = _make_dataset(tmp_path, {"L_star": np.full(3, 4.0)}, step=timedelta(hours=1), satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_star": np.full(25, 4.0)}, satellite="b")

    catalog = find_conjunctions(ds1, ds2, [L_STAR])

    # only the three ds1 samples themselves, the hour-long gaps between them are not bridged
    assert len(catalog) == 3
    assert (catalog["duration"] == timedelta(0)).all()

    bridged = find_conjunctions(ds1, ds2, [L_STAR], max_interp_gap=timedelta(hours=1))
    assert len(bridged) == 1


@pytest.mark.standard
def test_range_filters_apply_to_the_chosen_spacecraft(tmp_path: Path) -> None:
    n = 20
    kp_1 = np.full(n, 2.0)
    kp_1[5:10] = 5.0
    kp_2 = np.full(n, 6.0)
    ds1 = _make_dataset(tmp_path, {"L_star": np.full(n, 4.0), "Kp": kp_1}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_star": np.full(n, 4.0), "Kp": kp_2}, satellite="b")
    times = _times(n)

    only_ds1 = find_conjunctions(ds1, ds2, [L_STAR], filters=[RangeFilter("Kp", max=3, applies_to="ds1")])
    assert list(only_ds1["start"]) == [times[0], times[10]]

    both = find_conjunctions(ds1, ds2, [L_STAR], filters=[RangeFilter("Kp", max=3)])
    assert both.empty

    l_star_cut = find_conjunctions(ds1, ds2, [L_STAR], filters=[RangeFilter("L_star", min=4.5)])
    assert l_star_cut.empty


@pytest.mark.standard
def test_euclidean_distance_on_stored_xgsm_eq(tmp_path: Path) -> None:
    n = 10
    x_1 = np.tile([5.0, 0.0, 0.0], (n, 1))
    x_2 = np.tile([5.0, 0.3, 0.4], (n, 1))  # 0.5 R_E apart
    ds1 = _make_dataset(tmp_path, {"xGSM_Eq": x_1}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"xGSM_Eq": x_2}, satellite="b")

    assert find_conjunctions(ds1, ds2, [MatchConstraint("xGSM_Eq", 0.4, "euclidean")]).empty
    catalog = find_conjunctions(ds1, ds2, [MatchConstraint("xGSM_Eq", 0.6, "euclidean")])
    assert catalog.iloc[0]["delta_xGSM_Eq_closest"] == pytest.approx(0.5)


@pytest.mark.standard
def test_xgsm_eq_falls_back_to_r_eq_and_mlt(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    n = 10
    # Noon at R = 5 is (5, 0, 0); dawn (6 MLT) at R = 5 is (0, -5, 0): 5 * sqrt(2) apart.
    ds_noon = _make_dataset(tmp_path, {"xGSM_Eq": np.tile([5.0, 0.0, 0.0], (n, 1))}, satellite="a")
    ds_eq_mlt = _make_dataset(tmp_path, {"R_Eq": np.full(n, 5.0), "MLT_Eq": np.full(n, 6.0)}, satellite="b")
    ds_local_mlt = _make_dataset(tmp_path, {"R_Eq": np.full(n, 5.0), "MLT": np.full(n, 12.0)}, satellite="c")
    constraint = MatchConstraint("xGSM_Eq", 0.1, "euclidean")

    with caplog.at_level(logging.WARNING):
        dawn = find_conjunctions(ds_noon, ds_eq_mlt, [MatchConstraint("xGSM_Eq", 10.0, "euclidean")])
    assert dawn.iloc[0]["delta_xGSM_Eq_closest"] == pytest.approx(5 * np.sqrt(2))
    assert "deriving it from R_Eq and MLT_Eq" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        noon = find_conjunctions(ds_noon, ds_local_mlt, [constraint])
    assert noon.iloc[0]["delta_xGSM_Eq_closest"] == pytest.approx(0)
    assert "Local MLT is used" in caplog.text


@pytest.mark.standard
def test_pitch_angle_resolved_l_star_uses_last_bin(tmp_path: Path) -> None:
    n = 10
    l_star_1 = np.tile([7.0, 6.0, 4.0], (n, 1))
    l_star_2 = np.tile([3.0, 5.0, 4.2], (n, 1))
    ds1 = _make_dataset(tmp_path, {"L_star": l_star_1}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_star": l_star_2}, satellite="b")

    catalog = find_conjunctions(ds1, ds2, [L_STAR])

    assert catalog.iloc[0]["delta_L_star_closest"] == pytest.approx(0.2)


@pytest.mark.standard
def test_other_two_dimensional_variables_are_rejected(tmp_path: Path) -> None:
    n = 10
    ds1 = _make_dataset(tmp_path, {"Alpha_Eq": np.ones((n, 3))}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"Alpha_Eq": np.ones((n, 3))}, satellite="b")

    with pytest.raises(ValueError, match="Alpha_Eq has shape"):
        find_conjunctions(ds1, ds2, [MatchConstraint("Alpha_Eq", 0.1)])


@pytest.mark.standard
def test_missing_variable_raises(tmp_path: Path) -> None:
    ds1 = _make_dataset(tmp_path, {"L_star": np.full(10, 4.0)}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_m": np.full(10, 4.0)}, satellite="b")

    with pytest.raises(ValueError, match="L_star is not available"):
        find_conjunctions(ds1, ds2, [L_STAR])


@pytest.mark.standard
def test_merge_gap_and_min_duration(tmp_path: Path) -> None:
    n = 40
    l_star_2 = np.full(n, 9.0)
    l_star_2[0:5] = 4.0  # 20 min
    l_star_2[7:15] = 4.0  # 35 min, 2 steps (10 min) after the first
    l_star_2[30] = 4.0  # single step
    ds1 = _make_dataset(tmp_path, {"L_star": np.full(n, 4.0)}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_star": l_star_2}, satellite="b")
    times = _times(n)

    assert len(find_conjunctions(ds1, ds2, [L_STAR])) == 3
    assert len(find_conjunctions(ds1, ds2, [L_STAR], merge_gap=timedelta(minutes=5))) == 3

    merged = find_conjunctions(ds1, ds2, [L_STAR], merge_gap=timedelta(minutes=10))
    assert list(merged["start"]) == [times[0], times[30]]
    assert merged.iloc[0]["end"] == times[14]

    long_only = find_conjunctions(ds1, ds2, [L_STAR], min_duration=timedelta(minutes=30))
    assert list(long_only["start"]) == [times[7]]


@pytest.mark.standard
def test_different_magnetic_field_models(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    ds1 = _make_dataset(tmp_path, {"L_star": np.full(10, 4.0)}, satellite="a", mag_field="T89")
    ds2 = _make_dataset(tmp_path, {"L_star": np.full(10, 4.0)}, satellite="b", mag_field="T96")

    with pytest.raises(ValueError, match="different magnetic field models"):
        find_conjunctions(ds1, ds2, [L_STAR])

    with caplog.at_level(logging.WARNING):
        catalog = find_conjunctions(ds1, ds2, [L_STAR], require_same_mag_field=False)
    assert "different magnetic field models" in caplog.text
    assert catalog.iloc[0]["mag_field"] == "T89/T96"


@pytest.mark.standard
def test_no_time_overlap_returns_empty_catalog_with_columns(tmp_path: Path) -> None:
    ds1 = _make_dataset(tmp_path, {"L_star": np.full(10, 4.0)}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_star": np.full(10, 4.0)}, offset=timedelta(days=1), satellite="b")

    catalog = find_conjunctions(ds1, ds2, [L_STAR])

    assert catalog.empty
    assert "delta_L_star_closest" in catalog.columns


@pytest.mark.standard
def test_catalog_attrs_record_the_search_settings(tmp_path: Path) -> None:
    ds1 = _make_dataset(tmp_path, {"L_star": np.full(10, 4.0)}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_star": np.full(10, 4.0)}, satellite="b")

    catalog = find_conjunctions(
        ds1, ds2, [L_STAR], filters=[RangeFilter("L_star", min=3)], max_time_lag=timedelta(minutes=10)
    )

    attrs = json.loads(json.dumps(catalog.attrs))
    assert attrs["constraints"] == [{"internal_name": "L_star", "max_delta": 0.5, "delta_type": "abs", "period": None}]
    assert attrs["filters"][0]["min"] == 3
    assert attrs["max_time_lag_seconds"] == 600
    assert attrs["cadence_seconds"] == 300


@pytest.mark.standard
@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: MatchConstraint("MLT_Eq", 1.0, "circular"), "needs a positive period"),
        (lambda: MatchConstraint("L_star", 1.0, period=24), "only used with delta_type='circular'"),
        (lambda: MatchConstraint("L_star", -1.0), "non-negative"),
        (lambda: RangeFilter("Kp"), "at least one of min or max"),
        (lambda: RangeFilter("Kp", min=5, max=3), "must be less than"),
    ],
)
def test_invalid_constraints_and_filters(make: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make()  # ty:ignore[call-non-callable]


@pytest.mark.standard
def test_invalid_arguments(tmp_path: Path) -> None:
    ds1 = _make_dataset(tmp_path, {"L_star": np.full(10, 4.0)}, satellite="a")
    ds2 = _make_dataset(tmp_path, {"L_star": np.full(10, 4.0)}, satellite="b")

    with pytest.raises(ValueError, match="At least one MatchConstraint"):
        find_conjunctions(ds1, ds2, [])
    with pytest.raises(ValueError, match="only one MatchConstraint"):
        find_conjunctions(ds1, ds2, [L_STAR, MatchConstraint("L_star", 1.0)])
    with pytest.raises(ValueError, match="cadence must be positive"):
        find_conjunctions(ds1, ds2, [L_STAR], cadence=timedelta(0))
