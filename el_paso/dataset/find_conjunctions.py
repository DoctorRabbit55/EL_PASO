# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""Find magnetic conjunctions between two spacecraft from their processed EL-PASO output."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Literal

import numpy as np

import el_paso as ep

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd
    from numpy.typing import NDArray

    from el_paso.dataset import DataSet
    from el_paso.typing import InternalName

logger = logging.getLogger(__name__)

DeltaType = Literal["abs", "circular", "euclidean"]

# Variables stored per local pitch angle, shape (Epoch, Alpha). Reduced to their last pitch-angle bin,
# the same convention as identify_orbits and bin_and_interpolate_to_model_grid.
_PITCH_ANGLE_RESOLVED = ("L_star", "L_m")
# Step-like indices are held constant between samples instead of interpolated linearly.
_STEP_VARIABLES = ("Kp",)
_FALLBACK_VARIABLE = "xGSM_Eq"
# Grid steps per work block of the lag search (~7.6 days at a 10 s cadence).
_BLOCK_SIZE = 2**16


@dataclass(frozen=True)
class MatchConstraint:
    """A pairwise condition two spacecraft must meet at the same (or time-lagged) moment.

    The difference between the two spacecraft's values of `internal_name` must not exceed
    `max_delta`. All constraints passed to `find_conjunctions` must hold together.

    Attributes:
        internal_name (InternalName): Data-standard-independent variable name, e.g. ``"L_star"``,
            ``"MLT_Eq"`` or ``"xGSM_Eq"``. Compared in the unit the data standard stores it in.
        max_delta (float): Largest allowed difference (inclusive).
        delta_type (DeltaType): How the difference is computed:
            ``"abs"``: ``|a - b|``;
            ``"circular"``: ``min(|a - b| mod period, period - |a - b| mod period)``, e.g. for MLT;
            ``"euclidean"``: norm of ``a - b`` over the last axis, for vector variables such as ``"xGSM_Eq"``.
        period (float | None): Period of a circular variable (24 for MLT in hours). Required for
            ``"circular"``, not allowed otherwise.
    """

    internal_name: InternalName
    max_delta: float
    delta_type: DeltaType = "abs"
    period: float | None = None

    def __post_init__(self) -> None:
        """Validate the constraint.

        Raises:
            ValueError: If `max_delta` is negative, `delta_type` is unknown, or `period` does not
                fit `delta_type`.
        """
        if self.max_delta < 0:
            msg = f"max_delta must be non-negative, got {self.max_delta} for {self.internal_name}."
            raise ValueError(msg)
        if self.delta_type not in ("abs", "circular", "euclidean"):
            msg = f"Unknown delta_type {self.delta_type!r}; use 'abs', 'circular' or 'euclidean'."
            raise ValueError(msg)
        if self.delta_type == "circular" and (self.period is None or self.period <= 0):
            msg = f"delta_type='circular' needs a positive period (e.g. 24 for MLT), got {self.period}."
            raise ValueError(msg)
        if self.delta_type != "circular" and self.period is not None:
            msg = f"period is only used with delta_type='circular', got delta_type={self.delta_type!r}."
            raise ValueError(msg)

    def delta(self, values_1: NDArray[np.float64], values_2: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute the difference between two aligned arrays of this constraint's variable.

        Args:
            values_1 (NDArray[np.float64]): Values of the first spacecraft, time along axis 0.
            values_2 (NDArray[np.float64]): Values of the second spacecraft, same shape.

        Returns:
            NDArray[np.float64]: One non-negative difference per time step (NaN where any input is NaN).
        """
        diff = values_1 - values_2
        if self.delta_type == "euclidean":
            return np.linalg.norm(diff.reshape(diff.shape[0], -1), axis=1)
        if self.delta_type == "circular":
            assert self.period is not None
            wrapped = np.abs(diff)
            # Values on the interpolated grid already lie in [0, period); the slow modulo is only for other input.
            if np.any(wrapped >= self.period):
                wrapped %= self.period
            return np.minimum(wrapped, self.period - wrapped)
        return np.abs(diff)


@dataclass(frozen=True)
class RangeFilter:
    """A threshold on one variable, e.g. ``Kp < 3`` or ``L_star > 4``.

    Time steps where the condition does not hold (or the value is NaN) are never part of a conjunction.

    Attributes:
        internal_name (InternalName): Data-standard-independent name of a scalar variable.
        min (float | None): Values must be strictly greater than this. None means no lower bound.
        max (float | None): Values must be strictly less than this. None means no upper bound.
        applies_to (Literal["both", "ds1", "ds2"]): Which spacecraft must satisfy the filter.
    """

    internal_name: InternalName
    min: float | None = None
    max: float | None = None
    applies_to: Literal["both", "ds1", "ds2"] = "both"

    def __post_init__(self) -> None:
        """Validate the filter.

        Raises:
            ValueError: If no bound is given, `min >= max`, or `applies_to` is unknown.
        """
        if self.min is None and self.max is None:
            msg = f"RangeFilter on {self.internal_name} needs at least one of min or max."
            raise ValueError(msg)
        if self.min is not None and self.max is not None and self.min >= self.max:
            msg = f"RangeFilter on {self.internal_name}: min ({self.min}) must be less than max ({self.max})."
            raise ValueError(msg)
        if self.applies_to not in ("both", "ds1", "ds2"):
            msg = f"Unknown applies_to {self.applies_to!r}; use 'both', 'ds1' or 'ds2'."
            raise ValueError(msg)

    def mask(self, values: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Return where `values` lie inside the range (NaN is outside).

        Args:
            values (NDArray[np.float64]): Values along time.

        Returns:
            NDArray[np.bool_]: True where the filter holds.
        """
        keep = np.isfinite(values)
        with np.errstate(invalid="ignore"):
            if self.min is not None:
                keep &= values > self.min
            if self.max is not None:
                keep &= values < self.max
        return keep


def find_conjunctions(
    ds1: DataSet,
    ds2: DataSet,
    constraints: Sequence[MatchConstraint],
    *,
    filters: Sequence[RangeFilter] = (),
    max_time_lag: timedelta = timedelta(0),
    cadence: timedelta = timedelta(minutes=5),
    max_interp_gap: timedelta | None = None,
    min_duration: timedelta | None = None,
    merge_gap: timedelta | None = None,
    require_same_mag_field: bool = True,
) -> pd.DataFrame:
    """Find magnetic conjunctions between two spacecraft and return them as an event catalog.

    Both datasets are interpolated in time onto a common grid with step `cadence`. A grid step of
    `ds1` is in conjunction if, for at least one time lag within ``±max_time_lag`` (a multiple of
    `cadence`; positive means `ds2` is later), every constraint and every filter holds. Consecutive
    conjunction steps form one event.

    Variable handling:

    - ``L_star`` and ``L_m`` (one value per local pitch angle) are reduced to their last
      pitch-angle bin, ``[:, -1]``. Other variables must be one value per time step, or a vector
      used in a ``"euclidean"`` constraint.
    - Variables of a ``"circular"`` constraint are interpolated via their sine and cosine, so
      they do not jump at the wrap (24 → 0 h). ``Kp`` keeps the previous value; everything else
      is interpolated linearly. Steps within a data gap longer than `max_interp_gap` are NaN and
      never match.
    - If a dataset has no ``xGSM_Eq``, it is derived from ``R_Eq`` and ``MLT_Eq`` (or the local
      ``MLT`` if ``MLT_Eq`` is missing too) as a position in the GSM x-y plane with z = 0, and a
      warning is logged.

    The closest approach of an event is the time and lag minimizing the normalized distance
    ``max_i(delta_i / max_delta_i)``, which is at most 1 inside an event.

    Args:
        ds1 (DataSet): First spacecraft. Events are reported on its time axis.
        ds2 (DataSet): Second spacecraft.
        constraints (Sequence[MatchConstraint]): Pairwise conditions; all must hold. At least one,
            each `internal_name` at most once.
        filters (Sequence[RangeFilter]): Thresholds; all must hold. Defaults to none.
        max_time_lag (timedelta): Largest time offset between the two spacecraft. Defaults to 0.
        cadence (timedelta): Step of the common time grid. Defaults to 5 minutes.
        max_interp_gap (timedelta | None): Largest data gap to interpolate across. Defaults to
            ``2 * cadence``.
        min_duration (timedelta | None): Drop events shorter than this (duration = end - start, so
            a single-step event lasts 0). Defaults to keeping all events.
        merge_gap (timedelta | None): Merge events separated by at most this much non-matching
            time. Defaults to no merging.
        require_same_mag_field (bool): Raise if the datasets were processed with different
            magnetic field models; if False, only log a warning. Defaults to True.

    Returns:
        pd.DataFrame: One row per event, with columns ``satellite_1``, ``satellite_2``,
        ``mag_field``, ``start``, ``end``, ``duration``, ``time_closest``, ``lag_closest``,
        ``lag_min``, ``lag_max``, ``norm_distance_closest``, and per constraint
        ``delta_<internal_name>_closest`` and ``delta_<internal_name>_min``. Times are UTC
        timestamps, durations and lags timedeltas. ``df.attrs`` records the constraints, filters
        and time settings (in seconds).

    Raises:
        ValueError: If the arguments are invalid, a variable is missing or has an unsupported
            shape, or the magnetic field models differ and `require_same_mag_field` is True.
    """
    import pandas as pd  # noqa: PLC0415

    _validate_arguments(constraints, filters, max_time_lag, cadence)
    mag_field = _check_mag_field(ds1, ds2, require_same_mag_field=require_same_mag_field)

    cadence_s = cadence.total_seconds()
    n_lags = round(max_time_lag.total_seconds() / cadence_s)
    max_gap_s = (max_interp_gap if max_interp_gap is not None else 2 * cadence).total_seconds()

    circular_periods = {c.internal_name: c.period for c in constraints if c.delta_type == "circular"}
    euclidean_names = {c.internal_name for c in constraints if c.delta_type == "euclidean"}
    constraint_names = [c.internal_name for c in constraints]
    names_1 = _unique([*constraint_names, *(f.internal_name for f in filters if f.applies_to != "ds2")])
    names_2 = _unique([*constraint_names, *(f.internal_name for f in filters if f.applies_to != "ds1")])

    time_1, data_1 = _load_variables(ds1, names_1, euclidean_names)
    time_2, data_2 = _load_variables(ds2, names_2, euclidean_names)

    grid = _common_grid(time_1, time_2, cadence_s, n_lags)
    attrs = _catalog_attrs(constraints, filters, max_time_lag, cadence, max_gap_s, min_duration, merge_gap)
    columns = _catalog_columns(constraint_names)
    if grid.size == 0:
        logger.warning("The two datasets do not overlap in time; no conjunctions possible.")
        return _empty_catalog(columns, attrs)

    on_grid_1 = _interpolate(time_1, data_1, grid, circular_periods, max_gap_s)
    on_grid_2 = _interpolate(time_2, data_2, grid, circular_periods, max_gap_s)

    keep_1 = _filter_mask(filters, on_grid_1, grid.size, skip="ds2")
    keep_2 = _filter_mask(filters, on_grid_2, grid.size, skip="ds1")

    best = _match_over_lags(constraints, on_grid_1, on_grid_2, keep_1, keep_2, n_lags)
    # Report events only where ds1 itself has data: the grid is padded by max_time_lag for ds2.
    best.hit &= (grid >= time_1[0]) & (grid <= time_1[-1])

    events = _mask_to_events(best.hit, cadence_s, merge_gap, min_duration)

    rows = []
    for start, end in events:
        rows.append(
            _summarize_event(
                start,
                end,
                grid,
                best,
                constraint_names,
                cadence_s,
                satellites=(_satellite_label(ds1), _satellite_label(ds2)),
                mag_field=mag_field,
            )
        )

    if not rows:
        return _empty_catalog(columns, attrs)

    catalog = pd.DataFrame(rows, columns=columns)
    catalog.attrs.update(attrs)
    return catalog


@dataclass
class _BestMatch:
    """Per ds1 grid step: the best lag found and statistics over all matching lags."""

    hit: NDArray[np.bool_]
    norm: NDArray[np.float64]  # normalized distance at the best lag, inf if no lag matches
    lag_steps: NDArray[np.int64]  # best lag, in grid steps
    lag_min_steps: NDArray[np.int64]
    lag_max_steps: NDArray[np.int64]
    delta_best: dict[str, NDArray[np.float64]]  # per constraint, at the best lag
    delta_min: dict[str, NDArray[np.float64]]  # per constraint, min over matching lags


def _validate_arguments(
    constraints: Sequence[MatchConstraint],
    filters: Sequence[RangeFilter],
    max_time_lag: timedelta,
    cadence: timedelta,
) -> None:
    if len(constraints) == 0:
        msg = "At least one MatchConstraint is required."
        raise ValueError(msg)
    if not all(isinstance(c, MatchConstraint) for c in constraints):
        msg = "constraints must be MatchConstraint instances."
        raise ValueError(msg)
    if not all(isinstance(f, RangeFilter) for f in filters):
        msg = "filters must be RangeFilter instances."
        raise ValueError(msg)
    names = [c.internal_name for c in constraints]
    if len(set(names)) != len(names):
        msg = f"Each variable may appear in only one MatchConstraint, got {names}."
        raise ValueError(msg)
    if cadence <= timedelta(0):
        msg = f"cadence must be positive, got {cadence}."
        raise ValueError(msg)
    if max_time_lag < timedelta(0):
        msg = f"max_time_lag must be non-negative, got {max_time_lag}."
        raise ValueError(msg)


def _check_mag_field(ds1: DataSet, ds2: DataSet, *, require_same_mag_field: bool) -> str | None:
    field_1 = getattr(ds1.saving_strategy, "mag_field", None)
    field_2 = getattr(ds2.saving_strategy, "mag_field", None)
    if field_1 is not None and field_2 is not None and field_1 != field_2:
        msg = f"The datasets use different magnetic field models: {field_1} and {field_2}."
        if require_same_mag_field:
            raise ValueError(msg)
        logger.warning(f"{msg} Comparing them anyway.")
        return f"{field_1}/{field_2}"
    return field_1 if field_1 is not None else field_2


def _unique(names: list[InternalName]) -> list[InternalName]:
    return list(dict.fromkeys(names))


def _load_variables(
    ds: DataSet, names: list[InternalName], euclidean_names: set[InternalName]
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    time = _get(ds, "Epoch")
    if time is None or time.size < 2:
        msg = f"{_satellite_label(ds)}: need at least two time steps, Epoch has {0 if time is None else time.size}."
        raise ValueError(msg)
    epoch_unit = ds.saving_strategy.data_standard.variable_infos["Epoch"].unit
    # Round to milliseconds: datenum -> posix conversion leaves microsecond noise that would shift samples
    # off the cadence-aligned grid.
    time = np.round((np.asarray(time, dtype=np.float64) * epoch_unit).to_value(ep.units.posixtime), 3)

    data: dict[str, NDArray[np.float64]] = {}
    for name in names:
        values = _get(ds, name)
        if values is None and name == _FALLBACK_VARIABLE:
            values = _derive_xgsm_eq(ds)
        if values is None:
            msg = f"{_satellite_label(ds)}: variable {name} is not available."
            raise ValueError(msg)
        values = np.asarray(values, dtype=np.float64)
        if values.shape[0] != time.size:
            msg = f"{_satellite_label(ds)}: {name} has {values.shape[0]} time steps, Epoch has {time.size}."
            raise ValueError(msg)
        data[name] = _reduce_shape(ds, name, values, euclidean_names)
    return time, data


def _get(ds: DataSet, name: str) -> NDArray[np.float64] | None:
    """Return a variable by internal name, or None if the dataset does not have it."""
    try:
        values = ds.get_by_internal_name(name)  # ty:ignore[invalid-argument-type]
    except (AttributeError, ValueError, KeyError):
        return None
    values = np.asarray(values)
    if values.size == 0:
        return None
    return values


def _derive_xgsm_eq(ds: DataSet) -> NDArray[np.float64] | None:
    r_eq = _get(ds, "R_Eq")
    mlt_name = "MLT_Eq"
    mlt = _get(ds, mlt_name)
    if mlt is None:
        mlt_name = "MLT"
        mlt = _get(ds, mlt_name)
    if r_eq is None or mlt is None:
        return None
    approximation = " Local MLT is used as an approximation of the equatorial MLT." if mlt_name == "MLT" else ""
    logger.warning(
        f"{_satellite_label(ds)}: xGSM_Eq not available; deriving it from R_Eq and {mlt_name} "
        f"in the GSM x-y plane with z = 0.{approximation}"
    )
    r_eq = np.asarray(r_eq, dtype=np.float64)
    phi = (np.asarray(mlt, dtype=np.float64) - 12.0) * np.pi / 12.0  # noon = +x, as in get_magequator
    return np.stack([r_eq * np.cos(phi), r_eq * np.sin(phi), np.zeros_like(r_eq)], axis=1)


def _reduce_shape(
    ds: DataSet, name: str, values: NDArray[np.float64], euclidean_names: set[InternalName]
) -> NDArray[np.float64]:
    if values.ndim == 1:
        return values
    if values.ndim == 2 and name in _PITCH_ANGLE_RESOLVED:
        return values[:, -1]
    if values.ndim == 2 and name in euclidean_names:
        return values
    msg = (
        f"{_satellite_label(ds)}: {name} has shape {values.shape}. Only one value per time step, "
        f"{' and '.join(_PITCH_ANGLE_RESOLVED)} (reduced to [:, -1]), or vectors in a 'euclidean' "
        "constraint are supported."
    )
    raise ValueError(msg)


def _common_grid(
    time_1: NDArray[np.float64], time_2: NDArray[np.float64], cadence_s: float, n_lags: int
) -> NDArray[np.float64]:
    """Grid aligned to multiples of the cadence, covering ds1's overlap with ds2 padded by the max lag."""
    pad = n_lags * cadence_s
    start = max(time_1[0], time_2[0] - pad)
    end = min(time_1[-1], time_2[-1] + pad)
    # Extend by the lag padding on both sides so ds2 can be looked up at every lagged position.
    first = np.ceil(start / cadence_s) * cadence_s - pad
    last = np.floor(end / cadence_s) * cadence_s + pad
    if np.ceil(start / cadence_s) * cadence_s > end:
        return np.array([], dtype=np.float64)
    return first + cadence_s * np.arange(round((last - first) / cadence_s) + 1)


def _interpolate(
    time: NDArray[np.float64],
    data: dict[str, NDArray[np.float64]],
    grid: NDArray[np.float64],
    circular_periods: dict[InternalName, float | None],
    max_gap_s: float,
) -> dict[str, NDArray[np.float64]]:
    from astropy import units as u  # noqa: PLC0415

    from el_paso.processing.interpolate_in_time import interpolate_in_time  # noqa: PLC0415

    variables: dict[str, ep.Variable] = {}
    methods: dict[str, Literal["linear", "previous"]] = {}
    for name, values in data.items():
        period = circular_periods.get(name)
        if period is not None:
            angle = values * 2 * np.pi / period
            variables[name + "__cos"] = ep.Variable(data=np.cos(angle), original_unit=u.dimensionless_unscaled)
            variables[name + "__sin"] = ep.Variable(data=np.sin(angle), original_unit=u.dimensionless_unscaled)
            methods[name + "__cos"] = methods[name + "__sin"] = "linear"
        else:
            variables[name] = ep.Variable(data=values.copy(), original_unit=u.dimensionless_unscaled)
            methods[name] = "previous" if name in _STEP_VARIABLES else "linear"

    interpolate_in_time(
        time_variable=ep.Variable(data=time, original_unit=ep.units.posixtime),
        variables=variables,
        interpolation_method_dict=methods,  # ty:ignore[invalid-argument-type]
        target_time_variable=ep.Variable(data=grid, original_unit=ep.units.posixtime),
        max_gap_seconds=max_gap_s,
    )

    result: dict[str, NDArray[np.float64]] = {}
    for name in data:
        period = circular_periods.get(name)
        if period is not None:
            cos = variables[name + "__cos"].get_data().astype(np.float64)
            sin = variables[name + "__sin"].get_data().astype(np.float64)
            result[name] = (np.arctan2(sin, cos) * period / (2 * np.pi)) % period
        else:
            result[name] = variables[name].get_data().astype(np.float64)
    return result


def _filter_mask(
    filters: Sequence[RangeFilter],
    on_grid: dict[str, NDArray[np.float64]],
    size: int,
    skip: Literal["ds1", "ds2"],
) -> NDArray[np.bool_]:
    keep = np.ones(size, dtype=bool)
    for range_filter in filters:
        if range_filter.applies_to == skip:
            continue
        values = on_grid[range_filter.internal_name]
        if values.ndim != 1:
            msg = f"RangeFilter needs a scalar variable, {range_filter.internal_name} has shape {values.shape}."
            raise ValueError(msg)
        keep &= range_filter.mask(values)
    return keep


def _match_over_lags(
    constraints: Sequence[MatchConstraint],
    on_grid_1: dict[str, NDArray[np.float64]],
    on_grid_2: dict[str, NDArray[np.float64]],
    keep_1: NDArray[np.bool_],
    keep_2: NDArray[np.bool_],
    n_lags: int,
) -> _BestMatch:
    size = keep_1.size
    names = [c.internal_name for c in constraints]
    best = _BestMatch(
        hit=np.zeros(size, dtype=bool),
        norm=np.full(size, np.inf),
        lag_steps=np.zeros(size, dtype=np.int64),
        lag_min_steps=np.full(size, np.iinfo(np.int64).max, dtype=np.int64),
        lag_max_steps=np.full(size, np.iinfo(np.int64).min, dtype=np.int64),
        delta_best={n: np.full(size, np.nan) for n in names},
        delta_min={n: np.full(size, np.inf) for n in names},
    )

    # Process ds1 grid steps in blocks that stay in cache; each block writes only its own part of `best`.
    for lo in range(0, size, _BLOCK_SIZE):
        _match_block(constraints, on_grid_1, on_grid_2, keep_1, keep_2, n_lags, (lo, min(lo + _BLOCK_SIZE, size)), best)
    return best


def _match_block(
    constraints: Sequence[MatchConstraint],
    on_grid_1: dict[str, NDArray[np.float64]],
    on_grid_2: dict[str, NDArray[np.float64]],
    keep_1: NDArray[np.bool_],
    keep_2: NDArray[np.bool_],
    n_lags: int,
    block: tuple[int, int],
    best: _BestMatch,
) -> None:
    """Match ds1 grid steps ``block[0] <= i < block[1]`` against ds2 at ``i + k`` for every lag k."""
    size = keep_1.size
    lo, hi = block

    # Lags are visited by increasing |k|, so on ties the smallest lag wins.
    for k in sorted(range(-n_lags, n_lags + 1), key=abs):
        start, stop = max(lo, -k), min(hi, size - k)
        if start >= stop:
            continue

        # Staged: filters first, then each constraint only on the steps that passed everything before it.
        idx = np.flatnonzero(keep_1[start:stop] & keep_2[start + k : stop + k]) + start
        deltas: dict[str, NDArray[np.float64]] = {}
        with np.errstate(invalid="ignore"):
            for constraint in constraints:
                if idx.size == 0:
                    break
                name = constraint.internal_name
                delta = constraint.delta(on_grid_1[name][idx], on_grid_2[name][idx + k])
                passed = delta <= constraint.max_delta
                idx = idx[passed]
                deltas = {n: d[passed] for n, d in deltas.items()}
                deltas[name] = delta[passed]
        if idx.size == 0:
            continue

        norm = np.zeros(idx.size)
        for constraint in constraints:
            scale = constraint.max_delta if constraint.max_delta > 0 else 1.0
            norm = np.fmax(norm, deltas[constraint.internal_name] / scale)

        best.hit[idx] = True
        best.lag_min_steps[idx] = np.minimum(best.lag_min_steps[idx], k)
        best.lag_max_steps[idx] = np.maximum(best.lag_max_steps[idx], k)
        for name, delta in deltas.items():
            best.delta_min[name][idx] = np.minimum(best.delta_min[name][idx], delta)

        better = norm < best.norm[idx]
        upd = idx[better]
        best.norm[upd] = norm[better]
        best.lag_steps[upd] = k
        for name, delta in deltas.items():
            best.delta_best[name][upd] = delta[better]


def _mask_to_events(
    hit: NDArray[np.bool_],
    cadence_s: float,
    merge_gap: timedelta | None,
    min_duration: timedelta | None,
) -> list[tuple[int, int]]:
    """Turn a boolean mask into (first, last) index pairs, inclusive."""
    edges = np.diff(hit.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    events = list(zip(starts.tolist(), ends.tolist(), strict=True))

    if merge_gap is not None and events:
        merged = [events[0]]
        for start, end in events[1:]:
            prev_start, prev_end = merged[-1]
            non_matching_s = (start - prev_end - 1) * cadence_s
            if non_matching_s <= merge_gap.total_seconds():
                merged[-1] = (prev_start, end)
            else:
                merged.append((start, end))
        events = merged

    if min_duration is not None:
        events = [(s, e) for s, e in events if (e - s) * cadence_s >= min_duration.total_seconds()]
    return events


def _summarize_event(
    start: int,
    end: int,
    grid: NDArray[np.float64],
    best: _BestMatch,
    constraint_names: list[InternalName],
    cadence_s: float,
    *,
    satellites: tuple[str, str],
    mag_field: str | None,
) -> dict[str, object]:
    import pandas as pd  # noqa: PLC0415

    span = slice(start, end + 1)
    hits = best.hit[span]
    closest = start + int(np.argmin(np.where(hits, best.norm[span], np.inf)))

    def to_time(t: float) -> object:
        return pd.Timestamp(t, unit="s", tz="UTC")

    def to_lag(steps: int) -> object:
        return pd.Timedelta(seconds=steps * cadence_s)

    row: dict[str, object] = {
        "satellite_1": satellites[0],
        "satellite_2": satellites[1],
        "mag_field": mag_field,
        "start": to_time(grid[start]),
        "end": to_time(grid[end]),
        "duration": pd.Timedelta(seconds=grid[end] - grid[start]),
        "time_closest": to_time(grid[closest]),
        "lag_closest": to_lag(int(best.lag_steps[closest])),
        "lag_min": to_lag(int(best.lag_min_steps[span][hits].min())),
        "lag_max": to_lag(int(best.lag_max_steps[span][hits].max())),
        "norm_distance_closest": float(best.norm[closest]),
    }
    for name in constraint_names:
        row[f"delta_{name}_closest"] = float(best.delta_best[name][closest])
        row[f"delta_{name}_min"] = float(best.delta_min[name][span][hits].min())
    return row


def _catalog_columns(constraint_names: list[InternalName]) -> list[str]:
    columns = [
        "satellite_1",
        "satellite_2",
        "mag_field",
        "start",
        "end",
        "duration",
        "time_closest",
        "lag_closest",
        "lag_min",
        "lag_max",
        "norm_distance_closest",
    ]
    for name in constraint_names:
        columns += [f"delta_{name}_closest", f"delta_{name}_min"]
    return columns


def _catalog_attrs(
    constraints: Sequence[MatchConstraint],
    filters: Sequence[RangeFilter],
    max_time_lag: timedelta,
    cadence: timedelta,
    max_gap_s: float,
    min_duration: timedelta | None,
    merge_gap: timedelta | None,
) -> dict[str, object]:
    """Settings of the search, JSON-serializable so they survive saving the catalog to Parquet."""
    return {
        "constraints": [asdict(c) for c in constraints],
        "filters": [asdict(f) for f in filters],
        "max_time_lag_seconds": max_time_lag.total_seconds(),
        "cadence_seconds": cadence.total_seconds(),
        "max_interp_gap_seconds": max_gap_s,
        "min_duration_seconds": None if min_duration is None else min_duration.total_seconds(),
        "merge_gap_seconds": None if merge_gap is None else merge_gap.total_seconds(),
    }


def _empty_catalog(columns: list[str], attrs: dict[str, object]) -> pd.DataFrame:
    import pandas as pd  # noqa: PLC0415

    catalog = pd.DataFrame(columns=columns)
    catalog.attrs.update(attrs)
    return catalog


def _satellite_label(ds: DataSet) -> str:
    try:
        return ds.get_satellite_name()
    except AttributeError:
        return ds.get_print_name()
