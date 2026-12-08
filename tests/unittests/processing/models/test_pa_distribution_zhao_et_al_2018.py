# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Zhao et al. 2018 PAD model (https://doi.org/10.1029/2018JA025277)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

import el_paso as ep
import numpy as np
import pytest
import xarray as xr
from astropy import units as u
from el_paso.processing.models import pa_distribution_zhao_et_al_2018 as zhao
from el_paso.processing.models.pa_distribution_zhao_et_al_2018 import (
    _apply_coefs,
    _dst_index,
    _fill_nearest_valid,
    _l_index,
    _load_table,
    _mlt_index,
    _snap_energy,
    get_pa_distribution_zhao_et_al_2018,
)

if TYPE_CHECKING:
    from collections.abc import Callable

PA_DEG = np.arange(0, 181, 1.0)
IDX_90 = 90


def _model_shape(energy: float, L: float, mlt: float, dst_level: int = 0) -> np.ndarray:
    """Model PAD f(alpha) (C0-normalized, i.e. not divided by 4 pi) on a 1-deg grid."""
    energies, table = _load_table()
    ie = _snap_energy(energy, energies)
    coefs = table[ie][np.array([dst_level]), :, _mlt_index(np.array([mlt])), _l_index(np.array([L]))]
    return _apply_coefs(np.radians(PA_DEG)[np.newaxis, :], coefs)[0] * 4 * np.pi


def _fwhm_deg(shape: np.ndarray) -> float:
    above = np.flatnonzero(shape >= shape.max() / 2)
    return float(PA_DEG[above[-1]] - PA_DEG[above[0]])


def _time_var(n_times: int) -> ep.Variable:
    start = datetime(2017, 3, 1, tzinfo=timezone.utc).timestamp()
    return ep.Variable(data=start + 60.0 * np.arange(n_times), original_unit=ep.units.posixtime)


@pytest.fixture
def fake_dst(monkeypatch: pytest.MonkeyPatch) -> Callable[[np.ndarray], None]:
    """Replace the Dst download with fixed values."""

    def install(dst: np.ndarray) -> None:
        def fake_loader(*_args: object, **_kwargs: object) -> dict[str, ep.Variable]:
            return {"Dst": ep.Variable(data=np.asarray(dst, dtype=np.float64), original_unit=u.nT)}

        monkeypatch.setattr(ep, "load_indices_solar_wind_parameters", fake_loader)

    return install


# --- Bundled coefficient file -------------------------------------------------


@pytest.mark.minimal
@pytest.mark.standard
def test_bundled_file_layout() -> None:
    with xr.open_dataset(zhao._COEFS_FILE) as ds:
        coeff = ds["coeff"]
        assert coeff.dims == ("energy", "dst_level", "order", "MLT", "L")
        assert coeff.shape == (19, 3, 5, 12, 26)
        assert ds["order"].values.tolist() == [2, 4, 6, 8, 10]
        assert ds["energy"].values[0] == 35
        assert ds["energy"].values[-1] == 5200
        assert np.issubdtype(coeff.dtype, np.floating)

        # MeV channels are not covered below L = 3.
        mev_low_l = coeff.sel(energy=2100, L=slice(1.0, 2.9))
        assert bool(mev_low_l.isel(order=slice(0, 3)).isnull().all())
        # c8 and c10 are unused at L >= 4 and stored as 0, not NaN.
        high_l = coeff.sel(L=slice(4.0, 6.0), order=[8, 10])
        assert bool((high_l == 0).all())


@pytest.mark.minimal
@pytest.mark.standard
def test_loaded_table_is_finite() -> None:
    energies, table = _load_table()
    assert energies.shape == (19,)
    assert np.all(np.isfinite(table))


# --- Gap filling ----------------------------------------------------------------


@pytest.mark.standard
def test_fill_nearest_valid_copies_nearest_bin() -> None:
    # (energy=1, dst=3, order=5, MLT=12, L=26); coefficient value encodes the L index.
    table = np.broadcast_to(np.arange(26, dtype=np.float64), (1, 3, 5, 12, 26)).copy()
    table[0, 0, :, 3, 10] = np.nan  # isolated empty bin
    table[0, 0, :, :, :5] = np.nan  # low-L region without data, all MLTs

    filled = _fill_nearest_valid(table)

    assert np.all(filled[0, 0, :, 3, 10] == 10)  # neighbour at the same L in the next MLT bin
    assert np.all(filled[0, 0, :, :, :5] == 5)  # first L with data
    assert np.all(np.isnan(table[0, 0, :, 3, 10])), "input must not be modified"


@pytest.mark.standard
def test_fill_nearest_valid_wraps_mlt() -> None:
    table = np.full((1, 1, 5, 12, 26), np.nan)
    table[0, 0, :, 11, 0] = 7.0  # MLT 22 h: 1 bin from MLT 0 h across midnight
    table[0, 0, :, 5, 0] = 3.0  # MLT 10 h: 5 bins away, but closer without wrapping

    filled = _fill_nearest_valid(table)

    assert np.all(filled[0, 0, :, 0, 0] == 7.0)


@pytest.mark.standard
def test_fill_nearest_valid_falls_back_to_nearest_dst_level() -> None:
    table = np.zeros((1, 3, 5, 12, 26))
    table[0, 0] = 1.0
    table[0, 1] = 2.0
    table[0, 2] = np.nan

    filled = _fill_nearest_valid(table)

    assert np.all(filled[0, 2] == 2.0)


# --- Binning ----------------------------------------------------------------------


@pytest.mark.minimal
@pytest.mark.standard
def test_mlt_index_wraps_at_midnight() -> None:
    assert _mlt_index(np.array([0.0, 0.9, 1.1, 23.5, 24.0, 11.0])).tolist() == [0, 0, 1, 0, 0, 6]


@pytest.mark.minimal
@pytest.mark.standard
def test_l_index_rounds_and_clamps() -> None:
    assert _l_index(np.array([0.5, 1.0, 1.29, 3.0, 5.95, 7.0])).tolist() == [0, 0, 1, 10, 25, 25]


@pytest.mark.minimal
@pytest.mark.standard
def test_dst_levels_follow_paper_boundaries() -> None:
    dst = np.array([10.0, -19.9, -20.0, -49.9, -50.0, -200.0])
    assert _dst_index(dst).tolist() == [0, 0, 1, 1, 2, 2]


@pytest.mark.standard
def test_energy_snapping_warns_only_when_far() -> None:
    energies, _ = _load_table()

    assert energies[_snap_energy(2000.0, energies)] == 2100

    with pytest.warns(UserWarning, match="not close to any"):
        assert energies[_snap_energy(10.0, energies)] == 35


# --- Shape evaluation -------------------------------------------------------------


@pytest.mark.minimal
@pytest.mark.standard
def test_zero_coefficients_give_isotropic_shape() -> None:
    pa = np.radians(PA_DEG)[np.newaxis, :]
    shape = _apply_coefs(pa, np.zeros((1, 5)))
    np.testing.assert_allclose(shape, 1 / (4 * np.pi))


@pytest.mark.standard
@pytest.mark.parametrize(("energy", "L", "mlt"), [(235, 1.6, 0), (235, 3.4, 12), (2100, 5.8, 0)])
def test_shape_has_unit_solid_angle_integral(energy: float, L: float, mlt: float) -> None:
    pa = np.radians(PA_DEG)
    shape = _model_shape(energy, L, mlt) / (4 * np.pi)

    assert np.all(shape >= 0)
    integral = 2 * np.pi * np.trapezoid(shape * np.sin(pa), pa)
    assert integral == pytest.approx(1.0, abs=1e-2)


# --- Reproduction of features reported in the paper --------------------------------


@pytest.mark.standard
def test_inner_belt_has_90_degree_minimum() -> None:
    """Fig. 7a: ~235 keV at L = 1.6, quiet times -> minimum at 90 deg."""
    shape = _model_shape(235, 1.6, 0)
    assert shape[IDX_90] < shape.max()
    assert 60 <= PA_DEG[np.argmax(shape)] < 90


@pytest.mark.standard
def test_90_degree_minimum_deepens_with_energy() -> None:
    """Fig. 8a: at L = 1.4 the 90-deg bite-out is deeper for 460 keV than for 105 keV."""
    depth = {e: 1 - (s := _model_shape(e, 1.4, 12))[IDX_90] / s.max() for e in (105, 460)}
    assert depth[460] > depth[105]


@pytest.mark.standard
def test_outer_belt_mev_day_night_asymmetry() -> None:
    """Fig. 5c: 2.1 MeV at L = 5.8, quiet -> butterfly at midnight, pancake at noon."""
    midnight = _model_shape(2100, 5.8, 0)
    noon = _model_shape(2100, 5.8, 12)

    assert midnight[IDX_90] < midnight.max()
    assert PA_DEG[np.argmax(midnight)] < 70
    assert np.argmax(noon) == IDX_90


@pytest.mark.standard
def test_slot_region_cap_is_narrower_than_inner_slot() -> None:
    """Fig. 7: ~235 keV, quiet -> cap PAD at L = 3.4, narrower than at L = 2.4."""
    cap = _model_shape(235, 3.4, 0)
    assert np.argmax(cap) == IDX_90
    assert _fwhm_deg(cap) < _fwhm_deg(_model_shape(235, 2.4, 0))


# --- Public function --------------------------------------------------------------


@pytest.mark.minimal
@pytest.mark.standard
def test_get_pa_distribution_end_to_end(fake_dst: Callable[[np.ndarray], None]) -> None:
    n_times = 4
    fake_dst(np.array([0.0, -30.0, -80.0, np.nan]))
    pa = np.tile(np.radians(PA_DEG), (n_times, 1))
    L = np.array([2.0, 3.0, 5.0, 4.0])
    MLT = np.array([0.0, 6.0, 12.0, 18.0])
    energies = np.array([235.0, 2100.0])

    result = get_pa_distribution_zhao_et_al_2018(_time_var(n_times), pa, L, MLT, energies)

    assert result.shape == (n_times, 2, len(PA_DEG))
    assert np.all(np.isfinite(result[:3]))
    assert np.all(np.isnan(result[3])), "NaN Dst must give NaN"
    np.testing.assert_allclose(result[2, 1], _model_shape(2100, 5.0, 12, dst_level=2) / (4 * np.pi))


@pytest.mark.standard
def test_dst_is_loaded_with_padding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hourly Dst must bracket every timestep, also those after the last full hour."""
    n_times = 3
    time_var = _time_var(n_times)
    times = time_var.get_data(ep.units.posixtime)
    calls = []

    def recording_loader(start: datetime, end: datetime, *_args: object, **_kwargs: object) -> dict[str, ep.Variable]:
        calls.append((start, end))
        return {"Dst": ep.Variable(data=np.zeros(n_times), original_unit=u.nT)}

    monkeypatch.setattr(ep, "load_indices_solar_wind_parameters", recording_loader)
    get_pa_distribution_zhao_et_al_2018(
        time_var, np.zeros((n_times, 3)), np.full(n_times, 4.0), np.zeros(n_times), np.array([235.0])
    )

    ((start, end),) = calls
    assert start.timestamp() <= times[0] - 3600
    assert end.timestamp() >= times[-1] + 3600


@pytest.mark.standard
def test_mev_below_l3_uses_l3(fake_dst: Callable[[np.ndarray], None]) -> None:
    fake_dst(np.zeros(2))
    pa = np.tile(np.radians(PA_DEG), (2, 1))

    result = get_pa_distribution_zhao_et_al_2018(
        _time_var(2), pa, np.array([2.0, 3.0]), np.array([12.0, 12.0]), np.array([2100.0])
    )

    np.testing.assert_allclose(result[0], result[1])


@pytest.mark.standard
def test_get_pa_distribution_rejects_bad_shapes(fake_dst: Callable[[np.ndarray], None]) -> None:
    fake_dst(np.zeros(3))
    with pytest.raises(ValueError, match="'L'"):
        get_pa_distribution_zhao_et_al_2018(_time_var(3), np.zeros((3, 5)), np.ones(2), np.zeros(3), np.array([235.0]))


@pytest.mark.standard
def test_construct_pitch_angle_distribution_with_zhao(fake_dst: Callable[[np.ndarray], None]) -> None:
    n_times = 3
    fake_dst(np.zeros(n_times))
    pa_deg = np.tile(np.linspace(5, 175, 18), (n_times, 1))
    omni = ep.Variable(data=np.full((n_times, 2), 1e4), original_unit=(u.cm**2 * u.s * u.keV) ** (-1))
    pa_var = ep.Variable(data=pa_deg, original_unit=u.deg)
    energy_var = ep.Variable(data=np.tile([235.0, 2100.0], (n_times, 1)), original_unit=u.keV)

    result = ep.processing.construct_pitch_angle_distribution(
        omni,
        pa_var,
        pa_var,
        flux_type="omni",
        method="Zhao2018",
        time_var=_time_var(n_times),
        L_var=ep.Variable(data=np.array([1.6, 3.4, 5.0]), original_unit=u.dimensionless_unscaled),
        MLT_var=ep.Variable(data=np.array([0.0, 12.0, 18.0]), original_unit=u.hour),
        energy_var=energy_var,
    )

    flux = result.get_data()
    assert flux.shape == (n_times, 2, 18)
    assert np.all(np.isfinite(flux))
    assert "Zhao et al. (2018)" in result.metadata.processing_notes
