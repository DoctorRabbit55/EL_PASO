# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

import warnings
from datetime import datetime, timedelta, timezone
from functools import cache
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre
from numpy.typing import NDArray

import el_paso as ep

_COEFS_FILE = Path(__file__).parent / "zhao_et_al_2018_pad_coeff_median.nc"

_ENERGY_SNAP_REL_TOLERANCE = 0.5
_L_MIN = 1.0
_L_MAX = 6.0
_L_STEP = 0.2
_MLT_STEP_H = 2.0
_N_MLT_BINS = 12
_MAX_ORDER = 10

# Upper Dst bounds (nT) of the "moderately disturbed" and "disturbed" levels.
_DST_MODERATE = -20.0
_DST_DISTURBED = -50.0

# Dst is hourly: load one extra hour on each side so that every timestep is bracketed for interpolation.
_DST_LOAD_PADDING = timedelta(hours=1)


def get_pa_distribution_zhao_et_al_2018(
    time_var: ep.Variable,
    pa: NDArray[np.float64],
    L: NDArray[np.float64],
    MLT: NDArray[np.float64],
    energies: NDArray[np.float64],
) -> NDArray[np.float64]:
    r"""Construct equatorial electron pitch angle distributions from the Zhao et al. 2018 model.

    Evaluates the empirical model of Zhao et al. (2018), built from Van Allen
    Probes MagEIS and REPT data, which describes the normalized equatorial pitch
    angle distribution as a sum of even Legendre polynomials,

    $$f(\alpha) = 1 + \sum_{n=2,4,\dots,10} c_n P_n(\cos \alpha),$$

    with $c_n = C_n / C_0$ normalized by the direction-averaged flux $C_0$. The
    coefficients are binned in energy (19 channels, ~35 keV to 5.2 MeV), Dst
    level (``Dst > -20 nT``, ``-50 nT < Dst <= -20 nT``, ``Dst <= -50 nT``),
    MLT (12 bins of 2 h) and L-shell (L = 1 to 6, steps of 0.2). This
    implementation uses the *median* coefficients, as in the paper's figures.

    Dst is loaded automatically for the time range spanned by ``time_var``. The
    coefficients ship with EL-PASO, so nothing is downloaded.

    Inputs are mapped to the model as follows, without interpolation:

    - L is clamped to 1 to 6 and MLT is wrapped to 0 to 24 h, then the
      nearest L and MLT bin is used (as in the authors' reference code).
    - Each requested energy is snapped to the nearest model channel, with a
      warning if the relative difference exceeds 50%.
    - Bins without data (too few samples, or MeV channels below L = 3, which
      the model does not cover) take the coefficients of the nearest bin with
      data at the same energy and Dst level.
    - Timesteps with a NaN in L, MLT or Dst yield NaN.

    Args:
        time_var: Time stamps as an ep.Variable, convertible to POSIX time.
            Defines the time grid (length ``n_times``) for all other inputs.
        pa: Equatorial pitch angles in radians, with shape
            ``(n_times, n_pitch_angles)``.
        L: L-shell values with shape ``(n_times,)``.
        MLT: Magnetic local time values in hours, with shape ``(n_times,)``.
        energies: Energy channels in keV, with shape ``(n_energy_channels,)``.

    Raises:
        ValueError: If the input arrays do not have consistent shapes.

    Returns:
        Normalized pitch angle distributions as a 3D array with shape
        ``(n_times, n_energy_channels, n_pitch_angles)``, in units of 1/sr.
        The shape is normalized so that its integral over solid angle is one,
        i.e. $f(\alpha) / (4\pi)$, so multiplying an omnidirectional flux by
        it yields the directional flux. Negative values of the polynomial
        near the loss cone are clipped to zero.

    References:
        Zhao et al. (2018), JGR Space Physics, https://doi.org/10.1029/2018JA025277
    """
    times = time_var.get_data(ep.units.posixtime).astype(np.float64)

    _check_shapes(pa, times, L, MLT, energies)

    start_time = datetime.fromtimestamp(times[0], tz=timezone.utc) - _DST_LOAD_PADDING
    end_time = datetime.fromtimestamp(times[-1], tz=timezone.utc) + _DST_LOAD_PADDING

    sw_vars = ep.load_indices_solar_wind_parameters(start_time, end_time, ["Dst"], time_var)
    dst = sw_vars["Dst"].get_data().astype(np.float64)

    model_energies, table = _load_table()

    invalid = ~(np.isfinite(L) & np.isfinite(MLT) & np.isfinite(dst))
    i_dst = _dst_index(np.where(invalid, 0.0, dst))
    i_mlt = _mlt_index(np.where(invalid, 0.0, MLT))
    i_l = _l_index(np.where(invalid, _L_MIN, L))

    pa_distributions = np.empty((len(times), len(energies), pa.shape[1]))

    for ie, energy in enumerate(energies):
        i_energy = _snap_energy(float(energy), model_energies)
        coefs = table[i_energy][i_dst, :, i_mlt, i_l]  # (n_times, n_orders)
        pa_distributions[:, ie, :] = _apply_coefs(pa, coefs)

    pa_distributions[invalid] = np.nan

    return pa_distributions


def _apply_coefs(pa: NDArray[np.float64], coefs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate the pitch angle distribution, normalized per steradian.

    Computes ``f = 1 + sum_n c_n P_n(cos(pa))`` for n = 2, 4, ..., 10. Since
    only P_0 contributes to the integral over solid angle, that integral is
    ``4*pi``, and dividing by it gives a shape with unit solid-angle integral.

    Args:
        pa: Pitch angles in radians, with shape ``(n_times, n_pitch_angles)``.
        coefs: Coefficients c2, c4, ..., c10 with shape ``(n_times, 5)``.

    Returns:
        The normalized distribution in units of 1/sr, with shape
        ``(n_times, n_pitch_angles)``. Negative values are clipped to zero.
    """
    even_polys = legendre.legvander(np.cos(pa), _MAX_ORDER)[..., 2::2]  # (n_times, n_pa, 5)
    shape = 1.0 + np.einsum("tpk,tk->tp", even_polys, coefs)

    return np.clip(shape, 0.0, None) / (4 * np.pi)


@cache
def _load_table() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Load the bundled median coefficients and fill bins without data.

    Returns:
        The model energies in keV, shape ``(19,)``, and the coefficient table
        with dimensions (energy, dst_level, order, MLT, L), all finite.
    """
    import xarray as xr  # noqa: PLC0415

    with xr.open_dataset(_COEFS_FILE) as ds:
        energies = ds["energy"].values.astype(np.float64)
        coeff = ds["coeff"].transpose("energy", "dst_level", "order", "MLT", "L").values.astype(np.float64)

    return energies, _fill_nearest_valid(coeff)


def _fill_nearest_valid(table: NDArray[np.float64]) -> NDArray[np.float64]:
    """Replace bins without data by the nearest bin with data.

    A (MLT, L) bin is valid if all its coefficients are finite. Each invalid bin
    takes the whole coefficient vector of the nearest valid bin at the same
    energy and Dst level, measured in bin indices with MLT treated as periodic.
    If a Dst level has no valid bin at all for an energy, the nearest Dst level
    (the quieter one on ties) is copied instead.

    Args:
        table: Coefficients with dimensions (energy, dst_level, order, MLT, L).

    Raises:
        ValueError: If an energy channel has no valid bin at any Dst level.

    Returns:
        A filled copy of ``table``.
    """
    table = table.copy()
    n_energy, n_dst, _, n_mlt, n_l = table.shape

    mlt_idx, l_idx = np.meshgrid(np.arange(n_mlt), np.arange(n_l), indexing="ij")
    mlt_idx = mlt_idx.ravel()
    l_idx = l_idx.ravel()

    for ie in range(n_energy):
        empty_levels = []
        for idst in range(n_dst):
            coefs = table[ie, idst].reshape(table.shape[2], -1)  # (order, MLT*L), a view
            valid = np.all(np.isfinite(coefs), axis=0)
            if not np.any(valid):
                empty_levels.append(idst)
                continue
            if np.all(valid):
                continue

            d_mlt = np.abs(mlt_idx[~valid, np.newaxis] - mlt_idx[np.newaxis, valid])
            d_mlt = np.minimum(d_mlt, n_mlt - d_mlt)
            d_l = l_idx[~valid, np.newaxis] - l_idx[np.newaxis, valid]
            nearest = np.argmin(d_mlt**2 + d_l**2, axis=1)

            coefs[:, ~valid] = coefs[:, np.flatnonzero(valid)[nearest]]

        filled_levels = [idst for idst in range(n_dst) if idst not in empty_levels]
        if not filled_levels:
            msg = f"Energy channel index {ie} has no valid coefficients at any Dst level."
            raise ValueError(msg)
        for idst in empty_levels:
            donor = min(filled_levels, key=lambda d, idst=idst: (abs(d - idst), d))
            table[ie, idst] = table[ie, donor]

    return table


def _dst_index(dst: NDArray[np.float64]) -> NDArray[np.intp]:
    """Map Dst in nT to the model's level: 0 quiet, 1 moderately disturbed, 2 disturbed."""
    return np.where(dst > _DST_MODERATE, 0, np.where(dst > _DST_DISTURBED, 1, 2)).astype(np.intp)


def _mlt_index(mlt: NDArray[np.float64]) -> NDArray[np.intp]:
    """Map MLT in hours to the nearest 2-h bin, wrapping 24 h to bin 0."""
    return np.round(np.mod(mlt, 24.0) / _MLT_STEP_H).astype(np.intp) % _N_MLT_BINS


def _l_index(L: NDArray[np.float64]) -> NDArray[np.intp]:
    """Map L to the nearest bin of the 1 to 6 grid, clamping values outside it."""
    clamped = np.clip(L, _L_MIN, _L_MAX)
    return np.round((clamped - _L_MIN) / _L_STEP).astype(np.intp)


def _snap_energy(energy: float, model_energies: NDArray[np.float64]) -> int:
    """Return the index of the model channel closest to ``energy`` (keV).

    Warns:
        UserWarning: If ``energy`` differs from the nearest channel by more
            than 50%.
    """
    idx = int(np.argmin(np.abs(energy - model_energies)))
    closest = model_energies[idx]

    if abs(energy - closest) > _ENERGY_SNAP_REL_TOLERANCE * closest:
        msg = (
            f"Requested energy {energy} keV is not close to any Zhao et al. (2018) model channel; "
            f"using the nearest channel at {closest:g} keV "
            f"({abs(energy - closest) / closest:.0%} relative difference). "
            f"Model channels are: {model_energies.tolist()} keV."
        )
        warnings.warn(msg, stacklevel=3)

    return idx


def _check_shapes(
    pa: NDArray[np.float64],
    times: NDArray[np.float64],
    L: NDArray[np.float64],
    MLT: NDArray[np.float64],
    energies: NDArray[np.float64],
) -> None:
    n_times = len(times)

    if pa.ndim != 2:
        msg = f"Expected 'pa' to be 2D (n_times, n_pitch_angles). Got shape: {pa.shape}"
        raise ValueError(msg)

    if pa.shape[0] != n_times:
        msg = (
            f"Shape mismatch between 'pa' and 'times'. "
            f"Expected pa.shape[0] == {n_times} (len(times)). Got: {pa.shape[0]}"
        )
        raise ValueError(msg)

    for name, arr in (("L", L), ("MLT", MLT)):
        if arr.ndim != 1 or arr.shape[0] != n_times:
            msg = f"Expected '{name}' to have shape ({n_times},) (len(times)). Got shape: {arr.shape}"
            raise ValueError(msg)

    if energies.ndim != 1:
        msg = f"Expected 'energies' to be 1D (n_energy_channels). Got shape: {energies.shape}"
        raise ValueError(msg)
