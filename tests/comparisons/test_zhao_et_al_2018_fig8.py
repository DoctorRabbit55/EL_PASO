# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

"""Visual validation: reproduce Fig. 8 of Zhao et al. (2018), https://doi.org/10.1029/2018JA025277.

Fig. 8 shows the model PADs of ~105 keV (black), 235 keV (blue) and 460 keV (red) electrons at
L = 1.4, 2.4 and 3.4 and MLT = 0, 6, 12 and 18 during quiet times (Dst > -20 nT), plotted as
log10(f) + 1. Compare the saved figure with the paper by eye. The features to look for are:

- L = 1.4: 90-deg-minimum PADs, with a deeper minimum at higher energy (almost none at 105 keV).
- L = 2.4: 90-deg-peaked PADs that are steeper at higher energy.
- L = 3.4: cap PADs, with a wider cap at higher energy.
"""

from datetime import datetime, timezone
from pathlib import Path

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u
from el_paso.processing.models import get_pa_distribution_zhao_et_al_2018
from matplotlib import pyplot as plt

_L_SHELLS = (1.4, 2.4, 3.4)
_MLTS = (0.0, 6.0, 12.0, 18.0)
_ENERGIES_KEV = {105.0: "black", 235.0: "tab:blue", 460.0: "red"}
_QUIET_DST_NT = 0.0
_PA_DEG = np.arange(0.0, 180.5, 1.0)


def _model_pads() -> np.ndarray:
    """Evaluate the model on the Fig. 8 grid.

    Returns:
        The C0-normalized PADs f(alpha) with shape (L, MLT, energy, pitch angle).
    """
    L, MLT = (grid.ravel() for grid in np.meshgrid(_L_SHELLS, _MLTS, indexing="ij"))
    n_times = len(L)

    start = datetime(2017, 3, 1, tzinfo=timezone.utc).timestamp()
    time_var = ep.Variable(data=start + 60.0 * np.arange(n_times), original_unit=ep.units.posixtime)
    pa = np.tile(np.radians(_PA_DEG), (n_times, 1))

    shape = get_pa_distribution_zhao_et_al_2018(time_var, pa, L, MLT, np.array(list(_ENERGIES_KEV)))

    # The model returns f / (4 pi); the paper plots f itself.
    return (shape * 4 * np.pi).reshape(len(_L_SHELLS), len(_MLTS), len(_ENERGIES_KEV), len(_PA_DEG))


@pytest.mark.visual
def test_zhao_et_al_2018_fig8(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fig. 8 is for quiet times, so a constant quiet Dst replaces the download.
    def quiet_dst(*_args: object, **_kwargs: object) -> dict[str, ep.Variable]:
        n_times = len(_L_SHELLS) * len(_MLTS)
        return {"Dst": ep.Variable(data=np.full(n_times, _QUIET_DST_NT), original_unit=u.nT)}

    monkeypatch.setattr(ep, "load_indices_solar_wind_parameters", quiet_dst)

    pads = _model_pads()
    assert np.all(np.isfinite(pads))

    fig, axes = plt.subplots(len(_L_SHELLS), len(_MLTS), figsize=(12, 8), sharex=True, sharey=True)
    panel_rows = "abc"

    for il, L in enumerate(_L_SHELLS):
        for im, mlt in enumerate(_MLTS):
            ax = axes[il, im]
            for ie, color in enumerate(_ENERGIES_KEV.values()):
                with np.errstate(divide="ignore"):
                    ax.plot(_PA_DEG, np.log10(pads[il, im, ie]) + 1, color=color, lw=1.5)

            ax.text(3, 1.32, f"({panel_rows[il]}{im + 1}) MLT={mlt:.0f}", fontsize=10)
            ax.set_xlim(0, 180)
            ax.set_ylim(0.2, 1.4)
            ax.set_xticks([0, 45, 90, 135, 180])
            if im == 0:
                ax.set_ylabel(f"L={L}", rotation=0, labelpad=25, fontsize=11)

    energy_labels = ", ".join(f"{e:.0f}" for e in _ENERGIES_KEV)
    fig.suptitle(
        f"Zhao et al. (2018) Fig. 8 reproduction: E(keV) = {energy_labels} (black, blue, red), Dst > -20 nT, "
        "log10(f) + 1 vs. PA"
    )
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / "zhao_et_al_2018_fig8.png", dpi=150)
    plt.close(fig)
