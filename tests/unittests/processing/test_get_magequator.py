# SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Bernhard Haas
#
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timezone

import el_paso as ep
import numpy as np
import pytest
from astropy import units as u
from el_paso.processing.magnetic_field_utils import (
    IrbemInput,
    IrbemOptions,
    MagneticField,
    construct_maginput,
    get_magequator,
)


@pytest.mark.minimal
@pytest.mark.standard
def test_get_magequator_returns_xgsm_eq_consistent_with_r_eq_and_mlt_eq() -> None:
    """xGSM_Eq is the GSM position of the equator crossing, so its norm is R_Eq and its angle MLT_Eq."""
    times = [datetime(2015, 3, 17, h, tzinfo=timezone.utc) for h in (0, 6, 12)]
    time_var = ep.Variable(original_unit=ep.units.posixtime, data=np.array([t.timestamp() for t in times]))
    xgeo_var = ep.Variable(
        original_unit=ep.units.RE,
        data=np.array([[4.0, 1.0, 0.5], [-3.0, 3.0, -0.3], [0.5, -5.0, 0.2]]),
    )
    irbem_input = IrbemInput(
        magnetic_field=MagneticField.Dip,
        maginput=construct_maginput(time_var, MagneticField.Dip),
        irbem_options=IrbemOptions(),
        num_cores=1,
    )

    result = get_magequator(xgeo_var, time_var, irbem_input)

    x_gsm = result["xGSM_Eq_Dip"].get_data(ep.units.RE)
    assert x_gsm.shape == (3, 3)
    np.testing.assert_allclose(np.linalg.norm(x_gsm, axis=1), result["R_Eq_Dip"].get_data(ep.units.RE))
    mlt_from_xgsm = (np.arctan2(x_gsm[:, 1], x_gsm[:, 0]) * 12 / np.pi + 12) % 24
    np.testing.assert_allclose(mlt_from_xgsm, result["MLT_Eq_Dip"].get_data(u.hour))
