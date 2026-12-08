# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =============================================#
#  Unit Tests for the CovarianceMatrix class  #
# =============================================#
import scarabaeus as scb

import numpy as np
import pytest

km, sec = scb.Units.get_units(["km", "sec"])

# --------------------#
# region    Fixtures #
# --------------------#

# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
def test_initialization():
    """A diagonal covariance built from_list=True stores sigma**2 on the
    diagonal and zeros off-diagonal, tagged with the given epoch/frame."""
    pos_sigma = scb.ArrayWUnits(5, km)
    vel_sigma = scb.ArrayWUnits(2, km / sec)
    sigma_list = [pos_sigma, pos_sigma, pos_sigma, vel_sigma, vel_sigma, vel_sigma]

    cov = scb.CovarianceMatrix(sigma_list, epoch=700000000, frame="J2000", from_list=True)

    assert cov.epoch == 700000000
    assert cov.frame == "J2000"

    array = cov.to_array()
    assert array.shape == (6, 6)
    expected_diag = np.array([25.0, 25.0, 25.0, 4.0, 4.0, 4.0])
    np.testing.assert_allclose(np.diag(array), expected_diag)
    np.testing.assert_allclose(array - np.diag(np.diag(array)), np.zeros((6, 6)))

    np.testing.assert_allclose(cov.get_standard_deviations(), [5.0, 5.0, 5.0, 2.0, 2.0, 2.0])
