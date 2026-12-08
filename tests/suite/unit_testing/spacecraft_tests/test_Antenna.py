# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ====================================#
#  Unit Tests for the Antenna class  #
# ====================================#

import scarabaeus as scb

import numpy as np
import pytest

# --------------------#
# region    Fixtures #
# --------------------#

# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
def test_initialization():
    """
    Verifies that object is constructed correctly.
    """
    name = "unit_test_antenna"
    test_antenna = scb.Antenna(name, turn_ratio=880.0 / 749.0, spice_id=-9902)

    assert test_antenna.name == name
    assert test_antenna._turn_ratio == 880.0 / 749.0
    assert test_antenna.spice_id == -9902
    assert test_antenna.phase_center_offset is None


def test_phase_center_offset():
    """
    Stored in km, returned as a copy, and validated on assignment.
    """
    km, m = scb.Units.get_units(["km", "m"])
    antenna = scb.Antenna("unit_test_pco_antenna", phase_center_offset=[1e-3, -2e-3, 3e-3],
                          spice_id=-9903)
    offset = antenna.phase_center_offset
    assert offset.units == km
    np.testing.assert_array_equal(offset.values, [1e-3, -2e-3, 3e-3])

    # The property hands out a copy
    offset.values[0] = 5.
    assert antenna.phase_center_offset.values[0] == 1e-3

    # Any length unit is converted to km
    antenna.phase_center_offset = scb.ArrayWUnits(np.array([1., 2., 3.]), m)
    np.testing.assert_allclose(antenna.phase_center_offset.values, [1e-3, 2e-3, 3e-3])

    # Wrong shape or non-finite components are refused
    for bad in ([1., 2.], [[1., 2., 3.]], [1., np.inf, 0.], [np.nan, 0., 0.]):
        with pytest.raises(ValueError):
            antenna.phase_center_offset = bad

    antenna.phase_center_offset = None
    assert antenna.phase_center_offset is None
