# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np
import pytest

import scarabaeus as scb
from scarabaeus import rust
from scarabaeus.units import km, m, sec

@pytest.fixture
def length():
    """ The dimensions of a length. """
    return scb.Dimensions([0, 1, 0, 0])

# region Binding and Construction
class TestExposure:
    def test_name(self, length):
        """ Make sure the name is correct in the package. """
        assert type(length).__name__ == 'Dimensions'

    def test_in_module(self):
        """ Check that it's exported to the python side. """
        assert hasattr(rust, 'Dimensions')
        assert scb.Dimensions is rust.Dimensions

class TestConstruction:
    @pytest.mark.parametrize('powers', [[0, 1, 0, 0], (0, 1, 0, 0), np.array([0, 1, 0, 0])],
                             ids=['list', 'tuple', 'ndarray'])
    def test_accepted_inputs(self, powers, length):
        """ A list, tuple or array of four powers all give the same dimensions. """
        dims = scb.Dimensions(powers)
        assert dims == length
        assert np.array_equal(dims.powers, [0, 1, 0, 0])

    @pytest.mark.parametrize('powers, error', [
        ('not a list',           TypeError),
        ([1, 1, 1],              ValueError),
        (['a', 'b', 'c', 'd'],   TypeError),
    ], ids=['bad type', 'bad shape', 'bad dtype'])
    def test_invalid_powers(self, powers, error):
        """ A wrong type, wrong shape or non-numeric powers raise. """
        with pytest.raises(error):
            scb.Dimensions(powers)

    def test_immutable(self, length):
        """ Powers can't be reassigned. """
        with pytest.raises(AttributeError):
            length.powers = [1, 0, 0, 0]
# endregion

# region Comparison
class TestComparison:
    def test_equal(self, length):
        """ Same powers are equal and hash the same, so they can key a dict or set. """
        other = scb.Dimensions([0, 1, 0, 0])
        assert length == other
        assert hash(length) == hash(other)
        assert len({length, other}) == 1

    def test_not_equal(self, length):
        """ Different powers are not equal. """
        assert length != scb.Dimensions([0, 1, -1, 0])

    def test_non_dimensions(self, length):
        """ Comparing with something that isn't Dimensions is just False, not an error. """
        assert not (length == 'not a dimension')
        assert length != 'not a dimension'

    def test_from_units(self):
        """ Units of the same kind share dimensions, whatever their scale. """
        assert km.dimensions == m.dimensions
        assert km.dimensions != sec.dimensions
# endregion
