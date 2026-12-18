import numpy as np
import pytest

import scarabaeus
from scarabaeus import rust
from scarabaeus.rust import SphericalHarmonicsCore

@pytest.fixture
def harmonics():
    """ 4x4 ~Earth radius. """
    return SphericalHarmonicsCore(4, 6400)

# region Binding and Construction
class TestExposure:
    def test_name(self, harmonics):
        """ Make sure the name is correct in the package. """
        assert type(harmonics).__name__ == 'SphericalHarmonicsCore'

    def test_in_module(self):
        """ Check that it's exported to the python side. """
        assert hasattr(rust, 'SphericalHarmonicsCore')