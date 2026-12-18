import numpy as np
import pytest

import scarabaeus
from scarabaeus import rust
from scarabaeus.rust import IAS15

@pytest.fixture
def integrator():
    """ Integrator with 2BP dynamics """
    def eom(t, y):
        r3 = (y[0]**2 + y[1]**2 + y[2]**2)**1.5
        return [y[3], y[4], y[5], -y[0] / r3, -y[1] / r3, -y[2] / r3]

    return IAS15(1.0, 1e-6, eom)

# region Binding and Construction
class TestExposure:
    def test_name(self, integrator):
        """ Make sure the name is correct in the package. """
        assert type(integrator).__name__ == 'IAS15'

    def test_in_module(self):
        """ Check that it's exported to the python side. """
        assert hasattr(rust, 'IAS15')