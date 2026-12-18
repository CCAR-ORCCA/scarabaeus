import numpy as np
import pytest

import scarabaeus
from scarabaeus import rust
from scarabaeus.rust import NPlateSRPCore

@pytest.fixture
def srp():
    """ 3 plates model """
    areas    = np.array([1.0, 2.0, 0.5])
    diff_ref = np.array([0.1, 0.2, 0.3])
    spec_ref = np.array([0.3, 0.2, 0.1])
    return NPlateSRPCore(1.0e8, areas, diff_ref, 
                         spec_ref, [False, False, True])

# region Binding and Construction
class TestExposure:
    def test_name(self, srp):
        """ Make sure the name is correct in the package. """
        assert type(srp).__name__ == 'NPlateSRPCore'

    def test_in_module(self):
        """ Check that it's exported to the python side. """
        assert hasattr(rust, 'NPlateSRPCore')