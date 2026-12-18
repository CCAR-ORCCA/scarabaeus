import numpy as np
import pytest

import scarabaeus
from scarabaeus import rust
from scarabaeus.rust import PolyhedronHarmonics

# constants for tests
VERTICES = np.array([[0.0, 0.0, 0.0],
                     [1.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0],
                     [0.0, 0.0, 1.0]])

FACES = np.array([[0, 2, 1],
                  [0, 1, 3],
                  [0, 3, 2],
                  [1, 2, 3]])

@pytest.fixture
def poly_harm():
    """ 4 face polyhedron """
    return PolyhedronHarmonics(VERTICES, FACES)

# region Binding and Construction
class TestExposure:
    def test_name(self, poly_harm):
        """ Make sure the name is correct in the package. """
        assert type(poly_harm).__name__ == 'PolyhedronHarmonics'

    def test_in_module(self):
        """ Check that it's exported to the python side. """
        assert hasattr(rust, 'PolyhedronHarmonics')