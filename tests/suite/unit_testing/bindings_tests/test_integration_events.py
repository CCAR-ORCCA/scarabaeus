import numpy as np
import pytest

import scarabaeus
from scarabaeus import rust
from scarabaeus.rust import IntegrationEvent

@pytest.fixture
def event():
    """ Triggers when x = 0 """
    return IntegrationEvent(lambda t, y: y[0], True, True)

# region Binding and Construction
class TestExposure:
    def test_name(self, event):
        """ Make sure the name is correct in the package. """
        assert type(event).__name__ == 'IntegrationEvent'

    def test_in_module(self):
        """ Check that it's exported to the python side. """
        assert hasattr(rust, 'IntegrationEvent')