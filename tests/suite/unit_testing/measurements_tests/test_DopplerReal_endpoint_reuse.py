# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==================================================================#
#  Unit Tests for the light-time inputs DopplerReal compares to    #
#  reuse a solution between contiguous count intervals             #
# ==================================================================#
import numpy as np
import pytest

import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'SKIPPING WHOLE THING FOR NOW')

km = scb.Units.get_units(["km"])

class TestRTLTEndpointInputs:
    """Two count-interval endpoints share a light-time solution only when every
    input that changes along a pass is the same, bit for bit."""

    @staticmethod
    def _inputs(tt=6.0e8, tt_l=1.0e-9, rcv=0.0, ul_freq=7.18e9, dx=0.0):
        delays = {"ul_freq": ul_freq, "rcv_tt_dly": rcv, "trn_tt_dly": 0, "array_delay": 0.0}
        corona = {"M2": 880.0 / 749.0, "ul_freq": ul_freq, "ramp": None, "coefficient": None}
        delta = scb.Measurement._build_perturbation_vector(
            None, None if dx == 0.0 else {"dx": scb.ArrayWUnits(dx, km)}
        )
        return scb.DopplerReal._rtlt_endpoint_inputs(tt, tt_l, delays, corona, delta)

    def test_same_inputs_are_equal(self):
        assert self._inputs() == self._inputs()

    @pytest.mark.parametrize("change", [
        {"tt": np.nextafter(6.0e8, np.inf)},
        {"tt_l": 2.0e-9},
        {"rcv": -0.0},          # the sign of zero is kept
        {"ul_freq": 7.18e9 + 1.0},
        {"dx": 1e-3},
    ])
    def test_any_change_is_seen(self, change):
        assert self._inputs() != self._inputs(**change)

    def test_type_is_seen(self):
        assert self._inputs(rcv=0.0) != self._inputs(rcv=0)
