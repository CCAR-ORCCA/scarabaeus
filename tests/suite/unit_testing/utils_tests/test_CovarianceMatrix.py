# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =============================================#
#  Unit Tests for the CovarianceMatrix class  #
# =============================================#
import scarabaeus as scb

import numpy as np
import pytest
from pathlib import Path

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
    pytest.skip()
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


class TestInUnits:
    """The covariance in the units of its state elements."""

    @staticmethod
    def _covariance(pos_sigma, vel_sigma, rho=0.5):
        corr = [scb.ArrayWUnits(rho, None)]
        return scb.CovarianceMatrix(
            [pos_sigma, vel_sigma], epoch=700000000, from_list=True, corr_factors=corr
        )

    def test_variances_are_converted_and_correlations_kept(self):
        """A position sigma in m and a velocity sigma in m/s come out in km
        and km/s, and the correlation between them is the same."""
        m = scb.Units.get_units("m")
        cov = self._covariance(scb.ArrayWUnits(5000.0, m), scb.ArrayWUnits(2.0, m / sec))

        converted = cov.in_units([km, km / sec])

        P = converted.to_array()
        np.testing.assert_allclose(np.sqrt(np.diag(P)), [5.0, 2e-3], rtol=1e-14)
        assert P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]) == pytest.approx(0.5, rel=1e-14)
        assert converted.matrix[0][0].units == km**2
        assert converted.matrix[0][1].units == km**2 / sec
        assert converted.epoch == cov.epoch

    def test_bare_numbers_are_read_in_the_state_units(self):
        """Dimensionless sigmas, and sigmas already in the state units, leave
        the covariance as it is."""
        unitless = self._covariance(scb.ArrayWUnits(5.0, None), scb.ArrayWUnits(2.0, None))
        assert unitless.in_units([km, km / sec]) is unitless
        mixed = self._covariance(scb.ArrayWUnits(5.0, None), scb.ArrayWUnits(2.0, km / sec))
        assert mixed.in_units([km, km / sec]) is mixed

    def test_other_dimensions_are_refused(self):
        """A velocity sigma in km cannot be a velocity variance."""
        cov = self._covariance(scb.ArrayWUnits(5.0, km), scb.ArrayWUnits(2.0, km))
        with pytest.raises(scb.CovarianceMatrix.CovarianceUnitsError, match="Variance 1"):
            cov.in_units([km, km / sec])

    def test_one_unit_per_row(self):
        """The units must match the matrix's size."""
        cov = self._covariance(scb.ArrayWUnits(5.0, km), scb.ArrayWUnits(2.0, km / sec))
        with pytest.raises(scb.CovarianceMatrix.CovarianceUnitsError, match="2x2"):
            cov.in_units([km])

@pytest.mark.skip(reason = 'NEEDS UPDATES')
class TestInFrameOf:
    """The covariance with each body's position and velocity in the frame of
    its state."""

    PCK = str(Path(__file__).resolve().parents[4] / "data/kernels/locked/pck/pck00010.tpc")
    ET = 700000000.0
    # Position, velocity and a parameter, all with different sigmas
    SIGMAS = [1.0, 2.0, 3.0, 1e-3, 2e-3, 3e-3, 0.5]

    @pytest.fixture(autouse=True)
    def iau_frames(self):
        # Unloaded after, so the session's kernels are left as they were
        import spiceypy as spice
        spice.furnsh(self.PCK)
        yield
        spice.unload(self.PCK)

    @classmethod
    def _state(cls, position=(7000.0, 0.0, 0.0), velocity=(0.0, 7.5, 0.0), with_velocity=True):
        earth = scb.CelestialBody.from_constants("Earth")
        sc = scb.Spacecraft("ORCCA", -1234, tot_mass=scb.ArrayWUnits(1500.0, scb.Units.get_units("kg")))
        J2000 = scb.Frame("J2000")
        definition = scb.StateDefinition().position(sc, scb.ArrayWFrame(np.array(position), km, J2000))
        if with_velocity:
            definition = definition.velocity(sc, scb.ArrayWFrame(np.array(velocity), km / sec, J2000))
        definition = definition.param(
            "gm", earth, scb.ArrayWFrame(scb.ArrayWUnits(398600.4418, km**3 / sec**2), None),
            dynamics="static",
        )
        return scb.StateArray(scb.EpochArray(cls.ET, sys="TDB"), earth, state=definition)

    @classmethod
    def _covariance(cls, frame, sigmas=None):
        sigmas = cls.SIGMAS if sigmas is None else sigmas
        # Every element correlated with the next, so the off-diagonal blocks move too
        n = len(sigmas)
        corr = [scb.ArrayWUnits(0.3 if j == i + 1 else 0.0, None) for i in range(n) for j in range(i + 1, n)]
        return scb.CovarianceMatrix(
            [scb.ArrayWUnits(s, None) for s in sigmas], cls.ET, frame=frame,
            from_list=True, corr_factors=corr,
        )

    def test_same_frame_is_left_alone(self):
        """A covariance already in the state's frame is returned as it is."""
        cov = self._covariance("J2000")
        assert cov.in_frame_of(self._state()) is cov

    @pytest.mark.parametrize("frame", ["ECLIPJ2000", "IAU_EARTH"])
    def test_spice_frame_is_transformed(self, frame):
        """Position and velocity go to J2000 with the 6x6 state transformation,
        whose rate block carries a rotating frame's rotation into the
        velocity; the parameter's row and column follow the transformation."""
        import spiceypy as spice
        cov = self._covariance(frame)

        converted = cov.in_frame_of(self._state())

        J = np.eye(7)
        J[:6, :6] = spice.sxform(frame, "J2000", self.ET)
        np.testing.assert_allclose(converted.to_array(), J @ cov.to_array() @ J.T, rtol=1e-12, atol=1e-18)
        assert converted.frame == "J2000"
        assert converted.epoch == cov.epoch
        if frame == "IAU_EARTH":
            # The rate block is not zero: the velocity takes the position's sigma
            assert not np.allclose(J[3:, :3], 0.0)

    def test_rtn_is_rotated_with_the_orbit_axes(self):
        """For an orbit along +y moving along -x, radial is +y and transverse
        is -x: a radial sigma lands on y and a transverse one on x."""
        cov = self._covariance("RTN", sigmas=[1.0, 10.0, 100.0, 1e-3, 1e-2, 1e-1, 0.5])
        state = self._state(position=(0.0, 7000.0, 0.0), velocity=(-7.5, 0.0, 0.0))

        P = cov.in_frame_of(state).to_array()

        np.testing.assert_allclose(np.sqrt(np.diag(P)), [10.0, 1.0, 100.0, 1e-2, 1e-3, 1e-1, 0.5], rtol=1e-12)
        # The radial-transverse correlation, between y and -x now
        assert P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]) == pytest.approx(-0.3, rel=1e-12)

    def test_rtn_needs_position_and_velocity(self):
        """RTN axes cannot be built for a body without a velocity in the state."""
        cov = self._covariance("RTN", sigmas=[1.0, 2.0, 3.0, 0.5])
        with pytest.raises(scb.CovarianceMatrix.CovarianceFrameError, match="ORCCA has no velocity"):
            cov.in_frame_of(self._state(with_velocity=False))

    def test_unknown_frame_is_refused(self):
        """A frame that is neither RTN nor known to SPICE is reported."""
        cov = self._covariance("NOT_A_FRAME")
        with pytest.raises(scb.CovarianceMatrix.CovarianceFrameError, match="NOT_A_FRAME"):
            cov.in_frame_of(self._state())
