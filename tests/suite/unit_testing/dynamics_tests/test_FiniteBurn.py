# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =======================================#
#  Unit Tests for the FiniteBurn class  #
# =======================================#
import scarabaeus as scb
from scarabaeus.units.ArrayWUnits import ArrayWUnits as awu
import pytest
import numpy as np

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, kg, sec, N = scb.Units.get_units(["km", "kg", "sec", "N"])
J2000 = scb.Frame("J2000")


# --------------------#
# region    Fixtures #
# --------------------#
# setup
@pytest.fixture
def epoch():
    """Epoch to define state."""
    return scb.EpochArray("2000 JAN 01 12:00:00.000", "TDB")


@pytest.fixture
def origin():
    """Origin body to define state."""
    return scb.CelestialBody.from_constants("Earth")


@pytest.fixture
def sc_area():
    return awu(1e-06, km**2)


@pytest.fixture
def sc_ref_coeff():
    return 1.5


# construction
@pytest.fixture
def sc(sc_area, sc_ref_coeff):
    """Define spacecraft."""
    return scb.Spacecraft("ORCCA", -1234, area=sc_area, ref_coeff=sc_ref_coeff)


@pytest.fixture
def state(epoch, origin, sc):
    """Define StateArray object."""
    pos_0 = scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000)
    vel_0 = scb.ArrayWFrame(np.array([0.0, 70.0, 0.0]), km / sec, J2000)

    return scb.StateArray(epoch, origin, state=scb.StateDefinition()
                                                .position(sc, pos_0)
                                                .velocity(sc, vel_0),)


@pytest.fixture
def maneuver(epoch, origin):
    """
    Define maneuver.

    thrust is given as a full 7-element (already-degree-6) coefficient
    array rather than a scalar, so that the Maneuver.thrust setter's
    non-padding branch is exercised here.
    """
    thrust = scb.ArrayWUnits(np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), N)
    mass_flow = scb.ArrayWUnits(3e-4, kg / sec)
    start_time = epoch
    end_time = epoch + scb.ArrayWUnits((60 * 24 * 60 * 60), sec)
    ux = scb.ArrayWUnits(1, None)
    uy = scb.ArrayWUnits(0, None)
    uz = scb.ArrayWUnits(0, None)

    return scb.Maneuver(thrust, mass_flow, start_time, end_time, ux, uy, uz)


@pytest.fixture
def massive_sc(sc_area, sc_ref_coeff):
    """Spacecraft with the mass the burn acceleration divides by."""
    return scb.Spacecraft(
        "ORCCA", -1234, awu(1000.0, kg), area=sc_area, ref_coeff=sc_ref_coeff
    )


# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
def test_initialization(sc, maneuver, state):
    """
    Verifies that object is constructed correctly, including the
    Maneuver.thrust setter's non-padding branch (already-7-element
    input): a constant-thrust polynomial [0.5, 0, 0, 0, 0, 0, 0] is
    stored in descending order with the constant term at index 6.
    """
    # intialize
    finite_burn = scb.FiniteBurn(sc, J2000, maneuver)

    # ensure correct properties
    assert finite_burn.maneuver == maneuver
    assert finite_burn._spacecraft == sc
    assert finite_burn._ref_frame == J2000

    # thrust setter's non-padding branch: descending storage, constant at index 6
    assert np.allclose(maneuver.thrust.values, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0005])


def test_evaluate_polynomial(sc, maneuver, state):
    """
    Verifies _evaluate_polynomial returns:
      - the input ArrayWUnits unchanged for a scalar (size=1),
      - the correct polynomial value for a 7-element coefficient array
        (descending order: [c6, c5, ..., c0] → y = c6*t^6 + ... + c1*t + c0),
      - a ValueError for any other input size.
    """
    fb = scb.FiniteBurn(sc, J2000, maneuver)

    # Scalar: returned as-is
    scalar = awu(5.0, N)
    result = fb._evaluate_polynomial(scalar, t=10.0)
    assert result is scalar

    # Descending [1, 2, 3, 0, 0, 0, 0] → c6=1, c5=2, c4=3, rest 0
    # y = t^6 + 2*t^5 + 3*t^4; at t=2 → 64 + 64 + 48 = 176
    poly = awu(np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0]), N)
    result = fb._evaluate_polynomial(poly, t=2.0)
    assert np.isclose(float(result.values), 176.0)

    # At t=0 only the constant term (index 6, here 0.0) contributes
    result_t0 = fb._evaluate_polynomial(poly, t=0.0)
    assert np.isclose(float(result_t0.values), 0.0)

    # Units are carried through
    assert result.units == N

    # Invalid size raises ValueError
    bad = awu(np.array([1.0, 2.0, 3.0]), N)
    with pytest.raises(ValueError):
        fb._evaluate_polynomial(bad, t=1.0)


def test_estimable_parameter_names(sc, maneuver):
    """
    Verifies that the estimable parameters are listed by base name, the u_vec
    pointing state included, and that an indexed solve-for maps onto one.
    """
    fb = scb.FiniteBurn(sc, J2000, maneuver)

    assert set(fb.estimable_parameter_names) == {"k_thrust", "dRA", "dDEC", "u_vec"}
    for name in ("k_thrust2", "dRA2", "dDEC2", "u_vec2"):
        assert fb._base_param_name(name) in fb.estimable_parameter_names


class TestCVNFrame:
    """
    The thrust direction given in the co-normal / velocity / normal frame of
    the orbit about the propagation origin, as MONTE's Helio CVN.
    """

    R = np.array([6800.0, 1200.0, 2400.0])
    V = np.array([-1.4, 6.9, 2.1])
    ET = 100.0

    def current_state(self, sc, velocity=None, k_thrust=1.02, dra=0.01, ddec=-0.02):
        sid = sc.spice_id
        return {
            ("velocity", sid): self.V if velocity is None else velocity,
            ("k_thrust", sid): k_thrust,
            ("dRA", sid): dra,
            ("dDEC", sid): ddec,
        }

    def central_difference(self, f, x, h):
        """(3, n) central-difference Jacobian of ``f`` at ``x``."""
        columns = []
        for k in range(len(x)):
            e = np.zeros(len(x))
            e[k] = h
            columns.append((f(x + e) - f(x - e)) / (2.0 * h))
        return np.column_stack(columns)

    @pytest.mark.parametrize(
        "direction, axis", [((1, 0, 0), 0), ((0, 1, 0), 1), ((0, 0, 1), 2)]
    )
    def test_direction_follows_the_triad(self, massive_sc, maneuver, direction, axis):
        """ux, uy, uz point along the co-normal, the velocity and the orbit normal."""
        # Set the non-zero component first: Maneuver rejects a zero-length
        # direction, and setting ux, uy, uz in a fixed order can pass through one.
        components = sorted(zip(("ux", "uy", "uz"), direction), key=lambda c: -c[1])
        for name, value in components:
            setattr(maneuver, name, awu(value, None))
        fb = scb.FiniteBurn(massive_sc, J2000, maneuver, frame="CVN")
        state = self.current_state(massive_sc, k_thrust=1.0, dra=0.0, ddec=0.0)

        a = fb.compute_acceleration(self.R, state, self.ET, massive_sc)
        v_hat = self.V / np.linalg.norm(self.V)
        n_hat = np.cross(self.R, self.V) / np.linalg.norm(np.cross(self.R, self.V))
        expected = np.column_stack([np.cross(v_hat, n_hat), v_hat, n_hat])[:, axis]

        np.testing.assert_allclose(a, 0.0005 / 1000.0 * expected, rtol=1e-12, atol=1e-22)

    def test_inertial_is_the_default(self, massive_sc, maneuver):
        """An inertial burn ignores the velocity and has no state partials."""
        fb = scb.FiniteBurn(massive_sc, J2000, maneuver)
        state = self.current_state(massive_sc)

        assert fb.frame == "inertial" and not fb.depends_on_velocity
        for partial in (fb._compute_partial_by_position, fb._compute_partial_by_velocity):
            assert not partial(self.R, state, self.ET, massive_sc).any()

    def test_frame_name_is_case_insensitive(self, massive_sc, maneuver):
        fb = scb.FiniteBurn(massive_sc, J2000, maneuver, frame="cvn")
        assert fb.frame == "CVN" and fb.depends_on_velocity

    def test_unknown_frame_is_refused(self, massive_sc, maneuver):
        with pytest.raises(scb.FiniteBurn.InvalidThrustFrameError):
            scb.FiniteBurn(massive_sc, J2000, maneuver, frame="RTN")
        assert issubclass(scb.FiniteBurn.InvalidThrustFrameError, ValueError)

    def test_position_partial_matches_finite_differences(self, massive_sc, maneuver):
        fb = scb.FiniteBurn(massive_sc, J2000, maneuver, frame="CVN")
        state = self.current_state(massive_sc)

        J = fb._compute_partial_by_position(self.R, state, self.ET, massive_sc)
        J_fd = self.central_difference(
            lambda r: fb.compute_acceleration(r, state, self.ET, massive_sc), self.R, 1e-2
        )
        np.testing.assert_allclose(J, J_fd, rtol=1e-6, atol=1e-6 * np.abs(J_fd).max())

    def test_velocity_partial_matches_finite_differences(self, massive_sc, maneuver):
        fb = scb.FiniteBurn(massive_sc, J2000, maneuver, frame="CVN")
        state = self.current_state(massive_sc)

        J = fb._compute_partial_by_velocity(self.R, state, self.ET, massive_sc)
        J_fd = self.central_difference(
            lambda v: fb.compute_acceleration(
                self.R, self.current_state(massive_sc, velocity=v), self.ET, massive_sc
            ),
            self.V,
            1e-5,
        )
        np.testing.assert_allclose(J, J_fd, rtol=1e-6, atol=1e-6 * np.abs(J_fd).max())

    def test_burn_parameter_partials_match_finite_differences(self, massive_sc, maneuver):
        """k_thrust, dRA and dDEC act on the direction before it is rotated."""
        fb = scb.FiniteBurn(massive_sc, J2000, maneuver, frame="CVN")
        x0 = np.array([1.02, 0.01, -0.02])

        def acceleration(x):
            state = self.current_state(massive_sc, k_thrust=x[0], dra=x[1], ddec=x[2])
            return fb.compute_acceleration(self.R, state, self.ET, massive_sc)

        state = self.current_state(massive_sc)
        J = np.column_stack(
            [
                fb._compute_partial_by_k_thrust(self.R, state, self.ET, massive_sc),
                fb._compute_partial_by_ra_dec_bias(self.R, state, self.ET, massive_sc),
            ]
        )
        J_fd = self.central_difference(acceleration, x0, 1e-6)
        np.testing.assert_allclose(J, J_fd, rtol=1e-6, atol=1e-6 * np.abs(J_fd).max())


# NOTE: the rest of this class' methods are tested in integration tests
