# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =============================================#
#  Unit Tests for the YarkovskyEffect class   #
# =============================================#
# YarkovskyEffect models the semi-empirical along-track Yarkovsky
# acceleration, scaled by a fitted A2 parameter carried in the state. It is
# fully state-driven (no SPICE calls), so these tests construct synthetic
# states directly rather than going through a propagator.

import scarabaeus as scb
import numpy as np
import pytest
from types import SimpleNamespace

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, sec = scb.Units.get_units(["km", "sec"])
J2000 = scb.Frame("J2000")

AU_KM = 1.495978707e8


# --------------------#
# region    Fixtures #
# --------------------#
@pytest.fixture
def body():
    return SimpleNamespace(spice_id=-999001)


@pytest.fixture
def active_state(body):
    """A minimal current_state with position/velocity/A2 for an active body."""
    return {
        ("A2_yark", body.spice_id): 2.5e-14,
        ("velocity", body.spice_id): np.array([0.0, 7.5, 0.0]),
    }


# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
class TestInitialization:
    def test_defaults_and_explicit_r0(self):
        """Verifies attribute assignment and the default vs. explicit r0."""
        default_model = scb.YarkovskyEffect(J2000)
        assert default_model.ref_frame is J2000
        assert default_model.param_name == "A2_yark"
        assert default_model.yarkovsky_bodies == set()
        assert default_model._r0_km == pytest.approx(AU_KM)

        r0 = scb.ArrayWUnits(2.0 * AU_KM, km)
        custom_model = scb.YarkovskyEffect(J2000, param_name="A2_custom", r0=r0)
        assert custom_model.param_name == "A2_custom"
        assert custom_model._r0_km == pytest.approx(2.0 * AU_KM)


class TestStateAccessors:
    def test_is_active(self, body):
        """A body is active when its A2 parameter is in current_state, or when
        forced via yarkovsky_bodies; never when spice_id is None."""
        model = scb.YarkovskyEffect(J2000)

        assert model._is_active(None, {}) is False
        assert model._is_active(body.spice_id, {}) is False

        active_by_state = {("A2_yark", body.spice_id): 1.0e-14}
        assert model._is_active(body.spice_id, active_by_state) is True

        model.yarkovsky_bodies.add(body.spice_id)
        assert model._is_active(body.spice_id, {}) is True

    def test_get_a2(self, body):
        """Returns 0.0 when spice_id is None or the body isn't active;
        otherwise reads the state entry, unwrapping a .values attribute."""
        model = scb.YarkovskyEffect(J2000)
        no_id_body = SimpleNamespace(spice_id=None)

        assert model._get_A2({}, no_id_body) == 0.0
        assert model._get_A2({}, body) == 0.0  # not active

        plain_state = {("A2_yark", body.spice_id): 3.0e-14}
        assert model._get_A2(plain_state, body) == pytest.approx(3.0e-14)

        wrapped_state = {
            ("A2_yark", body.spice_id): scb.ArrayWUnits(4.0e-14, km / sec**2)
        }
        assert model._get_A2(wrapped_state, body) == pytest.approx(4.0e-14)

    def test_get_velocity(self, body):
        """Raises when spice_id is None or the velocity entry is missing;
        otherwise returns the array, unwrapping a .values attribute."""
        model = scb.YarkovskyEffect(J2000)
        no_id_body = SimpleNamespace(spice_id=None)

        with pytest.raises(ValueError, match="no 'spice_id'"):
            model._get_velocity({}, no_id_body)

        with pytest.raises(ValueError, match="missing velocity entry"):
            model._get_velocity({}, body)

        plain_v = np.array([1.0, 2.0, 3.0])
        plain_state = {("velocity", body.spice_id): plain_v}
        assert np.allclose(model._get_velocity(plain_state, body), plain_v)

        wrapped_state = {
            ("velocity", body.spice_id): scb.ArrayWUnits(plain_v, km / sec)
        }
        assert np.allclose(model._get_velocity(wrapped_state, body), plain_v)


class TestComputeAcceleration:
    def test_guard_branches_and_analytic_formula(self, body, active_state):
        """Zero when inactive, at zero position, or at zero velocity; otherwise
        matches the analytic along-track formula."""
        model = scb.YarkovskyEffect(J2000)
        position = np.array([AU_KM, 0.0, 0.0])

        assert np.allclose(model.compute_acceleration(position, {}, 0.0, body), 0.0)

        assert np.allclose(
            model.compute_acceleration(np.zeros(3), active_state, 0.0, body), 0.0
        )

        zero_v_state = dict(active_state)
        zero_v_state[("velocity", body.spice_id)] = np.zeros(3)
        assert np.allclose(
            model.compute_acceleration(position, zero_v_state, 0.0, body), 0.0
        )

        acc = model.compute_acceleration(position, active_state, 0.0, body)
        v_vec = active_state[("velocity", body.spice_id)]
        A2 = active_state[("A2_yark", body.spice_id)]
        r = np.linalg.norm(position)
        expected = A2 * (model._r0_km / r) ** 2 * (v_vec / np.linalg.norm(v_vec))
        assert np.allclose(acc, expected)


class TestPartials:
    def test_by_a2_yark(self, body, active_state):
        """Same guard branches as compute_acceleration, including a caught
        velocity-lookup error; otherwise matches the analytic partial."""
        model = scb.YarkovskyEffect(J2000)
        position = np.array([AU_KM, 0.0, 0.0])

        assert np.allclose(
            model._compute_partial_by_A2_yark(position, {}, 0.0, body), 0.0
        )
        assert np.allclose(
            model._compute_partial_by_A2_yark(np.zeros(3), active_state, 0.0, body), 0.0
        )

        # active, but velocity entry missing -> _get_velocity raises, caught -> zeros
        no_velocity_state = {("A2_yark", body.spice_id): active_state[("A2_yark", body.spice_id)]}
        assert np.allclose(
            model._compute_partial_by_A2_yark(position, no_velocity_state, 0.0, body), 0.0
        )

        zero_v_state = dict(active_state)
        zero_v_state[("velocity", body.spice_id)] = np.zeros(3)
        assert np.allclose(
            model._compute_partial_by_A2_yark(position, zero_v_state, 0.0, body), 0.0
        )

        partial = model._compute_partial_by_A2_yark(position, active_state, 0.0, body)
        v_vec = active_state[("velocity", body.spice_id)]
        r = np.linalg.norm(position)
        expected = (model._r0_km / r) ** 2 * (v_vec / np.linalg.norm(v_vec))
        assert np.allclose(partial, expected)

    def test_by_position(self, body, active_state):
        """Same guard branches; the analytic partial matches a finite
        difference of compute_acceleration."""
        model = scb.YarkovskyEffect(J2000)
        position = np.array([AU_KM, 0.0, 0.0])

        assert np.allclose(
            model._compute_partial_by_position(position, {}, 0.0, body), np.zeros((3, 3))
        )
        assert np.allclose(
            model._compute_partial_by_position(np.zeros(3), active_state, 0.0, body),
            np.zeros((3, 3)),
        )

        no_velocity_state = {("A2_yark", body.spice_id): active_state[("A2_yark", body.spice_id)]}
        assert np.allclose(
            model._compute_partial_by_position(position, no_velocity_state, 0.0, body),
            np.zeros((3, 3)),
        )

        zero_v_state = dict(active_state)
        zero_v_state[("velocity", body.spice_id)] = np.zeros(3)
        assert np.allclose(
            model._compute_partial_by_position(position, zero_v_state, 0.0, body),
            np.zeros((3, 3)),
        )

        analytic = model._compute_partial_by_position(position, active_state, 0.0, body)

        step = 1.0e-3
        fd = np.zeros((3, 3))
        for i in range(3):
            dp = np.zeros(3)
            dp[i] = step
            a_plus = model.compute_acceleration(position + dp, active_state, 0.0, body)
            a_minus = model.compute_acceleration(position - dp, active_state, 0.0, body)
            fd[:, i] = (a_plus - a_minus) / (2 * step)
        assert np.allclose(analytic, fd, rtol=1e-5, atol=1e-12)

    def test_by_velocity(self, body, active_state):
        """Same guard branches; the analytic partial matches a finite
        difference of compute_acceleration."""
        model = scb.YarkovskyEffect(J2000)
        position = np.array([AU_KM, 0.0, 0.0])

        assert np.allclose(
            model._compute_partial_by_velocity(position, {}, 0.0, body), np.zeros((3, 3))
        )
        assert np.allclose(
            model._compute_partial_by_velocity(np.zeros(3), active_state, 0.0, body),
            np.zeros((3, 3)),
        )

        no_velocity_state = {("A2_yark", body.spice_id): active_state[("A2_yark", body.spice_id)]}
        assert np.allclose(
            model._compute_partial_by_velocity(position, no_velocity_state, 0.0, body),
            np.zeros((3, 3)),
        )

        zero_v_state = dict(active_state)
        zero_v_state[("velocity", body.spice_id)] = np.zeros(3)
        assert np.allclose(
            model._compute_partial_by_velocity(position, zero_v_state, 0.0, body),
            np.zeros((3, 3)),
        )

        analytic = model._compute_partial_by_velocity(position, active_state, 0.0, body)

        step = 1.0e-6
        v0 = active_state[("velocity", body.spice_id)]
        fd = np.zeros((3, 3))
        for i in range(3):
            dv = np.zeros(3)
            dv[i] = step
            state_plus = dict(active_state)
            state_plus[("velocity", body.spice_id)] = v0 + dv
            state_minus = dict(active_state)
            state_minus[("velocity", body.spice_id)] = v0 - dv
            a_plus = model.compute_acceleration(position, state_plus, 0.0, body)
            a_minus = model.compute_acceleration(position, state_minus, 0.0, body)
            fd[:, i] = (a_plus - a_minus) / (2 * step)
        assert np.allclose(analytic, fd, rtol=1e-5, atol=1e-12)

# endregion Tests #
# --------------#