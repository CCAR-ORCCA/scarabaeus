# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ================================================#
#  Unit Tests for the FirstOrderGaussMarkov class  #
# ================================================#
import scarabaeus as scb
from scarabaeus.units.ArrayWUnits import ArrayWUnits as awu
import pytest
import os
import subprocess
import sys
import textwrap
import numpy as np

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, kg, sec = scb.Units.get_units(["km", "kg", "sec"])
J2000 = scb.Frame("J2000")

SPICE_ID = -1357
R0 = np.array([6800.0, 1200.0, 2400.0])
V0 = np.array([-1.4, 6.9, 2.1])
A0 = np.array([3e-9, -2e-9, 5e-9])
BETA = np.array([1 / 3600.0, 1 / 1800.0, 1 / 900.0])
RATES = awu(BETA, sec**-1)
EPOCH = 1000.0

# --------------------#
# region    Fixtures  #
# --------------------#


@pytest.fixture
def origin():
    """Origin body to define state."""
    return scb.CelestialBody.from_constants("Earth")


@pytest.fixture
def sc():
    """Spacecraft the empirical acceleration is attached to."""
    return scb.Spacecraft(
        "FOGM_SC", SPICE_ID, awu(100.0, kg), awu(1e-06, km**2), awu(1.5, None)
    )


def framed(origin, sc, frame, **kwargs):
    """Model with its components in ``frame``, body-fixed to the Earth."""
    if frame == "body_fixed":
        kwargs.setdefault("body_fixed_frame", "IAU_EARTH")
    return scb.FirstOrderGaussMarkov(
        origin, sc, J2000, default_beta=RATES, frame=frame, **kwargs
    )


def state_dict(a=A0, v=V0):
    """Propagated state seen by the model: the velocity and the GM state."""
    return {
        ("velocity", SPICE_ID): np.asarray(v, dtype=float),
        ("a_fogm", SPICE_ID): np.asarray(a, dtype=float),
    }


def rtn_basis(r, v):
    """Radial, along-track and cross-track unit vectors, as columns."""
    r_hat = r / np.linalg.norm(r)
    n_hat = np.cross(r, v) / np.linalg.norm(np.cross(r, v))
    return np.column_stack((r_hat, np.cross(n_hat, r_hat), n_hat))


def fd_jacobian(f, x, h):
    """Central-difference Jacobian of ``f`` at ``x``."""
    x = np.asarray(x, dtype=float)
    columns = []
    for i in range(x.size):
        step = np.zeros_like(x)
        step[i] = h
        columns.append((f(x + step) - f(x - step)) / (2.0 * h))
    return np.column_stack(columns)


def relative_error(analytic, numeric):
    """Largest entry-wise difference, scaled by the size of the Jacobian."""
    analytic = np.asarray(analytic, dtype=float)
    numeric = np.asarray(numeric, dtype=float)
    return np.abs(analytic - numeric).max() / np.abs(numeric).max()


# --------------------#
# endregion Fixtures  #
# --------------------#

# --------------------#
# region       Tests  #
# --------------------#


class TestInputUnits:
    def test_any_units_of_the_dimension_are_read(self, origin, sc):
        """The rates are converted to inverse seconds."""
        minute = scb.Units.get_units("min")

        model = scb.FirstOrderGaussMarkov(
            origin, sc, J2000, default_beta=awu(BETA * 60.0, minute**-1)
        )

        np.testing.assert_allclose(
            awu.values_in(model.default_beta, sec**-1), BETA, rtol=1e-15
        )

    def test_one_rate_serves_every_axis(self, origin, sc):
        model = scb.FirstOrderGaussMarkov(
            origin, sc, J2000, default_beta=awu(1 / 3600.0, sec**-1)
        )

        np.testing.assert_array_equal(
            awu.values_in(model.default_beta, sec**-1), np.full(3, 1 / 3600.0)
        )

    def test_rates_are_returned_with_their_units(self, origin, sc):
        rates = scb.FirstOrderGaussMarkov(
            origin, sc, J2000, default_beta=RATES
        ).default_beta

        assert isinstance(rates, awu)
        assert rates.units == sec**-1


class TestDecayRates:
    """The model has no rate of its own: it reads ``beta_fogm`` from the state
    and otherwise the ``default_beta`` it was given."""

    def test_no_rates_without_default(self, origin, sc):
        assert scb.FirstOrderGaussMarkov(origin, sc, J2000).default_beta is None

    def test_transition_without_rates_is_reported(self, origin, sc):
        model = scb.FirstOrderGaussMarkov(origin, sc, J2000)

        with pytest.raises(scb.FirstOrderGaussMarkov.MissingBetaError):
            model._transition(state_dict(), sc, EPOCH, 60.0)

    def test_transition_reads_the_state_rates(self, origin, sc):
        model = scb.FirstOrderGaussMarkov(origin, sc, J2000)
        state = {**state_dict(), ("beta_fogm", SPICE_ID): BETA}

        decay, ddecay = model._transition(state, sc, EPOCH, 600.0)
        np.testing.assert_array_equal(decay, np.exp(-BETA * 600.0))
        np.testing.assert_array_equal(ddecay, -600.0 * np.exp(-BETA * 600.0))
        np.testing.assert_array_equal(model._decay_rates(state, sc, EPOCH), BETA)

    def test_state_rates_take_precedence(self, origin, sc):
        model = scb.FirstOrderGaussMarkov(
            origin, sc, J2000, default_beta=awu(1.0, sec**-1)
        )
        state = {**state_dict(), ("beta_fogm", SPICE_ID): BETA}

        np.testing.assert_array_equal(
            model._transition(state, sc, EPOCH, 600.0)[0],
            np.exp(-BETA * 600.0),
        )

    def test_one_rate_serves_every_axis(self, origin, sc):
        model = scb.FirstOrderGaussMarkov(origin, sc, J2000)
        state = {**state_dict(), ("beta_fogm", SPICE_ID): BETA[:1]}

        np.testing.assert_array_equal(
            model._transition(state, sc, EPOCH, 600.0)[0],
            np.full(3, np.exp(-BETA[0] * 600.0)),
        )
        np.testing.assert_array_equal(
            model._decay_rates(state, sc, EPOCH), np.full(3, BETA[0])
        )


class TestTransition:
    """The closed-form solution a(t) = exp(-B dt) a(t - dt) of the noiseless
    Langevin equation, which the propagator applies in place of integrating
    it."""

    def test_spans_compose(self, origin, sc):
        """Going over dt1 and then dt2 is going over dt1 + dt2."""
        model = framed(origin, sc, "inertial")
        first = model._transition(state_dict(), sc, EPOCH, 700.0)[0]
        second = model._transition(state_dict(), sc, EPOCH, 1800.0)[0]
        np.testing.assert_allclose(
            first * second,
            model._transition(state_dict(), sc, EPOCH, 2500.0)[0],
            rtol=1e-15,
        )

    def test_backward_span_undoes_the_forward_one(self, origin, sc):
        model = framed(origin, sc, "inertial")
        forward = model._transition(state_dict(), sc, EPOCH, 900.0)[0]
        backward = model._transition(state_dict(), sc, EPOCH, -900.0)[0]
        np.testing.assert_allclose(forward * backward, np.ones(3), rtol=1e-15)

    def test_solves_the_decay_rate_equation(self, origin, sc):
        """d/dt of the transition is -B times it, against a central
        difference in dt."""
        model = framed(origin, sc, "inertial")
        h, dt = 1e-2, 1800.0
        rate = (
            model._transition(state_dict(), sc, EPOCH, dt + h)[0]
            - model._transition(state_dict(), sc, EPOCH, dt - h)[0]
        ) / (2 * h)
        decay = model._transition(state_dict(), sc, EPOCH, dt)[0]
        np.testing.assert_allclose(
            rate, -model._decay_rates(state_dict(), sc, EPOCH) * decay, rtol=1e-9
        )

    def test_rate_partial_matches_finite_differences(self, origin, sc):
        model = scb.FirstOrderGaussMarkov(origin, sc, J2000)
        span, h = 1800.0, 1e-9

        def decay(beta):
            state = {**state_dict(), ("beta_fogm", SPICE_ID): beta}
            return model._transition(state, sc, EPOCH, span)[0]

        ddecay = model._transition(
            {**state_dict(), ("beta_fogm", SPICE_ID): BETA}, sc, EPOCH, span
        )[1]
        numeric = np.array([
            (decay(BETA + h * e) - decay(BETA - h * e))[axis] / (2 * h)
            for axis, e in enumerate(np.eye(3))
        ])
        np.testing.assert_allclose(ddecay, numeric, rtol=1e-7)

    @pytest.mark.parametrize(
        "beta, error",
        [
            (BETA, scb.FirstOrderGaussMarkov.BetaUnitsError),
            (awu(BETA, sec), scb.FirstOrderGaussMarkov.BetaUnitsError),
            (awu(BETA[:2], sec**-1), scb.FirstOrderGaussMarkov.BetaSizeError),
        ],
        ids=["bare", "wrong-dimension", "two-components"],
    )
    def test_invalid_rates_are_refused(self, origin, sc, beta, error):
        with pytest.raises(error):
            scb.FirstOrderGaussMarkov(origin, sc, J2000, default_beta=beta)


class TestFrames:
    def test_defaults_to_inertial(self, origin, sc):
        """Without a frame the GM state is the applied acceleration itself."""
        fogm = scb.FirstOrderGaussMarkov(origin, sc, J2000)

        assert fogm.frame == "inertial"
        assert fogm.body_fixed_frame is None
        assert fogm.relative_body is None
        np.testing.assert_array_equal(
            fogm.compute_acceleration(R0, state_dict(), EPOCH, sc), A0
        )

    def test_unknown_frame_is_reported(self, origin, sc):
        """The RTN frame is spelled 'RTN'; the retired 'lvlh' name is refused."""
        with pytest.raises(scb.DynamicalUtils.InvalidFrameError):
            framed(origin, sc, "lvlh")

    def test_body_fixed_frame_needs_a_frame_name(self, origin, sc):
        """A body-fixed model must say which body-fixed frame it lives in."""
        with pytest.raises(scb.DynamicalUtils.MissingBodyFixedFrameError):
            framed(origin, sc, "body_fixed", body_fixed_frame=None)

    @pytest.mark.parametrize(
        "frame, expected", [("inertial", False), ("RTN", True), ("body_fixed", False)]
    )
    def test_only_rtn_depends_on_velocity(self, origin, sc, frame, expected):
        """The RTN triad is built from the velocity; the other frames are not."""
        fogm = framed(origin, sc, frame)

        assert fogm.frame == frame
        assert fogm.depends_on_velocity is expected

    def test_rtn_turns_the_state_onto_rtn(self, origin, sc):
        """The GM components are laid along R, S and W."""
        accel = framed(origin, sc, "RTN").compute_acceleration(
            R0, state_dict(), EPOCH, sc
        )

        assert relative_error(accel, rtn_basis(R0, V0) @ A0) < 1e-14

    def test_rtn_about_another_body(self, origin, sc):
        """With a relative body the triad is built about that body."""
        accel = framed(origin, sc, "RTN", relative_body="MOON").compute_acceleration(
            R0, state_dict(), EPOCH, sc
        )

        moon = scb.SpiceManager.get_state("MOON", EPOCH, J2000, origin.name)
        offset = np.asarray(moon.values, dtype=float).ravel()
        expected = rtn_basis(R0 - offset[:3], V0 - offset[3:6]) @ A0
        assert relative_error(accel, expected) < 1e-12

    def test_body_fixed_turns_with_the_body(self, origin, sc):
        """A body-fixed GM state is rotated out of the body frame at the epoch."""
        pytest.skip('USE GENERIC FRAME')
        accel = framed(origin, sc, "body_fixed").compute_acceleration(
            R0, state_dict(), EPOCH, sc
        )

        rotation = np.asarray(
            scb.SpiceManager.get_xfrm("IAU_EARTH", "J2000", EPOCH), dtype=float
        )
        assert relative_error(accel, rotation @ A0) < 1e-14

    def test_rtn_needs_a_velocity(self, origin, sc):
        """Without a velocity there is no RTN triad to rotate by."""
        fogm = framed(origin, sc, "RTN")

        with pytest.raises(scb.DynamicalUtils.MissingVelocityError):
            fogm.compute_acceleration(R0, {("a_fogm", SPICE_ID): A0}, EPOCH, sc)

    @pytest.mark.parametrize("relative_body", [None, "MOON"])
    def test_rtn_state_partials_match_finite_differences(
        self, origin, sc, relative_body
    ):
        """da/dr and da/dv carry the derivatives of the RTN triad."""
        fogm = framed(origin, sc, "RTN", relative_body=relative_body)

        by_position = fogm._compute_partial_by_position(R0, state_dict(), EPOCH, sc)
        by_velocity = fogm._compute_partial_by_velocity(R0, state_dict(), EPOCH, sc)
        # 1 km is small against the 7000 km orbit that sets the triad.
        numeric_r = fd_jacobian(
            lambda r: fogm.compute_acceleration(r, state_dict(), EPOCH, sc), R0, 1.0
        )
        numeric_v = fd_jacobian(
            lambda v: fogm.compute_acceleration(R0, state_dict(v=v), EPOCH, sc),
            V0,
            1e-6,
        )

        assert relative_error(by_position, numeric_r) < 1e-6
        assert relative_error(by_velocity, numeric_v) < 1e-6

    @pytest.mark.parametrize("frame", ["inertial", "body_fixed"])
    def test_other_frames_have_no_state_partials(self, origin, sc, frame):
        """The inertial and body-fixed rotations do not depend on the state."""
        fogm = framed(origin, sc, frame)

        assert np.all(fogm._compute_partial_by_position(R0, state_dict(), EPOCH, sc) == 0)
        assert np.all(fogm._compute_partial_by_velocity(R0, state_dict(), EPOCH, sc) == 0)

    @pytest.mark.parametrize("frame", ["inertial", "RTN", "body_fixed"])
    def test_state_partial_is_the_rotation(self, origin, sc, frame):
        """da/da_fogm is the frame rotation, the identity in the inertial frame."""
        pytest.skip('USE GENERIC FRAME')
        fogm = framed(origin, sc, frame)

        analytic = fogm._compute_partial_by_acceleration_state(
            R0, state_dict(), EPOCH, sc
        )
        numeric = fd_jacobian(
            lambda a: fogm.compute_acceleration(R0, state_dict(a=a), EPOCH, sc),
            A0,
            1e-10,
        )

        assert relative_error(analytic, numeric) < 1e-8
        np.testing.assert_allclose(analytic.T @ analytic, np.eye(3), atol=1e-14)

    @pytest.mark.parametrize("frame", ["RTN", "body_fixed"])
    def test_transition_acts_on_the_frame_components(self, origin, sc, frame):
        """The frame rotates what is applied, not how the components decay."""
        rotated = framed(origin, sc, frame)

        np.testing.assert_array_equal(
            rotated._transition(state_dict(), sc, EPOCH, 600.0)[0],
            np.exp(-BETA * 600.0),
        )


# --------------------#
# endregion Tests     #
# --------------------#

# ------------------------------------------------------------------#
# region  ForceModelTranslation and propagation                      #
# ------------------------------------------------------------------#
R_PROP = np.array([7000.0, 0.0, 1000.0])
V_PROP = np.array([0.0, 7.3, 0.5])
PROP_END = 3000.0
TIGHT = dict(rtol=1e-12, atol=1e-12)


def fogm_force_model(sc, **kwargs):
    """ForceModelTranslation configured with a Gauss-Markov acceleration."""
    return scb.ForceModelTranslation(
        primary_body=sc, first_order_gauss_markov=True, fogm_beta=RATES, **kwargs
    )


def fogm_state(origin, sc, a=A0, r=R_PROP, v=V_PROP, beta=None):
    """State carrying the GM acceleration as a dynamic parameter and, when
    ``beta`` is given, its decay rates as a static one."""
    definition = (
        scb.StateDefinition()
        .position(sc, scb.ArrayWFrame(np.asarray(r, dtype=float), km, J2000))
        .velocity(sc, scb.ArrayWFrame(np.asarray(v, dtype=float), km / sec, J2000))
        .param(
            "a_fogm",
            sc,
            scb.ArrayWFrame(np.asarray(a, dtype=float), km / sec**2, J2000),
            dynamics="dynamic",
        )
    )
    if beta is not None:
        definition = definition.param(
            "beta_fogm",
            sc,
            scb.ArrayWFrame(np.asarray(beta, dtype=float), sec**-1, None),
            dynamics="static",
        )
    return scb.StateArray(
        epoch=scb.EpochArray(np.array([0.0]), sys="TDB", rep="NUM"),
        origin=origin,
        state=definition,
    )


def propagate(origin, sc, force_model, x0):
    """Propagate one arc from ``[r, v, a_fogm]`` and return the final state and STM."""
    propagator = scb.Propagator(
        primary_body=sc,
        state_vector=fogm_state(origin, sc, a=x0[6:9], r=x0[:3], v=x0[3:6]),
        tspan=scb.EpochArray(np.linspace(0.0, PROP_END, 4), sys="TDB", rep="NUM"),
        force_models=force_model,
        display_progress=False,
    )
    propagator.propagate()

    propagated = propagator.propagated_state_array
    final = np.concatenate(
        [np.asarray(component[5].quantity.values)[-1] for component in propagated.state]
    )
    stm = np.asarray(propagator.STM.quantity.values)
    size = int(round(stm.shape[-1] ** 0.5))
    return final, stm[-1].reshape(size, size)


class TestForceModel:
    @pytest.mark.parametrize(
        "frame, expected", [("inertial", False), ("RTN", True), ("body_fixed", False)]
    )
    def test_only_rtn_asks_for_the_velocity_partial(
        self, origin, sc, frame, expected
    ):
        """The RTN triad needs the da/dv block; the other frames do not."""
        kwargs = {"fogm_body_fixed_frame": "IAU_EARTH"} if frame == "body_fixed" else {}
        force_model = fogm_force_model(sc, fogm_frame=frame, **kwargs)

        assert force_model._velocity_partial_active is expected
        force_model.initialize_force_models(fogm_state(origin, sc), J2000, 0.0)
        assert force_model._velocity_partial_active is expected

    @pytest.mark.parametrize(
        "frame, label",
        [
            ("inertial", "FirstOrderGaussMarkov"),
            ("RTN", "FirstOrderGaussMarkov(frame=RTN)"),
        ],
    )
    def test_frame_reaches_the_model(self, origin, sc, frame, label):
        """The frame is handed to the built model and named in the force list."""
        force_model = fogm_force_model(sc, fogm_frame=frame)
        force_model.initialize_force_models(fogm_state(origin, sc), J2000, 0.0)

        assert force_model.fogm_frame == frame
        assert force_model.force_models["FirstOrderGaussMarkov"].frame == frame
        assert label in force_model.list_forces()

    def test_missing_rates_are_reported_at_build(self, origin, sc):
        """Without fogm_beta or a beta_fogm state the build itself fails."""
        force_model = scb.ForceModelTranslation(
            primary_body=sc, first_order_gauss_markov=True
        )

        with pytest.raises(scb.FirstOrderGaussMarkov.MissingBetaError):
            force_model.initialize_force_models(fogm_state(origin, sc), J2000, 0.0)

    def test_state_rates_need_no_fogm_beta(self, origin, sc):
        force_model = scb.ForceModelTranslation(
            primary_body=sc, first_order_gauss_markov=True
        )
        force_model.initialize_force_models(
            fogm_state(origin, sc, beta=BETA), J2000, 0.0
        )

        assert force_model.force_models["FirstOrderGaussMarkov"].default_beta is None

    @pytest.mark.parametrize("source", ["fogm_beta", "state"])
    def test_partial_check_under_autograd_backend(self, source, tmp_path):
        """The autograd check perturbs the rates the transition reads, from
        the model or from the beta_fogm state, and matches the analytical
        partials.
        The autograd backend is chosen at import, so it runs in a
        ``UseAutoGrad=TRUE`` process."""
        script = textwrap.dedent('''
            import os, sys, types
            import numpy
            import scarabaeus as scb
            from scarabaeus.units.ArrayWUnits import ArrayWUnits as awu

            sec = scb.Units.get_units("sec")
            source, out_dir = sys.argv[1:]
            sc = scb.Spacecraft("FOGM_SC", -1357)
            beta = numpy.array([1 / 3600.0, 1 / 1800.0, 1 / 900.0])
            default = awu(beta, sec**-1) if source == "fogm_beta" else None
            fogm = scb.FirstOrderGaussMarkov(
                scb.CelestialBody.from_constants("Earth"), sc, scb.Frame("J2000"),
                default_beta=default,
            )
            fm = types.SimpleNamespace(
                force_models={"FirstOrderGaussMarkov": fogm},
                _dynamics_mode_list=["FirstOrderGaussMarkov"],
                _custom_models={},
            )
            state = {("a_fogm", -1357): numpy.array([3e-9, -2e-9, 5e-9])}
            if source == "state":
                state[("beta_fogm", -1357)] = beta.copy()
            os.chdir(out_dir)
            scb.ForceModelTranslation._check_all_partials(
                fm, numpy.array([6800.0, 1200.0, 2400.0]), state, 1000.0, sc,
            )
            # The check restores what it perturbed
            assert fogm._default_beta is None or numpy.array_equal(fogm._default_beta, beta)
            if source == "state":
                assert numpy.array_equal(state[("beta_fogm", -1357)], beta)
        ''')
        package_root = os.path.dirname(os.path.dirname(scb.__file__))
        repo = os.path.dirname(package_root)
        python_path = os.pathsep.join(filter(None, [package_root, os.environ.get("PYTHONPATH")]))
        env = {**os.environ, "UseAutoGrad": "TRUE", "PYTHONPATH": python_path}
        run = subprocess.run(
            [sys.executable, "-c", script, source, str(tmp_path)], cwd=repo, env=env,
            capture_output=True, text=True,
        )
        assert run.returncode == 0, run.stderr

        lines = [
            line.split(",")
            for line in (tmp_path / "partials_FMoutput.txt").read_text().splitlines()
        ]
        beta_lines = {line[2]: line for line in lines if "/d(beta_afogm" in line[2]}
        assert len(beta_lines) == 9
        # Diagonal -T exp(-beta T): each rate drives its own axis
        span = scb.ForceModelTranslation.TRANSITION_CHECK_SPAN
        for axis, beta in zip("xyz", [1 / 3600.0, 1 / 1800.0, 1 / 900.0]):
            line = beta_lines[f"d(acc_afogm_{axis})/d(beta_afogm_{axis})"]
            assert float(line[3]) == pytest.approx(
                -span * np.exp(-beta * span), rel=1e-14, abs=0.0
            )
        for line in beta_lines.values():
            assert float(line[3]) == pytest.approx(float(line[4]), rel=1e-14, abs=0.0)

    def test_frame_serialization_round_trip(self, origin, sc):
        """The frame, body-fixed frame and relative body survive to_dict / from_dict."""
        force_model = fogm_force_model(
            sc,
            fogm_frame="body_fixed",
            fogm_body_fixed_frame="IAU_EARTH",
            fogm_relative_body="MOON",
        )

        restored = scb.ForceModelTranslation.from_dict(force_model.to_dict(), sc)
        restored.initialize_force_models(fogm_state(origin, sc), J2000, 0.0)

        rebuilt = restored.force_models["FirstOrderGaussMarkov"]
        assert restored.fogm_frame == "body_fixed"
        assert rebuilt.frame == "body_fixed"
        assert rebuilt.body_fixed_frame == "IAU_EARTH"
        assert rebuilt.relative_body == "MOON"

    @pytest.mark.parametrize("frame", ["RTN", "body_fixed"])
    def test_stm_matches_re_propagation(self, origin, sc, frame):
        """The rotated GM partials and, in RTN, the triad's da/dr and da/dv reach the STM."""
        pytest.skip('USE GENERIC FRAME')
        kwargs = {"fogm_body_fixed_frame": "IAU_EARTH"} if frame == "body_fixed" else {}
        # Large enough that leaving out the triad's partials would fail the
        # comparison.
        x0 = np.concatenate((R_PROP, V_PROP, [1e-5, -5e-6, 7e-6]))
        _, stm = propagate(origin, sc, fogm_force_model(sc, fogm_frame=frame, **kwargs), x0)

        steps = [1e-3] * 3 + [1e-6] * 3 + [1e-9] * 3
        numeric = np.zeros((9, 9))
        for j, step in enumerate(steps):
            ends = []
            for sign in (1.0, -1.0):
                x = x0.copy()
                x[j] += sign * step
                end, _ = propagate(
                    origin, sc, fogm_force_model(sc, fogm_frame=frame, **kwargs), x
                )
                ends.append(end)
            numeric[:, j] = (ends[0] - ends[1]) / (2.0 * step)

        assert relative_error(stm[:6, :], numeric[:6]) < 1e-7
        assert relative_error(stm[6:, 6:], numeric[6:, 6:]) < 1e-7


def fogm_propagator(origin, sc, force_model, beta=None, tspan=None, a=A0, **kwargs):
    """Propagator of ``fogm_state`` over ``[0, PROP_END]``, at four epochs by
    default."""
    if tspan is None:
        tspan = scb.EpochArray(np.linspace(0.0, PROP_END, 4), sys="TDB", rep="NUM")
    return scb.Propagator(
        primary_body=sc,
        state_vector=fogm_state(origin, sc, a=a, beta=beta),
        tspan=tspan,
        force_models=force_model,
        display_progress=False,
        **kwargs,
    )


class TestClosedFormPropagation:
    """The propagator does not integrate the Gauss-Markov acceleration: its
    value and its STM rows follow the closed-form decay from the start."""

    @pytest.mark.parametrize("backward", [False, True])
    def test_values_are_the_decay(self, origin, sc, backward):
        end = scb.EpochArray(np.array([-PROP_END if backward else PROP_END]), sys="TDB", rep="NUM")
        start = scb.EpochArray(np.array([0.0]), sys="TDB", rep="NUM")
        prop = fogm_propagator(
            origin, sc, fogm_force_model(sc), tspan=(start, end), backward=backward
        )
        prop.propagate()

        t = np.asarray(prop.times.et, dtype=float)
        a = np.asarray(prop.ys, dtype=float)[:, 6:9]
        np.testing.assert_allclose(a, np.exp(-np.outer(t, BETA)) * A0, rtol=1e-13, atol=0.0)

    def test_stm_rows_are_the_decay(self, origin, sc):
        """By its own initial value the decay, by the rates minus the elapsed
        time times the acceleration, and nothing else."""
        prop = fogm_propagator(origin, sc, fogm_force_model(sc), beta=BETA)
        prop.propagate()

        t = np.asarray(prop.times.et, dtype=float)
        stm = np.asarray(prop.STM.quantity.values, dtype=float).reshape(t.size, 12, 12)
        for k in range(t.size):
            decay = np.exp(-BETA * t[k])
            np.testing.assert_array_equal(stm[k, 6:9, :6], 0.0)
            np.testing.assert_allclose(stm[k, 6:9, 6:9], np.diag(decay), rtol=1e-13, atol=0.0)
            np.testing.assert_allclose(
                stm[k, 6:9, 9:12], np.diag(-t[k] * decay * A0), rtol=1e-13, atol=0.0
            )
            np.testing.assert_array_equal(stm[k, 9:12], np.eye(12)[9:12])

    def test_stm_by_the_rates_matches_re_propagation(self, origin, sc):
        """The rates move the trajectory through the acceleration they decay."""
        # Large enough to lift the response above the integrator's noise
        a = 1e3 * A0
        prop = fogm_propagator(origin, sc, fogm_force_model(sc), beta=BETA, a=a, **TIGHT)
        prop.propagate()
        stm = np.asarray(prop.STM.quantity.values, dtype=float)[-1].reshape(12, 12)

        # Smaller steps sink into the integrator's tolerance
        step = 1e-3
        numeric = np.zeros((9, 3))
        for j in range(3):
            ends = []
            for sign in (1.0, -1.0):
                beta = BETA.copy()
                beta[j] += sign * step * BETA[j]
                other = fogm_propagator(
                    origin, sc, fogm_force_model(sc), beta=beta, a=a, **TIGHT
                )
                other.propagate()
                ends.append(np.asarray(other.ys, dtype=float)[-1, :9])
            numeric[:, j] = (ends[0] - ends[1]) / (2 * step * BETA[j])

        assert relative_error(stm[:6, 9:12], numeric[:6]) < 1e-6
        assert relative_error(stm[6:9, 9:12], numeric[6:9]) < 1e-6

    def test_dynamics_matrix_holds_the_decay_rows(self, origin, sc):
        prop = fogm_propagator(origin, sc, fogm_force_model(sc), beta=BETA)
        prop.propagate()

        a = np.asarray(prop.ys, dtype=float)[:, 6:9]
        for k, A in enumerate(prop.As):
            np.testing.assert_array_equal(A[6:9, 6:9], -np.diag(BETA))
            np.testing.assert_array_equal(A[6:9, 9:12], -np.diag(a[k]))
            np.testing.assert_array_equal(A[6:9, :6], 0.0)

    def test_dynamic_acceleration_needs_its_model(self, origin, sc):
        with pytest.raises(scb.Propagator.MissingEvolutionModelError):
            fogm_propagator(origin, sc, scb.ForceModelTranslation(primary_body=sc))


# endregion                                                          #
# ------------------------------------------------------------------#
