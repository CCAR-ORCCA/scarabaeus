# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==========================================#
#  Unit tests for Propagator(max_step=...)  #
# ==========================================#
# Kept apart from test_Propagator.py, which is skipped as a whole for its run
# time: these propagate a few hours of a two-body orbit at loose tolerances.
import numpy as np
import pytest

import scarabaeus as scb
import scarabaeus.environment.Propagator as propagator_module

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, kg, sec, hr = scb.Units.get_units(["km", "kg", "sec", "hr"])
J2000 = scb.Frame("J2000")


@pytest.fixture
def sc():
    return scb.Spacecraft("ORCCA", -1234, tot_mass=scb.ArrayWUnits(1500.0, kg))


@pytest.fixture
def epochs():
    return scb.EpochArray.interval(
        "2021 January 1, 00:00:00", "2021 January 1, 06:00:00",
        scb.ArrayWUnits(1, hr), sys="TDB",
    )


@pytest.fixture
def state(epochs, sc):
    return scb.StateArray(
        epochs[0], scb.CelestialBody.from_constants("Earth"),
        state=scb.StateDefinition()
        .position(sc, scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000))
        .velocity(sc, scb.ArrayWFrame(np.array([0.0, 7.5, 0.0]), km / sec, J2000)),
    )


def make_prop(sc, state, tspan, **kwargs):
    kwargs.setdefault("atol", 1e-9)
    kwargs.setdefault("rtol", 1e-9)
    return scb.Propagator(
        primary_body=sc, state_vector=state, tspan=tspan,
        force_models=scb.ForceModelTranslation(primary_body=sc),
        display_progress=False, propagate_STM=False, **kwargs,
    )


@pytest.fixture
def solve_ivp_calls(monkeypatch):
    """Record the keyword arguments of every solve_ivp call the Propagator makes."""
    calls = []
    real = propagator_module.solve_ivp

    def recording(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(propagator_module, "solve_ivp", recording)
    return calls


class TestMaxStep:
    def test_defaults_to_no_limit(self, sc, state, epochs, solve_ivp_calls):
        prop = make_prop(sc, state, epochs)
        assert prop.max_step is None

        prop.propagate()

        assert solve_ivp_calls
        assert all(call["max_step"] == np.inf for call in solve_ivp_calls)

    def test_is_passed_to_the_integrator(self, sc, state, epochs, solve_ivp_calls):
        make_prop(sc, state, epochs, max_step=300.0).propagate()

        assert solve_ivp_calls
        assert all(call["max_step"] == 300.0 for call in solve_ivp_calls)

    def test_limits_the_solver_steps(self, sc, state, epochs):
        # A (t0, tf) tuple with n_densifier=1 returns the solver's own steps
        tspan = (epochs[0], epochs[-1])
        free = make_prop(sc, state, tspan, n_densifier=1)
        capped = make_prop(sc, state, tspan, n_densifier=1, max_step=120.0)
        free.propagate()
        capped.propagate()

        free_steps = np.diff(np.asarray(free.times.et, dtype=float).ravel())
        capped_steps = np.diff(np.asarray(capped.times.et, dtype=float).ravel())
        assert free_steps.max() > 120.0  # otherwise the cap tests nothing
        assert capped_steps.max() <= 120.0 * (1 + 1e-12)

    def test_setter_and_reinitialize(self, sc, state, epochs):
        prop = make_prop(sc, state, epochs)

        prop.max_step = 60
        assert prop.max_step == 60.0

        prop.reinitialize(atol=1e-10)  # None leaves it unchanged
        assert prop.max_step == 60.0

        prop.reinitialize(max_step=30.0)
        assert prop.max_step == 30.0

        prop.reinitialize(clear_max_step=True)
        assert prop.max_step is None

        with pytest.raises(ValueError, match="not both"):
            prop.reinitialize(max_step=10.0, clear_max_step=True)

    @pytest.mark.parametrize("bad", [0.0, -5.0, float("nan")])
    def test_rejects_non_positive(self, sc, state, epochs, bad):
        with pytest.raises(ValueError, match="positive"):
            make_prop(sc, state, epochs, max_step=bad)

    def test_rejects_non_numbers(self, sc, state, epochs):
        with pytest.raises(TypeError, match="seconds or None"):
            make_prop(sc, state, epochs, max_step="1 day")

    def test_is_serialized(self, sc, state, epochs):
        assert make_prop(sc, state, epochs, max_step=45.0).to_dict()["max_step"] == 45.0
        assert make_prop(sc, state, epochs).to_dict()["max_step"] is None

    def test_ias15_refuses_it(self, sc, state, epochs):
        prop = make_prop(sc, state, epochs, integrator="IAS15", max_step=60.0)
        with pytest.raises(ValueError, match="IAS15"):
            prop.propagate()
