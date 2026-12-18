# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==========================================================================#
#  Unit Tests for state origins: StateArray stamping, paired frame        #
#  conversion in the Propagator, and Trajectory.get_states                #
# ==========================================================================#
import numpy as np
import pytest
import spiceypy as spice

import scarabaeus as scb
from scarabaeus import SpiceManager

km, kg, sec, m, hr = scb.Units.get_units(["km", "kg", "sec", "m", "hr"])
J2000 = scb.Frame("J2000")
IAU_EARTH = scb.Frame("IAU_EARTH")

pytestmark = pytest.mark.skip(reason = 'UPDATE')

# --------------------#
# region    Fixtures #
# --------------------#


@pytest.fixture(autouse=True)
def scenario_dir(tmp_path, monkeypatch):
    """Propagations and SPKs write under the cwd: keep them out of the repo."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def earth():
    return scb.CelestialBody.from_constants("Earth")


@pytest.fixture
def sc():
    return scb.Spacecraft(
        "origin_test_sc", -1001, scb.ArrayWUnits(2000.0, kg),
        scb.ArrayWUnits(1e-6, km**2), scb.ArrayWUnits(1.5, None),
    )


@pytest.fixture
def epochs():
    return scb.EpochArray.interval(
        "2028 Feb 8 00:00:00", "2028 Feb 8 02:00:00", scb.ArrayWUnits(600, sec), sys="TDB"
    )


@pytest.fixture
def x0_j2000():
    return np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])


def make_state(epoch, origin, sc, x, frame=J2000, pos_units=km, vel_units=km / sec):
    scale_p = scb.ArrayWUnits(1.0, km).convert_to(pos_units).values
    scale_v = scb.ArrayWUnits(1.0, km / sec).convert_to(vel_units).values
    return scb.StateArray(
        epoch, origin,
        state=scb.StateDefinition()
        .position(sc, scb.ArrayWFrame(np.asarray(x[:3]) * scale_p, pos_units, frame))
        .velocity(sc, scb.ArrayWFrame(np.asarray(x[3:]) * scale_v, vel_units, frame)),
    )


def propagate(sc, state, epochs):
    prop = scb.Propagator(
        primary_body=sc, state_vector=state, tspan=epochs,
        force_models=scb.ForceModelTranslation(primary_body=sc), display_progress=False,
    )
    prop.propagate()
    return prop


# endregion Fixtures #


# ---------------------------#
# region  StateArray origin #
# ---------------------------#


def test_state_array_sets_its_origin_on_position_and_velocity(epochs, earth, sc, x0_j2000):
    state = make_state(epochs[0], earth, sc, x0_j2000)
    names = [c[0] for c in state.state]
    for name, *_rest, value in state.state:
        if name in ("position", "velocity"):
            assert value.origin is earth
    assert names == ["position", "velocity"]


def test_state_array_does_not_modify_the_callers_values(epochs, earth, sc):
    pos = scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000)
    vel = scb.ArrayWFrame(np.array([0.0, 7.5, 0.0]), km / sec, J2000)
    state = scb.StateArray(epochs[0], earth, state=scb.StateDefinition().position(sc, pos).velocity(sc, vel))
    assert pos.origin is None and vel.origin is None
    assert state.state[0][5].quantity is pos.quantity


def test_parameters_get_no_origin(epochs, earth, sc):
    unitless = scb.Units.get_units("unitless")
    components = [
        ("position", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(np.array([7000.0, 0, 0]), km, J2000)),
        ("velocity", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(np.array([0, 7.5, 0.0]), km / sec, J2000)),
        ("eta_srp", 1, "estimated", "static", sc, scb.ArrayWFrame(scb.ArrayWUnits(1.0, unitless), None)),
    ]
    state = scb.StateArray(epochs[0], earth, state=scb.StateDefinition.from_components(components))
    assert state.state[2][5].origin is None


def test_matching_origin_given_as_name_is_accepted(epochs, earth, sc):
    pos = scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000, origin="EARTH")
    vel = scb.ArrayWFrame(np.array([0.0, 7.5, 0.0]), km / sec, J2000, origin=399)
    state = scb.StateArray(epochs[0], earth, state=scb.StateDefinition().position(sc, pos).velocity(sc, vel))
    assert state.state[0][5].origin == "EARTH"


def test_conflicting_origin_is_an_error(epochs, earth, sc):
    pos = scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000, origin="SUN")
    vel = scb.ArrayWFrame(np.array([0.0, 7.5, 0.0]), km / sec, J2000)
    with pytest.raises(ValueError, match="origin SUN, but the state's origin is Earth"):
        scb.StateArray(epochs[0], earth, state=scb.StateDefinition().position(sc, pos).velocity(sc, vel))


def test_origin_survives_serialization(epochs, earth, sc, x0_j2000):
    state = make_state(epochs[0], earth, sc, x0_j2000)
    restored = scb.StateArray.from_dict(state.to_dict())
    assert restored.state[0][5].origin.name == "Earth"


# endregion StateArray origin #


# ---------------------------------------#
# region  Paired position/velocity frame #
# ---------------------------------------#


def iau_earth_state(et, x_j2000):
    return np.array(spice.sxform("J2000", "IAU_EARTH", et)) @ x_j2000


def test_convert_components_frames_matches_spice(epochs, earth, sc, x0_j2000):
    et0 = float(np.asarray(epochs[0].et))
    state = make_state(epochs[0], earth, sc, x0_j2000)
    out = scb.StateArray.convert_components_frames(list(state.state), [IAU_EARTH, IAU_EARTH], epochs[0], earth)
    got = np.concatenate([out[0][5].quantity.values, out[1][5].quantity.values])
    np.testing.assert_allclose(got, iau_earth_state(et0, x0_j2000), atol=1e-9)
    assert out[0][5].frame.name == "IAU_EARTH" and out[0][5].origin is earth
    # inputs unchanged
    assert state.state[0][5].frame.name == "J2000"


def test_convert_components_frames_keeps_units(epochs, earth, sc, x0_j2000):
    et0 = float(np.asarray(epochs[0].et))
    state = make_state(epochs[0], earth, sc, x0_j2000, pos_units=m, vel_units=m / sec)
    out = scb.StateArray.convert_components_frames(list(state.state), [IAU_EARTH, IAU_EARTH], epochs[0], earth)
    assert out[0][5].quantity.units == m
    got = np.concatenate([out[0][5].quantity.values, out[1][5].quantity.values]) / 1e3
    np.testing.assert_allclose(got, iau_earth_state(et0, x0_j2000), atol=1e-9)


def test_propagating_a_rotating_frame_state_matches_the_inertial_one(epochs, earth, sc, x0_j2000):
    """Given in IAU_EARTH, the state must convert to the same J2000 state, velocity included."""
    et0 = float(np.asarray(epochs[0].et))
    in_j2000 = propagate(sc, make_state(epochs[0], earth, sc, x0_j2000), epochs)
    in_iau = propagate(
        sc, make_state(epochs[0], earth, sc, iau_earth_state(et0, x0_j2000), frame=IAU_EARTH), epochs
    )
    np.testing.assert_allclose(
        np.asarray(in_iau.ys[-1], dtype=float)[:6],
        np.asarray(in_j2000.ys[-1], dtype=float)[:6],
        rtol=1e-9, atol=1e-6,
    )


def test_propagator_does_not_modify_the_callers_state(epochs, earth, sc, x0_j2000):
    et0 = float(np.asarray(epochs[0].et))
    x_iau = iau_earth_state(et0, x0_j2000)
    state = make_state(epochs[0], earth, sc, x_iau, frame=IAU_EARTH)
    propagate(sc, state, epochs)
    assert state.state[0][5].frame.name == "IAU_EARTH"
    np.testing.assert_allclose(state.state[0][5].quantity.values, x_iau[:3])


def test_propagating_a_state_in_metres_matches_the_one_in_km(epochs, earth, sc, x0_j2000):
    """The dynamics work in km and km/s: a state in m and m/s is converted, not read as km."""
    in_km = propagate(sc, make_state(epochs[0], earth, sc, x0_j2000), epochs)
    in_m = propagate(sc, make_state(epochs[0], earth, sc, x0_j2000, pos_units=m, vel_units=m / sec), epochs)
    np.testing.assert_allclose(
        np.asarray(in_m.ys[-1], dtype=float)[:6], np.asarray(in_km.ys[-1], dtype=float)[:6],
        rtol=1e-12, atol=1e-9,
    )
    hist = {c[0]: c[5] for c in in_m.propagated_state_array.state}
    assert hist["position"].quantity.units == km and hist["velocity"].quantity.units == km / sec
    # The caller's state keeps its units
    assert in_m.full_state_vector_original_frames.state[0][5].quantity.units == m


def test_original_frame_output_restores_the_given_units(epochs, earth, sc, x0_j2000):
    state = make_state(epochs[0], earth, sc, x0_j2000, pos_units=m, vel_units=m / sec)
    prop = scb.Propagator(
        primary_body=sc, state_vector=state, tspan=epochs,
        force_models=scb.ForceModelTranslation(primary_body=sc), display_progress=False,
        convert_to_original_frame=True,
    )
    prop.propagate()
    reference = propagate(sc, make_state(epochs[0], earth, sc, x0_j2000), epochs)
    last = {c[0]: c[5] for c in prop.propagated_state_array_original_frame[-1].state}
    assert last["position"].quantity.units == m and last["velocity"].quantity.units == m / sec
    np.testing.assert_allclose(
        np.asarray(last["position"].quantity.values, float) / 1e3,
        np.asarray(reference.ys[-1], dtype=float)[:3], rtol=1e-12, atol=1e-9,
    )


# endregion Paired position/velocity frame #


# -----------------------------#
# region  Trajectory.get_states #
# -----------------------------#


@pytest.fixture
def trajectory(epochs, earth, sc, x0_j2000):
    prop = propagate(sc, make_state(epochs[0], earth, sc, x0_j2000), epochs)
    return scb.Trajectory(state_array=prop.propagated_state_array)


def test_get_states_defaults_to_the_trajectorys_frame_and_origin(trajectory):
    ep, pos, vel = trajectory.get_states()
    np.testing.assert_allclose(pos.quantity.values, np.asarray(trajectory.position.values))
    np.testing.assert_allclose(vel.quantity.values, np.asarray(trajectory.velocity.values))
    assert pos.frame.name == "J2000" and pos.origin == "Earth"
    np.testing.assert_array_equal(ep.et, trajectory.epoch.et)


def test_get_states_in_another_origin_and_frame(trajectory):
    ets = np.asarray(trajectory.epoch.et, dtype=float)
    stored = np.hstack([np.asarray(trajectory.position.values), np.asarray(trajectory.velocity.values)])
    _, pos, vel = trajectory.get_states(frame="ECLIPJ2000", origin="SUN")
    expected = SpiceManager.transform_states(ets, stored, "EARTH", "J2000", "SUN", "ECLIPJ2000")
    np.testing.assert_allclose(np.hstack([pos.quantity.values, vel.quantity.values]), expected, rtol=1e-13)
    assert pos.frame.name == "ECLIPJ2000" and pos.origin == "SUN"


def test_get_states_from_spk_matches_stored_samples(trajectory, tmp_path):
    trajectory.write_to_spk(str(tmp_path / "origin_test.bsp"))
    _, pos_s, vel_s = trajectory.get_states(frame="IAU_EARTH")
    _, pos_k, vel_k = trajectory.get_states(trajectory.epoch, frame="IAU_EARTH")
    np.testing.assert_allclose(pos_k.quantity.values, pos_s.quantity.values, atol=1e-6)
    np.testing.assert_allclose(vel_k.quantity.values, vel_s.quantity.values, atol=1e-9)


def test_get_states_with_epochs_needs_an_spk(trajectory):
    """Without an SPK only the stored sample epochs can be asked for."""
    ets = np.asarray(trajectory.epoch.et, float)
    ep, pos, _ = trajectory.get_states(scb.EpochArray(ets[[4, 1]], sys="TDB"))
    _, pos_all, _ = trajectory.get_states()
    np.testing.assert_array_equal(pos.quantity.values, pos_all.quantity.values[[4, 1]])
    with pytest.raises(ValueError, match="no SPK"):
        trajectory.get_states(scb.EpochArray(ets[:2] + 30.0, sys="TDB"))


def test_to_matches_get_states_and_leaves_the_original(trajectory):
    _, pos_e, vel_e = trajectory.get_states(frame="IAU_EARTH", origin="SUN")
    moved = trajectory.to(frame="IAU_EARTH", origin="SUN")
    np.testing.assert_allclose(np.asarray(moved.position.values), pos_e.quantity.values, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(moved.velocity.values), vel_e.quantity.values, rtol=1e-13)
    assert moved.ref_frame.name == "IAU_EARTH" and moved.origin == "Sun"
    assert trajectory.ref_frame.name == "J2000" and trajectory.origin == "Earth"
    assert moved.spk_path is None


def test_to_round_trip(trajectory):
    back = trajectory.to(frame="IAU_MARS", origin="MARS BARYCENTER").to(frame="J2000", origin="EARTH")
    np.testing.assert_allclose(np.asarray(back.position.values), np.asarray(trajectory.position.values), atol=1e-6)
    np.testing.assert_allclose(np.asarray(back.velocity.values), np.asarray(trajectory.velocity.values), atol=1e-9)


def test_to_keeps_units(trajectory, epochs, earth, sc):
    """A trajectory stored in m and m/s comes back in m and m/s."""
    in_m = scb.Trajectory(state_array=scb.StateArray(
        epochs, earth,
        state=scb.StateDefinition()
        .position(sc, scb.ArrayWFrame(np.asarray(trajectory.position.values) * 1e3, m, J2000))
        .velocity(sc, scb.ArrayWFrame(np.asarray(trajectory.velocity.values) * 1e3, m / sec, J2000)),
    ))
    moved = in_m.to(origin="SUN")
    assert moved.position.units == m and moved.velocity.units == m / sec
    np.testing.assert_allclose(
        np.asarray(moved.position.values) / 1e3,
        np.asarray(trajectory.to(origin="SUN").position.values), rtol=1e-12,
    )


def test_bare_trajectory_cannot_be_converted(sc):
    with pytest.raises(ValueError, match="no samples of its own"):
        scb.Trajectory(J2000, "EARTH", sc).to(origin="SUN")


def test_difference_with_itself_in_another_frame_is_zero(trajectory):
    rel = trajectory - trajectory.to(frame="ECLIPJ2000", origin="SUN")
    np.testing.assert_allclose(np.asarray(rel.position.values), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(rel.velocity.values), 0.0, atol=1e-9)
    assert rel.ref_frame.name == "J2000"
    assert rel.origin == trajectory.body.name


def test_difference_reads_the_other_from_its_spk_at_other_epochs(epochs, earth, sc, x0_j2000, tmp_path):
    """b on another grid than a: b is read from its SPK at a's epochs."""
    # 144 s divides the span but not a's 600 s step, so most of a's epochs are
    # not samples of b
    fine = scb.EpochArray.interval("2028 Feb 8 00:00:00", "2028 Feb 8 02:00:00", scb.ArrayWUnits(144, sec), sys="TDB")
    other_sc = scb.Spacecraft("origin_test_sc2", -1002, scb.ArrayWUnits(2000.0, kg),
                              scb.ArrayWUnits(1e-6, km**2), scb.ArrayWUnits(1.5, None))
    x_b = x0_j2000 + np.array([1.0, 0, 0, 0, 1e-3, 0])
    b = scb.Trajectory(state_array=propagate(other_sc, make_state(fine[0], earth, other_sc, x_b), fine).propagated_state_array)
    a = scb.Trajectory(state_array=propagate(sc, make_state(epochs[0], earth, sc, x0_j2000), epochs).propagated_state_array)
    with pytest.raises(ValueError, match="no SPK"):
        a - b
    b.write_to_spk(str(tmp_path / "b.bsp"))
    rel = a - b
    _, pa, va = a.get_states()
    _, pb, vb = b.get_states(a.epoch)
    np.testing.assert_allclose(np.asarray(rel.position.values), pa.quantity.values - pb.quantity.values, atol=1e-9)
    assert rel.origin == "origin_test_sc2" and np.asarray(rel.epoch.et).size == np.asarray(a.epoch.et).size


# endregion Trajectory.get_states #


def test_reinitialize_origin_only_relabels(epochs, earth, sc, x0_j2000):
    state = make_state(epochs[0], earth, sc, x0_j2000)
    sun = scb.CelestialBody.from_constants("Sun")
    state.reinitialize(origin=sun)
    assert state.state[0][5].origin is sun and state.state[1][5].origin is sun


def test_reinitialize_with_state_must_match_new_origin(epochs, earth, sc, x0_j2000):
    state = make_state(epochs[0], earth, sc, x0_j2000)
    other = make_state(epochs[0], earth, sc, x0_j2000)
    with pytest.raises(ValueError, match="state's origin is Sun"):
        state.reinitialize(origin=scb.CelestialBody.from_constants("Sun"), state=list(other.state))
