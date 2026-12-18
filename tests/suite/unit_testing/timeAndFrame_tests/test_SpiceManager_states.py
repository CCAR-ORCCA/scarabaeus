# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ===========================================================================#
#  Unit Tests for SpiceManager.get_states and SpiceManager.transform_states #
# ===========================================================================#
import numpy as np
import pytest
import spiceypy as spice

import scarabaeus as scb
from scarabaeus import SpiceManager

km, sec, m = scb.Units.get_units(["km", "sec", "m"])
pytestmark = pytest.mark.skip(reason = 'UPDATE')

# --------------------#
# region    Fixtures #
# --------------------#


@pytest.fixture
def ets():
    et0 = spice.str2et("2028 Feb 8 00:00:00 TDB")
    return et0 + np.arange(0.0, 6 * 3600.0, 600.0)


@pytest.fixture
def earth_states(ets):
    """A spacecraft on a circular orbit about Earth, in J2000, km and km/s."""
    n = 2 * np.pi / 5800.0
    t = ets - ets[0]
    r = 7000.0
    return np.column_stack([
        r * np.cos(n * t), r * np.sin(n * t), np.zeros_like(t),
        -r * n * np.sin(n * t), r * n * np.cos(n * t), np.zeros_like(t),
    ])


# endregion Fixtures #


def reference(ets, states, from_origin, from_frame, to_origin, to_frame):
    """SPICE one epoch at a time: shift origin, then apply the 6x6 state transformation."""
    out = []
    for et, x in zip(ets, states):
        offset = np.array(spice.spkezr(from_origin, et, from_frame, "NONE", to_origin)[0])
        out.append(np.array(spice.sxform(from_frame, to_frame, et)) @ (x + offset))
    return np.array(out)


# --------------------#
# region  get_states #
# --------------------#


def test_get_states_matches_get_state_per_epoch(ets):
    states = SpiceManager.get_states("MARS BARYCENTER", ets, "J2000", "EARTH")
    assert isinstance(states, scb.ArrayWUnits)
    assert states.shape == (len(ets), 6)
    for i, et in enumerate(ets):
        np.testing.assert_allclose(
            states.values[i],
            SpiceManager.get_state("MARS BARYCENTER", float(et), "J2000", "EARTH").values,
        )


def test_get_states_units_are_km_and_km_per_s(ets):
    states = SpiceManager.get_states("EARTH", ets, "J2000", "SUN")
    units = np.asarray(states.units, dtype=object)
    assert all(u == km for u in units[:3])
    assert all(u == km / sec for u in units[3:])


def test_get_states_accepts_epoch_array_bodies_frames_and_ids(ets):
    from_floats = SpiceManager.get_states("EARTH", ets, "J2000", "SUN").values
    from_objects = SpiceManager.get_states(
        scb.CelestialBody.from_constants("Earth"),
        scb.EpochArray(ets, sys="TDB"),
        scb.Frame("J2000"),
        10,
    ).values
    np.testing.assert_allclose(from_objects, from_floats)


def test_get_states_single_epoch_is_one_row(ets):
    states = SpiceManager.get_states("EARTH", float(ets[0]), "J2000", "SUN")
    assert states.shape == (1, 6)


# endregion get_states #


# --------------------------#
# region  transform_states #
# --------------------------#


def test_origin_shift_only(ets, earth_states):
    out = SpiceManager.transform_states(ets, earth_states, "EARTH", "J2000", "SUN", "J2000")
    np.testing.assert_allclose(out, reference(ets, earth_states, "EARTH", "J2000", "SUN", "J2000"), rtol=1e-13)


def test_inertial_rotation_only(ets, earth_states):
    out = SpiceManager.transform_states(ets, earth_states, "EARTH", "J2000", "EARTH", "ECLIPJ2000")
    np.testing.assert_allclose(out, reference(ets, earth_states, "EARTH", "J2000", "EARTH", "ECLIPJ2000"), atol=1e-9)


def test_origin_shift_and_rotation(ets, earth_states):
    out = SpiceManager.transform_states(ets, earth_states, "EARTH", "J2000", "SUN", "ECLIPJ2000")
    np.testing.assert_allclose(out, reference(ets, earth_states, "EARTH", "J2000", "SUN", "ECLIPJ2000"), rtol=1e-13)


def test_rotating_frame_velocity_includes_frame_rotation(ets, earth_states):
    """In IAU_EARTH the velocity picks up -omega x r, so a plain rotation of v is wrong."""
    out = SpiceManager.transform_states(ets, earth_states, "EARTH", "J2000", "EARTH", "IAU_EARTH")
    np.testing.assert_allclose(out, reference(ets, earth_states, "EARTH", "J2000", "EARTH", "IAU_EARTH"), atol=1e-9)

    rotated_only = np.array([
        np.array(spice.pxform("J2000", "IAU_EARTH", et)) @ x[3:] for et, x in zip(ets, earth_states)
    ])
    # |omega x r| ~ 7.29e-5 rad/s * 7000 km ~ 0.51 km/s
    assert np.abs(out[:, 3:] - rotated_only).max() > 0.4


def test_identity_when_origin_and_frame_match(ets, earth_states):
    out = SpiceManager.transform_states(ets, earth_states, "Earth", "j2000", 399, scb.Frame("J2000"))
    np.testing.assert_array_equal(out, earth_states)


def test_round_trip(ets, earth_states):
    there = SpiceManager.transform_states(ets, earth_states, "EARTH", "J2000", "MARS BARYCENTER", "IAU_EARTH")
    back = SpiceManager.transform_states(ets, there, "MARS BARYCENTER", "IAU_EARTH", "EARTH", "J2000")
    np.testing.assert_allclose(back, earth_states, atol=1e-6)


def test_positions_only(ets, earth_states):
    out = SpiceManager.transform_states(ets, earth_states[:, :3], "EARTH", "J2000", "SUN", "IAU_EARTH")
    assert out.shape == (len(ets), 3)
    np.testing.assert_allclose(
        out, reference(ets, earth_states, "EARTH", "J2000", "SUN", "IAU_EARTH")[:, :3], rtol=1e-12
    )


def test_single_state(ets, earth_states):
    out = SpiceManager.transform_states(ets[0], earth_states[0], "EARTH", "J2000", "SUN", "ECLIPJ2000")
    assert out.shape == (6,)
    np.testing.assert_allclose(
        out, reference(ets[:1], earth_states[:1], "EARTH", "J2000", "SUN", "ECLIPJ2000")[0], rtol=1e-13
    )


def test_per_sample_origins_and_frames(ets, earth_states):
    """Samples from two legs with different origins and frames, as along a sequence trajectory."""
    half = len(ets) // 2
    in_moon_eclip = reference(ets[half:], earth_states[half:], "EARTH", "J2000", "MOON", "ECLIPJ2000")
    mixed = np.vstack([earth_states[:half], in_moon_eclip])
    origins = ["EARTH"] * half + ["MOON"] * (len(ets) - half)
    frames = ["J2000"] * half + ["ECLIPJ2000"] * (len(ets) - half)

    out = SpiceManager.transform_states(ets, mixed, origins, frames, "SUN", "J2000")
    np.testing.assert_allclose(out, reference(ets, earth_states, "EARTH", "J2000", "SUN", "J2000"), rtol=1e-12)


def test_array_with_units_is_converted_and_returned_with_units(ets, earth_states):
    in_m = scb.ArrayWUnits(earth_states * 1e3, np.array([m] * 3 + [m / sec] * 3))
    out = SpiceManager.transform_states(ets, in_m, "EARTH", "J2000", "SUN", "ECLIPJ2000")
    assert isinstance(out, scb.ArrayWUnits)
    np.testing.assert_allclose(
        out.values, reference(ets, earth_states, "EARTH", "J2000", "SUN", "ECLIPJ2000"), rtol=1e-12
    )
    units = np.asarray(out.units, dtype=object)
    assert units[0] == km and units[5] == km / sec


def test_epoch_array_input(ets, earth_states):
    from_floats = SpiceManager.transform_states(ets, earth_states, "EARTH", "J2000", "SUN", "J2000")
    from_epochs = SpiceManager.transform_states(
        scb.EpochArray(ets, sys="TDB"), earth_states, "EARTH", "J2000", "SUN", "J2000"
    )
    np.testing.assert_allclose(from_epochs, from_floats)


@pytest.mark.parametrize(
    "states, n_epochs, from_origin, to_frame, match",
    [
        (np.zeros((3, 4)), 3, "EARTH", "J2000", "3 or 6 columns"),
        (np.zeros((3, 6)), 2, "EARTH", "J2000", "3 states but 2 epochs"),
        (np.zeros((3, 6)), 3, ["EARTH", "EARTH"], "J2000", "3 states but 2 origins"),
        (np.zeros((3, 6)), 3, "EARTH", "NOT_A_FRAME", "Unknown SPICE frame"),
    ],
)
def test_input_validation(ets, states, n_epochs, from_origin, to_frame, match):
    with pytest.raises(ValueError, match=match):
        SpiceManager.transform_states(ets[:n_epochs], states, from_origin, "J2000", "SUN", to_frame)


# endregion transform_states #


# ---------------------------------------#
# region  _spkezr_state and state cache #
# ---------------------------------------#


@pytest.mark.parametrize(
    "target, frame, abcorr, observer",
    [
        ("MARS BARYCENTER", "J2000", "NONE", "EARTH"),
        ("EARTH", "ECLIPJ2000", "None", "SSB"),
        ("399", "J2000", "LT+S", "10"),
    ],
)
def test_spkezr_state_is_spkezr_bit_for_bit(ets, target, frame, abcorr, observer):
    for et in (float(ets[0]), float(ets[-1]) + 0.123456789, int(ets[3])):
        expected = np.asarray(spice.spkezr(target, et, frame, abcorr, observer)[0])
        state = SpiceManager._spkezr_state(target, et, frame, abcorr, observer)
        assert state.dtype == np.float64 and state.shape == (6,)
        assert state.tobytes() == expected.tobytes()


def test_spkezr_state_raises_the_spiceypy_error(ets):
    far = float(ets[0]) + 1.0e12
    with pytest.raises(spice.utils.exceptions.SpiceyError) as expected:
        spice.spkezr("EARTH", far, "J2000", "NONE", "SSB")
    with pytest.raises(type(expected.value)):
        SpiceManager._spkezr_state("EARTH", far, "J2000", "NONE", "SSB")
    # SPICE is left without a pending error
    assert not spice.failed()
    SpiceManager._spkezr_state("EARTH", float(ets[0]), "J2000", "NONE", "SSB")


def test_spkezr_state_passes_other_arguments_to_spkezr(ets):
    states = SpiceManager._spkezr_state("EARTH", ets[:3], "J2000", "NONE", "SSB")
    np.testing.assert_array_equal(states, spice.spkezr("EARTH", ets[:3], "J2000", "NONE", "SSB")[0])


def test_state_cache_answers_repeats_with_copies(ets, monkeypatch):
    calls = []
    library = spice.libspice

    class CountingLibrary:
        def __getattr__(self, name):
            return getattr(library, name)

        def spkezr_c(self, *args):
            calls.append(args[1])
            return library.spkezr_c(*args)

    monkeypatch.setattr(spice, "libspice", CountingLibrary())
    et = float(ets[2])
    with SpiceManager._caching_states():
        first = SpiceManager._spkezr_state("EARTH", et, "J2000", "NONE", "SSB")
        first[:] = 0.0  # the caller owns what it gets
        second = SpiceManager._spkezr_state("EARTH", et, "J2000", "NONE", "SSB")
        # A nested block shares the outer cache
        with SpiceManager._caching_states():
            third = SpiceManager._spkezr_state("EARTH", et, "J2000", "NONE", "SSB")
        assert SpiceManager._state_cache is not None
    assert calls == [et]
    expected = np.asarray(spice.spkezr("EARTH", et, "J2000", "NONE", "SSB")[0])
    assert second.tobytes() == expected.tobytes() and third.tobytes() == expected.tobytes()
    assert second is not third
    # Closed with the outermost block
    assert SpiceManager._state_cache is None
    SpiceManager._spkezr_state("EARTH", et, "J2000", "NONE", "SSB")
    assert calls == [et, et]


def test_state_cache_is_bounded(ets, monkeypatch):
    monkeypatch.setattr(SpiceManager, "_state_cache_size", 4)
    with SpiceManager._caching_states():
        for et in ets[:10]:
            SpiceManager._spkezr_state("EARTH", float(et), "J2000", "NONE", "SSB")
            assert len(SpiceManager._state_cache) <= 4


def test_kernel_reload_empties_the_state_cache(ets):
    kernel = spice.kdata(0, "SPK")[0]
    with SpiceManager._caching_states():
        SpiceManager._spkezr_state("EARTH", float(ets[0]), "J2000", "NONE", "SSB")
        assert len(SpiceManager._state_cache) == 1
        SpiceManager.increase_kernel_priority(kernel)
        assert len(SpiceManager._state_cache) == 0


def test_caches_states_runs_the_method_inside_a_block():
    seen = []

    def method(x):
        seen.append((x, SpiceManager._state_cache))
        return x

    assert SpiceManager._caches_states(method)(3) == 3
    assert seen == [(3, {})]
    assert SpiceManager._state_cache is None


@pytest.mark.parametrize("model", [scb.DopplerReal, scb.SequentialRangingReal])
def test_real_radiometric_models_cache_states(model):
    assert model.computed_measurements.__wrapped__.__name__ == "computed_measurements"


# endregion _spkezr_state and state cache #
