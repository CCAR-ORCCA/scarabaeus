# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ===================================================#
#  Unit Tests for the optional ArrayWFrame origin   #
# ===================================================#
import pickle

import numpy as np
import pytest

import scarabaeus as scb
from scarabaeus import ArrayWFrame

AxesRelationUnknownError = ArrayWFrame.AxesRelationUnknownError
FrameMismatchError = ArrayWFrame.FrameMismatchError
OriginMismatchError = ArrayWFrame.OriginMismatchError
RotatingAxesError = ArrayWFrame.RotatingAxesError

km, sec = scb.Units.get_units(["km", "sec"])
J2000 = scb.Frame("J2000")
pytestmark = pytest.mark.skip(reason = 'UPDATES')


def pos(values=(7000.0, 0.0, 0.0), origin=None):
    return ArrayWFrame(np.array(values), km, J2000, origin=origin)


# ----------------------------#
# region  Construction       #
# ----------------------------#


def test_origin_defaults_to_none():
    assert pos().origin is None
    assert ArrayWFrame(scb.ArrayWUnits(np.ones(3), km), J2000).origin is None
    assert ArrayWFrame(2.2, None, None).origin is None


def test_origin_lives_in_the_frame_and_shows_in_repr():
    earth = scb.CelestialBody.from_constants("Earth")
    p = pos(origin=earth)
    assert p.origin is earth and p.frame.origin is earth
    assert p.frame == J2000.with_origin(earth)
    assert "J2000 @ Earth" in repr(p)
    assert "@" not in repr(pos())
    assert J2000.origin is None  # the shared frame object is not modified


def test_a_frame_with_an_origin_gives_the_value_its_origin():
    p = ArrayWFrame(np.array([7000.0, 0, 0]), km, J2000.with_origin("EARTH"))
    assert p.origin == "EARTH"


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda: ArrayWFrame(np.zeros(3), km, J2000.with_origin("EARTH"), origin="SUN"), "contradicts"),
        (lambda: ArrayWFrame(2.0, km, origin="EARTH"), "An origin needs axes"),
    ],
    ids=["frame and origin disagree", "origin without frame"],
)
def test_origin_construction_errors(make, match):
    with pytest.raises(ValueError, match=match):
        make()


def test_with_origin_shares_values():
    p = pos(origin="EARTH")
    q = p.with_origin("SUN")
    assert q.origin == "SUN" and p.origin == "EARTH" and q.quantity is p.quantity
    assert p.with_origin(None).origin is None


def test_origin_is_not_the_spice_frame_centre():
    p = pos(origin="EARTH")
    assert p.origin == "EARTH"
    assert p.frame._spice_center == 0  # SPICE's centre for J2000: SSB, private


def test_unpickled_instance_from_before_the_origin_moved_into_frame():
    """Old pickles kept the origin on the ArrayWFrame, beside an axes-only frame."""
    p = pos()
    old = ArrayWFrame.__new__(ArrayWFrame)
    old.__dict__.update({**p.__dict__, "_origin": "EARTH"})
    assert old.origin == "EARTH"
    old_none = ArrayWFrame.__new__(ArrayWFrame)
    old_none.__dict__.update(p.__dict__)
    assert old_none.origin is None
    assert pickle.loads(pickle.dumps(pos(origin="EARTH"))).origin == "EARTH"


# endregion Construction #


# ----------------------------#
# region  Propagation rules  #
# ----------------------------#


@pytest.mark.parametrize(
    "op",
    [
        lambda p: p[0:2],
        lambda p: p.transpose(),
        lambda p: p * 2.0,
        lambda p: 2.0 * p,
        lambda p: p.append(pos(origin="EARTH")),
    ],
    ids=["slice", "transpose", "scalar mul", "scalar rmul", "append same origin"],
)
def test_operations_that_keep_the_origin(op):
    assert op(pos(origin="EARTH")).origin == "EARTH"


@pytest.mark.parametrize(
    "op",
    [lambda p: -p, lambda p: p.unitary(), lambda p: p.cross(pos((0, 1, 0)))],
    ids=["negation", "unitary", "cross"],
)
def test_operations_that_drop_the_origin(op):
    assert op(pos(origin="EARTH")).origin is None


def test_position_plus_free_vector_keeps_origin():
    shifted = pos(origin="EARTH") + pos((1.0, 2.0, 3.0))
    assert shifted.origin == "EARTH"
    assert (pos((1.0, 2.0, 3.0)) + pos(origin="EARTH")).origin == "EARTH"


def test_same_origin_names_and_ids_compare_equal():
    earth = scb.CelestialBody.from_constants("Earth")
    total = pos(origin=earth) + pos(origin="earth") + pos(origin=399)
    assert total.origin is earth


def test_position_minus_position_same_origin_is_a_displacement():
    d = pos((7000.0, 0, 0), origin="EARTH") - pos((7000.0, 10.0, 0), origin="EARTH")
    assert d.origin is None
    np.testing.assert_allclose(d.quantity.values, [0.0, -10.0, 0.0])


def test_position_minus_displacement_keeps_origin():
    assert (pos(origin="EARTH") - pos((1.0, 0, 0))).origin == "EARTH"


def test_separately_built_frames_with_the_same_axes_combine():
    assert (pos() + ArrayWFrame(np.ones(3), km, scb.Frame("J2000"))).frame == J2000


def test_frame_conversion_keeps_origin():
    p = pos(origin="EARTH")
    p.convert_to(scb.Frame("ECLIPJ2000"), scb.EpochArray(np.array([0.0]), sys="TDB"))
    assert p.origin == "EARTH"


# endregion Propagation rules #


# ----------------------------------------#
# region  Combining frames and origins   #
# ----------------------------------------#

ECLIP = scb.Frame("ECLIPJ2000")


@pytest.mark.parametrize(
    "op, name",
    [
        (lambda a, b: a + b, "add"),
        (lambda a, b: a - b, "subtract"),
        (lambda a, b: a == b, "compare"),
        (lambda a, b: a < b, "compare"),
        (lambda a, b: a.cross(b), "cross"),
        (lambda a, b: a.append(b), "append"),
    ],
)
def test_different_origins_raise(op, name):
    with pytest.raises(OriginMismatchError, match=f"Cannot {name} values about origin EARTH and origin SUN"):
        op(pos(origin="EARTH"), pos(origin="SUN"))


def test_assignment_with_different_origin_raises():
    a = pos(origin="EARTH")
    with pytest.raises(OriginMismatchError, match="Cannot assign"):
        a[0:3] = pos(origin="SUN")


def test_origin_error_explains_chaining():
    with pytest.raises(OriginMismatchError, match="Chaining positions"):
        pos(origin="EARTH") + pos(origin="SUN")


def test_fixed_axes_are_combined_in_the_left_operands_frame():
    """J2000 and ECLIPJ2000 differ by a constant rotation: no epoch needed."""
    b_values = np.array([1.0, 2.0, 3.0])
    b = ArrayWFrame(b_values, km, ECLIP, origin="EARTH")
    out = pos(origin="EARTH") + b
    b_in_j2000 = np.array(spice.pxform("ECLIPJ2000", "J2000", 0.0)) @ b_values
    np.testing.assert_allclose(out.quantity.values, [7000.0, 0, 0] + b_in_j2000, atol=1e-12)
    assert out.frame == J2000.with_origin("EARTH")
    # the other way round, the result is in ECLIPJ2000
    assert (b + pos(origin="EARTH")).frame.name == "ECLIPJ2000"


def test_fixed_axes_for_histories_and_comparisons():
    a = ArrayWFrame(np.tile([1.0, 0, 0], (4, 1)), km, J2000)
    b = a.to(frame="ECLIPJ2000", epochs=np.zeros(4))
    np.testing.assert_allclose((a - b).quantity.values, 0.0, atol=1e-12)
    a2 = ArrayWFrame(np.tile([1.0, 0, 0], (4, 1)), km, J2000)
    a2[0] = b[0]
    np.testing.assert_allclose(a2.quantity.values[0], [1.0, 0, 0], atol=1e-12)


def test_rotating_axes_raise():
    with pytest.raises(RotatingAxesError, match="IAU_EARTH and J2000 axes: they rotate relative"):
        pos() + ArrayWFrame(np.zeros(3), km, scb.Frame("IAU_EARTH"))


def test_unknown_axes_relation_raises(monkeypatch):
    monkeypatch.setattr(scb.SpiceManager, "frames_fixed_relative", classmethod(lambda cls, a, b: None))
    with pytest.raises(AxesRelationUnknownError, match="cannot tell"):
        pos() + ArrayWFrame(np.zeros(3), km, ECLIP)


def test_only_three_vectors_are_re_expressed():
    with pytest.raises(FrameMismatchError, match="only 3-vectors"):
        ArrayWFrame(np.zeros(4), km, J2000) + ArrayWFrame(np.zeros(4), km, ECLIP)


def test_frame_and_no_frame_raise():
    with pytest.raises(FrameMismatchError, match="one with no frame"):
        pos().cross(ArrayWFrame(scb.ArrayWUnits(np.zeros(3), km), None))


def test_errors_are_value_errors():
    assert issubclass(FrameMismatchError, ValueError)
    for cls in (RotatingAxesError, AxesRelationUnknownError, OriginMismatchError):
        assert issubclass(cls, FrameMismatchError)


@pytest.mark.parametrize(
    "a, b, fixed",
    [("J2000", "ECLIPJ2000", True), ("J2000", "J2000", True), ("J2000", "IAU_EARTH", False),
     ("IAU_EARTH", "IAU_MARS", False)],
)
def test_frames_fixed_relative(a, b, fixed):
    assert scb.SpiceManager.frames_fixed_relative(a, b) is fixed




# ----------------------------#
# region  ArrayWFrame.to     #
# ----------------------------#

import spiceypy as spice

# 2028 Feb 8 00:00:00 TDB (no str2et here: kernels load after collection)
ETS = 886852800.0 + np.arange(0.0, 3600.0, 600.0)


def positions(origin="EARTH", units=km):
    values = np.column_stack([7000.0 * np.cos(ETS / 1e3), 7000.0 * np.sin(ETS / 1e3), np.zeros_like(ETS)])
    scale = scb.ArrayWUnits(1.0, km).convert_to(units).values
    return ArrayWFrame(values * scale, units, J2000, origin=origin), values


def test_to_shifts_origin_and_rotates():
    p, values = positions()
    out = p.to(frame="ECLIPJ2000", origin="SUN", epochs=ETS)
    expected = [
        np.array(spice.pxform("J2000", "ECLIPJ2000", et))
        @ (v + np.array(spice.spkpos("EARTH", et, "J2000", "NONE", "SUN")[0]))
        for et, v in zip(ETS, values)
    ]
    np.testing.assert_allclose(out.quantity.values, expected, rtol=1e-13)
    assert out.frame.name == "ECLIPJ2000" and out.origin == "SUN"
    assert p.frame.name == "J2000" and p.origin == "EARTH"  # unchanged


def test_to_keeps_units():
    m = scb.Units.get_units("m")
    p_m, _ = positions(units=m)
    p_km, _ = positions()
    out_m = p_m.to(origin="SUN", epochs=ETS)
    out_km = p_km.to(origin="SUN", epochs=ETS)
    assert out_m.quantity.units == m
    np.testing.assert_allclose(out_m.quantity.values / 1e3, out_km.quantity.values, rtol=1e-12)


def test_to_rotates_free_vectors_without_an_origin():
    d = ArrayWFrame(np.tile([1.0, 0.0, 0.0], (len(ETS), 1)), km, J2000)
    out = d.to(frame="IAU_EARTH", epochs=ETS)
    expected = [np.array(spice.pxform("J2000", "IAU_EARTH", et)) @ [1.0, 0, 0] for et in ETS]
    np.testing.assert_allclose(out.quantity.values, expected, atol=1e-15)
    assert out.origin is None


def test_to_single_vector():
    p = pos(origin="EARTH")
    out = p.to(origin="SUN", epochs=ETS[0])
    assert out.shape == (3,)


@pytest.mark.parametrize(
    "make, kwargs, match",
    [
        (lambda: pos(), {"origin": "SUN", "epochs": ETS[0]}, "has none"),
        (lambda: pos(origin="EARTH"), {"frame": "ECLIPJ2000"}, "epochs are required"),
        (lambda: ArrayWFrame(np.array([1.0, 0, 0]), km / sec, J2000, origin="EARTH"),
         {"origin": "SUN", "epochs": ETS[0]}, "velocity's origin follows its position"),
    ],
    ids=["no origin to shift", "missing epochs", "velocity origin shift"],
)
def test_to_input_errors(make, kwargs, match):
    with pytest.raises(ValueError, match=match):
        make().to(**kwargs)


def test_to_takes_the_origin_from_a_target_frame():
    p, values = positions()
    out = p.to(frame=scb.Frame("ECLIPJ2000", origin="SUN"), epochs=ETS)
    assert out.origin == "SUN" and out.frame == scb.Frame("ECLIPJ2000", origin="SUN")
    np.testing.assert_allclose(
        out.quantity.values, p.to(frame="ECLIPJ2000", origin="SUN", epochs=ETS).quantity.values
    )
    with pytest.raises(ValueError, match="contradicts the target frame's origin"):
        p.to(frame=scb.Frame("ECLIPJ2000", origin="SUN"), origin="MARS", epochs=ETS)


def test_to_with_nothing_to_do_returns_a_copy():
    p = pos(origin="EARTH")
    out = p.to()
    assert out is not p and out.origin == "EARTH" and out.quantity is p.quantity


def velocities(units=km / sec):
    return ArrayWFrame(np.tile([0.0, 7.5, 0.0], (len(ETS), 1)), units, J2000)


def test_to_refuses_a_velocity_into_a_rotating_frame():
    with pytest.raises(ValueError, match="J2000 and IAU_EARTH rotate relative to each other"):
        velocities().to(frame="IAU_EARTH", epochs=ETS)


def test_to_rotates_a_velocity_between_fixed_frames():
    out = velocities().to(frame="ECLIPJ2000", epochs=ETS)
    expected = [np.array(spice.pxform("J2000", "ECLIPJ2000", et)) @ [0.0, 7.5, 0.0] for et in ETS]
    np.testing.assert_allclose(out.quantity.values, expected, atol=1e-14)


def test_to_refuses_a_velocity_origin_change():
    v = ArrayWFrame(np.array([0.0, 7.5, 0.0]), km / sec, J2000, origin="EARTH")
    with pytest.raises(ValueError, match="velocity's origin follows its position"):
        v.to(origin="SUN", epochs=ETS[0])


def test_velocity_guard_reads_the_dimension_not_the_units():
    m = scb.Units.get_units("m")
    with pytest.raises(ValueError, match="rotate relative"):
        velocities(m / sec).to(frame="IAU_EARTH", epochs=ETS)


@pytest.mark.parametrize(
    "a, b, rotates",
    [("J2000", "IAU_EARTH", True), ("J2000", "ECLIPJ2000", False), ("J2000", "J2000", False),
     ("IAU_EARTH", "IAU_MARS", True)],
)
def test_frames_rotate_relative(a, b, rotates):
    assert scb.SpiceManager.frames_rotate_relative(a, b, ETS) is rotates


# endregion ArrayWFrame.to #
