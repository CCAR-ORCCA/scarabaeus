# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==============================================#
#  Unit Tests for the ParameterHistory class    #
# ==============================================#
from types import SimpleNamespace

import numpy as np
import pytest

import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

kg, km, sec = scb.Units.get_units(["kg", "km", "sec"])
J2000 = scb.Frame("J2000")
DT = 60.0


def spacecraft(name, spice_id):
    return scb.Spacecraft(
        name, spice_id, scb.ArrayWUnits(1000.0, kg),
        scb.ArrayWUnits(1e-8, km**2), scb.ArrayWUnits(1.2, None),
    )


@pytest.fixture
def sc():
    return spacecraft("PhSc", -1801)


@pytest.fixture
def earth():
    return scb.CelestialBody.from_constants("EARTH")


@pytest.fixture
def two_epochs():
    return scb.EpochArray(np.array([700000000.0, 700003600.0]), "TDB")


# --------------------------#
# region  Storage and keys #
# --------------------------#


def test_static_is_one_value_and_dynamic_one_row_per_epoch(sc, two_epochs):
    hist = scb.ParameterHistory(two_epochs, [
        ("eta_srp", sc, "static", scb.ArrayWUnits(np.array([1.2]), None)),
        ("fogm", sc, "dynamic", scb.ArrayWUnits(np.array([1e-9, 2e-9]), km / sec**2)),
    ])
    assert hist["eta_srp"].shape == (1,)
    assert hist["fogm"].shape == (2, 1)
    assert hist.is_static("eta_srp") and not hist.is_static("fogm")
    assert hist.names() == ["eta_srp", "fogm"]
    assert hist.keys() == [("eta_srp", sc), ("fogm", sc)]
    assert len(hist) == 2 and "fogm" in hist and "gm" not in hist


def test_values_without_a_frame_are_array_w_units(sc, two_epochs):
    """A frame-less ArrayWFrame is stored as its ArrayWUnits; a framed one keeps its frame."""
    hist = scb.ParameterHistory(two_epochs, [
        ("eta_srp", sc, "static", scb.ArrayWFrame(scb.ArrayWUnits(np.array([1.2]), None), None)),
        ("dv_man", sc, "static", scb.ArrayWFrame(np.array([0.0, 1e-3, 0.0]), km / sec, J2000)),
    ])
    assert type(hist["eta_srp"]) is scb.ArrayWUnits
    assert isinstance(hist["dv_man"], scb.ArrayWFrame)
    assert hist["dv_man"].frame == J2000
    assert hist["dv_man"].shape == (3,)


def test_shared_name_needs_the_owner(two_epochs):
    dss14, dss63 = scb.GroundStation("DSS-14"), scb.GroundStation("DSS-63")
    hist = scb.ParameterHistory(two_epochs, [
        ("range_bias", dss14, "static", scb.ArrayWUnits(np.array([0.01]), km)),
        ("range_bias", dss63, "static", scb.ArrayWUnits(np.array([0.02]), km)),
    ])
    with pytest.raises(scb.ParameterHistory.AmbiguousParameterError, match="DSS-14.*DSS-63"):
        hist["range_bias"]
    assert float(hist["range_bias", "DSS-63"].values) == pytest.approx(0.02)
    assert float(hist["range_bias", "dss-14"].values) == pytest.approx(0.01)
    assert hist["range_bias", dss63] is hist["range_bias", "DSS-63"]
    assert hist.owner(("range_bias", "DSS-14")) is dss14


def test_a_station_at_the_geocentre_is_not_the_earth(sc, earth, two_epochs):
    """A station with the Earth's SPICE id (399, at the geocentre) owns its parameters apart from the Earth's: it is
    never propagated, it is not the same owner, and its id alone does not pick between the two."""
    station = scb.GroundStation("geocenter", 399)
    entries = [
        ("position", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000)),
        ("velocity", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(np.array([0.0, 7.5, 0.0]), km / sec, J2000)),
        ("position", 3, "estimated", "dynamic", earth, scb.ArrayWFrame(np.zeros(3), km, J2000)),
        ("velocity", 3, "estimated", "dynamic", earth, scb.ArrayWFrame(np.zeros(3), km / sec, J2000)),
        ("bias", 1, "estimated", "static", earth, scb.ArrayWFrame(scb.ArrayWUnits(0.5, km), None)),
        ("bias", 1, "estimated", "static", station, scb.ArrayWFrame(scb.ArrayWUnits(0.01, km), None)),
    ]
    owners = lambda selected: [e[4] for e in selected]  # noqa: E731
    # The Earth's trajectory carries its own bias; the host (the first body, or the one named) the station's
    assert owners(scb.StateDefinition.parameter_entries(entries, 399)) == [earth]
    assert owners(scb.StateDefinition.parameter_entries(entries, sc.spice_id)) == [station]
    assert owners(scb.StateDefinition.parameter_entries(entries, 399, 399)) == [earth, station]
    assert owners(scb.StateDefinition.parameter_entries(entries, sc.spice_id, 399)) == []

    assert not scb.ParameterHistory._same_owner(station, earth)
    assert scb.ParameterHistory._same_owner(earth, scb.CelestialBody.from_constants("EARTH"))
    assert scb.ParameterHistory._same_owner(station, scb.GroundStation("geocenter", 399))

    # Both in one history: the id is ambiguous, the objects and names are not
    hist = scb.ParameterHistory(two_epochs, [
        ("bias", earth, "static", scb.ArrayWUnits(0.5, km)),
        ("bias", station, "static", scb.ArrayWUnits(0.01, km)),
    ])
    assert float(hist["bias", station].values) == pytest.approx(0.01)
    assert float(hist["bias", earth].values) == pytest.approx(0.5)
    assert float(hist["bias", "geocenter"].values) == pytest.approx(0.01)
    with pytest.raises(scb.ParameterHistory.AmbiguousParameterError, match="more than one owner"):
        hist["bias", 399]
    # The same in an estimate history
    estimates = scb.EstimateHistory(two_epochs, [
        ("bias", earth, "estimated", np.full((2, 1), 0.5), None, "static"),
        ("bias", station, "estimated", np.full((2, 1), 0.01), None, "static"),
    ])
    np.testing.assert_allclose(np.asarray(getattr(estimates["bias", station], "values", estimates["bias", station])),
                               0.01)
    with pytest.raises(scb.ParameterHistory.AmbiguousParameterError, match="more than one owner"):
        estimates["bias", 399]


def test_owner_by_spice_id(sc, two_epochs):
    hist = scb.ParameterHistory(two_epochs, [("eta_srp", sc, "static", scb.ArrayWUnits(1.2, None))])
    assert float(hist["eta_srp", -1801].values) == pytest.approx(1.2)
    with pytest.raises(KeyError):
        hist["eta_srp", -1]


def test_rejects_bad_entries(sc, two_epochs):
    with pytest.raises(ValueError, match="dynamics"):
        scb.ParameterHistory(two_epochs, [("eta_srp", sc, "bogus", scb.ArrayWUnits(1.2, None))])
    with pytest.raises(ValueError, match="3 rows, but the arc has 2"):
        scb.ParameterHistory(two_epochs, [("fogm", sc, "dynamic", scb.ArrayWUnits(np.ones(3), None))])
    with pytest.raises(ValueError, match="already present"):
        scb.ParameterHistory(two_epochs, [
            ("eta_srp", sc, "static", scb.ArrayWUnits(1.2, None)),
            ("eta_srp", sc, "static", scb.ArrayWUnits(1.3, None)),
        ])


# endregion Storage and keys #


# ----------------------------#
# region  From a Trajectory  #
# ----------------------------#


def test_single_arc_trajectory(sc, earth, two_epochs):
    pos = scb.ArrayWFrame(np.array([[7000.0, 0.0, 0.0], [7001.0, 0.1, 0.05]]), km, J2000)
    vel = scb.ArrayWFrame(np.array([[0.0, 7.5, 0.0], [0.0, 7.55, 0.0]]), km / sec, J2000)
    state = scb.StateArray(two_epochs, earth, state=scb.StateDefinition()
                           .position(sc, pos)
                           .velocity(sc, vel)
                           .param("eta_srp", sc, scb.ArrayWFrame(scb.ArrayWUnits(np.array([1.2]), None), None),
                                  dynamics="static"))
    traj = scb.Trajectory(state_array=state, degree_poly=1)

    hist = traj.parameter_history()
    assert hist.keys() == [("eta_srp", sc)]
    assert type(hist["eta_srp"]) is scb.ArrayWUnits
    assert hist["eta_srp"].shape == (1,)
    assert hist.epochs is state.epoch
    assert traj.parameter_history(0).keys() == hist.keys()
    with pytest.raises(IndexError):
        traj.parameter_history(1)


def test_multi_leg_trajectory_has_one_history_per_leg(sc, earth):
    """The maneuver is a parameter of the second leg only, with one value for that leg."""
    t0 = 700000000.0
    x0 = np.array([7000.0, 0.0, 0.0, 0.0, 7.546, 0.0])
    dv = scb.ArrayWFrame(np.array([0.0, 5e-3, 2e-3]), km / sec, J2000)
    leg1 = scb.StateArray(
        epoch=scb.EpochArray(np.array([t0]), sys="TDB")[0], origin=earth,
        state=scb.StateDefinition()
        .position(sc, scb.ArrayWFrame(x0[:3], km, J2000))
        .velocity(sc, scb.ArrayWFrame(x0[3:], km / sec, J2000)),
    )
    leg2 = scb.StateArray(
        epoch=scb.EpochArray(np.zeros(1), sys="TDB"), origin=earth,
        state=scb.StateDefinition.empty_pv(sc, frame=J2000).param(
            "dv_man", sc, dv, estimation="estimated", dynamics="static"
        ),
    )
    span = scb.EpochArray(np.arange(t0, t0 + 600.0 + DT / 2, DT), sys="TDB")
    forces = scb.ForceModelTranslation(primary_body=sc)
    p1 = scb.Propagator(primary_body=sc, state_vector=leg1, tspan=span, force_models=forces, display_progress=False)
    p2 = scb.Propagator(primary_body=sc, state_vector=leg2, tspan=span, force_models=forces, display_progress=False)
    sequence = scb.MissionSequence("ph_seq")
    sequence.addLeg("leg 1", scb.ArrayWUnits(600.0, sec), leg1, p1, scb.ArrayWUnits(DT, sec))
    sequence.addBurn("burn", scb.ImpulsiveBurn(delta_v=dv), p1)
    sequence.addLeg("leg 2", scb.ArrayWUnits(600.0, sec), leg2, p2, scb.ArrayWUnits(DT, sec))
    traj = scb.Trajectory(leg_array=sequence.propagate(verbose=False))

    with pytest.raises(ValueError, match="2 legs"):
        traj.parameter_history()
    assert len(traj.parameter_history(0)) == 0
    second = traj.parameter_history(1)
    assert second.names() == ["dv_man"]
    assert second.owner("dv_man").spice_id == sc.spice_id
    assert ("dv_man", sc) in second  # the propagator's copy of sc still matches
    assert second.is_static("dv_man")
    assert isinstance(second["dv_man"], scb.ArrayWFrame)
    np.testing.assert_allclose(second["dv_man"].quantity.values, dv.quantity.values)
    assert len(second.epochs) == 11


# endregion From a Trajectory #


# ------------------------------#
# region  Values between epochs #
# ------------------------------#


def test_static_parameters_are_not_interpolated(sc, two_epochs):
    hist = scb.ParameterHistory(two_epochs, [("eta_srp", sc, "static", scb.ArrayWUnits(1.2, None))])
    at = hist.at(np.array([700001800.0]))
    assert float(at["eta_srp"].values) == 1.2
    assert at.is_static("eta_srp")


def test_dynamic_parameters_follow_a_cubic_exactly(sc):
    """A cubic in time is reproduced exactly by the degree-3 Lagrange interpolation."""
    t = 700000000.0 + np.arange(0.0, 600.0, 60.0)
    cubic = lambda tt: 1e-9 * ((tt - t[0]) / 60.0) ** 3 - 2e-9 * (tt - t[0]) / 60.0
    hist = scb.ParameterHistory(
        scb.EpochArray(t, sys="TDB"),
        [("fogm", sc, "dynamic", scb.ArrayWFrame(cubic(t)[:, None] * np.ones((1, 3)), km / sec**2, J2000))],
    )
    tq = np.array([t[0], 700000017.0, 700000333.3, t[-1]])
    at = hist.at(tq)
    np.testing.assert_allclose(at["fogm"].quantity.values, cubic(tq)[:, None] * np.ones((1, 3)), rtol=1e-9, atol=1e-21)
    assert at["fogm"].frame == J2000
    assert at.epochs.size == 4


def test_a_linear_fit_over_the_arc_is_gone(sc):
    """A first-order Gauss–Markov decay is recovered at the samples, not flattened to a line."""
    t = 700000000.0 + np.arange(0.0, 3600.0 * 6 + 1, 600.0)
    decay = 1e-8 * np.exp(-(t - t[0]) / 3600.0)
    hist = scb.ParameterHistory(scb.EpochArray(t, sys="TDB"), [("fogm", sc, "dynamic", scb.ArrayWUnits(decay, km / sec**2))])
    np.testing.assert_allclose(hist.at(t)["fogm"].values.ravel(), decay, rtol=1e-12)
    mid = t[:-1] + 300.0
    np.testing.assert_allclose(
        hist.at(mid)["fogm"].values.ravel(), 1e-8 * np.exp(-(mid - t[0]) / 3600.0), rtol=1e-4
    )


def test_no_polynomial_spans_a_break(sc):
    """A repeated epoch is a discontinuity: each side is interpolated on its own, the epoch takes the later value."""
    t = 700000000.0 + np.array([0.0, 60.0, 120.0, 120.0, 180.0, 240.0])
    v = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    hist = scb.ParameterHistory(scb.EpochArray(t, sys="TDB"), [("pfogm", sc, "dynamic", scb.ArrayWUnits(v, None))])
    at = hist.at(t[0] + np.array([30.0, 90.0, 120.0, 150.0, 210.0]))
    np.testing.assert_allclose(at["pfogm"].values.ravel(), [1.0, 1.0, 5.0, 5.0, 5.0])


def test_no_extrapolation(sc, two_epochs):
    hist = scb.ParameterHistory(two_epochs, [("fogm", sc, "dynamic", scb.ArrayWUnits(np.array([1.0, 2.0]), None))])
    with pytest.raises(ValueError, match="outside the arc"):
        hist.at(np.array([700007200.0]))
    # The tolerance is absolute: a minute past the end is outside, a rounding error is not
    with pytest.raises(ValueError, match="outside the arc"):
        hist.at(np.array([700003660.0]))
    np.testing.assert_allclose(hist.at(np.array([700003600.0 + 1e-7]))[("fogm", sc)].values, [2.0])


def test_stacked_is_in_state_order(sc, two_epochs):
    hist = scb.ParameterHistory(two_epochs, [
        ("eta_srp", sc, "static", scb.ArrayWUnits(1.2, None)),
        ("dv_man", sc, "static", scb.ArrayWFrame(np.array([0.0, 1e-3, 2e-3]), km / sec, J2000)),
        ("fogm", sc, "dynamic", scb.ArrayWUnits(np.array([3.0, 4.0]), None)),
    ])
    np.testing.assert_allclose(hist.stacked(), [[1.2, 0.0, 1e-3, 2e-3, 3.0], [1.2, 0.0, 1e-3, 2e-3, 4.0]])


# endregion Values between epochs #


# -----------------#
# region  Files   #
# -----------------#


@pytest.mark.parametrize("fmt, ext", [("json", ".json"), ("pickle", ".pkl")])
def test_file_round_trip(sc, two_epochs, tmp_path, fmt, ext):
    dss14 = scb.GroundStation("DSS-14")
    hist = scb.ParameterHistory(two_epochs, [
        ("eta_srp", sc, "static", scb.ArrayWUnits(1.2, None)),
        ("dv_man", sc, "static", scb.ArrayWFrame(np.array([0.0, 1e-3, 2e-3]), km / sec, J2000)),
        ("fogm", sc, "dynamic", scb.ArrayWUnits(np.array([1e-9, 2e-9]), km / sec**2)),
        ("range_bias", dss14, "static", scb.ArrayWUnits(0.01, km)),
    ])
    path = scb.ParameterHistory.write(tmp_path / "traj_parameters", [(sc.spice_id, 399, J2000, hist)], fmt)
    assert path.endswith(ext)

    (arc,) = scb.ParameterHistory.read(path)
    assert (arc["body_ID"], arc["origin_ID"], arc["reference_frame"]) == (sc.spice_id, 399, "J2000")
    back = arc["history"]
    assert back.names() == hist.names()
    assert [back.dynamics(k) for k in back.names()] == ["static", "static", "dynamic", "static"]
    assert back.owner("eta_srp").spice_id == sc.spice_id
    assert ("eta_srp", sc) in back and ("range_bias", "DSS-14") in back
    assert back["dv_man"].frame == J2000 and type(back["eta_srp"]) is scb.ArrayWUnits
    assert back["fogm"].units == km / sec**2 and back["range_bias"].units == km
    np.testing.assert_allclose(back.stacked(), hist.stacked())
    np.testing.assert_allclose(back.epochs.et, two_epochs.et)


def test_read_refuses_the_old_fitted_sidecar(tmp_path):
    old = tmp_path / "old_parameters.json"
    old.write_text('{"body_ID": -1, "origin_ID": 399, "reference_frame": "J2000", "epochsTDB": [0, 1], "parameters": [[1], [2]]}')
    with pytest.raises(ValueError, match="not a scarabaeus.ParameterHistory file"):
        scb.ParameterHistory.read(old)


def test_trajectory_writes_the_file_and_get_state_reads_memory(sc, earth, tmp_path):
    """get_state answers from the trajectory, even with the file gone; write_to_spk writes the file."""
    epochs3 = scb.EpochArray(np.array([700000000.0, 700001800.0, 700003600.0]), "TDB")
    pos = scb.ArrayWFrame(np.array([[7000.0, 0.0, 0.0], [7000.5, 13.5, 0.0], [7001.0, 27.0, 0.0]]), km, J2000)
    vel = scb.ArrayWFrame(np.array([[0.0, 7.5, 0.0], [0.0, 7.5, 0.0], [0.0, 7.5, 0.0]]), km / sec, J2000)
    fogm = scb.ArrayWFrame(scb.ArrayWUnits(np.array([1e-9, 2e-9, 3e-9]), km / sec**2), None)
    state = scb.StateArray(epochs3, earth, state=scb.StateDefinition()
                           .position(sc, pos)
                           .velocity(sc, vel)
                           .param("eta_srp", sc, scb.ArrayWFrame(scb.ArrayWUnits(np.array([1.2]), None), None),
                                  dynamics="static"))
    # A dynamic parameter is added as the propagator leaves it: one row per epoch
    state_def = list(state.state) + [("fogm", 1, "estimated", "dynamic", sc, fogm)]
    traj = scb.Trajectory(state_array=state, degree_poly=1)
    traj._state_array = SimpleNamespace(state=state_def, epoch=epochs3)

    spk = tmp_path / "traj.bsp"
    traj.write_to_spk(str(spk), append_if_exists=False)
    (arc,) = scb.ParameterHistory.read(tmp_path / "traj_parameters.json")
    assert arc["history"].names() == ["eta_srp", "fogm"]

    (tmp_path / "traj_parameters.json").unlink()
    params = traj.get_state(scb.EpochArray(np.array([700000900.0]), "TDB")[0])["parameters"]
    assert float(params["eta_srp"].values) == 1.2
    assert float(params["fogm"].values) == pytest.approx(1.5e-9)

    # A copy in other axes keeps its parameters, as leg 0 too, and writes them
    moved = traj.to(frame="ECLIPJ2000")
    assert moved.parameter_history(0).names() == ["eta_srp", "fogm"]
    moved.write_to_spk(str(tmp_path / "moved.bsp"), append_if_exists=False)
    (arc,) = scb.ParameterHistory.read(tmp_path / "moved_parameters.json")
    assert arc["history"].names() == ["eta_srp", "fogm"]


# endregion Files #


# ------------------------------------------#
# region  SpiceManager.get_parameters      #
# ------------------------------------------#


@pytest.fixture
def two_leg_file(sc, tmp_path):
    """A two-leg parameters file for ``sc`` about the Earth, plus a second body's arc.

    Leg 1 spans [0, 120] s and leg 2 [120, 240] s after T0; each holds a static
    eta_srp and a dynamic fogm that is linear in time.
    """
    t0 = 700000000.0
    other = spacecraft("Other", -1802)

    def leg(ts, eta, slope):
        epochs = scb.EpochArray(t0 + np.asarray(ts), "TDB")
        return scb.ParameterHistory(epochs, [
            ("eta_srp", sc, "static", scb.ArrayWUnits(eta, None)),
            ("fogm", sc, "dynamic", scb.ArrayWUnits(slope * np.asarray(ts), km / sec**2)),
        ])

    other_hist = scb.ParameterHistory(scb.EpochArray(t0 + np.array([0.0, 240.0]), "TDB"), [
        ("eta_srp", other, "static", scb.ArrayWUnits(9.9, None)),
    ])
    path = scb.ParameterHistory.write(tmp_path / "traj_parameters", [
        (sc.spice_id, 399, J2000, leg([0.0, 60.0, 120.0], 1.1, 1e-9)),
        (sc.spice_id, 399, J2000, leg([120.0, 180.0, 240.0], 1.3, 2e-9)),
        (other.spice_id, 399, J2000, other_hist),
    ])
    return t0, path


def test_get_parameters_reads_the_leg_covering_the_epochs(sc, two_leg_file):
    t0, path = two_leg_file
    params = scb.SpiceManager.get_parameters(sc, t0 + np.array([150.0, 210.0]), path)
    assert float(params["eta_srp"].values) == pytest.approx(1.3)
    np.testing.assert_allclose(params["fogm"].values.ravel(), 2e-9 * np.array([150.0, 210.0]))


def test_get_parameters_takes_the_later_leg_at_a_node(sc, two_leg_file):
    t0, path = two_leg_file
    params = scb.SpiceManager.get_parameters(sc.spice_id, t0 + 120.0, path)
    assert float(params["eta_srp"].values) == pytest.approx(1.3)


def test_get_parameters_finds_the_file_from_the_spk_or_folder(sc, two_leg_file, tmp_path):
    """Given the SPK or the folder, the lookup skips other sidecars in it."""
    t0, path = two_leg_file
    (tmp_path / "traj.bsp").write_bytes(b"")  # the lookup only needs the SPK to exist
    (tmp_path / "traj_settings.json").write_text('{"integrator": "RK4"}')
    (tmp_path / "old_parameters.json").write_text(
        '{"body_ID": -1801, "origin_ID": 399, "reference_frame": "J2000", "epochsTDB": [0, 1], "parameters": [[1], [2]]}'
    )
    for location in (tmp_path / "traj.bsp", tmp_path):
        params = scb.SpiceManager.get_parameters(sc, t0 + 30.0, location)
        assert float(params["eta_srp"].values) == pytest.approx(1.1)


def test_get_parameters_filters_by_origin_and_frame(sc, two_leg_file):
    t0, path = two_leg_file
    params = scb.SpiceManager.get_parameters(sc, t0 + 30.0, path, obsvr_bdy="EARTH", reference_frame=J2000)
    assert params.names() == ["eta_srp", "fogm"]
    with pytest.raises(scb.SpiceManager.SidecarNotFoundError, match="about origin 10"):
        scb.SpiceManager.get_parameters(sc, t0 + 30.0, path, obsvr_bdy="SUN")
    with pytest.raises(scb.SpiceManager.SidecarNotFoundError, match="frame 'ECLIPJ2000'"):
        scb.SpiceManager.get_parameters(sc, t0 + 30.0, path, reference_frame="ECLIPJ2000")


def test_get_parameters_errors(sc, two_leg_file):
    t0, path = two_leg_file
    with pytest.raises(scb.SpiceManager.SidecarNotFoundError, match="body -1999"):
        scb.SpiceManager.get_parameters(-1999, t0, path)
    with pytest.raises(ValueError, match="No single arc"):
        scb.SpiceManager.get_parameters(sc, t0 + np.array([60.0, 180.0]), path)


# endregion SpiceManager.get_parameters #
