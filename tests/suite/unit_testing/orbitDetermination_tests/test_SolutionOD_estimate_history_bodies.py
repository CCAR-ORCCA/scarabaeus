# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ====================================================================#
#  SolutionOD.estimate_history: several bodies in the state          #
# ====================================================================#
"""Each body's estimate at an update is its own reference at the update epoch plus its deviation.

Two Earth orbiters in one state, ranged from the geocentre (the testing kernels carry no station SPK), with
the first one's eta_srp considered, fitted by an LKF; the state lists them in either order, so the reference
trajectory's own body (the propagator's primary body, sc_one) is once first and once second. The stored
deviations are perturbed so every row has a correction to add.
"""
from pathlib import Path

import numpy as np
import pytest
import spiceypy as spice

import scarabaeus as scb
from scarabaeus.orbitDetermination.SolutionOD import SolutionOD

pytestmark = pytest.mark.skip(reason = 'NEED KERNEL UPDATES')

km, kg, sec = scb.Units.get_units(["km", "kg", "sec"])
J2000 = scb.Frame("J2000")

KERNELS = Path(__file__).parents[3] / "test_data" / "kernels"


@pytest.fixture(scope="module")
def test_kernels():
    """The testing kernels, loaded if an earlier module cleared the pool; unloaded after if loaded here."""
    loaded = {Path(spice.kdata(k, "ALL")[0]).name for k in range(spice.ktotal("ALL"))}
    mine = [str(KERNELS / sub / name) for sub, name in (("lsk", "naif0012.tls"), ("spk", "de440s.bsp"))
            if name not in loaded]
    for kernel in mine:
        spice.furnsh(kernel)
    yield
    for kernel in mine:
        spice.unload(kernel)


def _fit(order, out_dir):
    """(solution, sc_one, sc_two, filter) of one LKF pass: the primary body is sc_one, and the state lists the
    bodies in ``order`` ("12" or "21")."""
    unitless = scb.Units.get_units("unitless")
    t0 = float(np.asarray(scb.EpochArray("2028 Feb 8 00:00:00", sys="TDB").et).ravel()[0])
    t1 = t0 + 6 * 3600.0
    sc1 = scb.Spacecraft("sc_one", -60011, scb.ArrayWUnits(500.0, kg), scb.ArrayWUnits(1e-4, km**2),
                         scb.ArrayWUnits(1.5, None))
    sc2 = scb.Spacecraft("sc_two", -60012, scb.ArrayWUnits(500.0, kg), scb.ArrayWUnits(1e-4, km**2),
                         scb.ArrayWUnits(1.5, None))
    blocks = {
        "1": [("position", 3, "estimated", "dynamic", sc1, scb.ArrayWFrame(np.array([42164.0, 0.0, 0.0]), km, J2000)),
              ("velocity", 3, "estimated", "dynamic", sc1,
               scb.ArrayWFrame(np.array([0.0, 3.0746, 0.2]), km / sec, J2000))],
        "2": [("position", 3, "estimated", "dynamic", sc2, scb.ArrayWFrame(np.array([0.0, 26000.0, 0.0]), km, J2000)),
              ("velocity", 3, "estimated", "dynamic", sc2,
               scb.ArrayWFrame(np.array([-3.9, 0.0, 0.1]), km / sec, J2000))],
    }
    definition = scb.StateDefinition.from_components(blocks[order[0]] + blocks[order[1]] + [
        ("eta_srp", 1, "considered", "static", sc1, scb.ArrayWFrame(scb.ArrayWUnits(1.0, unitless), None))])
    state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"), origin=scb.CelestialBody.from_constants("Earth"),
                           state=definition)
    propagator = scb.Propagator(
        primary_body=sc1, state_vector=state, tspan=scb.EpochArray(np.arange(t0, t1 + 60.0, 60.0), sys="TDB"),
        force_models=[scb.ForceModelTranslation(primary_body=sc1, cannonball_SRP=True),
                      scb.ForceModelTranslation(primary_body=sc2)],
        display_progress=False,
    )
    station = scb.GroundStation("geocenter", 399)
    meas_epochs = scb.EpochArray(np.arange(t0 + 630.0, t1 - 600.0, 600.0), sys="TDB")  # off the 60 s grid
    measurements = scb.MeasurementSpec.from_dict([
        {"model": scb.RangeIdeal("R", station, sigma=scb.ArrayWUnits(1e-3, km), state_definition=definition),
         "dataset_name": "R", "epochs": meas_epochs},
    ])
    sigmas = [scb.ArrayWUnits(10.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3
    settings = scb.FilterSettings(
        initial_covariance=scb.CovarianceMatrix(2 * sigmas + [scb.ArrayWUnits(0.1, None)],
                                                scb.EpochArray(t0, sys="TDB"), from_list=True),
        output=scb.OutputSettings(solution_output_path=str(out_dir), solution_output_name="solution",
                                  save_reference_trajectory=False, save_estimated_trajectory=False),
    )
    od = scb.LKF(propagator=propagator, settings=settings, measurements=measurements,
                 traj_name="two.bsp", traj_dir=str(out_dir))
    solution, *_ = od.fit(max_iterations=1, verbose=False, traj_name="two.bsp", if_sequential_smooth=True)
    rng = np.random.default_rng(11)
    for name in ("deviation_est", "deviation_smooth"):
        dev = np.asarray(getattr(solution, name), dtype=float)
        setattr(solution, name, dev + rng.normal(scale=1e-3, size=dev.shape))
    solution.state_est = None  # formed again from the perturbed deviations
    return solution, sc1, sc2, od


@pytest.fixture(scope="module", params=["12", "21"], ids=["sc_one first", "sc_two first"])
def case(request, tmp_path_factory, test_kernels):
    """(solution, sc_one, sc_two): the primary body is sc_one, the state lists the bodies in the order given,
    and the reference trajectory is sc_one's."""
    solution, sc1, sc2, _ = _fit(request.param, tmp_path_factory.mktemp(f"two_bodies_{request.param}"))
    return solution, sc1, sc2


def _columns(solution, name, body):
    """The state columns of a body's component."""
    start = 0
    for entry in solution.filter.propagator.full_state_vector.state:
        if entry[0] == name and entry[4].spice_id == body.spice_id:
            return slice(start, start + int(entry[1]))
        start += int(entry[1])
    raise KeyError(name)


@pytest.mark.parametrize("smoothed", [False, True], ids=["filtered", "smoothed"])
def test_every_body_is_its_reference_at_the_update_plus_its_deviation(case, smoothed):
    solution, sc1, sc2 = case
    hist = solution.estimate_history(smoothed=smoothed)
    trajectory = solution.filter.trajectory
    assert trajectory.body.spice_id == sc1.spice_id  # the primary body, wherever the state lists it
    ets = np.asarray(hist.epochs.et, dtype=float).ravel()
    devs = np.asarray(solution.deviation_smooth if smoothed else solution.deviation_est, dtype=float)
    for body in (sc1, sc2):
        reference = np.asarray(scb.SpiceManager.get_states(body, ets, trajectory.ref_frame, trajectory.origin).values)
        np.testing.assert_allclose(hist["position", body].quantity.values,
                                   reference[:, :3] + devs[:, _columns(solution, "position", body)], rtol=0, atol=1e-9)
        np.testing.assert_allclose(hist["velocity", body].quantity.values,
                                   reference[:, 3:] + devs[:, _columns(solution, "velocity", body)], rtol=0, atol=1e-12)
    np.testing.assert_allclose(hist["eta_srp", sc1].values, 1.0 + devs[:, _columns(solution, "eta_srp", sc1)],
                               rtol=0, atol=1e-15)


def test_the_batch_gives_the_row_by_row_history_for_every_body(case, monkeypatch):
    solution, sc1, sc2 = case
    new = solution.estimate_history()
    assert solution._estimated_rows(new.epochs.et, solution.deviation_est) is not None  # the batch did the work
    with monkeypatch.context() as m:
        m.setattr(SolutionOD, "_estimated_rows", lambda self, ts, devs: None)
        old = solution.estimate_history()
    assert new.keys() == old.keys()
    for key in old.keys():
        np.testing.assert_allclose(getattr(new[key], "quantity", new[key]).values,
                                   getattr(old[key], "quantity", old[key]).values, rtol=1e-15, atol=0)


def test_the_history_records_each_component_dynamics(case):
    solution, sc1, sc2 = case
    hist = solution.estimate_history()
    assert hist.dynamics(("eta_srp", sc1)) == "static"
    assert hist.dynamics(("position", sc2)) == "dynamic" == hist.dynamics(("velocity", "sc_one"))
    assert hist.select([0, 2]).dynamics(("eta_srp", sc1)) == "static"


def test_state_errors_of_each_body_against_the_reference(case):
    """Estimate minus the reference trajectory, for either body: its deviation at every update."""
    solution, sc1, sc2 = case
    trajectory = solution.filter.trajectory
    for body in (sc1, sc2):
        ets, err, sig = solution.state_errors(trajectory, source="updates", use_smoothed=False, body=body)
        devs = np.asarray(solution.deviation_est, dtype=float)
        expected = np.c_[devs[:, _columns(solution, "position", body)], devs[:, _columns(solution, "velocity", body)]]
        np.testing.assert_allclose(err, expected, rtol=0, atol=1e-9)
        assert np.all(np.isfinite(sig)) and np.all(sig > 0)


def test_the_trajectory_gives_every_body(case):
    solution, sc1, sc2 = case
    trajectory = solution.filter.trajectory
    own = trajectory.body.spice_id
    assert [b.spice_id for b in trajectory.bodies()] == [own, sc2.spice_id if own == sc1.spice_id else sc1.spice_id]
    assert trajectory.propagates(sc2) and trajectory.propagates(-60012) and trajectory.propagates("SC_TWO")
    assert not trajectory.propagates(-60099)
    ets = np.asarray(solution.timestamps, dtype=float)[:5]
    reference = np.asarray(scb.SpiceManager.get_states(sc2, ets, trajectory.ref_frame, trajectory.origin).values)
    for body in (sc2, -60012, "sc_two"):
        _, position, velocity = trajectory.get_states(scb.EpochArray(ets, sys="TDB"), body=body)
        np.testing.assert_allclose(np.c_[position.quantity.values, velocity.quantity.values], reference,
                                   rtol=0, atol=1e-9)
    with pytest.raises(scb.Trajectory.BodyNotPropagatedError):
        trajectory.get_states(scb.EpochArray(ets, sys="TDB"), body=-60099)


def test_an_update_rotates_each_body_into_its_own_axes(case):
    """At an update, each body's position in the RTN axes of its own posterior is (|r|, 0, 0); the truth goes
    to the body it names, and a parameter's true value to its owner."""
    solution, sc1, sc2 = case
    hist = solution.estimate_history(smoothed=False)
    epoch = float(np.asarray(hist.epochs.et, dtype=float).ravel()[5])
    record = hist.epoch_record(epoch)
    out = SolutionOD.solution_at_epoch(record, frame="RTN", center="EARTH", origin="EARTH", truth=sc2,
                                       truth_values={("eta_srp", "sc_one"): 1.3})
    index = {(c["name"], c["spice_id"]): slice(c["index_start"], c["index_end"]) for c in out["components"]}
    for body in (sc1, sc2):
        radius = np.linalg.norm(hist["position", body].quantity.values[5])
        np.testing.assert_allclose(out["post_x"][index["position", body.spice_id]], [radius, 0.0, 0.0],
                                   rtol=0, atol=1e-6)
    assert np.all(np.isfinite(out["true_x"][index["position", sc2.spice_id]]))
    assert np.all(np.isnan(out["true_x"][index["position", sc1.spice_id]]))
    assert out["true_x"][index["eta_srp", sc1.spice_id]] == pytest.approx(1.3)


def _update_rows(solution, ts, smoothed=False):
    """The deviation of the update at each epoch (the last simultaneous one)."""
    timeline, devs, _ = solution._deviation_history(use_smoothed=smoothed)
    return np.stack([devs[solution._matching_epoch_index(timeline, t)] for t in ts])


def test_state_est_is_every_component_in_state_order(case):
    """A row of state_est is each body's reference at the measurement epoch plus its deviation, and the
    parameter's, in the state's own order: not the first six columns taken for the primary body."""
    solution, sc1, sc2 = case
    trajectory = solution.filter.trajectory
    ts = np.asarray(solution.timestamps, dtype=float)
    rows = _update_rows(solution, ts)
    states = solution.state_est
    assert states.shape == rows.shape
    for body in (sc1, sc2):
        reference = np.asarray(scb.SpiceManager.get_states(body, ts, trajectory.ref_frame, trajectory.origin).values)
        for name, part, atol in (("position", slice(0, 3), 1e-9), ("velocity", slice(3, 6), 1e-12)):
            columns = _columns(solution, name, body)
            np.testing.assert_allclose(states[:, columns], reference[:, part] + rows[:, columns], rtol=0, atol=atol)
    eta = _columns(solution, "eta_srp", sc1)
    np.testing.assert_allclose(states[:, eta], 1.0 + rows[:, eta], rtol=0, atol=1e-15)


def test_estimated_trajectory_is_the_trajectory_body(case):
    """estimated_trajectory gives the reference trajectory's own body (the primary) and its parameters, wherever
    the state lists them."""
    solution, sc1, sc2 = case
    ts = np.asarray(solution.timestamps, dtype=float)
    position, velocity, parameters = solution.estimated_trajectory(scb.EpochArray(ts, sys="TDB"), use_smoothed=False)
    states = solution.state_est
    np.testing.assert_allclose(position, states[:, _columns(solution, "position", sc1)], rtol=0, atol=1e-9)
    np.testing.assert_allclose(velocity, states[:, _columns(solution, "velocity", sc1)], rtol=0, atol=1e-12)
    np.testing.assert_allclose(parameters, states[:, _columns(solution, "eta_srp", sc1)], rtol=0, atol=1e-15)


def _values(state):
    return np.concatenate([np.asarray(entry[5].quantity.values, dtype=float).ravel() for entry in state.state])


def test_an_earlier_iteration_keeps_its_own_reference(tmp_path, test_kernels):
    """Once the filter re-linearizes, the solution of the pass before still reads the reference it was formed on:
    its estimate history, state_est, saved state and propagated states stay as they were, though SPICE now
    answers for both bodies from the new trajectory."""
    solution, sc1, sc2, od = _fit("21", tmp_path)
    trajectory = od.trajectory
    ts = np.asarray(solution.timestamps, dtype=float)
    before_history = solution.estimate_history()
    before_state = solution.state_est.copy()
    epochs = scb.EpochArray(np.array([ts[3], ts[0] + 1234.5]), sys="TDB")  # an update, and between two
    before_mapped = [_values(s) for s in solution.propagate_state(epochs, use_smoothed=False)]
    before_spk = {body: np.asarray(scb.SpiceManager.get_states(body, ts, trajectory.ref_frame,
                                                               trajectory.origin).values) for body in (sc1, sc2)}

    # Both bodies moved by 1 km: a new trajectory, and a new SPK for the same bodies
    shift = np.zeros(od.n)
    shift[[_columns(solution, "position", sc1).start, _columns(solution, "position", sc2).start]] = 1.0
    od._reinitialize(state_deviation=shift.reshape(-1, 1), traj_name="two_it2.bsp")
    assert od.trajectory is not trajectory and solution._reference_trajectory is trajectory
    assert od._open_solutions == []
    for body in (sc1, sc2):
        now = np.asarray(scb.SpiceManager.get_states(body, ts, trajectory.ref_frame, trajectory.origin).values)
        assert np.abs(now[:, 0] - before_spk[body][:, 0]).min() > 0.5  # SPICE answers from the new SPK

    solution.state_est = None
    np.testing.assert_allclose(solution.state_est, before_state, rtol=0, atol=1e-12)
    np.testing.assert_allclose(solution._solution_to_dict()["state_estimated"], before_state, rtol=0, atol=1e-12)
    after_history = solution.estimate_history()
    assert after_history.keys() == before_history.keys()
    for key in before_history.keys():
        np.testing.assert_allclose(getattr(after_history[key], "quantity", after_history[key]).values,
                                   getattr(before_history[key], "quantity", before_history[key]).values,
                                   rtol=0, atol=1e-12)
    after_mapped = [_values(s) for s in solution.propagate_state(epochs, use_smoothed=False)]
    # At the update, the kept reference (from the SPK) instead of an integration; between, the same integration
    np.testing.assert_allclose(after_mapped[0], before_mapped[0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(after_mapped[1], before_mapped[1], rtol=0, atol=1e-9)
    # An epoch it did not keep is refused, not read from the new SPK
    entries = list(solution._state_template().state)
    with pytest.raises(SolutionOD.ReferenceSupersededError, match="not one of them"):
        solution._reference_values([ts[0] + 1234.5], entries)
