# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
"""Physical regression checks for the public SolutionOD covariance mapper."""
import warnings
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'REDO OR REMOVE?')

EPOCH0 = 9e8
DAY = 86400.0


def ballistic_stm(epoch):
    return np.array([[1.0, epoch - EPOCH0], [0.0, 1.0]])


def ballistic_covariance(epoch, diagonal):
    dt = epoch - EPOCH0
    position, velocity = diagonal
    return np.array([[position + dt**2 * velocity, dt * velocity],
                     [dt * velocity, velocity]])


@pytest.fixture
def solution():
    # Two final updates; the second has received more information.
    times = EPOCH0 + np.array([DAY, 2 * DAY, 2 * DAY])
    history = np.array([ballistic_covariance(t, diagonal)
                        for t, diagonal in zip(times, (
                            (16.0, 4e-10), (4.0, 1e-10), (1.0, 1e-12)))])
    filt = SimpleNamespace(
        n=2, covariance_analysis=True, has_consider=False,
        settings=SimpleNamespace(output=scb.OutputSettings()),
        measurement_data=SimpleNamespace(get_spacecraft_times=lambda: times),
        trajectory=SimpleNamespace(get_STM=ballistic_stm),
        propagator=SimpleNamespace(full_state_vector=SimpleNamespace(
            epoch=scb.EpochArray(EPOCH0, sys="TDB"))),
        initial_covariance=SimpleNamespace(
            matrix_without_units=lambda: np.diag([100.0, 1e-8])),
        covariance_history=history,
        # The two-state model has no considered states to split off
        _split_consider_covariance=lambda idx_leg, P: (P, None),
    )
    return scb.SolutionOD(filt)


def mapped(solution, epochs, **kwargs):
    kwargs.setdefault("lookback_s", 0.0)
    return solution.propagate_covariance(
        scb.EpochArray(np.atleast_1d(epochs), sys="TDB"),
        use_smoothed=False, **kwargs,
    )


@pytest.mark.parametrize("offset,lookback,all_data,diagonal", [
    (-DAY, 0, False, (100.0, 1e-8)),  # Prior mapped backwards.
    (DAY / 2, 0, False, (100.0, 1e-8)),  # Before any measurements.
    (DAY, 0, False, (16.0, 4e-10)),
    (DAY + 3600, 0, False, (16.0, 4e-10)),  # ET tolerance must not skip an hour.
    (2 * DAY, 0, False, (1.0, 1e-12)),  # Include both updates at the cutoff.
    (2 * DAY + 3600, 0, False, (1.0, 1e-12)),  # Past last measurement, stored STM.
    (10 * DAY, 14 * DAY, False, (100.0, 1e-8)),  # Rolling cutoff before data.
    (15 * DAY, 14 * DAY, False, (16.0, 4e-10)),
    (DAY / 2, 0, True, (1.0, 1e-12)),
    (2 * DAY + 3600, 0, True, (1.0, 1e-12)),
])
def test_data_cutoffs_and_stm_mapping(solution, offset, lookback, all_data, diagonal):
    epoch = EPOCH0 + offset
    actual = mapped(solution, epoch, lookback_s=lookback, use_all_data=all_data)[0]
    np.testing.assert_allclose(actual, ballistic_covariance(epoch, diagonal),
                               rtol=1e-12, atol=1e-12)


def test_unsorted_history_and_repeated_requests_preserve_last_update(solution):
    order = [1, 0, 2]
    solution.timestamps = solution.timestamps[order]
    solution.covariance_est = solution.covariance_est[order]
    epochs = EPOCH0 + np.array([2 * DAY, DAY + 3600, 2 * DAY])
    actual = mapped(solution, epochs)
    for cov, t, diagonal in zip(actual, epochs, ((1, 1e-12), (16, 4e-10), (1, 1e-12))):
        np.testing.assert_allclose(cov, ballistic_covariance(t, diagonal))


def test_covariance_analysis_retains_consider_history_and_timeline(solution):
    filt = solution.filter
    filt.has_consider = True
    filt.covariance_consider_history = 2 * filt.covariance_history
    filt.timeline_times = solution.timestamps.copy()
    sol = scb.SolutionOD(filt)
    assert sol.covariance_consider is filt.covariance_consider_history
    np.testing.assert_array_equal(sol.timeline, filt.timeline_times)
    t = EPOCH0 + DAY / 2
    np.testing.assert_allclose(mapped(sol, t, use_all_data=True)[0],
                               ballistic_covariance(t, (2.0, 2e-12)))


def test_missing_consider_history_is_not_silently_ignored(solution):
    expected = mapped(solution, EPOCH0 + DAY)
    solution.filter.has_consider = True
    with pytest.warns(RuntimeWarning, match="no consider-augmented"):
        actual = mapped(solution, EPOCH0 + DAY)
    np.testing.assert_allclose(actual, expected)


def test_smoothed_consider_maps_smoothed_covariance_with_warning(solution):
    # Plotting maps the smoothed covariance with include_consider left True.
    solution.filter.has_consider = True
    solution.filter.covariance_consider_history = 2 * solution.covariance_est
    solution.covariance_smooth = [ballistic_covariance(t, (1.0, 1e-12))
                                  for t in solution.timestamps]
    t = EPOCH0 + DAY + 3600
    with pytest.warns(RuntimeWarning, match="smoothed covariance"):
        actual = solution.propagate_covariance(scb.EpochArray([t], sys="TDB"))[0]
    np.testing.assert_allclose(actual, ballistic_covariance(t, (1.0, 1e-12)))


def test_considered_acceleration_and_cross_covariance_are_mapped(solution):
    # A constant uncertain acceleration c: x(t)=x0+v0*dt+c*dt^2/2.
    # Retain both Var(c) and Cov(x0,c); mapping only the estimated block fails.
    def stm(epoch):
        dt = epoch - EPOCH0
        return np.array([[1, dt, dt**2/2], [0, 1, dt], [0, 0, 1]])
    prior = np.array([[4., 0., .1], [0., .01, 0.], [.1, 0., .25]])
    solution.filter.trajectory.get_STM = stm
    solution.filter.has_consider = True
    solution.timestamps = np.array([EPOCH0])
    solution.covariance_consider = [prior]
    solution.covariance_est = [np.diag([4., .01, 0.])]
    dt = 10.
    actual = mapped(solution, EPOCH0 + dt)[0]
    assert actual[0, 0] == pytest.approx(4 + dt**2*.01 + dt**4*.25/4 + dt**2*.1)
    assert actual[0, 2] == pytest.approx(.1 + dt**2*.25/2)
    assert actual[1, 2] == pytest.approx(dt*.25)
    assert actual[2, 2] == .25


def considered_acceleration(solution):
    """Estimated (p, v) and a considered constant acceleration c, with
    p(t) = p + v dt + c dt^2/2 and FilterOD's own split, stored once at
    EPOCH0 + 10 as the filters store them: the no-consider covariance
    [[Pxx, 0], [0, Pcc]] and the consider one
    [[Pxx + S Pcc S^T, S Pcc], [Pcc S^T, Pcc]]. S Pcc S^T outgrows Pxx.
    """
    def stm(epoch):
        dt = epoch - EPOCH0
        return np.array([[1., dt, dt**2/2], [0., 1., dt], [0., 0., 1.]])
    filt = solution.filter
    filt.trajectory.get_STM = stm
    filt.has_consider = True
    filt._leg_state_definition = lambda idx_leg: None
    filt._partition_indices = lambda definition: (np.array([0, 1]), np.array([2]), 3)
    filt._no_consider_covariance = scb.FilterOD._no_consider_covariance
    filt._split_consider_covariance = MethodType(scb.FilterOD._split_consider_covariance, filt)
    Pxx, Pcc, S = np.array([[4., .05], [.05, .01]]), np.array([[.25]]), np.array([[3.], [.5]])
    solution.timestamps = np.array([EPOCH0 + 10.])
    solution.covariance_est = [filt._no_consider_covariance([0, 1], [2], Pxx, Pcc)]
    solution.covariance_consider = [np.block([[Pxx + S @ Pcc @ S.T, S @ Pcc],
                                              [Pcc @ S.T, Pcc]])]

    def no_consider(dt):
        # The no-consider covariance dt after the stored epoch: the
        # estimated block maps with the estimated block of the STM alone
        Phi_x = stm(EPOCH0 + dt)[:2, :2]
        return filt._no_consider_covariance([0, 1], [2], Phi_x @ Pxx @ Phi_x.T, Pcc)
    return stm, no_consider


def test_no_consider_covariance_stays_conditional_when_mapped(solution):
    stm, no_consider = considered_acceleration(solution)
    t = EPOCH0 + 30.
    Phi = stm(t) @ np.linalg.inv(stm(EPOCH0 + 10.))
    np.testing.assert_allclose(mapped(solution, t)[0],
                               Phi @ solution.covariance_consider[0] @ Phi.T, rtol=1e-12)
    np.testing.assert_allclose(mapped(solution, t, include_consider=False)[0],
                               no_consider(20.), rtol=1e-10, atol=1e-12)
    # Without the consider covariance the no-consider one is mapped and split
    solution.covariance_consider = None
    np.testing.assert_allclose(mapped(solution, t, include_consider=False)[0],
                               no_consider(20.), rtol=1e-10, atol=1e-12)
    with pytest.warns(RuntimeWarning, match="no consider-augmented"):
        actual = mapped(solution, t)[0]
    np.testing.assert_allclose(actual, no_consider(20.), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("saved_consider", [True, False])
def test_epoch_solution_covariance_stays_conditional(solution, saved_consider):
    stm, no_consider = considered_acceleration(solution)
    joint = solution.covariance_consider[0]
    if not saved_consider:
        solution.covariance_consider = None
    out = solution._epoch_solution()
    assert out["epoch"] == EPOCH0
    np.testing.assert_allclose(out["covariance"], no_consider(-10.), rtol=1e-10, atol=1e-12)
    if saved_consider:
        A = np.linalg.inv(stm(EPOCH0 + 10.))
        np.testing.assert_allclose(out["covariance_consider"], A @ joint @ A.T, rtol=1e-12)
    else:
        assert out["covariance_consider"] is None


def test_smoothed_selection_and_rolling_cutoff_conflict(solution):
    solution.covariance_smooth = [ballistic_covariance(t, (1.0, 1e-12))
                                  for t in solution.timestamps]
    t = EPOCH0 + DAY + 3600
    actual = solution.propagate_covariance(scb.EpochArray([t], sys="TDB"))[0]
    np.testing.assert_allclose(actual, ballistic_covariance(t, (1.0, 1e-12)))
    with pytest.raises(ValueError, match="smoothed"):
        solution.propagate_covariance(scb.EpochArray([t], sys="TDB"), lookback_s=DAY)


def test_existing_default_mapping_convention_is_preserved(solution):
    # Other callers, including propagate_state_covariance, map the final
    # estimate inside the arc. They opt into a causal product explicitly.
    epochs = EPOCH0 + np.array([DAY/2, DAY+3600, 3*DAY])
    actual = solution.propagate_covariance(
        scb.EpochArray(epochs, sys="TDB"), use_smoothed=False)
    for cov, t, diagonal in zip(actual, epochs, ((16., 4e-10), (1., 1e-12), (1., 1e-12))):
        np.testing.assert_allclose(cov, ballistic_covariance(t, diagonal))


@pytest.mark.parametrize("kwargs", [
    {"lookback_s": -1}, {"lookback_s": np.nan},
    {"lookback_s": DAY, "use_all_data": True},
])
def test_invalid_cutoffs_raise(solution, kwargs):
    with pytest.raises(ValueError):
        mapped(solution, EPOCH0 + DAY, **kwargs)


def test_missing_prior_raises_and_override_has_its_own_epoch(solution):
    solution.filter.initial_covariance = None
    with pytest.raises(ValueError, match="prior covariance"):
        mapped(solution, EPOCH0 + DAY/2)
    prior_t = EPOCH0 + 100
    t = EPOCH0 + 200
    actual = mapped(solution, t, apriori_epoch=prior_t,
                    apriori_covariance=np.diag([9., .04]))[0]
    np.testing.assert_allclose(actual, [[409., 4.], [4., .04]])


def test_timeline_shape_mismatch_raises(solution):
    solution.timeline = solution.timestamps[:1]
    with pytest.raises(ValueError, match="timeline lengths"):
        mapped(solution, EPOCH0 + DAY)


def test_sequence_uses_event_rows_and_keeps_simultaneous_updates(solution):
    solution.filter.flag_sequence = True
    solution.filter.legs_epochs = [np.array([EPOCH0, EPOCH0+10]),
                                   np.array([EPOCH0+10, EPOCH0+20])]
    solution.timeline = EPOCH0 + np.array([0., 10., 10., 15.])
    solution.covariance_est = [np.eye(2)*p for p in (100., 50., 25., 4.)]
    solution.filter.trajectory.get_STM_sequence = (
        lambda epoch, idx_leg: np.array([[1., epoch-EPOCH0-10*idx_leg], [0., 1.]])
    )
    actual = mapped(solution, EPOCH0 + np.array([10., 12., 15.]))
    np.testing.assert_array_equal(actual[0], np.eye(2)*25.)
    np.testing.assert_allclose(actual[1], [[125., 50.], [50., 25.]])
    np.testing.assert_array_equal(actual[2], np.eye(2)*4.)


def burn_sequence(solution):
    """Two legs split by an impulsive burn at EPOCH0 + 10 whose velocity change
    the second leg estimates: states (p, v) before it and (p, v, dv) after,
    with p(t) = p + (v + dv)(t - 10) and the jump Phi_1(10) adding dv to v.

    The node mappings record their calls; the forward one augments dv at
    variance 0.01 and the backward one reduces to (p, v), which is exact here
    since the first leg drops nothing.
    """
    calls = []
    filt = solution.filter
    filt.flag_sequence = True
    filt.legs_epochs = [EPOCH0 + np.array([0., 10.]), EPOCH0 + np.array([10., 20.])]

    def get_STM_sequence(epoch, idx_leg):
        if idx_leg == 0:
            return ballistic_stm(epoch)
        dt = epoch - EPOCH0 - 10.
        return np.array([[1., dt, dt], [0., 1., 1.], [0., 0., 1.]])

    def forward(counter_events, P, flag_forward=True):
        calls.append(("forward", counter_events, P))
        return np.block([[P, np.zeros((2, 1))], [np.zeros((1, 2)), 0.01]])

    def backward(counter_events, dx, P, dx_node, P_node, node_information=None):
        calls.append(("backward", counter_events, P, P_node))
        return None, P[:2, :2]

    filt.trajectory.get_STM_sequence = get_STM_sequence
    filt._map_covariance_definition_node = forward
    filt._map_back_across_node = backward
    solution.timeline = EPOCH0 + np.array([5., 10., 15.])
    solution.covariance_est = [np.diag([4., 0.01]), np.diag([3., 0.02, 0.01]),
                               np.array([[2., 0.1, 0.], [0.1, 0.02, 0.005],
                                         [0., 0.005, 0.008]])]
    solution._node_covariances = [np.diag([5., 0.03])]
    return get_STM_sequence, calls


def test_sequence_cutoff_crosses_node_with_augmented_state(solution):
    stm, calls = burn_sequence(solution)
    # A cutoff at 8 uses the update at 5 in the first leg's definition.
    t = EPOCH0 + 16.
    actual = mapped(solution, t, lookback_s=8.)[0]
    to_node = stm(EPOCH0 + 10., 0) @ np.linalg.inv(stm(EPOCH0 + 5., 0))
    P_node = to_node @ np.diag([4., 0.01]) @ to_node.T
    assert calls[0][:2] == ("forward", 1)
    np.testing.assert_allclose(calls[0][2], P_node)
    P_full = np.block([[P_node, np.zeros((2, 1))], [np.zeros((1, 2)), 0.01]])
    # The burn jump at the leg start, then the second leg's dynamics
    np.testing.assert_allclose(actual, stm(t, 1) @ P_full @ stm(t, 1).T, rtol=1e-12)


def test_sequence_cutoff_before_first_update_uses_prior(solution):
    stm, calls = burn_sequence(solution)
    t = EPOCH0 + 3.
    actual = mapped(solution, t)[0]
    np.testing.assert_allclose(actual, ballistic_covariance(t, (100.0, 1e-8)))
    assert not calls
    solution.filter.initial_covariance = None
    with pytest.raises(ValueError, match="prior covariance"):
        mapped(solution, t)


def test_sequence_reconstruction_maps_final_covariance_back_across_node(solution):
    stm, calls = burn_sequence(solution)
    P_final = solution.covariance_est[-1]
    epochs = EPOCH0 + np.array([7., 15., 12.])
    actual = mapped(solution, epochs, use_all_data=True)
    # Undo the second leg's dynamics, including the jump, to the node.
    Phi = stm(EPOCH0 + 15., 1)
    P_node = np.linalg.solve(Phi, np.linalg.solve(Phi, P_final).T)
    assert calls[0][:2] == ("backward", 1)
    np.testing.assert_allclose(calls[0][2], P_node, atol=1e-15)
    np.testing.assert_array_equal(calls[0][3], solution._node_covariances[0])
    back = stm(EPOCH0 + 7., 0) @ np.linalg.inv(stm(EPOCH0 + 10., 0))
    np.testing.assert_allclose(actual[0], back @ P_node[:2, :2] @ back.T, rtol=1e-12)
    np.testing.assert_allclose(actual[1], P_final)
    within = stm(EPOCH0 + 12., 1) @ np.linalg.inv(Phi)
    np.testing.assert_allclose(actual[2], within @ P_final @ within.T, rtol=1e-12)
    # Requests in the final leg need no crossing.
    assert len(calls) == 1


@pytest.mark.parametrize("failure", ["coverage", "interpolation", "structured"])
def test_reintegration_preserves_reference_and_cutoff(solution, failure, monkeypatch):
    """Exercise the real propagator fallback against exact free-flight dynamics.

    Both forward and backward targets force integration outside the stored
    grid. The early target must keep the prior even while the final target
    uses the posterior. Repeated calls must leave the fitted propagator intact.
    """
    km, sec, kg = scb.Units.get_units(["km", "sec", "kg"])
    earth = scb.CelestialBody.from_constants("EARTH")
    earth.grav_param = scb.ArrayWUnits(0., km**3/sec**2)
    craft = scb.Spacecraft("covariance_free_flight", -99123, scb.ArrayWUnits(1000., kg))
    frame = scb.Frame("J2000")
    initial = scb.StateArray(
        scb.EpochArray(EPOCH0, sys="TDB"), earth,
        scb.StateDefinition().position(craft, scb.ArrayWFrame([7000., 0., 0.], km, frame))
        .velocity(craft, scb.ArrayWFrame([0., 1., 0.], km/sec, frame)),
    )
    prop = scb.Propagator(
        primary_body=craft, state_vector=initial,
        tspan=scb.EpochArray(EPOCH0 + np.arange(0., 101., 10.), sys="TDB"),
        force_models=scb.ForceModelTranslation(primary_body=craft),
    )
    prop.propagate(display_progress=False)
    trajectory = scb.Trajectory(state_array=prop.propagated_state_array)
    trajectory.add_STMs(prop.STM, timestamps=prop.propagated_state_array.epoch)
    if failure == "interpolation":
        # Simulate the actual Trajectory error spelling, previously not caught.
        def unavailable(epoch):
            raise ValueError("Estimated relative interpolation error exceeds threshold")
        monkeypatch.setattr(trajectory, "get_STM", unavailable)
    elif failure == "structured":
        # A structured STM history off its grid
        def off_grid(epoch):
            raise scb.Trajectory.STMEpochOutOfRangeError(
                f"Epoch {epoch} is outside the STM history; STMs are not extrapolated.")
        monkeypatch.setattr(trajectory, "get_STM", off_grid)
    filt = solution.filter
    filt.propagator, filt.trajectory, filt.n = prop, trajectory, 6
    prior = np.diag([4., 9., 16., .01, .04, .09])
    filt.initial_covariance = SimpleNamespace(matrix_without_units=lambda: prior)
    solution.timestamps = EPOCH0 + np.array([50., 100.])
    def expected(dt, factor):
        p, v = np.diag(prior)[:3]*factor, np.diag(prior)[3:]*factor
        return np.block([[np.diag(p+dt**2*v), np.diag(dt*v)],
                         [np.diag(dt*v), np.diag(v)]])
    solution.covariance_est = [expected(50, .5), expected(100, .25)]
    # These identify accidental reinitialization of the live filter propagator.
    original_state = prop.full_state_vector
    original_span = prop.tspan
    original_stm = prop.STM
    epochs = EPOCH0 + np.array([150., -50., 25., 150.])
    actual = mapped(solution, epochs)
    for cov, dt, factor in zip(actual, epochs-EPOCH0, (.25, 1., 1., .25)):
        np.testing.assert_allclose(cov, expected(dt, factor), rtol=1e-10, atol=1e-10)
    assert prop.full_state_vector is original_state
    assert prop.tspan is original_span
    assert prop.STM is original_stm
    np.testing.assert_allclose(mapped(solution, epochs), actual, rtol=1e-10, atol=1e-10)


def test_unrelated_stm_error_is_raised(solution, monkeypatch):
    """An STM lookup failing for another reason than the epoch being off the
    stored grid is raised, not answered by integrating again."""
    def broken(epoch):
        raise ValueError("some unrelated STM failure")
    monkeypatch.setattr(solution.filter.trajectory, "get_STM", broken)
    with pytest.raises(ValueError, match="unrelated STM failure"):
        mapped(solution, EPOCH0 + 1.5 * DAY)


# Stochastic batches (FilterSettings.stochastic_batches): a position driven by
# two batches b1, b2 acting one day each. A covariance row holds only the
# states the filter carried at its epoch, so a row mapped through the STM
# column of a batch it does not hold misses that batch's correlations.
BATCH_P0 = np.array([[4.0, 1e-5, -2e-5], [1e-5, 1e-10, 2e-11], [-2e-5, 2e-11, 2e-10]])
BATCH_WINDOWS = [(EPOCH0, EPOCH0 + DAY, np.array([1])),
                 (EPOCH0 + DAY, EPOCH0 + 2 * DAY, np.array([2]))]
UNCARRIED = scb.SolutionOD.UncarriedStatesWarning


def batched_stm(epoch):
    c1 = np.clip(epoch - EPOCH0, 0.0, DAY)
    c2 = np.clip(epoch - EPOCH0 - DAY, 0.0, DAY)
    return np.array([[1.0, c1, c2], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def batched_covariance(epoch):
    Phi = batched_stm(epoch)
    return Phi @ BATCH_P0 @ Phi.T


@pytest.fixture
def batched_solution():
    """A batch filter's solution with stochastic batches: rows at 0.5 and 1.5
    days hold the position and the batch active there, the other batch laid
    on the diagonal."""
    times = EPOCH0 + np.array([0.5, 1.5]) * DAY
    held = [np.array([0, 1]), np.array([0, 2])]
    rows, fills = [], []
    for t, states in zip(times, held):
        P = batched_covariance(t)
        rows.append(P[np.ix_(states, states)])
        fill = np.diag(P).copy()
        fill[states] = np.nan
        fills.append(fill)
    filt = SimpleNamespace(
        n=3, covariance_analysis=True, has_consider=False, _maps_back_sequence=True,
        settings=SimpleNamespace(output=scb.OutputSettings()),
        measurement_data=SimpleNamespace(get_spacecraft_times=lambda: times),
        trajectory=SimpleNamespace(get_STM=batched_stm,
                                   batch_windows=lambda idx_leg=None: BATCH_WINDOWS),
        propagator=SimpleNamespace(full_state_vector=SimpleNamespace(
            epoch=scb.EpochArray(EPOCH0, sys="TDB"))),
        initial_covariance=SimpleNamespace(
            matrix_without_units=lambda: np.diag([100.0, 1e-8, 1e-8])),
        covariance_history=rows, covariance_states=held, covariance_fill=fills,
        covariance_epoch=[BATCH_P0], covariance_consider_epoch=[None],
        _split_consider_covariance=lambda idx_leg, P: (P, None),
    )
    return scb.SolutionOD(filt)


def test_batch_filter_with_stochastic_batches_maps_its_epoch_covariance(batched_solution):
    """The epoch solution and the mapped covariances come from the full
    covariance the batch filter solved for, not from the rows."""
    epochs = EPOCH0 + np.array([0.25, 1.75]) * DAY
    with warnings.catch_warnings():
        warnings.simplefilter("error", UNCARRIED)
        out = batched_solution._epoch_solution()
        actual = batched_solution.propagate_covariance(scb.EpochArray(epochs, sys="TDB"))
    np.testing.assert_allclose(out["covariance"], BATCH_P0, rtol=1e-12, atol=0.0)
    for P, t in zip(actual, epochs):
        np.testing.assert_allclose(P, batched_covariance(t), rtol=1e-12, atol=1e-20)


def test_row_missing_a_moved_batch_is_not_mapped_silently(batched_solution):
    """Without the epoch covariance, the last row mapped back into b1's
    window moves b1, which it does not hold: the epoch covariance is not
    formed and the mapped covariances are flagged."""
    batched_solution.covariance_epoch = None
    with pytest.warns(UNCARRIED, match="not formed"):
        out = batched_solution._epoch_solution()
    assert out["covariance"] is None
    with pytest.warns(UNCARRIED, match=r"move the states \[1\]"):
        batched_solution.propagate_covariance(
            scb.EpochArray([EPOCH0 + 0.75 * DAY], sys="TDB"))


def test_smoothed_first_row_lays_later_batches_uncorrelated(batched_solution):
    """A sequential filter's epoch solution from its first smoothed row: the
    states it holds are mapped exactly, the batch it does not hold is laid
    uncorrelated, and the warning says so."""
    filt = batched_solution.filter
    filt._maps_back_sequence = False
    batched_solution.covariance_epoch = None
    batched_solution.covariance_smooth = batched_solution.covariance_est
    batched_solution.covariance_fill_smooth = batched_solution.covariance_fill
    with pytest.warns(UNCARRIED, match="laid uncorrelated"):
        out = batched_solution._epoch_solution()
    P = np.asarray(out["covariance"])
    np.testing.assert_allclose(P[:2, :2], BATCH_P0[:2, :2], rtol=1e-10, atol=0.0)
    np.testing.assert_array_equal(P[2, :2], 0.0)


@pytest.mark.parametrize("smoothed, t_to, include_row, expected", [
    # A causal row and a batch it has not taken in: uncorrelated
    (False, EPOCH0 + 1.25 * DAY, False, []),
    # Smoothed, the same batch has correlations the row does not hold
    (True, EPOCH0 + 1.25 * DAY, False, [2]),
    # Mapped back within its own batch's window: nothing moved
    (True, EPOCH0, False, []),
    (True, EPOCH0, True, [2]),
    (False, EPOCH0, True, []),
    # The row itself, not mapped
    (True, EPOCH0 + 0.5 * DAY, False, []),
])
def test_uncarried_states(batched_solution, smoothed, t_to, include_row, expected):
    batched_solution.filter._maps_back_sequence = False
    actual = batched_solution._uncarried_states(
        0, EPOCH0 + 0.5 * DAY, t_to, smoothed, include_row=include_row)
    np.testing.assert_array_equal(actual, expected)
