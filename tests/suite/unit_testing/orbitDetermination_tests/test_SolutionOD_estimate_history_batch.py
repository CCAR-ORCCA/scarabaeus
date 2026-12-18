# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ====================================================================#
#  SolutionOD.estimate_history: a single arc's rows in one batch     #
# ====================================================================#
"""The batched rows give the history the row-by-row path gave, number for number.

An Earth orbit ranged from the geocentre (the testing kernels carry no station
SPK), with eta_srp considered, fitted by an LKF with its smoother; the stored
deviations are perturbed so every row has a non-zero correction to add.
"""
from pathlib import Path

import numpy as np
import pytest
import spiceypy as spice

import scarabaeus as scb
from scarabaeus.orbitDetermination.SolutionOD import SolutionOD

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


@pytest.fixture(scope="module")
def solution(tmp_path_factory, test_kernels):
    out_dir = tmp_path_factory.mktemp("estimate_history")
    unitless = scb.Units.get_units("unitless")
    t0 = float(np.asarray(scb.EpochArray("2028 Feb 8 00:00:00", sys="TDB").et).ravel()[0])
    t1 = t0 + 6 * 3600.0
    sc = scb.Spacecraft("history_sc", -60002, scb.ArrayWUnits(500.0, kg),
                        scb.ArrayWUnits(1e-4, km**2), scb.ArrayWUnits(1.5, None))
    definition = scb.StateDefinition.from_components([
        ("position", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(np.array([42164.0, 0.0, 0.0]), km, J2000)),
        ("velocity", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(np.array([0.0, 3.0746, 0.2]), km / sec, J2000)),
        ("eta_srp", 1, "considered", "static", sc, scb.ArrayWFrame(scb.ArrayWUnits(1.0, unitless), None)),
    ])
    state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"), origin=scb.CelestialBody.from_constants("Earth"),
                           state=definition)
    propagator = scb.Propagator(
        primary_body=sc, state_vector=state, tspan=scb.EpochArray(np.arange(t0, t1 + 60.0, 60.0), sys="TDB"),
        force_models=scb.ForceModelTranslation(primary_body=sc, cannonball_SRP=True), display_progress=False,
    )
    station = scb.GroundStation("geocenter", 399)
    meas_epochs = scb.EpochArray(np.arange(t0 + 600.0, t1 - 600.0, 600.0), sys="TDB")
    measurements = scb.MeasurementSpec.from_dict([
        {"model": scb.RangeIdeal("R", station, sigma=scb.ArrayWUnits(1e-3, km), state_definition=definition),
         "dataset_name": "R", "epochs": meas_epochs},
        {"model": scb.RangeRateIdeal("RR", station, sigma=scb.ArrayWUnits(1e-6, km / sec), state_definition=definition),
         "dataset_name": "RR", "epochs": meas_epochs},
    ])
    settings = scb.FilterSettings(
        initial_covariance=scb.CovarianceMatrix(
            [scb.ArrayWUnits(10.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3 + [scb.ArrayWUnits(0.1, None)],
            scb.EpochArray(t0, sys="TDB"), from_list=True),
        output=scb.OutputSettings(solution_output_path=str(out_dir), solution_output_name="solution",
                                  save_reference_trajectory=False, save_estimated_trajectory=False),
    )
    od = scb.LKF(propagator=propagator, settings=settings, measurements=measurements,
                 traj_name="history.bsp", traj_dir=str(out_dir))
    solution, *_ = od.fit(max_iterations=1, verbose=False, traj_name="history.bsp", if_sequential_smooth=True)
    rng = np.random.default_rng(7)
    for name in ("deviation_est", "deviation_smooth"):
        dev = np.asarray(getattr(solution, name), dtype=float)
        setattr(solution, name, dev + rng.normal(scale=1e-3, size=dev.shape))
    return solution


def row_by_row(solution, monkeypatch, smoothed):
    """The history the row-by-row path builds (the batch turned off)."""
    with monkeypatch.context() as m:
        m.setattr(SolutionOD, "_estimated_rows", lambda self, ts, devs: None)
        return solution.estimate_history(smoothed=smoothed)


def assert_same_history(new, old):
    np.testing.assert_array_equal(new.epochs.et, old.epochs.et)
    assert new.keys() == old.keys()
    for key in old.keys():
        a, b = new[key], old[key]
        qa, qb = getattr(a, "quantity", a), getattr(b, "quantity", b)
        np.testing.assert_array_equal(qa.values, qb.values)
        assert qa.units == qb.units and getattr(a, "frame", None) == getattr(b, "frame", None)
        assert new.estimation(key) == old.estimation(key)
        np.testing.assert_array_equal(new.sigma(key).values, old.sigma(key).values)
    np.testing.assert_array_equal(new._covariance, old._covariance)


@pytest.mark.parametrize("smoothed", [False, True], ids=["filtered", "smoothed"])
def test_the_batch_gives_the_row_by_row_history(solution, monkeypatch, smoothed):
    devs = solution.deviation_smooth if smoothed else solution.deviation_est
    new = solution.estimate_history(smoothed=smoothed)
    assert solution._estimated_rows(new.epochs.et, devs) is not None  # the batch did the work
    assert len(new.epochs) > 10 and np.abs(np.diff(new["position"].quantity.values, axis=0)).max() > 0
    assert_same_history(new, row_by_row(solution, monkeypatch, smoothed))


def test_a_batch_that_differs_from_the_first_row_is_not_used(solution, monkeypatch):
    trajectory = solution.filter.trajectory
    states = trajectory._reference_posvel
    # Only the batch's query (many epochs) is off; get_state's (one epoch) is not
    monkeypatch.setattr(trajectory, "_reference_posvel",
                        lambda ets, *a, **k: states(ets, *a, **k) + (1e-9 if np.size(ets) > 1 else 0.0))
    assert solution._estimated_rows(np.asarray(solution.timeline, dtype=float), solution.deviation_est) is None
    monkeypatch.undo()
    assert_same_history(solution.estimate_history(), row_by_row(solution, monkeypatch, False))


def test_a_sequence_goes_row_by_row(solution, monkeypatch):
    monkeypatch.setattr(solution.filter, "flag_sequence", True, raising=False)
    assert solution._estimated_rows(np.asarray(solution.timeline, dtype=float), solution.deviation_est) is None
