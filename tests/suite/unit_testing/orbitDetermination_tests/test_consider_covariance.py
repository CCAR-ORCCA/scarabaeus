# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ===========================================================#
#  The covariances every filter stores with considered states #
# ===========================================================#
# Issue #626: ``covariance_est`` paired the conditional (no-consider) Pxx with
# the consider cross term Pxc = Sxc Pcc, which is not positive definite once
# Sxc Pcc Sxc^T outgrows Pxx, i.e. with a large considered sigma.
import numpy as np
import pytest

import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, kg, sec, hr = scb.Units.get_units(["km", "kg", "sec", "hr"])
J2000 = scb.Frame("J2000")

ETA_SIGMA = 30.0  # large, so the consider term dominates the conditional Pxx


def _consider_run(filter_cls, out_dir, smooth=False):
    """Covariance analysis of an Earth orbit ranged from the geocentre (the
    testing kernels carry no station SPK), with eta_srp considered."""
    unitless = scb.Units.get_units("unitless")
    t0 = scb.EpochArray("2028 Feb 8 00:00:00", sys="TDB").et
    t0 = float(np.asarray(t0).ravel()[0])
    t1 = t0 + 6 * 3600.0

    sc = scb.Spacecraft("consider_sc", -60001, scb.ArrayWUnits(500.0, kg),
                        scb.ArrayWUnits(1e-4, km**2), scb.ArrayWUnits(1.5, None))
    definition = scb.StateDefinition.from_components([
        ("position", 3, "estimated", "dynamic", sc,
         scb.ArrayWFrame(np.array([42164.0, 0.0, 0.0]), km, J2000)),
        ("velocity", 3, "estimated", "dynamic", sc,
         scb.ArrayWFrame(np.array([0.0, 3.0746, 0.2]), km / sec, J2000)),
        ("eta_srp", 1, "considered", "static", sc,
         scb.ArrayWFrame(scb.ArrayWUnits(1.0, unitless), None)),
    ])
    state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"),
                           origin=scb.CelestialBody.from_constants("Earth"),
                           state=definition)
    propagator = scb.Propagator(
        primary_body=sc, state_vector=state,
        tspan=scb.EpochArray(np.arange(t0, t1 + 60.0, 60.0), sys="TDB"),
        force_models=scb.ForceModelTranslation(primary_body=sc, cannonball_SRP=True),
        display_progress=False,
    )

    station = scb.GroundStation("geocenter", 399)
    meas_epochs = scb.EpochArray(np.arange(t0 + 600.0, t1 - 600.0, 600.0), sys="TDB")
    measurements = scb.MeasurementSpec.from_dict([
        {"model": scb.RangeIdeal("R", station, sigma=scb.ArrayWUnits(1e-3, km),
                                 state_definition=definition),
         "dataset_name": "R", "epochs": meas_epochs},
        {"model": scb.RangeRateIdeal("RR", station, sigma=scb.ArrayWUnits(1e-6, km / sec),
                                     state_definition=definition),
         "dataset_name": "RR", "epochs": meas_epochs},
    ])

    settings = scb.FilterSettings(
        initial_covariance=scb.CovarianceMatrix(
            [scb.ArrayWUnits(10.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3
            + [scb.ArrayWUnits(ETA_SIGMA, None)],
            scb.EpochArray(t0, sys="TDB"), from_list=True),
        output=scb.OutputSettings(
            solution_output_path=str(out_dir), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        covariance_analysis=True,
    )
    traj_name = f"consider_{filter_cls.__name__}.bsp"
    od = filter_cls(propagator=propagator, settings=settings, measurements=measurements,
                    traj_name=traj_name, traj_dir=str(out_dir))
    fit_kwargs = {"if_sequential_smooth": True} if smooth else {}
    od.fit(max_iterations=1, verbose=False, traj_name=traj_name, **fit_kwargs)
    return od


def _correlation(P):
    sigma = np.sqrt(np.diag(P))
    return P / np.outer(sigma, sigma)


@pytest.mark.parametrize("filter_cls", [scb.LKF, scb.SRIF, scb.LSB, scb.SRIFB],
                         ids=lambda cls: cls.__name__)
def test_stored_covariances_are_positive_definite(filter_cls, tmp_path):
    od = _consider_run(filter_cls, tmp_path)
    histories = list(zip(od.covariance_history, od.covariance_consider_history))
    assert len(histories) > 2

    # the run must be one where the old pairing breaks: the consider term
    # outgrows the conditional covariance of the estimated states
    P, J = histories[-1]
    assert np.trace(J[:6, :6]) > 2 * np.trace(P[:6, :6])

    for P, J in histories:
        assert J is not None
        # compared as correlations, so the km / km/s / unitless scales do not
        # set the threshold
        assert np.linalg.eigvalsh(_correlation(P)).min() > 0
        # the joint one is nearly singular here (eta_srp drives most of the
        # state's error), so it is positive definite only to round-off
        assert np.linalg.eigvalsh(_correlation(J)).min() > -1e-9


@pytest.mark.parametrize("filter_cls", [scb.LKF, scb.SRIF, scb.LSB, scb.SRIFB],
                         ids=lambda cls: cls.__name__)
def test_no_consider_covariance_has_no_cross_term(filter_cls, tmp_path):
    """covariance_est is [[Pxx, 0], [0, Pcc]]: the same Pcc, uncorrelated
    with the estimated states. covariance_consider keeps Pxc."""
    od = _consider_run(filter_cls, tmp_path)
    for P, J in zip(od.covariance_history, od.covariance_consider_history):
        np.testing.assert_array_equal(P[:6, 6:], 0.0)
        np.testing.assert_array_equal(P[6:, :6], 0.0)
        np.testing.assert_allclose(P[6:, 6:], J[6:, 6:], rtol=1e-12)
        assert np.abs(J[:6, 6:]).max() > 0


@pytest.mark.parametrize("filter_cls", [scb.LKF, scb.SRIF], ids=lambda cls: cls.__name__)
def test_smoothed_covariances_are_positive_definite(filter_cls, tmp_path):
    """The smoother stores the same pair: no-consider without a cross term."""
    od = _consider_run(filter_cls, tmp_path, smooth=True)
    pairs = list(zip(od.smoothed_covariance, od.smoothed_covariance_consider))
    assert len(pairs) > 2
    for P, J in pairs:
        np.testing.assert_array_equal(P[:6, 6:], 0.0)
        assert np.linalg.eigvalsh(_correlation(P)).min() > 0
        assert np.abs(J[:6, 6:]).max() > 0
        assert np.linalg.eigvalsh(_correlation(J)).min() > -1e-9


def _assert_close_scaled(actual, expected, tol):
    # compared relative to the expected standard deviations, so the
    # km / km/s / unitless scales do not set the tolerance
    sigma = np.sqrt(np.diag(expected))
    assert np.abs((actual - expected) / np.outer(sigma, sigma)).max() < tol


def test_mapped_no_consider_covariance_stays_conditional(tmp_path):
    """Mapped across the arc, the no-consider covariance keeps Pxx mapped by
    the estimated block of the STM. The full STM moves eta_srp's uncertainty
    into the position and velocity, which only the consider covariance has."""
    od = _consider_run(scb.LKF, tmp_path)
    sol = scb.SolutionOD(od)
    rows = sol._timeline_epochs()
    r = int(np.argsort(rows, kind="stable")[-1])
    t0 = float(np.asarray(od.propagator.full_state_vector.epoch.et).ravel()[0])
    epochs = np.array([t0, t0 + 6 * 3600.0])
    request = scb.EpochArray(epochs, sys="TDB")
    joint = sol.propagate_covariance(request, use_all_data=True)
    no_consider = sol.propagate_covariance(request, use_all_data=True,
                                           include_consider=False)
    Phi_r = od.trajectory.get_STM(epoch=float(rows[r]))
    for t, J, P in zip(epochs, joint, no_consider):
        T = od.trajectory.get_STM(epoch=float(t)) @ np.linalg.inv(Phi_r)
        Pxx = T[:6, :6] @ sol.covariance_est[r][:6, :6] @ T[:6, :6].T
        _assert_close_scaled(P[:6, :6], Pxx, 1e-6)
        np.testing.assert_array_equal(P[:6, 6:], 0.0)
        np.testing.assert_allclose(P[6:, 6:], J[6:, 6:], rtol=1e-12)
        # the conditional block of the mapped consider covariance
        Pxc = J[:6, 6:]
        _assert_close_scaled(J[:6, :6] - Pxc @ np.linalg.solve(J[6:, 6:], Pxc.T), Pxx, 1e-6)
        if t == t0:
            # mapped with the full STM, as before, the no-consider covariance
            # gains eta_srp's uncertainty over the ~6 h back to t0
            full = T @ sol.covariance_est[r] @ T.T
            assert np.trace(full[:3, :3]) > 1.2 * np.trace(Pxx[:3, :3])

    # the epoch solution's covariance is the same split of the final row
    out = sol._epoch_solution()
    expected = sol.propagate_covariance(scb.EpochArray(t0, sys="TDB"), use_all_data=True,
                                        include_consider=False)[0]
    _assert_close_scaled(np.asarray(out["covariance"]), expected, 1e-9)
    np.testing.assert_array_equal(np.asarray(out["covariance"])[:6, 6:], 0.0)
