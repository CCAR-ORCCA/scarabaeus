# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ================================#
#  Unit Tests for the LKF class  #
# ================================#
import warnings

import scarabaeus as scb
import numpy as np
import pytest

pytestmark = pytest.mark.skip(reason = 'REDO, MOVE MOST TO FUNCTIONAL')
km, kg, sec, hr = scb.Units.get_units(["km", "kg", "sec", "hr"])
J2000 = scb.Frame("J2000")


# --------------------#
# region    Fixtures #
# --------------------#


@pytest.fixture
def epochs():
    # meas_data_file (conftest) uses doy=39 (2028 Feb 8) at ~05:31 TDB;
    # start at midnight with 1hr steps so the BSP covers the measurement epoch
    return scb.EpochArray.interval(
        "2028 Feb 8 00:00:00", "2028 Feb 9 00:00:00", scb.ArrayWUnits(1, hr), sys="TDB")


@pytest.fixture
def origin():
    """Origin body to define state."""
    return scb.CelestialBody.from_constants("Earth")


@pytest.fixture
def sc_area():
    return scb.ArrayWUnits(1e-06, km**2)


@pytest.fixture
def sc_ref_coeff():
    return scb.ArrayWUnits(1.5, None)


# construction
@pytest.fixture
def sc(sc_area, sc_ref_coeff):
    """Define spacecraft"""
    return scb.Spacecraft(
        "orbiter_ref_it1",
        -1001,
        scb.ArrayWUnits(2000.0, kg),
        sc_area,
        sc_ref_coeff,)


@pytest.fixture
def state(epochs, origin, sc):
    """Define stateArray object"""
    pos_0 = scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000)
    vel_0 = scb.ArrayWFrame(np.array([0.0, 7.5, 0.0]), km / sec, J2000)
    a_fogm_0 = scb.ArrayWFrame(np.array([0.0, 0.0, 0.0]), km * sec**-2, J2000)

    return scb.StateArray(epochs[0], origin, state=scb.StateDefinition()
                                                .position(sc, pos_0)
                                                .velocity(sc, vel_0)
                                                .param("a_fogm", sc, a_fogm_0),)


@pytest.fixture
def force_model(sc):
    return scb.ForceModelTranslation(
        primary_body=sc,
        first_order_gauss_markov=True,
        fogm_beta=scb.ArrayWUnits(np.array([1e-4, 1e-4, 1e-4]), sec**-1),
    )


@pytest.fixture
def propagator(sc, state, epochs, force_model):

    prop = scb.Propagator(
        primary_body=sc, state_vector=state, tspan=epochs, force_models=force_model)
    return prop


@pytest.fixture
def covar_mat(epochs):
    # Set up initial covariance matrix P (valid also for it-2, and it-3)
    pos_sigma = scb.ArrayWUnits(5, km)
    vel_sigma = scb.ArrayWUnits(5, km / sec)
    accel_sigma = scb.ArrayWUnits(1e-6, km * sec**-2)
    state_sigma_list = [
        pos_sigma,
        pos_sigma,
        pos_sigma,
        vel_sigma,
        vel_sigma,
        vel_sigma,
        accel_sigma,
        accel_sigma,
        accel_sigma,]
    return scb.CovarianceMatrix(state_sigma_list, epochs[1], from_list=True)


@pytest.fixture
def measurements(test_data):
    GS1 = scb.GroundStation("DSS-14")

    # (2) Initialize Measurement Models
    Range_GS1 = scb.RangeIdeal(
        "GS1 Ideal Range Model", GS1, sigma=scb.ArrayWUnits(1e-3, km))

    obs_quantities_range = Range_GS1.observed_measurements(
        file_name=str(test_data / 'measurements/radiometric/test_ideal_range.json'),
        meas_name="meas_ideal",
        units=km,)

    measurements_list = scb.MeasurementSpec.many(
        scb.MeasurementSpec(
            model=Range_GS1,
            observed_meas=obs_quantities_range,
            dataset_name="GS1 Range",),
        scb.MeasurementSpec(
            model=Range_GS1,
            observed_meas=obs_quantities_range,
            dataset_name="GS1 Range",),)
    return measurements_list


# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
def test_initialization(propagator, covar_mat, measurements, epochs):
    """
    Verifies that object is constructed correctly.
    """
    # Power spectral density of the white noise driving the Gauss-Markov
    # acceleration, of dimension length^2/time^5: q = sigma * sqrt(2 beta) holds
    # the acceleration at a steady-state sigma of 1e-8 km/s^2 for beta = 1e-4 1/s
    Q_diag = scb.ArrayWUnits(1e-8 * np.sqrt(2.0 * 1e-4), km * sec**-2.5)
    Q_sigma_list = [Q_diag, Q_diag, Q_diag]
    Q_cont = scb.CovarianceMatrix(Q_sigma_list, epochs[0], from_list=True)

    settings = scb.FilterSettings(
        initial_covariance=covar_mat,
        process_noise=scb.ProcessNoiseSettings(
            type="DMC",
            Q_cont=Q_cont,
            beta=scb.ArrayWUnits(np.array([1e-4, 1e-4, 1e-4]), sec**-1),
        ),
    )
    lkf_it1 = scb.LKF(
        propagator=propagator,
        settings=settings,
        measurements=measurements,
        traj_name="orbiter_ref_it1.bsp",)

    # The filter works on its own copy of the propagator
    assert lkf_it1.propagator is not propagator
    assert lkf_it1.measurements == measurements
    assert lkf_it1.settings == settings
    assert lkf_it1.initial_covariance == settings.initial_covariance


def _burn_arc_lkf(estimation, out_dir, k_thrust_sigma=1e-9, corr_factors=None,
                  filter_class=scb.LKF):
    """Fitted covariance-analysis filter (LKF unless told otherwise) on a short
    finite-burn arc with SNC, with k_thrust either considered or estimated
    (a-priori correlations packed as in CovarianceMatrix's corr_factors)."""
    N, rad = scb.Units.get_units(["N", "rad"])
    t0 = 923000647.3506516
    t1 = t0 + 1200.0
    u = 1.0 / np.sqrt(2.0)

    maneuver = scb.Maneuver()
    maneuver.thrust = scb.ArrayWUnits(0.2, N)
    maneuver.mass_flow = scb.ArrayWUnits(0.2 / (2200.0 * 9.80665), kg / sec)
    maneuver.start_time = scb.EpochArray(t0, "TDB")
    maneuver.end_time = scb.EpochArray(t1, "TDB")
    maneuver.ux = scb.ArrayWUnits(u, None)
    maneuver.uy = scb.ArrayWUnits(0.0, None)
    maneuver.uz = scb.ArrayWUnits(u, None)

    sc = scb.Spacecraft("lkf_burn_sc", -60000, scb.ArrayWUnits(2300.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    definition = (
        scb.StateDefinition()
        .position(sc, scb.ArrayWFrame(
            np.array([-2.65649403e08, 1.88325868e08, 1.01977022e08]), km, J2000))
        .velocity(sc, scb.ArrayWFrame(
            np.array([-9.07473227, -12.48458138, -4.46117482]), km / sec, J2000))
        .param("dRA1", sc, scb.ArrayWFrame(0.4, rad, J2000),
               estimation="estimated", dynamics="static")
        .param("dDEC1", sc, scb.ArrayWFrame(0.3, rad, J2000),
               estimation="estimated", dynamics="static")
        .param("k_thrust1", sc, scb.ArrayWFrame(0.9, None, None),
               estimation=estimation, dynamics="static")
    )
    state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"),
                           origin=scb.CelestialBody.from_constants("SUN"),
                           state=definition)
    propagator = scb.Propagator(
        primary_body=sc, state_vector=state,
        tspan=scb.EpochArray(np.arange(t0, t1 + 10.0, 10.0), sys="TDB"),
        force_models=scb.ForceModelTranslation(
            primary_body=sc, cannonball_SRP=True, finite_burn=True, maneuver=maneuver))

    gs = scb.GroundStation("DSS-14")
    meas_epochs = scb.EpochArray(np.arange(t0, t1 - 30.0, 60.0), sys="TDB")
    measurements = scb.MeasurementSpec.from_dict([
        {"model": scb.RangeIdeal("R", gs, sigma=scb.ArrayWUnits(1e-3, km),
                                 state_definition=definition),
         "dataset_name": "R", "epochs": meas_epochs},
        {"model": scb.RangeRateIdeal("RR", gs, sigma=scb.ArrayWUnits(1e-6, km / sec),
                                     state_definition=definition),
         "dataset_name": "RR", "epochs": meas_epochs},
    ])

    settings = scb.FilterSettings(
        initial_covariance=scb.CovarianceMatrix(
            [scb.ArrayWUnits(100.0, km)] * 3 + [scb.ArrayWUnits(0.01, km / sec)] * 3
            + [scb.ArrayWUnits(np.deg2rad(0.5), rad)] * 2
            + [scb.ArrayWUnits(k_thrust_sigma, None)],
            scb.EpochArray(t0, sys="TDB"), from_list=True, corr_factors=corr_factors),
        output=scb.OutputSettings(
            solution_output_path=str(out_dir), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        covariance_analysis=True,
        # Noise large against the 1e-9 sigma of k_thrust, so a gain that
        # missed it would be off by orders of magnitude. The spectral density
        # gives, over the 60 s between measurements, the velocity variance of
        # a 6e-8 km/s^2 acceleration held over the interval
        process_noise=scb.ProcessNoiseSettings(
            type="SNC",
            Q_cont=scb.CovarianceMatrix([scb.ArrayWUnits(6e-8 * np.sqrt(60.0),
                                                         km * sec**-1.5)] * 3,
                                        scb.EpochArray(t0, sys="TDB"), from_list=True)),
    )
    traj_name = f"{filter_class.__name__.lower()}_burn_{estimation}.bsp"
    lkf = filter_class(propagator=propagator, settings=settings,
                       measurements=measurements, traj_name=traj_name,
                       traj_dir=str(out_dir))
    lkf.fit(max_iterations=1, verbose=False, traj_name=traj_name)
    return lkf


def _run_burn_arc_covariance(estimation, out_dir):
    """Estimated-state covariance history of the burn arc, with k_thrust
    either considered or estimated with a tiny a-priori sigma."""
    lkf = _burn_arc_lkf(estimation, out_dir)
    return np.array([np.asarray(P, float)[:8, :8] for P in lkf.covariance_history])


def test_consider_gain_includes_process_noise(tmp_path):
    """
    A considered parameter with a tiny a-priori sigma must give the same
    covariance for the estimated states as estimating it, also with SNC:
    the gain has to see the process noise added to Pxx.
    """
    P_considered = _run_burn_arc_covariance("considered", tmp_path / "considered")
    P_estimated = _run_burn_arc_covariance("estimated", tmp_path / "estimated")

    assert P_considered.shape == P_estimated.shape
    np.testing.assert_allclose(P_considered, P_estimated, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("estimation", ["considered", "estimated"])
def test_matches_srif(tmp_path, estimation):
    """
    The LKF and the SRIF are the same estimator: with k_thrust considered,
    the estimate is conditioned on its a-priori value and the consider
    covariance is Pxx + Sx Pcc Sx^T. An a-priori correlation between the
    estimated and considered states must survive the start of the pass.
    """
    n = 9
    # k_thrust (index 8) correlated with x (0) and dRA1 (6)
    corr = [scb.ArrayWUnits(0.3 if j == 8 and i in (0, 6) else 0.0, None)
            for i in range(n) for j in range(i + 1, n)]
    lkf = _burn_arc_lkf(estimation, tmp_path / "lkf", 0.05, corr)
    srif = _burn_arc_lkf(estimation, tmp_path / "srif", 0.05, corr,
                         filter_class=scb.SRIF)

    histories = ["covariance_history"]
    if estimation == "considered":
        histories.append("covariance_consider_history")
    for name in histories:
        P_lkf = np.array([np.asarray(P, float) for P in getattr(lkf, name)])
        P_srif = np.array([np.asarray(P, float) for P in getattr(srif, name)])
        assert P_lkf.shape == P_srif.shape
        for P_l, P_s in zip(P_lkf, P_srif):
            s_l, s_s = np.sqrt(np.diag(P_l)), np.sqrt(np.diag(P_s))
            np.testing.assert_allclose(s_l, s_s, rtol=1e-8, atol=0.0)
            np.testing.assert_allclose(P_l / np.outer(s_l, s_l),
                                       P_s / np.outer(s_s, s_s), rtol=0.0, atol=1e-8)
    # The a-priori correlation of x with k_thrust is still there. Considered,
    # it is in the consider covariance: the no-consider one,
    # [[Pxx, 0], [0, Pcc]], has no cross term.
    P0 = np.asarray(getattr(lkf, histories[-1])[0], float)
    s0 = np.sqrt(np.diag(P0))
    assert abs(P0[0, 8] / (s0[0] * s0[8])) > 0.1


def _geocentre_arc(tmp_path, **settings_kwargs):
    """Propagator, measurements and settings of a one-hour heliocentric arc
    ranged from the geocentre (the testing kernels carry no station SPK)."""
    t0 = 923000647.3506516
    sc = scb.Spacecraft("lkf_copy_sc", -60001, scb.ArrayWUnits(2300.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    definition = (
        scb.StateDefinition()
        .position(sc, scb.ArrayWFrame(
            np.array([-2.65649403e08, 1.88325868e08, 1.01977022e08]), km, J2000))
        .velocity(sc, scb.ArrayWFrame(
            np.array([-9.07473227, -12.48458138, -4.46117482]), km / sec, J2000))
    )
    state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"),
                           origin=scb.CelestialBody.from_constants("SUN"),
                           state=definition)
    propagator = scb.Propagator(
        primary_body=sc, state_vector=state,
        tspan=scb.EpochArray(np.arange(t0, t0 + 3610.0, 10.0), sys="TDB"),
        force_models=scb.ForceModelTranslation(primary_body=sc, cannonball_SRP=True))
    measurements = scb.MeasurementSpec.from_dict([
        {"model": scb.RangeIdeal("R", scb.GroundStation("geocenter", 399),
                                 sigma=scb.ArrayWUnits(1e-3, km),
                                 state_definition=definition),
         "dataset_name": "R",
         # Mid-arc, so the ~19 min light time stays inside the trajectory
         "epochs": scb.EpochArray(np.arange(t0 + 1500.0, t0 + 2100.0, 60.0), sys="TDB")},
    ])
    settings = scb.FilterSettings(
        initial_covariance=scb.CovarianceMatrix(
            [scb.ArrayWUnits(100.0, km)] * 3 + [scb.ArrayWUnits(0.01, km / sec)] * 3,
            scb.EpochArray(t0, sys="TDB"), from_list=True),
        output=scb.OutputSettings(
            solution_output_path=str(tmp_path), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        **settings_kwargs,
    )
    return propagator, measurements, settings


def test_does_not_modify_the_propagator_passed_in(tmp_path):
    """
    fit() re-linearises the filter's propagator on every iteration. That must
    happen on the filter's own copy: the propagator passed in keeps its a
    priori state, so it can be reused, e.g. to compare filters (issue #597).
    """
    propagator, measurements, settings = _geocentre_arc(tmp_path)
    a_priori = np.asarray(propagator.full_state_vector.values0.values, float).copy()

    lkf = scb.LKF(propagator=propagator, settings=settings,
                  measurements=measurements, traj_name="lkf_copy.bsp",
                  traj_dir=str(tmp_path), verbose=False)
    assert lkf.propagator is not propagator

    # What fit() does between iterations: move the reference by the estimate
    dx = np.array([10.0, -5.0, 2.0, 1e-4, 0.0, -1e-4])
    lkf._reinitialize(state_deviation=dx, traj_name="lkf_copy.bsp", verbose=False)

    moved = np.asarray(lkf.propagator.full_state_vector.values0.values, float)
    np.testing.assert_allclose(moved - a_priori, dx, rtol=0.0, atol=1e-9)
    np.testing.assert_array_equal(
        np.asarray(propagator.full_state_vector.values0.values, float), a_priori)


class TestEditingAcrossIterations:
    """Measurement editing over fit() iterations (issue #597): from the a
    priori pass and accumulating by default, both settable, with a warning
    when the a priori pass flags most of a dataset."""

    @pytest.fixture
    def scripted_editing(self, monkeypatch):
        """Replaces the editing itself: records the method each build asked
        for and, while it asks for one, flags the points scripted for that
        build (one list of indices per build)."""
        import sys
        module = sys.modules["scarabaeus.orbitDetermination.FilterOD"]
        real = module.FilterDataManager
        calls, script = [], []

        def fake(datasets, editing_method=None, **kwargs):
            fdm = real(datasets, editing_method=None, **kwargs)
            calls.append(editing_method)
            if editing_method is not None:
                for ds in fdm.datasets:
                    flags = np.array(ds.data["outlier_flag"], dtype=bool)
                    flags[script[len(calls) - 1]] = True
                    ds.data["outlier_flag"] = flags
                fdm._build_indices()
            return fdm

        monkeypatch.setattr(module, "FilterDataManager", fake)
        return calls, script

    @staticmethod
    def _flags(lkf):
        return [np.flatnonzero(np.asarray(ds.data["outlier_flag"], bool)).tolist()
                for ds in lkf.measurement_data.datasets]

    @staticmethod
    def _build(tmp_path, **settings_kwargs):
        propagator, measurements, settings = _geocentre_arc(tmp_path, **settings_kwargs)
        lkf = scb.LKF(propagator=propagator, settings=settings,
                      measurements=measurements, traj_name="lkf_edit.bsp",
                      traj_dir=str(tmp_path), verbose=False)
        return lkf

    @staticmethod
    def _next_iteration(lkf):
        lkf._reinitialize(traj_name="lkf_edit.bsp", verbose=False)

    @pytest.mark.parametrize("method", ["chi2", "kurtosis_all", "lasso", "date_range"])
    def test_editing_starts_on_the_a_priori_pass_by_default(
        self, tmp_path, scripted_editing, method
    ):
        calls, script = scripted_editing
        script += [[], []]
        lkf = self._build(tmp_path, editing_method=method)
        self._next_iteration(lkf)
        assert calls == [method, method]

    def test_start_iteration_is_a_setting(self, tmp_path, scripted_editing):
        calls, script = scripted_editing
        script += [[], [], []]
        lkf = self._build(tmp_path, editing_method="chi2", editing_start_iteration=3)
        self._next_iteration(lkf)
        self._next_iteration(lkf)
        assert calls == [None, None, "chi2"]

    @pytest.mark.parametrize("method", ["chi2", "lasso"])
    def test_flags_accumulate_by_default(self, tmp_path, scripted_editing, method):
        calls, script = scripted_editing
        script += [[0, 1], [3]]
        lkf = self._build(tmp_path, editing_method=method)
        self._next_iteration(lkf)
        assert self._flags(lkf) == [[0, 1, 3]]

    def test_without_accumulating_each_iteration_is_edited_afresh(
        self, tmp_path, scripted_editing
    ):
        calls, script = scripted_editing
        # Flagged about the a priori reference, fitted by the next one
        script += [[0, 1], [1]]
        lkf = self._build(tmp_path, editing_method="chi2", editing_accumulate=False)
        assert self._flags(lkf) == [[0, 1]]
        self._next_iteration(lkf)
        assert self._flags(lkf) == [[1]]

    def test_warns_when_the_a_priori_pass_flags_most_points(self, tmp_path, scripted_editing):
        calls, script = scripted_editing
        script += [list(range(6))]  # 6 of the 10 points
        with pytest.warns(RuntimeWarning, match="editing_start_iteration=2"):
            self._build(tmp_path, editing_method="chi2")

    def test_no_warning_for_a_few_flags(self, tmp_path, scripted_editing):
        import warnings
        calls, script = scripted_editing
        script += [[0, 1], list(range(10))]
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Editing about the a priori")
            lkf = self._build(tmp_path, editing_method="chi2")
            # Only the a priori pass warns
            self._next_iteration(lkf)

    @pytest.mark.parametrize("value", [0, -1, 1.5, True, "2", None])
    def test_start_iteration_must_be_a_positive_integer(self, value):
        with pytest.raises(ValueError, match="editing_start_iteration"):
            scb.FilterSettings(initial_covariance=None, editing_start_iteration=value)

    @pytest.mark.parametrize("value", [0, 1, "yes", None])
    def test_accumulate_must_be_a_bool(self, value):
        with pytest.raises(ValueError, match="editing_accumulate"):
            scb.FilterSettings(initial_covariance=None, editing_accumulate=value)


PFOGM_T0 = 662731200.0  # 2021 Jan 1 00:00:00 TDB
PFOGM_LEG = 1200.0
PFOGM_POS = np.array([7000.0, 0.0, 0.0])
PFOGM_VEL = np.array([0.0, 7.5, 0.1])
PFOGM_TRUE = np.array([-3e-9, 6e-9, -2e-9])


def _pfogm_middle_leg(name, spice_id, position, velocity, a_pfogm):
    """Coast, leg declaring a PFOGM whose second of three batches is a_pfogm,
    coast: the state grows from 6 to 15 elements at the first node and drops
    back at the second."""
    sc = scb.Spacecraft(name, spice_id, scb.ArrayWUnits(1000.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    origin = scb.CelestialBody.from_constants("Earth")
    sequence = scb.MissionSequence(name)
    for k in range(3):
        t0 = PFOGM_T0 + k * PFOGM_LEG
        if k == 0:
            definition = (scb.StateDefinition()
                          .position(sc, scb.ArrayWFrame(position, km, J2000))
                          .velocity(sc, scb.ArrayWFrame(velocity, km / sec, J2000)))
        else:
            definition = scb.StateDefinition.empty_pv(sc, frame=J2000)
        pfogm = {}
        if k == 1:
            definition = definition.param(
                "a_pfogm", sc,
                scb.ArrayWFrame(np.r_[np.zeros(3), a_pfogm, np.zeros(3)], km / sec**2, J2000),
                estimation="estimated", dynamics="dynamic")
            pfogm = dict(piecewise_first_order_gauss_markov=True,
                         pfogm_batch_length=scb.ArrayWUnits(PFOGM_LEG, sec), pfogm_n_batches=3,
                         pfogm_beta=scb.ArrayWUnits(np.full(3, 1 / 3600.0), sec**-1),
                         t0=PFOGM_T0)
        state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"), origin=origin,
                               state=definition)
        sequence.addLeg(name=f"leg {k}", prop=scb.Propagator(
            primary_body=sc, state_vector=state,
            tspan=scb.EpochArray(np.arange(t0, t0 + PFOGM_LEG + 1.0, 30.0), sys="TDB"),
            force_models=scb.ForceModelTranslation(primary_body=sc, **pfogm)))
    return sc, sequence


def _pfogm_carried(name, spice_id, position, velocity, a_pfogm):
    """Leg declaring a three-batch PFOGM a_pfogm over the whole arc, coast,
    leg declaring it again under the same name: one parameter, carried
    dormant through the coast, so the state stays at 15 elements."""
    sc = scb.Spacecraft(name, spice_id, scb.ArrayWUnits(1000.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    origin = scb.CelestialBody.from_constants("Earth")
    sequence = scb.MissionSequence(name)
    for k in range(3):
        t0 = PFOGM_T0 + k * PFOGM_LEG
        if k == 0:
            definition = (scb.StateDefinition()
                          .position(sc, scb.ArrayWFrame(position, km, J2000))
                          .velocity(sc, scb.ArrayWFrame(velocity, km / sec, J2000)))
        else:
            definition = scb.StateDefinition.empty_pv(sc, frame=J2000)
        pfogm = {}
        if k != 1:
            definition = definition.param(
                "a_pfogm", sc, scb.ArrayWFrame(a_pfogm, km / sec**2, J2000),
                estimation="estimated", dynamics="dynamic")
            pfogm = dict(piecewise_first_order_gauss_markov=True,
                         pfogm_batch_length=scb.ArrayWUnits(PFOGM_LEG, sec), pfogm_n_batches=3,
                         pfogm_beta=scb.ArrayWUnits(np.full(3, 1 / 3600.0), sec**-1),
                         t0=PFOGM_T0)
        state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"), origin=origin,
                               state=definition)
        sequence.addLeg(name=f"leg {k}", prop=scb.Propagator(
            primary_body=sc, state_vector=state,
            tspan=scb.EpochArray(np.arange(t0, t0 + PFOGM_LEG + 1.0, 30.0), sys="TDB"),
            force_models=scb.ForceModelTranslation(primary_body=sc, **pfogm)))
    return sc, sequence


PFOGM2_TRUE = np.array([4e-9, -1e-9, 2e-9, 1e-9, 3e-9, -2e-9])


def _pfogm_redeclared(name, spice_id, position, velocity, a_pfogm, a_pfogm2):
    """Leg declaring a one-batch PFOGM, coast, leg declaring a two-batch
    PFOGM with its own batch length, beta and t0: the third leg declares
    a_pfogm2, a parameter of its own rather than the first one carried over,
    so the state goes 9 -> 6 -> 12."""
    sc = scb.Spacecraft(name, spice_id, scb.ArrayWUnits(1000.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    origin = scb.CelestialBody.from_constants("Earth")
    sequence = scb.MissionSequence(name)
    pfogm = [dict(piecewise_first_order_gauss_markov=True,
                  pfogm_batch_length=scb.ArrayWUnits(PFOGM_LEG, sec), pfogm_n_batches=1,
                  pfogm_beta=scb.ArrayWUnits(np.full(3, 1 / 3600.0), sec**-1),
                  t0=PFOGM_T0),
             {},
             dict(piecewise_first_order_gauss_markov=True,
                  pfogm_batch_length=scb.ArrayWUnits(PFOGM_LEG / 2, sec), pfogm_n_batches=2,
                  pfogm_beta=scb.ArrayWUnits(np.full(3, 1 / 1000.0), sec**-1),
                  t0=PFOGM_T0 + 2 * PFOGM_LEG)]
    values = [a_pfogm, None, a_pfogm2]
    for k in range(3):
        t0 = PFOGM_T0 + k * PFOGM_LEG
        if k == 0:
            definition = (scb.StateDefinition()
                          .position(sc, scb.ArrayWFrame(position, km, J2000))
                          .velocity(sc, scb.ArrayWFrame(velocity, km / sec, J2000)))
        else:
            definition = scb.StateDefinition.empty_pv(sc, frame=J2000)
        if values[k] is not None:
            definition = definition.param(
                "a_pfogm2" if k == 2 else "a_pfogm", sc,
                scb.ArrayWFrame(values[k], km / sec**2, J2000),
                estimation="estimated", dynamics="dynamic")
        state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"), origin=origin,
                               state=definition)
        sequence.addLeg(name=f"leg {k}", prop=scb.Propagator(
            primary_body=sc, state_vector=state,
            tspan=scb.EpochArray(np.arange(t0, t0 + PFOGM_LEG + 1.0, 30.0), sys="TDB"),
            force_models=scb.ForceModelTranslation(primary_body=sc, **pfogm[k])))
    return sc, sequence


def _pfogm_observed(truth_sc, truth, out_dir):
    """Noiseless range and range-rate of the truth sequence every 60 s, on
    the 30 s propagation grid: off it, the first bracket of a leg declaring a
    PFOGM fails the STM interpolation check."""
    scb.Trajectory(state_array=truth.propagate(verbose=False).propagated_state_array
                   ).write_to_spk(str(out_dir / f"{truth.name}.bsp"))
    gs = scb.GroundStation("DSS-14")
    epochs = scb.EpochArray(np.arange(PFOGM_T0 + 30.0, PFOGM_T0 + 3 * PFOGM_LEG, 60.0),
                            sys="TDB")
    observed = {}
    for model, units in (
            (scb.RangeIdeal("R", gs, sigma=scb.ArrayWUnits(1e-3, km),
                            sequence_definition=truth), km),
            (scb.RangeRateIdeal("RR", gs, sigma=scb.ArrayWUnits(1e-6, km / sec),
                                sequence_definition=truth), km / sec)):
        model.write_observed_measurements(target=truth_sc, epoch_array=epochs, noisy=False,
                                          file_name=model.name,
                                          folder_path_override=str(out_dir))
        observed[model.name] = model.observed_measurements(
            file_name=str(out_dir / f"{model.name}.json"), meas_name="meas_sim", units=units)
    return observed


def _pfogm_fit(filter_class, sequence, observed, out_dir, initial_sigmas,
               extra_apriori_sigmas, stochastic_batches=True, process_noise=True,
               covariance_analysis=False, smooth=False):
    """One pass of a filter with SNC (unless ``process_noise`` is False) from
    the unperturbed, zero-PFOGM reference. The a-priori sigmas are tight:
    with loose ones the LKF and the SRIF part at the float64 conditioning
    limit, PFOGM or not."""
    gs = scb.GroundStation("DSS-14")
    measurements = scb.MeasurementSpec.from_dict([
        {"model": scb.RangeIdeal("R", gs, sigma=scb.ArrayWUnits(1e-3, km),
                                 sequence_definition=sequence),
         "observed_meas": observed["R"], "dataset_name": "R"},
        {"model": scb.RangeRateIdeal("RR", gs, sigma=scb.ArrayWUnits(1e-6, km / sec),
                                     sequence_definition=sequence),
         "observed_meas": observed["RR"], "dataset_name": "RR"},
    ])
    settings = scb.FilterSettings(
        initial_covariance=scb.CovarianceMatrix(
            [scb.ArrayWUnits(1.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3
            + [scb.ArrayWUnits(sigma, km / sec**2) for sigma in initial_sigmas],
            scb.EpochArray(PFOGM_T0, sys="TDB"), from_list=True,
            extra_apriori_sigmas=extra_apriori_sigmas),
        output=scb.OutputSettings(
            solution_output_path=str(out_dir), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        process_noise=scb.ProcessNoiseSettings(
            type="SNC",
            Q_cont=scb.CovarianceMatrix([scb.ArrayWUnits(1e-9, km * sec**-1.5)] * 3,
                                        scb.EpochArray(PFOGM_T0, sys="TDB"), from_list=True))
        if process_noise else None,
        covariance_analysis=covariance_analysis,
        stochastic_batches=stochastic_batches,
    )
    traj_name = f"{sequence.name}.bsp"
    fitted = filter_class(propagator=sequence, settings=settings, measurements=measurements,
                          traj_name=traj_name, traj_dir=str(out_dir))
    solution, _, _ = fitted.fit(max_iterations=1, verbose=False, traj_name=traj_name,
                                if_sequential_smooth=smooth)
    return fitted, solution


def _full_covariances(od_filter, smoothed=False):
    """The filter's covariance history over each leg's full state: with
    stochastic batches a row holds only the states carried at its epoch."""
    rows = od_filter.smoothed_covariance if smoothed else od_filter.covariance_history
    states = od_filter.covariance_states
    fills = od_filter.smoothed_covariance_fill if smoothed else od_filter.covariance_fill
    return [P if states is None else scb.FilterOD.expand_history_covariance(P, states[k], fills[k])
            for k, P in enumerate(rows)]


def _assert_histories_match(lkf, srif):
    """The LKF and the SRIF carry the same state, deviation and covariance at
    every step."""
    sizes = [np.size(dx) for dx in lkf.state_deviation_history]
    assert [np.size(dx) for dx in srif.state_deviation_history] == sizes
    for dx_l, dx_s, P_l, P_s in zip(lkf.state_deviation_history, srif.state_deviation_history,
                                    _full_covariances(lkf), _full_covariances(srif)):
        P_l, P_s = np.asarray(P_l, float), np.asarray(P_s, float)
        s_l, s_s = np.sqrt(np.diag(P_l)), np.sqrt(np.diag(P_s))
        np.testing.assert_allclose(s_l, s_s, rtol=1e-7, atol=0.0)
        np.testing.assert_allclose(P_l / np.outer(s_l, s_l),
                                   P_s / np.outer(s_s, s_s), rtol=0.0, atol=1e-7)
        assert np.max(np.abs(np.asarray(dx_l, float).ravel()
                             - np.asarray(dx_s, float).ravel()) / s_l) < 1e-7
    return sizes


def test_matches_srif_with_pfogm_on_one_leg(tmp_path):
    """
    A PFOGM declared on the middle leg of a sequence only: the LKF and the
    SRIF agree through the 6 -> 15 -> 6 state, the batches the leg does not
    reach get no deviation, and the estimated trajectory has no hole where
    the parameter's rows met the next leg.
    """
    truth_sc, truth = _pfogm_middle_leg("pfogm_truth", -61000, PFOGM_POS + [0.3, -0.2, 0.1],
                                        PFOGM_VEL + [2e-4, -1e-4, 3e-4], PFOGM_TRUE)
    observed = _pfogm_observed(truth_sc, truth, tmp_path)

    fits = []
    for filter_class in (scb.LKF, scb.SRIF):
        _, sequence = _pfogm_middle_leg(f"pfogm_{filter_class.__name__.lower()}", -61100,
                                        PFOGM_POS, PFOGM_VEL, np.zeros(3))
        fits.append(_pfogm_fit(
            filter_class, sequence, observed, tmp_path / filter_class.__name__, [],
            {"a_pfogm": scb.ArrayWUnits(np.full(9, 1e-8), km / sec**2)}))
    (lkf, lkf_solution), (srif, srif_solution) = fits

    sizes = _assert_histories_match(lkf, srif)
    assert (sizes[0], max(sizes), sizes[-1]) == (6, 15, 6)

    # position, velocity, a_pfogm (3 batches of 3)
    apriori = np.r_[np.full(3, 1.0), np.full(3, 1e-3), np.full(9, 1e-8)]
    final = [np.asarray(f._delta0_hist[-1], float).ravel() for f in (lkf, srif)]
    np.testing.assert_allclose(final[0] / apriori, final[1] / apriori, rtol=0.0, atol=1e-7)
    for dx in final:
        assert np.all(dx[6:9] == 0.0) and np.all(dx[12:15] == 0.0)
        assert np.any(dx[9:12] != 0.0)
    for solution in (lkf_solution, srif_solution):
        assert not np.isnan(np.asarray(solution.state_est, float)[:, :6]).any()


def test_matches_srif_with_pfogm_redeclared_after_a_coast(tmp_path):
    """
    A PFOGM on the first leg, none on the second, a new one with its own
    force model on the third: the third leg's a_pfogm2 starts from the
    a_pfogm sigma (one value spread over its six scalars), the LKF and the
    SRIF agree through the 9 -> 6 -> 12 state, and both PFOGMs are estimated.
    """
    truth_sc, truth = _pfogm_redeclared("pfogm2_truth", -61200, PFOGM_POS + [0.3, -0.2, 0.1],
                                        PFOGM_VEL + [2e-4, -1e-4, 3e-4], PFOGM_TRUE,
                                        PFOGM2_TRUE)
    observed = _pfogm_observed(truth_sc, truth, tmp_path)

    fits = []
    for filter_class in (scb.LKF, scb.SRIF):
        _, sequence = _pfogm_redeclared(f"pfogm2_{filter_class.__name__.lower()}", -61300,
                                        PFOGM_POS, PFOGM_VEL, np.zeros(3), np.zeros(6))
        fits.append(_pfogm_fit(
            filter_class, sequence, observed, tmp_path / filter_class.__name__, [1e-8] * 3,
            {"a_pfogm": scb.ArrayWUnits(1e-8, km / sec**2)}))
    (lkf, _), (srif, _) = fits

    sizes = _assert_histories_match(lkf, srif)
    assert (sizes[0], sizes[-1]) == (9, 12)
    assert set(sizes) == {6, 9, 12}

    # at the second node a_pfogm2 enters with the a_pfogm sigma
    node = int(np.nonzero(np.asarray(lkf.timeline_times, float) == PFOGM_T0 + 2 * PFOGM_LEG)[0][0])
    P_node = np.asarray(_full_covariances(lkf)[node], float)
    np.testing.assert_allclose(np.sqrt(np.diag(P_node))[6:], np.full(6, 1e-8), rtol=1e-12)

    # position, velocity, a_pfogm, a_pfogm2
    apriori = np.r_[np.full(3, 1.0), np.full(3, 1e-3), np.full(9, 1e-8)]
    final = [np.asarray(f._delta0_hist[-1], float).ravel() for f in (lkf, srif)]
    np.testing.assert_allclose(final[0] / apriori, final[1] / apriori, rtol=0.0, atol=1e-7)
    for dx in final:
        assert dx.size == 15
        assert np.any(dx[6:9] != 0.0) and np.any(dx[9:15] != 0.0)


def test_matches_srif_with_pfogm_carried_through_a_coast(tmp_path):
    """
    The same a_pfogm on the first and third legs is one parameter: it stays
    in the 15-element state through the coast, the LKF and the SRIF agree,
    the batch only the coast spans gets no deviation, and the ones the two
    legs fly are both estimated.
    """
    truth_sc, truth = _pfogm_carried("pfogmc_truth", -61400, PFOGM_POS + [0.3, -0.2, 0.1],
                                     PFOGM_VEL + [2e-4, -1e-4, 3e-4],
                                     np.r_[PFOGM_TRUE, np.zeros(3), PFOGM2_TRUE[:3]])
    observed = _pfogm_observed(truth_sc, truth, tmp_path)

    fits = []
    for filter_class in (scb.LKF, scb.SRIF):
        _, sequence = _pfogm_carried(f"pfogmc_{filter_class.__name__.lower()}", -61500,
                                     PFOGM_POS, PFOGM_VEL, np.zeros(9))
        fits.append(_pfogm_fit(
            filter_class, sequence, observed, tmp_path / filter_class.__name__, [1e-8] * 9, {}))
    (lkf, lkf_solution), (srif, srif_solution) = fits

    sizes = _assert_histories_match(lkf, srif)
    assert set(sizes) == {15}

    # position, velocity, a_pfogm (3 batches of 3)
    apriori = np.r_[np.full(3, 1.0), np.full(3, 1e-3), np.full(9, 1e-8)]
    final = [np.asarray(f._delta0_hist[-1], float).ravel() for f in (lkf, srif)]
    np.testing.assert_allclose(final[0] / apriori, final[1] / apriori, rtol=0.0, atol=1e-7)
    for dx in final:
        assert dx.size == 15
        assert np.all(dx[9:12] == 0.0)
        assert np.any(dx[6:9] != 0.0) and np.any(dx[12:15] != 0.0)
    for solution in (lkf_solution, srif_solution):
        assert not np.isnan(np.asarray(solution.state_est, float)[:, :6]).any()


@pytest.mark.parametrize("filter_class", [scb.LKF, scb.SRIF])
def test_structured_stms_give_the_dense_fit(tmp_path, monkeypatch, filter_class):
    """
    The PFOGM legs keep their STM histories factored
    (Propagator.structured_STM), and the filter reads them through the
    trajectory: carrying every batch, it carries the state, deviation and
    covariance it carries from the matrices of the dense integration.
    """
    truth_sc, truth = _pfogm_carried("pfogms_truth", -61600, PFOGM_POS + [0.3, -0.2, 0.1],
                                     PFOGM_VEL + [2e-4, -1e-4, 3e-4],
                                     np.r_[PFOGM_TRUE, np.zeros(3), PFOGM2_TRUE[:3]])
    observed = _pfogm_observed(truth_sc, truth, tmp_path)

    fits = []
    for spice_id, structured in ((-61700, True), (-61800, False)):
        monkeypatch.setattr(scb.Propagator, "_STRUCTURED_STM", structured)
        _, sequence = _pfogm_carried(f"pfogms_{spice_id}", spice_id, PFOGM_POS, PFOGM_VEL,
                                     np.zeros(9))
        fits.append(_pfogm_fit(filter_class, sequence, observed, tmp_path / str(spice_id),
                               [1e-8] * 9, {}, stochastic_batches=False))
    (structured, _), (dense, _) = fits

    stms = structured.trajectory.STMs
    assert scb.Trajectory.is_structured_stm(stms[0]) and scb.Trajectory.is_structured_stm(stms[2])
    assert not any(scb.Trajectory.is_structured_stm(stm) for stm in dense.trajectory.STMs)
    _assert_histories_match(structured, dense)


def _assert_stochastic_matches_full(stochastic, full, tol, covariance_analysis=False,
                                    fills=True):
    """
    A filter carrying only the active batches against one carrying all of
    them: the same filtered deviation and covariance of the states the first
    carries at every epoch, and the same smoothed deviation of every state and
    covariance (with ``fills``, also the smoothed variances of the batches it
    did not carry). Sigma-relative, column by column.
    """
    assert full.covariance_states is None
    assert len(stochastic.covariance_history) == len(full.covariance_history)
    smoothed_full = _full_covariances(full, smoothed=True)
    for k, states in enumerate(stochastic.covariance_states):
        P = np.asarray(full.covariance_history[k], float)[np.ix_(states, states)]
        sigma = np.sqrt(np.diag(P))
        np.testing.assert_allclose(stochastic.covariance_history[k] / np.outer(sigma, sigma),
                                   P / np.outer(sigma, sigma), rtol=0.0, atol=tol)
        P_s = np.asarray(smoothed_full[k], float)
        sigma_s = np.sqrt(np.diag(P_s))
        P_s_stoch = _full_covariances(stochastic, smoothed=True)[k]
        block = np.ix_(states, states)
        np.testing.assert_allclose(P_s_stoch[block] / np.outer(sigma_s[states], sigma_s[states]),
                                   P_s[block] / np.outer(sigma_s[states], sigma_s[states]),
                                   rtol=0.0, atol=tol)
        if fills:
            np.testing.assert_allclose(np.diag(P_s_stoch), np.diag(P_s), rtol=tol, atol=0.0)
        if covariance_analysis:
            continue
        dx = np.asarray(stochastic.state_deviation_history[k], float).ravel()
        dx_full = np.asarray(full.state_deviation_history[k], float).ravel()
        assert np.max(np.abs(dx[states] - dx_full[states]) / sigma) < tol
        dx_s = np.asarray(stochastic.smoothed_state_deviation[k], float).ravel()
        dx_s_full = np.asarray(full.smoothed_state_deviation[k], float).ravel()
        assert np.max(np.abs(dx_s - dx_s_full) / sigma_s) < tol


_PFOGM_LAYOUTS = {
    # sequence builder, truth PFOGM, reference PFOGM, sigmas, extra a priori
    "carried": (_pfogm_carried, (np.r_[PFOGM_TRUE, np.zeros(3), PFOGM2_TRUE[:3]],),
                (np.zeros(9),), [1e-8] * 9, {}),
    "middle leg": (_pfogm_middle_leg, (PFOGM_TRUE,), (np.zeros(3),), [],
                   {"a_pfogm": scb.ArrayWUnits(np.full(9, 1e-8), km / sec**2)}),
    "redeclared": (_pfogm_redeclared, (PFOGM_TRUE, PFOGM2_TRUE), (np.zeros(3), np.zeros(6)),
                   [1e-8] * 3, {"a_pfogm": scb.ArrayWUnits(1e-8, km / sec**2)}),
}


@pytest.mark.parametrize("covariance_analysis", [False, True])
@pytest.mark.parametrize("layout", list(_PFOGM_LAYOUTS))
@pytest.mark.parametrize("filter_class, tol", [(scb.LKF, 1e-7), (scb.SRIF, 1e-9)])
def test_stochastic_batches_match_every_batch_in_the_state(tmp_path, filter_class, tol,
                                                           layout, covariance_analysis):
    """
    Carrying only the PFOGM batches active at each epoch
    (FilterSettings.stochastic_batches, the default) the sequential filters
    give the solution they give with every batch in the state, across the
    nodes where the batches are declared, carried or dropped: the filtered
    solution of the states carried and, smoothed, the solution of every
    state. The state holds at most the position, the velocity and one batch,
    and fit smooths without being asked to. The LKF's tolerance is the
    rounding of its covariance form with every batch in the state: against
    the SRIF, the one carrying only the active batches is the closer.
    """
    make, truth_pfogm, pfogm, sigmas, extra = _PFOGM_LAYOUTS[layout]
    base = -62000 - 100 * list(_PFOGM_LAYOUTS).index(layout)
    truth_sc, truth = make(f"sb{base}_truth", base, PFOGM_POS + [0.3, -0.2, 0.1],
                           PFOGM_VEL + [2e-4, -1e-4, 3e-4], *truth_pfogm)
    observed = _pfogm_observed(truth_sc, truth, tmp_path)

    fits = []
    for j, stochastic in enumerate((True, False)):
        _, sequence = make(f"sb{base}_{j}", base - 1 - j, PFOGM_POS, PFOGM_VEL, *pfogm)
        fits.append(_pfogm_fit(filter_class, sequence, observed, tmp_path / str(j), sigmas,
                               extra, stochastic_batches=stochastic,
                               covariance_analysis=covariance_analysis,
                               smooth=not stochastic)[0])
    stochastic, full = fits

    assert max(states.size for states in stochastic.covariance_states) == 9
    assert len(stochastic.smoothed_covariance) == len(stochastic.covariance_history)
    _assert_stochastic_matches_full(stochastic, full, tol, covariance_analysis)


@pytest.mark.parametrize("filter_class", [scb.LKF, scb.SRIF])
def test_mapping_back_across_a_node_warns_about_uncarried_batches(tmp_path, filter_class):
    """
    The final covariance, on the coast after the leg declaring a PFOGM,
    mapped back into that leg moves batches the row does not hold: with
    stochastic batches their correlations are lost and propagate_covariance
    says so, without them it does not.
    """
    truth_sc, truth = _pfogm_middle_leg("uw_truth", -64000, PFOGM_POS + [0.3, -0.2, 0.1],
                                        PFOGM_VEL + [2e-4, -1e-4, 3e-4], PFOGM_TRUE)
    observed = _pfogm_observed(truth_sc, truth, tmp_path)
    # Inside the PFOGM leg, on the propagation grid
    epochs = scb.EpochArray(np.array([PFOGM_T0 + 1.5 * PFOGM_LEG]), sys="TDB")

    for j, stochastic in enumerate((True, False)):
        _, sequence = _pfogm_middle_leg(f"uw_{j}", -64001 - j, PFOGM_POS, PFOGM_VEL,
                                        np.zeros(3))
        _, solution = _pfogm_fit(filter_class, sequence, observed, tmp_path / str(j), [],
                                 {"a_pfogm": scb.ArrayWUnits(np.full(9, 1e-8), km / sec**2)},
                                 stochastic_batches=stochastic)
        if stochastic:
            with pytest.warns(scb.SolutionOD.UncarriedStatesWarning, match="a_pfogm"):
                solution.propagate_covariance(epochs, use_smoothed=False, use_all_data=True)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error", scb.SolutionOD.UncarriedStatesWarning)
                solution.propagate_covariance(epochs, use_smoothed=False, use_all_data=True)
