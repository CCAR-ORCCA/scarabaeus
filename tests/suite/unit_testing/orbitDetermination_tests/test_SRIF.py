# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =================================#
#  Unit Tests for the SRIF class  #
# =================================#
import scarabaeus as scb
import numpy as np
import pytest
from scarabaeus.units.ArrayWUnits import ArrayWUnits as awu

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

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

    return scb.StateArray(epochs[0], origin, state=scb.StateDefinition()
                                                .position(sc, pos_0)
                                                .velocity(sc, vel_0),)


@pytest.fixture
def force_model(sc):
    return scb.ForceModelTranslation(primary_body=sc,)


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
    state_sigma_list = [
        pos_sigma,
        pos_sigma,
        pos_sigma,
        vel_sigma,
        vel_sigma,
        vel_sigma,]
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
    # Spectral density of the unmodeled acceleration, of dimension length^2/time^3
    Q_diag = scb.ArrayWUnits(1e-8, km * sec**-1.5)
    pytest.skip('UPDATE TO USE GENERIC MEAS')
    Q_diag = scb.ArrayWUnits(1e-8, km * sec**-2)
    Q_sigma_list = [Q_diag, Q_diag, Q_diag]
    Q_cont = scb.CovarianceMatrix(Q_sigma_list, epochs[0], from_list=True)

    settings = scb.FilterSettings(
        initial_covariance=covar_mat,
        process_noise=scb.ProcessNoiseSettings(type="SNC", Q_cont=Q_cont),)
    SRIF_it1 = scb.SRIF(
        propagator=propagator,
        settings=settings,
        measurements=measurements,
        traj_name="orbiter_ref_it1.bsp", )

    assert SRIF_it1.propagator == propagator
    assert SRIF_it1.measurements == measurements
    assert SRIF_it1.settings == settings
    assert SRIF_it1.initial_covariance == settings.initial_covariance


def _run_burn_sequence(filter_cls, out_dir):
    """Covariance analysis over coast, finite burn (adding dRA1, dDEC1 and
    k_thrust1, all estimated) and coast (dropping them): two nodes, no
    considered state."""
    N, rad = scb.Units.get_units(["N", "rad"])
    t_m1 = 923000647.3506516
    t_m1_end = t_m1 + 600.0
    start_time, end_time = t_m1 - 600.0, t_m1_end + 600.0
    u = 1.0 / np.sqrt(2.0)

    maneuver = scb.Maneuver()
    maneuver.thrust = scb.ArrayWUnits(0.2, N)
    maneuver.mass_flow = scb.ArrayWUnits(0.2 / (2200.0 * 9.80665), kg / sec)
    maneuver.start_time = scb.EpochArray(t_m1, "TDB")
    maneuver.end_time = scb.EpochArray(t_m1_end, "TDB")
    maneuver.ux = scb.ArrayWUnits(u, None)
    maneuver.uy = scb.ArrayWUnits(0.0, None)
    maneuver.uz = scb.ArrayWUnits(u, None)

    sc = scb.Spacecraft("srif_seq_sc", -60000, scb.ArrayWUnits(2300.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    origin = scb.CelestialBody.from_constants("SUN")

    def prop(definition, t0, t1, burn=None):
        state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"), origin=origin,
                               state=definition)
        force_model = scb.ForceModelTranslation(
            primary_body=sc, cannonball_SRP=True, finite_burn=burn is not None,
            maneuver=burn)
        return scb.Propagator(
            primary_body=sc, state_vector=state,
            tspan=scb.EpochArray(np.arange(t0, t1 + 10.0, 10.0), sys="TDB"),
            force_models=force_model)

    coast = (scb.StateDefinition()
             .position(sc, scb.ArrayWFrame(
                 np.array([-2.65643964e08, 1.88333350e08, 1.01979698e08]), km, J2000))
             .velocity(sc, scb.ArrayWFrame(
                 np.array([-9.07510541, -12.48432651, -4.46105273]), km / sec, J2000)))
    burn = (scb.StateDefinition.empty_pv(sc, frame=J2000)
            .param("dRA1", sc, scb.ArrayWFrame(0.4, rad, J2000),
                   estimation="estimated", dynamics="static")
            .param("dDEC1", sc, scb.ArrayWFrame(0.3, rad, J2000),
                   estimation="estimated", dynamics="static")
            .param("k_thrust1", sc, scb.ArrayWFrame(0.9, None, None),
                   estimation="estimated", dynamics="static"))

    sequence = scb.MissionSequence("srif_sequence")
    sequence.addLeg(name="coast", prop=prop(coast, start_time, t_m1))
    sequence.addFiniteBurn(name="burn", prop=prop(burn, t_m1, t_m1_end, maneuver))
    sequence.addLeg(name="final coast", prop=prop(
        scb.StateDefinition.empty_pv(sc, frame=J2000), t_m1_end, end_time))

    gs = scb.GroundStation("DSS-14")
    meas_epochs = scb.EpochArray(np.arange(start_time + 30.0, end_time - 30.0, 60.0),
                                 sys="TDB")
    measurements = scb.MeasurementSpec.from_dict([
        {"model": scb.RangeIdeal("R", gs, sigma=scb.ArrayWUnits(1e-3, km),
                                 sequence_definition=sequence),
         "dataset_name": "R", "epochs": meas_epochs},
        {"model": scb.RangeRateIdeal("RR", gs, sigma=scb.ArrayWUnits(1e-6, km / sec),
                                     sequence_definition=sequence),
         "dataset_name": "RR", "epochs": meas_epochs},
    ])

    settings = scb.FilterSettings(
        initial_covariance=scb.CovarianceMatrix(
            [scb.ArrayWUnits(100.0, km)] * 3 + [scb.ArrayWUnits(0.01, km / sec)] * 3,
            scb.EpochArray(start_time, sys="TDB"), from_list=True,
            extra_apriori_sigmas={
                "dRA1": scb.ArrayWUnits(np.deg2rad(0.5), rad),
                "dDEC1": scb.ArrayWUnits(np.deg2rad(0.5), rad),
                "k_thrust1": scb.ArrayWUnits(0.05, None),
            }),
        output=scb.OutputSettings(
            solution_output_path=str(out_dir), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        covariance_analysis=True,
    )
    traj_name = f"srif_sequence_{filter_cls.__name__}.bsp"
    od_filter = filter_cls(propagator=sequence, settings=settings,
                           measurements=measurements, traj_name=traj_name,
                           traj_dir=str(out_dir))
    solution, _, _ = od_filter.fit(max_iterations=1, verbose=False, traj_name=traj_name)
    return od_filter, solution, start_time + 30.0


def test_sequence_carries_information_across_nodes(tmp_path):
    """
    With no considered state, SRIF carries its square-root information across
    each node instead of re-factoring the node covariance, and keeps it for
    mapping back. Each kept information factors its node covariance, the final
    covariance is SRIFB's, and mapping it back across both nodes gives SRIFB's
    covariance at the first measurement.
    """
    pytest.skip('UPDATE TO USE GENERIC MEAS')
    srif, solution, t_first = _run_burn_sequence(scb.SRIF, tmp_path / "srif")
    srifb, _, _ = _run_burn_sequence(scb.SRIFB, tmp_path / "srifb")

    assert len(srif._node_informations) == len(srif._node_covariances) == 2
    for R, P in zip(srif._node_informations, srif._node_covariances):
        # compared as correlations: the node covariance is too ill-conditioned
        # for R P R^T to come back as the identity in float64
        R_inv = np.linalg.inv(R)
        sigma = np.sqrt(np.diag(P))
        np.testing.assert_allclose((R_inv @ R_inv.T - P) / np.outer(sigma, sigma),
                                   0.0, atol=1e-9)

    P_srif = np.asarray(srif.covariance_history[-1], dtype=float)
    P_srifb = np.asarray(srifb.covariance_history[-1], dtype=float)
    assert P_srif.shape == P_srifb.shape == (6, 6)
    np.testing.assert_allclose(P_srif, P_srifb, rtol=1e-6)

    P_back = solution.propagate_covariance(
        scb.EpochArray([t_first], sys="TDB"), use_smoothed=False,
        include_consider=True, lookback_s=0.0, use_all_data=True)[0]
    np.testing.assert_allclose(np.asarray(P_back, dtype=float),
                               np.asarray(srifb.covariance_history[0], dtype=float),
                               rtol=1e-6)


IMPULSIVE_T0 = 662731200.0  # 2021 Jan 1 00:00:00 TDB
IMPULSIVE_LEG = 1200.0


def _impulsive_sequence(name, spice_id, position, velocity, dv,
                        dv_estimation="estimated"):
    """Coast, impulsive burn dv and coast estimating (or considering) it as
    dv_man: the second leg starts before the burn, so its first STM is the
    burn's MTM, not the identity."""
    sc = scb.Spacecraft(name, spice_id, scb.ArrayWUnits(1000.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    origin = scb.CelestialBody.from_constants("Earth")
    dv = scb.ArrayWFrame(dv, km / sec, J2000)
    sequence = scb.MissionSequence(name)
    for k in range(2):
        t0 = IMPULSIVE_T0 + k * IMPULSIVE_LEG
        if k == 0:
            definition = (scb.StateDefinition()
                          .position(sc, scb.ArrayWFrame(position, km, J2000))
                          .velocity(sc, scb.ArrayWFrame(velocity, km / sec, J2000)))
        else:
            definition = scb.StateDefinition.empty_pv(sc, frame=J2000).param(
                "dv_man", sc, dv, estimation=dv_estimation, dynamics="static")
        state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"), origin=origin,
                               state=definition)
        prop = scb.Propagator(
            primary_body=sc, state_vector=state,
            tspan=scb.EpochArray(np.arange(t0, t0 + IMPULSIVE_LEG + 1.0, 30.0), sys="TDB"),
            force_models=scb.ForceModelTranslation(primary_body=sc))
        sequence.addLeg(name=f"leg {k}", prop=prop)
        if k == 0:
            sequence.addBurn("burn", scb.ImpulsiveBurn(delta_v=dv), prop)
    return sc, sequence


def _impulsive_observations(out_dir):
    """Noiseless range and range-rate every 60 s over both legs of a truth
    off the reference, with a nonzero burn."""
    truth_sc, truth = _impulsive_sequence(
        "impulsive_truth", -60013, np.array([7000.3, -0.2, 0.1]),
        np.array([1e-4, 7.5002, 0.1]), np.array([2e-3, -1e-3, 5e-4]))
    scb.Trajectory(state_array=truth.propagate(verbose=False).propagated_state_array
                   ).write_to_spk(str(out_dir / f"{truth.name}.bsp"))
    gs = scb.GroundStation("DSS-14")
    epochs = scb.EpochArray(np.arange(IMPULSIVE_T0 + 30.0, IMPULSIVE_T0 + 2 * IMPULSIVE_LEG,
                                      60.0), sys="TDB")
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


def _impulsive_snc():
    """SNC of a 1e-8 km/s^2 acceleration held over the 60 s between
    measurements, against the 1e-6 km/s range-rate sigma."""
    return scb.ProcessNoiseSettings(
        type="SNC",
        Q_cont=scb.CovarianceMatrix([scb.ArrayWUnits(1e-8 * np.sqrt(60.0),
                                                     km * sec**-1.5)] * 3,
                                    scb.EpochArray(IMPULSIVE_T0, sys="TDB"), from_list=True))


def _impulsive_fit(filter_cls, observed, out_dir, dv_estimation="estimated",
                   process_noise=None, max_iterations=2, smooth=False,
                   covariance_analysis=False):
    """Iterations from the zero-burn reference, two by default: the second
    starts with the nonzero dv_man a-priori deviation the first moved the
    reference by. With ``smooth`` every pass is smoothed; a covariance
    analysis makes a single pass."""
    _, sequence = _impulsive_sequence(
        f"impulsive_{filter_cls.__name__.lower()}", -60012,
        np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.1]), np.zeros(3),
        dv_estimation)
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
            [scb.ArrayWUnits(1.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3,
            scb.EpochArray(IMPULSIVE_T0, sys="TDB"), from_list=True,
            extra_apriori_sigmas={"dv_man": scb.ArrayWUnits(np.full(3, 1e-2), km / sec)}),
        output=scb.OutputSettings(
            solution_output_path=str(out_dir), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        process_noise=process_noise,
        covariance_analysis=covariance_analysis,
    )
    traj_name = f"{sequence.name}.bsp"
    od_filter = filter_cls(propagator=sequence, settings=settings,
                           measurements=measurements, traj_name=traj_name,
                           traj_dir=str(out_dir))
    od_filter.fit(max_iterations=max_iterations, verbose=False, traj_name=traj_name,
                  if_sequential_smooth=smooth)
    return od_filter


@pytest.mark.parametrize("filter_cls", [scb.SRIF, scb.LKF])
def test_sequence_matches_srifb_across_impulsive_burn(tmp_path, filter_cls):
    """
    Across an impulsive burn the sequential filters agree with SRIFB. Forward,
    they carry the deviation through the burn's MTM along with the information
    or covariance: the second iteration starts the estimated dv_man off its
    reference, and without the jump its estimate misses by hundreds of sigma.
    Backward, the final estimate crosses the node before the burn: crossing it
    after puts the dv_man correction into the first leg's velocity, kilometres
    off at its start.
    """
    observed = _impulsive_observations(tmp_path)
    pytest.skip('UPDATE TO USE GENERIC MEAS')
    truth_sc, truth = _impulsive_sequence(
        "impulsive_truth", -60013, np.array([7000.3, -0.2, 0.1]),
        np.array([1e-4, 7.5002, 0.1]), np.array([2e-3, -1e-3, 5e-4]))
    scb.Trajectory(state_array=truth.propagate(verbose=False).propagated_state_array
                   ).write_to_spk(str(tmp_path / f"{truth.name}.bsp"))
    gs = scb.GroundStation("DSS-14")
    epochs = scb.EpochArray(np.arange(IMPULSIVE_T0 + 30.0, IMPULSIVE_T0 + 2 * IMPULSIVE_LEG,
                                      60.0), sys="TDB")
    observed = {}
    for model, units in (
            (scb.RangeIdeal("R", gs, sigma=scb.ArrayWUnits(1e-3, km),
                            sequence_definition=truth), km),
            (scb.RangeRateIdeal("RR", gs, sigma=scb.ArrayWUnits(1e-6, km / sec),
                                sequence_definition=truth), km / sec)):
        model.write_observed_measurements(target=truth_sc, epoch_array=epochs, noisy=False,
                                          file_name=model.name,
                                          folder_path_override=str(tmp_path))
        observed[model.name] = model.observed_measurements(
            file_name=str(tmp_path / f"{model.name}.json"), meas_name="meas_sim", units=units)

    sequential = _impulsive_fit(filter_cls, observed, tmp_path / "sequential")
    srifb = _impulsive_fit(scb.SRIFB, observed, tmp_path / "srifb")

    dx = np.asarray(sequential.state_deviation_history[-1], dtype=float).ravel()
    dx_srifb = np.asarray(srifb.state_deviation_history[-1], dtype=float).ravel()
    sigma = np.sqrt(np.diag(np.asarray(srifb.covariance_history[-1], dtype=float)))
    assert dx.shape == dx_srifb.shape == (9,)
    np.testing.assert_allclose((dx - dx_srifb) / sigma, 0.0, atol=1e-6)
    # The reference both moved by
    np.testing.assert_allclose(sequential._delta0_total, srifb._delta0_total,
                               rtol=1e-6, atol=1e-12)


def _assert_same_covariances(P, P_ref, tol):
    """Equal sigmas to relative ``tol`` and correlations to absolute ``tol``,
    epoch by epoch; the legs may differ in size."""
    assert len(P) == len(P_ref)
    for P_k, P_ref_k in zip(P, P_ref):
        P_k, P_ref_k = np.asarray(P_k, dtype=float), np.asarray(P_ref_k, dtype=float)
        assert P_k.shape == P_ref_k.shape
        sigma, sigma_ref = np.sqrt(np.diag(P_k)), np.sqrt(np.diag(P_ref_k))
        np.testing.assert_allclose(sigma, sigma_ref, rtol=tol)
        np.testing.assert_allclose(P_k / np.outer(sigma, sigma),
                                   P_ref_k / np.outer(sigma_ref, sigma_ref), atol=tol)


def _assert_same_deviations(dx, dx_ref, P, tol):
    """Deviations equal to ``tol`` sigma of the covariances ``P``, epoch by
    epoch. Against the consider-augmented ones considering dv_man: the
    estimate moves with the dv_man error, by far more than its conditional
    sigma."""
    assert len(dx) == len(dx_ref) == len(P)
    for dx_k, dx_ref_k, P_k in zip(dx, dx_ref, P):
        dx_k = np.asarray(dx_k, dtype=float).ravel()
        dx_ref_k = np.asarray(dx_ref_k, dtype=float).ravel()
        assert dx_k.shape == dx_ref_k.shape
        np.testing.assert_allclose(
            (dx_k - dx_ref_k) / np.sqrt(np.diag(np.asarray(P_k, dtype=float))), 0.0, atol=tol)


# The LKF's covariance-form updates against the 1e-6 km/s range-rate sigma
# leave its covariance a few 1e-7 off the SRIFB's on the burn arc.
SMOOTHER_TOL = 5e-6


@pytest.mark.parametrize("dv_estimation", ["estimated", "considered"])
@pytest.mark.parametrize("filter_cls", [scb.SRIF, scb.LKF])
def test_sequence_smoother_matches_srifb_across_impulsive_burn(tmp_path, filter_cls,
                                                              dv_estimation):
    """
    Without process noise the smoothed solution at every epoch of both legs
    is the batch one mapped there: the smoother crosses the node before the
    burn, back through its MTM. Considering dv_man, the second leg keeps its
    consider-augmented covariance apart, and the first leg, considering
    nothing, gets it as its covariance: the dv_man error reaches the first
    leg's estimate through the second leg's data. Every iteration moves the
    reference by the smoothed deviation at the start, as the batch does.
    """
    observed = _impulsive_observations(tmp_path)
    sequential = _impulsive_fit(filter_cls, observed, tmp_path / "sequential",
                                dv_estimation, smooth=True)
    srifb = _impulsive_fit(scb.SRIFB, observed, tmp_path / "srifb", dv_estimation)

    assert len(sequential._delta0_hist) == len(srifb._delta0_hist) == 2
    np.testing.assert_allclose(np.hstack(sequential._delta0_hist),
                               np.hstack(srifb._delta0_hist), rtol=1e-6, atol=1e-12)

    solution = sequential._solution_history_smooth[-1]
    t = solution._timeline_epochs()
    np.testing.assert_array_equal(t, np.asarray(srifb.timeline_times, dtype=float).ravel())
    epochs = scb.EpochArray(t, sys="TDB")
    P = solution.propagate_covariance(epochs, use_smoothed=True)
    _assert_same_covariances(
        P, srifb._solution_history[-1].propagate_covariance(epochs, use_all_data=True),
        SMOOTHER_TOL)
    _assert_same_deviations(sequential.smoothed_state_deviation,
                            srifb.state_deviation_history, P, SMOOTHER_TOL)

    first_leg = [np.shape(P_k) == (6, 6) for P_k in solution.covariance_smooth]
    assert first_leg.count(True) == 20 and first_leg.count(False) == 21
    if dv_estimation == "considered":
        assert [P_c is None for P_c in solution.covariance_consider_smooth] == first_leg
    else:
        assert solution.covariance_consider_smooth is None


@pytest.mark.parametrize("dv_estimation", ["estimated", "considered"])
def test_sequence_smoothers_agree_with_process_noise(tmp_path, dv_estimation):
    """
    With SNC on both legs the smoothed covariance is no longer the final one
    mapped back. The LKF's RTS and the SRIF's Bierman smoother share no
    algebra and give the same solution at every epoch: deviations,
    covariances and the consider-augmented covariances. At the last epoch it
    is the filtered one; estimating dv_man it is nowhere more uncertain.
    """
    observed = _impulsive_observations(tmp_path)
    fits = {filter_cls: _impulsive_fit(filter_cls, observed,
                                       tmp_path / filter_cls.__name__, dv_estimation,
                                       process_noise=_impulsive_snc(), smooth=True)
            for filter_cls in (scb.SRIF, scb.LKF)}
    srif, lkf = fits[scb.SRIF], fits[scb.LKF]
    solutions = {od: od._solution_history_smooth[-1] for od in fits.values()}
    epochs = scb.EpochArray(solutions[srif]._timeline_epochs(), sys="TDB")
    P = {od: solution.propagate_covariance(epochs, use_smoothed=True)
         for od, solution in solutions.items()}

    _assert_same_covariances(P[lkf], P[srif], SMOOTHER_TOL)
    _assert_same_deviations(lkf.smoothed_state_deviation, srif.smoothed_state_deviation,
                            P[srif], SMOOTHER_TOL)
    if dv_estimation == "considered":
        assert ([P_c is None for P_c in lkf.smoothed_covariance_consider]
                == [P_c is None for P_c in srif.smoothed_covariance_consider])
        # the estimated blocks, the conditional covariances
        _assert_same_covariances([np.asarray(P_k)[:6, :6] for P_k in lkf.smoothed_covariance],
                                 [np.asarray(P_k)[:6, :6] for P_k in srif.smoothed_covariance],
                                 SMOOTHER_TOL)

    for od, solution in solutions.items():
        np.testing.assert_array_equal(np.asarray(od.smoothed_state_deviation[-1]).ravel(),
                                      np.asarray(od.state_deviation_history[-1]).ravel())
        np.testing.assert_array_equal(od.smoothed_covariance[-1], od.covariance_history[-1])
        P_mapped = solution.propagate_covariance(epochs[:1], use_smoothed=False,
                                                 use_all_data=True)[0]
        assert not np.allclose(np.diag(P[od][0]), np.diag(P_mapped), rtol=1e-2)
        if dv_estimation == "estimated":
            P_filtered = solution.propagate_covariance(epochs, use_smoothed=False,
                                                       lookback_s=0.0)
            for P_s, P_f in zip(P[od], P_filtered):
                assert np.all(np.diag(P_s) <= np.diag(P_f) * (1.0 + SMOOTHER_TOL))


@pytest.mark.parametrize("dv_estimation", ["estimated", "considered"])
@pytest.mark.parametrize("filter_cls", [scb.SRIF, scb.LKF])
def test_sequence_smoother_covariance_analysis(tmp_path, filter_cls, dv_estimation):
    """
    A covariance analysis smooths the covariances only, and smooths them as
    the full run does: the gains and the covariance and sensitivity
    recursions do not involve the state. One pass of each from the same
    reference, with SNC so that the smoothed covariances are not the final
    one mapped back, and the solution gives them at every epoch of both legs.
    """
    observed = _impulsive_observations(tmp_path)
    fits = {ca: _impulsive_fit(filter_cls, observed, tmp_path / f"ca_{ca}", dv_estimation,
                               process_noise=_impulsive_snc(), max_iterations=1,
                               smooth=True, covariance_analysis=ca)
            for ca in (False, True)}
    full, ca = fits[False], fits[True]

    assert ca.smoothed_state_deviation == []
    assert len(full.smoothed_state_deviation) == len(ca.smoothed_covariance) == 41
    _assert_same_covariances(ca.smoothed_covariance, full.smoothed_covariance, 1e-12)
    is_none = {od: [P_c is None for P_c in od.smoothed_covariance_consider]
               for od in (full, ca)}
    assert is_none[ca] == is_none[full]
    assert is_none[ca].count(False) == (21 if dv_estimation == "considered" else 0)
    _assert_same_covariances(
        [P_c for P_c in ca.smoothed_covariance_consider if P_c is not None],
        [P_c for P_c in full.smoothed_covariance_consider if P_c is not None], 1e-12)

    solutions = {od: od._solution_history_smooth[-1] for od in (full, ca)}
    epochs = scb.EpochArray(solutions[full]._timeline_epochs(), sys="TDB")
    _assert_same_covariances(
        solutions[ca].propagate_covariance(epochs, use_smoothed=True),
        solutions[full].propagate_covariance(epochs, use_smoothed=True), 1e-12)


def _finite_burn_fit(filter_cls, out_dir, burn_estimation, coast_estimation):
    """Covariance analysis over coast, finite burn (adding dRA1, dDEC1 and
    k_thrust1) and coast, the last declaring k_thrust1 again (carried) or
    not (dropped)."""
    N, rad = scb.Units.get_units(["N", "rad"])
    t_m1 = 923000647.3506516
    t_m1_end = t_m1 + 600.0
    start_time, end_time = t_m1 - 600.0, t_m1_end + 600.0
    u = 1.0 / np.sqrt(2.0)
    maneuver = scb.Maneuver()
    maneuver.thrust = scb.ArrayWUnits(0.2, N)
    maneuver.mass_flow = scb.ArrayWUnits(0.2 / (2200.0 * 9.80665), kg / sec)
    maneuver.start_time = scb.EpochArray(t_m1, "TDB")
    maneuver.end_time = scb.EpochArray(t_m1_end, "TDB")
    maneuver.ux = scb.ArrayWUnits(u, None)
    maneuver.uy = scb.ArrayWUnits(0.0, None)
    maneuver.uz = scb.ArrayWUnits(u, None)
    sc = scb.Spacecraft("srif_burn_sc", -60000, scb.ArrayWUnits(2300.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    origin = scb.CelestialBody.from_constants("SUN")

    def prop(definition, t0, t1, burn=None):
        state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"), origin=origin,
                               state=definition)
        return scb.Propagator(
            primary_body=sc, state_vector=state,
            tspan=scb.EpochArray(np.arange(t0, t1 + 10.0, 10.0), sys="TDB"),
            force_models=scb.ForceModelTranslation(
                primary_body=sc, cannonball_SRP=True, finite_burn=burn is not None,
                maneuver=burn))

    def k_thrust(definition, estimation):
        return definition.param("k_thrust1", sc, scb.ArrayWFrame(0.9, None, None),
                                estimation=estimation, dynamics="static")

    coast = (scb.StateDefinition()
             .position(sc, scb.ArrayWFrame(
                 np.array([-2.65643964e08, 1.88333350e08, 1.01979698e08]), km, J2000))
             .velocity(sc, scb.ArrayWFrame(
                 np.array([-9.07510541, -12.48432651, -4.46105273]), km / sec, J2000)))
    burn = k_thrust(scb.StateDefinition.empty_pv(sc, frame=J2000)
                    .param("dRA1", sc, scb.ArrayWFrame(0.4, rad, J2000),
                           estimation="estimated", dynamics="static")
                    .param("dDEC1", sc, scb.ArrayWFrame(0.3, rad, J2000),
                           estimation="estimated", dynamics="static"), burn_estimation)
    final = scb.StateDefinition.empty_pv(sc, frame=J2000)
    if coast_estimation is not None:
        final = k_thrust(final, coast_estimation)
    sequence = scb.MissionSequence("srif_burn_sequence")
    sequence.addLeg(name="coast", prop=prop(coast, start_time, t_m1))
    sequence.addFiniteBurn(name="burn", prop=prop(burn, t_m1, t_m1_end, maneuver))
    sequence.addLeg(name="final coast", prop=prop(final, t_m1_end, end_time))

    gs = scb.GroundStation("DSS-14")
    meas_epochs = scb.EpochArray(np.arange(start_time + 30.0, end_time - 30.0, 60.0),
                                 sys="TDB")
    measurements = scb.MeasurementSpec.from_dict([
        {"model": scb.RangeIdeal("R", gs, sigma=scb.ArrayWUnits(1e-3, km),
                                 sequence_definition=sequence),
         "dataset_name": "R", "epochs": meas_epochs},
        {"model": scb.RangeRateIdeal("RR", gs, sigma=scb.ArrayWUnits(1e-6, km / sec),
                                     sequence_definition=sequence),
         "dataset_name": "RR", "epochs": meas_epochs},
    ])
    settings = scb.FilterSettings(
        initial_covariance=scb.CovarianceMatrix(
            [scb.ArrayWUnits(100.0, km)] * 3 + [scb.ArrayWUnits(0.01, km / sec)] * 3,
            scb.EpochArray(start_time, sys="TDB"), from_list=True,
            extra_apriori_sigmas={"dRA1": scb.ArrayWUnits(np.deg2rad(0.5), rad),
                                  "dDEC1": scb.ArrayWUnits(np.deg2rad(0.5), rad),
                                  "k_thrust1": scb.ArrayWUnits(0.05, None)}),
        output=scb.OutputSettings(
            solution_output_path=str(out_dir), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        covariance_analysis=True,
    )
    traj_name = f"srif_burn_{filter_cls.__name__}.bsp"
    od_filter = filter_cls(propagator=sequence, settings=settings,
                           measurements=measurements, traj_name=traj_name,
                           traj_dir=str(out_dir))
    od_filter.fit(max_iterations=1, verbose=False, traj_name=traj_name)
    return od_filter


@pytest.mark.parametrize("burn_estimation, coast_estimation", [
    ("considered", None), ("considered", "considered"),
    ("considered", "estimated"), ("estimated", "considered")])
def test_sequence_carries_consider_information_across_nodes(tmp_path, burn_estimation,
                                                            coast_estimation):
    """
    Leaving a leg with considered states, SRIF carries the joint square-root
    information [[Rxx, Rxc], [0, Rcc]] across the node, so k_thrust1 may be
    dropped, kept considered, or move between the estimated and considered
    partitions without re-factoring a covariance. Without process noise its
    final covariances are the batch ones.
    """
    srif, srifb = (
        _finite_burn_fit(filter_cls, tmp_path / filter_cls.__name__, burn_estimation,
                         coast_estimation)
        for filter_cls in (scb.SRIF, scb.SRIFB))

    n_final = 6 if coast_estimation is None else 7
    assert np.shape(srif.covariance_history[-1]) == (n_final, n_final)
    _assert_same_covariances(srif.covariance_history[-1:], srifb.covariance_history[-1:],
                             1e-6)
    P_c, P_c_srifb = (od.covariance_consider_history[-1] for od in (srif, srifb))
    if coast_estimation == "considered":
        _assert_same_covariances([P_c], [P_c_srifb], 1e-6)
    else:
        assert P_c is None


def _impulsive_pfogm_sequence(name, spice_id, position, velocity, dv, a_pfogm,
                              dv_estimation="estimated"):
    """The coast, impulsive burn and coast of :func:`_impulsive_sequence` with
    a four-batch PFOGM over both legs (two batches each), carried across the
    node under the same name."""
    sc = scb.Spacecraft(name, spice_id, scb.ArrayWUnits(1000.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    origin = scb.CelestialBody.from_constants("Earth")
    dv = scb.ArrayWFrame(dv, km / sec, J2000)
    pfogm = dict(piecewise_first_order_gauss_markov=True,
                 pfogm_batch_length=scb.ArrayWUnits(IMPULSIVE_LEG / 2, sec), pfogm_n_batches=4,
                 pfogm_beta=scb.ArrayWUnits(np.full(3, 1 / 3600.0), sec**-1), t0=IMPULSIVE_T0)
    sequence = scb.MissionSequence(name)
    for k in range(2):
        t0 = IMPULSIVE_T0 + k * IMPULSIVE_LEG
        if k == 0:
            definition = (scb.StateDefinition()
                          .position(sc, scb.ArrayWFrame(position, km, J2000))
                          .velocity(sc, scb.ArrayWFrame(velocity, km / sec, J2000)))
        else:
            definition = scb.StateDefinition.empty_pv(sc, frame=J2000)
        definition = definition.param("a_pfogm", sc, scb.ArrayWFrame(a_pfogm, km / sec**2, J2000),
                                      estimation="estimated", dynamics="dynamic")
        if k == 1:
            definition = definition.param("dv_man", sc, dv, estimation=dv_estimation,
                                          dynamics="static")
        state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"), origin=origin,
                               state=definition)
        prop = scb.Propagator(
            primary_body=sc, state_vector=state,
            tspan=scb.EpochArray(np.arange(t0, t0 + IMPULSIVE_LEG + 1.0, 30.0), sys="TDB"),
            force_models=scb.ForceModelTranslation(primary_body=sc, **pfogm))
        sequence.addLeg(name=f"leg {k}", prop=prop)
        if k == 0:
            sequence.addBurn("burn", scb.ImpulsiveBurn(delta_v=dv), prop)
    return sc, sequence


@pytest.mark.parametrize("dv_estimation", ["estimated", "considered"])
@pytest.mark.parametrize("filter_cls, tol", [(scb.SRIF, 1e-8), (scb.LKF, SMOOTHER_TOL)])
def test_stochastic_batches_across_impulsive_burn(tmp_path, filter_cls, tol, dv_estimation):
    """
    With a PFOGM over both legs of the impulsive-burn sequence, SNC and
    dv_man estimated or considered, a filter carrying only the active batches
    (FilterSettings.stochastic_batches) gives the solution of one carrying
    every batch: the filtered solution of the states it carries at every
    epoch, through the node and the burn's MTM, and the smoothed solution of
    every state.
    """
    truth_sc, truth = _impulsive_pfogm_sequence(
        "imp_sb_truth", -63013, np.array([7000.3, -0.2, 0.1]), np.array([1e-4, 7.5002, 0.1]),
        np.array([2e-3, -1e-3, 5e-4]), 1e-9 * np.arange(1.0, 13.0))
    scb.Trajectory(state_array=truth.propagate(verbose=False).propagated_state_array
                   ).write_to_spk(str(tmp_path / f"{truth.name}.bsp"))
    gs = scb.GroundStation("DSS-14")
    epochs = scb.EpochArray(np.arange(IMPULSIVE_T0 + 30.0, IMPULSIVE_T0 + 2 * IMPULSIVE_LEG,
                                      60.0), sys="TDB")
    observed = {}
    for model, units in (
            (scb.RangeIdeal("R", gs, sigma=scb.ArrayWUnits(1e-3, km),
                            sequence_definition=truth), km),
            (scb.RangeRateIdeal("RR", gs, sigma=scb.ArrayWUnits(1e-6, km / sec),
                                sequence_definition=truth), km / sec)):
        model.write_observed_measurements(target=truth_sc, epoch_array=epochs, noisy=False,
                                          file_name=model.name,
                                          folder_path_override=str(tmp_path))
        observed[model.name] = model.observed_measurements(
            file_name=str(tmp_path / f"{model.name}.json"), meas_name="meas_sim", units=units)

    fits = []
    for j, stochastic in enumerate((True, False)):
        _, sequence = _impulsive_pfogm_sequence(
            f"imp_sb_{j}", -63100 - j, np.array([7000.0, 0.0, 0.0]),
            np.array([0.0, 7.5, 0.1]), np.zeros(3), np.zeros(12), dv_estimation)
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
                + [scb.ArrayWUnits(1e-8, km / sec**2)] * 12,
                scb.EpochArray(IMPULSIVE_T0, sys="TDB"), from_list=True,
                extra_apriori_sigmas={"dv_man": scb.ArrayWUnits(np.full(3, 1e-2), km / sec)}),
            output=scb.OutputSettings(
                solution_output_path=str(tmp_path / str(j)), solution_output_name="solution",
                save_reference_trajectory=False, save_estimated_trajectory=False),
            process_noise=_impulsive_snc(),
            stochastic_batches=stochastic,
        )
        traj_name = f"{sequence.name}.bsp"
        od_filter = filter_cls(propagator=sequence, settings=settings,
                               measurements=measurements, traj_name=traj_name,
                               traj_dir=str(tmp_path / str(j)))
        od_filter.fit(max_iterations=1, verbose=False, traj_name=traj_name,
                      if_sequential_smooth=not stochastic)
        fits.append(od_filter)
    stochastic, full = fits

    assert full.covariance_states is None
    for k, states in enumerate(stochastic.covariance_states):
        for rows, rows_full, dev, dev_full in (
                (stochastic.covariance_history, full.covariance_history,
                 stochastic.state_deviation_history, full.state_deviation_history),
                (stochastic.smoothed_covariance, full.smoothed_covariance,
                 stochastic.smoothed_state_deviation, full.smoothed_state_deviation)):
            P_full = np.asarray(rows_full[k], dtype=float)
            sigma = np.sqrt(np.diag(P_full))
            block = P_full[np.ix_(states, states)]
            np.testing.assert_allclose(
                np.asarray(rows[k]) / np.outer(sigma[states], sigma[states]),
                block / np.outer(sigma[states], sigma[states]), rtol=0.0, atol=tol)
            dx = np.asarray(dev[k], dtype=float).ravel()
            dx_full = np.asarray(dev_full[k], dtype=float).ravel()
            assert np.max(np.abs(dx[states] - dx_full[states]) / sigma[states]) < tol
        # every state once smoothed, the batches not carried included
        dx = np.asarray(stochastic.smoothed_state_deviation[k], dtype=float).ravel()
        dx_full = np.asarray(full.smoothed_state_deviation[k], dtype=float).ravel()
        sigma = np.sqrt(np.diag(np.asarray(full.smoothed_covariance[k], dtype=float)))
        assert np.max(np.abs(dx - dx_full) / sigma) < tol
