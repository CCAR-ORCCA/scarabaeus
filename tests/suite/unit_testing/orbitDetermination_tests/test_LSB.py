# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ================================#
#  Unit Tests for the LSB class  #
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

    return scb.StateArray(epochs[0], origin, state=scb.StateDefinition()
                                                .position(sc, pos_0)
                                                .velocity(sc, vel_0),)


@pytest.fixture
def force_model(sc):
    return scb.ForceModelTranslation(
        primary_body=sc,)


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
            dataset_name="GS1 Range", ),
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
def test_initialization(propagator, covar_mat, measurements):
    """
    Verifies that object is constructed correctly.
    """
    pytest.skip('UPDATE TO USE GENERIC MEAS')
    settings = scb.FilterSettings(initial_covariance=covar_mat)
    lSB_it1 = scb.LSB(
        propagator=propagator,
        settings=settings,
        measurements=measurements,
        traj_name="orbiter_ref_it1.bsp",)

    assert lSB_it1.propagator == propagator
    assert lSB_it1.measurements == measurements
    assert lSB_it1.settings == settings
    assert lSB_it1.initial_covariance == settings.initial_covariance


def _run_burn_arc_covariance(filter_cls, estimation, k_thrust_sigma, out_dir):
    """Batch covariance analysis on a short finite-burn arc, with k_thrust
    either considered or estimated."""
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

    sc = scb.Spacecraft("batch_burn_sc", -60000, scb.ArrayWUnits(2300.0, kg),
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
            scb.EpochArray(t0, sys="TDB"), from_list=True),
        output=scb.OutputSettings(
            solution_output_path=str(out_dir), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        covariance_analysis=True,
    )
    traj_name = f"batch_burn_{filter_cls.__name__}_{estimation}.bsp"
    batch = filter_cls(propagator=propagator, settings=settings, measurements=measurements,
                       traj_name=traj_name, traj_dir=str(out_dir))
    batch.fit(max_iterations=1, verbose=False, traj_name=traj_name)
    return batch


@pytest.mark.parametrize("filter_cls", [scb.LSB, scb.SRIFB])
def test_consider_covariance_is_conditional_at_every_epoch(filter_cls, tmp_path):
    """
    The batch maps its solution at epoch to every measurement time. With a
    considered state the stored covariance must stay the one given that
    state, i.e. what estimating it with a negligible a-priori sigma gives,
    and the joint one must keep the considered state's a-priori.
    """
    considered = _run_burn_arc_covariance(filter_cls, "considered", 0.05,
                                          tmp_path / "considered")
    known = _run_burn_arc_covariance(filter_cls, "estimated", 1e-7, tmp_path / "known")

    assert len(considered.covariance_history) == len(known.covariance_history) > 2
    for P, J, P_known in zip(considered.covariance_history,
                             considered.covariance_consider_history,
                             known.covariance_history):
        # compared as correlations: LSB's normal equations lose digits on the
        # small cross terms
        sigma = np.sqrt(np.diag(P_known)[:8])
        np.testing.assert_allclose((P[:8, :8] - P_known[:8, :8]) / np.outer(sigma, sigma),
                                   0.0, atol=1e-5)
        np.testing.assert_allclose(J[8, 8], 0.05**2, rtol=1e-12)
        # the consider covariance only adds to the conditional one (LSB's
        # inverted normal matrix is symmetric only to round-off)
        J_xx = 0.5 * (J[:8, :8] + J[:8, :8].T)
        assert np.linalg.eigvalsh(J_xx - P[:8, :8]).min() > -1e-9 * np.abs(J).max()


def _run_burn_sequence(filter_cls, out_dir, pfogm_batches=0, stochastic_batches=True):
    """Batch covariance analysis over coast, finite burn (adding dRA1, dDEC1
    and a considered k_thrust1), coast. With ``pfogm_batches``, the burn also
    estimates a PFOGM acceleration on that many batches spanning it, as
    stochastic batches unless ``stochastic_batches`` is False."""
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

    sc = scb.Spacecraft("batch_seq_sc", -60000, scb.ArrayWUnits(2300.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    origin = scb.CelestialBody.from_constants("SUN")

    def prop(definition, t0, t1, burn=None):
        state = scb.StateArray(epoch=scb.EpochArray(t0, sys="TDB"), origin=origin,
                               state=definition)
        pfogm = dict(piecewise_first_order_gauss_markov=True,
                     pfogm_batch_length=scb.ArrayWUnits((t_m1_end - t_m1) / pfogm_batches, sec),
                     pfogm_n_batches=pfogm_batches,
                     pfogm_beta=scb.ArrayWUnits(np.full(3, 1 / 3600.0), sec**-1),
                     t0=t_m1) if burn is not None and pfogm_batches else {}
        force_model = scb.ForceModelTranslation(
            primary_body=sc, cannonball_SRP=True, finite_burn=burn is not None,
            maneuver=burn, **pfogm)
        return scb.Propagator(
            primary_body=sc, state_vector=state,
            tspan=scb.EpochArray(np.arange(t0, t1 + 10.0, 10.0), sys="TDB"),
            force_models=force_model)

    coast = (scb.StateDefinition()
             .position(sc, scb.ArrayWFrame(
                 np.array([-2.65643964e08, 1.88333350e08, 1.01979698e08]), km, J2000))
             .velocity(sc, scb.ArrayWFrame(
                 np.array([-9.07510541, -12.48432651, -4.46105273]), km / sec, J2000)))
    burn = scb.StateDefinition.empty_pv(sc, frame=J2000)
    if pfogm_batches:
        burn = burn.param("a_pfogm", sc,
                          scb.ArrayWFrame(np.zeros(3 * pfogm_batches), km / sec**2, J2000),
                          estimation="estimated", dynamics="dynamic")
    burn = (burn
            .param("dRA1", sc, scb.ArrayWFrame(0.4, rad, J2000),
                   estimation="estimated", dynamics="static")
            .param("dDEC1", sc, scb.ArrayWFrame(0.3, rad, J2000),
                   estimation="estimated", dynamics="static")
            .param("k_thrust1", sc, scb.ArrayWFrame(0.9, None, None),
                   estimation="considered", dynamics="static"))

    sequence = scb.MissionSequence("batch_sequence")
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
                **({"a_pfogm": scb.ArrayWUnits(np.full(3 * pfogm_batches, 1e-9), km / sec**2)}
                   if pfogm_batches else {}),
            }),
        output=scb.OutputSettings(
            solution_output_path=str(out_dir), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        covariance_analysis=True,
        stochastic_batches=stochastic_batches,
    )
    traj_name = f"batch_sequence_{filter_cls.__name__}.bsp"
    batch = filter_cls(propagator=sequence, settings=settings, measurements=measurements,
                       traj_name=traj_name, traj_dir=str(out_dir))
    batch.fit(max_iterations=1, verbose=False, traj_name=traj_name)
    return batch


@pytest.mark.parametrize("filter_cls", [scb.LSB, scb.SRIFB])
def test_repeat_compute_on_sequence(filter_cls, tmp_path):
    """
    A pass ends on the last leg with its state size, consider partition and
    node flag still set, and fit does not reset them after its last pass. A
    further _compute must start again from the first leg: with the leg map-back
    it reproduces the fit pass, and without it each leg keeps its own size.
    """
    batch = _run_burn_sequence(filter_cls, tmp_path)
    P_fit = [np.array(P, float) for P in batch.covariance_history]
    dx_fit = [np.array(dx, float) for dx in batch.state_deviation_history]

    batch._compute(printOutput=False)
    assert len(batch.covariance_history) == len(P_fit)
    for P, P_ref in zip(batch.covariance_history, P_fit):
        np.testing.assert_array_equal(P, P_ref)
    for dx, dx_ref in zip(batch.state_deviation_history, dx_fit):
        np.testing.assert_array_equal(dx, dx_ref)

    batch._compute(map_back_sequence=False, printOutput=False)
    times = batch.timeline_times
    in_burn = (times >= batch.events_epochs[0]) & (times < batch.events_epochs[1])
    assert in_burn.any() and not in_burn.all()
    # the burn leg adds dRA1, dDEC1 (estimated) and k_thrust1 (considered)
    for P, J, dx, burn in zip(batch.covariance_history, batch.covariance_consider_history,
                              batch.state_deviation_history, in_burn):
        assert np.shape(P) == ((9, 9) if burn else (6, 6))
        assert (J is not None) == burn
        assert np.isfinite(dx).all()


def test_pfogm_on_the_burn_leg_only(tmp_path):
    """
    A PFOGM declared on the burn leg alone enters with the burn and leaves after
    it; the burn data shrink every batch below its decayed a priori, and LSB and
    SRIFB agree on how much.
    """
    sigmas, decayed = [], []
    for filter_cls in (scb.LSB, scb.SRIFB):
        batch = _run_burn_sequence(filter_cls, tmp_path, pfogm_batches=3)
        times = batch.timeline_times
        in_burn = (times >= batch.events_epochs[0]) & (times < batch.events_epochs[1])
        last = np.nonzero(in_burn)[0][-1]
        P = _full_covariances(batch)[last]
        # position, velocity, a_pfogm (9), dRA1, dDEC1, k_thrust1
        assert P.shape == (18, 18)
        assert np.shape(batch.covariance_history[-1]) == (6, 6)
        sigmas.append(np.sqrt(np.diag(P)[6:15]))
        # Without data, batch k would have decayed from its 1e-9 km/s^2 a priori
        # for the time it has been active, at beta = 1/3600 1/s
        start, end = batch.events_epochs[0], batch.events_epochs[1]
        length = (end - start) / 3
        active = np.clip(times[last] - (start + length * np.arange(3)), 0.0, length)
        decayed.append(1e-9 * np.repeat(np.exp(-active / 3600.0), 3))

    for sigma, bound in zip(sigmas, decayed):
        assert np.all((sigma > 0.0) & (sigma < bound))
    np.testing.assert_allclose(sigmas[0], sigmas[1], rtol=1e-6)


# ------------------------------------------------------------------#
# region  Stochastic batches                                         #
# ------------------------------------------------------------------#
# With FilterSettings.stochastic_batches (the default) the batch filters
# take a PFOGM batch out of their state once its window has closed, its
# effect on the later data carried by Bierman's epoch state, and put the
# whole state back together where they solve: they give the solution of the
# filter carrying every batch, while their array and their per-epoch
# covariances hold only the states active at each epoch.

PFOGM_T0 = 662731200.0  # 2021 Jan 1 00:00:00 TDB
PFOGM_POS = np.array([7000.0, 0.0, 0.0])
PFOGM_VEL = np.array([0.0, 7.5, 0.1])


def _full_covariances(batch):
    """The covariance history over the full state: with stochastic batches a
    row holds only the states active at its epoch."""
    states, fills = batch.covariance_states, batch.covariance_fill
    return [np.asarray(P, dtype=float) if states is None
            else scb.FilterOD.expand_history_covariance(P, states[k], fills[k])
            for k, P in enumerate(batch.covariance_history)]


def _pfogm_arc(name, spice_id, position, velocity, a_pfogm, n_batches, length):
    """A single arc estimating a PFOGM acceleration on ``n_batches`` batches."""
    sc = scb.Spacecraft(name, spice_id, scb.ArrayWUnits(1000.0, kg),
                        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))
    definition = (scb.StateDefinition()
                  .position(sc, scb.ArrayWFrame(position, km, J2000))
                  .velocity(sc, scb.ArrayWFrame(velocity, km / sec, J2000))
                  .param("a_pfogm", sc, scb.ArrayWFrame(a_pfogm, km / sec**2, J2000),
                         estimation="estimated", dynamics="dynamic"))
    return sc, scb.Propagator(
        primary_body=sc,
        state_vector=scb.StateArray(epoch=scb.EpochArray(PFOGM_T0, sys="TDB"),
                                    origin=scb.CelestialBody.from_constants("Earth"),
                                    state=definition),
        tspan=scb.EpochArray(np.arange(PFOGM_T0, PFOGM_T0 + n_batches * length + 1.0, 60.0),
                             sys="TDB"),
        force_models=scb.ForceModelTranslation(
            primary_body=sc, piecewise_first_order_gauss_markov=True,
            pfogm_batch_length=scb.ArrayWUnits(length, sec), pfogm_n_batches=n_batches,
            pfogm_beta=scb.ArrayWUnits(np.full(3, 1 / 86400.0), sec**-1), t0=PFOGM_T0),
        display_progress=False)


@pytest.mark.parametrize("filter_cls, tol", [(scb.LSB, 1e-6), (scb.SRIFB, 1e-9)])
def test_stochastic_batches_match_every_batch_in_the_state(filter_cls, tol, tmp_path):
    """
    Six PFOGM batches of two hours: with the batches taken out of the state
    once their window has closed, the batch filters give the solution of the
    filter carrying every batch, at the epoch and at every epoch of the
    history, while the array and the per-epoch covariances hold the position,
    the velocity and one batch at most. The full covariance at the epoch,
    which SolutionOD maps where the rows fall short, is kept whole. LSB's
    normal equations leave it a few digits short of SRIFB.
    """
    n_batches, length = 6, 7200.0
    truth_sc, truth = _pfogm_arc("sb_truth", -64001, PFOGM_POS + [0.3, -0.2, 0.1],
                                 PFOGM_VEL + [2e-4, -1e-4, 3e-4],
                                 3e-9 * np.random.default_rng(1).standard_normal(3 * n_batches),
                                 n_batches, length)
    truth.propagate()
    scb.Trajectory(state_array=truth.propagated_state_array).write_to_spk(
        str(tmp_path / "sb_truth.bsp"))
    gs = scb.GroundStation("DSS-14")
    epochs = scb.EpochArray(np.arange(PFOGM_T0 + 60.0, PFOGM_T0 + n_batches * length, 300.0),
                            sys="TDB")
    models = {"R": (scb.RangeIdeal("R", gs, sigma=scb.ArrayWUnits(1e-3, km)), km),
              "RR": (scb.RangeRateIdeal("RR", gs, sigma=scb.ArrayWUnits(1e-6, km / sec)),
                     km / sec)}
    observed = {}
    for name, (model, units) in models.items():
        model.write_observed_measurements(target=truth_sc, epoch_array=epochs, noisy=False,
                                          file_name=name, folder_path_override=str(tmp_path))
        observed[name] = model.observed_measurements(
            file_name=str(tmp_path / f"{name}.json"), meas_name="meas_sim", units=units)

    fits = []
    for j, stochastic in enumerate((True, False)):
        _, prop = _pfogm_arc(f"sb_{j}", -64100 - j, PFOGM_POS, PFOGM_VEL,
                             np.zeros(3 * n_batches), n_batches, length)
        settings = scb.FilterSettings(
            initial_covariance=scb.CovarianceMatrix(
                [scb.ArrayWUnits(1.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3
                + [scb.ArrayWUnits(1e-8, km / sec**2)] * (3 * n_batches),
                scb.EpochArray(PFOGM_T0, sys="TDB"), from_list=True),
            output=scb.OutputSettings(
                solution_output_path=str(tmp_path / str(j)), solution_output_name="solution",
                save_reference_trajectory=False, save_estimated_trajectory=False),
            stochastic_batches=stochastic)
        measurements = scb.MeasurementSpec.from_dict([
            {"model": model, "observed_meas": observed[name], "dataset_name": name}
            for name, (model, _) in models.items()])
        batch = filter_cls(propagator=prop, settings=settings, measurements=measurements,
                           traj_name=f"sb_{j}.bsp", traj_dir=str(tmp_path / str(j)))
        batch.fit(max_iterations=1, verbose=False, traj_name=f"sb_{j}.bsp")
        fits.append(batch)
    stochastic, full = fits

    assert full.covariance_states is None
    assert max(states.size for states in stochastic.covariance_states) == 9
    for P_s, P, dx_s, dx in zip(_full_covariances(stochastic), full.covariance_history,
                                stochastic.state_deviation_history,
                                full.state_deviation_history):
        P = np.asarray(P, dtype=float)
        sigma = np.sqrt(np.diag(P))
        np.testing.assert_allclose(np.sqrt(np.diag(P_s)), sigma, rtol=tol, atol=0.0)
        assert np.max(np.abs(np.ravel(dx_s) - np.ravel(dx)) / sigma) < tol
    states = stochastic.covariance_states[-1]
    P = np.asarray(full.covariance_history[-1], dtype=float)
    sigma = np.sqrt(np.diag(P))[states]
    np.testing.assert_allclose(
        stochastic.covariance_history[-1] / np.outer(sigma, sigma),
        P[np.ix_(states, states)] / np.outer(sigma, sigma), rtol=0.0, atol=tol)
    # The full covariance at the epoch, correlations included
    P = np.asarray(full.covariance_epoch[0], dtype=float)
    sigma = np.sqrt(np.diag(P))
    P_s = np.asarray(stochastic.covariance_epoch[0], dtype=float)
    assert P_s.shape == P.shape
    np.testing.assert_allclose(np.sqrt(np.diag(P_s)), sigma, rtol=tol, atol=0.0)
    np.testing.assert_allclose(P_s / np.outer(sigma, sigma), P / np.outer(sigma, sigma),
                               rtol=0.0, atol=tol)


@pytest.mark.parametrize("filter_cls, tol", [(scb.LSB, 5e-5), (scb.SRIFB, 1e-6)])
def test_stochastic_batches_across_a_finite_burn(filter_cls, tol, tmp_path):
    """
    A PFOGM on the burn leg of the coast, finite burn and coast sequence,
    with a considered thrust scale: across both nodes the covariances, plain
    and with the considered state, are those of the filter carrying every
    batch, the batches closed before each epoch at their variance. The
    heliocentric arc with a 100 km a priori is ill-conditioned: SRIFB agrees
    with itself to a few 1e-7 here, and LSB's normal equations agree with
    SRIFB's to 1e-5 with or without the batches in the state.
    """
    stochastic = _run_burn_sequence(filter_cls, tmp_path / "stochastic", pfogm_batches=3)
    full = _run_burn_sequence(filter_cls, tmp_path / "full", pfogm_batches=3,
                              stochastic_batches=False)

    assert full.covariance_states is None
    assert max(states.size for states in stochastic.covariance_states) < 18
    for k, (P_s, P) in enumerate(zip(_full_covariances(stochastic), full.covariance_history)):
        P = np.asarray(P, dtype=float)
        sigma = np.sqrt(np.diag(P))
        np.testing.assert_allclose(np.sqrt(np.diag(P_s)), sigma, rtol=tol, atol=0.0)
        states = stochastic.covariance_states[k]
        J, J_full = stochastic.covariance_consider_history[k], full.covariance_consider_history[k]
        assert (J is None) == (J_full is None)
        if J is not None:
            J_full = np.asarray(J_full, dtype=float)[np.ix_(states, states)]
            s = np.sqrt(np.diag(J_full))
            np.testing.assert_allclose(np.asarray(J) / np.outer(s, s),
                                       J_full / np.outer(s, s), rtol=0.0, atol=tol)


@pytest.mark.parametrize("filter_cls, tol", [(scb.LSB, 5e-5), (scb.SRIFB, 1e-6)])
def test_stochastic_batches_mapped_across_the_nodes(filter_cls, tol, tmp_path):
    """
    The covariance with all the data mapped into each leg of the coast,
    finite burn and coast sequence, with and without the considered thrust
    scale: with stochastic batches each row is rebuilt from its leg's full
    covariance (covariance_epoch, one per leg) before it is mapped, so it
    crosses the nodes as the covariance of the filter carrying every batch,
    without a warning.
    """
    stochastic = _run_burn_sequence(filter_cls, tmp_path / "stochastic", pfogm_batches=3)
    full = _run_burn_sequence(filter_cls, tmp_path / "full", pfogm_batches=3,
                              stochastic_batches=False)

    assert len(stochastic.covariance_epoch) == len(stochastic.legs_epochs) == 3
    assert full.covariance_states is None
    # One epoch per leg, the burn's inside its second batch
    t_burn, t_coast = (float(stochastic.legs_epochs[1][0]),
                       float(stochastic.legs_epochs[1][-1]))
    epochs = scb.EpochArray(np.array([t_burn - 300.0, t_burn + 250.0, t_coast + 300.0]),
                            sys="TDB")
    for include_consider in (True, False):
        with warnings.catch_warnings():
            warnings.simplefilter("error", scb.SolutionOD.UncarriedStatesWarning)
            mapped = scb.SolutionOD(stochastic).propagate_covariance(
                epochs, use_smoothed=False, use_all_data=True,
                include_consider=include_consider)
        expected = scb.SolutionOD(full).propagate_covariance(
            epochs, use_smoothed=False, use_all_data=True, include_consider=include_consider)
        for P_s, P in zip(mapped, expected):
            P_s, P = np.asarray(P_s, dtype=float), np.asarray(P, dtype=float)
            assert P_s.shape == P.shape
            sigma = np.sqrt(np.diag(P))
            np.testing.assert_allclose(np.sqrt(np.diag(P_s)), sigma, rtol=tol, atol=0.0)
            np.testing.assert_allclose(P_s / np.outer(sigma, sigma),
                                       P / np.outer(sigma, sigma), rtol=0.0, atol=tol)


# endregion                                                          #
# ------------------------------------------------------------------#
