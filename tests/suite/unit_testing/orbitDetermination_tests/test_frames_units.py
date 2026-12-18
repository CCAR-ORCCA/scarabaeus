# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==========================================================#
#  Unit Tests for the frames, units and time systems of OD  #
# ==========================================================#
"""
The filters take an a priori state in any frames and units, as the
propagators do: they integrate it in the propagator's base frame and the model
units, and give results back in the frames and units it was given in. The
same problem entered in another frame and other units must give the same
solution.
"""
import numpy as np
import pytest
import spiceypy as spice

import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'SKIPPING WHOLE THING FOR NOW')

m, km, kg, sec = scb.Units.get_units(["m", "km", "kg", "sec"])
J2000, ECLIP = scb.Frame("J2000"), scb.Frame("ECLIPJ2000")

T0 = 923000647.3506516
EPOCHS = np.linspace(T0, T0 + 1200.0, 21)
MU_EARTH = 398600.435436  # km^3/s^2, de440
R_TRUE = np.array([7000.0, 100.0, -50.0])
V_TRUE = np.array([0.01, np.sqrt(MU_EARTH / 7000.0), 1.0])
# A priori error, km and km/s, in J2000
DX0 = np.array([2.0, -1.0, 0.5, 1e-3, -2e-3, 5e-4])
SIGMA_R, SIGMA_V = 10.0, 1e-2  # km, km/s


# --------------------#
# region    Fixtures #
# --------------------#
def _spacecraft(name, spice_id):
    return scb.Spacecraft(name, spice_id, scb.ArrayWUnits(2000.0, kg),
                          scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None))


@pytest.fixture(scope="module")
def observations(tmp_path_factory):
    """Range and range rate from the geocentre (the testing kernels carry no
    station SPK) to a LEO truth, written once for the module."""
    out = tmp_path_factory.mktemp("frames_units")
    epochs = scb.EpochArray(EPOCHS, sys="TDB")
    earth = scb.CelestialBody.from_constants("Earth")
    truth = _spacecraft("fu_truth", -71000)
    state = scb.StateArray(epochs[0], earth, state=scb.StateDefinition()
                           .position(truth, scb.ArrayWFrame(R_TRUE, km, J2000))
                           .velocity(truth, scb.ArrayWFrame(V_TRUE, km / sec, J2000)))
    propagator = scb.Propagator(primary_body=truth, state_vector=state, tspan=epochs,
                                force_models=scb.ForceModelTranslation(primary_body=truth),
                                display_progress=False)
    propagator.propagate()
    bsp = str(out / "fu_truth.bsp")
    scb.Trajectory(state_array=propagator.propagated_state_array).write_to_spk(bsp)
    spice.furnsh(bsp)

    station = scb.GroundStation("geocenter", 399)
    files = []
    for cls, sigma, units, tag in ((scb.RangeIdeal, 1e-3, km, "R"),
                                   (scb.RangeRateIdeal, 1e-6, km / sec, "RR")):
        model = cls(tag, station, sigma=scb.ArrayWUnits(sigma, units))
        model.write_observed_measurements(
            target=truth, epoch_array=epochs[1:], frame=J2000, noisy=False,
            file_name=f"fu_{tag}", folder_path_override=str(out))
        files.append((cls, sigma, units, tag, str(out / f"fu_{tag}.json")))
    yield files
    spice.unload(bsp)


def _measurements(observations):
    station = scb.GroundStation("geocenter", 399)
    specs = []
    for cls, sigma, units, tag, path in observations:
        model = cls(tag, station, sigma=scb.ArrayWUnits(sigma, units))
        observed = model.observed_measurements(file_name=path, meas_name="meas_sim", units=units)
        specs.append(scb.MeasurementSpec(model=model, observed_meas=observed, dataset_name=tag))
    return scb.MeasurementSpec.many(*specs)


def _filter(filter_class, observations, out_dir, frame, length, spice_id,
            dx0=DX0, initial_deviation=None):
    """Filter on the a priori state, given in ``frame`` with lengths in
    ``length``, integrated in ``frame`` too: the truth plus ``dx0`` (km,
    km/s, J2000), plus ``initial_deviation`` in the settings."""
    epochs = scb.EpochArray(EPOCHS, sys="TDB")
    sc = _spacecraft(f"fu_ref_{-spice_id}", spice_id)
    x0 = np.asarray(spice.sxform("J2000", frame.name, T0)) @ (np.r_[R_TRUE, V_TRUE] + dx0)
    scale = scb.ArrayWUnits.values_in(scb.ArrayWUnits(1.0, km), length)
    scale = float(np.ravel(scale)[0])
    state = scb.StateArray(epochs[0], scb.CelestialBody.from_constants("Earth"),
                           state=scb.StateDefinition()
                           .position(sc, scb.ArrayWFrame(x0[:3] * scale, length, frame))
                           .velocity(sc, scb.ArrayWFrame(x0[3:] * scale, length / sec, frame)))
    propagator = scb.Propagator(primary_body=sc, state_vector=state, tspan=epochs,
                                base_frame=frame,
                                force_models=scb.ForceModelTranslation(primary_body=sc),
                                display_progress=False)
    sigmas = ([scb.ArrayWUnits(SIGMA_R * scale, length)] * 3
              + [scb.ArrayWUnits(SIGMA_V * scale, length / sec)] * 3)
    settings = scb.FilterSettings(
        initial_covariance=scb.CovarianceMatrix(sigmas, epochs[0], from_list=True, frame=frame),
        initial_deviation=initial_deviation,
        output=scb.OutputSettings(save_reference_trajectory=False,
                                  save_estimated_trajectory=False))
    return filter_class(propagator=propagator, measurements=_measurements(observations),
                        settings=settings, traj_name=f"fu_ref_{-spice_id}.bsp",
                        traj_dir=str(out_dir), verbose=False)


def _in_j2000_km(state, covariance):
    """Position and velocity of a single-body state, and their covariance, in
    J2000 and km, km/s."""
    values, frames, factors = [], [], []
    for name, size, _, _, _, value in state.state:
        units = km if name == "position" else km / sec
        factor = float(np.ravel(scb.ArrayWUnits.values_in(
            scb.ArrayWUnits(1.0, value.quantity.units), units))[0])
        values.append(np.ravel(value.quantity.values) * factor)
        frames.append(value.frame.name)
        factors += [factor] * int(size)
    assert frames[0] == frames[1]
    t = float(np.ravel(state.epoch.et)[0])
    T = np.asarray(spice.sxform(frames[0], "J2000", t))
    S = np.diag(factors)
    return T @ np.concatenate(values), T @ S @ covariance @ S @ T.T


# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
@pytest.mark.parametrize("filter_class, spice_id", [
    (scb.LKF, -71010), (scb.SRIF, -71020), (scb.LSB, -71030), (scb.SRIFB, -71040)])
def test_solution_independent_of_frame_and_units(tmp_path, observations, filter_class, spice_id):
    """
    The a priori state in ECLIPJ2000 and metres, integrated in ECLIPJ2000,
    gives the solution of the one in J2000 and km, integrated in J2000: the
    partials, taken in J2000 by the measurement models, are paired with
    deviations and STMs in the base frame. The results come back in the
    frames and units of the state as given, and so does the propagator's
    state.
    """
    reference = _filter(filter_class, observations, tmp_path, J2000, km, spice_id)
    variant = _filter(filter_class, observations, tmp_path, ECLIP, m, spice_id - 1)
    query = scb.EpochArray(np.array([EPOCHS[0], EPOCHS[-1]]), sys="TDB")
    pairs = []
    for od in (reference, variant):
        solution, _, converged = od.fit(max_iterations=3, verbose=False)
        assert converged
        pairs.append(solution.propagate_state_covariance(
            query, use_smoothed=False, use_all_data=True, original_frames=True))

    for (state_ref, P_ref), (state, P) in zip(*pairs):
        for name, _, _, _, _, value in state.state:
            assert value.frame.name == "ECLIPJ2000"
            assert value.quantity.units == (m if name == "position" else m / sec)
        x_ref, P_ref = _in_j2000_km(state_ref, P_ref)
        x, P = _in_j2000_km(state, P)
        sigma = np.sqrt(np.diag(P_ref))
        # The posterior is ill conditioned (range and range rate from one
        # point over 20 minutes): inverting the normal equations, the LSB
        # leaves ~1e-7 between the two, as it does against the SRIFB in one
        # frame; the other filters agree to ~1e-11. A frame mismatch between
        # partials and STMs, the error this guards against, gives differences
        # of the order of the sigmas.
        assert np.max(np.abs(x - x_ref) / sigma) < 1e-5
        np.testing.assert_allclose(P / np.outer(sigma, sigma),
                                   P_ref / np.outer(sigma, sigma), rtol=0.0, atol=1e-5)

    for name, _, _, _, _, value in variant.propagator.state_vector.state:
        assert value.frame.name == "ECLIPJ2000"
        assert value.quantity.units == (m if name == "position" else m / sec)


def test_results_in_the_time_system_asked_for(tmp_path, observations):
    """Epochs asked for in TAI come back in TAI, the same instants."""
    od = _filter(scb.LSB, observations, tmp_path, ECLIP, m, -71050)
    solution, _, _ = od.fit(max_iterations=2, verbose=False)
    query = scb.EpochArray(np.array([EPOCHS[0], EPOCHS[-1]]), sys="TDB").to(sys="TAI")
    pairs = solution.propagate_state_covariance(
        query, use_smoothed=False, use_all_data=True, original_frames=True)
    states = solution.propagate_state(
        query, use_smoothed=False, use_all_data=True, original_frames=True)
    for k, ((state, _), alone) in enumerate(zip(pairs, states)):
        for got in (state, alone):
            assert got.epoch.system == "TAI"
            assert float(np.ravel(got.epoch.et)[0]) == pytest.approx(
                float(np.ravel(query[k].et)[0]), abs=1e-6)


def test_reinitialize_keeps_the_frames_and_units_given(tmp_path, observations):
    """Moving the reference by a deviation, in the base frame and model units
    as every deviation of the filters, leaves the state in the frames and
    units it was given in, moved by that deviation."""
    od = _filter(scb.LKF, observations, tmp_path, ECLIP, m, -71060)
    before = np.asarray(od.propagator.full_state_vector.values0.values, float).copy()
    dx = np.array([1.0, -0.5, 0.25, 1e-4, 0.0, -1e-4])  # km, km/s

    od._reinitialize(state_deviation=dx, traj_name="fu_ref_71060.bsp", verbose=False)

    after = np.asarray(od.propagator.full_state_vector.values0.values, float)
    np.testing.assert_allclose(after - before, dx, rtol=0.0, atol=1e-9)
    for name, _, _, _, _, value in od.propagator.state_vector.state:
        assert value.frame.name == "ECLIPJ2000"
        assert value.quantity.units == (m if name == "position" else m / sec)


@pytest.mark.parametrize("filter_class, spice_id", [(scb.LSB, -71070), (scb.SRIF, -71080)])
def test_range_bias_in_any_length_units(tmp_path, observations, filter_class, spice_id):
    """
    A range bias in metres is added to the range in km, and its partial is
    the km in one metre: the fit is that of the bias in km, read in metres.
    """
    solutions = {}
    for length, offset in ((km, 0), (m, 1)):
        scale = float(np.ravel(scb.ArrayWUnits.values_in(scb.ArrayWUnits(1.0, km), length))[0])
        od = _filter(filter_class, observations, tmp_path, J2000, km, spice_id - offset)
        station = next(spec["model"] for spec in od.measurements
                       if spec["model"].name == "R").instrument
        # The same filter on the state with a range bias, a priori 2 m off
        state = od.propagator.state_vector
        definition = scb.StateDefinition.from_components(list(state.state)).param(
            "range_bias_geo", station,
            scb.ArrayWFrame(np.array([2e-3 * scale]), length, None), dynamics="static")
        sigmas = ([scb.ArrayWUnits(SIGMA_R, km)] * 3 + [scb.ArrayWUnits(SIGMA_V, km / sec)] * 3
                  + [scb.ArrayWUnits(1e-2 * scale, length)])
        settings = scb.FilterSettings(
            initial_covariance=scb.CovarianceMatrix(sigmas, state.epoch, from_list=True),
            output=scb.OutputSettings(save_reference_trajectory=False,
                                      save_estimated_trajectory=False))
        propagator = scb.Propagator(
            primary_body=od.propagator.primary_body,
            state_vector=scb.StateArray(state.epoch, state.origin, state=definition),
            tspan=scb.EpochArray(EPOCHS, sys="TDB"),
            force_models=scb.ForceModelTranslation(primary_body=od.propagator.primary_body),
            display_progress=False)
        od = filter_class(propagator=propagator, measurements=_measurements(observations),
                          settings=settings, traj_name=f"fu_bias_{-spice_id + offset}.bsp",
                          traj_dir=str(tmp_path), verbose=False)
        # d(range [km]) / d(bias [length])
        ranges = next(ds for ds in od.measurement_data.datasets if ds.set_name == "R")
        column = np.vstack([np.ravel(p) for p in ranges.data["partials"]])[:, 6]
        np.testing.assert_allclose(column, 1.0 / scale, rtol=1e-12)

        solution, _, converged = od.fit(max_iterations=3, verbose=False)
        assert converged
        query = scb.EpochArray(np.array([EPOCHS[0]]), sys="TDB")
        (state, P), = solution.propagate_state_covariance(
            query, use_smoothed=False, use_all_data=True, original_frames=True)
        bias = next(v for name, *_, v in state.state if name == "range_bias_geo")
        assert bias.quantity.units == length
        solutions[length.name] = (float(np.ravel(bias.quantity.values)[0]) / scale,
                                  float(np.sqrt(P[6, 6])) / scale)

    (b_km, s_km), (b_m, s_m) = solutions["km"], solutions["m"]
    assert b_m == pytest.approx(b_km, abs=1e-6 * s_km)
    assert s_m == pytest.approx(s_km, rel=1e-8)


@pytest.mark.parametrize("filter_class, spice_id", [(scb.LSB, -71090), (scb.LKF, -71100)])
def test_initial_deviation_in_any_frame_and_units(tmp_path, observations, filter_class, spice_id):
    """
    The a priori deviation of the settings is the mean of the prior: a
    reference at the truth plus DX0/2 with an a priori deviation of DX0/2,
    given in ECLIPJ2000 and metres, gives the estimate of a reference at
    the truth plus DX0 with none.
    """
    half = 0.5 * DX0
    T = np.asarray(spice.sxform("J2000", "ECLIPJ2000", T0))
    given = 1e3 * (T @ half)
    deviation = [scb.ArrayWFrame(given[:3], m, ECLIP), scb.ArrayWFrame(given[3:], m / sec, ECLIP)]
    with_deviation = _filter(filter_class, observations, tmp_path, J2000, km, spice_id,
                             dx0=half, initial_deviation=deviation)
    np.testing.assert_allclose(with_deviation.initial_deviation.ravel(), half,
                               rtol=0.0, atol=1e-12)
    reference = _filter(filter_class, observations, tmp_path, J2000, km, spice_id - 1)

    query = scb.EpochArray(np.array([EPOCHS[0], EPOCHS[-1]]), sys="TDB")
    estimates = []
    for od in (with_deviation, reference):
        solution, _, converged = od.fit(max_iterations=4, verbose=False)
        assert converged
        estimates.append(solution.propagate_state_covariance(
            query, use_smoothed=False, use_all_data=True))
    for (state, P), (state_ref, P_ref) in zip(*estimates):
        sigma = np.sqrt(np.diag(P_ref))
        x, x_ref = (np.concatenate([np.ravel(v.quantity.values) for *_, v in st.state])
                    for st in (state, state_ref))
        assert np.max(np.abs(x - x_ref) / sigma) < 1e-4
        np.testing.assert_allclose(P / np.outer(sigma, sigma), P_ref / np.outer(sigma, sigma),
                                   rtol=0.0, atol=1e-5)


# endregion Tests #
# --------------#
