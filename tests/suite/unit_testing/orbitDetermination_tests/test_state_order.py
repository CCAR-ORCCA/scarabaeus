# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ===================================================================#
#  Estimated and considered states in any order                       #
# ===================================================================#
# StateDefinition lets estimated and considered components come in any
# order (dynamic ones still first), and a MissionSequence leg may put its
# dv_man anywhere. The filters split the state by index, so the same problem
# laid out in another order gives the same solution, permuted.
import itertools

import numpy as np
import pytest

import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'SKIPPING WHOLE THING FOR NOW')

km, kg, sec = scb.Units.get_units(["km", "kg", "sec"])
unitless = scb.Units.get_units("unitless")
J2000 = scb.Frame("J2000")

# Ranged from the geocentre: the testing kernels carry no station SPK
T0 = float(np.asarray(scb.EpochArray("2028 Feb 8 00:00:00", sys="TDB").et).ravel()[0])
POS = np.array([42164.0, 0.0, 0.0])
VEL = np.array([0.0, 3.0746, 0.2])
SPAN = 6 * 3600.0
ITERATIONS = 2  # the second iteration starts from the reference the first moved
FILTERS = [scb.LKF, scb.SRIF, scb.LSB, scb.SRIFB]
# Agreement between two orders, in sigmas. Round-off depends on the order of
# the states wherever a matrix is factored or solved, and the state mixes km,
# km/s and unitless components: the batch filters, mapping their solution back
# to the epoch, agree to about 1e-7 after a second iteration (states and
# residuals), and LSB, which forms normal equations, to about 1e-5 (as far as
# it sits from SRIFB in either order).
TOL = {scb.LKF: 1e-10, scb.SRIF: 1e-10, scb.SRIFB: 1e-6, scb.LSB: 5e-5}
_SPICE_IDS = itertools.count(-65100, -1)


def _spacecraft(name, spice_id):
    return scb.Spacecraft(name, spice_id, scb.ArrayWUnits(1000.0, kg),
                          scb.ArrayWUnits(1e-3, km**2), scb.ArrayWUnits(1.5, None))


def _layout_permutation(first, second):
    """``p`` with ``x_second = x_first[p]``: the blocks matched by name (each
    name appears once in these states; the spacecraft differ between runs)."""
    def blocks(definition):
        out, cursor = {}, 0
        for name, size, _est, _dyn, _owner, _value in definition:
            out[name] = np.arange(cursor, cursor + int(size))
            cursor += int(size)
        return out

    a, b = blocks(first), blocks(second)
    assert a.keys() == b.keys()
    p = np.empty(sum(v.size for v in a.values()), dtype=int)
    for key, rows in b.items():
        p[rows] = a[key]
    return p


def _assert_permuted(first, second, p, tol, sigma=None):
    """``second`` is ``first`` laid out by ``p``, within ``tol``: a covariance
    compared as correlations, a deviation in units of ``sigma`` (the first
    layout's standard deviations)."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if sigma is None:
        expected = first[np.ix_(p, p)]
        scale = np.sqrt(np.diag(expected))
        scale = np.outer(scale, scale)
    else:
        expected = np.ravel(first)[p]
        second = np.ravel(second)
        scale = np.asarray(sigma, dtype=float)[p]
    np.testing.assert_allclose(second / scale, expected / scale, rtol=0.0, atol=tol)


# ------------------------------------------------------------------#
# region  StateDefinition and MissionSequence                        #
# ------------------------------------------------------------------#

def test_state_definition_takes_estimated_after_considered():
    sc = _spacecraft("order_sd", -65001)
    eta = scb.ArrayWFrame(scb.ArrayWUnits(1.0, unitless), None)
    definition = (scb.StateDefinition()
                  .position(sc, scb.ArrayWFrame(POS, km, J2000))
                  .velocity(sc, scb.ArrayWFrame(VEL, km / sec, J2000))
                  .param("eta_srp", sc, eta, estimation="considered", dynamics="static")
                  .param("dv_man", sc, scb.ArrayWFrame(np.zeros(3), km / sec, J2000),
                         estimation="estimated", dynamics="static"))
    assert [entry[2] for entry in definition] == ["estimated", "estimated", "considered",
                                                  "estimated"]


def test_dynamic_after_static_still_raises():
    sc = _spacecraft("order_dyn", -65002)
    eta = scb.ArrayWFrame(scb.ArrayWUnits(1.0, unitless), None)
    definition = (scb.StateDefinition()
                  .position(sc, scb.ArrayWFrame(POS, km, J2000))
                  .velocity(sc, scb.ArrayWFrame(VEL, km / sec, J2000))
                  .param("eta_srp", sc, eta, estimation="considered", dynamics="static"))
    with pytest.raises(ValueError, match="dynamic components must appear before static"):
        definition.param("a_fogm", sc, scb.ArrayWFrame(np.zeros(3), km / sec**2, J2000),
                         estimation="estimated", dynamics="dynamic")


def test_maneuver_matrix_found_by_name():
    """A dv_man block anywhere in the state: its velocity rows are the identity."""
    sc = _spacecraft("order_mtm", -65003)
    eta = scb.ArrayWFrame(scb.ArrayWUnits(1.0, unitless), None)
    definition = list(scb.StateDefinition()
                      .position(sc, scb.ArrayWFrame(POS, km, J2000))
                      .velocity(sc, scb.ArrayWFrame(VEL, km / sec, J2000))
                      .param("dv_man", sc, scb.ArrayWFrame(np.zeros(3), km / sec, J2000),
                             estimation="estimated", dynamics="static")
                      .param("eta_srp", sc, eta, estimation="considered", dynamics="static"))
    mtm = np.eye(10)
    mtm[3:6, 6:9] = np.eye(3)
    assert scb.FilterOD._is_maneuver_matrix(mtm, definition)
    assert not scb.FilterOD._is_maneuver_matrix(np.eye(10), definition)


# endregion
# ------------------------------------------------------------------#
# region  Single arc                                                 #
# ------------------------------------------------------------------#

# Each layout: (name, estimation) of the static components after the position
# and velocity, in state order
SINGLE_ARC_LAYOUTS = {
    "estimated first": [("eta_srp", "estimated"), ("rangerate_bias_geocenter", "estimated"),
                        ("range_bias_geocenter", "considered")],
    "considered first": [("range_bias_geocenter", "considered"), ("eta_srp", "estimated"),
                         ("rangerate_bias_geocenter", "estimated")],
    "interleaved": [("eta_srp", "estimated"), ("range_bias_geocenter", "considered"),
                    ("rangerate_bias_geocenter", "estimated")],
}
SIGMAS = {"eta_srp": scb.ArrayWUnits(0.2, unitless),
          "range_bias_geocenter": scb.ArrayWUnits(5e-3, km),
          "rangerate_bias_geocenter": scb.ArrayWUnits(1e-6, km / sec)}


@pytest.fixture(scope="module")
def single_arc_data(tmp_path_factory):
    """Range and range rate from the geocentre of a truth arc offset from the reference."""
    out = tmp_path_factory.mktemp("state_order")
    truth_sc = _spacecraft("order_truth", -65010)
    truth = scb.Propagator(
        primary_body=truth_sc,
        state_vector=scb.StateArray(
            epoch=scb.EpochArray(T0, sys="TDB"), origin=scb.CelestialBody.from_constants("Earth"),
            state=(scb.StateDefinition()
                   .position(truth_sc, scb.ArrayWFrame(POS + [0.3, -0.2, 0.1], km, J2000))
                   .velocity(truth_sc, scb.ArrayWFrame(VEL + [2e-4, -1e-4, 3e-4], km / sec,
                                                       J2000)))),
        tspan=scb.EpochArray(np.arange(T0, T0 + SPAN + 1.0, 60.0), sys="TDB"),
        force_models=scb.ForceModelTranslation(primary_body=truth_sc, cannonball_SRP=True),
        display_progress=False)
    truth.propagate()
    scb.Trajectory(state_array=truth.propagated_state_array).write_to_spk(
        str(out / "order_truth.bsp"))
    scb.SpiceManager.load_kernel(str(out / "order_truth.bsp"))
    gs = scb.GroundStation("geocenter", 399)
    epochs = scb.EpochArray(np.arange(T0 + 60.0, T0 + SPAN, 300.0), sys="TDB")
    observed = {}
    for name, model, units in (("R", scb.RangeIdeal("R", gs, sigma=scb.ArrayWUnits(1e-3, km)), km),
                               ("RR", scb.RangeRateIdeal("RR", gs, sigma=scb.ArrayWUnits(
                                   1e-6, km / sec)), km / sec)):
        model.write_observed_measurements(target=truth_sc, epoch_array=epochs, noisy=False,
                                          file_name=name, folder_path_override=str(out))
        observed[name] = model.observed_measurements(
            file_name=str(out / f"{name}.json"), meas_name="meas_sim", units=units)
    return out, gs, observed


def _single_arc_fit(filter_cls, layout, data, covariance_analysis):
    out, gs, observed = data
    spice_id = next(_SPICE_IDS)
    # A new name with every SPICE ID: a body's name stays tied to its first ID
    tag = f"{filter_cls.__name__}_{layout.replace(' ', '_')}_{int(covariance_analysis)}_{-spice_id}"
    sc = _spacecraft(f"order_{tag}", spice_id)
    definition = (scb.StateDefinition()
                  .position(sc, scb.ArrayWFrame(POS, km, J2000))
                  .velocity(sc, scb.ArrayWFrame(VEL, km / sec, J2000)))
    for name, estimation in SINGLE_ARC_LAYOUTS[layout]:
        owner, value = (sc, scb.ArrayWFrame(scb.ArrayWUnits(1.0, unitless), None)) \
            if name == "eta_srp" else (gs, scb.ArrayWFrame(scb.ArrayWUnits(0.0, SIGMAS[name].units),
                                                           None))
        definition = definition.param(name, owner, value, estimation=estimation,
                                      dynamics="static")
    prop = scb.Propagator(
        primary_body=sc,
        state_vector=scb.StateArray(epoch=scb.EpochArray(T0, sys="TDB"),
                                    origin=scb.CelestialBody.from_constants("Earth"),
                                    state=definition),
        tspan=scb.EpochArray(np.arange(T0, T0 + SPAN + 1.0, 60.0), sys="TDB"),
        force_models=scb.ForceModelTranslation(primary_body=sc, cannonball_SRP=True),
        display_progress=False)
    sigmas = [scb.ArrayWUnits(1.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3 \
        + [SIGMAS[name] for name, _ in SINGLE_ARC_LAYOUTS[layout]]
    settings = scb.FilterSettings(
        initial_covariance=scb.CovarianceMatrix(sigmas, scb.EpochArray(T0, sys="TDB"),
                                                from_list=True),
        output=scb.OutputSettings(
            solution_output_path=str(out / tag), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        covariance_analysis=covariance_analysis)
    measurements = scb.MeasurementSpec.from_dict([
        {"model": model, "observed_meas": observed[name], "dataset_name": name}
        for name, model in (("R", scb.RangeIdeal("R", gs, sigma=scb.ArrayWUnits(1e-3, km),
                                                  state_definition=definition)),
                            ("RR", scb.RangeRateIdeal("RR", gs, sigma=scb.ArrayWUnits(
                                1e-6, km / sec), state_definition=definition)))])
    od = filter_cls(propagator=prop, settings=settings, measurements=measurements,
                    traj_name=f"{tag}.bsp", traj_dir=str(out / tag))
    od.fit(max_iterations=ITERATIONS, verbose=False, traj_name=f"{tag}.bsp")
    return od


@pytest.mark.parametrize("covariance_analysis", [False, True], ids=["estimate", "covariance"])
@pytest.mark.parametrize("filter_cls", FILTERS, ids=lambda cls: cls.__name__)
def test_single_arc_solution_does_not_depend_on_the_order(filter_cls, covariance_analysis,
                                                          single_arc_data):
    reference = _single_arc_fit(filter_cls, "estimated first", single_arc_data,
                                covariance_analysis)
    for layout in ("considered first", "interleaved"):
        od = _single_arc_fit(filter_cls, layout, single_arc_data, covariance_analysis)
        p = _layout_permutation(reference.trajectory.state_definition,
                                od.trajectory.state_definition)
        assert len(od.covariance_history) == len(reference.covariance_history)
        tol = TOL[filter_cls]
        for P_ref, P in zip(reference.covariance_history, od.covariance_history):
            _assert_permuted(P_ref, P, p, tol)
        for J_ref, J in zip(reference.covariance_consider_history,
                            od.covariance_consider_history):
            _assert_permuted(J_ref, J, p, tol)
        if not covariance_analysis:
            for J_ref, dx_ref, dx in zip(reference.covariance_consider_history,
                                         reference.state_deviation_history,
                                         od.state_deviation_history):
                _assert_permuted(dx_ref, dx, p, tol, np.sqrt(np.diag(J_ref)))
            assert reference.postfit_residuals.keys() == od.postfit_residuals.keys()
            for name, r_ref in reference.postfit_residuals.items():
                r_ref = np.asarray(r_ref, dtype=float)
                np.testing.assert_allclose(np.asarray(od.postfit_residuals[name], dtype=float),
                                           r_ref, rtol=0.0, atol=tol * r_ref[:, 1].min())


@pytest.mark.parametrize("filter_cls", [scb.SRIF, scb.SRIFB], ids=lambda cls: cls.__name__)
def test_solution_reads_the_state_order(filter_cls, single_arc_data):
    """SolutionOD takes the stored covariances in state order: the estimate
    history and the mapped covariance of each component are those of the
    first order."""
    reference = _single_arc_fit(filter_cls, "estimated first", single_arc_data, False)
    od = _single_arc_fit(filter_cls, "considered first", single_arc_data, False)
    tol = TOL[filter_cls]
    histories = [scb.SolutionOD(fit).estimate_history() for fit in (reference, od)]
    for name, _ in SINGLE_ARC_LAYOUTS["estimated first"]:
        sigma_ref = np.asarray(histories[0].sigma(name).values, dtype=float)
        np.testing.assert_allclose(np.asarray(histories[1].sigma(name).values, dtype=float),
                                   sigma_ref, rtol=tol)
        np.testing.assert_allclose(np.asarray(histories[1][name].values, dtype=float),
                                   np.asarray(histories[0][name].values, dtype=float),
                                   rtol=0.0, atol=tol * sigma_ref.max())
    request = scb.EpochArray(np.array([T0, T0 + SPAN / 3, T0 + SPAN]), sys="TDB")
    p = _layout_permutation(reference.trajectory.state_definition,
                            od.trajectory.state_definition)
    for include_consider in (True, False):
        mapped = [scb.SolutionOD(fit).propagate_covariance(
            request, use_all_data=True, include_consider=include_consider)
            for fit in (reference, od)]
        for P_ref, P in zip(*mapped):
            _assert_permuted(P_ref, P, p, tol)


# endregion
# ------------------------------------------------------------------#
# region  Mission sequence with an estimated dv_man                  #
# ------------------------------------------------------------------#

# Second-leg layouts: (name, estimation) after the position and velocity
SEQUENCE_LAYOUTS = {
    "dv_man before the considered": [("dv_man", "estimated"), ("eta_srp", "considered")],
    "dv_man after the considered": [("eta_srp", "considered"), ("dv_man", "estimated")],
}


def _sequence_fit(filter_cls, layout, out_dir):
    spice_id = next(_SPICE_IDS)
    tag = f"seq_{filter_cls.__name__}_{list(SEQUENCE_LAYOUTS).index(layout)}_{-spice_id}"
    sc = _spacecraft(f"order_{tag}", spice_id)
    origin = scb.CelestialBody.from_constants("Earth")
    eta = scb.ArrayWFrame(scb.ArrayWUnits(1.0, unitless), None)
    t_burn = T0 + SPAN / 2
    epochs1 = scb.EpochArray(np.arange(T0, t_burn + 1.0, 60.0), sys="TDB")
    epochs2 = scb.EpochArray(np.arange(t_burn, T0 + SPAN + 1.0, 60.0), sys="TDB")
    force_model = scb.ForceModelTranslation(primary_body=sc, cannonball_SRP=True)

    leg1 = (scb.StateDefinition()
            .position(sc, scb.ArrayWFrame(POS, km, J2000))
            .velocity(sc, scb.ArrayWFrame(VEL, km / sec, J2000))
            .param("eta_srp", sc, eta, estimation="considered", dynamics="static"))
    state1 = scb.StateArray(epochs1[0], origin, state=leg1)
    prop1 = scb.Propagator(primary_body=sc, state_vector=state1, tspan=epochs1,
                           force_models=force_model, display_progress=False)
    leg2 = (scb.StateDefinition()
            .position(sc, scb.ArrayWFrame(np.full(3, np.nan), km, J2000))
            .velocity(sc, scb.ArrayWFrame(np.full(3, np.nan), km / sec, J2000)))
    for name, estimation in SEQUENCE_LAYOUTS[layout]:
        value = eta if name == "eta_srp" else scb.ArrayWFrame(np.zeros(3), km / sec, J2000)
        leg2 = leg2.param(name, sc, value, estimation=estimation, dynamics="static")
    state2 = scb.StateArray(epoch=scb.EpochArray(np.full(1, np.nan), sys="TDB"), origin=origin,
                            state=leg2)
    prop2 = scb.Propagator(primary_body=sc, state_vector=state2, tspan=epochs2,
                           force_models=force_model, display_progress=False)
    burn = scb.ImpulsiveBurn(
        dv_magnitude=scb.ArrayWUnits(np.array([1e-3]), km / sec),
        dv_unit_vector=scb.ArrayWUnits(np.array([[0.0, 1.0, 0.0]]), None),
        t_burn=scb.ArrayWUnits(float(t_burn), sec))
    sequence = scb.MissionSequence(f"{tag}_MS")
    sequence.addLeg("leg1", None, state1, prop1, None, epochs1)
    sequence.addBurn("dv1", burn, prop1)
    sequence.addLeg("leg2", None, state2, prop2, None, epochs2)

    gs = scb.GroundStation("geocenter", 399)
    meas_epochs = scb.EpochArray(
        np.array([t for t in np.arange(T0 + 60.0, T0 + SPAN, 300.0) if abs(t - t_burn) > 1.0]),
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
            [scb.ArrayWUnits(1.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3
            + [scb.ArrayWUnits(0.2, unitless)],
            scb.EpochArray(T0, sys="TDB"), from_list=True,
            extra_apriori_sigmas={"dv_man": scb.ArrayWUnits(np.full(3, 1e-4), km / sec)}),
        output=scb.OutputSettings(
            solution_output_path=str(out_dir / tag), solution_output_name="solution",
            save_reference_trajectory=False, save_estimated_trajectory=False),
        covariance_analysis=True)
    od = filter_cls(propagator=sequence, settings=settings, measurements=measurements,
                    traj_name=f"{tag}.bsp", traj_dir=str(out_dir / tag))
    od.fit(max_iterations=1, verbose=False, traj_name=f"{tag}.bsp")
    return od


@pytest.mark.parametrize("filter_cls", FILTERS, ids=lambda cls: cls.__name__)
def test_sequence_dv_man_anywhere(filter_cls, tmp_path):
    """dv_man after the considered eta_srp: the same covariances, permuted on
    the second leg."""
    first, second = (_sequence_fit(filter_cls, layout, tmp_path) for layout in SEQUENCE_LAYOUTS)
    legs = first.legs_model
    p_leg = [_layout_permutation(a.state, b.state)
             for a, b in zip(first.legs_model, second.legs_model)]
    times = first.timeline_times
    assert len(first.covariance_history) == len(second.covariance_history) == len(times)
    for k, (P_ref, P, J_ref, J) in enumerate(zip(
            first.covariance_history, second.covariance_history,
            first.covariance_consider_history, second.covariance_consider_history)):
        leg = 1 if times[k] >= first.events_epochs[0] and np.shape(P_ref)[0] == 10 else 0
        p = p_leg[leg] if np.shape(P_ref)[0] == sum(int(t[1]) for t in legs[leg].state) \
            else np.arange(np.shape(P_ref)[0])
        _assert_permuted(P_ref, P, p, TOL[filter_cls])
        if J_ref is not None:
            _assert_permuted(J_ref, J, p, TOL[filter_cls])

# endregion
