# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ===========================================================================#
#  System tests for SolutionOD.propagate_state against a known truth:       #
#  an estimated dynamics parameter (Earth GM) on a single arc, and a        #
#  two-leg mission sequence with an estimated maneuver                      #
# ===========================================================================#
import numpy as np
import pytest

import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'NEEDS KERNEL UPDATES')

kg, km, sec = scb.Units.get_units(["kg", "km", "sec"])
J2000 = scb.Frame("J2000")

DT = 60.0  # s, measurement and output step
PAD = 1800.0  # s, truth extends this far past each end of the measured arc
X0 = np.array([7000.0, 0.0, 0.0, 0.0, 7.546, 0.0])  # km, km/s, about Earth


# --------------------#
# region    Helpers  #
# --------------------#


def spacecraft(name, spice_id):
    return scb.Spacecraft(
        name, spice_id, scb.ArrayWUnits(1000.0, kg),
        scb.ArrayWUnits(1e-8, km**2), scb.ArrayWUnits(1.2, None),
    )


def pv_state(sc, x):
    return (
        scb.StateDefinition()
        .position(sc, scb.ArrayWFrame(np.asarray(x[:3], float), km, J2000))
        .velocity(sc, scb.ArrayWFrame(np.asarray(x[3:], float), km / sec, J2000))
    )


def epochs(t_start, t_end):
    return scb.EpochArray(np.arange(t_start, t_end + DT / 2, DT), sys="TDB")


def two_body(sc):
    return scb.ForceModelTranslation(primary_body=sc)


def backed_up(sc, earth, t0):
    """The truth state at t0 - PAD, so the truth covers the time before the arc."""
    prop = scb.Propagator(
        primary_body=sc,
        state_vector=scb.StateArray(epoch=epochs(t0, t0)[0], origin=earth, state=pv_state(sc, X0)),
        tspan=scb.EpochArray(np.array([t0, t0 - PAD]), sys="TDB"),
        force_models=two_body(sc), backward=True, propagate_STM=False, display_progress=False,
    )
    prop.propagate()
    return np.asarray(prop.state.quantity.values, float)[0, :6]


def measurements(models, target, meas_epochs, folder, seed=20261023):
    """
    Noisy range and range rate on the truth, for each (model, units). The
    noise is drawn from NumPy's global generator, seeded here so the runs are
    repeatable; its state is restored afterwards.
    """
    specs = []
    saved = np.random.get_state()
    np.random.seed(seed)
    try:
        specs = _write_measurements(models, target, meas_epochs, folder)
    finally:
        np.random.set_state(saved)
    return scb.MeasurementSpec.from_dict(specs)


def _write_measurements(models, target, meas_epochs, folder):
    specs = []
    for model, units in models:
        name = model.name.replace(" ", "_")
        model.write_observed_measurements(
            target=target, epoch_array=meas_epochs, noisy=True,
            file_name=name, folder_path_override=str(folder),
        )
        obs = model.observed_measurements(
            file_name=str(folder / f"{name}.json"), meas_name="meas_sim", units=units
        )
        specs.append({"model": model, "observed_meas": obs, "dataset_name": name})
    return specs


def radiometric(stations, sequence=None, tag=""):
    kw = {} if sequence is None else {"sequence_definition": sequence}
    models = []
    for gs in stations:
        models.append((scb.RangeIdeal(f"{tag} {gs.name} range", gs, sigma=scb.ArrayWUnits(1e-3, km), **kw), km))
        models.append((
            scb.RangeRateIdeal(f"{tag} {gs.name} range rate", gs, sigma=scb.ArrayWUnits(1e-6, km / sec), **kw),
            km / sec,
        ))
    return models


def components(state):
    """{name: values} of a StateArray, first entry of each name."""
    out = {}
    for name, _, _, _, _, value in state.state:
        out.setdefault(name, np.asarray(value.quantity.values, float).ravel())
    return out


def truth_position(sc, ets):
    return scb.SpiceManager.get_states(str(sc.spice_id), np.atleast_1d(ets), "J2000", "EARTH").values[:, :3]


def position_errors(solution, sc_true, ets):
    states = solution.propagate_state(scb.EpochArray(np.asarray(ets, float), sys="TDB"))
    est = np.array([components(s)["position"] for s in states])
    return np.linalg.norm(est - truth_position(sc_true, ets), axis=1)


# endregion Helpers #


# ------------------------------------------#
# region  Single arc, estimated Earth GM   #
# ------------------------------------------#

ARC = 2 * 3600.0
DGM = 20.0  # km^3/s^2, a priori GM error


@pytest.fixture(scope="module")
def gm_case(tmp_path_factory):
    """
    A LEO arc fit for one iteration from a priori state and GM errors, so the
    whole correction, the GM's included, is in the deviation.
    """
    folder = tmp_path_factory.mktemp("propagate_state_gm")
    earth = scb.CelestialBody.from_constants("EARTH")
    gm_true = float(earth.grav_param.values)
    t0 = scb.SpiceManager.jd2et(2461809.72995654 + 1 / 3)
    sc_true, sc_ref = spacecraft("PsGmTrue", -1731), spacecraft("PsGmRef", -1732)

    truth = scb.Propagator(
        primary_body=sc_true,
        state_vector=scb.StateArray(
            epoch=epochs(t0 - PAD, t0 - PAD)[0], origin=earth,
            state=pv_state(sc_true, backed_up(sc_true, earth, t0)),
        ),
        tspan=epochs(t0 - PAD, t0 + ARC + PAD),
        force_models=two_body(sc_true), propagate_STM=False, display_progress=False,
    )
    truth.propagate()
    scb.Trajectory(state_array=truth.propagated_state_array).write_to_spk(str(folder / "truth.bsp"))

    meas_epochs = epochs(t0, t0 + ARC)
    x_apriori = X0 + np.array([0.3, -0.2, 0.1, 1e-4, -1e-4, 5e-5])
    state = pv_state(sc_ref, x_apriori).param(
        "gm", earth,
        scb.ArrayWFrame(scb.ArrayWUnits(np.array([gm_true + DGM]), km**3 / sec**2), None),
        estimation="estimated", dynamics="static",
    )
    prop = scb.Propagator(
        primary_body=sc_ref,
        state_vector=scb.StateArray(epoch=meas_epochs[0], origin=earth, state=state),
        tspan=meas_epochs, force_models=two_body(sc_ref), display_progress=False,
    )
    covariance = scb.CovarianceMatrix(
        [scb.ArrayWUnits(1.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3
        + [scb.ArrayWUnits(100.0, km**3 / sec**2)],
        meas_epochs[0], from_list=True,
    )
    stations = [scb.GroundStation("DSS-14"), scb.GroundStation("DSS-43")]
    srifb = scb.SRIFB(
        propagator=prop,
        settings=scb.FilterSettings(initial_covariance=covariance),
        measurements=measurements(radiometric(stations, tag="ps gm"), sc_true, meas_epochs, folder),
        traj_name="ps_gm_ref.bsp", traj_dir=str(folder),
    )
    solution, _, _ = srifb.fit(max_iterations=1, verbose=False)
    return solution, sc_true, gm_true


def test_estimated_gm_reaches_the_post_fit_state(gm_case):
    """Each returned state carries the estimated GM (nominal plus deviation), not the a priori."""
    solution, _, gm_true = gm_case
    t_hist = np.asarray(solution.timestamps, float)
    ets = np.array([t_hist[0] - PAD, t_hist[len(t_hist) // 2], t_hist[-1] + PAD])
    gms = [components(s)["gm"][0] for s in solution.propagate_state(scb.EpochArray(ets, sys="TDB"))]
    np.testing.assert_allclose(gms, solution.state_est[-1, 6], rtol=0, atol=1e-9)
    assert abs(gms[0] - gm_true) < 0.05 * DGM


def test_post_fit_state_matches_truth_inside_and_outside_the_arc(gm_case):
    """
    Inside the arc the GM deviation enters through the STM's parameter
    columns; outside it, through the re-propagation. Either way the estimate
    stays near the truth, though the nominal used a GM 20 km^3/s^2 off.
    """
    solution, sc_true, _ = gm_case
    t_hist = np.asarray(solution.timestamps, float)
    ets = np.array([
        t_hist[0] - PAD, t_hist[0] - DT, t_hist[0], t_hist[len(t_hist) // 2],
        t_hist[-1], t_hist[-1] + DT, t_hist[-1] + PAD,
    ])
    assert position_errors(solution, sc_true, ets).max() < 2e-3  # km


def test_out_of_arc_propagation_needs_the_gm_deviation(gm_case, monkeypatch):
    """The same mapping without the GM deviation misses: the check above is sensitive to it."""
    solution, sc_true, _ = gm_case
    t_end = float(np.asarray(solution.timestamps, float)[-1])
    for name in ("deviation_est", "deviation_smooth"):
        rows = getattr(solution, name)
        if rows is not None:
            rows = np.array(rows, dtype=float, copy=True)
            rows[:, 6] = 0.0
            monkeypatch.setattr(solution, name, rows)
    (state,) = solution.propagate_state(scb.EpochArray(np.array([t_end + PAD]), sys="TDB"))
    r = components(state)["position"]
    assert np.linalg.norm(r - truth_position(sc_true, t_end + PAD)[0]) > 0.1  # km


def test_state_est_is_propagate_state_at_the_last_epoch(gm_case):
    """One builder: state_est's last row is propagate_state at the last epoch, flattened."""
    solution, _, _ = gm_case
    t_end = float(np.asarray(solution.timestamps, float)[-1])
    state = solution.propagate_state(scb.EpochArray(np.array([t_end]), sys="TDB"))[0]
    np.testing.assert_allclose(
        np.asarray(state.values0.values, float).ravel(), solution.state_est[-1], rtol=1e-12, atol=1e-9
    )


def test_post_fit_trajectory_is_propagate_state_on_the_reference_epochs(gm_case):
    """trajectory() samples propagate_state on the reference grid, and keeps GM once."""
    solution, sc_true, _ = gm_case
    traj = solution.trajectory()
    assert isinstance(traj, scb.Trajectory)
    ref_ets = np.asarray(solution.filter.trajectory.epoch.et, float)
    ep, pos, _ = traj.get_states()
    np.testing.assert_allclose(ep.et, ref_ets, rtol=0, atol=1e-6)
    mid = len(ref_ets) // 2
    np.testing.assert_allclose(
        pos.quantity.values[mid],
        components(solution.propagate_state(scb.EpochArray(ref_ets[mid:mid + 1], sys="TDB"))[0])["position"],
        rtol=0, atol=1e-9,
    )
    assert np.linalg.norm(pos.quantity.values - truth_position(sc_true, ref_ets), axis=1).max() < 2e-3
    params = traj.parameter_history()
    assert params.is_static("gm")
    assert float(params["gm"].values) == pytest.approx(solution.state_est[-1, 6], abs=1e-9)


def test_post_fit_trajectory_on_given_epochs_reaches_past_the_arc(gm_case):
    solution, sc_true, _ = gm_case
    t_hist = np.asarray(solution.timestamps, float)
    ets = np.linspace(t_hist[0] - PAD, t_hist[-1] + PAD, 25)
    ep, pos, _ = solution.trajectory(scb.EpochArray(ets, sys="TDB")).get_states()
    np.testing.assert_allclose(ep.et, ets, rtol=0, atol=1e-6)
    assert np.linalg.norm(pos.quantity.values - truth_position(sc_true, ets), axis=1).max() < 2e-3


def test_in_memory_trajectory_answers_at_its_own_samples_only(gm_case):
    solution, _, _ = gm_case
    t_hist = np.asarray(solution.timestamps, float)
    ets = np.linspace(t_hist[0] - PAD, t_hist[-1] + PAD, 25)
    traj = solution.trajectory(scb.EpochArray(ets, sys="TDB"))
    _, pos_all, vel_all = traj.get_states(frame="ECLIPJ2000", origin="SUN")
    pick = ets[[20, 3, 3, 11]]
    ep, pos, vel = traj.get_states(scb.EpochArray(pick, sys="TDB"), frame="ECLIPJ2000", origin="SUN")
    np.testing.assert_allclose(ep.et, pick, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(pos.quantity.values, pos_all.quantity.values[[20, 3, 3, 11]])
    np.testing.assert_array_equal(vel.quantity.values, vel_all.quantity.values[[20, 3, 3, 11]])
    with pytest.raises(ValueError, match="1 of 2 epochs are not samples"):
        traj.get_states(scb.EpochArray(np.array([ets[0], ets[0] + 1.0]), sys="TDB"))
    # get_state follows the same rule, rather than reading the reference
    # trajectory's kernel for the same body from the SPICE pool
    state = traj.get_state(scb.EpochArray(ets[[11]], sys="TDB")[0], "SUN", "ECLIPJ2000")
    np.testing.assert_array_equal(state["position"].values, pos_all.quantity.values[11])
    with pytest.raises(ValueError, match="1 of 1 epochs are not samples"):
        traj.get_state(scb.EpochArray(np.array([ets[11] + 1.0]), sys="TDB")[0])


def test_estimate_history_rows_are_the_filter_rows(gm_case):
    """One row per deviation row; values are state_est, sigmas the covariance diagonal."""
    solution, _, _ = gm_case
    hist = solution.estimate_history()
    assert len(hist.epochs) == len(solution.deviation_est)
    assert hist.parameters() == [("gm", hist.owner("gm"))]
    np.testing.assert_allclose(hist["position"].quantity.values, solution.state_est[:, :3], rtol=0, atol=1e-9)
    np.testing.assert_allclose(hist["gm"].values[:, 0], solution.state_est[:, 6], rtol=0, atol=1e-9)
    P_last = np.asarray(solution.covariance_est[-1], float)
    np.testing.assert_allclose(hist.sigma("gm").values[-1, 0], np.sqrt(P_last[6, 6]), rtol=1e-12)
    np.testing.assert_allclose(hist.sigma("velocity").values[-1], np.sqrt(np.diag(P_last)[3:6]), rtol=1e-12)
    # a batch maps its one estimate: every row agrees on the static GM
    assert np.ptp(hist["gm"].values) < 1e-9
    assert hist["gm", "EARTH"] is hist["gm"]


def test_estimate_history_selects_rows_by_epoch(gm_case):
    solution, _, _ = gm_case
    hist = solution.estimate_history()
    t = np.asarray(solution.timestamps, float)
    sub = hist.select(hist.rows(scb.EpochArray(t[[0, 5, -1]], sys="TDB")))
    np.testing.assert_allclose(sub["gm"].values[:, 0], solution.state_est[[0, 5, -1], 6], atol=1e-9)
    with pytest.raises(ValueError, match="match no estimate"):
        hist.rows(t[:1] + 30.0)


def test_parameter_plots_on_a_single_arc(gm_case):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    solution, sc_true, _ = gm_case
    post_fit = solution.trajectory()
    (fig,) = scb.Plotting.plot_parameters_errors(solution, post_fit, solution.timestamps, 3)
    # a batch's rows all hold the post-fit GM
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), 0.0, atol=1e-9)
    assert "gm (Earth)" in fig._suptitle.get_text()
    with pytest.warns(UserWarning, match="truth has no value of gm"):
        figs = scb.Plotting.plot_parameters_errors(
            solution, scb.Trajectory(body=sc_true, ref_frame=J2000, origin="EARTH"), None, 3
        )
    assert figs == []
    plt.close("all")


def test_state_errors_from_updates_and_post_fit(gm_case):
    """Both sources against the truth, each with its own sigmas."""
    solution, sc_true, _ = gm_case
    truth = scb.Trajectory(body=sc_true, ref_frame=J2000, origin="EARTH")
    ets, err, sig = scb.Plotting.state_errors(solution, truth)
    assert len(ets) == len(solution.deviation_est)
    assert np.linalg.norm(err[:, :3], axis=1).max() < 2e-3
    hist = solution.estimate_history()
    np.testing.assert_allclose(sig[:, :3], hist.sigma("position").values, rtol=1e-12)

    t_hist = np.asarray(solution.timestamps, float)
    out = scb.EpochArray(np.array([t_hist[0] - PAD, t_hist[-1] + PAD]), sys="TDB")
    ets, err, sig = scb.Plotting.state_errors(solution, truth, out, source="post_fit")
    assert np.linalg.norm(err[:, :3], axis=1).max() < 2e-3
    P = solution.propagate_covariance(out)
    np.testing.assert_allclose(sig[:, 3:], [np.sqrt(np.diag(np.asarray(p))[3:6]) for p in P], rtol=1e-12)
    with pytest.raises(ValueError, match="source"):
        scb.Plotting.state_errors(solution, truth, source="other")


@pytest.mark.parametrize("source", ["updates", "post_fit"])
def test_state_errors_in_earth_rtn(gm_case, source):
    """A rotation: norms and covariance traces are kept, components move."""
    solution, sc_true, _ = gm_case
    truth = scb.Trajectory(body=sc_true, ref_frame=J2000, origin="EARTH")
    ets, err, sig = scb.Plotting.state_errors(solution, truth, source=source)
    ets_r, err_r, sig_r = scb.Plotting.state_errors(solution, truth, source=source, rtn_about="EARTH")
    np.testing.assert_array_equal(ets, ets_r)
    for cols in (slice(0, 3), slice(3, 6)):
        np.testing.assert_allclose(
            np.linalg.norm(err_r[:, cols], axis=1), np.linalg.norm(err[:, cols], axis=1), rtol=1e-10
        )
        np.testing.assert_allclose(
            np.sum(sig_r[:, cols] ** 2, axis=1), np.sum(sig[:, cols] ** 2, axis=1), rtol=1e-8
        )
    assert not np.allclose(err_r[:, :3], err[:, :3])
    # R is along the truth's position from the Earth
    _, p, v = truth.get_states(scb.EpochArray(ets[:1], sys="TDB"), frame=J2000, origin="EARTH")
    r_hat = p.quantity.values[0] / np.linalg.norm(p.quantity.values[0])
    assert np.isclose(err_r[0, 0], err[0, :3] @ r_hat, rtol=1e-10)


def test_estimate_history_covariance_matches_its_sigmas(gm_case):
    solution, _, _ = gm_case
    hist = solution.estimate_history()
    pp = hist.covariance("position")
    np.testing.assert_allclose(
        np.sqrt(np.diagonal(pp, axis1=1, axis2=2)), hist.sigma("position").values, rtol=1e-12
    )
    pv = hist.covariance("position", "velocity")
    np.testing.assert_allclose(pv, np.transpose(hist.covariance("velocity", "position"), (0, 2, 1)))
    assert hist.select([0, 3]).covariance("gm").shape == (2, 1, 1)


def test_plot_state_errors_layers_on_given_axes(gm_case):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    solution, sc_true, _ = gm_case
    truth = scb.Trajectory(body=sc_true, ref_frame=J2000, origin="EARTH")
    fig, axs = plt.subplots(2, 3)
    assert scb.Plotting.plot_state_errors(solution, truth, None, 3, axs=axs) is fig
    t_hist = np.asarray(solution.timestamps, float)
    span = scb.EpochArray(np.linspace(t_hist[0] - PAD, t_hist[-1] + PAD, 30), sys="TDB")
    scb.Plotting.plot_state_errors_norm(solution, truth, span, 1, source="post_fit", axs=axs)
    assert len(axs[0, 0].lines) == 2 and len(plt.get_fignums()) == 1
    plt.close("all")
    fig = scb.Plotting.plot_state_errors(solution, truth, None, 3, rtn_about="EARTH")
    assert fig.axes[0].get_ylabel() == r"$\varepsilon_R$ [km]"
    plt.close("all")


def test_prefit_and_postfit_residual_plots(gm_case):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    solution, sc_true, _ = gm_case
    spec = solution.filter.measurements
    spec.compute(target=sc_true)
    names = list(scb.Plotting._spec_datasets(spec))
    assert names == [l.dataset_name for l in spec.leaves]
    # The same names key the solution's postfits, so units come from the spec
    assert set(names) == {n for n in solution.postfits if len(solution.postfits[n])}

    # Mark one computed point as edited (the observations stay untouched)
    ds = scb.Plotting._spec_datasets(spec)[names[0]]
    flags = np.asarray(ds.data["outlier_flag"]).copy()
    flags[2] = 1
    ds.data["outlier_flag"] = flags
    fig = scb.Plotting.plot_prefit_residuals_spec(spec, n_sigma=2)
    axs = fig.axes
    assert len(axs) == len(names)
    # Kept points and the edited cross on the first axes; kept points only after
    assert len(axs[0].lines) == 2 and len(axs[1].lines) == 1
    assert "km" in axs[0].get_ylabel() and len(axs[0].collections) == 2
    plt.close("all")

    t0 = float(np.min(solution.postfit_epochs[names[0]]))
    fig, axs = plt.subplots(len(names), 1, squeeze=False)
    scb.Plotting.plot_prefit_residuals_spec(spec, show_edited=False, t_ref=t0, axs=axs)
    assert scb.Plotting.plot_postfit_residuals(
        solution, n_sigma=1, spec=spec, t_ref=t0, axs=axs
    ) is fig
    # Prefit then postfit points on each axes
    n_post = len(solution.postfits[names[0]])
    assert len(axs[0, 0].lines) == 2
    assert axs[0, 0].lines[1].get_xdata().size == n_post
    # The fit ran before the edit, so it kept the point the prefits now hide
    assert axs[0, 0].lines[0].get_xdata().size == n_post - 1
    plt.close("all")

    with pytest.raises(KeyError, match="No postfit residuals"):
        scb.Plotting.plot_postfit_residuals(solution, datasets="nope")


def test_residual_plots_by_type_with_histograms(gm_case, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    solution, sc_true, _ = gm_case
    spec = solution.filter.measurements
    spec.compute(target=sc_true)
    types = {d.measurement_type for d in spec.computed_datasets().values()}
    fig = scb.Plotting.plot_postfit_residuals(solution, spec=spec, by_type=True, histogram=True)
    axs = np.asarray(fig.axes).reshape(len(types), 2)
    # Both stations' range on one axes, one colour each, and a histogram beside it
    assert len(axs[0, 0].lines) == 2
    assert axs[0, 0].lines[0].get_color() != axs[0, 0].lines[1].get_color()
    assert len(axs[0, 1].patches) == 40 and len(axs[0, 1].lines) == 1
    assert axs[0, 1].get_ylim() == axs[0, 0].get_ylim()
    n_row = sum(len(solution.postfits[n]) for n in spec.computed_datasets()
                if scb.MeasurementRegistry.describe(spec.computed_datasets()[n].measurement_type)
                == axs[0, 0].get_title())
    assert n_row == sum(l.get_xdata().size for l in axs[0, 0].lines)
    plt.close("all")

    fig = scb.Plotting.plot_prefit_residuals_spec(spec, by_type=True, histogram=True)
    assert len(fig.axes) == 2 * len(types)
    plt.close("all")

    # Stacked: one histogram per station, coloured as its points
    fig = scb.Plotting.plot_postfit_residuals(solution, spec=spec, by_type=True, histogram="stacked")
    axs = np.asarray(fig.axes).reshape(len(types), 2)
    colors = [l.get_color() for l in axs[0, 0].lines]
    bars = axs[0, 1].containers
    assert len(bars) == 2
    assert [matplotlib.colors.to_hex(b[0].get_facecolor()) for b in bars] == [
        matplotlib.colors.to_hex(c) for c in colors
    ]
    plt.close("all")
    with pytest.raises(ValueError, match="histogram must be"):
        scb.Plotting.plot_postfit_residuals(solution, histogram="stack")

    # The solution says what its datasets measure, so the spec is not needed
    assert solution.dataset_types == {n: d.measurement_type for n, d in spec.computed_datasets().items()}
    fig = scb.Plotting.plot_postfit_residuals(solution, by_type=True)
    assert len(fig.axes) == len(types)
    assert "[" in fig.axes[0].get_ylabel()
    plt.close("all")

    # ... and a saved solution still does
    path = tmp_path / "solution.pkl"
    solution.serialize(path)
    restored = scb.SolutionOD.deserialize(path)
    assert restored.dataset_types == solution.dataset_types
    assert restored.dataset_units == solution.dataset_units


# endregion Single arc, estimated Earth GM #


# -----------------------------------------------#
# region  Two-leg sequence, estimated maneuver  #
# -----------------------------------------------#

LEG = 3600.0
DV = np.array([0.0, 5e-3, 2e-3])  # km/s


def two_leg_sequence(sc, earth, t_start, x_start, len1, len2, ddv=np.zeros(3)):
    """Leg 1, an impulsive burn, leg 2 carrying the burn as the estimated dv_man."""
    leg1 = scb.StateArray(epoch=epochs(t_start, t_start)[0], origin=earth, state=pv_state(sc, x_start))
    dv = scb.ArrayWFrame(DV + ddv, km / sec, J2000)
    leg2 = scb.StateArray(
        epoch=scb.EpochArray(np.zeros(1), sys="TDB"), origin=earth,
        state=scb.StateDefinition.empty_pv(sc, frame=J2000).param(
            "dv_man", sc, dv, estimation="estimated", dynamics="static"
        ),
    )
    span = epochs(t_start, t_start + len1)
    p1 = scb.Propagator(primary_body=sc, state_vector=leg1, tspan=span, force_models=two_body(sc), display_progress=False)
    p2 = scb.Propagator(primary_body=sc, state_vector=leg2, tspan=span, force_models=two_body(sc), display_progress=False)
    sequence = scb.MissionSequence(f"ps_{sc.name}")
    sequence.addLeg("leg 1", scb.ArrayWUnits(len1, sec), leg1, p1, scb.ArrayWUnits(DT, sec))
    sequence.addBurn("burn", scb.ImpulsiveBurn(delta_v=dv), p1)
    sequence.addLeg("leg 2", scb.ArrayWUnits(len2, sec), leg2, p2, scb.ArrayWUnits(DT, sec))
    return sequence


@pytest.fixture(scope="module")
def sequence_truth(tmp_path_factory):
    """The two-leg truth, PAD past both ends of the measured arc, written to an SPK."""
    folder = tmp_path_factory.mktemp("propagate_state_sequence")
    earth = scb.CelestialBody.from_constants("EARTH")
    t0 = scb.SpiceManager.jd2et(2461809.72995654 + 1 / 3)
    sc_true = spacecraft("PsSeqTrue", -1733)
    truth = two_leg_sequence(
        sc_true, earth, t0 - PAD, backed_up(sc_true, earth, t0), LEG + PAD, LEG + PAD
    ).propagate(verbose=False)
    trajectory = scb.Trajectory(leg_array=truth)
    trajectory.write_to_spk(str(folder / "truth.bsp"))
    return trajectory, sc_true, t0, folder


@pytest.fixture(scope="module")
def sequence_case(sequence_truth):
    """A batch fit of a two-leg sequence."""
    _, sc_true, t0, folder = sequence_truth
    earth = scb.CelestialBody.from_constants("EARTH")
    sc_ref = spacecraft("PsSeqRef", -1734)

    reference = two_leg_sequence(
        sc_ref, earth, t0, X0 + np.array([0.5, -0.3, 0.2, 1e-4, 1e-4, -1e-4]), LEG, LEG,
        ddv=np.array([-4e-4, 3e-4, -2e-4]),
    )
    covariance = scb.CovarianceMatrix(
        [scb.ArrayWUnits(3.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3,
        epochs(t0, t0)[0], from_list=True,
        extra_apriori_sigmas={"dv_man": scb.ArrayWUnits(np.array([1e-2] * 3), km / sec)},
    )
    srifb = scb.SRIFB(
        propagator=reference,
        settings=scb.FilterSettings(initial_covariance=covariance),
        measurements=measurements(
            radiometric([scb.GroundStation("DSS-14")], reference, tag="ps seq"),
            sc_true, epochs(t0, t0 + 2 * LEG), folder,
        ),
        traj_name="ps_seq_ref.bsp", traj_dir=str(folder),
    )
    solution, _, _ = srifb.fit(max_iterations=3, convergence_threshold=1e-8, verbose=False)
    return solution, sc_true, t0


def test_sequence_post_fit_state_matches_truth(sequence_case):
    """Both legs, the burn node and PAD past both ends of the arc."""
    solution, sc_true, t0 = sequence_case
    ets = np.array([
        t0 - PAD, t0 - DT, t0, t0 + LEG / 2, t0 + LEG - DT, t0 + LEG + DT,
        t0 + 1.5 * LEG, t0 + 2 * LEG, t0 + 2 * LEG + DT, t0 + 2 * LEG + PAD,
    ])
    assert position_errors(solution, sc_true, ets).max() < 1e-2  # km


@pytest.mark.parametrize("end", ["start", "end"])
def test_sequence_post_fit_state_is_continuous_at_the_arc_ends(sequence_case, end):
    solution, _, t0 = sequence_case
    t_in = t0 if end == "start" else t0 + 2 * LEG
    t_out = t_in - 1.0 if end == "start" else t_in + 1.0
    x_in, x_out = (
        np.concatenate([components(s)["position"], components(s)["velocity"]])
        for s in solution.propagate_state(scb.EpochArray(np.array([t_in, t_out]), sys="TDB"))
    )
    assert np.linalg.norm(x_out[:3] - x_in[:3]) < 1.01 * np.linalg.norm(x_in[3:]) + 1e-3
    assert np.linalg.norm(x_out[3:] - x_in[3:]) < 1e-2


def test_sequence_states_follow_their_leg_layout(sequence_case):
    """Leg 1 states have no maneuver; leg 2 and later ones carry the estimated dv_man."""
    solution, _, t0 = sequence_case
    before, leg1, leg2, after = solution.propagate_state(
        scb.EpochArray(np.array([t0 - PAD, t0 + LEG / 2, t0 + 1.5 * LEG, t0 + 2 * LEG + PAD]), sys="TDB")
    )
    assert "dv_man" not in components(before) and "dv_man" not in components(leg1)
    dv_est = solution.state_est[-1, 6:9]
    for state in (leg2, after):
        np.testing.assert_allclose(components(state)["dv_man"], dv_est, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dv_est, DV, atol=1e-5)  # 1 cm/s


def test_sequence_out_of_arc_leaves_the_leg_propagators_unchanged(sequence_case):
    solution, _, t0 = sequence_case
    props = solution.filter.propagator.mission_sequence.props
    before = [
        (np.asarray(p.full_state_vector.values0.values, float).copy(), p._backward) for p in props
    ]
    solution.propagate_state(scb.EpochArray(np.array([t0 - PAD, t0 + 2 * LEG + PAD]), sys="TDB"))
    for p, (values, backward) in zip(props, before):
        np.testing.assert_array_equal(np.asarray(p.full_state_vector.values0.values, float), values)
        assert p._backward == backward


def test_sequence_post_fit_trajectory_has_one_leg_per_leg(sequence_case):
    """Leg 1 carries no maneuver, leg 2 the estimated dv_man once; both near the truth."""
    solution, sc_true, t0 = sequence_case
    traj = solution.trajectory()
    assert len(traj._legs) == 2
    assert "dv_man" not in traj.parameter_history(0)
    dv = traj.parameter_history(1)["dv_man"]
    assert traj.parameter_history(1).is_static("dv_man")
    np.testing.assert_allclose(dv.quantity.values, solution.state_est[-1, 6:9], rtol=0, atol=1e-12)
    ep, pos, _ = traj.get_states()
    assert np.linalg.norm(pos.quantity.values - truth_position(sc_true, ep.et), axis=1).max() < 1e-2


def test_sequence_post_fit_trajectory_keeps_both_sides_of_the_burn(sequence_case, sequence_truth):
    """At the node, leg 1 ends with the state before the burn and leg 2 starts with the one after."""
    solution, _, t0 = sequence_case
    truth = sequence_truth[0]
    node = scb.EpochArray(np.array([t0 + LEG]), sys="TDB")
    traj = solution.trajectory()
    v_before = traj._legs[0]["vel_awf"].quantity.convert_to(km / sec).values[-1]
    v_after = traj._legs[1]["vel_awf"].quantity.convert_to(km / sec).values[0]
    for v, leg in ((v_before, 0), (v_after, 1)):
        _, _, v_true = truth.get_states(node, idx_leg=leg)
        assert np.linalg.norm(v - v_true.quantity.values[0]) < 1e-5  # 1 cm/s
    np.testing.assert_allclose(v_after - v_before, solution.state_est[-1, 6:9], atol=1e-5)


def test_sequence_estimate_history_has_the_maneuver_on_its_leg_only(sequence_case):
    solution, _, t0 = sequence_case
    hist = solution.estimate_history()
    assert len(hist.epochs) == len(solution.deviation_est)
    dv, sig = hist["dv_man"].quantity.values, hist.sigma("dv_man").values
    leg1 = hist.legs == 0
    assert leg1.any() and (~leg1).any()
    assert np.all(np.isnan(dv[leg1])) and np.all(np.isfinite(dv[~leg1]))
    assert np.all(np.isfinite(sig[~leg1])) and np.all(sig[~leg1] > 0)
    np.testing.assert_allclose(dv[-1], solution.state_est[-1, 6:9], rtol=0, atol=1e-12)
    assert np.all(np.isfinite(hist["position"].quantity.values))


def test_sequence_parameter_plots_draw_the_estimate_history(sequence_case, sequence_truth):
    """Errors are estimate minus the truth's dv_man (another spacecraft: matched by name)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    solution, _, _ = sequence_case
    truth = sequence_truth[0]
    hist = solution.estimate_history()
    on_leg2 = hist.legs == 1

    (fig,) = scb.Plotting.plot_parameters_errors(solution, truth, None, 3, use_smoothed=False)
    assert len(fig.axes) == 3
    dv = hist["dv_man"].quantity.values
    for j, ax in enumerate(fig.axes):
        err = np.asarray(ax.lines[0].get_ydata(), float)
        np.testing.assert_allclose(err[on_leg2], dv[on_leg2, j] - DV[j], rtol=0, atol=1e-12)
        assert np.all(np.isnan(err[~on_leg2]))
    (fig_norm,) = scb.Plotting.plot_parameters_errors_norm(solution, truth, None, 3, use_smoothed=False)
    (fig_est,) = scb.Plotting.plot_parameters_estimate(solution, solution.timestamps, 3)
    assert len(fig_norm.axes) == 3 and len(fig_est.axes) == 3
    assert scb.Plotting.plot_fogm_parameters_estimate(solution, None, 3) == []
    plt.close("all")


def test_sequence_state_errors_from_updates(sequence_case, sequence_truth):
    """Every update row, node rows included, within 10 m of the two-leg truth."""
    solution, _, _ = sequence_case
    ets, err, sig = scb.Plotting.state_errors(solution, sequence_truth[0])
    assert len(ets) == len(solution.deviation_est)
    assert np.linalg.norm(err[:, :3], axis=1).max() < 1e-2
    assert np.all(np.isfinite(sig)) and np.all(sig > 0)


# endregion Two-leg sequence, estimated maneuver #


# --------------------------------------------------#
# region  Trajectory.get_state(s), multi-leg SPK   #
# --------------------------------------------------#


def test_multi_leg_get_states_from_the_spk_matches_the_stored_samples(sequence_truth):
    """Away from the node, querying the SPK reproduces each leg's samples."""
    trajectory, _, t0, _ = sequence_truth
    ep, pos, vel = trajectory.get_states()
    off_node = np.abs(ep.et - (t0 + LEG)) > 1e-6
    ets = ep.et[off_node]
    _, pos_k, vel_k = trajectory.get_states(ets)
    np.testing.assert_allclose(pos_k.quantity.values, pos.quantity.values[off_node], atol=1e-6)
    np.testing.assert_allclose(vel_k.quantity.values, vel.quantity.values[off_node], atol=1e-9)


def test_multi_leg_node_belongs_to_the_later_leg(sequence_truth):
    """At the burn the default is the state after it; idx_leg=0 gives the one before."""
    trajectory, _, t0, _ = sequence_truth
    node = t0 + LEG
    _, pos_after, vel_after = trajectory.get_states(node)
    _, pos_before, vel_before = trajectory.get_states(node, idx_leg=0)
    np.testing.assert_allclose(pos_after.quantity.values, pos_before.quantity.values, atol=1e-9)
    np.testing.assert_allclose(vel_after.quantity.values[0] - vel_before.quantity.values[0], DV, atol=1e-12)


def test_get_state_is_the_single_epoch_get_states(sequence_truth):
    """Both legs, the node either way, and another origin and frame."""
    trajectory, _, t0, _ = sequence_truth
    for et, leg, kwargs in [
        (t0 + LEG / 2, None, {}),
        (t0 + 1.5 * LEG, None, {}),
        (t0 + LEG, None, {}),
        (t0 + LEG, 0, {}),
        (t0 + 1.5 * LEG, None, {"origin": "SUN", "frame": "ECLIPJ2000"}),
    ]:
        state = trajectory.get_state(
            scb.EpochArray(np.array([et]), sys="TDB")[0], idx_leg_input=leg,
            origin_input=kwargs.get("origin"), ref_frame_input=kwargs.get("frame"),
        )
        _, pos, vel = trajectory.get_states(et, idx_leg=leg, **kwargs)
        np.testing.assert_array_equal(state["position"].values, pos.quantity.values[0])
        np.testing.assert_array_equal(state["velocity"].values, vel.quantity.values[0])


def test_get_state_in_another_origin_and_frame(sequence_truth):
    """The requested origin and frame are honoured on a multi-leg trajectory."""
    trajectory, sc_true, t0, _ = sequence_truth
    et = t0 + 1.5 * LEG
    state = trajectory.get_state(
        scb.EpochArray(np.array([et]), sys="TDB")[0], origin_input="SUN", ref_frame_input="ECLIPJ2000"
    )
    expected = scb.SpiceManager.get_states(str(sc_true.spice_id), et, "ECLIPJ2000", "SUN").values[0]
    np.testing.assert_allclose(state["position"].values, expected[:3], rtol=1e-12)
    assert state["origin"] == "SUN" and state["ref_frame"] == "ECLIPJ2000"


def test_multi_leg_samples_follow_the_later_leg_at_the_node(sequence_truth):
    """get_states() at a node agrees with the SPK query: the state after the burn."""
    trajectory, _, t0, _ = sequence_truth
    ep, pos, vel = trajectory.get_states()
    node = int(np.argmin(np.abs(ep.et - (t0 + LEG))))
    _, pos_k, vel_k = trajectory.get_states(ep.et[node])
    np.testing.assert_allclose(vel.quantity.values[node], vel_k.quantity.values[0], atol=1e-12)
    np.testing.assert_allclose(pos.quantity.values[node], pos_k.quantity.values[0], atol=1e-9)


def test_multi_leg_to_converts_every_leg_and_keeps_the_burn(sequence_truth):
    trajectory, _, t0, _ = sequence_truth
    moved = trajectory.to(frame="ECLIPJ2000", origin="SUN")
    _, pos_e, vel_e = trajectory.get_states(frame="ECLIPJ2000", origin="SUN")
    _, pos_m, vel_m = moved.get_states()
    np.testing.assert_allclose(pos_m.quantity.values, pos_e.quantity.values, rtol=1e-13)
    np.testing.assert_allclose(vel_m.quantity.values, vel_e.quantity.values, rtol=1e-12)
    legs = moved._legs
    assert len(legs) == 2 and all(leg["frame"].name == "ECLIPJ2000" for leg in legs)
    jump = legs[1]["vel_awf"].quantity.values[0] - legs[0]["vel_awf"].quantity.values[-1]
    np.testing.assert_allclose(np.linalg.norm(jump), np.linalg.norm(DV), rtol=1e-9)


def test_multi_leg_difference_with_itself_is_zero(sequence_truth):
    trajectory, sc_true, _, _ = sequence_truth
    rel = trajectory - trajectory.to(frame="IAU_EARTH", origin="SUN")
    np.testing.assert_allclose(np.asarray(rel.position.values), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(rel.velocity.values), 0.0, atol=1e-9)
    assert rel.origin == sc_true.name


# endregion Trajectory.get_state(s), multi-leg SPK #


def test_covariance_plots_on_a_solution(gm_case):
    """The covariance plots read a solution's estimate history: sigmas, traces, corner."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    solution, _, _ = gm_case
    hist = solution.estimate_history()
    sig = np.asarray(hist.sigma("position").values, dtype=float)

    fig = scb.Plotting.plot_covariance_history(solution, keys=["position"], n_sigma=3)
    np.testing.assert_allclose(fig.axes[0].get_lines()[0].get_ydata(), 3 * sig[:, 0])

    fig = scb.Plotting.plot_covariance_trace(solution, sqrt=True, yscale="linear")
    np.testing.assert_allclose(fig.axes[0].get_lines()[0].get_ydata(), np.sqrt(np.sum(sig**2, axis=1)))

    epoch = hist.epochs.et[-1]
    fig = scb.Plotting.plot_covariance_corner(solution, epoch)
    n = len(sum((scb.Plotting._estimate_component_labels(hist, [k]) for k in hist.keys()), []))
    assert len(fig.axes) == n * n
    plt.close("all")


def test_covariance_plots_on_a_sequence(sequence_case):
    """Leg changes are marked, and a component carried by one leg only does not break the trace."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    solution = sequence_case[0]
    fig = scb.Plotting.plot_covariance_history(solution)
    fig = scb.Plotting.plot_covariance_trace(solution, blocks=["position"])
    assert np.isfinite(fig.axes[0].get_lines()[0].get_ydata()).all()
    hist = solution.estimate_history()
    fig = scb.Plotting.plot_covariance_corner(solution, hist.epochs.et[0], keys=["position", "velocity"])
    assert len(fig.axes) == 36
    plt.close("all")
