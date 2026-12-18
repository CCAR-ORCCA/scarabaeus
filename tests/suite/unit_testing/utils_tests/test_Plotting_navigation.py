# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =====================================================#
#  Unit Tests for the navigation plots of Plotting    #
# =====================================================#
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from types import SimpleNamespace
import pytest

from scarabaeus import Plotting

T0 = 581000000.0


@pytest.fixture(autouse=True)
def clean_matplotlib():
    """Close the figures and undo use_style and set_theme, which are global."""
    params, palettes, active = dict(plt.rcParams), dict(Plotting.color_palettes), Plotting._active[0]
    yield
    plt.close("all")
    Plotting.set_theme(active, figures=None)
    plt.rcParams.update(params)
    Plotting.color_palettes.clear()
    Plotting.color_palettes.update(palettes)


@pytest.fixture
def residuals():
    rng = np.random.default_rng(1)
    t = T0 + 60.0 * np.arange(50)
    return {
        "DSS-14 range": (t, rng.normal(0, 2e-3, t.size), np.full(t.size, 2e-3)),
        "DSS-43 range-rate": (t, rng.normal(0, 1e-7, t.size), np.full(t.size, 1e-7)),
    }


@pytest.fixture
def errors():
    """The output of mapped_state_errors, with errors drawn from their own covariance."""
    n, sigma = 40, np.array([1e-3, 1.0, 1.0, 1e-7, 1e-5, 1e-5])
    t = T0 + 3600.0 * np.arange(n)
    return {
        "t": t,
        "error": np.random.default_rng(2).normal(size=(n, 6)) * sigma,
        "covariance": np.tile(np.diag(sigma**2), (n, 1, 1)),
        "axes": ("LOS", "PoS 1", "PoS 2"),
        "frame": "LOS",
        "center": "EARTH",
        "frame_text": "line of sight from Earth",
        "measurement_epochs": t[:20],
    }


def _monte_carlo():
    cov = np.eye(6)
    return Plotting.plot_monte_carlo(np.random.default_rng(3).normal(size=(60, 6)), np.tile(cov, (60, 1, 1)))


def test_plots_draw_and_restore_the_global_style(residuals, errors):
    before, palettes = dict(plt.rcParams), dict(Plotting.color_palettes)
    figures = [
        Plotting.plot_residuals(residuals),
        Plotting.plot_residual_summary(residuals),
        Plotting.plot_consistency(errors),
        Plotting.plot_covariance_shape({"fit": errors}),
        _monte_carlo(),
    ]
    for fig in figures:
        fig.canvas.draw()
        assert fig.axes
    assert dict(plt.rcParams) == before
    assert Plotting.color_palettes == palettes


def test_use_style_is_opt_in():
    assert list(plt.rcParams["axes.prop_cycle"].by_key()["color"]) != Plotting.style_palette
    Plotting.use_style()
    assert list(plt.rcParams["axes.prop_cycle"].by_key()["color"]) == Plotting.style_palette


def test_consistency_maps_a_solution_itself(errors):
    """plot_consistency(solution, truth, ...) is plot_consistency(solution.mapped_state_errors(truth, ...))."""
    calls = []

    def mapped_state_errors(truth, epochs=None, **mapping):
        calls.append((truth, epochs, mapping))
        return errors

    solution = SimpleNamespace(mapped_state_errors=mapped_state_errors)
    direct = Plotting.plot_consistency(solution, "truth", "epochs", frame="RTN", center="EARTH", source="updates",
                                       title="t")
    mapped = Plotting.plot_consistency(errors, title="t")
    assert calls == [("truth", "epochs", {"frame": "RTN", "center": "EARTH", "source": "updates"})]
    assert [ax.get_title(loc="left") for ax in direct.axes] == [ax.get_title(loc="left") for ax in mapped.axes]
    with pytest.raises(TypeError, match="needs the truth"):
        Plotting.plot_consistency(solution)
    with pytest.raises(TypeError, match="frame: only with a solution"):
        Plotting.plot_consistency(errors, frame="RTN")
    plt.close("all")


def test_covariance_shape_needs_line_of_sight_errors(errors):
    with pytest.raises(ValueError, match="mapped_state_errors"):
        Plotting.plot_covariance_shape({"fit": {**errors, "frame": "RTN", "axes": ("R", "T", "N")}})


def _solution(units):
    """A SolutionOD's residuals with one range dataset, in ``units`` as the solution records them."""
    rng = np.random.default_rng(4)
    t = T0 + 60.0 * np.arange(50)
    rows = [[r, 2e-3] for r in rng.normal(0, 2e-3, t.size)]
    return SimpleNamespace(
        prefits={"DSS-14 range": rows}, prefit_epochs={"DSS-14 range": t},
        postfits={"DSS-14 range": rows}, postfit_epochs={"DSS-14 range": t},
        dataset_types={"DSS-14 range": "RangeIdeal"},
        dataset_units=None if units is None else {"DSS-14 range": units},
    )


@pytest.mark.parametrize(
    "units, label, top",
    [("km", "[m]", 2.0), ("m", "[m]", 2e-3), ("RU", "[RU]", 2e-3), (None, "[m]", 2.0)],
    ids=["km shown in m", "m as recorded", "RU as recorded", "not recorded: from the type"],
)
def test_residual_units_are_read_from_the_solution(units, label, top):
    fig = Plotting.plot_residuals(_solution(units), kind="prefit", normalized=False, histogram=False)
    ax = fig.axes[0]
    assert ax.get_ylabel() == label
    assert 2 * top < ax.get_ylim()[1] < 20 * top  # the band is 4σ of the residuals in display units


def test_residual_histogram_is_the_bars_hist_drew_as_one_collection():
    from matplotlib.collections import PolyCollection

    values = np.random.default_rng(3).normal(0.0, 1.0, 500)
    bins = np.linspace(-4.0, 4.0, 41)
    ax_hist, ax_new = plt.figure().subplots(1, 2)
    bars = ax_hist.hist(values, bins=bins, orientation="horizontal", density=True, color="0.5", alpha=0.6, lw=0)[2]
    collection = Plotting._horizontal_histogram(ax_new, values, bins, color="0.5", alpha=0.6)
    # The same rectangles, the same color
    corners = np.array([p.vertices[:4] for p in collection.get_paths()])
    extents = np.array([[b.get_x(), b.get_y(), b.get_x() + b.get_width(), b.get_y() + b.get_height()] for b in bars])
    np.testing.assert_allclose(np.column_stack([corners[:, :, 0].min(1), corners[:, :, 1].min(1),
                                                corners[:, :, 0].max(1), corners[:, :, 1].max(1)]), extents, rtol=1e-15)
    np.testing.assert_array_equal(collection.get_facecolor(), [bars[0].get_facecolor()])
    # The same x axis once both axes rescale (relim sees the bars, not the collection)
    for ax in (ax_hist, ax_new):
        ax.relim()
    ax_new.update_datalim(np.concatenate([p.vertices for p in collection.get_paths()]))
    for ax in (ax_hist, ax_new):
        ax.autoscale_view(scalex=True, scaley=False)
    assert ax_new.get_xlim() == ax_hist.get_xlim()

    # In the residual plot: one collection per histogram panel, not a patch per bin
    fig = Plotting.plot_residuals({"DSS-14 range": (T0 + 60.0 * np.arange(500), values * 2e-3, np.full(500, 2e-3))})
    hx = fig.axes[1]
    (histogram,) = [c for c in hx.collections if isinstance(c, PolyCollection)]
    assert len(histogram.get_paths()) == 40 and len(hx.patches) < 40


def test_smoothed_residuals():
    solution = _solution("km")
    solution.postfits_smoother = {"DSS-14 range": [[r * 0.5, s] for r, s in solution.postfits["DSS-14 range"]]}
    solution.postfit_epochs_smooth = solution.postfit_epochs
    fig = Plotting.plot_residuals(solution, kind="smoothed", histogram=False)
    assert fig._suptitle.get_text().startswith("Smoothed post-fit residuals")
    solution.postfits_smoother = None
    with pytest.raises(ValueError, match="smoother residuals"):
        Plotting.plot_residuals(solution, kind="smoothed")
    with pytest.raises(ValueError, match="kind must be"):
        Plotting.plot_residuals(solution, kind="post")


def _epoch_record():
    """A saved solution's metadata and final epoch solution: position, velocity and a scale factor."""
    rng = np.random.default_rng(5)
    components = [
        {"name": "position", "index_start": 0, "index_end": 3, "dim": 3, "units": {"name": "km"}, "estimation": "estimated"},
        {"name": "velocity", "index_start": 3, "index_end": 6, "dim": 3, "units": {"name": "km/s"}, "estimation": "estimated"},
        {"name": "eta_srp", "index_start": 6, "index_end": 7, "dim": 1, "units": {"name": "unitless"}, "estimation": "considered"},
    ]
    sigma = np.array([10.0, 10.0, 10.0, 1e-3, 1e-3, 1e-3, 0.1])
    A = rng.normal(size=(7, 7))
    post = np.diag(sigma / 10) @ np.corrcoef(A) @ np.diag(sigma / 10)
    x0 = np.array([1e8, 2e7, 1e6, 10.0, 20.0, 1.0, 1.0])
    return {
        "metadata": {"apriori": {"state": x0.tolist(), "covariance": np.diag(sigma**2).tolist()},
                     "state_components": components},
        "final": {"epoch_solution": {"state": (x0 + sigma / 20).tolist(), "covariance": post.tolist(),
                                     "epoch": T0}},
    }


@pytest.mark.parametrize("plot", ["plot_correlation", "plot_prior_posterior", "plot_parameter_learning"])
def test_epoch_plots_take_a_live_solution(plot):
    """A SolutionOD gives the plot what its saved file would."""
    record = _epoch_record()
    solution = SimpleNamespace(_output_metadata=lambda storage: record["metadata"],
                               _epoch_solution=lambda: record["final"]["epoch_solution"])
    saved = getattr(Plotting, plot)(record, frame="J2000")
    live = getattr(Plotting, plot)(solution, frame="J2000")
    assert len(live.axes) == len(saved.axes) > 0


# ------------------------------------#
# region    Parameters over time     #
# ------------------------------------#


def _parameter_history(n=30, bias="estimated"):
    """Two passes a day apart: a position, eta_srp (static, drifting from 1 to 1.1 as its sigma shrinks),
    a_fogm (stochastic) and a station's range bias."""
    import scarabaeus as scb

    km, sec = scb.Units.get_units(["km", "sec"])
    t = T0 + np.r_[60.0 * np.arange(n // 2), 86400.0 + 60.0 * np.arange(n - n // 2)]
    shrink = 1.0 / np.sqrt(1.0 + np.arange(n))[:, None]
    a = 1e-11 * np.sin(np.arange(n)[:, None] / 5.0 + np.arange(3))
    return scb.EstimateHistory(scb.EpochArray(t, sys="TDB"), [
        ("position", "SC", "estimated", scb.ArrayWUnits(np.tile([7000.0, 0.0, 0.0], (n, 1)), km),
         scb.ArrayWUnits(np.ones((n, 3)), km), "dynamic"),
        ("eta_srp", "SC", "estimated", scb.ArrayWUnits(1.0 + 0.1 * (1.0 - shrink), None),
         scb.ArrayWUnits(0.1 * shrink, None), "static"),
        ("a_fogm", "SC", "estimated", scb.ArrayWUnits(a, km / sec**2), scb.ArrayWUnits(np.full((n, 3), 2e-12), km / sec**2),
         "dynamic"),
        ("range_bias", "DSS-14", bias, scb.ArrayWUnits(np.full((n, 1), 2e-3), km), scb.ArrayWUnits(np.full((n, 1), 1e-3), km),
         "static"),
    ])


def _segments(ax):
    """The vertical segments of each LineCollection of a panel (candle whiskers, then boxes): (lows, highs, colors)."""
    from matplotlib.collections import LineCollection

    out = []
    for c in ax.collections:
        if isinstance(c, LineCollection):
            seg = np.array(c.get_segments())
            out.append((seg[:, 0, 1], seg[:, 1, 1], c.get_colors()))
    return out


def test_parameters_draw_statics_as_candles_and_stochastics_as_bands():
    hist = _parameter_history()
    fig = Plotting.plot_parameters(hist)
    assert [ax.get_title(loc="left") for ax in fig.axes] == [
        "eta_srp  ·  SC", "a_fogm[0]  ·  SC", "a_fogm[1]  ·  SC", "a_fogm[2]  ·  SC", "range_bias  ·  DSS-14"]
    eta_ax, fogm_ax, bias_ax = fig.axes[0], fig.axes[1], fig.axes[4]
    # Candles: whiskers at ±3σ, boxes at ±1σ, at every update (fewer than 40)
    eta, sig = hist["eta_srp"].values[:, 0], hist.sigma("eta_srp").values[:, 0]
    (lo3, hi3, _), (lo1, hi1, _) = _segments(eta_ax)
    np.testing.assert_allclose(lo3, eta - 3 * sig)
    np.testing.assert_allclose(hi3, eta + 3 * sig)
    np.testing.assert_allclose(hi1 - lo1, 2 * sig)
    # A band: no candles, the ±3σ and ±1σ fills, the estimate broken between the passes; km/s² shown as nm/s²
    assert not _segments(fogm_ax) and len(fogm_ax.collections) == 2
    assert np.isnan(fogm_ax.lines[0].get_xdata()).sum() == 1
    assert fogm_ax.get_ylabel() == "[nm/s²]" and bias_ax.get_ylabel() == "[m]" and eta_ax.get_ylabel() == ""
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert legend == ["static: estimate", "± 1σ", "± 3σ", "stochastic: estimate", "± 1σ", "± 3σ", "tracking"]


def test_parameters_against_constant_truths():
    """Truths by name or by (name, owner); the candles the truth falls outside of are flagged."""
    hist = _parameter_history()
    fig = Plotting.plot_parameters(hist, parameters=["eta_srp", ("range_bias", "DSS-14")],
                                   truth_values={"eta_srp": 1.0, ("range_bias", "dss-14"): 2e-3,
                                                 "range_bias": 1.0})
    eta_ax, bias_ax = fig.axes
    # |e/σ| = sqrt(1 + k) - 1 for eta_srp: within 3σ for the first 16 of 30 updates
    assert eta_ax.texts[0].get_text() == f"max |e/σ| {np.sqrt(30) - 1:.1f}, 53% within 3σ"
    assert bias_ax.texts[0].get_text() == "max |e/σ| 0.0, 100% within 3σ"  # the owner's value, not the name's
    whiskers = _segments(eta_ax)[:2]
    assert [len(lo) for lo, _, _ in whiskers] == [16, 14]
    assert matplotlib.colors.to_hex(whiskers[1][2][0]) == matplotlib.colors.to_hex(Plotting.T.flag)
    assert "truth beyond 3σ" in [t.get_text() for t in fig.legends[0].get_texts()]


def test_considered_parameters_are_gray():
    fig = Plotting.plot_parameters(_parameter_history(bias="considered"), parameters=[("range_bias", "DSS-14")])
    (ax,) = fig.axes
    assert ax.texts[0].get_text() == "considered"
    assert matplotlib.colors.to_hex(_segments(ax)[0][2][0]) == matplotlib.colors.to_hex(Plotting.T.muted)


def test_many_updates_are_thinned_to_candles():
    hist = _parameter_history(n=400)
    fig = Plotting.plot_parameters(hist, parameters=["eta_srp"], candles=12)
    (ax,) = fig.axes
    lows, _, _ = _segments(ax)[0]
    assert 0 < lows.size <= 12
    # The thin line still goes through every update
    assert np.isfinite(ax.lines[0].get_ydata()).sum() == 400


def test_piecewise_parameters_show_the_active_batch_over_their_a_priori():
    """A solution's piecewise Gauss–Markov accelerations: the batch active at each update, the a priori of that
    batch, and a break where the batch changes."""
    import scarabaeus as scb

    km, sec = scb.Units.get_units(["km", "sec"])
    owner = SimpleNamespace(name="SC", spice_id=-77)
    n, length = 20, 600.0
    t = T0 + 60.0 * np.arange(n)  # batches [T0, T0 + 600), [T0 + 600, ...)
    a = np.tile(np.r_[1.0, 2.0, 3.0, 10.0, 20.0, 30.0] * 1e-12, (n, 1))
    hist = scb.EstimateHistory(scb.EpochArray(t, sys="TDB"), [
        ("a_pfogm", owner, "estimated", scb.ArrayWUnits(a, km / sec**2),
         scb.ArrayWUnits(np.full((n, 6), 5e-12), km / sec**2), "dynamic")])
    pfogm = SimpleNamespace(_t0=T0, _batch_length=length, _n_batches=2)
    solution = SimpleNamespace(
        estimate_history=lambda smoothed=False: hist, timestamps=t,
        _apriori_metadata=lambda: {"state": [0.0, 0.0, 0.0, 1e-11, 1e-11, 1e-11], "covariance": np.diag(np.full(6, 4e-22))},
        _state_components=[{"name": "a_pfogm", "index_start": 0, "index_end": 6, "dim": 6, "spice_id": -77, "owner": "SC"}],
        filter=SimpleNamespace(flag_sequence=False, trajectory=None, propagator=SimpleNamespace(_force_models=[
            SimpleNamespace(_primary_body=owner, _force_models={"PiecewiseFirstOrderGaussMarkov": pfogm})])),
    )
    fig = Plotting.plot_parameters(solution)
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["a_pfogm[0]  ·  SC", "a_pfogm[1]  ·  SC", "a_pfogm[2]  ·  SC"]
    ax = fig.axes[1]
    assert ax.texts[0].get_text() == "active batch"
    prior, estimate = ax.lines[0], ax.lines[1]
    np.testing.assert_allclose(prior.get_ydata(), np.where(t < T0 + length, 0.0, 10.0))  # nm/s²
    y = estimate.get_ydata()
    assert np.isnan(y).sum() == 1  # broken where the batch changes
    np.testing.assert_allclose(y[np.isfinite(y)], np.where(t < T0 + length, 2.0, 20.0))  # nm/s²
    np.testing.assert_array_equal(Plotting._active_batch([T0 - 1.0, T0, T0 + 599.0, T0 + 600.0, T0 + 1e6], (T0, length, 2)),
                                  [0, 0, 0, 1, 1])


def test_parameters_need_a_parameter_a_known_one_and_a_live_source():
    import scarabaeus as scb

    km = scb.Units.get_units("km")
    only_position = scb.EstimateHistory(scb.EpochArray(T0 + np.arange(3.0), sys="TDB"), [
        ("position", "SC", "estimated", scb.ArrayWUnits(np.zeros((3, 3)), km), scb.ArrayWUnits(np.ones((3, 3)), km))])
    with pytest.raises(ValueError, match="no parameter"):
        Plotting.plot_parameters(only_position)
    with pytest.raises(KeyError):
        Plotting.plot_parameters(_parameter_history(), parameters=["cr"])
    with pytest.raises(TypeError, match="saved solution"):
        Plotting.plot_parameters(_epoch_record())


def _named_lines(ax):
    return [line for line in ax.lines if not line.get_label().startswith("_")]


def test_parameter_consistency_normalizes_every_element():
    """e/σ of each element against its truth, and without a covariance history χ² = Σ (e/σ)² over the elements."""
    n = 30
    hist = _parameter_history(n)
    fig = Plotting.plot_parameter_consistency(
        hist, truth_values={"eta_srp": 1.0, "a_fogm": 0.0, ("range_bias", "DSS-14"): 0.0})
    ax_z, _, ax_c, _ = fig.axes
    lines = _named_lines(ax_z)
    assert [line.get_label() for line in lines] == [
        "eta_srp  ·  SC", "a_fogm[0]  ·  SC", "a_fogm[1]  ·  SC", "a_fogm[2]  ·  SC", "range_bias  ·  DSS-14"]
    eta = lines[0].get_ydata()
    assert np.isnan(eta).sum() == 1  # broken between the passes
    np.testing.assert_allclose(eta[np.isfinite(eta)], np.sqrt(1.0 + np.arange(n)) - 1.0)
    a = 1e-11 * np.sin(np.arange(n)[:, None] / 5.0 + np.arange(3))
    expected = (np.sqrt(1.0 + np.arange(n)) - 1.0) ** 2 + np.sum((a / 2e-12) ** 2, axis=1) + 4.0
    chi2 = ax_c.lines[-1].get_ydata()
    np.testing.assert_allclose(chi2[np.isfinite(chi2)], expected)
    assert "Σ (e/σ)²" in ax_c.get_title(loc="left") and ax_c.get_ylabel() == "χ²  (5 dof)"


def test_parameter_consistency_takes_the_joint_covariance():
    """With a covariance history, χ² is δᵀ P⁻¹ δ with the correlations; considered parameters only when asked."""
    import scarabaeus as scb

    km = scb.Units.get_units("km")
    n, rho = 6, 0.8
    s1, s2 = 0.1, 1e-3
    P = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    t = T0 + 60.0 * np.arange(n)
    e = np.c_[np.linspace(-0.2, 0.2, n), np.linspace(2e-3, -1e-3, n)]
    hist = scb.EstimateHistory(scb.EpochArray(t, sys="TDB"), [
        ("eta_srp", "SC", "estimated", scb.ArrayWUnits(1.0 + e[:, :1], None), scb.ArrayWUnits(np.full((n, 1), s1), None),
         "static"),
        ("range_bias", "DSS-14", "considered", scb.ArrayWUnits(e[:, 1:], km), scb.ArrayWUnits(np.full((n, 1), s2), km),
         "static"),
    ], covariance=np.tile(P, (n, 1, 1)))
    truth = {"eta_srp": 1.0, "range_bias": 0.0}
    estimated_only = Plotting.plot_parameter_consistency(hist, truth_values=truth)
    np.testing.assert_allclose(estimated_only.axes[2].lines[-1].get_ydata(), (e[:, 0] / s1) ** 2)
    both = Plotting.plot_parameter_consistency(hist, truth_values=truth, considered=True)
    ax_c = both.axes[2]
    np.testing.assert_allclose(ax_c.lines[-1].get_ydata(), np.einsum("ni,ij,nj->n", e, np.linalg.inv(P), e))
    assert "joint covariance" in ax_c.get_title(loc="left") and ax_c.get_ylabel() == "χ²  (2 dof)"


def test_parameter_consistency_needs_a_truth():
    with pytest.raises(ValueError, match="has a truth"):
        Plotting.plot_parameter_consistency(_parameter_history())
    with pytest.raises(TypeError, match="saved solution"):
        Plotting.plot_parameter_consistency(_epoch_record(), truth_values={"eta_srp": 1.0})


# endregion Parameters over time #


# ---------------------------------------------------------------#
# region    Convergence, tracking, editing and B-plane plots     #
# ---------------------------------------------------------------#


def _saved_iterations(scales, converged=True):
    """A saved solution with one iteration per residual scale, as SolutionOD.save writes them."""
    rng = np.random.default_rng(4)
    source = {"metadata": {"convergence": {"criterion": "either", "converged": converged,
                                           "rms_deviation_threshold": 1e-3,
                                           "cost_relative_change_threshold": 1e-2}}}
    for k, scale in enumerate(scales, start=1):
        def block():
            return {name: np.column_stack([rng.normal(0, scale, 30), np.ones(30)]).tolist()
                    for name in ("DSS-14 range", "DSS-43 doppler")}
        source[f"iter_{k}"] = {"prefits": block(), "postfits": block(),
                               "convergence": {"rms_deviation": 10.0 ** -k, "cost_relative_change": 0.5 / k,
                                               "converged_deviation": 10.0 ** -k < 1e-3,
                                               "converged_cost": False}}
    return source


def test_convergence_plot(tmp_path):
    import json

    source = _saved_iterations([30.0, 2.0, 1.0, 1.0])
    fig = Plotting.plot_convergence(source)
    assert "converged after 4 iterations (deviation test)" in fig._suptitle.get_text()
    ax_cost = fig.axes[0]
    assert len(ax_cost.get_lines()[0].get_xdata()) == 4  # one point per iteration
    assert [t.get_text() for t in fig.axes[3].get_legend().get_texts()] == ["DSS-14 range", "DSS-43 doppler"]

    path = tmp_path / "solution.json"
    path.write_text(json.dumps(_saved_iterations([5.0, 1.0], converged=False)))
    fig = Plotting.plot_convergence(path, by_dataset=False)
    assert fig._suptitle.get_text().startswith("Convergence  ·  NOT converged after 2 iterations")
    assert len(fig.axes) == 3


def _saved_with_epochs(scales, converged=True):
    """_saved_iterations with the epoch column a Scarabaeus 2.0 solution saves after residual and sigma."""
    source = _saved_iterations(scales, converged)
    for key, block in source.items():
        for kind in ("prefits", "postfits") if key.startswith("iter_") else ():
            for rows in block[kind].values():
                for k, row in enumerate(rows):
                    row.append(T0 + 60.0 * k)
    return source


def _count_reads(monkeypatch):
    """Count the reads of saved JSON files by the plots."""
    import scarabaeus.utils.Serialization as serialization

    reads, load_json = [], serialization.load_json

    def counted(path):
        reads.append(str(path))
        return load_json(path)

    monkeypatch.setattr(serialization, "load_json", counted)
    monkeypatch.setattr(Plotting, "_saved_files", {})
    return reads


def test_a_saved_solution_is_read_once_while_it_is_unchanged(tmp_path, monkeypatch):
    import json
    import os

    reads = _count_reads(monkeypatch)
    path = tmp_path / "solution.json"
    path.write_text(json.dumps(_saved_with_epochs([5.0, 1.0], converged=False)))
    Plotting.plot_convergence(path)
    Plotting.plot_convergence(str(path), by_dataset=False)
    Plotting.plot_residuals(path, iteration="iter_2", histogram=False)
    assert len(reads) == 1

    # Saved again to the same path: read again, and the plots show the new solution
    status = path.stat()
    path.write_text(json.dumps(_saved_with_epochs([30.0, 2.0, 1.0, 1.0])))
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns + 1_000_000_000))
    fig = Plotting.plot_convergence(path)
    assert len(reads) == 2
    assert "converged after 4 iterations" in fig._suptitle.get_text()


def test_the_plots_leave_a_shared_saved_solution_as_it_was_read(tmp_path, monkeypatch):
    import json

    _count_reads(monkeypatch)
    iterations, record = tmp_path / "iterations.json", tmp_path / "record.json"
    iterations.write_text(json.dumps(_saved_with_epochs([5.0, 2.0, 1.0])))
    record.write_text(json.dumps(_epoch_record()))
    Plotting.plot_convergence(iterations)
    Plotting.plot_residuals(iterations, iteration="iter_3", histogram=False)
    Plotting.plot_residuals(iterations, kind="prefit", iteration="iter_1")
    for plot in ("plot_correlation", "plot_prior_posterior", "plot_parameter_learning"):
        getattr(Plotting, plot)(record, frame="J2000")
    # What a later plot gets is still the file's contents
    for path in (iterations, record):
        assert Plotting._read_saved(path) == json.loads(path.read_text())


def test_only_the_last_saved_solutions_are_kept(tmp_path, monkeypatch):
    import json

    reads = _count_reads(monkeypatch)
    monkeypatch.setattr(Plotting, "_SAVED_FILES_KEPT", 2)
    paths = [tmp_path / f"solution_{k}.json" for k in range(3)]
    for path in paths:
        path.write_text(json.dumps({"k": str(path)}))
    for path in paths[:2] + paths[:1] + paths[2:]:  # the second is now the least recently used
        Plotting._read_saved(path)
    assert len(reads) == 3 and len(Plotting._saved_files) == 2
    Plotting._read_saved(paths[0])
    assert len(reads) == 3  # still kept
    Plotting._read_saved(paths[1])
    assert len(reads) == 4  # dropped, read again


def test_tracking_timeline():
    import scarabaeus as scb

    epochs = scb.EpochArray(T0 + 600.0 * np.arange(144), sys="TDB")
    phase = 2 * np.pi * np.arange(144) / 144

    def station(name, shift):
        def station_visibility(target, epochs, elevation_mask, return_angles):
            elevation = 40.0 * np.sin(phase + shift)
            return elevation > elevation_mask, elevation, np.zeros_like(elevation)
        return SimpleNamespace(name=name, station_visibility=station_visibility)

    observations = {"DSS-14 range": T0 + 600.0 * np.arange(10, 40), "DSS-43 doppler": T0 + 600.0 * np.arange(80, 120)}
    fig = Plotting.plot_tracking_timeline([station("DSS-14", 0.0), station("DSS-43", np.pi)],
                                          SimpleNamespace(name="SC"), epochs,
                                          observations=observations, geometry=False)
    text = [t.get_text() for t in fig.axes[0].texts]
    # Above a 10° mask a 40° sine is up 42% of the time; each station gets its own observations
    assert text[:4] == ["DSS-14  Goldstone", "42% visible · 30 obs", "DSS-43  Canberra", "42% visible · 40 obs"]


def test_tracking_timeline_draws_each_visibility_band_as_one_collection():
    import scarabaeus as scb
    from matplotlib.collections import PolyCollection

    epochs = scb.EpochArray(T0 + 600.0 * np.arange(144), sys="TDB")
    elevation = 40.0 * np.sin(2 * np.pi * np.arange(144) / 144)

    def station_visibility(target, epochs, elevation_mask, return_angles):
        return elevation > elevation_mask, elevation, np.zeros_like(elevation)

    fig = Plotting.plot_tracking_timeline([SimpleNamespace(name="DSS-14", station_visibility=station_visibility)],
                                          SimpleNamespace(name="SC"), epochs, geometry=False)
    ax = fig.axes[0]
    assert not ax.patches  # no bar per epoch
    (band,) = [c for c in ax.collections if isinstance(c, PolyCollection) and len(c.get_paths()) > 1]
    visible = elevation >= 10.0
    # One rectangle per visible epoch, 0.36 tall about the row, as wide as the grid step, centered on the epoch
    x = (epochs.times.values - epochs.times.values[0]) / 3600.0
    corners = np.array([p.vertices[:4] for p in band.get_paths()])
    np.testing.assert_allclose(corners[:, :, 0].mean(axis=1), x[visible])
    np.testing.assert_allclose(corners[:, 2, 0] - corners[:, 0, 0], np.median(np.diff(x)))
    np.testing.assert_allclose(corners[:, :, 1].min(axis=1), -0.18)
    np.testing.assert_allclose(corners[:, :, 1].max(axis=1), 0.18)
    # Shaded by elevation, darker higher
    norm = plt.Normalize(0, 90)
    np.testing.assert_allclose(band.get_facecolor(), plt.get_cmap("Blues")(0.25 + 0.75 * norm(elevation[visible])))
    assert band.get_linewidths()[0] == 0


def test_tracking_timeline_queries_the_spacecraft_once_for_every_station(monkeypatch):
    import scarabaeus as scb

    epochs = scb.EpochArray(T0 + 600.0 * np.arange(144), sys="TDB")
    sc = np.column_stack([np.full(144, 1.5e8), np.zeros(144), np.zeros(144), np.zeros((144, 3))])
    sun = np.column_stack([np.zeros(144), np.full(144, 1.5e8), np.zeros(144), np.zeros((144, 3))])
    queried = []

    def get_states(body, epochs, frame, origin):
        queried.append(getattr(body, "name", body))
        return SimpleNamespace(values=sun if getattr(body, "name", "") == "SUN" else sc)

    monkeypatch.setattr(scb.SpiceManager, "get_states", get_states)
    given = []

    def station(name):
        def station_visibility(target, epochs, elevation_mask, return_angles, target_position=None):
            given.append(target_position)
            elevation = np.full(144, 30.0)
            return elevation > elevation_mask, elevation, np.zeros(144)
        return SimpleNamespace(name=name, station_visibility=station_visibility)

    Plotting.plot_tracking_timeline([station("DSS-14"), station("DSS-43"), station("DSS-63")],
                                    SimpleNamespace(name="SC"), epochs, geometry=True)
    assert queried.count("SC") == 1
    assert len(given) == 3
    for position in given:
        np.testing.assert_array_equal(position, sc[:, :3])


def test_editing_preview_matches_the_filter():
    import scarabaeus as scb

    names = ["t1", "t2", "t3", "computed", "observed", "residuals", "partials", "sigma", "outlier_flag"]
    n = 120
    t = np.concatenate([np.arange(60.0), 5000.0 + np.arange(60.0)]) * 60.0  # two passes
    residuals = 1e-3 * t / t.max() + np.random.default_rng(5).normal(0, 1e-4, n)
    residuals[[20, 90]] += 5e-3  # one outlier per pass
    values = [t, t, t, np.zeros(n), residuals, residuals.copy(), np.zeros((n, 6)), np.full(n, 1e-4), np.zeros(n)]
    dataset = scb.MeasurementDataSet(set_name="DSS-14 range", measurements=values, names=names, instrument=None,
                                     target=None, epochs_t3=None, measurement_type="RangeIdeal")
    editor = scb.MeasurementEditing([dataset])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the mirrored trend must agree with the filter
        fig = Plotting.plot_editing(editor, n_sigma=5.0)
    editor.huber_mad_filter(n_sigma=5.0, refit_sigma=False)
    assert set(np.nonzero(editor.outlier_flags["DSS-14 range"])[0]) == {20, 90}
    header = fig.axes[0].texts[0].get_text()
    assert "flagged now 2" in header and "robust scale 0.102 m" in header  # km residuals shown in m


class _LinearBplane(__import__("scarabaeus").Bplane):
    """A B-plane whose (B·T, B·R, LTOF) is linear in the state, so the mapping is exact. No frame
    kernel: only the mapping of Bplane is used."""

    def __init__(self):
        self._target_name = "EARTH"
    A = np.array([[1.0, 2.0, 0.0, 100.0, 0.0, 0.0],
                  [0.0, 1.0, -1.0, 0.0, 50.0, 0.0],
                  [0.0, 0.0, 0.0, 0.0, 0.0, 3600.0]])

    def compute_hyperbolic_parameters(self, state):
        import scarabaeus as scb

        return scb.ArrayWUnits(self.A @ np.asarray(state.values, dtype=float), None)


def test_bplane_state_covariance_and_plot():
    state = np.array([-3e5, 2e4, 1e3, 3.0, 0.1, 0.05])  # inbound, hyperbolic about Earth
    P = np.diag([10.0, 10.0, 10.0, 1e-6, 1e-6, 1e-6]) ** 2
    mapped = _LinearBplane().map_state_covariance(state, P, samples=50)
    np.testing.assert_allclose(mapped["b"], _LinearBplane.A @ state)
    np.testing.assert_allclose(mapped["P"], _LinearBplane.A @ P @ _LinearBplane.A.T, rtol=1e-5)
    assert mapped["samples"].shape == (50, 3) and mapped["body"] == "EARTH"

    later = dict(mapped, P=mapped["P"] / 4, samples=None)
    fig = Plotting.plot_bplane({"cutoff 1": mapped, "cutoff 2": later}, target=mapped["b"][:2] + 5.0)
    assert len(fig.axes) == 3
    legend = " ".join(t.get_text() for ax_or_fig in [fig, *fig.axes] for leg in
                      ([ax_or_fig.get_legend()] if hasattr(ax_or_fig, "get_legend") else ax_or_fig.legends) if leg
                      for t in leg.get_texts())
    assert "cutoff 1" in legend and "cutoff 2" in legend


# endregion Convergence, tracking, editing and B-plane plots #
