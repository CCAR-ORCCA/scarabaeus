# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==================================================================#
#  Unit Tests for the covariance plots: sigmas, traces, corner plot #
# ==================================================================#
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pytest

import scarabaeus as scb
from scarabaeus import Plotting

km, sec = scb.Units.get_units(["km", "sec"])
T0 = 700000000.0


# --------------------#
# region    Fixtures #
# --------------------#


def _covariances(n_rows):
    """A positive-definite 7x7 covariance per row (position, velocity, eta), shrinking with time."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=(7, 7))
    base = a @ a.T + 7 * np.eye(7)
    scale = np.diag([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3, 1e-2])  # km, km/s, unitless
    base = scale @ base @ scale
    return np.array([base / (1.0 + k) for k in range(n_rows)])


@pytest.fixture
def hist():
    """Five rows of position, velocity and eta_srp with a known covariance."""
    n = 5
    cov = _covariances(n)
    sig = np.sqrt(np.einsum("kii->ki", cov))
    pos = np.tile([7000.0, 10.0, -5.0], (n, 1))
    vel = np.tile([0.0, 7.5, 0.1], (n, 1))
    eta = np.full((n, 1), 1.2)
    return scb.EstimateHistory(
        scb.EpochArray(T0 + 60.0 * np.arange(n), sys="TDB"),
        [
            ("position", "SC", "estimated", scb.ArrayWUnits(pos, km), scb.ArrayWUnits(sig[:, :3], km)),
            ("velocity", "SC", "estimated", scb.ArrayWUnits(vel, km / sec), scb.ArrayWUnits(sig[:, 3:6], km / sec)),
            ("eta_srp", "SC", "estimated", scb.ArrayWUnits(eta, None), scb.ArrayWUnits(sig[:, 6:], None)),
        ],
        covariance=cov,
    )


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


# endregion Fixtures #


# ------------------------------#
# region    Covariance history #
# ------------------------------#


def test_history_plots_n_sigma_of_each_element(hist):
    fig = Plotting.plot_covariance_history(hist, keys=["position", "eta_srp"], n_sigma=3)
    cov = _covariances(5)
    pos_ax, eta_ax = fig.axes
    assert [line.get_label() for line in pos_ax.get_lines()][:3] == ["position x", "position y", "position z"]
    np.testing.assert_allclose(pos_ax.get_lines()[1].get_ydata(), 3 * np.sqrt(cov[:, 1, 1]))
    np.testing.assert_allclose(eta_ax.get_lines()[0].get_ydata(), 3 * np.sqrt(cov[:, 6, 6]))
    # Time axis in days from the first row
    np.testing.assert_allclose(pos_ax.get_lines()[0].get_xdata(), 60.0 * np.arange(5) / 86400.0)
    assert "[km]" in pos_ax.get_ylabel()


@pytest.mark.parametrize("yscale", ["log", "linear"])
def test_history_y_scale(hist, yscale):
    fig = Plotting.plot_covariance_history(hist, yscale=yscale)
    assert len(fig.axes) == 3
    assert all(ax.get_yscale() == yscale for ax in fig.axes)


def test_history_rejects_an_unknown_scale(hist):
    with pytest.raises(ValueError, match="yscale"):
        Plotting.plot_covariance_history(hist, yscale="symlog")


def test_history_overlays_on_given_axes(hist):
    fig, axs = plt.subplots(1, 1)
    out = Plotting.plot_covariance_history(hist, keys=["velocity"], axs=[axs], label="LKF")
    assert out is fig
    assert axs.get_lines()[0].get_label() == "LKF: velocity vx"


def test_history_rejects_other_sources():
    with pytest.raises(TypeError, match="SolutionOD or an EstimateHistory"):
        Plotting.plot_covariance_history(np.eye(3))


# endregion Covariance history #


# -----------------------------#
# region    Covariance trace  #
# -----------------------------#


def test_trace_of_position_and_velocity(hist):
    fig = Plotting.plot_covariance_trace(hist)
    cov = _covariances(5)
    pos_ax, vel_ax = fig.axes
    np.testing.assert_allclose(pos_ax.get_lines()[0].get_ydata(), np.trace(cov[:, :3, :3], axis1=1, axis2=2))
    np.testing.assert_allclose(vel_ax.get_lines()[0].get_ydata(), np.trace(cov[:, 3:6, 3:6], axis1=1, axis2=2))
    assert "km^2" in pos_ax.get_ylabel()
    assert all(ax.get_yscale() == "log" for ax in fig.axes)


def test_trace_sqrt_and_linear(hist):
    fig = Plotting.plot_covariance_trace(hist, blocks=["position"], sqrt=True, yscale="linear")
    cov = _covariances(5)
    (ax,) = fig.axes
    np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), np.sqrt(np.trace(cov[:, :3, :3], axis1=1, axis2=2)))
    assert ax.get_yscale() == "linear"
    assert ax.get_ylabel().endswith("[km]")


def test_trace_of_a_mixed_block_warns(hist):
    cov = _covariances(5)
    with pytest.warns(UserWarning, match="mixes units"):
        fig = Plotting.plot_covariance_trace(hist, blocks=["all"])
    np.testing.assert_allclose(fig.axes[0].get_lines()[0].get_ydata(), np.trace(cov, axis1=1, axis2=2))
    assert "mixed units" in fig.axes[0].get_ylabel()


def test_trace_of_a_list_block_in_one_unit_does_not_warn(hist):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Plotting.plot_covariance_trace(hist, blocks=[["position"]])


def test_trace_skips_components_a_row_does_not_carry():
    """A sequence component missing on some rows adds nothing there."""
    cov = np.zeros((2, 2, 2))
    cov[:, 0, 0] = 4.0
    cov[1, 1, 1] = 9.0
    cov[0, 1, :] = cov[0, :, 1] = np.nan  # second component absent on row 0
    hist = scb.EstimateHistory(
        scb.EpochArray(T0 + np.array([0.0, 60.0]), sys="TDB"),
        [
            ("a", "SC", "estimated", scb.ArrayWUnits(np.zeros((2, 1)), km), scb.ArrayWUnits(np.full((2, 1), 2.0), km)),
            ("b", "SC", "estimated", scb.ArrayWUnits(np.array([[np.nan], [0.0]]), km),
             scb.ArrayWUnits(np.array([[np.nan], [3.0]]), km)),
        ],
        covariance=cov,
    )
    fig = Plotting.plot_covariance_trace(hist, blocks=[["a", "b"]], yscale="linear")
    np.testing.assert_allclose(fig.axes[0].get_lines()[0].get_ydata(), [4.0, 13.0])


# endregion Covariance trace #


# ------------------------------#
# region    Covariance corner  #
# ------------------------------#


def _ellipses(ax):
    return [p for p in ax.patches if isinstance(p, Ellipse)]


def test_corner_layout_and_ellipses(hist):
    fig = Plotting.plot_covariance_corner(hist, T0 + 120.0, keys=["position"], n_sigma=(1, 2))
    cov = _covariances(5)[2, :3, :3]
    axes = np.asarray(fig.axes).reshape(3, 3)

    # Lower triangle: one ellipse per level, whose axes are the 2-D marginal's
    ells = _ellipses(axes[1, 0])
    assert len(ells) == 2
    eigvals = np.linalg.eigvalsh(cov[np.ix_([0, 1], [0, 1])])
    one_sigma = ells[0]
    np.testing.assert_allclose(sorted([one_sigma.width, one_sigma.height]), 2.0 * np.sqrt(eigvals))
    np.testing.assert_allclose(ells[1].width, 2.0 * ells[0].width)
    # Centred on zero by default
    np.testing.assert_allclose(one_sigma.center, (0.0, 0.0))

    # Upper triangle: the correlation coefficient, axes hidden
    rho = cov[0, 2] / np.sqrt(cov[0, 0] * cov[2, 2])
    assert not axes[0, 2].axison
    assert axes[0, 2].texts[0].get_text() == rf"$\rho = {rho:.2f}$"

    # Diagonal: the Gaussian marginal peaks at 1 / (sigma sqrt(2 pi))
    peak = axes[1, 1].get_lines()[0].get_ydata().max()
    np.testing.assert_allclose(peak, 1.0 / np.sqrt(2 * np.pi * cov[1, 1]), rtol=1e-3)
    assert axes[2, 0].get_xlabel() == r"$\delta$position x [km]"


def test_corner_centred_on_the_estimate(hist):
    fig = Plotting.plot_covariance_corner(hist, T0, keys=["velocity", "eta_srp"], centered=False)
    axes = np.asarray(fig.axes).reshape(4, 4)
    # Pair (velocity y, eta): centred on the estimates
    np.testing.assert_allclose(_ellipses(axes[3, 1])[0].center, (7.5, 1.2))
    assert axes[3, 0].get_xlabel() == "velocity vx [1e-3 km/sec]"  # value 0, sigma ~1e-3


def test_corner_by_owner_and_epoch_array(hist):
    epoch = scb.EpochArray(np.array([T0 + 240.0]), sys="TDB")
    fig = Plotting.plot_covariance_corner(hist, epoch, keys=[("position", "SC")], title="End")
    assert fig._suptitle.get_text() == "End"


def test_corner_drops_components_the_row_does_not_carry():
    cov = np.diag([4.0, 9.0, np.nan])
    cov = cov[None]
    hist = scb.EstimateHistory(
        scb.EpochArray(np.array([T0]), sys="TDB"),
        [
            ("position", "SC", "estimated", scb.ArrayWUnits(np.array([[1.0, 2.0]]), km), None),
            ("dv_man", "SC", "estimated", scb.ArrayWUnits(np.array([[np.nan]]), km / sec), None),
        ],
        covariance=np.where(np.eye(3, dtype=bool)[None], cov, np.where(np.isnan(cov).any(axis=2, keepdims=True), np.nan, 0.0)),
    )
    fig = Plotting.plot_covariance_corner(hist, T0)
    assert len(fig.axes) == 4  # dv_man left out
    with pytest.raises(ValueError, match="No covariance for"):
        Plotting.plot_covariance_corner(hist, T0, keys=["dv_man"])


def test_corner_truths(hist):
    fig = Plotting.plot_covariance_corner(hist, T0, keys=["eta_srp", "position"], truths=[0.0, 0.1, 0.0, 0.0])
    axes = np.asarray(fig.axes).reshape(4, 4)
    assert any(np.allclose(line.get_xdata(), 0.1) for line in axes[1, 1].get_lines())
    with pytest.raises(ValueError, match="truths has 2 values"):
        Plotting.plot_covariance_corner(hist, T0, keys=["position"], truths=[0.0, 0.0])


def test_corner_epoch_must_match_a_row(hist):
    with pytest.raises(ValueError, match="match no estimate"):
        Plotting.plot_covariance_corner(hist, T0 + 30.0)


# endregion Covariance corner #


def test_log_axis_spans_at_least_a_decade():
    """A nearly constant sigma on a log axis gets a decade of room, not 3.53151e2 tick labels."""
    hist = scb.EstimateHistory(
        scb.EpochArray(T0 + np.array([0.0, 60.0]), sys="TDB"),
        [("b", "SC", "estimated", scb.ArrayWUnits(np.zeros((2, 1)), km),
          scb.ArrayWUnits(np.array([[353.151], [353.153]]), km))],
        covariance=np.array([[[353.151**2]], [[353.153**2]]]),
    )
    ax = Plotting.plot_covariance_history(hist).axes[0]
    lo, hi = ax.get_ylim()
    np.testing.assert_allclose(hi / lo, 10.0)
    assert lo < 353.151 < 353.153 < hi
