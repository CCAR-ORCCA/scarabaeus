# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =====================================================#
#  Unit Tests for the navigation plots of Plotting    #
# =====================================================#
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from scarabaeus import NavigationPlots, Plotting

T0 = 581000000.0


@pytest.fixture(autouse=True)
def clean_matplotlib():
    """Close the figures and undo use_style, which is global."""
    params, palettes = dict(plt.rcParams), dict(Plotting.color_palettes)
    yield
    plt.close("all")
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


def test_additions_leave_the_existing_plotting_functions_alone():
    public = {name for name in vars(NavigationPlots) if not name.startswith("__")}
    assert not public & set(vars(Plotting))  # an override would change an existing function
    for name in public:
        assert hasattr(Plotting, name)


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


def test_covariance_shape_needs_line_of_sight_errors(errors):
    with pytest.raises(ValueError, match="mapped_state_errors"):
        Plotting.plot_covariance_shape({"fit": {**errors, "frame": "RTN", "axes": ("R", "T", "N")}})
