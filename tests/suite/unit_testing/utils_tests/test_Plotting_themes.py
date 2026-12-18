# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =====================================================#
#  Unit Tests for the Plotting themes (light/dark)    #
# =====================================================#
import matplotlib

matplotlib.use("Agg")
from dataclasses import replace

import ast
import inspect
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import is_color_like
from matplotlib.collections import Collection
from matplotlib.colors import to_hex, to_rgb, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

from scarabaeus import Plotting

DARK, LIGHT = Plotting.DARK, Plotting.LIGHT
fixed_color, register_theme, set_theme, theme = (
    Plotting.fixed_color, Plotting.register_theme, Plotting.set_theme, Plotting.theme)

T0 = 581000000.0


@pytest.fixture(autouse=True)
def clean_matplotlib():
    """Close the figures and undo set_theme, which is global."""
    params, palettes, active = dict(plt.rcParams), dict(Plotting.color_palettes), Plotting._active[0]
    yield
    plt.close("all")
    set_theme(active, figures=None)  # the palettes and color tables back too
    plt.rcParams.update(params)
    Plotting.color_palettes.clear()
    Plotting.color_palettes.update(palettes)


def _contrast(a, b):
    def lum(c):
        r = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(c)]
        return 0.2126 * r[0] + 0.7152 * r[1] + 0.0722 * r[2]

    hi, lo = sorted([lum(a), lum(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _colors(fig):
    """Every opaque color the figure's artists use, as a sorted list of hex strings."""
    found = []

    def add(c):
        if c is None or (isinstance(c, str) and c.lower() in ("none", "auto", "inherit")):
            return
        for rgba in np.atleast_2d(to_rgba(c) if np.ndim(c) == 1 or isinstance(c, str) else c):
            if rgba[3] > 0:
                found.append(to_hex(rgba))

    for a in fig.findobj():
        if isinstance(a, Line2D):
            add(a.get_color()), add(a.get_markerfacecolor()), add(a.get_markeredgecolor())
        elif isinstance(a, Patch):
            add(a.get_facecolor()), add(a.get_edgecolor())
        elif isinstance(a, Collection):
            if a.get_array() is None:
                add(a.get_facecolor())
            add(a.get_edgecolor())
        elif isinstance(a, Text):
            add(a.get_color())
    return sorted(found)


# --------------------------------------------------------------------------- themes


class TestThemes:
    def test_registered(self):
        assert {"light", "dark"} <= set(Plotting.themes())
        assert theme("dark") is DARK
        with pytest.raises(ValueError, match="Unknown theme"):
            theme("sepia")

    def test_light_is_the_navigation_plots_palette(self):
        assert list(LIGHT.cycle) == Plotting.style_palette

    @pytest.mark.parametrize("t", [LIGHT, DARK], ids=["light", "dark"])
    def test_text_readable(self, t):
        for name in ("ink", "text", "label"):
            assert _contrast(getattr(t, name), t.background) >= 7, name
        assert _contrast(t.axis, t.background) >= 4.5

    def test_dark_data_colors_readable(self):
        """Okabe-Ito keeps its published light colors; the dark cycle is at least 3:1."""
        for color in DARK.cycle:
            assert _contrast(color, DARK.background) >= 3, color

    def test_no_dark_color_is_a_light_color_with_another_counterpart(self):
        """A plot recolored from light must not change a color the theme already uses."""
        bad = replace(DARK, name="bad", text="#E0E0E0")  # a light grid color, dark grid elsewhere
        with pytest.raises(ValueError, match="also a light color"):
            register_theme(bad)

    def test_shared_colors_must_be_shared_in_every_theme(self):
        bad = replace(DARK, name="bad", muted=DARK.faint)  # light keeps faint and muted apart
        with pytest.raises(ValueError, match="more than one counterpart"):
            register_theme(bad)
        assert "bad" not in Plotting.themes()

    def test_register_custom(self):
        register_theme(replace(DARK, name="dim", background="#202020"))
        try:
            assert set_theme("dim", figures=None).background == "#202020"
        finally:
            set_theme("light", figures=None)
            Plotting._themes.pop("dim")


# --------------------------------------------------------------------------- set_theme


class TestSetTheme:
    def test_new_figures_take_the_theme(self):
        Plotting.use_style()  # the navigation plots' style, light
        set_theme("dark", figures=None)
        assert to_hex(plt.rcParams["figure.facecolor"]) == to_hex(DARK.background)
        assert [to_hex(c) for c in plt.rcParams["axes.prop_cycle"].by_key()["color"]] == [
            to_hex(c) for c in DARK.cycle]
        fig, ax = plt.subplots()
        line, = ax.plot([0, 1])
        assert to_hex(fig.get_facecolor()) == to_hex(DARK.background)
        assert to_hex(line.get_color()) == to_hex(DARK.cycle[0])

    def test_the_session_style_is_kept(self):
        """set_custom_styling's colors become their dark counterparts, not the theme's own."""
        Plotting.set_custom_styling()
        tab10 = list(Plotting.color_palettes["matplot_default_palette"])
        set_theme("dark", figures=None)
        assert [to_hex(c) for c in plt.rcParams["axes.prop_cycle"].by_key()["color"]] == [
            to_hex(Plotting.counterpart(c, "dark")) for c in tab10]
        assert to_hex(plt.rcParams["grid.color"]) == to_hex(Plotting.CLASSIC_DARK["#808080"])
        set_theme("light", figures=None)
        assert [to_hex(c) for c in plt.rcParams["axes.prop_cycle"].by_key()["color"]] == [
            to_hex(c) for c in tab10]

    def test_style_set_under_dark(self):
        set_theme("dark", figures=None)
        Plotting.set_custom_styling()
        assert to_hex(plt.rcParams["grid.color"]) == to_hex(Plotting.CLASSIC_DARK["#808080"])

    def test_open_figure_recolored_in_place(self):
        fig, ax = plt.subplots()
        line, = ax.plot([0, 1], color=LIGHT.accent)
        band = ax.fill_between([0, 1], 0, 1, color=LIGHT.sigma, alpha=0.4)
        title = ax.set_title("t", color=LIGHT.text)
        mine = ax.plot([0, 1], color="#123456")[0]
        cell = fixed_color(ax.text(0, 0, "0.9", color="#ffffff"))
        image = ax.imshow([[0, 1]], cmap="RdBu_r")
        before_image = image.to_rgba(image.get_array()).copy()

        set_theme("dark")
        assert to_hex(fig.get_facecolor()) == to_hex(DARK.background)
        assert to_hex(ax.get_facecolor()) == to_hex(DARK.background)
        assert to_hex(line.get_color()) == to_hex(DARK.accent)
        assert to_hex(band.get_facecolor()[0]) == to_hex(DARK.sigma)
        assert band.get_facecolor()[0][3] == pytest.approx(0.4)  # alpha kept
        assert to_hex(title.get_color()) == to_hex(DARK.text)
        assert to_hex(mine.get_color()) == "#123456"  # not a theme color
        assert to_hex(cell.get_color()) == "#ffffff"  # fixed
        assert np.array_equal(image.to_rgba(image.get_array()), before_image)  # colormap kept

        set_theme("light")
        assert to_hex(line.get_color()) == to_hex(LIGHT.accent)
        assert to_hex(fig.get_facecolor()) == to_hex(LIGHT.background)

    def test_plain_matplotlib_figure(self):
        """A figure drawn before any theme loses its white background and black text."""
        fig, ax = plt.subplots()
        ax.set_xlabel("x")
        set_theme("dark")
        assert to_hex(fig.get_facecolor()) == to_hex(DARK.background)
        assert to_hex(ax.xaxis.label.get_color()) == to_hex(DARK.ink)

    def test_only_the_figures_named(self):
        a, b = plt.figure(), plt.figure()
        set_theme("dark", figures=[a])
        assert to_hex(a.get_facecolor()) == to_hex(DARK.background)
        assert to_hex(b.get_facecolor()) == to_hex(LIGHT.background)

    def test_ticks_made_later_take_the_theme(self):
        fig, ax = plt.subplots()
        ax.tick_params(colors=LIGHT.flag)
        set_theme("dark")
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 7))  # new ticks
        fig.canvas.draw()
        assert to_hex(ax.xaxis.get_major_ticks()[-1].tick1line.get_color()) == to_hex(DARK.flag)


# --------------------------------------------------------------------------- the navigation plots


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


PLOTS = {
    "residuals": lambda r, e: Plotting.plot_residuals(r),
    "residual_summary": lambda r, e: Plotting.plot_residual_summary(r),
    "consistency": lambda r, e: Plotting.plot_consistency(e),
    "covariance_shape": lambda r, e: Plotting.plot_covariance_shape({"fit": e}),
    "monte_carlo": lambda r, e: Plotting.plot_monte_carlo(
        np.random.default_rng(3).normal(size=(60, 6)), np.tile(np.eye(6), (60, 1, 1))
    ),
    "parameters": lambda r, e: Plotting.plot_parameters(_parameter_history(), truth_values={"eta_srp": 1.25}),
    "parameter_consistency": lambda r, e: Plotting.plot_parameter_consistency(
        _parameter_history(), truth_values={"eta_srp": 1.1, "a_fogm": 0.0}),
}


def _parameter_history():
    """eta_srp as candles (one off its truth), a_fogm as a band, range_bias considered."""
    import scarabaeus as scb

    n = 12
    t = T0 + 600.0 * np.arange(n)
    ones = np.ones((n, 1))
    return scb.EstimateHistory(scb.EpochArray(t, sys="TDB"), [
        ("eta_srp", "SC", "estimated", scb.ArrayWUnits(np.linspace(1.0, 1.2, n)[:, None], None),
         scb.ArrayWUnits(0.01 * ones, None), "static"),
        ("a_fogm", "SC", "estimated", scb.ArrayWUnits(1e-11 * np.ones((n, 3)), km / sec**2),
         scb.ArrayWUnits(2e-12 * np.ones((n, 3)), km / sec**2), "dynamic"),
        ("range_bias", "DSS-14", "considered", scb.ArrayWUnits(2e-3 * ones, km), scb.ArrayWUnits(1e-3 * ones, km), "static"),
    ])


@pytest.mark.parametrize("plot", PLOTS)
def test_navigation_plot_switches_like_it_draws(plot, residuals, errors):
    """Drawn in dark, or drawn in light and switched: the same colors, and none of light's
    neutrals left."""
    set_theme("light", figures=None)
    switched = PLOTS[plot](residuals, errors)
    switched.canvas.draw()
    set_theme("dark")
    switched.canvas.draw()

    drawn = PLOTS[plot](residuals, errors)
    drawn.canvas.draw()

    assert _colors(switched) == _colors(drawn)
    light_only = {to_hex(c) for c in LIGHT.colors().values()} - {to_hex(c) for c in DARK.colors().values()}
    assert not set(_colors(drawn)) & light_only


# --------------------------------------------------------------------------- the existing plots


km, sec = __import__("scarabaeus").Units.get_units(["km", "sec"])


def _history():
    import scarabaeus as scb

    n = 12
    rng = np.random.default_rng(3)
    a = rng.normal(size=(7, 7))
    scale = np.diag([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3, 1e-2])
    base = scale @ (a @ a.T + 7 * np.eye(7)) @ scale
    cov = np.array([base / (1.0 + 0.3 * k) for k in range(n)])
    sig = np.sqrt(np.einsum("kii->ki", cov))
    return scb.EstimateHistory(
        scb.EpochArray(T0 + 600.0 * np.arange(n), sys="TDB"),
        [("position", "SC", "estimated", scb.ArrayWUnits(np.tile([7000.0, 10.0, -5.0], (n, 1)), km),
          scb.ArrayWUnits(sig[:, :3], km)),
         ("velocity", "SC", "estimated", scb.ArrayWUnits(np.tile([0.0, 7.5, 0.1], (n, 1)), km / sec),
          scb.ArrayWUnits(sig[:, 3:6], km / sec)),
         ("eta_srp", "SC", "estimated", scb.ArrayWUnits(np.full((n, 1), 1.2), None),
          scb.ArrayWUnits(sig[:, 6:], None))],
        covariance=cov,
    )


def _errors_on_axes():
    fig, axs = plt.subplots(3, 1)
    # a hand-made line in a light color, on the axes handed to the plot: recolored with it
    axs[0].axhline(0, color="red", ls="--")
    s = np.linspace(1.0, 0.3, 20)[:, None] * np.ones((20, 3))
    Plotting.draw_errors(axs, np.arange(20.0), np.random.default_rng(4).normal(size=(20, 3)) * s, s,
                         error_color=Plotting.color_palettes["scb_palette"][0],
                         sigma_color=Plotting.color_palettes["cu_palette"][0])
    return fig


OLD_PLOTS = {
    "covariance_history": lambda: Plotting.plot_covariance_history(_history(), keys=["position", "eta_srp"]),
    "covariance_trace": lambda: Plotting.plot_covariance_trace(_history()),
    "draw_errors": _errors_on_axes,
}


@pytest.mark.parametrize("plot", OLD_PLOTS)
def test_existing_plot_light_unchanged_and_dark_like_switched(plot):
    """Light: the plot as it was (the wrapper does nothing). Dark: the same colors as drawing it
    in light and switching, so none of the light colors are left."""
    Plotting.set_custom_styling()
    set_theme("light", figures=None)
    switched = OLD_PLOTS[plot]()
    switched.canvas.draw()
    light_colors = _colors(switched)
    set_theme("dark")
    switched.canvas.draw()

    drawn = OLD_PLOTS[plot]()
    drawn.canvas.draw()
    assert _colors(switched) == _colors(drawn)
    assert to_hex(drawn.get_facecolor()) == to_hex(DARK.background)
    assert set(light_colors) & set(Plotting.CLASSIC)
    assert not set(_colors(drawn)) & (set(Plotting.CLASSIC) - {"#e4b542", "#f4813f", "#c77dff",
                                                                 "#4c9be8", "#e8734c", "#f59e0b"})


def test_light_calls_the_plot_as_it_is():
    wrapped = Plotting.plot_covariance_history
    assert wrapped.__wrapped__ is not wrapped
    Plotting.set_custom_styling()
    a = wrapped(_history(), keys=["position"])
    b = wrapped.__wrapped__(_history(), keys=["position"])
    a.canvas.draw(), b.canvas.draw()
    assert _colors(a) == _colors(b)


def test_show_waits_for_the_theme(monkeypatch):
    """A plot that calls plt.show() is shown in the theme's colors, not light's."""
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(
        [to_hex(line.get_color()) for f in map(plt.figure, plt.get_fignums()) for ax in f.axes for line in ax.lines]))

    @Plotting.themed_plot
    def old_style_plot():
        plt.figure()
        plt.plot([0, 1], "r--")
        plt.show()

    set_theme("dark", figures=None)
    old_style_plot()
    assert shown == [[Plotting.CLASSIC_DARK["#ff0000"]]]


# --------------------------------------------------------------------------- no color literals


PLOT_CALLS = {"plot", "semilogy", "semilogx", "loglog", "errorbar", "step", "plot_date"}
FMT = re.compile(r"^[-:.,ov^<>1-4sp*hH+xDd|_]*[bgrcmykw][-:.,ov^<>1-4sp*hH+xDd|_]*$")


def color_literals(source, constants=("color_palettes", "timeline_colors", "trajectory_difference_style",
                                      "CLASSIC_DARK", "CLASSIC_NAMES", "LIGHT", "DARK")):
    """(line, text) of every literal color: a color keyword, a format string with a color letter,
    a dict value under a key with "color" in it, a default argument named like a color."""
    tree = ast.parse(source)
    skip = set()
    for node in ast.walk(tree):  # the palette and theme definitions
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) in constants for t in node.targets):
            skip.update(range(node.lineno, node.end_lineno + 1))
    found = []

    def colorish(node):
        return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.lower() not in (
            "none", "auto", "inherit", "face") and not re.fullmatch(r"C\d", node.value) and is_color_like(node.value)

    def check(node, value_node):
        values = value_node.elts if isinstance(value_node, (ast.List, ast.Tuple)) else [value_node]
        if isinstance(value_node, ast.Dict):
            values = value_node.values
        for v in values:
            if colorish(v) and v.lineno not in skip:
                found.append((v.lineno, v.value))

    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg and ("color" in node.arg or node.arg in ("mfc", "mec", "fc", "ec", "c")):
            check(node, node.value)
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in PLOT_CALLS:
                for a in node.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and FMT.match(a.value) and a.lineno not in skip:
                        found.append((a.lineno, a.value))
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and "color" in k.value:
                    check(node, v)
        elif isinstance(node, ast.Assign) and any("color" in getattr(t, "id", "") for t in node.targets):
            check(node, node.value)
        elif isinstance(node, (ast.FunctionDef,)):
            args = node.args
            for a, d in zip(args.args[len(args.args) - len(args.defaults):], args.defaults):
                if "color" in a.arg:
                    check(a, d)
    return sorted(set(found))


def test_no_color_literals():
    """Every color comes from the theme (T, C) or a palette, not a literal (#608). The palette and
    theme definitions of Plotting are the exception."""
    source = Path(inspect.getsourcefile(Plotting)).read_text()
    assert color_literals(source) == []


def test_the_scanner_finds_literals():
    source = """
def f(ax, edge_color="black"):
    ax.plot(x, y, "r--", label="a")
    ax.axhline(0, color="0.4")
    ax.text(0, 0, "t", bbox=dict(facecolor="white"))
    plt.rcParams.update({"grid.color": "gray"})
    colors = {1: "tab:blue"}
    ax.plot(x, y, "--", color=C.bound, label="red")
"""
    assert [t for _, t in color_literals(source)] == ["black", "r--", "0.4", "white", "gray", "tab:blue"]


def test_palettes_follow_the_theme():
    scb_light = list(Plotting.color_palettes["scb_palette"])
    set_theme("dark", figures=None)
    assert Plotting.color_palettes["scb_palette"] == [Plotting.counterpart(c, "dark") for c in scb_light]
    assert Plotting.timeline_colors["coast"] == Plotting.CLASSIC_DARK["#4a90d9"]
    assert Plotting.C.bound == Plotting.CLASSIC_DARK["#ff0000"]
    set_theme("light", figures=None)
    assert [to_hex(c) for c in Plotting.color_palettes["scb_palette"]] == [to_hex(c) for c in scb_light]
    assert Plotting.C.bound == "#ff0000"
