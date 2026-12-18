# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from __future__ import annotations

import contextlib
import functools
import os
import pickle
import re
import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.dates as mdates
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy
from cycler import cycler
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_hex, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.ticker import AutoMinorLocator, LogLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import scarabaeus as scb
import scarabaeus.utils.NumpyWrapper as np
from scarabaeus import (
    Bplane,
    EpochArray,
    MediaCorrections,
    MonteCarloSamples,
    ScenarioSetup,
    SolutionOD,
    Trajectory,
    Utils,
)


# ----------------------#
#   Class Definition   #
# ----------------------#
class Plotting:
    """
    Plots of Scarabaeus outputs: OD solutions, residuals, covariances,
    trajectories and B-plane maps, with light and dark themes.

    Every method is static; ``Plotting`` holds no state but the active theme.
    Each plot returns its ``matplotlib.figure.Figure``.

    See Also
    --------
    plot_residuals : Residuals by measurement type, with histograms and fit statistics.
    plot_consistency : State errors against ±3σ, from :meth:`SolutionOD.mapped_state_errors
        <scarabaeus.SolutionOD.mapped_state_errors>`.
    plot_bplane : B-plane dispersions, from :meth:`Bplane.map_state_covariance
        <scarabaeus.Bplane.map_state_covariance>`.
    use_style : The style of the navigation plots for every figure that follows.
    set_theme : Switch between the light and dark themes.

    Notes
    -----
    **Computation and drawing.** The plots draw; they do not compute what
    means something without a figure. State errors, B-plane mappings, the
    editing trend and the solution at an epoch come from the objects that own
    them (:class:`~scarabaeus.SolutionOD`, :class:`~scarabaeus.Bplane`,
    :class:`~scarabaeus.MeasurementEditing`), so one computation can feed
    several plots.

    **Style.** The navigation plots (residuals, consistency, convergence,
    tracking, editing, corner and B-plane) each draw in their own style and
    leave the global ``rcParams`` as they found them; :meth:`use_style`
    extends that style to every figure that follows.

    **Themes.** A :class:`Plotting.Theme` is a small set of named colors: the
    background, a ramp of neutrals for text, axes, grid and bands, and the data
    color cycle. The navigation plots read their colors from the active theme
    (``Plotting.T``). The other plots keep their own colors, which every theme
    maps by use (``Plotting.C``) and through the palettes, which follow the
    theme; under a theme other than light they are recolored once drawn
    (:meth:`from_light`).

    :meth:`set_theme` also recolors the figures already open, by value: each
    color of the old theme becomes the new theme's color of the same name,
    keeping its alpha. Other colors (a colormap, a color the user chose) and
    artists marked with :meth:`fixed_color` are left as they are. Every color,
    light and dark:

    .. plot:: api_ref/utils/plotting/show_colors.py

    Examples
    --------
    .. code-block:: python

        import scarabaeus as scb

        scb.Plotting.set_theme("dark")
        scb.Plotting.plot_residuals(solution, kind="postfit")

        errors = solution.mapped_state_errors(truth, frame="RTN", center="EARTH", source="updates")
        fig = scb.Plotting.plot_consistency(errors, title="State errors, Earth RTN")
        scb.Plotting.save_plot(fig, save_dir="figures", save_name="consistency")
    """

    # ---------------------------#
    # region    Class Constants #
    # ---------------------------#
    color_palettes = {
        "cyanR_palette": [
            "#17BECF",  # Cyan
            "#D95F02",  # Purple
        ],
        "cu_palette": [
            "#E4B542",  # CU Gold
            "#000000",  # CU Black
        ],
        "scb_palette": [
            "#4067BE",  # SCB Logo Blue
            "#15788c",  # Teal
            "#E4B542",  # CU Gold
            "#000000",  # CU Black
        ],
        "colorblind_friendly_palette": [
            "#E69F00",  # Orange
            "#56B4E9",  # Sky Blue
            "#009E73",  # Bluish Green
            "#F0E442",  # Yellow
            "#0072B2",  # Blue
            "#D55E00",  # Vermillion
            "#CC79A7",  # Reddish Purple
        ],
        "matplot_default_palette": [
            "#1f77b4",  # Blue
            "#ff7f0e",  # Orange
            "#2ca02c",  # Green
            "#8c564b",  # Brown
            "#9467bd",  # Purple
            "#d62728",  # Red
            "#e377c2",  # Pink
            "#7f7f7f",  # Gray
            "#bcbd22",  # Yellow-Green
            "#17becf",  # Cyan
        ],
    }

    # Burn/coast timeline colours (plot_mission_timeline, plot_maneuver_timeline).
    timeline_colors = {
        "burn":      "#F4813F",  # burns / burn slots
        "coast":     "#4A90D9",  # coasts / soft coasts
        "forced":    "#D64545",  # forced coasts and their walls
        "bound":     "#2E8B57",  # time DV bound whiskers
        "det_coast": "#C77DFF",  # deterministic coasting (expandable coast band)
    }

    # Reference trajectory comparison style (plot_trajectory_difference).
    trajectory_difference_style = {
        "colors": ["#4C9BE8", "#E8734C", "#A855F7", "#F59E0B"],
        "segments": {
            "leg":   {"linestyle": "-",  "linewidth": 1.4, "alpha": 0.75},
            "burn":  {"linestyle": "-",  "linewidth": 2.6, "alpha": 1.0},
            "coast": {"linestyle": "--", "linewidth": 1.8, "alpha": 0.9},
        },
        "encounter_color": "#111111",
        "fs_title":        16,
        "fs_label":        12,
        "fs_tick":         10,
        "fs_legend":       9,
        "figsize_stack":   (11, 7.5),   # 3-row component figures
        "figsize_single":  (11, 4.5),   # single-axis figures
        "tick_width":      1.0,
        "tick_length":     4.0,
    }

    # endregion Class Constants #
    # ---------------------------#

    # -----------------------#
    # region    Plot themes #
    # -----------------------#
    # region Themes


    @dataclass(frozen=True)
    class Theme:
        """The named colors of a plot theme.

        The neutrals run from the strongest foreground (``ink``) to the faintest (``grid``) on the
        theme's ``background``; each name says what the plots use it for. The data colors are the
        ``cycle``, and a few names of the cycle say what a plot means by them (``accent``, ``warn``,
        ``ok``, ``tracking``, ``flag``).
        """

        name: str
        background: str
        ink: str  # strongest foreground, the last color of the cycle
        text: str  # titles, reference curves, truth and target markers
        label: str  # small annotations, cut-off lines
        shade: str  # zero lines and other dark neutral marks
        axis: str  # spines, ticks, captions
        faint: str  # thin connecting lines, inset frames
        muted: str  # edited or considered points, histograms
        rule: str  # separators, horizon bands
        sigma: str  # σ bands
        band: str  # white-noise bands
        grid: str  # grid lines
        body: str  # a planet's disc
        cycle: tuple[str, ...]  # data colors, in order
        # The other plots' colors: the counterpart in this theme of each of CLASSIC, by its light color
        classic: dict = field(default_factory=dict)

        @property
        def accent(self) -> str:
            """The main data color (estimates, the solution)."""
            return self.cycle[0]

        @property
        def warn(self) -> str:
            """Caution: a 95 % bound crossed, a station below the mask."""
            return self.cycle[1]

        @property
        def ok(self) -> str:
            """A test passed."""
            return self.cycle[2]

        @property
        def tracking(self) -> str:
            """Spans with tracking data."""
            return self.cycle[4]

        @property
        def flag(self) -> str:
            """Outliers, failed tests, the truth when it disagrees."""
            return self.cycle[5]

        def colors(self) -> dict[str, str]:
            """Every named color, the cycle as ``cycle0``, ``cycle1``, ..."""
            named = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("name", "cycle", "classic")}
            named.update({f"cycle{i}": c for i, c in enumerate(self.cycle)})
            named.update({f"classic {c}": self.classic.get(c, c) for c in Plotting.CLASSIC})
            return named

        def rc(self) -> dict:
            """The ``rcParams`` that give a new figure this theme's colors."""
            # matplotlib rcParams of this theme: background, text, axes, grid, legend
            return {
                "axes.prop_cycle": cycler(color=list(self.cycle)),
                "figure.facecolor": self.background,
                "figure.edgecolor": self.background,
                "savefig.facecolor": "auto",
                "axes.facecolor": self.background,
                "axes.edgecolor": self.axis,
                "axes.labelcolor": self.text,
                "axes.titlecolor": self.text,
                "text.color": self.text,
                "xtick.color": self.axis,
                "ytick.color": self.axis,
                "xtick.labelcolor": "inherit",
                "ytick.labelcolor": "inherit",
                "grid.color": self.grid,
                "legend.facecolor": self.background,
                "legend.edgecolor": self.rule,
                "legend.labelcolor": self.text,
                "patch.edgecolor": self.ink,
                "hatch.color": self.ink,
                "boxplot.flierprops.markeredgecolor": self.ink,
                "boxplot.boxprops.color": self.ink,
                "boxplot.whiskerprops.color": self.ink,
                "boxplot.capprops.color": self.ink,
                "boxplot.medianprops.color": self.warn,
            }


    # The colors of the library's other plots, and matplotlib's defaults, each with its counterpart in
    # the dark theme. Keys are as matplotlib writes them in hex; the light theme keeps them as they are.
    # Okabe-Ito and black and white are not here: they are colors of the themes themselves.
    CLASSIC_DARK = {
        # Plotting.color_palettes
        "#17becf": "#3fd6e6",  # cyan (cyanR, matplotlib)
        "#d95f02": "#f07a2a",  # cyanR orange
        "#e4b542": "#e4b542",  # CU gold: reads on both
        "#4067be": "#7096e6",  # SCB blue
        "#15788c": "#2ba8bf",  # teal
        "#1f77b4": "#4c9be0",  # matplotlib (tab10) ...
        "#ff7f0e": "#ff9a3d",
        "#2ca02c": "#3fc53f",
        "#8c564b": "#c08a7e",
        "#9467bd": "#b391e0",
        "#d62728": "#ff5a5a",
        "#e377c2": "#f29fd6",
        "#7f7f7f": "#a0a0a0",
        "#bcbd22": "#d6d743",
        # Plotting.timeline_colors
        "#f4813f": "#f4813f",
        "#4a90d9": "#6aaaf0",
        "#d64545": "#f06464",
        "#2e8b57": "#45b97a",
        "#c77dff": "#c77dff",
        # Plotting.trajectory_difference_style
        "#4c9be8": "#4c9be8",
        "#e8734c": "#e8734c",
        "#a855f7": "#bf85fa",
        "#f59e0b": "#f59e0b",
        "#111111": "#eeeeee",
        # named in the plots, and set_custom_styling's grids
        "#ff0000": "#ff5c5c",  # "red", "r"
        "#008000": "#3fbf3f",  # "g"
        "#0000ff": "#6b8cff",  # "blue"
        "#808080": "#5f636a",  # "gray", "0.5"
        "#666666": "#a6a6a6",  # "0.4"
        "#e0e0e0": "#30343a",  # grid
        "#fff8e1": "#3a3424",  # pale amber band
        "#ffebee": "#3d2a2d",  # pale red band
        "#e8f5e9": "#24352a",  # pale green band
        "#2e7d32": "#5cbf63",
        "#ef6c00": "#ff8a2b",
        # matplotlib's defaults, for figures drawn with no style
        "#b0b0b0": "#2c2f35",  # grid
        "#cccccc": "#4b4f56",  # legend frame ("0.8")
    }
    CLASSIC = tuple(CLASSIC_DARK)

    # What the library's other plots use their colors for, by their light color. Plotting reads them as
    # C.bound, C.guide, ... in the active theme.
    CLASSIC_NAMES = {
        "bound": "#ff0000",  # n-sigma bounds and their fills
        "guide": "#808080",  # leg boundaries, truth lines, grids, legend swatches, inset frames
        "edge": "#000000",  # marker edges, zero lines
        "box": "#ffffff",  # annotation boxes
        "edited": "#999999",  # edited points ("0.6")
        "event": "#666666",  # event markers ("0.4")
        "note": "#4d4d4d",  # small annotations ("0.3")
        "zone_ok": "#e8f5e9",  # bands: within the target
        "zone_warn": "#fff8e1",  # bands: near the limit
        "zone_bad": "#ffebee",  # bands: beyond the limit
        "zone_ok_line": "#2e7d32",
        "zone_warn_line": "#ef6c00",
    }

    # Okabe-Ito: distinguishable with the common forms of color blindness, and in grayscale print.
    LIGHT = Theme(
        name="light",
        background="#ffffff",
        ink="#000000",
        text="#222222",
        label="#333333",
        shade="#4d4d4d",
        axis="#555555",
        faint="#999999",
        muted="#9a9a9a",
        rule="#bbbbbb",
        sigma="#c8c8c8",
        band="#cfcfcf",
        grid="#e5e5e5",
        body="#9ab7d3",
        cycle=("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"),
    )

    # The same hues, lightened where Okabe-Ito is too dark for a dark background (blue, green, pink,
    # sky blue, vermillion), each at least 3:1 against it; the neutrals mirror the light ramp.
    DARK = Theme(
        name="dark",
        background="#17191d",
        ink="#ededed",
        text="#e2e2e2",
        label="#cbcbcb",
        shade="#b3b3b3",
        axis="#a3a3a3",
        faint="#6e6e6e",
        muted="#8c8c8c",
        rule="#4a4e55",
        sigma="#44484f",
        band="#3d4148",
        grid="#2b2e34",
        body="#3f5a75",
        cycle=("#3B9AE1", "#E69F00", "#1FB58F", "#DB8BBE", "#8ED0F5", "#F5793A", "#F0E442", "#ededed"),
        classic=CLASSIC_DARK,
    )

    _themes: dict[str, Theme] = {}
    _active = ["light"]

    # endregion Themes

    # region Registry


    @staticmethod
    def register_theme(new: Plotting.Theme) -> None:
        """Add a theme, or replace one of the same name, for :func:`set_theme`.

        Raises
        ------
        ValueError
            If two names share a color in this theme but not in another, or the other way around: an
            open figure could not then be recolored from one to the other. Or if one of its colors is
            also a light color whose counterpart in it is another: a plot recolored from light
            (:func:`from_light`) would then change that color a second time.
        """
        # A non-light theme may not reuse a light color for another use
        if new.name != "light" and "light" in Plotting._themes:
            from_light_map = Plotting._mapping(Plotting._themes["light"], new)
            for color in new.colors().values():
                hex_c = to_hex(color)
                if from_light_map.get(hex_c, hex_c) != hex_c:
                    raise ValueError(
                        f"Theme {new.name!r}: {hex_c} is also a light color, whose counterpart in "
                        f"{new.name!r} is {from_light_map[hex_c]}; pick a color slightly apart."
                    )
        # Each color must map to one color in every other theme, both ways
        for other in Plotting._themes.values():
            if other.name == new.name:
                continue
            for a, b in ((new, other), (other, new)):
                mapping = {}
                for key, color in a.colors().items():
                    target = b.colors()[key]
                    hex_a = to_hex(color)
                    if mapping.setdefault(hex_a, to_hex(target)) != to_hex(target):
                        raise ValueError(
                            f"Themes {new.name!r} and {other.name!r}: {hex_a} in {a.name!r} has more "
                            f"than one counterpart in {b.name!r}; two names share a color in one theme "
                            "only."
                        )
        # Register; cached mappings are stale
        Plotting._themes[new.name] = new
        Plotting._mappings.clear()


    @staticmethod
    def theme(name: str | None = None) -> Plotting.Theme:
        """The active theme, or the theme of that name."""
        key = Plotting._active[0] if name is None else name
        try:
            return Plotting._themes[key]
        except KeyError:
            raise ValueError(f"Unknown theme {key!r}; known: {', '.join(Plotting._themes)}") from None


    @staticmethod
    def themes() -> list[str]:
        """The names of the registered themes."""
        return list(Plotting._themes)


    class _ActiveTheme:
        """The active theme's colors as attributes, read when used (``T.text``, ``T.cycle``)."""

        def __getattr__(self, name):
            return getattr(Plotting.theme(), name)


    T = _ActiveTheme()


    class _ClassicColors:
        """The library's other plots' colors by use, in the active theme (``C.bound``, ``C.guide``)."""

        def __getattr__(self, name):
            try:
                light = Plotting.CLASSIC_NAMES[name]
            except KeyError:
                raise AttributeError(f"No classic plot color {name!r}; known: {', '.join(Plotting.CLASSIC_NAMES)}") from None
            return Plotting.counterpart(light)

        def __dir__(self):
            return list(Plotting.CLASSIC_NAMES)


    C = _ClassicColors()

    # Called by set_theme with a function from a color of the old theme to the new one's, so that
    # color tables kept elsewhere (Plotting.color_palettes) follow the theme
    _on_switch = []


    @staticmethod
    def on_switch(callback):
        """Call ``callback(swap)`` at every :func:`set_theme`; ``swap`` maps an old color to the new."""
        Plotting._on_switch.append(callback)
        return callback

    # endregion Registry

    # region Switching


    _mappings: dict = {}


    @staticmethod
    def _mapping(old: Plotting.Theme, new: Plotting.Theme) -> dict:
        """``{color in old: its counterpart in new}``, in hex (cached; register_theme clears it)."""
        key = (id(old), id(new))
        if key not in Plotting._mappings:
            new_colors = new.colors()
            Plotting._mappings[key] = {to_hex(c): to_hex(new_colors[k]) for k, c in old.colors().items()}
        return Plotting._mappings[key]


    @staticmethod
    def counterpart(color, name: str | None = None):
        """The active theme's (or that theme's) counterpart of a light-theme color.

        Colors that are not the light theme's, and non-colors (``"none"``, ``None``), come back as they
        are. Used for the ``rcParams`` of :meth:`Plotting.set_custom_styling` and friends.
        """
        target = Plotting.theme(name)
        if target.name == "light" or color is None:
            return color
        try:
            hex_c = to_hex(color)
        except (ValueError, TypeError):
            return color
        return Plotting._mapping(Plotting.theme("light"), target).get(hex_c, color)


    @staticmethod
    def themed_rc(params: dict, name: str | None = None) -> dict:
        """``rcParams`` written in light colors, with the active theme's counterparts."""
        return {key: Plotting._remap_rc_value(value, lambda c: Plotting.counterpart(c, name)) for key, value in params.items()}


    @staticmethod
    def _remap_rc_value(value, swap):
        from cycler import Cycler

        # The color cycle: swap each color
        if isinstance(value, Cycler):
            keys = value.keys
            if "color" not in keys:
                return value
            return cycler(color=[swap(c) for c in value.by_key()["color"]])
        # A color string: swap it; keywords and non-colors pass through
        if isinstance(value, str):
            if value.lower() in ("none", "auto", "inherit"):
                return value
            try:
                to_rgba(value)
            except ValueError:
                return value
            return swap(value)
        return value


    @staticmethod
    def _open_figures(figures):
        """The Figure objects of ``"all"``, figure numbers or figures, without changing the current one."""
        from matplotlib._pylab_helpers import Gcf

        if figures == "all":
            return [m.canvas.figure for m in Gcf.get_all_fig_managers()]
        out = []
        for fig in figures or []:
            if isinstance(fig, int):
                manager = Gcf.figs.get(fig)
                if manager is None:
                    raise ValueError(f"No open figure number {fig}")
                fig = manager.canvas.figure
            out.append(fig)
        return out


    @staticmethod
    def fixed_color(artist):
        """Keep an artist's colors when the theme changes (e.g. text on a colormap cell)."""
        artist._scb_fixed_color = True
        return artist


    @staticmethod
    def set_theme(name: str, figures="all") -> Plotting.Theme:
        """Switch the plot theme.

        New figures take the theme's colors: the color ``rcParams`` change to their counterparts in the
        new theme (so a session styled with :meth:`Plotting.set_custom_styling` or ``use_style`` keeps
        its style), and every library plot draws in the new theme. Figures already open are recolored
        without replotting: each color of the old theme becomes the new theme's color of the same name.

        Parameters
        ----------
        name : str
            ``"light"``, ``"dark"``, or a theme added with :func:`register_theme`.
        figures : "all", None, or list of Figure or figure numbers
            The open figures to recolor. ``"all"`` (default) recolors every pyplot figure; ``None``
            only changes the theme for figures that follow.

        Returns
        -------
        Theme
            The new active theme.
        """
        old, new = Plotting.theme(), Plotting.theme(name)
        mapping = Plotting._mapping(old, new)
        swap = lambda c: mapping.get(to_hex(c), c)  # noqa: E731
        params = {}
        for key, value in plt.rcParams.items():
            if "color" in key or key == "axes.prop_cycle":
                new_value = Plotting._remap_rc_value(value, swap)
                if new_value is not value and new_value != value:
                    params[key] = new_value
        Plotting._active[0] = new.name
        plt.rcParams.update(params)
        for callback in Plotting._on_switch:
            callback(swap)
        for fig in Plotting._open_figures(figures):
            Plotting.recolor_figure(fig, old, new)
        return new


    @staticmethod
    def recolor_figure(fig, old: Plotting.Theme, new: Plotting.Theme) -> None:
        """Give an open figure the colors of ``new`` in place of those of ``old``, without replotting."""
        Plotting.remap_colors(fig, Plotting._mapping(old, new))


    @staticmethod
    def from_light(fig) -> None:
        """Recolor a figure drawn in light-theme colors to the active theme; nothing under light.

        Colors the active theme already uses are left alone (no color of a theme is a light color
        with another counterpart; :func:`register_theme` checks it), so calling it twice is harmless.
        """
        if Plotting.theme().name != "light":
            Plotting.remap_colors(fig, Plotting._mapping(Plotting.theme("light"), Plotting.theme()))


    @staticmethod
    def themed_style(function):
        """Give the ``rcParams`` a style function sets, written in light colors, the active theme's.

        For :meth:`Plotting.set_custom_styling` and the other style setters: under light they set what
        they always did; under another theme every color they set is replaced by its counterpart.
        """

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            out = function(*args, **kwargs)
            # Recolor the rcParams the call set from light to the active theme
            if Plotting.theme().name != "light":
                light, active = Plotting.theme("light"), Plotting.theme()
                mapping = Plotting._mapping(light, active)
                swap = lambda c: mapping.get(to_hex(c), c)  # noqa: E731
                plt.rcParams.update({
                    key: Plotting._remap_rc_value(value, swap)
                    for key, value in plt.rcParams.items()
                    if "color" in key or key == "axes.prop_cycle"
                })
            return out

        return wrapper


    _depth = [0]


    @staticmethod
    def themed_plot(function):
        """Draw a plot written in light colors in the active theme.

        Wraps a plotting function: under a theme other than light, every figure the call made, or
        that it was handed or returns (as a Figure, Axes, or arrays, lists or dicts of them), is
        recolored with :func:`from_light` after the call. ``plt.show()`` inside the call waits for that,
        so a notebook never shows the light colors. Under light it calls the function as it is.
        """

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            # Light: the plots' own colors, nothing to do
            if Plotting.theme().name == "light":
                return function(*args, **kwargs)
            from matplotlib._pylab_helpers import Gcf

            # Hold back plt.show until the new figures are recolored (outermost call only)
            before = set(Gcf.figs)
            show_requested = []
            real_show = plt.show
            outermost = Plotting._depth[0] == 0
            if outermost:
                plt.show = lambda *a, **k: show_requested.append((a, k))
            Plotting._depth[0] += 1
            try:
                out = function(*args, **kwargs)
            finally:
                Plotting._depth[0] -= 1
                if outermost:
                    plt.show = real_show
            # Figures the call made or touched: new ones, and any passed in or returned
            figures = {id(m.canvas.figure): m.canvas.figure for n, m in Gcf.figs.items() if n not in before}
            for item in (*args, *kwargs.values(), out):
                for fig in Plotting._figures_in(item):
                    figures[id(fig)] = fig
            for fig in figures.values():
                Plotting.from_light(fig)
            # Now show, once
            for a, k in show_requested[:1]:
                real_show(*a, **k)
            return out

        return wrapper


    @staticmethod
    def _figures_in(item, depth=0):
        from matplotlib.axes import Axes
        from matplotlib.figure import Figure, SubFigure

        # A figure, an axes, or containers of them, up to three levels deep
        if isinstance(item, (Figure, SubFigure)):
            yield item.figure if isinstance(item, SubFigure) else item
        elif isinstance(item, Axes):
            yield item.figure
        elif depth < 3 and isinstance(item, numpy.ndarray) and item.dtype == object:
            for x in item.ravel():
                yield from Plotting._figures_in(x, depth + 1)
        elif depth < 3 and isinstance(item, (list, tuple)):
            for x in item:
                yield from Plotting._figures_in(x, depth + 1)
        elif depth < 3 and isinstance(item, dict):
            for x in item.values():
                yield from Plotting._figures_in(x, depth + 1)


    @staticmethod
    def remap_colors(fig, mapping: dict) -> None:
        """Replace colors in an open figure by value, ``{old: new}``, keeping each artist's alpha.

        Skips colormapped artists and those marked with :func:`fixed_color`. :func:`recolor_figure`
        uses it with the mapping between two themes.
        """
        mapping = {to_hex(k): to_hex(v) for k, v in mapping.items()}

        # New RGBA of one color, keeping its alpha; None when it is not a mapped color
        def swap(color):
            if color is None or (isinstance(color, str) and color.lower() in ("none", "auto", "inherit")):
                return None
            rgba = to_rgba(color)
            if rgba[3] == 0:
                return None
            target = mapping.get(to_hex(rgba))
            return None if target is None else (*to_rgba(target)[:3], rgba[3])

        # Same for an array of RGBA rows; None when nothing changed
        def swap_array(colors):
            colors = numpy.asarray(colors, dtype=float)
            if colors.size == 0:
                return None
            out, changed = colors.copy(), False
            for row in out.reshape(-1, 4):
                new_rgba = swap(tuple(row))
                if new_rgba is not None:
                    row[:] = new_rgba
                    changed = True
            return out if changed else None

        def swap_all(artist, properties):
            # Read every color before setting any: a marker color that follows the line color
            # would otherwise read back the new color and be mapped a second time
            values = {p: swap(getattr(artist, f"get_{p}")()) for p in properties}
            for p, value in values.items():
                if value is not None:
                    getattr(artist, f"set_{p}")(value)

        from matplotlib.collections import Collection
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.text import Text

        seen = set()
        for artist in fig.findobj():
            # findobj can list an artist twice; a second pass would map its new color again
            if id(artist) in seen or getattr(artist, "_scb_fixed_color", False):
                continue
            seen.add(id(artist))
            # Lines, patches, collections and text, each by its own color properties
            if isinstance(artist, Line2D):
                swap_all(artist, ("color", "markerfacecolor", "markeredgecolor"))
            elif isinstance(artist, Patch):
                swap_all(artist, ("facecolor", "edgecolor"))
            elif isinstance(artist, Collection):
                if artist.get_array() is None:  # colormapped collections keep their colormap
                    value = swap_array(artist.get_facecolor())
                    if value is not None:
                        artist.set_facecolor(value)
                value = swap_array(artist.get_edgecolor())
                if value is not None:
                    artist.set_edgecolor(value)
            elif isinstance(artist, Text):
                value = swap(artist.get_color())
                if value is not None:
                    artist.set_color(value)
                box = artist.get_bbox_patch()
                if box is not None and not getattr(box, "_scb_fixed_color", False):
                    swap_all(box, ("facecolor", "edgecolor"))

        # Ticks that the axes create later (on zoom or pan) take these settings, not the ones above
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                for which, kw in (("major", getattr(axis, "_major_tick_kw", {})),
                                  ("minor", getattr(axis, "_minor_tick_kw", {}))):
                    update = {}
                    for key in ("color", "labelcolor", "grid_color"):
                        value = swap(kw[key]) if key in kw else None
                        if value is not None:
                            update[key] = value
                    if update:
                        axis.set_tick_params(which=which, **update)
        # Redraw
        if fig.canvas is not None:
            fig.canvas.draw_idle()

    # endregion Plot themes #
    # -----------------------#

    # ---------------#
    # region Errors #
    # ---------------#
    class CornerSamplesError(ValueError):
        """The corner-plot samples or the dimensions picked are malformed."""

    class CornerOverlayError(ValueError):
        """A label, truth, mean or covariance does not match the samples."""

    # endregion Errors #
    # ------------------#

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(self) -> None:
        """
        Initialize a Plotting instance and apply the default style sheet.
        """
        # Apply custom style
        self.set_custom_styling()

    # ----------------#
    # region Methods #
    # ----------------#
    @staticmethod
    def save_plot(
        fig_handle, save_dir=None, save_name: str = "default", save_format: str = "png"
    ):
        """
        Save a Matplotlib figure to disk.

        Parameters
        ----------
        fig_handle : matplotlib.figure.Figure
            The figure object to save.
        save_dir : str or path-like, optional
            Directory in which to write the file. Created automatically if it
            does not exist. Defaults to ``None`` (current working directory).
        save_name : str, optional
            Base name for the output file (without extension for ``"png"``).
            Defaults to ``"default"``.
        save_format : {"png", "pickle"}, optional
            Output format.  ``"png"`` saves a raster image; ``"pickle"``
            serialises the figure object. Defaults to ``"png"``.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            If *save_format* is not ``"png"`` or ``"pickle"``.
        """
        Utils.make_dir(save_dir)
        if save_format == "png":
            fig_handle.savefig(os.path.join(save_dir, save_name))
        elif save_format == "pickle":
            pickle.dump(
                fig_handle, open(os.path.join(save_dir, save_name + ".fig.pkl"), "wb")
            )
        else:
            raise RuntimeError(
                "The format chosen is not compatible. Only <png> and <pickle> can be used"
            )

    @staticmethod
    def set_custom_styling():
        """
        Apply the Scarabaeus default ``rcParams`` style to all subsequent plots.

        Sets font family, sizes, grid appearance, and the default color cycle
        to the ``matplot_default_palette``.  Called automatically by
        :meth:`__init__`; can also be called standalone to reset styling after
        external ``rcParams`` changes.
        """

        plt.rcParams.update(
            {
                # Color Styling
                "axes.prop_cycle": cycler(
                    color=Plotting.color_palettes["matplot_default_palette"]
                ),
                "grid.linewidth": 0.4,
                # Font Styling
                "font.family": "serif",
                "font.size": 16,
                "axes.titlesize": 20,
                "axes.titleweight": "bold",
                "axes.labelsize": 18,
                "axes.labelweight": "bold",
                "xtick.labelsize": 10,
                "ytick.labelsize": 10,
                # Grid Styling
                "axes.grid": True,
                "grid.color": Plotting.C.guide,
                "grid.linestyle": "--",
                "grid.linewidth": 0.4,
                # Tight Layout Adjustments
                "figure.autolayout": True,
            }
        )

        plt.rc("axes", grid=True)

    @staticmethod
    def apply_scale_to_axes(ax, scale="linxy"):
        """
        Apply logarithmic or linear scaling to a Matplotlib axes object.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes on which to apply the scaling.
        scale : str, optional
            Scaling option.  One of:

            * ``"logx"``  — log x-axis, linear y-axis.
            * ``"logy"``  — linear x-axis, log y-axis.
            * ``"logxy"`` — log on both axes.
            * ``"linx"``  — linear x-axis only.
            * ``"liny"``  — linear y-axis only.
            * ``"linxy"`` — linear on both axes (default).

        Returns
        -------
        ax : matplotlib.axes.Axes
            The same axes object with the requested scale applied.

        Raises
        ------
        ValueError
            If *scale* is not one of the six recognised options.
        """
        # Validating inputs
        valid_scales = ["logx", "logy", "logxy", "linx", "liny", "linxy"]
        if scale not in valid_scales:
            raise ValueError(
                f"Invalid scale option '{scale}'. Choose from {valid_scales}."
            )

        # Scaling based on the input
        if scale == "logx":
            ax.set_xscale("log")
            ax.set_yscale("linear")
        elif scale == "logy":
            ax.set_xscale("linear")
            ax.set_yscale("log")
        elif scale == "logxy":
            ax.set_xscale("log")
            ax.set_yscale("log")
        elif scale == "linx" or scale == "linxy":
            ax.set_xscale("linear")
        elif scale == "liny":
            ax.set_yscale("linear")

        return ax

    # X-axis Offset
    @staticmethod
    def plot_with_x_offset(values: list, x_offset_flag: bool = False):
        """
        Subtract the first value from all elements to create a zero-based x-axis.

        Parameters
        ----------
        values : list
            List of x-axis values to shift.
        x_offset_flag : bool, optional
            When ``True``, subtracts ``values[0]`` from every element.
            When ``False``, returns *values* unchanged. Defaults to ``False``.

        Returns
        -------
        values : list
            The (possibly offset) list of x-axis values.
        """
        # Apply offset if the flag is True
        if x_offset_flag:
            offset = values[0]  # Subtract the first value as the offset
            values = [val - offset for val in values]
        return values

    # ----------------------#
    # region SolutionOD    #
    # ----------------------#

    # ------------------------------------------------------------------ #
    # Drawers: draw on the axes they are given; no figure, title or save #
    # ------------------------------------------------------------------ #
    _ALPHA_BY_SIGMA = {1: 0.6, 2: 0.4, 3: 0.3}

    @staticmethod
    def draw_orbit_3d(ax, positions, label=None, **line_kwargs):
        """ Draw a 3D path on ``ax``.

            Parameters
            ----------
            ax : mpl_toolkits.mplot3d.axes3d.Axes3D
                The 3D axes to draw on.
            positions : array_like
                Positions, reshaped to (N, 3).
            label : str, optional
                Legend label. Defaults to ``None``.
            **line_kwargs
                Passed to ``ax.plot`` (color, linestyle, marker, ...).

            Returns
            -------
            mpl_toolkits.mplot3d.art3d.Line3D
                The line drawn.
        """
        positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        return ax.plot(
            positions[:, 0], positions[:, 1], positions[:, 2], label=label, **line_kwargs
        )[0]

    @staticmethod
    def draw_components(axs, t, states, label=None, **line_kwargs):
        """ Draw position and velocity components against ``t``.

            Parameters
            ----------
            axs : array_like of matplotlib.axes.Axes
                Six axes, reshaped to (3, 2): rows x, y, z; columns position,
                velocity.
            t : array_like
                (N,) time axis values.
            states : array_like
                States, reshaped to (N, 6), position then velocity.
            label : str, optional
                Legend label of every line. Defaults to ``None``.
            **line_kwargs
                Passed to ``ax.plot``.

            Returns
            -------
            list of matplotlib.lines.Line2D
                The six lines drawn, in ``axs.flat`` order.
        """
        axs = np.asarray(axs).reshape(3, 2)
        states = np.asarray(states, dtype=float).reshape(-1, 6)
        lines = []
        for row in range(3):
            for col in range(2):
                lines.append(
                    axs[row, col].plot(t, states[:, 3 * col + row], label=label, **line_kwargs)[0]
                )
        return lines

    @staticmethod
    def draw_errors(
        axs,
        t,
        errors,
        sigmas=None,
        n_sigma: int = 3,
        absolute: bool = False,
        error_color=None,
        sigma_color=None,
        label: str = "Error",
        **marker_kwargs,
    ):
        """ Draw component errors with shaded sigma bands, one component per
            axes.

            Signed errors get symmetric bands (±1σ ... ±nσ). With ``absolute``,
            |error| is drawn on a log y axis over bands from 0 to kσ.

            Parameters
            ----------
            axs : array_like of matplotlib.axes.Axes
                Axes, flattened; the j-th draws column j of ``errors``. Extra axes
                are left untouched.
            t : array_like
                (N,) time axis values.
            errors : array_like
                Errors, reshaped to (N, M).
            sigmas : array_like, optional
                (N, M) one-sigma. Defaults to ``None``, no bands.
            n_sigma : int, optional
                Number of bands, 1σ to nσ. Defaults to ``3``.
            absolute : bool, optional
                Draw |error| on a log y axis, bands from 0. Defaults to ``False``.
            error_color : color, optional
                Colour of the error points. Defaults to ``None``.
            sigma_color : color, optional
                Colour of the bands. Defaults to ``None``.
            label : str, optional
                Legend label of the errors. Defaults to ``"Error"``.
            **marker_kwargs
                Style of the error points, passed to ``ax.plot``. Defaults to dots
                (``linestyle="none", marker="o", markersize=3``).

            Returns
            -------
            dict
                ``"errors"``: the error line of each axes; ``"bands"``: a list of
                PolyCollections per axes (empty without ``sigmas``).
        """
        axs = np.asarray(axs, dtype=object).ravel()
        errors = np.asarray(errors, dtype=float).reshape(len(t), -1)
        style = {"linestyle": "none", "marker": "o", "markersize": 3}
        style.update(marker_kwargs)
        out = {"errors": [], "bands": []}
        for j, ax in enumerate(axs[: errors.shape[1]]):
            bands = []
            if sigmas is not None:
                sig = np.asarray(sigmas, dtype=float).reshape(len(t), -1)[:, j]
                for level in range(1, n_sigma + 1):
                    lower = np.zeros_like(sig) if absolute else -level * sig
                    bands.append(ax.fill_between(
                        t, lower, level * sig, color=sigma_color,
                        alpha=Plotting._ALPHA_BY_SIGMA.get(level, 0.3), label=f"{level}σ",
                    ))
            y = np.abs(errors[:, j]) if absolute else errors[:, j]
            out["errors"].append(ax.plot(t, y, color=error_color, label=label, **style)[0])
            if absolute:
                ax.set_yscale("log")
            out["bands"].append(bands)
        return out

    @staticmethod
    def draw_estimates(ax, t, estimates, sigmas, n_sigma: int = 3, point_color=None, sigma_color=None, label=None):
        """ Draw estimates with ±nσ error bars and shaded bands.

            Parameters
            ----------
            ax : matplotlib.axes.Axes
                The axes to draw on.
            t : array_like
                (N,) time axis values.
            estimates : array_like
                (N,) estimates.
            sigmas : array_like
                (N,) one-sigma.
            n_sigma : int, optional
                Half-length of the error bars in sigmas, and the number of shaded
                bands (at most 3). Defaults to ``3``.
            point_color : color, optional
                Colour of the points and error bars. Defaults to ``None``.
            sigma_color : color, optional
                Colour of the bands. Defaults to ``None``.
            label : str, optional
                Legend label of the points. Defaults to ``None``, which gives
                ``"Estimate ± nσ"``.

            Returns
            -------
            bars : matplotlib.container.ErrorbarContainer
                The points and error bars.
            bands : list of matplotlib.collections.PolyCollection
                The bands, outermost first.
        """
        estimates = np.asarray(estimates, dtype=float).ravel()
        sigmas = np.asarray(sigmas, dtype=float).ravel()
        bars = ax.errorbar(
            t, estimates, yerr=n_sigma * sigmas, fmt="o", ecolor=point_color,
            color=point_color, capsize=4,
            label=label if label is not None else f"Estimate ± {n_sigma}σ",
        )
        alphas = [0.6, 0.45, 0.3]
        bands = [
            ax.fill_between(
                t, estimates - level * sigmas, estimates + level * sigmas,
                color=sigma_color, alpha=alphas[level - 1], label=f"{level}σ",
            )
            for level in range(min(n_sigma, 3), 0, -1)
        ]
        return bars, bands

    @staticmethod
    def _style_axes(ax, xlabel=None, ylabel=None, legend: bool = True):
        """Grid, minor ticks, labels and legend, as the figure functions draw them."""
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        if ax.get_yscale() != "log":
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.minorticks_on()
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(True, which="minor", linestyle="--")
        if legend:
            ax.legend(loc="upper left", framealpha=0.8)

    @staticmethod
    def _new_axes(nrows, ncols, axs=None, figsize=None, title=None):
        """``axs`` reshaped to (nrows, ncols), or a new figure's; returns (fig, axs)."""
        if axs is None:
            fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
            if title:
                fig.suptitle(title, fontweight="bold")
            return fig, axs
        axs = np.asarray(axs, dtype=object).reshape(nrows, ncols)
        return axs.flat[0].figure, axs

    # -------------------------------------------- #
    # State errors: estimate minus truth, sigmas  #
    # -------------------------------------------- #

    # -- Parameter plots: shared helpers ---------------------------------------
    # The four parameter plots read the filter's estimate history
    # (SolutionOD.estimate_history): every parameter, its estimate and its
    # sigma at each update, looked up by (name, owner) rather than by column.

    @staticmethod
    def _parameter_estimates(solution_it, epochs=None, use_smoothed=True):
        """
        The estimate history the parameter plots draw, at ``epochs`` (all
        rows when ``None``): smoothed when asked for and available.
        """
        smoothed = bool(use_smoothed and solution_it.deviation_smooth is not None)
        hist = solution_it.estimate_history(smoothed=smoothed)
        if epochs is not None:
            hist = hist.select(hist.rows(epochs))
        return hist

    @staticmethod
    def _values(value) -> np.ndarray:
        """The numbers of an ArrayWUnits or ArrayWFrame, as a 2-D float array."""
        q = getattr(value, "quantity", value)
        v = np.asarray(q.values, dtype=float)
        return v.reshape(v.shape[0], -1) if v.ndim else v.reshape(1, 1)

    @staticmethod
    def _parameter_label(hist, key) -> str:
        """``name (owner) [units]`` for a parameter of an estimate history."""
        from scarabaeus.environment.ParameterHistory import ParameterHistory

        name, owner = key
        units = getattr(getattr(hist[key], "quantity", hist[key]), "units", None)
        units_txt = f" [{units}]" if units is not None and str(units) not in ("", "None") else ""
        return f"{name} ({ParameterHistory._owner_label(owner)}){units_txt}"

    @staticmethod
    def _truth_parameter(true_trajectory, key, ets, units, size) -> np.ndarray:
        """
        A trajectory's value of parameter ``key`` at ``ets``, (N, size) in
        ``units``; NaN where it has none.

        Looked up by name and owner, then by name alone when the trajectory
        has one parameter of that name: a truth is often propagated for a
        different spacecraft object than the one estimated.
        """
        name, owner = key
        out = np.full((len(ets), size), np.nan)
        multi = true_trajectory._is_multi_leg()
        legs = (
            np.array([true_trajectory._leg_index(float(t)) for t in ets])
            if multi else np.zeros(len(ets), dtype=int)
        )
        for leg in np.unique(legs):
            rows = np.flatnonzero(legs == leg)
            hist = true_trajectory.parameter_history(int(leg) if multi else None)
            if hist is None:
                continue
            if (name, owner) in hist:
                lookup = (name, owner)
            elif hist.names().count(name) == 1:
                lookup = name
            else:
                continue
            for r in rows:
                try:
                    value = hist.at(np.array([ets[r]]), degree=true_trajectory.poly_deg)[lookup]
                except ValueError:  # outside a dynamic parameter's samples
                    continue
                q = getattr(value, "quantity", value)
                if units is not None and q.units is not None:
                    q = q.convert_to(units)
                vals = np.asarray(q.values, dtype=float).ravel()
                if vals.size == size:
                    out[r] = vals
        return out

    @staticmethod
    def _draw_leg_changes(ax, hist, t_axis):
        """Dashed lines where a sequence's estimate rows change leg."""
        if hist.legs is None:
            return
        for i in np.flatnonzero(np.diff(hist.legs) != 0):
            ax.axvline(t_axis[i + 1], color=Plotting.C.guide, linestyle="--", linewidth=0.8)

    @staticmethod
    def plot_parameters_errors(
        solution_it: SolutionOD,
        true_trajectory: Trajectory,
        epochs: EpochArray,
        n_sigma: int,
        title: str = "Parameters Errors",
        t_f: bool = True,
        use_smoothed: bool = True,
    ):
        """ Plot each parameter's estimation error and its sigma bands.

            The error is the filter's estimate after each update
            (:meth:`~scarabaeus.SolutionOD.estimate_history`) minus the truth
            trajectory's value (:meth:`~scarabaeus.Trajectory.parameter_history`),
            with the filter's own sigma of that update. Parameters are matched by
            name and owner (by name alone when the truth has a single parameter of
            that name); one the truth has no value of is skipped with a warning.
            For a sequence each parameter is one figure over all legs, blank where
            its leg does not carry it, with dashed lines at the leg changes.

            Parameters
            ----------
            solution_it : :class:`~scarabaeus.SolutionOD`
                The solution.
            true_trajectory : :class:`~scarabaeus.Trajectory`
                The truth, carrying the parameters.
            epochs : :class:`~scarabaeus.EpochArray` or None
                Update epochs to plot; ``None`` plots every row.
            n_sigma : int
                Number of sigma bands.
            title : str, optional
                Prefix of each figure's title. Defaults to ``"Parameters Errors"``.
            t_f : bool, optional
                Time axis in days relative to the last epoch; TDB seconds
                otherwise. Defaults to ``True``.
            use_smoothed : bool, optional
                Use the smoothed estimates and sigmas when available. Defaults to
                ``True``.

            Returns
            -------
            list of matplotlib.figure.Figure
                One per parameter with a truth value.
        """
        colors = Plotting.color_palettes["cu_palette"]
        sigma_color, error_color = colors[0], colors[1]

        hist = Plotting._parameter_estimates(solution_it, epochs, use_smoothed)
        ets = np.asarray(hist.epochs.et, dtype=float).ravel()
        t = (ets - ets[-1]) / 86400.0 if t_f else ets
        x_label = "Time - $t_f$ [days]" if t_f else "Time [TDB s]"

        figures = []
        for key in hist.parameters():
            est = Plotting._values(hist[key])
            sig = Plotting._values(hist.sigma(key))
            units = getattr(getattr(hist[key], "quantity", hist[key]), "units", None)
            truth = Plotting._truth_parameter(true_trajectory, key, ets, units, est.shape[1])
            if np.all(np.isnan(truth[np.isfinite(est).all(axis=1)])):
                warnings.warn(
                    f"plot_parameters_errors: the truth has no value of {key[0]}; not plotted."
                )
                continue
            err = est - truth
            size = est.shape[1]
            fig, axs = Plotting._new_axes(
                size, 1, figsize=(5, 3 * size),
                title=f"{title} - {Plotting._parameter_label(hist, key)}",
            )
            Plotting.draw_errors(
                axs, t, err, sig, n_sigma, error_color=error_color, sigma_color=sigma_color,
                linestyle="-", marker=None,
            )
            for j, ax in enumerate(axs[:, 0]):
                Plotting._draw_leg_changes(ax, hist, t)
                Plotting._style_axes(ax, x_label, f"[{j}]" if size > 1 else None)
                ax.set_xlim(np.min(t), np.max(t))
            plt.tight_layout()
            figures.append(fig)
        return figures

    @staticmethod
    def plot_parameters_errors_norm(
        solution_it: SolutionOD,
        true_trajectory: Trajectory,
        epochs: EpochArray,
        n_sigma: int,
        title: str = "Parameters errors norm",
        t_0: bool = True,
        scale: str = "linxy",
        x_offset_flag: bool = False,
        use_smoothed: bool = True,
    ):
        """ Plot the absolute estimation error of each parameter component on a
            log scale.

            The sigma bands run from 0 to kσ. Same data as
            :meth:`plot_parameters_errors`.

            Parameters
            ----------
            solution_it : :class:`~scarabaeus.SolutionOD`
                The solution.
            true_trajectory : :class:`~scarabaeus.Trajectory`
                The truth, carrying the parameters.
            epochs : :class:`~scarabaeus.EpochArray` or None
                Update epochs to plot; ``None`` plots every row.
            n_sigma : int
                Number of sigma bands.
            title : str, optional
                Prefix of each figure's title. Defaults to
                ``"Parameters errors norm"``.
            t_0 : bool, optional
                Time axis in days relative to the first epoch; TDB seconds
                otherwise. Defaults to ``True``.
            scale : str, optional
                Axis scaling, see :meth:`apply_scale_to_axes`. Defaults to
                ``"linxy"``.
            x_offset_flag : bool, optional
                Offset the time axis, see :meth:`plot_with_x_offset`. Defaults to
                ``False``.
            use_smoothed : bool, optional
                Use the smoothed estimates and sigmas when available. Defaults to
                ``True``.

            Returns
            -------
            list of matplotlib.figure.Figure
                One per parameter with a truth value.
        """
        error_color = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]

        hist = Plotting._parameter_estimates(solution_it, epochs, use_smoothed)
        ets = np.asarray(hist.epochs.et, dtype=float).ravel()
        t = (ets - ets[0]) / 86400.0 if t_0 else ets
        if x_offset_flag:
            t = np.asarray(Plotting.plot_with_x_offset(t, x_offset_flag), dtype=float)

        figures = []
        for key in hist.parameters():
            est = Plotting._values(hist[key])
            sig = Plotting._values(hist.sigma(key))
            units = getattr(getattr(hist[key], "quantity", hist[key]), "units", None)
            truth = Plotting._truth_parameter(true_trajectory, key, ets, units, est.shape[1])
            if np.all(np.isnan(truth[np.isfinite(est).all(axis=1)])):
                warnings.warn(
                    f"plot_parameters_errors_norm: the truth has no value of {key[0]}; not plotted."
                )
                continue
            err = np.abs(est - truth)
            size = est.shape[1]
            fig, axs = Plotting._new_axes(
                size, 1, figsize=(5, 3 * size),
                title=f"{title} - {Plotting._parameter_label(hist, key)}",
            )
            for ax in axs.flat:
                Plotting.apply_scale_to_axes(ax, scale)
            Plotting.draw_errors(
                axs, t, err, sig, n_sigma, absolute=True, error_color=error_color,
                sigma_color=Plotting.C.bound, linestyle="-", marker=None,
            )
            for ax in axs.flat:
                Plotting._draw_leg_changes(ax, hist, t)
                Plotting._style_axes(ax, "Time - $t_0$ [days]" if t_0 else "Time [TDB s]")
            plt.tight_layout()
            figures.append(fig)
        return figures

    # -------------------------------------------------------------- #
    # Residuals: prefits from a computed MeasurementSpec, postfits   #
    # from a SolutionOD. Both are read where they live; nothing is   #
    # copied into a new container.                                   #
    # -------------------------------------------------------------- #
    @staticmethod
    def draw_residuals(
        ax,
        t,
        residuals,
        sigmas=None,
        n_sigma: int = 3,
        outlier=None,
        point_color=None,
        sigma_color=None,
        outlier_color=None,
        label: str = None,
        band_labels: bool = True,
        **marker_kwargs,
    ):
        """ Draw residuals against ``t`` with shaded ±kσ bands.

            Parameters
            ----------
            ax : matplotlib.axes.Axes
                The axes to draw on.
            t : array_like
                (N,) time axis values.
            residuals : array_like
                (N,) residuals.
            sigmas : array_like, optional
                (N,) measurement one-sigma. Defaults to ``None``, no bands.
            n_sigma : int, optional
                Number of bands. Defaults to ``3``.
            outlier : array_like of bool, optional
                (N,) True for an edited point. Edited points are drawn as crosses in
                ``outlier_color``, labelled "Edited"; the bands cover only the kept
                points. Defaults to ``None``, every point kept.
            point_color : color, optional
                Colour of the kept points. Defaults to ``None``.
            sigma_color : color, optional
                Colour of the bands. Defaults to ``None``.
            outlier_color : color, optional
                Colour of the edited points. Defaults to the theme's grey for edited
                points (``"0.6"`` in light).
            label : str, optional
                Legend label of the kept points. Defaults to ``None``.
            band_labels : bool, optional
                Label the bands "kσ"; False when another call on the same axes
                already did, to keep the legend short. Defaults to ``True``.
            **marker_kwargs
                Style of the kept points, passed to ``ax.plot``. Defaults to dots
                (``linestyle="none", marker=".", markersize=4``).

            Returns
            -------
            dict
                ``"points"``: the kept points' line; ``"outliers"``: the edited
                points' line, or ``None``; ``"bands"``: list of PolyCollections.
        """
        if outlier_color is None:
            outlier_color = Plotting.C.edited
        t = np.asarray(t, dtype=float).ravel()
        r = np.asarray(residuals, dtype=float).ravel()
        flagged = np.zeros(t.size, dtype=bool) if outlier is None else np.asarray(outlier, dtype=bool).ravel()
        keep = ~flagged
        order = np.argsort(t[keep], kind="stable")
        out = {"points": None, "outliers": None, "bands": []}
        if sigmas is not None and np.any(keep):
            sig = np.asarray(sigmas, dtype=float).ravel()[keep][order]
            tk = t[keep][order]
            for level in range(1, n_sigma + 1):
                out["bands"].append(ax.fill_between(
                    tk, -level * sig, level * sig, color=sigma_color,
                    alpha=Plotting._ALPHA_BY_SIGMA.get(level, 0.3),
                    label=f"{level}σ" if band_labels else None,
                ))
        style = {"linestyle": "none", "marker": ".", "markersize": 4}
        style.update(marker_kwargs)
        out["points"] = ax.plot(t[keep], r[keep], color=point_color, label=label, **style)[0]
        if np.any(flagged):
            out["outliers"] = ax.plot(
                t[flagged], r[flagged], linestyle="none", marker="x", markersize=4,
                color=outlier_color, label="Edited",
            )[0]
        return out

    @staticmethod
    def plot_corner(
        samples,
        labels=None,
        mean=None,
        covariance=None,
        truths=None,
        indices=None,
        n_sigma=(1, 2, 3),
        title=None,
        **corner_kwargs,
    ):
        """
        Corner plot of posterior samples, optionally against a Gaussian.

        Every pair of dimensions gets a 2-D histogram with contours, and every
        dimension a marginal histogram, through :func:`corner.corner`. The
        contours enclose the probability a 2-D Gaussian holds within
        :math:`n` standard deviations, :math:`1 - e^{-n^2/2}`, so with
        ``covariance`` the overlaid :math:`n`-sigma ellipses coincide with them
        when the samples are Gaussian.

        Parameters
        ----------
        samples : MonteCarloSamples or array_like
            Samples, e.g. :attr:`MCMC.samples`, or an array of shape
            ``(n_samples, n_dimensions)``. The weights and labels of a
            :class:`~scarabaeus.MonteCarloSamples` are used.
        labels : sequence of str, optional
            Name of each dimension of ``samples``. Defaults to the labels of a
            :class:`~scarabaeus.MonteCarloSamples`, otherwise none.
        mean : array_like, optional
            Centre of the Gaussian overlay, shape ``(n_dimensions,)``.
            Defaults to the weighted sample mean when ``covariance`` is given.
        covariance : array_like, optional
            Covariance of the Gaussian overlay (e.g. the filter's),
            shape ``(n_dimensions, n_dimensions)``. Its ``n_sigma`` ellipses
            are drawn on the pairs and its density on the marginals. Defaults
            to no overlay.
        truths : array_like, optional
            Reference value of each dimension, marked by lines. Defaults to
            none.
        indices : sequence of int, optional
            Dimensions to plot. Defaults to all.
        n_sigma : sequence of float, optional
            Contour and ellipse levels, in standard deviations. Defaults to
            ``(1, 2, 3)``.
        title : str, optional
            Figure title. Defaults to none.
        **corner_kwargs
            Passed to :func:`corner.corner` (e.g. ``bins``, ``smooth``,
            ``show_titles``, ``quantiles``, ``fig``).

        Returns
        -------
        matplotlib.figure.Figure
            The corner plot.

        Raises
        ------
        CornerSamplesError
            If ``samples`` is not a 2-D array with at least two samples, or
            ``indices`` picks dimensions it does not have.
        CornerOverlayError
            If ``labels``, ``truths``, ``mean`` or ``covariance`` does not
            match the dimensions of ``samples``.

        Examples
        --------
        >>> solution = scb.MCMC(lsb).sample(seed=0)
        >>> fig = scb.Plotting.plot_corner(
        ...     solution.filter.samples,
        ...     covariance=lsb_solution.covariance_est[0],
        ... )
        """
        # Deferred: corner pulls in arviz, a quarter of a second to import,
        # for this plot alone
        import corner
        from scipy.stats import norm

        weights = corner_kwargs.pop("weights", None)
        if isinstance(samples, MonteCarloSamples):
            labels = samples.labels if labels is None else labels
            weights = samples.weights if weights is None else weights
            samples = samples.samples
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 2 or samples.shape[0] < 2:
            raise Plotting.CornerSamplesError(
                f"Samples must be a 2-D array with at least two samples; got shape "
                f"{samples.shape}."
            )
        n_dim = samples.shape[1]
        indices = np.arange(n_dim) if indices is None else np.asarray(indices, int)
        if indices.ndim != 1 or np.any((indices < 0) | (indices >= n_dim)):
            raise Plotting.CornerSamplesError(
                f"Indices must pick among the {n_dim} dimensions; got {indices}."
            )

        def _pick(values, name, shape):
            if values is None:
                return None
            values = np.asarray(values)
            if values.shape != shape:
                raise Plotting.CornerOverlayError(
                    f"{name} must have shape {shape}; got {values.shape}."
                )
            return values[np.ix_(indices, indices)] if values.ndim == 2 else values[
                indices
            ]

        labels = _pick(labels, "Labels", (n_dim,))
        truths = _pick(truths, "Truths", (n_dim,))
        covariance = _pick(covariance, "Covariance", (n_dim, n_dim))
        if covariance is not None and mean is None:
            w = np.full(samples.shape[0], 1.0) if weights is None else weights
            mean = np.asarray(w, dtype=float) @ samples / np.sum(w)
        mean = _pick(mean, "Mean", (n_dim,))
        samples = samples[:, indices]

        n_sigma = np.atleast_1d(np.asarray(n_sigma, dtype=float))
        fig = corner.corner(
            samples,
            weights=weights,
            labels=None if labels is None else list(labels),
            truths=None if truths is None else np.asarray(truths, dtype=float),
            levels=1.0 - np.exp(-0.5 * n_sigma**2),
            plot_datapoints=corner_kwargs.pop("plot_datapoints", False),
            **corner_kwargs,
        )

        if covariance is not None:
            covariance = np.asarray(covariance, dtype=float)
            mean = np.asarray(mean, dtype=float)
            n_plot = indices.size
            axes = np.asarray(fig.axes).reshape(n_plot, n_plot)
            overlay_color = plt.rcParams["axes.prop_cycle"].by_key()["color"][1]
            total = samples.shape[0] if weights is None else float(np.sum(weights))
            bins = corner_kwargs.get("bins", 20)
            factor = corner_kwargs.get("hist_bin_factor", 1)
            for i in range(n_plot):
                ax = axes[i, i]
                lo, hi = ax.get_xlim()
                b = bins[i] if np.ndim(bins) else bins
                f = factor[i] if np.ndim(factor) else factor
                n_bins = max(1, int(np.round(f * b)))
                x = np.linspace(lo, hi, 200)
                sigma = np.sqrt(covariance[i, i])
                ax.plot(
                    x,
                    total * (hi - lo) / n_bins * norm.pdf(x, mean[i], sigma),
                    color=overlay_color,
                )
                for j in range(i):
                    Plotting._draw_covariance_ellipses(
                        axes[i, j], mean[[j, i]], covariance[np.ix_([j, i], [j, i])],
                        n_sigma, color=overlay_color, linestyle="--",
                    )

        if title is not None:
            fig.suptitle(title, fontweight="bold")
        return fig

    @staticmethod
    def _draw_covariance_ellipses(ax, mean, covariance, n_sigma, color=None, **kwargs):
        """ Draw the ``n``-sigma ellipses of a 2-D Gaussian on ``ax``.

            The ``n``-sigma ellipse is the curve at Mahalanobis distance ``n``
            from the mean, which encloses a probability of
            :math:`1 - e^{-n^2/2}` in two dimensions.

            Parameters
            ----------
            ax : matplotlib.axes.Axes
                The axes; x is the first dimension, y the second.
            mean : array_like
                The centre, shape ``(2,)``.
            covariance : array_like
                The covariance, shape ``(2, 2)``.
            n_sigma : sequence of float
                The levels, in standard deviations.
            color : color, optional
                Ellipse color. Defaults to ``None``, matplotlib's default.
            **kwargs
                Passed to :class:`matplotlib.patches.Ellipse`.
        """
        # Principal axes: eigenvectors, half-lengths the square roots of the
        # eigenvalues (clipped, as round-off can make a tiny one negative)
        eigvals, eigvecs = np.linalg.eigh(np.asarray(covariance, dtype=float))
        eigvals = np.clip(eigvals, 0.0, None)
        # eigh sorts ascending, so the major axis is the second eigenvector
        angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
        for n in np.atleast_1d(n_sigma):
            ax.add_patch(
                Ellipse(
                    (mean[0], mean[1]),
                    width=2.0 * n * np.sqrt(eigvals[1]),
                    height=2.0 * n * np.sqrt(eigvals[0]),
                    angle=angle,
                    fill=False,
                    color=color,
                    **kwargs,
                )
            )

    # ------------------------------------------- #
    # Covariance: sigmas, traces, corner plots   #
    # ------------------------------------------- #

    # Axis names of the 3-vector components
    _VECTOR_AXES = {"position": ("x", "y", "z"), "velocity": ("vx", "vy", "vz")}

    @staticmethod
    def _covariance_source(source, use_smoothed: bool = True):
        """ The :class:`~scarabaeus.EstimateHistory` behind a covariance plot.

            An estimate history is used as given. For a solution, its
            smoothed history when asked for and available, else the filtered
            one.
        """
        from scarabaeus.orbitDetermination.EstimateHistory import EstimateHistory

        if isinstance(source, EstimateHistory):
            return source
        if hasattr(source, "estimate_history"):
            smoothed = bool(use_smoothed and getattr(source, "deviation_smooth", None) is not None)
            return source.estimate_history(smoothed=smoothed)
        raise TypeError(
            f"Expected a SolutionOD or an EstimateHistory, got {type(source).__name__}."
        )

    @staticmethod
    def _component_units(hist, key):
        """The units of a component of an estimate history, or ``None``."""
        value = hist[key]
        return getattr(getattr(value, "quantity", value), "units", None)

    @staticmethod
    def _units_text(units, power: int = 1) -> str:
        """`` [units]`` (raised to ``power``) for an axis label; empty when unitless."""
        if units is None or str(units) in ("", "None", "unitless"):
            return ""
        return f" [{units if power == 1 else units ** power}]"

    @staticmethod
    def _estimate_component_labels(hist, keys) -> list:
        """ One label per scalar component of ``keys``, e.g. ``position x``.

            The owner is added when two of the keys share a name.
        """
        from scarabaeus.environment.ParameterHistory import ParameterHistory

        names = [k[0] if isinstance(k, tuple) else k for k in keys]
        labels = []
        for key, name in zip(keys, names):
            owner = hist.owner(key)
            # Name the owner only where the name alone is ambiguous
            base = name if names.count(name) == 1 else f"{name} ({ParameterHistory._owner_label(owner)})"
            size = Plotting._values(hist[key]).shape[1]
            # x, y, z for a 3-vector: named for position and velocity, plain
            # for any other value with a frame (e.g. a delta-v)
            axes = None
            if size == 3:
                has_frame = getattr(hist[key], "frame", None) is not None
                axes = Plotting._VECTOR_AXES.get(name, ("x", "y", "z") if has_frame else None)
            if axes is not None:
                labels += [f"{base} {a}" for a in axes]
            elif size == 1:
                labels.append(base)
            else:
                labels += [f"{base}[{j}]" for j in range(size)]
        return labels

    @staticmethod
    def _estimate_time_axis(hist, t_0: bool):
        """The x values and label of a plot against the estimate rows' epochs."""
        ets = np.asarray(hist.epochs.to(sys="TDB").et, dtype=float).ravel()
        if t_0:
            return (ets - ets[0]) / 86400.0, "Time - $t_0$ [days]"
        return ets, "Time [TDB s]"

    @staticmethod
    def _log_axis_spans_a_decade(ax):
        """ Widen a log y axis to at least one decade about its data.

            Over less than a decade matplotlib labels the minor ticks, with as
            many digits as it takes to tell them apart (``3.53151e2``), which
            is unreadable for a nearly constant sigma.
        """
        if ax.get_yscale() != "log":
            return
        data = np.concatenate([np.asarray(line.get_ydata(), dtype=float).ravel() for line in ax.get_lines()] or [[]])
        data = data[np.isfinite(data) & (data > 0)]
        if data.size == 0:
            return
        lo, hi = data.min(), data.max()
        if hi / lo < 10.0:
            # Centre the decade on the data, geometrically
            mid = np.sqrt(lo * hi)
            ax.set_ylim(mid / np.sqrt(10.0), mid * np.sqrt(10.0))

    @staticmethod
    def _finish_time_figure(fig):
        """Tight layout, keeping room for the suptitle on a tall figure."""
        fig.tight_layout()
        # The title a fixed distance from the top edge, the axes below it
        height = fig.get_figheight()
        if fig._suptitle is not None:
            fig._suptitle.set_y(1.0 - 0.15 / height)
            fig._suptitle.set_va("top")
        fig.subplots_adjust(top=1.0 - 0.65 / height)

    @staticmethod
    def plot_covariance_history(
        source,
        keys=None,
        n_sigma: float = 1,
        yscale: str = "log",
        use_smoothed: bool = True,
        t_0: bool = True,
        title: str = "Covariance History",
        axs=None,
        label: str = None,
    ):
        """ Plot the sigmas of state components against time.

            One panel per component, with one line per scalar element (x, y,
            z for a position): ``n_sigma`` times the square root of the
            covariance diagonal at every row of the estimate history. A
            sequence's leg changes are marked by dashed lines.

            Parameters
            ----------
            source : :class:`~scarabaeus.SolutionOD` or :class:`~scarabaeus.EstimateHistory`
                The covariance history. A solution gives its
                :meth:`~scarabaeus.SolutionOD.estimate_history`.
            keys : sequence, optional
                Components to plot, each a name or ``(name, owner)`` as for
                :meth:`EstimateHistory.__getitem__ <scarabaeus.EstimateHistory.__getitem__>`.
                Defaults to ``None``, every component.
            n_sigma : float, optional
                Multiple of the sigma plotted. Defaults to ``1``.
            yscale : str, optional
                ``"log"`` or ``"linear"``. Defaults to ``"log"``.
            use_smoothed : bool, optional
                For a solution, use the smoothed covariances when available.
                Defaults to ``True``.
            t_0 : bool, optional
                Time axis in days from the first row; TDB seconds otherwise.
                Defaults to ``True``.
            title : str, optional
                Figure title. Defaults to ``"Covariance History"``.
            axs : array_like of matplotlib.axes.Axes, optional
                One axes per component, to draw into (e.g. to overlay two
                solutions). Defaults to ``None``, a new figure.
            label : str, optional
                Prefix of the legend entries, e.g. a solution's name. Defaults
                to ``None``.

            Returns
            -------
            matplotlib.figure.Figure
                The figure.

            Raises
            ------
            ValueError
                If ``yscale`` is not ``"log"`` or ``"linear"``, or no
                covariance history was stored.

            Examples
            --------
            .. code-block:: python

                Plotting.plot_covariance_history(solution, keys=["position", "velocity"])
                Plotting.plot_covariance_history(solution, keys=[("eta_srp", sc)], yscale="linear")
        """
        if yscale not in ("log", "linear"):
            raise ValueError(f"yscale must be 'log' or 'linear', got {yscale!r}.")
        hist = Plotting._covariance_source(source, use_smoothed)
        keys = list(hist.keys()) if keys is None else list(keys)
        t, xlabel = Plotting._estimate_time_axis(hist, t_0)

        new_figure = axs is None
        fig, axs = Plotting._new_axes(
            len(keys), 1, axs=axs, figsize=(10, max(4.0, 3.2 * len(keys))), title=title
        )
        for key, ax in zip(keys, axs[:, 0]):
            sig = n_sigma * Plotting._values(hist.sigma(key))
            names = Plotting._estimate_component_labels(hist, [key])
            for j in range(sig.shape[1]):
                # Elements without a covariance (NaN) leave a gap
                ax.plot(t, sig[:, j], label=names[j] if label is None else f"{label}: {names[j]}")
            ax.set_yscale(yscale)
            Plotting._log_axis_spans_a_decade(ax)
            Plotting._draw_leg_changes(ax, hist, t)
            sigma_txt = r"$\sigma$" if n_sigma == 1 else rf"${n_sigma:g}\sigma$"
            Plotting._style_axes(
                ax, xlabel,
                f"{sigma_txt}{Plotting._units_text(Plotting._component_units(hist, key))}",
                legend=False,
            )
            # Legend outside the data, where it can't hide a curve
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.8)
        if new_figure:
            Plotting._finish_time_figure(fig)
        return fig

    @staticmethod
    def plot_covariance_trace(
        source,
        blocks=("position", "velocity"),
        sqrt: bool = False,
        yscale: str = "log",
        use_smoothed: bool = True,
        t_0: bool = True,
        title: str = "Covariance Trace",
        axs=None,
        label: str = None,
    ):
        """ Plot the trace of covariance blocks against time.

            One panel per block. A block's trace is the sum of the variances
            of its scalar elements: :math:`\\mathrm{tr}(P_{rr})` for the
            position block. On a row that does not carry some of a block's
            components (a sequence's other legs), the trace is over the
            ones it carries. With ``sqrt`` the square root is plotted instead,
            the root-sum-square sigma, in the components' own units.

            Parameters
            ----------
            source : :class:`~scarabaeus.SolutionOD` or :class:`~scarabaeus.EstimateHistory`
                The covariance history. A solution gives its
                :meth:`~scarabaeus.SolutionOD.estimate_history`.
            blocks : sequence, optional
                The blocks, one panel each. Each is a component (a name or
                ``(name, owner)``), a list of components traced together, or
                ``"all"`` for the whole covariance. Defaults to
                ``("position", "velocity")``.
            sqrt : bool, optional
                Plot the square root of the trace. Defaults to ``False``.
            yscale : str, optional
                ``"log"`` or ``"linear"``. Defaults to ``"log"``.
            use_smoothed : bool, optional
                For a solution, use the smoothed covariances when available.
                Defaults to ``True``.
            t_0 : bool, optional
                Time axis in days from the first row; TDB seconds otherwise.
                Defaults to ``True``.
            title : str, optional
                Figure title. Defaults to ``"Covariance Trace"``.
            axs : array_like of matplotlib.axes.Axes, optional
                One axes per block, to draw into. Defaults to ``None``, a new
                figure.
            label : str, optional
                Legend entry of each line, e.g. a solution's name. Defaults to
                ``None``, the block's name.

            Returns
            -------
            matplotlib.figure.Figure
                The figure.

            Raises
            ------
            ValueError
                If ``yscale`` is not ``"log"`` or ``"linear"``, or no
                covariance history was stored.

            Warns
            -----
            UserWarning
                If a block mixes components in different units: its trace
                adds unlike quantities and is labelled ``[mixed units]``.

            Examples
            --------
            .. code-block:: python

                Plotting.plot_covariance_trace(solution)                     # position, velocity
                Plotting.plot_covariance_trace(solution, blocks=[["position", "velocity"]], sqrt=True)
        """
        import warnings

        if yscale not in ("log", "linear"):
            raise ValueError(f"yscale must be 'log' or 'linear', got {yscale!r}.")
        hist = Plotting._covariance_source(source, use_smoothed)
        t, xlabel = Plotting._estimate_time_axis(hist, t_0)

        # Each block as a list of components
        resolved = []
        for block in blocks:
            if isinstance(block, str) and block == "all":
                resolved.append(("all", list(hist.keys())))
            elif isinstance(block, (list, set)):
                resolved.append((" + ".join(map(str, block)), list(block)))
            else:
                resolved.append((block if isinstance(block, str) else str(block[0]), [block]))

        new_figure = axs is None
        fig, axs = Plotting._new_axes(
            len(resolved), 1, axs=axs, figsize=(10, max(4.0, 3.2 * len(resolved))), title=title
        )
        for (name, keys), ax in zip(resolved, axs[:, 0]):
            # The trace of a block is the sum of its components' traces. A
            # component a row does not carry (NaN, a sequence's other legs)
            # adds nothing; a row carrying none of them stays NaN.
            traces = np.array([np.trace(hist.covariance(k), axis1=1, axis2=2) for k in keys])
            trace = np.where(np.isnan(traces).all(axis=0), np.nan, np.nansum(traces, axis=0))
            values = np.sqrt(trace) if sqrt else trace

            # One unit for the label, if the components share it
            units = {str(Plotting._component_units(hist, k)) for k in keys}
            if len(units) == 1:
                units_txt = Plotting._units_text(
                    Plotting._component_units(hist, keys[0]), 1 if sqrt else 2
                )
            else:
                warnings.warn(
                    f"Block '{name}' mixes units ({', '.join(sorted(units))}): its trace "
                    "adds unlike quantities.", UserWarning, stacklevel=2,
                )
                units_txt = " [mixed units]"

            ax.plot(t, values, label=name if label is None else label)
            ax.set_yscale(yscale)
            Plotting._log_axis_spans_a_decade(ax)
            Plotting._draw_leg_changes(ax, hist, t)
            quantity = r"$\sqrt{\mathrm{tr}\,P}$" if sqrt else r"$\mathrm{tr}\,P$"
            Plotting._style_axes(ax, xlabel, f"{quantity}{units_txt}", legend=False)
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.8)
        if new_figure:
            Plotting._finish_time_figure(fig)
        return fig

    # endregion SolutionOD #
    # ----------------------#

    # ------------------#
    # region BPlane    #
    # ------------------#

    # endregion BPlane #
    # ------------------#

    # --------------------#
    # region FilterOD    #
    # --------------------#

    # endregion FilterOD #
    # --------------------#

    # -----------------#
    # region Desat    #
    # -----------------#
    @staticmethod
    def plot_scenario_param(
        scenario: ScenarioSetup,
        scale: str = "linxy",
        x_offset_flag: bool = False,
    ):
        """
        Plots the scenario paramters

        :param scenario: The ScenarioSetup object.
        :type scenario: ScenarioSetup

        :param title: Title of the plot.
        :type title: str

        :param scale: Scale type for plots.
        :type scale: str, optional

        :param x_offset_flag: If True, apply x-axis offset.
        :type x_offset_flag: bool, optional

        :returns: None
        :rtype: None

        """
        # Initialize
        total_positions = scenario.total_position.quantity.values
        total_velocities = scenario.total_velocity.quantity.values
        total_ets = scenario.total_epochsTDB.times.values

        # Apply x_axis offset
        if x_offset_flag:
            total_ets = Plotting.plot_with_x_offset(total_ets, x_offset_flag)
        # Plotting position and velocitu
        _, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(6, 8))
        # Apply Scaling
        ax1 = Plotting.apply_scale_to_axes(ax1, scale)
        ax1.plot(total_ets, total_positions)
        ax1.set_xlabel(f"Time [{scenario.total_epochsTDB.times.units}]")
        ax1.set_ylabel("Position [km]")
        # Apply Scaling
        ax2 = Plotting.apply_scale_to_axes(ax2, scale)
        ax2.plot(total_ets, total_velocities)
        ax2.set_xlabel(f"Time [{scenario.total_epochsTDB.times.units}]")
        ax2.set_ylabel("Velocity [km/sec]")
        # Apply Scaling
        ax3 = Plotting.apply_scale_to_axes(ax3, scale)
        ax3.plot(total_ets, total_ets)
        ax3.set_xlabel(f"Time [{scenario.total_epochsTDB.times.units}]")
        ax3.set_ylabel(f"ETS [{scenario.total_epochsTDB.times.units}]")
        plt.tight_layout()
        plt.show()
        pass

    # endregion Desat #
    # -----------------#

    # ------------------------#
    # region Standardized    #
    # ------------------------#

    # standardized single trajectory plot (3D)
    @staticmethod
    def plot_orbit_3d(
        positions,
        title: str = "3D Trajectory",
        origin=None,
        units: str = "km",
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
        ax=None,
    ):
        """
        Method for plotting a single 3D trajectory

        :param positions: object position in X,Y,Z coordinates (no frame assuemd).
        :type positions: np.array(N,3)

        :param origin: Name of the origin. When given, an x labelled with it is drawn at (0, 0, 0). Defaults to None.
        :type origin: str

        :param title: Title of plot. Defaults to "3D Trajectory".
        :type title: str

        :param units: Units to use in the X,Y,Z labels. Defaults to "km".
        :type units: str

        :param show: Option to show plot. Defaults to False.
        :type show: bool

        :param save_dir: Save directory. Defaults to None.
        :type save_dir: str

        :param save_name: Figure saving name. Defaults to None.
        :type save_name: str

        :param save_format: Figure saving format. Can be "pickle" or "png". Defaults to None.
        :type save_format: str

        :param ax: 3D axes to draw on. Defaults to None, a new figure.

        :return: Matplotlib figure object (that of ``ax`` when given).
        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")
        fig = ax.figure
        Plotting.draw_orbit_3d(ax, positions)
        if origin is not None:
            ax.plot(0, 0, 0, marker="x", label="Origin: {0}".format(origin))
        ax.set_xlabel("X [{0}]".format(units))
        ax.set_ylabel("Y [{0}]".format(units))
        ax.set_zlabel("Z [{0}]".format(units))
        ax.set_title(title, fontweight="bold")
        ax.legend()
        fig.tight_layout()
        ax.axis("equal")

        if save_name is not None:
            Plotting.save_plot(
                fig, save_dir=save_dir, save_name=save_name, save_format=save_format
            )

        if show:
            plt.show()

        return fig

    # Standardized multiple trajectories plot (3D)
    @staticmethod
    def plot_multiple_orbits_3d(
        positions_list,
        labels=None,
        origin=None,
        title: str = "@Sun, J2000",
        units: str = "km",
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
        line_styles=None,
        colors=None,
        markers=None,
        view_xy_plane: bool = True,  # New parameter to control view of the XY plane
        ax=None,
    ):
        """
        Method for plotting multiple 3D trajectories, with default view as XY-plane.

        :param positions_list: list of several objects positions in X,Y,Z coordinates.
        :type positions_list: list

        :param labels: list of several objects labels. Defaults to None.
        :type labels: list

        :param origin: Name of the origin. When given, a dot labelled with it is drawn at (0, 0, 0). Defaults to None.
        :type origin: str

        :param title: Title of plot. Defaults to "@Sun, J2000".
        :type title: str

        :param units: Units to use in the X,Y,Z labels. Defaults to "km".
        :type units: str

        :param show: Option to show plot. Defaults to False.
        :type show: bool

        :param save_dir: Save directory. Defaults to None.
        :type save_dir: str

        :param save_name: Figure saving name. Defaults to None.
        :type save_name: str

        :param save_format: Figure saving format. Defaults to None.
        :type save_format: str

        :param line_styles: List of line styles for each orbit. Defaults to solid lines.
        :type line_styles: list

        :param colors: List of colors for each orbit. Defaults to default matplotlib colors.
        :type colors: list

        :param markers: List of markers for each orbit. Defaults to None (no markers).
        :type markers: list

        :param view_xy_plane: Boolean to set the default view to XY-plane. Defaults to True.
        :type view_xy_plane: bool

        :param ax: 3D axes to draw on. Defaults to None, a new figure.

        :return: Matplotlib figure object (that of ``ax`` when given).
        """
        if ax is None:
            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, projection="3d")
        fig = ax.figure
        for i, positions in enumerate(positions_list):
            Plotting.draw_orbit_3d(
                ax,
                positions,
                label=labels[i] if labels is not None else f"Object {i+1}",
                linestyle=line_styles[i] if line_styles is not None else "-",
                color=colors[i] if colors is not None else None,
                marker=markers[i] if markers is not None else None,
            )

        # Optionally mark the origin
        if origin is not None:
            ax.scatter(0, 0, 0, color=Plotting.C.bound, marker=".", s=100, label=origin)

        # Set axis labels with units
        ax.set_xlabel(f"X [{units}]")
        ax.set_ylabel(f"Y [{units}]")
        ax.set_zlabel(f"Z [{units}]")
        ax.set_title(title)

        # Set the default view to XY-plane (top-down view)
        if view_xy_plane:
            ax.view_init(elev=90, azim=-90)
            # Hide the z-axis when viewing from above
            ax.zaxis.line.set_lw(0.0)
            ax.set_zticks([])  # Remove z-axis ticks
            ax.zaxis.label.set_visible(False)  # Hide z-axis label

        # Add a grid and legend
        ax.grid(True)
        ax.legend(loc="center right")

        # Adjust layout
        # plt.tight_layout()

        # Optionally save the figure
        if save_name is not None and save_dir is not None and save_format is not None:
            file_path = f"{save_dir}/{save_name}.{save_format}"
            fig.savefig(file_path, format=save_format)
            print(f"Plot saved to {file_path}")

        # Show plot if specified
        if show:
            plt.show()

        return fig

    # ---------------------------------------------------------------- #
    # Trajectories re-expressed about any SPICE origin and in any frame #
    # ---------------------------------------------------------------- #
    @staticmethod
    def _state_array_history(state_arrays):
        """
        (ets, states, origins, frames) from a StateArray history or a list of
        single-epoch StateArrays (as returned by ``SolutionOD.propagate_state``).
        Uses the first position and velocity entries in the state, converted to
        km and km/s.
        """
        from scarabaeus import SpiceManager

        km, kms = SpiceManager._spc_pos_units, SpiceManager._spc_vel_units

        if not isinstance(state_arrays, (list, tuple)):
            state_arrays = [state_arrays]

        ets, states, origins, frames = [], [], [], []
        for sa in state_arrays:
            entries = {}
            for name, _size, _est, _dyn, _body, vals in sa.state:
                if name in ("position", "velocity") and name not in entries:
                    entries[name] = vals
            if "position" not in entries or "velocity" not in entries:
                raise ValueError("StateArray has no position/velocity entries to plot.")
            pos = np.asarray(entries["position"].quantity.convert_to(km).values, dtype=float).reshape(-1, 3)
            vel = np.asarray(entries["velocity"].quantity.convert_to(kms).values, dtype=float).reshape(-1, 3)
            sa_ets = SpiceManager._epochs_to_ets(sa.epoch)
            ets.append(sa_ets)
            states.append(np.hstack([pos, vel]))
            origins += [sa.origin] * len(sa_ets)
            frames += [entries["position"].frame] * len(sa_ets)

        return np.concatenate(ets), np.vstack(states), origins, frames

    @staticmethod
    def get_states_in_frame(source, epochs=None, origin: str = "SUN", frame: str = "J2000"):
        """ Cartesian states of a trajectory about any SPICE origin and in any
            SPICE frame.

            Body-fixed and user-defined frames are accepted.

            Parameters
            ----------
            source : object
                What to evaluate. One of:

                * :class:`~scarabaeus.Trajectory`: its stored samples when
                  ``epochs`` is None, otherwise its SPK (see
                  :meth:`~scarabaeus.Trajectory.get_states`).
                * :class:`~scarabaeus.SolutionOD`: the post-fit state from
                  :meth:`~scarabaeus.SolutionOD.propagate_state`; ``epochs``
                  defaults to the filter trajectory's epochs.
                * :class:`~scarabaeus.StateArray` (a propagated history) or a list
                  of them, at their own epochs only.
                * A SPICE body name or id, or any object with ``spice_id``; needs
                  ``epochs``.
                * A ``(states, epochs, src_origin, src_frame)`` tuple, with states
                  (N, 6) or (N, 3) in km and km/s, at its own epochs only.
            epochs : :class:`~scarabaeus.EpochArray` or array_like, optional
                Epochs, or TDB seconds past J2000. Defaults to ``None``, the
                source's own.
            origin : str, optional
                SPICE name of the new origin. Defaults to ``"SUN"``.
            frame : str, optional
                SPICE name of the new frame. Defaults to ``"J2000"``.

            Returns
            -------
            ets : numpy.ndarray
                (N,) epochs, TDB seconds past J2000.
            states : numpy.ndarray
                (N, 6) states in km and km/s, or (N, 3) positions for a
                positions-only tuple source.

            Raises
            ------
            ValueError
                If ``epochs`` differ from a tuple or StateArray source's own, a
                SPICE body is given without ``epochs``, or a StateArray has no
                position and velocity.
        """
        from scarabaeus import SpiceManager

        ets = None if epochs is None else SpiceManager._epochs_to_ets(epochs)

        if isinstance(source, tuple):
            states, src_ets, src_origin, src_frame = source
            src_ets = SpiceManager._epochs_to_ets(src_ets)
            if ets is not None and not np.array_equal(ets, src_ets):
                raise ValueError("Array sources are only evaluated at their own epochs.")
            return src_ets, SpiceManager.transform_states(
                src_ets, states, src_origin, src_frame, origin, frame
            )

        if isinstance(source, SolutionOD):
            if ets is None:
                ets = SpiceManager._epochs_to_ets(source.filter.trajectory.epoch)
            source = source.propagate_state(EpochArray(ets, sys="TDB"))
            ets = None

        if isinstance(source, Trajectory):
            out_epochs, position, velocity = source.get_states(ets, frame=frame, origin=origin)
            return SpiceManager._epochs_to_ets(out_epochs), np.hstack(
                [position.quantity.values, velocity.quantity.values]
            )

        if isinstance(source, list) or hasattr(source, "state_definition"):
            src_ets, states, origins, frames = Plotting._state_array_history(source)
            if ets is not None and not np.array_equal(ets, src_ets):
                raise ValueError("StateArray sources are only evaluated at their own epochs.")
            return src_ets, SpiceManager.transform_states(
                src_ets, states, origins, frames, origin, frame
            )

        # SPICE body: one vectorized query
        if ets is None:
            raise ValueError("epochs are required for a SPICE body source.")
        return ets, SpiceManager.get_states(source, ets, frame, origin).values

    @staticmethod
    def plot_trajectory_3d(
        sources,
        epochs=None,
        origin: str = "SUN",
        frame: str = "J2000",
        labels=None,
        bodies=None,
        title: str = None,
        **kwargs,
    ):
        """ Plot one or more trajectories in 3D about any SPICE origin and in
            any SPICE frame.

            Each source is converted with :meth:`get_states_in_frame` and the figure
            is drawn by :meth:`plot_multiple_orbits_3d`.

            Parameters
            ----------
            sources : object or list
                One source or a list of them; see :meth:`get_states_in_frame` for
                the accepted types.
            epochs : :class:`~scarabaeus.EpochArray` or array_like, optional
                Epochs, or TDB seconds, applied to every source. Defaults to
                ``None``, each source's own.
            origin : str, optional
                SPICE name of the plot origin. Defaults to ``"SUN"``.
            frame : str, optional
                SPICE name of the plot frame. Defaults to ``"J2000"``.
            labels : list of str, optional
                One label per source. Defaults to ``None``: "Object 1", ...
            bodies : list, optional
                SPICE bodies (e.g. ``["EARTH", "MARS"]``) drawn over the span of
                the sources, in the same origin and frame. Defaults to ``None``.
            title : str, optional
                Defaults to ``None``: ``"@<origin>, <frame>"``.
            **kwargs
                Passed to :meth:`plot_multiple_orbits_3d` (units, show, save_dir,
                save_name, save_format, line_styles, colors, markers,
                view_xy_plane, ax). Style lists cover the sources, then the bodies.
                Pass ``ax=`` to draw on existing 3D axes.

            Returns
            -------
            matplotlib.figure.Figure
                The figure.
        """
        from scarabaeus import SpiceManager

        if not isinstance(sources, list):
            sources = [sources]
        labels = list(labels) if labels is not None else [
            f"Object {i + 1}" for i in range(len(sources))
        ]

        positions_list, all_ets = [], []
        for src in sources:
            ets, states = Plotting.get_states_in_frame(src, epochs, origin, frame)
            positions_list.append(states[:, :3])
            all_ets.append(ets)

        if bodies:
            span = np.linspace(
                min(e.min() for e in all_ets), max(e.max() for e in all_ets), 500
            )
            for body in bodies:
                _, states = Plotting.get_states_in_frame(body, span, origin, frame)
                positions_list.append(states[:, :3])
                labels.append(SpiceManager._naif_name(body))

        return Plotting.plot_multiple_orbits_3d(
            positions_list,
            labels=labels,
            origin=origin,
            title=title if title is not None else f"@{origin}, {frame}",
            **kwargs,
        )

    @staticmethod
    def plot_state_components(
        sources,
        epochs=None,
        origin: str = "SUN",
        frame: str = "J2000",
        labels=None,
        title: str = None,
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
        scale: str = "linxy",
        axs=None,
    ):
        """ Plot position and velocity components of one or more trajectories
            about any SPICE origin and in any SPICE frame.

            The time axis is seconds from the earliest epoch of all sources. The
            first source is drawn by :meth:`plot_position_velocity`; the rest are
            overlaid on its axes.

            Parameters
            ----------
            sources : object or list
                One source or a list of them; see :meth:`get_states_in_frame` for
                the accepted types.
            epochs : :class:`~scarabaeus.EpochArray` or array_like, optional
                Epochs, or TDB seconds, applied to every source. Defaults to
                ``None``, each source's own.
            origin : str, optional
                SPICE name of the origin. Defaults to ``"SUN"``.
            frame : str, optional
                SPICE name of the frame. Defaults to ``"J2000"``.
            labels : list of str, optional
                One label per source; a figure legend is drawn when given. Defaults
                to ``None``.
            title : str, optional
                Defaults to ``None``: ``"@<origin>, <frame>"``.
            show : bool, optional
                Show the figure. Defaults to ``False``.
            save_dir : str, optional
                Save directory. Defaults to ``None``.
            save_name : str, optional
                Save name; the figure is saved when given. Defaults to ``None``.
            save_format : str, optional
                Save format, see :meth:`save_plot`. Defaults to ``None``.
            scale : str, optional
                Axis scaling, see :meth:`apply_scale_to_axes`. Defaults to
                ``"linxy"``.
            axs : array_like of matplotlib.axes.Axes, optional
                (3, 2) axes to draw on: rows x, y, z; columns position, velocity.
                Defaults to ``None``, a new figure.

            Returns
            -------
            matplotlib.figure.Figure
                The figure (that of ``axs`` when given).

            Raises
            ------
            ValueError
                If a source gives positions only.
        """
        if not isinstance(sources, list):
            sources = [sources]

        evaluated = [
            Plotting.get_states_in_frame(src, epochs, origin, frame) for src in sources
        ]
        for _, states in evaluated:
            if states.shape[1] != 6:
                raise ValueError("plot_state_components needs position and velocity.")
        t0 = min(ets.min() for ets, _ in evaluated)

        ets, states = evaluated[0]
        fig = Plotting.plot_position_velocity(
            states,
            times=ets - t0,
            title=title if title is not None else f"@{origin}, {frame}",
            scale=scale,
            axs=axs,
        )
        axs = np.asarray(fig.axes if axs is None else axs, dtype=object).reshape(3, 2)
        lines = [axs[0, 0].lines[-1]]
        for ets, states in evaluated[1:]:
            lines.append(Plotting.draw_components(axs, ets - t0, states)[0])

        if labels is not None:
            fig.legend(lines, labels, loc="upper right")

        if save_name is not None:
            Plotting.save_plot(
                fig, save_dir=save_dir, save_name=save_name, save_format=save_format
            )
        if show:
            plt.show()

        return fig

    # standarized pos-vel plot
    @staticmethod
    def plot_position_velocity(
        data,
        times=None,
        title: str = "Pos-Vel",
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
        scale: str = "linxy",
        x_offset_flag: bool = False,
        axs=None,
    ):
        """
        Method to plot the position-velocity as function of time.

        :param data: Array of the state vector made by position and velocity
        :type data: np.array(n,6)

        :param times: Time values. Defaults to None, the sample indices.
        :type times: np.array()

        :param title: Title of plot. Defaults to "Pos-Vel".
        :type title: str

        :param show: Option to show plot. Defaults to False.
        :type show: bool

        :param save_dir: Save directory. Defaults to None.
        :type save_dir: str

        :param save_name: Figure saving name. Defaults to None.
        :type save_name: str

        :param save_format: Figure saving format. Can be "pickle" or "png". Defaults to None.
        :type save_format: str

        :param scale: Axis scaling, see :meth:`apply_scale_to_axes`. Defaults to "linxy".
        :type scale: str

        :param x_offset_flag: Offset the time axis, see :meth:`plot_with_x_offset`. Defaults to False.
        :type x_offset_flag: bool

        :param axs: (3, 2) axes to draw on (rows x, y, z; columns position,
            velocity). Defaults to None, a new figure.

        :return: Matplotlib figure object (that of ``axs`` when given).
        """

        if times is None:
            times = np.arange(len(data))
        fig, axs = Plotting._new_axes(3, 2, axs, figsize=(8, 8), title=title)

        for ax in axs.flat:
            Plotting.apply_scale_to_axes(ax, scale)
        if x_offset_flag:
            times = Plotting.plot_with_x_offset(times, x_offset_flag)

        Plotting.draw_components(axs, times, data)
        ylabels = ["x [km]", r"$\dot{x}$ [km/s]", "y [km]", r"$\dot{y}$ [km/s]",
                   "z [km]", r"$\dot{z}$ [km/s]"]
        for ax, ylabel in zip(axs.flat, ylabels):
            ax.xaxis.set_minor_locator(mticker.AutoMinorLocator())
            ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs="auto"))
            ax.minorticks_on()
            ax.set_xlabel("Time [s]")
            ax.set_ylabel(ylabel)
            ax.grid(True, which="minor", linestyle="--")

        if save_name is not None:
            Plotting.save_plot(
                fig, save_dir=save_dir, save_name=save_name, save_format=save_format
            )

        if show:
            plt.show()

        return fig

    # standarized measurement plot (opnav)
    @staticmethod
    def plot_opnav_measurements(
        opnav_measurements,
        title: str = "Opnav Measurements",
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
        scale: str = "linxy",
        x_offset_flag: bool = False,
    ):
        """
        Method to plot opnav measurements as function of time.

        :param opnav_measurements: Dictionary of the measurement, generated from the MeasurementDataSet
        :type opnav_measurements: list[EpochArray,np.array,ArrayWFrame]


        :param title: Title of plot. Defaults to None.
        :type title: str

        :param show: Option to show plot. Defaults to False.
        :type show: bool

        :param save_dir: Save directory. Defaults to None.
        :type save_dir: str

        :param save_name: Figure saving name. Defaults to None.
        :type save_name: str

        :param save_format: Figure saving format. Can be "pickle" or "png". Defaults to None.
        :type save_format: str

        :param scale: Scaling option ['logx', 'logy', 'logxy', 'linx', 'liny', 'linxy']
        :type scale: str

        :param x_offset_flag: Offset value for X axis
        :type x_offset_flag: bool

        """
        Plotting.set_custom_styling()

        # Extract measurement name, time, and data lists
        meas_time = opnav_measurements[0].times
        meas_data = opnav_measurements[2].quantity
        # Get units and time frame from first index (assumed consistent for all epochs)
        data_unit = str(opnav_measurements[2].quantity.units)
        time_unit = str(opnav_measurements[0].times.units)
        sys = str(opnav_measurements[0].system)

        # Get data-time values as lists
        data = []
        time = []
        for ii in range(0, len(meas_data.values)):
            data.append(meas_data[ii].values)
            time.append(meas_time[ii].values)

        xlabel_str = "u coordinate [px]"
        ylabel_str = "v coordinate [px]"

        fig = plt.figure()
        ax = fig.subplots()

        # enable minor ticks for minor grid
        ax.minorticks_on()

        # Apply x_axis offset
        if x_offset_flag:
            opnav_measurements[:, 0] = Plotting.plot_with_x_offset(
                opnav_measurements[:, 0], x_offset_flag
            )

        # Apply Scaling
        ax = Plotting.apply_scale_to_axes(ax, scale)

        ax.scatter(x=meas_data[:, 0].values, y=meas_data[:, 1].values)
        if title is not None:
            ax.set_title(title)
        else:
            ax.set_title("Measurement plot - OpNav")
        ax.set_xlabel(xlabel_str)
        ax.set_ylabel(ylabel_str)
        ax.grid("on", "both")

        if save_name is not None:
            Plotting.save_plot(
                fig, save_dir=save_dir, save_name=save_name, save_format=save_format
            )

        if show:
            plt.show()

        return fig

    # standarized measurement plot (radiometric)
    @staticmethod
    def plot_radiometric_measurements(
        radiometric_measurement,
        title: str = None,
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
        meas_name: str = "meas_name",
        scale: str = "linxy",
        x_offset_flag: bool = False,
    ):
        """
        Method to plot the radiometric measurements as function of time.

        :param radiometric_measurement: Dictionary of the measurement, generated from the MeasurementDataSet
        :type radiometric_measurement: list[EpochArray,np.array,ArrayWFrame]

        :param title: Title of plot. Defaults to None.
        :type title: str

        :param show: Option to show plot. Defaults to False.
        :type show: bool

        :param save_dir: Save directory. Defaults to None.
        :type save_dir: str

        :param save_name: Figure saving name. Defaults to None.
        :type save_name: str

        :param save_format: Figure saving format. Can be "pickle" or "png". Defaults to None.
        :type save_format: str

        :param scale: Scaling option ['logx', 'logy', 'logxy', 'linx', 'liny', 'linxy']
        :type scale: str

        :param x_offset_flag: Offset value for X axis
        :type x_offset_flag: bool

        """
        # Extract measurement name, time, and data lists
        meas_time = radiometric_measurement[0].times
        meas_data = radiometric_measurement[2].quantity
        # Get units and time frame from first index (assumed consistent for all epochs)
        data_unit = str(radiometric_measurement[2].quantity.units)
        time_unit = str(radiometric_measurement[0].times.units)
        sys = str(radiometric_measurement[0].system)
        # Get data-time values as lists
        data = []
        time = []
        for ii in range(0, len(meas_data.values)):
            data.append(meas_data[ii].values)
            time.append(meas_time[ii].values)

        xlabel_str = meas_name + " [$" + data_unit + "$] "
        ylabel_str = "Time [$" + time_unit + "$] (" + sys + ")"
        # Generate 2D plot of the measurement with adaptive labeling
        fig, ax = plt.subplots()

        # Apply x_axis offset
        if x_offset_flag:
            time = Plotting.plot_with_x_offset(time, x_offset_flag)

        # Apply Scaling
        ax = Plotting.apply_scale_to_axes(ax, scale)
        ax.plot(time, data, ".")
        if title is not None:
            ax.set_title(title)
        else:
            ax.set_title("Measurement plot - " + meas_name)
        ax.set_xlabel(xlabel_str)
        ax.set_ylabel(ylabel_str)
        ax.grid("on", "both")

        if save_name is not None:
            Plotting.save_plot(
                fig, save_dir=save_dir, save_name=save_name, save_format=save_format
            )
        if show:
            plt.show()

        return fig

    # standarized measurement plot (radiometric)
    @staticmethod
    def plot_asteroid_3d(
        obj_file=None, scale_factor=1.0, ax=None, radius=None, name="Asteroid"
    ):
        """
        Plot a 3D representation of an asteroid, either from an object file or a simple spherical mesh.

        Parameters:
        - obj_file (str, optional): Path to the asteroid 3D model file (e.g., .obj). If not provided, a simple spherical mesh is plotted.
        - scale_factor (float): Scaling factor to adjust the size of the asteroid. Default is 1.0.
        - ax (matplotlib.axes._subplots.Axes3DSubplot, optional): 3D axes to plot the asteroid on. If not provided, a new figure is created.
        - radius (float, optional): Radius of the asteroid in kilometers if a simple spherical mesh is used. Default is None.
        - name (str, optional): Name of the asteroid to display in the legend. Default is "Asteroid".

        Returns:
        - ax: The 3D axes containing the plot.

        Raises:
        - ValueError: If both obj_file and radius are None.
        """

        # Validate input
        if obj_file is None and radius is None:
            raise ValueError("Either 'obj_file' or 'radius' must be provided.")

        # Initialize the axes if not provided
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")

        if obj_file:
            # Load the 3D mesh from the object file
            import trimesh

            mesh = trimesh.load_mesh(obj_file)
            vertices = np.array(mesh.vertices) * scale_factor
            faces = mesh.faces
        else:
            # Generate a simple spherical mesh
            u, v = np.mgrid[0 : 2 * np.pi : 20j, 0 : np.pi : 10j]
            x = radius * np.cos(u) * np.sin(v)
            y = radius * np.sin(u) * np.sin(v)
            z = radius * np.cos(v)

        if obj_file:
            # Plot the 3D mesh from the object file
            asteroid_mesh = Poly3DCollection(
                [vertices[face] for face in faces],
                facecolor=Plotting.C.guide,
                edgecolor=Plotting.C.edge,
                linewidths=1,
                alpha=1,
                label=name,
            )
            ax.add_collection3d(asteroid_mesh)
        else:
            # Plot the spherical mesh
            ax.plot_surface(
                x,
                y,
                z,
                color=Plotting.C.guide,
                edgecolor=Plotting.C.edge,
                linewidth=0.5,
                alpha=0.8,
                label=name,
            )

        # Return the axes object with the plot
        return ax

    # ------------------------------------------------------------------ #
    #  JSON-driven boilerplate plots                                      #
    #                                                                     #
    #  These read a ``SolutionOD`` JSON file directly (no live filter),   #
    #  so a solution can be replotted from disk. They rely on the         #
    #  self-describing fields written by ``SolutionOD`` (per-residual     #
    #  epoch tags, ``timeline_epochs``, ``leg_index``, ``legs``).         #
    # ------------------------------------------------------------------ #
    # Saved solutions read by the plots, {(path, reader): ((mtime_ns, size), contents)}, most recent last
    _saved_files: dict = {}
    _SAVED_FILES_KEPT = 8

    @staticmethod
    def _horizontal_histogram(ax, values, bins, color, alpha):
        """A density histogram of ``values`` along y, drawn as one collection.

        The bars ``ax.hist(values, bins, orientation="horizontal", density=True, lw=0)`` draws, at
        the same places, but as one :class:`~matplotlib.collections.PolyCollection` rather than a
        patch per bin, which is most of the time a residual plot takes to build. Like the bars, it
        sticks the x axis at zero; :meth:`~matplotlib.axes.Axes.relim` does not see it, so a caller
        that relims adds its vertices to the data limits.

        Returns
        -------
        matplotlib.collections.PolyCollection
        """
        bins = np.asarray(bins, dtype=float)
        density, _ = np.histogram(np.asarray(values, dtype=float).ravel(), bins=bins, density=True)
        # Where hist puts each bar: centered on the bin's middle, as wide as the bin, from zero
        height = np.diff(bins)
        bottom = (bins[:-1] + 0.5 * height) - height / 2
        top = bottom + height
        left, right = np.zeros(density.size), density
        corners = np.stack([np.column_stack(c) for c in ((left, bottom), (right, bottom), (right, top), (left, top))],
                           axis=1)
        bars = PolyCollection(corners, facecolors=color, alpha=alpha, linewidths=0)
        bars.sticky_edges.x.append(0.0)
        ax.add_collection(bars, autolim=False)
        return bars

    @staticmethod
    def _read_saved(path, reader=None):
        """The contents of a saved solution file, read once while the file is unchanged.

        Several plots of one solution read the same file; each read parses it again, which for a
        long arc's JSON takes longer than drawing. The contents are kept for the last
        ``_SAVED_FILES_KEPT`` files and read again when the file's modification time or size changes
        (a solution saved again to the same path). The plots only read the result, which is shared
        between them: a caller must not change it.

        Parameters
        ----------
        path : str or path-like
            The file.
        reader : callable, optional
            Reads a path, e.g. :func:`scarabaeus.utils.Serialization.load`. Defaults to
            :func:`~scarabaeus.utils.Serialization.load_json`.

        Returns
        -------
        object
            What ``reader`` returns.
        """
        from scarabaeus.utils.Serialization import load_json

        reader = reader or load_json
        path = os.path.realpath(os.fspath(path))
        status = os.stat(path)
        stamp = (status.st_mtime_ns, status.st_size)
        key = (path, reader)
        kept = Plotting._saved_files
        entry = kept.pop(key, None)
        if entry is None or entry[0] != stamp:
            entry = (stamp, reader(path))
        kept[key] = entry  # most recently used last
        while len(kept) > Plotting._SAVED_FILES_KEPT:
            kept.pop(next(iter(kept)))
        return entry[1]

    @staticmethod
    def _load_solution_json(json_path, iteration: str = "final"):
        """Load one solution dict (and metadata) from a SolutionOD JSON file.

        Handles both ``SolutionOD.create_JSON`` output (a single solution at the
        top level) and ``SolutionOD.save`` output (multiple iterations stored
        under ``iter_1`` … ``iter_N`` plus ``final``).

        Parameters
        ----------
        json_path : str or path-like
            Path to the solution JSON file.
        iteration : str, optional
            Which solution to load for the multi-iteration ``save`` format:
            ``"final"`` (default), ``"iter_3"``, etc. Ignored for single-solution
            files.

        Returns
        -------
        (solution, metadata) : tuple of dict
        """
        # Auto-detect JSON vs pickle from the file extension.
        from scarabaeus.utils.Serialization import load as _load_serialized

        data = Plotting._read_saved(json_path, _load_serialized)
        metadata = data.get("metadata", {})

        has_iters = "final" in data or any(
            str(k).startswith("iter_") for k in data
        )
        if has_iters:
            if iteration in data:
                solution = data[iteration]
            elif "final" in data:
                solution = data["final"]
            else:
                iter_keys = sorted(k for k in data if str(k).startswith("iter_"))
                solution = data[iter_keys[-1]]
        else:
            solution = data
        return solution, metadata

    @staticmethod
    def _covariance_diagonals(solution: dict, name: str = "covariance"):
        """Covariance diagonals of a solution block, whichever way they were saved.

        Parameters
        ----------
        solution : dict
            One solution block of a ``SolutionOD`` JSON file.
        name : str, optional
            ``"covariance"``, ``"covariance_smooth"`` or
            ``"covariance_consider"``. Defaults to ``"covariance"``.

        Returns
        -------
        list or None
            ``<name>_diagonals`` when present, otherwise the diagonals of the
            ``<name>_full`` matrices (None rows kept), otherwise None.
        """
        diags = solution.get(f"{name}_diagonals")
        if diags:
            return diags
        full = solution.get(f"{name}_full")
        if not full:
            return None
        return [None if P is None else np.diag(np.asarray(P, dtype=float)).tolist()
                for P in full]

    @staticmethod
    def _time_axis(epochs, time_unit: str = "hr", t0: float = None):
        """Convert TDB-second epochs to an elapsed-time axis. Returns (x, t0)."""
        scale = {"s": 1.0, "min": 60.0, "hr": 3600.0, "day": 86400.0}.get(
            time_unit, 3600.0
        )
        epochs = np.asarray(epochs, dtype=float)
        if t0 is None:
            t0 = float(np.nanmin(epochs)) if epochs.size else 0.0
        return (epochs - t0) / scale, t0

    # ------------------------------------------------------------------ #
    #  Tutorial-notebook plot styling (calendar axes, tab10, clean grid) #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _et2dt(epochs):
        """Convert TDB (ET) seconds past J2000 to a list of ``datetime`` objects.

        Matches the convention used in the OD tutorial notebooks (J2000 epoch +
        timedelta): J2000 is a TDB epoch and ET counts TDB seconds, so the
        dates are TDB calendar dates.
        """
        from datetime import datetime, timedelta

        j2000 = datetime(2000, 1, 1, 12, 0, 0)
        return [j2000 + timedelta(seconds=float(t)) for t in np.atleast_1d(epochs)]

    @staticmethod
    def _apply_tutorial_style():
        """Apply the compact tutorial-notebook ``rcParams`` for JSON plots."""
        plt.rcParams.update(
            {
                "axes.prop_cycle": cycler(color=[cm.tab10(i / 10) for i in range(10)]),
                "font.family": "sans-serif",
                "font.size": 10,
                "axes.titlesize": 11,
                "axes.titleweight": "bold",
                "axes.labelsize": 10,
                "axes.labelweight": "normal",
                "xtick.labelsize": 9,
                "ytick.labelsize": 9,
                "legend.fontsize": 8,
                "figure.dpi": 110,
                "axes.grid": True,
                "grid.alpha": 0.35,
                "grid.linestyle": "--",
                "grid.color": Plotting.C.guide,
                "figure.autolayout": False,
            }
        )

    # Curated palette used by the showcase-styled JSON replots (mirrors the
    # per-component colors of the flagship plotters).
    _SHOWCASE_PALETTE = (
        color_palettes["colorblind_friendly_palette"]
        + color_palettes["scb_palette"][:2]
    )

    @staticmethod
    def _apply_showcase_style():
        """Apply the rich "showcase" ``rcParams`` used by the library's flagship plots.

        Mirrors :meth:`set_custom_styling` (serif family, bold titles/labels,
        dashed grey grid, curated color cycle) so figures replotted from a
        solution JSON match the look of the in-notebook plots rather than the
        compact :meth:`_apply_tutorial_style` look. ``figure.autolayout`` is kept
        ``False`` so the JSON plotters' explicit :func:`~matplotlib.pyplot.tight_layout`
        and secondary hours-axis placement behave as before.
        """
        plt.rcParams.update(
            {
                "axes.prop_cycle": cycler(color=Plotting._SHOWCASE_PALETTE),
                "font.family": "serif",
                "font.size": 13,
                "axes.titlesize": 17,
                "axes.titleweight": "bold",
                "axes.labelsize": 15,
                "axes.labelweight": "bold",
                "xtick.labelsize": 11,
                "ytick.labelsize": 11,
                "legend.fontsize": 10,
                "legend.framealpha": 0.85,
                "figure.dpi": 120,
                "lines.linewidth": 1.8,
                "axes.axisbelow": True,
                "axes.grid": True,
                "grid.color": Plotting.C.guide,
                "grid.linestyle": "--",
                "grid.linewidth": 0.4,
                "grid.alpha": 0.5,
                "figure.autolayout": False,
            }
        )

    @staticmethod
    def _showcase_grid(ax, date_axis: bool = True, log_y: bool = False):
        """Enable the showcase major + minor dashed grid on ``ax``.

        Adds y-axis minor ticks (skipped on a log y-axis, where matplotlib's own
        decade minor ticks are used) and x-axis minor ticks only when the x-axis
        is numeric — calendar/date axes keep their date locator untouched.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axis to style.
        date_axis : bool, optional
            ``True`` when the x-axis carries ``datetime`` ticks (default), so no
            numeric minor locator is forced onto it.
        log_y : bool, optional
            ``True`` when the y-axis is logarithmic, so the linear minor locator
            is not applied. Defaults to ``False``.
        """
        if not log_y:
            ax.yaxis.set_minor_locator(AutoMinorLocator())
        if not date_axis:
            ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.55)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.3, alpha=0.30)

    @staticmethod
    def _fmt_calendar(ax):
        """Apply calendar-date tick formatting (``%b %d\\n%H:%M``) to ``ax``."""
        import matplotlib.dates as mdates

        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=9))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
        ax.set_xlabel("Calendar date [TDB]")

    @staticmethod
    def _add_hours_axis(ax, t0_et, time_unit: str = "hr"):
        """Add a secondary top x-axis showing elapsed time from ``t0_et``."""
        import matplotlib.ticker as mticker
        from matplotlib.dates import date2num

        scale = {"s": 1.0, "min": 60.0, "hr": 3600.0, "day": 86400.0}.get(
            time_unit, 3600.0
        )
        unit_lbl = {"s": "s", "min": "min", "hr": "h", "day": "d"}.get(time_unit, "h")
        t0_num = date2num(Plotting._et2dt([t0_et])[0])
        sec_per_day = 86400.0
        ax2 = ax.secondary_xaxis(
            "top",
            functions=(
                lambda x: (x - t0_num) * sec_per_day / scale,
                lambda u: u * scale / sec_per_day + t0_num,
            ),
        )
        ax2.set_xlabel(f"Time from t0 [{unit_lbl}]", fontsize=8)
        ax2.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f"))
        return ax2

    @staticmethod
    def _component_labels(solution: dict, ncol: int):
        """Human label for each state-covariance/deviation column.

        Columns 0–5 default to ``x, y, z, vx, vy, vz``; columns covered by an
        estimated parameter in the ``legs`` metadata are named accordingly
        (e.g. ``dv_man[0]``). Anything else falls back to ``state[i]``.
        """
        base = ["x", "y", "z", "vx", "vy", "vz"]
        labels = [base[i] if i < 6 else f"state[{i}]" for i in range(ncol)]
        for leg in (solution.get("legs") or []):
            for comp in leg.get("components", []):
                if str(comp.get("name")).lower() in ("position", "velocity"):
                    continue
                dim = int(comp.get("dim", 1))
                for off in range(dim):
                    col = int(comp.get("index_start", 0)) + off
                    if col < ncol:
                        labels[col] = (
                            f"{comp['name']}[{off}]" if dim > 1 else str(comp["name"])
                        )
        return labels

    @staticmethod
    def _draw_leg_boundaries(ax, solution: dict):
        """Draw faint vertical lines at sequence event / leg-boundary epochs.

        Boundaries are placed on a ``datetime`` x-axis (matching the JSON
        plotters' calendar axis).
        """
        events = solution.get("events_epochs")
        if not events:
            return
        for i, e in enumerate(events):
            ax.axvline(
                Plotting._et2dt([e])[0],
                color=Plotting.C.event,
                ls=":",
                lw=0.9,
                alpha=0.7,
                label="leg boundary" if i == 0 else None,
            )

    @staticmethod
    def plot_parameter_uncertainty_json(
        json_path,
        iteration: str = "final",
        use_smoothed: bool = True,
        time_unit: str = "hr",
        save_dir: str = None,
        save_name: str = None,
        show: bool = False,
    ):
        """Plot the 1-sigma uncertainty time history of estimated parameters from JSON.

        "Parameters" are the state components beyond position/velocity. For a
        sequence each parameter is drawn only over the leg(s) where it is
        estimated, using the ``legs`` layout and per-row ``leg_index`` written by
        ``SolutionOD``; the covariance diagonals are per timeline row, so 1-sigma is
        ``sqrt(diag)``.

        Parameters
        ----------
        json_path : str or path-like
            Path to a ``SolutionOD`` JSON file.
        iteration : str, optional
            Which iteration to plot for multi-iteration files. Defaults to
            ``"final"``.
        use_smoothed : bool, optional
            Prefer the smoother covariance (``covariance_smooth_diagonals``, or
            the diagonals of ``covariance_smooth_full``) when present and
            non-empty, else the filter covariance. Defaults to True.
        time_unit : {"s", "min", "hr", "day"}, optional
            Units for the elapsed-time x-axis. Defaults to ``"hr"``.
        save_dir, save_name : str, optional
            If both given, the figure is written via :meth:`save_plot`.
        show : bool, optional
            Display the figure. Defaults to False.

        Returns
        -------
        matplotlib.figure.Figure
        """
        Plotting._apply_showcase_style()
        solution, _ = Plotting._load_solution_json(json_path, iteration)

        timeline = solution.get("timeline_epochs") or solution.get("timestamps")
        if timeline is None:
            raise ValueError(
                "JSON has no 'timeline_epochs' or 'timestamps' to plot against."
            )
        timeline = np.asarray(timeline, dtype=float)

        cov = (Plotting._covariance_diagonals(solution, "covariance_smooth")
               if use_smoothed else None)
        if not cov:
            cov = Plotting._covariance_diagonals(solution)
        if not cov:
            raise ValueError("JSON has no covariance diagonals to plot.")

        t0 = float(np.nanmin(timeline))
        dts = Plotting._et2dt(timeline)

        legs = solution.get("legs")
        leg_index = solution.get("leg_index")

        # Build (label, column, row-mask) for every estimated parameter scalar.
        series = []
        if legs and leg_index is not None:
            leg_index = np.asarray(leg_index)
            for leg in legs:
                mask = leg_index == leg["index"]
                for comp in leg["components"]:
                    if str(comp["name"]).lower() in ("position", "velocity"):
                        continue
                    for off in range(comp["dim"]):
                        col = comp["index_start"] + off
                        label = (
                            f"{comp['name']}[{off}] (leg {leg['index']})"
                            if comp["dim"] > 1
                            else f"{comp['name']} (leg {leg['index']})"
                        )
                        series.append((label, col, mask))
        else:
            # Single-arc fallback: parameters are columns beyond pos+vel (>=6).
            ncol = max(len(r) for r in cov)
            all_rows = np.ones(len(timeline), dtype=bool)
            for col in range(6, ncol):
                series.append((f"param[{col - 6}]", col, all_rows))

        if not series:
            raise ValueError(
                "No estimated parameters found (state is position/velocity only)."
            )

        fig, ax = plt.subplots(figsize=(13, 7))
        colors = Plotting._SHOWCASE_PALETTE
        plotted = 0
        for i, (label, col, mask) in enumerate(series):
            xs, ys = [], []
            for row in np.where(mask)[0]:
                diag = cov[row]
                if col < len(diag) and diag[col] is not None and diag[col] >= 0.0:
                    xs.append(dts[row])
                    ys.append(np.sqrt(diag[col]))
            if xs:
                ax.plot(
                    xs,
                    ys,
                    marker=".",
                    ms=5,
                    lw=1.6,
                    color=colors[i % len(colors)],
                    label=label,
                )
                plotted += 1

        if plotted == 0:
            raise ValueError(
                "Estimated parameters exist but no covariance entries cover them."
            )

        Plotting._draw_leg_boundaries(ax, solution)
        Plotting._showcase_grid(ax, date_axis=True)
        Plotting._fmt_calendar(ax)
        Plotting._add_hours_axis(ax, t0, time_unit)
        ax.set_ylabel("Parameter 1σ uncertainty")
        ax.set_title(
            f"Estimated-parameter uncertainty — {iteration}", fontweight="bold"
        )
        ax.legend(loc="best", framealpha=0.85)
        fig.tight_layout()
        return Plotting.get_fig_handle(
            fig,
            show=show,
            save_dir=save_dir,
            save_name=save_name,
            save_format="png" if save_name else None,
        )

    @staticmethod
    def plot_covariance_json(
        json_path,
        iteration: str = "final",
        use_smoothed: bool = True,
        time_unit: str = "hr",
        log_scale: bool = True,
        save_dir: str = None,
        save_name: str = None,
        show: bool = False,
    ):
        """Plot the 1-sigma (the square root of the covariance diagonal) of every state component over time, from JSON.

        One line per state-covariance column, drawn against ``timeline_epochs``
        (the deviation/covariance grid), labelled from the leg metadata where
        available. Sequence leg boundaries are marked. Note the components carry
        mixed units (km, km/s, parameter units), so a log y-axis is used by
        default to show their relative evolution on one panel.

        Parameters
        ----------
        json_path : str or path-like
            Path to a ``SolutionOD`` JSON file.
        iteration : str, optional
            Which iteration to plot for multi-iteration files. Defaults to
            ``"final"``.
        use_smoothed : bool, optional
            Prefer the smoother covariance when present and non-empty, else
            the filter covariance; each is read from ``*_diagonals`` or from the
            diagonals of ``*_full``. Defaults to True.
        time_unit : {"s", "min", "hr", "day"}, optional
            Units for the elapsed-time x-axis. Defaults to ``"hr"``.
        log_scale : bool, optional
            Use a logarithmic y-axis (recommended for mixed-unit sigmas).
            Defaults to True.
        save_dir, save_name : str, optional
            If both given, the figure is written via :meth:`save_plot`.
        show : bool, optional
            Display the figure. Defaults to False.

        Returns
        -------
        matplotlib.figure.Figure
        """
        Plotting._apply_showcase_style()
        solution, _ = Plotting._load_solution_json(json_path, iteration)

        timeline = solution.get("timeline_epochs") or solution.get("timestamps")
        if timeline is None:
            raise ValueError("JSON has no 'timeline_epochs'/'timestamps' axis.")
        timeline = np.asarray(timeline, dtype=float)

        cov = (Plotting._covariance_diagonals(solution, "covariance_smooth")
               if use_smoothed else None)
        if not cov:
            cov = Plotting._covariance_diagonals(solution)
        if not cov:
            raise ValueError("JSON has no covariance diagonals to plot.")

        ncol = max(len(r) for r in cov)
        labels = Plotting._component_labels(solution, ncol)
        t0 = float(np.nanmin(timeline))
        dts = Plotting._et2dt(timeline)
        colors = Plotting._SHOWCASE_PALETTE

        fig, ax = plt.subplots(figsize=(13, 7))
        for col in range(ncol):
            xs, ys = [], []
            for row in range(len(cov)):
                diag = cov[row]
                if col < len(diag) and diag[col] is not None and diag[col] >= 0.0:
                    xs.append(dts[row])
                    ys.append(np.sqrt(diag[col]))
            if xs:
                ax.plot(xs, ys, lw=1.7, color=colors[col % len(colors)], label=labels[col])

        Plotting._draw_leg_boundaries(ax, solution)
        if log_scale:
            ax.set_yscale("log")
        Plotting._showcase_grid(ax, date_axis=True, log_y=log_scale)
        Plotting._fmt_calendar(ax)
        Plotting._add_hours_axis(ax, t0, time_unit)
        ax.set_ylabel("State 1σ uncertainty  (mixed units)")
        ax.set_title(
            f"Estimation covariance — 1σ per state component — {iteration}",
            fontweight="bold",
        )
        ax.legend(loc="best", framealpha=0.85, ncol=2)
        fig.tight_layout()
        return Plotting.get_fig_handle(
            fig,
            show=show,
            save_dir=save_dir,
            save_name=save_name,
            save_format="png" if save_name else None,
        )

    @staticmethod
    def plot_estimate_json(
        json_path,
        iteration: str = "final",
        use_smoothed: bool = False,
        time_unit: str = "hr",
        save_dir: str = None,
        save_name: str = None,
        show: bool = False,
    ):
        """Plot the estimated state deviation per component over time, from JSON.

        One stacked subplot per state component showing ``deviation_estimated``
        (or the smoothed deviation) against ``timeline_epochs``, with a 1-sigma
        band from the covariance diagonal. Sequence leg boundaries are marked.

        Parameters
        ----------
        json_path : str or path-like
            Path to a ``SolutionOD`` JSON file.
        iteration : str, optional
            Which iteration to plot for multi-iteration files. Defaults to
            ``"final"``.
        use_smoothed : bool, optional
            Plot ``deviation_smoothed`` when present and non-empty instead of the
            filter ``deviation_estimated``. Defaults to False.
        time_unit : {"s", "min", "hr", "day"}, optional
            Units for the elapsed-time x-axis. Defaults to ``"hr"``.
        save_dir, save_name : str, optional
            If both given, the figure is written via :meth:`save_plot`.
        show : bool, optional
            Display the figure. Defaults to False.

        Returns
        -------
        matplotlib.figure.Figure
        """
        Plotting._apply_showcase_style()
        solution, _ = Plotting._load_solution_json(json_path, iteration)

        dev = solution.get("deviation_smoothed") if use_smoothed else None
        if not dev:
            dev = solution.get("deviation_estimated")
        if not dev:
            raise ValueError("JSON has no estimated deviation to plot.")
        dev = np.asarray(dev, dtype=float)
        if dev.ndim == 1:
            dev = dev.reshape(-1, 1)
        nrows, ncol = dev.shape

        timeline = solution.get("timeline_epochs") or solution.get("timestamps")
        if timeline is None:
            raise ValueError("JSON has no 'timeline_epochs'/'timestamps' axis.")
        timeline = np.asarray(timeline, dtype=float)[:nrows]

        cov = Plotting._covariance_diagonals(solution)  # ±1σ band (forward filter)
        labels = Plotting._component_labels(solution, ncol)
        t0 = float(np.nanmin(timeline))
        dts = Plotting._et2dt(timeline)
        colors = Plotting._SHOWCASE_PALETTE

        fig, axes = plt.subplots(
            ncol, 1, figsize=(13, 2.0 * ncol + 1.2), squeeze=False, sharex=True
        )
        axes = axes[:, 0]
        for col in range(ncol):
            ax = axes[col]
            c = colors[col % len(colors)]
            ax.plot(
                dts, dev[:, col], lw=1.7, color=c,
                label="deviation" if col == 0 else None,
            )
            # ±1σ band from the covariance diagonal where available.
            if cov:
                sig = np.array(
                    [
                        np.sqrt(cov[r][col])
                        if r < len(cov) and col < len(cov[r])
                        and cov[r][col] is not None and cov[r][col] >= 0.0
                        else np.nan
                        for r in range(nrows)
                    ]
                )
                ax.fill_between(
                    dts, -sig, sig, color=c, alpha=0.22,
                    label="±1σ" if col == 0 else None,
                )
            ax.axhline(0.0, color=Plotting.C.edge, lw=0.6, ls="--")
            Plotting._draw_leg_boundaries(ax, solution)
            Plotting._showcase_grid(ax, date_axis=True)
            ax.set_ylabel(labels[col])
        axes[0].legend(loc="upper right", framealpha=0.85)

        Plotting._fmt_calendar(axes[-1])
        Plotting._add_hours_axis(axes[0], t0, time_unit)
        fig.suptitle(
            f"Estimated state deviation (±1σ) — {iteration}", fontweight="bold"
        )
        fig.tight_layout()
        return Plotting.get_fig_handle(
            fig,
            show=show,
            save_dir=save_dir,
            save_name=save_name,
            save_format="png" if save_name else None,
        )

    @staticmethod
    def get_fig_handle(
        fig_handle,
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
    ):
        """
        Get the figure handle from another class

        :param fig_handle: Figure handle generated outside the Plotting class
        :type fig_handle: matplotlib plt.figure() object

        :param show: Option to show plot. Defaults to False.
        :type show: bool

        :param save_dir: Save directory. Defaults to None.
        :type save_dir: str

        :param save_name: Figure saving name. Defaults to None.
        :type save_name: str

        :param save_format: Figure saving format. Can be "pickle" or "png". Defaults to None.
        :type save_format: str

        """

        # Ensure it is a list
        if not isinstance(fig_handle, (list)):
            fig_handle = [fig_handle]

        for idx, fig in enumerate(fig_handle):
            if save_name is not None:
                # Add an index to the save name for multiple figures
                save_suffix = f"_{idx}" if len(fig_handle) > 1 else ""
                full_save_name = f"{save_name}{save_suffix}"
                Plotting.save_plot(
                    fig,
                    save_dir=save_dir,
                    save_name=full_save_name,
                    save_format=save_format,
                )

            if show:
                fig.show()

        return fig_handle

    @staticmethod
    def plot_uv_measurements_over_time(
        measurements, scale: str = "linxy", x_offset_flag: bool = False
    ):
        """
        Plot u vs v measurements, colored by time, and add subplots of u and v pixels over time
        with a semilog y-axis for the time.

        Parameters:
        measurements (MeasurementDataSet): A dataset containing opnav measurements.

        :param scale: Scaling option ['logx', 'logy', 'logxy', 'linx', 'liny', 'linxy']
        :type scale: str

        :param x_offset_flag: Offset value for X axis
        :type x_offset_flag: bool

        """

        # Extract u, v, and time values, and filter out (0, 0) points
        u_pixels = []
        v_pixels = []
        times = []

        for i in range(len(measurements.data["opnav"])):
            u = measurements.data["opnav"][i][0].values
            v = measurements.data["opnav"][i][1].values
            if not (u == 0 and v == 0):  # Skip (0, 0) points
                u_pixels.append(u)
                v_pixels.append(v)
                times.append(measurements.epochs.times.values[i])

        # Convert to NumPy arrays for plotting
        u_pixels = np.array(u_pixels)
        v_pixels = np.array(v_pixels)
        times = np.array(times)

        # Create a figure with two subplots: one for u vs v scatter plot and another for u/v over time
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))

        # Normalize time values for color mapping
        norm = plt.Normalize(times.min(), times.max())
        cmap = cm.get_cmap(
            "plasma"
        )  # You can use 'viridis', 'plasma', 'coolwarm', etc.

        # Apply x_axis offset
        if x_offset_flag:
            u_pixels = Plotting.plot_with_x_offset(u_pixels, x_offset_flag)

        # Apply Scaling
        ax1 = Plotting.apply_scale_to_axes(ax1, scale)

        # Scatter plot of u vs v, colored by time, with smaller points
        scatter = ax1.scatter(u_pixels, v_pixels, c=times, cmap=cmap, s=50, norm=norm)

        # Add a color bar to show the time scale
        cbar = plt.colorbar(scatter, ax=ax1)
        cbar.set_label("Time [TDB]", fontsize=12)

        # Add labels and title to the scatter plot
        ax1.set_xlabel("u [pix]", fontsize=12)
        ax1.set_ylabel("v [pix]", fontsize=12)
        ax1.grid(True, which="minor", linestyle="--", linewidth=0.7, alpha=0.7)

        # Apply x_axis offset
        if x_offset_flag:
            times = Plotting.plot_with_x_offset(times, x_offset_flag)

        # Apply Scaling
        ax2 = Plotting.apply_scale_to_axes(ax2, scale)

        # Plot the binary array showing where both u_pixels and v_pixels are non-zero
        non_zero_condition = np.where((u_pixels != 0) & (v_pixels != 0), 1, 0)
        ax2.plot(
            times,
            non_zero_condition,
            label="Visibility",
            color=Plotting.C.bound,
            marker="x",
            linestyle="--",
        )

        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(["Not Visible", "Visible"])
        ax2.set_xlabel("Time [TDB]", fontsize=12)
        # ax2.set_ylabel("Visible [-]", fontsize=12)
        # ax2.set_yscale("log")  # Set semi-log scale for the y-axis
        ax2.legend()
        ax2.grid(True, which="minor")

        # Adjust layout and show the plot
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_media_coverage(json_path: str, type: str = "tropo"):
        """
        Plot DSN coverage intervals (in Ephemeris Time) from a media correction JSON file.

        This function is designed to handle both **iono** and **tropo** files, which share
        the same structure but differ in the top-level dictionary key (`aux_iono` or `aux_tropo`).

        Parameters
        ----------
        json_path : str
            Path to the JSON file containing the media corrections (iono or tropo).

        type : str, optional
            Type of file to process, either `'iono'` or `'tropo'`. The function will
            look for the corresponding key in the JSON (`aux_iono` or `aux_tropo`).
            Default is `'tropo'`.

        Notes
        -----
        The expected JSON has the following fields under the block ``aux_type``:
        ``"start_day"``, ``"start_time"``, ``"end_day"``, ``"end_time"`` (all lists of
        strings), and ``"dsn"`` (list of DSN identifiers, e.g. ``"C10"``, ``"C40"``).

        To compute the CSP UTC day-time to ET conversion, the ``_csp_time_to_et``
        method is used internally and requires a leapsecond kernel loaded in the script.

        Examples
        --------
        >>> plot_media_coverage("orex_2018_iono.json", type="iono")
        >>> plot_media_coverage("orex_2018_tropo.json", type="tropo")
        """
        # Read JSON
        json_data = Utils.load_json(json_path)
        data = json_data.get("aux_" + type, json_data)
        x, y = [], []
        dsn_map = {"C10": 1, "C40": 2, "C60": 3}

        for ii in range(len(data["start_time"])):
            start_et = MediaCorrections._csp_time_to_et(
                data["start_day"][ii], data["start_time"][ii]
            )
            end_et = MediaCorrections._csp_time_to_et(
                data["end_day"][ii], data["end_time"][ii]
            )
            dsn = data["dsn"][ii]
            x.append((start_et, end_et - start_et))
            y.append(dsn_map.get(dsn, 0))

        # --- Plot as coverage bars ---
        fig, ax = plt.subplots(figsize=(12, 5))
        tab10 = Plotting.color_palettes["matplot_default_palette"]
        colors = {1: tab10[0], 2: tab10[1], 3: tab10[2]}
        for (start, dur), dsn_row in zip(x, y):
            ax.broken_barh(
                [(start, dur)],
                (dsn_row - 0.4, 0.8),
                facecolors=colors.get(dsn_row, Plotting.C.guide),
                alpha=0.7,
            )
        ax.set_yticks([1, 2, 3])
        ax.set_yticklabels(["C10", "C40", "C60"])
        ax.set_xlabel("Ephemeris Time [s]")
        ax.set_ylabel("DSN site")
        ax.set_title(type + " File Coverage Intervals")
        ax.grid(True, which="both", axis="x", linestyle="--", alpha=0.6)
        # Adjust layout
        plt.tight_layout()
        # Show the plot
        plt.show()

    # endregion Standardized #
    # ------------------------#

    # ------------------------#
    # region Optimization    #
    # ------------------------#
    @staticmethod
    def plot_derivative_check(
        h_values,
        rel_errors,
        dv_labels,
        dv_maneuver_idxs,
        constraint_components,
    ):
        """Plot analytical Jacobian relative error against finite differences.

        One figure per constraint family (position, velocity, and an "Other"
        family for any remaining components), with one panel per decision
        variable type. Each panel plots, for every step size, the worst
        relative error within the family against the maneuver index of each
        Jacobian column, over green / amber / red bands at 1% and 2%.

        Parameters
        ----------
        h_values : list of float
            Step sizes the finite differences were taken at.
        rel_errors : list of np.ndarray
            One ``(n_con, n_dv)`` relative error matrix per step size, in the
            same order as ``h_values``.
        dv_labels : list of str
            Variable name of each Jacobian column (e.g. ``"ra"``,
            ``"end_time"``).
        dv_maneuver_idxs : list of int
            Maneuver index of each Jacobian column, used as the x-axis
            coordinate.
        constraint_components : list of str
            State component of each Jacobian row (e.g. ``"x"``, ``"vx"``).

        Returns
        -------
        dict of {str: matplotlib.figure.Figure}
            One figure per constraint family, keyed by family name
            (``"Position"``, ``"Velocity"``, ``"Other"``).

        Notes
        -----
        Uses the showcase style (:meth:`_apply_showcase_style`), which updates
        the global ``rcParams`` like the other showcase plotters. Step sizes
        are colored with the graded ``viridis`` map rather than a categorical
        palette, so the sweep reads as ordered.

        Position and velocity get separate figures because their partials
        differ by orders of magnitude and sharing an axis buries the smaller
        family.
        """
        Plotting._apply_showcase_style()

        h_array = np.asarray(list(h_values), dtype=float)
        rel_error_stack = np.stack(rel_errors, axis=0)
        n_con, n_dv = rel_error_stack.shape[1:]

        # Split constraints into position, velocity, and anything else.
        families = []
        for fam_name, members in (("Position", ("x", "y", "z")),
                                  ("Velocity", ("vx", "vy", "vz"))):
            rows = [i for i, p in enumerate(constraint_components) if p in members]
            if rows:
                families.append((fam_name, rows))

        known = {i for _, rows in families for i in rows}
        other = [i for i in range(n_con) if i not in known]
        if other:
            families.append(("Other", other))

        cmap = plt.get_cmap("viridis")
        h_colors = [cmap(0.08 + 0.84 * k / max(len(h_array) - 1, 1))
                    for k in range(len(h_array))]

        # Fixed panel order so panels do not move between runs.
        var_order = ["ra", "dec", "start_time", "end_time"]
        var_names = ([v for v in var_order if v in set(dv_labels)]
                     + sorted(set(dv_labels) - set(var_order)))
        var_titles = {
            "ra":         r"Right ascension  $\alpha$",
            "dec":        r"Declination  $\delta$",
            "end_time":   r"Burn end time  $t_e$",
            "start_time": r"Burn start time  $t_s$",
        }

        n_panel = len(var_names)
        ncols = min(2, n_panel)
        nrows = int(np.ceil(n_panel / ncols))

        figures = {}
        for fam_name, rows in families:
            # Worst row within the family (constraint-wise agreement is tight).
            fam_rel = rel_error_stack[:, rows, :].max(axis=1)

            fig, axes = plt.subplots(
                nrows, ncols, figsize=(13, 3.2 * nrows + 1.2), squeeze=False
            )

            for panel_idx, var in enumerate(var_names):
                ax = axes[panel_idx // ncols][panel_idx % ncols]
                ax.set_yscale("log")

                # Columns of this variable, ordered along the burn sequence.
                cols = sorted([j for j in range(n_dv) if dv_labels[j] == var],
                              key=lambda j: dv_maneuver_idxs[j])
                xs = [dv_maneuver_idxs[j] for j in cols]

                ax.axhspan(1e-12, 1e-2, color=Plotting.C.zone_ok, alpha=0.5)
                ax.axhspan(1e-2, 2e-2, color=Plotting.C.zone_warn, alpha=0.5)
                ax.axhspan(2e-2, 1e2, color=Plotting.C.zone_bad, alpha=0.5)
                ax.axhline(1e-2, color=Plotting.C.zone_ok_line, linestyle="--", linewidth=1.0)
                ax.axhline(2e-2, color=Plotting.C.zone_warn_line, linestyle="--", linewidth=1.0)

                for k, h in enumerate(h_array):
                    ys = [fam_rel[k, j] for j in cols]
                    # A single column is drawn as a point, not a line.
                    ax.plot(
                        xs,
                        ys,
                        marker="o",
                        markersize=4 if len(cols) > 1 else 8,
                        linewidth=plt.rcParams["lines.linewidth"] if len(cols) > 1 else 0,
                        color=h_colors[k],
                        label=f"h = {h:.0e}",
                    )

                ax.set_title(
                    var_titles.get(var, var) + f"   ({len(cols)} column"
                    + ("s)" if len(cols) != 1 else ")")
                )
                ax.set_xlabel("Maneuver index")
                ax.set_ylabel("Relative error")
                Plotting._showcase_grid(ax, date_axis=False, log_y=True)

            # Blank any unused panels in the grid.
            for spare in range(n_panel, nrows * ncols):
                axes[spare // ncols][spare % ncols].axis("off")

            # Shared figure legend from the first panel's handles.
            handles, labels = axes[0][0].get_legend_handles_labels()
            fig.legend(
                handles, labels,
                title="Step size",
                loc="lower center",
                ncol=min(6, len(h_array)),
            )

            fig.suptitle(
                f"{fam_name} constraints: analytical Jacobian against finite difference"
                f"   (worst of {len(rows)} row" + ("s)" if len(rows) != 1 else ")"),
                fontweight="bold",
            )

            # Leave room above for the suptitle and below for the shared legend.
            fig.tight_layout(rect=[0, 0.08, 1, 0.95])
            figures[fam_name] = fig

        return figures

    @staticmethod
    def plot_mission_timeline(missions, intervals=None, detail=False):
        """Plot a burn/coast timeline, one row per mission.

        Burns are drawn orange and coasts blue. A SCHEDULE row is added on top
        when ``intervals`` is given, with every forced-coast edge drawn as a red
        dashed wall. With ``detail``, each burn's time decision variable bound
        whisker and deterministic-coasting bands are drawn on its mission row.

        Parameters
        ----------
        missions : list of dict
            One per row, top to bottom. Each holds ``"title"`` (row label),
            ``"segments"`` (list of ``(name, start, end, is_burn)`` with
            datetime ``start``/``end``), and ``"bounds"`` (list of
            ``(burn_start, burn_end, (lower, upper))`` datetimes, drawn only
            when ``detail``).
        intervals : list of dict, optional
            Schedule intervals, each with datetime ``"start"``/``"end"`` and a
            ``"rule"`` of ``"burn"``, ``"coast"``, ``"forced_coast"`` or
            ``"deterministic_coast"``. Default ``None``.
        detail : bool, optional
            Draw the bound whiskers. Default ``False``.

        Returns
        -------
        matplotlib.figure.Figure
            The timeline figure.
        """
        colors = Plotting.timeline_colors

        # SCHEDULE row occupies row 0 when a schedule is given.
        row_offset = 1 if intervals is not None else 0
        n_rows = row_offset + len(missions)

        def y_of(r):
            return n_rows - 1 - r     # row 0 at top

        fig, ax = plt.subplots(figsize=(12, max(2.8, 0.9 + 0.7 * n_rows)), layout="constrained")

        ytick_vals, ytick_text = [], []
        # SCHEDULE row gets the first tick when present.
        if intervals is not None:
            Plotting._timeline_schedule_row(ax, intervals, y_of(0))
            ytick_vals.append(y_of(0))
            ytick_text.append("SCHEDULE")

        cap = 0.12
        # Loop over every mission, drawing its segments (and bounds) on its own row.
        for m_idx, mission in enumerate(missions):
            y = y_of(row_offset + m_idx)
            ytick_vals.append(y)
            ytick_text.append(mission["title"])

            # Draw every segment (burn or coast) on this mission's row.
            for name, s0, s1, is_burn in mission["segments"]:
                ax.hlines(
                    y, s0, s1,                                                # segment span on this row
                    color     = colors["burn"] if is_burn else colors["coast"],  # burn/coast colour
                    linewidth = 8 if is_burn else 3,                          # burns drawn thicker
                    zorder    = 3 if is_burn else 2,                          # burns on top of coasts
                )

            # Draw each burn's whisker (and redraw the burn on top).
            if detail:
                for b0, b1, box in mission["bounds"]:
                    Plotting._timeline_bound_row(ax, y, b0, b1, box, cap, burn_name=None)

        # Legend proxies.
        handles = [
            mlines.Line2D([], [], color=colors["burn"], linewidth=8, label="Burn"),
            mlines.Line2D([], [], color=colors["coast"], linewidth=3, label="Coast"),
        ]
        # Add whisker/coast-band legend entries only when bounds are drawn.
        if detail:
            handles.append(mlines.Line2D([], [], color=colors["bound"], linewidth=1.5,
                                         label="Time DV bound range"))
            handles.append(mlines.Line2D([], [], color=colors["det_coast"], linewidth=8,
                                         alpha=0.35, label="Deterministic coasting"))
        # Add forced-coast legend entries only when a schedule is given.
        if intervals is not None:
            handles.append(mlines.Line2D([], [], color=colors["forced"], linewidth=10,
                                         alpha=0.6, label="Forced coast (hard)"))
            handles.append(mlines.Line2D([], [], color=colors["forced"], linewidth=1.2,
                                         linestyle="--", label="Forced-coast wall"))

        Plotting._timeline_axes(fig, ax, "Burn/Coast Timeline", ytick_vals, ytick_text,
                                (-0.7, n_rows - 0.3), handles)
        return fig

    @staticmethod
    def plot_maneuver_timeline(maneuvers, intervals=None):
        """Plot a timeline with one row per maneuver.

        Each row draws the burn as an orange bar over its time decision
        variable bound whisker and deterministic-coasting bands, labelled with
        the burn duration and the bound window width. A SCHEDULE row is added
        on top when ``intervals`` is given.

        Parameters
        ----------
        maneuvers : list of dict
            One per row, top to bottom. Each holds ``"name"``, datetime
            ``"start"``/``"end"``, and ``"box"`` (a datetime
            ``(lower, upper)`` pair, or ``None`` for no whisker).
        intervals : list of dict, optional
            Schedule intervals, as in :meth:`plot_mission_timeline`. Default
            ``None``.

        Returns
        -------
        matplotlib.figure.Figure
            The timeline figure.
        """
        colors = Plotting.timeline_colors

        # SCHEDULE row occupies row 0 when a schedule is given.
        has_sched = intervals is not None
        row0 = 1 if has_sched else 0
        n_rows = row0 + len(maneuvers)

        def y_of(r):
            return n_rows - 1 - r

        fig, ax = plt.subplots(figsize=(12, max(3.2, 0.9 + 0.35 * n_rows)), layout="constrained")

        ytick_vals, ytick_text = [], []
        # SCHEDULE row gets the first tick when present.
        if has_sched:
            Plotting._timeline_schedule_row(ax, intervals, y_of(0))
            ytick_vals.append(y_of(0))
            ytick_text.append("SCHEDULE")

        cap = 0.18
        # Draw one row per maneuver: its burn bar and bound whisker.
        for r, row in enumerate(maneuvers, start=row0):
            y = y_of(r)
            ytick_vals.append(y)
            ytick_text.append(row["name"])
            Plotting._timeline_bound_row(ax, y, row["start"], row["end"], row["box"],
                                         cap, burn_name=row["name"])

        handles = [
            mlines.Line2D([], [], color=colors["burn"], linewidth=8, label="Burn"),
            mlines.Line2D([], [], color=colors["bound"], linewidth=1.5,
                          label="Time DV bound range"),
            mlines.Line2D([], [], color=colors["det_coast"], linewidth=8, alpha=0.35,
                          label="Deterministic coasting"),
        ]
        # Add schedule-related legend entries only when a schedule is given.
        if has_sched:
            handles.append(mlines.Line2D([], [], color=colors["coast"], linewidth=10,
                                         label="Soft coast (consumable)"))
            handles.append(mlines.Line2D([], [], color=colors["forced"], linewidth=10,
                                         alpha=0.6, label="Forced coast (hard)"))
            handles.append(mlines.Line2D([], [], color=colors["forced"], linewidth=1.2,
                                         linestyle="--", label="Forced-coast wall"))

        Plotting._timeline_axes(fig, ax, "Burn/Coast Timeline — Maneuver Detail",
                                ytick_vals, ytick_text, (-0.6, n_rows - 0.4), handles)
        return fig

    @staticmethod
    def _timeline_axes(fig, ax, title, ytick_vals, ytick_text, ylim, handles):
        """Apply the shared timeline axes styling: row labels, date axis, legend.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            Figure holding the timeline.
        ax : matplotlib.axes.Axes
            Timeline axes.
        title : str
            Figure title.
        ytick_vals, ytick_text : list
            Row y levels and their labels.
        ylim : tuple of float
            y-axis limits.
        handles : list of matplotlib.lines.Line2D
            Legend proxies.
        """
        ax.set_yticks(ytick_vals, ytick_text)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Date [TDB]")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        ax.grid(True, axis="x", alpha=0.3)
        ax.set_title(title, loc="left", fontweight="bold")
        fig.legend(handles=handles, loc="outside upper right", ncol=len(handles),
                   fontsize=8, frameon=False)

    @staticmethod
    def _format_duration(seconds):
        """Format a duration with a magnitude-appropriate unit.

        Under one hour -> minutes; under one day -> hours; otherwise days.

        Parameters
        ----------
        seconds : float
            Duration in seconds.

        Returns
        -------
        str
            e.g. ``"3.4 min"``, ``"5.6 hr"``, ``"2.35 d"``.
        """
        # Sub-hour durations are shown in minutes.
        if seconds < 3600.0:
            return f"{seconds / 60.0:.1f} min"
        # Sub-day durations are shown in hours.
        if seconds < 86400.0:
            return f"{seconds / 3600.0:.1f} hr"
        # Everything else is shown in days.
        return f"{seconds / 86400.0:.2f} d"

    @staticmethod
    def _timeline_schedule_row(ax, intervals, y):
        """Draw the SCHEDULE row and its forced-coast walls on a timeline.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to draw on.
        intervals : list of dict
            Schedule intervals with datetime ``"start"``/``"end"`` and ``"rule"``.
        y : float
            Row y level.
        """
        colors = Plotting.timeline_colors
        rule_color = {"burn": colors["burn"], "coast": colors["coast"],
                      "forced_coast": colors["forced"],
                      "deterministic_coast": colors["det_coast"]}
        # Draw every schedule interval as a coloured bar on the SCHEDULE row.
        for iv in intervals:
            ax.hlines(
                y, iv["start"], iv["end"],                                # interval span on the SCHEDULE row
                color     = rule_color[iv["rule"]],                       # rule-specific colour
                linewidth = 10,                                           # thick schedule bar
                alpha     = 0.6 if iv["rule"] == "forced_coast" else 1.0,  # dim forced coasts
                zorder    = 2,
            )
        # Draw a dashed wall at every forced-coast edge.
        for iv in intervals:
            if iv["rule"] == "forced_coast":
                for w in (iv["start"], iv["end"]):
                    ax.axvline(w, color=colors["forced"], linewidth=1.2, linestyle="--",
                               alpha=0.8, zorder=1)

    @staticmethod
    def _timeline_bound_row(ax, y, b0, b1, box, cap, burn_name):
        """Draw one maneuver's bound row on a single y level.

        Draws the deterministic-coasting bands (purple, semi-transparent)
        filling the span the burn may expand into, the time decision variable
        bound whisker (green line with end caps), and the burn itself (orange)
        last, on top. All elements share the y level so the burn overlaps its
        whisker. When ``burn_name`` is given, the burn duration and bound
        window width are written to the right of the row.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to draw on.
        y : float
            Row y level.
        b0, b1 : datetime
            Burn start and end.
        box : tuple of datetime or None
            ``(lower, upper)`` bound, or ``None`` for no whisker.
        cap : float
            Whisker cap half-height.
        burn_name : str or None
            Burn name; when given, the row gets a duration/window label.
        """
        colors = Plotting.timeline_colors
        fmt = Plotting._format_duration
        row_end = b1

        # Only draw whisker/coast-band elements when a bound box exists.
        if box is not None:
            wlo, whi = box
            # Bound window width, for the row label.
            win_txt = fmt((whi - wlo).total_seconds())
            row_end = max(b1, whi)

            # lower band: lower bound -> burn start
            if b0 > wlo:
                ax.hlines(y, wlo, b0, color=colors["det_coast"], linewidth=9, alpha=0.35,
                          zorder=2)
            # upper band: burn end -> upper bound
            if whi > b1:
                ax.hlines(y, b1, whi, color=colors["det_coast"], linewidth=9, alpha=0.35,
                          zorder=2)

            # whisker line + caps
            ax.hlines(y, wlo, whi, color=colors["bound"], linewidth=1.5, zorder=3)
            ax.vlines([wlo, whi], y - cap, y + cap, color=colors["bound"], linewidth=1.5,
                      zorder=3)
        else:
            # No bound box: the row label shows "n/a" for the window.
            win_txt = "n/a"

        # Draw the burn itself on top.
        ax.hlines(y, b0, b1, color=colors["burn"], linewidth=8, zorder=4)

        # Duration and window label, right of the row.
        if burn_name:
            ax.annotate(
                f"{fmt((b1 - b0).total_seconds())}  (window {win_txt})",
                xy=(row_end, y), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=7, color=Plotting.C.note,
            )

    @staticmethod
    def plot_trajectory_difference(missions, encounter=None):
        """Plot propagated trajectories' differences from a reference trajectory.

        Produces three figures, each overlaying one coloured curve per mission
        with arc segments styled by type (solid = burn, dashed = coast, thin
        solid = leg): per-component position difference, per-component
        velocity difference, and position error magnitude, all against date.

        Parameters
        ----------
        missions : list of dict
            One per mission. Each holds ``"label"`` and ``"segments"``, a list
            of dicts with ``"type"`` (``"burn"``, ``"coast"`` or ``"leg"``),
            ``"dates"`` (list of datetime), ``"d_pos"`` (``(N, 3)`` position
            difference, km) and ``"d_vel"`` (``(N, 3)`` velocity difference,
            km/s).
        encounter : datetime, optional
            When given, a labeled vertical dotted line is drawn at this epoch
            on every figure. Default ``None``.

        Returns
        -------
        tuple of matplotlib.figure.Figure
            The position-difference, velocity-difference and position-error
            magnitude figures.
        """
        style = Plotting.trajectory_difference_style

        # Component axis labels, indexed 0/1/2.
        xyz = ["x", "y", "z"]

        fig1, axes1 = plt.subplots(3, 1, figsize=style["figsize_stack"], sharex=True)
        fig1.suptitle(
            "Position Difference: Scarabaeus vs. EMTG Reference",  # figure title
            fontsize   = style["fs_title"],                         # title font size
            fontweight = "bold",                                    # title font weight
        )

        fig2, axes2 = plt.subplots(3, 1, figsize=style["figsize_stack"], sharex=True)
        fig2.suptitle(
            "Velocity Difference: Scarabaeus vs. EMTG Reference",  # figure title
            fontsize   = style["fs_title"],                         # title font size
            fontweight = "bold",                                    # title font weight
        )

        fig3, ax3 = plt.subplots(1, 1, figsize=style["figsize_single"])
        fig3.suptitle(
            "Position Error Magnitude: Scarabaeus vs. EMTG Reference",  # figure title
            fontsize   = style["fs_title"],                              # title font size
            fontweight = "bold",                                         # title font weight
        )

        # Proxy legend handles, one per mission.
        legend_handles = []

        # Loop over every mission, plotting its segments on all three figures.
        for idx, mission in enumerate(missions):

            # This mission's trajectory colour, cycling through the palette.
            color = style["colors"][idx % len(style["colors"])]

            for seg in mission["segments"]:
                d_pos = seg["d_pos"]
                d_vel = seg["d_vel"]
                d_pos_norm = (d_pos[:, 0] ** 2 + d_pos[:, 1] ** 2 + d_pos[:, 2] ** 2) ** 0.5

                for comp, ax in enumerate(axes1):
                    Plotting._trajectory_segment_line(ax, seg["dates"], d_pos[:, comp],
                                                      seg["type"], color)
                for comp, ax in enumerate(axes2):
                    Plotting._trajectory_segment_line(ax, seg["dates"], d_vel[:, comp],
                                                      seg["type"], color)
                Plotting._trajectory_segment_line(ax3, seg["dates"], d_pos_norm,
                                                  seg["type"], color)

            legend_handles.append(mlines.Line2D(
                [], [], color=color, linestyle="-", linewidth=2.0, label=mission["label"]))

        # Segment type legend swatches.
        segments = style["segments"]
        segment_legend = [
            mlines.Line2D([], [], color=Plotting.C.guide, linestyle=segments["burn"]["linestyle"],
                          linewidth=segments["burn"]["linewidth"], label="Finite Burn"),
            mlines.Line2D([], [], color=Plotting.C.guide, linestyle=segments["coast"]["linestyle"],
                          linewidth=segments["coast"]["linewidth"], label="Coast"),
            mlines.Line2D([], [], color=Plotting.C.guide, linestyle=segments["leg"]["linestyle"],
                          linewidth=segments["leg"]["linewidth"],
                          alpha=segments["leg"]["alpha"], label="Leg"),
        ]
        # Add an encounter swatch to the legend when an encounter epoch is given.
        if encounter is not None:
            segment_legend.append(mlines.Line2D(
                [], [], color=style["encounter_color"], linestyle=":", linewidth=1.5,
                label="Encounter"))

        # Combined legend: per-mission colour handles + segment-type swatches.
        all_handles = legend_handles + segment_legend

        for fig, axes, unit, symbol in ((fig1, axes1, "km", "r"),
                                        (fig2, axes2, "km/s", "v")):
            for comp, ax in enumerate(axes):
                ax.set_ylabel(f"$\\Delta {symbol}_{{{xyz[comp]}}}$ ({unit})",
                              fontsize=style["fs_label"], fontweight="bold")
                ax.tick_params(axis="both", labelsize=style["fs_tick"],
                               width=style["tick_width"], length=style["tick_length"])
                ax.grid(True, alpha=0.3)
            Plotting._trajectory_date_axis(axes[-1])
            axes[-1].set_xlabel("Date [TDB]", fontsize=style["fs_label"], fontweight="bold")
            axes[0].legend(handles=all_handles, loc="best", fontsize=style["fs_legend"])
            fig.tight_layout(rect=[0, 0, 1, 0.96])

        Plotting._trajectory_date_axis(ax3)
        ax3.set_xlabel("Date [TDB]", fontsize=style["fs_label"], fontweight="bold")
        ax3.set_ylabel(r"$\|\Delta\mathbf{r}\|$ (km)", fontsize=style["fs_label"],
                       fontweight="bold")
        ax3.tick_params(axis="both", labelsize=style["fs_tick"],
                        width=style["tick_width"], length=style["tick_length"])
        ax3.grid(True, alpha=0.3)
        ax3.legend(handles=all_handles, loc="best", fontsize=style["fs_legend"])
        fig3.tight_layout(rect=[0, 0, 1, 0.93])

        # Draw the encounter marker across all three figures, when given.
        if encounter is not None:
            encounter_axes = list(axes1) + list(axes2) + [ax3]
            for ax in encounter_axes:
                ax.axvline(encounter, color=style["encounter_color"], linewidth=1.5,
                           linestyle=":", alpha=0.9, zorder=5)
            # label only on the first axis so it doesn't repeat
            encounter_axes[0].annotate(
                "encounter", xy=(encounter, 1), xycoords=("data", "axes fraction"),
                xytext=(6, -4), textcoords="offset points",
                fontsize=style["fs_legend"], color=style["encounter_color"], va="top",
            )

        return fig1, fig2, fig3

    @staticmethod
    def _trajectory_segment_line(ax, x, y, stype, color):
        """Plot one segment arc in the style of its segment type.

        Single-point segments are rendered as markers so they remain visible
        even when the arc has zero length.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Target axes.
        x : array_like
            Horizontal data values (datetime objects).
        y : array_like
            Vertical data values (km or km/s).
        stype : str
            Segment type key — ``"burn"``, ``"coast"``, or ``"leg"``.
        color : str
            Hex colour string for this mission's trajectory.
        """
        segments = Plotting.trajectory_difference_style["segments"]
        # Style dict for this segment type, falling back to "leg".
        style = segments.get(stype, segments["leg"])
        ax.plot(
            x,                                         # horizontal data (dates)
            y,                                         # vertical data (km or km/s)
            color      = color,                        # this mission's trajectory colour
            linestyle  = style["linestyle"],           # segment-type line style
            linewidth  = style["linewidth"],           # segment-type line width
            alpha      = style["alpha"],               # segment-type opacity
            marker     = "o" if len(x) == 1 else None,  # marker for zero-length segments
            markersize = 6,                            # marker size when shown
        )

    @staticmethod
    def _trajectory_date_axis(ax, rotation=30):
        """Show calendar dates (e.g. "Apr 01") on an x-axis with automatic spacing.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Target axes.
        rotation : float, optional
            Tick label rotation in degrees. Default ``30``.
        """
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax.get_xticklabels(), rotation=rotation, ha="right",
                 fontsize=Plotting.trajectory_difference_style["fs_tick"])

    # endregion Optimization #
    # ------------------------#

    # ----------------------------#
    # region    Navigation plots #
    # ----------------------------#
    # The light theme's data colors (Okabe-Ito). The plots read the active theme's, T.cycle.
    PALETTE = list(LIGHT.cycle)

    # The style without its colors, which come from the active theme (Plotting.theme()): applied to one
    # figure by _styled, to all that follow by use_style. Every key that Plotting.set_custom_styling
    # sets globally is pinned here, so the result does not depend on whether a library plot ran first.
    STYLE = {
        "figure.autolayout": False,
        "font.family": "sans-serif",
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "grid.linestyle": "-",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "normal",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 8,
    }


    @staticmethod
    def _style() -> dict:
        """STYLE with the active theme's colors."""
        return {**Plotting.STYLE, **Plotting.theme().rc()}


    @staticmethod
    def use_style():
        """Give every figure that follows the style of the navigation plots, hand-made ones included.

        Sets ``rcParams`` and the ``scb_palette`` and ``cu_palette`` of ``Plotting.color_palettes`` for the
        rest of the session, in the colors of the active theme (:func:`set_theme`). Optional: the
        navigation plots use the style without it.
        """
        plt.rcParams.update(Plotting._style())
        # The colors the library's figures name instead of taking them from the color cycle
        Plotting.color_palettes["scb_palette"] = [Plotting.T.cycle[0], Plotting.T.cycle[2], Plotting.T.sigma, Plotting.T.text]
        Plotting.color_palettes["cu_palette"] = [Plotting.T.sigma, Plotting.T.cycle[0]]  # sigma bands, errors


    @staticmethod
    @contextlib.contextmanager
    def _styled():
        """Apply the style for one figure and restore only those keys afterwards.

        ``plt.rc_context`` restores every rcParam on exit, including ``interactive``, which the inline
        backend turns on when the first figure of a session is created: inside an ``rc_context`` it is
        switched off again on exit, and later figures are no longer displayed.
        """
        style = Plotting._style()
        previous = {key: plt.rcParams[key] for key in style}
        plt.rcParams.update(style)
        try:
            yield
        finally:
            plt.rcParams.update(previous)


    @staticmethod
    def _tag(artist, *keys):
        """Register an artist under legend keys: it is shown only while none of its keys is toggled off."""
        keys = set(getattr(artist, "_legend_keys", set())) | set(keys)
        artist._legend_keys = keys
        return artist


    @staticmethod
    def interactive_legend(fig, on_toggle=None):
        """Click a legend entry to hide or show what it labels, on every panel, without replotting.

        Works with every interactive backend. In a notebook, ``%matplotlib macosx`` (``qt`` on Linux and
        Windows) opens the figure in its own window, in any editor; ``%matplotlib widget`` (ipympl) draws
        it in the notebook in JupyterLab, but VS Code's Jupyter extension fails to load that widget and
        shows nothing. Scripts use the Qt or macOS windows by default. With the inline backend the
        figure is a static image and clicks do nothing (the figure is otherwise unchanged).

        An entry controls the artists tagged with its label (the navigation plots tag theirs); in any other
        figure, it controls the artists whose ``label`` matches, so this also works on figures made
        elsewhere (``interactive_legend(plt.gcf())``). Hidden entries are drawn faded.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
        on_toggle : callable, optional
            Called with the set of hidden labels after each click, before the redraw (e.g. to
            recompute statistics or rescale axes from what is still visible).

        Returns
        -------
        matplotlib.figure.Figure
            The same figure.
        """
        # Every legend entry (handle and text) becomes pickable
        legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
        entries = {}  # legend artist -> label
        faded = {}  # label -> [(handle, text)]
        for legend in legends:
            handles = getattr(legend, "legend_handles", None) or legend.legendHandles
            for handle, text in zip(handles, legend.get_texts()):
                label = text.get_text()
                for artist in (handle, text):
                    artist.set_picker(True)
                    if hasattr(artist, "set_pickradius"):
                        artist.set_pickradius(6)
                    entries[artist] = label
                faded.setdefault(label, []).append((handle, text))
        if not entries:
            return fig
        # Plot artists a label stands for, on every panel
        legend_artists = set(entries)

        def members(label):
            found = []
            for ax in fig.axes:
                for artist in ax.get_children():
                    if artist in legend_artists:
                        continue
                    keys = getattr(artist, "_legend_keys", None)
                    if keys is not None:
                        if label in keys:
                            found.append(artist)
                    elif getattr(artist, "get_label", lambda: None)() == label:
                        found.append(artist)
            return found

        # Labels hidden now, kept on the figure
        hidden = set()
        fig._legend_hidden = hidden

        def on_pick(event):
            label = entries.get(event.artist)
            if label is None:
                return
            # Toggle the label
            hidden.symmetric_difference_update({label})
            # Collections drawn for several labels: hidden if any is hidden
            for ax in fig.axes:
                for artist in ax.get_children():
                    keys = getattr(artist, "_legend_keys", None)
                    if keys is not None:
                        artist.set_visible(not (keys & hidden))
            # Artists of this label alone
            for artist in members(label):
                if getattr(artist, "_legend_keys", None) is None:
                    artist.set_visible(label not in hidden)
            # Fade the legend entry of a hidden label
            for handle, text in faded[label]:
                handle.set_alpha(0.25 if label in hidden else 1.0)
                text.set_alpha(0.35 if label in hidden else 1.0)
            if on_toggle is not None:
                on_toggle(set(hidden))
            fig.canvas.draw_idle()

        # One handler per figure: replace a previous one
        previous = getattr(fig, "_legend_pick_cid", None)
        if previous is not None:
            fig.canvas.mpl_disconnect(previous)
        fig._legend_pick_cid = fig.canvas.mpl_connect("pick_event", on_pick)
        return fig


    # Units a dataset records -> (factor, display unit). Units not listed are shown as recorded.
    DISPLAY_UNITS = {
        "km": (1e3, "m"),
        "km/s": (1e6, "mm/s"),
        "Hz": (1e3, "mHz"),
    }

    # The units of a measurement type, for inputs that do not record them (residual dicts, solutions
    # saved before 2.0).
    TYPE_UNITS = {
        "Range": "km",
        "Range Rate": "km/s",
        "Doppler": "Hz",
        "Sequential ranging": "RU",
    }


    @staticmethod
    def _recorded_units(dataset):
        """The units a MeasurementDataSet records, as text: its ``units_label`` (``"RU"``), else its
        ``units``; ``None`` when it has neither."""
        label = getattr(dataset, "units_label", None) or getattr(dataset, "units", None)
        return None if label is None else str(label)


    @staticmethod
    def _display_unit(units, kind):
        """(factor, display unit) for residuals recorded in ``units``, or, when those are unknown, in
        the units of measurement type ``kind``."""
        units = units or Plotting.TYPE_UNITS.get(kind)
        return Plotting.DISPLAY_UNITS.get(units, (1.0, units or ""))

    # Measurement type guessed from a dataset name, for inputs that do not record it; the labels are
    # those of MeasurementRegistry.describe where it has the type.
    _TYPES = [  # checked in order: "range-rate" before "range"
        (r"range[-_ ]?rate|rangerate", "Range Rate"),
        (r"doppler", "Doppler"),
        (r"s?ranging", "Sequential ranging"),
        (r"range", "Range"),
        (r"ddor|dor", "DOR"),
        (r"opnav|centroid|pixel", "OpNav"),
    ]


    @staticmethod
    def classify(dataset_name):
        """(measurement type, station or instrument) guessed from a dataset name."""
        lowered = dataset_name.lower()
        kind = next((label for pattern, label in Plotting._TYPES if re.search(pattern, lowered)), dataset_name)
        station = re.search(r"dss[-_ ]?\d+", lowered)
        observer = station.group(0).upper().replace("_", "-").replace(" ", "-") if station else dataset_name
        return kind, observer


    @staticmethod
    def _residual_kind(kind):
        """``kind`` checked: ``"postfit"``, ``"prefit"`` or ``"smoothed"`` (the smoother's post-fit)."""
        if kind not in ("postfit", "prefit", "smoothed"):
            raise ValueError(f"kind must be 'postfit', 'prefit' or 'smoothed', not {kind!r}")
        return kind


    @staticmethod
    def _load(source, kind, iteration):
        """The supported inputs as ``{dataset: (t, residual, sigma, edited)}``, a description, labels
        and units.

        The labels are ``{dataset: (measurement type, station)}``: the type the solution or the spec
        records, as :meth:`~scarabaeus.MeasurementRegistry.describe` names it, or the one guessed from
        the dataset name where none is recorded, followed by the units when datasets of one type are
        in different units (sequential ranging in RU next to range in km). The units are
        ``{dataset: units}``, as the solution or the spec records them, or ``None`` where they are not
        recorded.
        """
        # Residuals per dataset: (t, residual, sigma, edited), plus type and units
        types, units, label = {}, {}, ""
        if isinstance(source, (str, Path)):
            source = Plotting._read_saved(source)
        if hasattr(source, "computed_datasets"):  # a MeasurementSpec, after compute()
            leaves = {leaf.dataset_name: leaf for leaf in source.leaves}
            data = {}
            for name, d in source.computed_datasets().items():
                t, r, sigma, edited = (np.asarray(getattr(d.data[k], "values", d.data[k]), dtype=float).ravel()
                                       for k in ("t2", "residuals", "sigma", "outlier_flag"))
                if name in leaves:  # the weights and flags as they are now, not as they were at compute()
                    sigma = np.full(t.size, float(np.ravel(leaves[name].model.sigma.values)[0]))
                    edited = np.asarray(leaves[name].observed_meas.meas_outliers, dtype=float).ravel()
                data[name] = (t, r, sigma, edited != 0)
                types[name] = d.measurement_type
                units[name] = Plotting._recorded_units(d)
        elif hasattr(source, "postfits"):  # a SolutionOD
            block, epochs = (getattr(source, name, None) for name in {
                "postfit": ("postfits", "postfit_epochs"),
                "prefit": ("prefits", "prefit_epochs"),
                "smoothed": ("postfits_smoother", "postfit_epochs_smooth"),
            }[Plotting._residual_kind(kind)])
            if block is None:
                raise ValueError("kind='smoothed' needs a solution with smoother residuals (a smoothed fit)")
            types = source.dataset_types or {}
            units = source.dataset_units or {}
            data = {}
            for name, rows in block.items():
                rows = np.asarray(rows, dtype=float).reshape(len(rows), -1)
                data[name] = (np.asarray(epochs[name], dtype=float).ravel(), rows[:, 0], rows[:, 1])
            label = "final iteration"
        # A saved solution: one iteration's block, epochs in the third column
        elif isinstance(source, dict) and "metadata" in source:  # a saved SolutionOD
            key = {"postfit": "postfits", "prefit": "prefits", "smoothed": "postfits_smoother"}[Plotting._residual_kind(kind)]
            if key not in source[iteration]:
                raise ValueError(f"the saved solution has no {key} at {iteration!r}")
            block = source[iteration][key]
            types = source[iteration].get("dataset_types") or {}
            units = source[iteration].get("dataset_units") or {}
            data = {}
            for name, rows in block.items():
                rows = np.asarray(rows, dtype=float)
                if rows.ndim != 2 or rows.shape[1] < 3:
                    raise ValueError("saved residuals need the epoch column (Scarabaeus 2.0 solutions)")
                data[name] = (rows[:, 2], rows[:, 0], rows[:, 1])
            label = "final iteration" if iteration == "final" else iteration.replace("iter_", "iteration ")
        else:
            data = {name: tuple(np.asarray(v, dtype=float) for v in arrays) for name, arrays in source.items()}
        # No edit flags given: none edited
        data = {n: v if len(v) == 4 else (*v, np.zeros(len(v[0]), dtype=bool)) for n, v in data.items()}
        units = {n: units.get(n) for n in data}
        # Row label per dataset: its type, with units when a type comes in several
        kinds = {n: scb.MeasurementRegistry.describe(types[n]) if types.get(n) else Plotting.classify(n)[0] for n in data}
        units_of_kind = {}
        for n in data:
            units_of_kind.setdefault(kinds[n], set()).add(units[n])
        labels = {n: (f"{kinds[n]} [{units[n]}]" if len(units_of_kind[kinds[n]]) > 1 and units[n] else kinds[n],
                      Plotting.classify(n)[1]) for n in data}
        return data, label, labels, units


    @staticmethod
    def _elapsed_time_axis(t_all, time_unit):
        t0 = float(np.min(t_all))
        span = (np.max(t_all) - t0) / 3600.0
        if time_unit == "auto":
            time_unit = "day" if span > 48 else "hr" if span > 2 else "min"
        scale = {"day": 86400.0, "hr": 3600.0, "min": 60.0}[time_unit]
        try:  # UTC label when the leap-seconds kernel is loaded
            origin = scb.SpiceManager.et2utc(t0)[:16].replace("T", " ") + " UTC"
        except Exception:
            origin = "the first observation"
        names = {"day": "days", "hr": "hours", "min": "minutes"}
        return t0, scale, f"{names[time_unit]} since {origin}"


    @staticmethod
    def _running_median(x, y, window):
        """Running median of y, computed separately in each pass (gaps of more than 5 median spacings)."""
        order = np.argsort(x)
        x, y = x[order], y[order]
        if x.size < 5:
            return x, np.full_like(y, np.nan)
        spacing = np.median(np.diff(x))
        breaks = np.nonzero(np.diff(x) > 5 * spacing)[0] + 1
        xs, ys = [], []
        for xp, yp in zip(np.split(x, breaks), np.split(y, breaks)):
            half = max(2, min(window, xp.size) // 2)
            med = np.array([np.median(yp[max(0, k - half): k + half + 1]) for k in range(xp.size)])
            xs += [xp, [np.nan]]
            ys += [med, [np.nan]]
        return np.concatenate(xs), np.concatenate(ys)


    @staticmethod
    def _lag1(series):
        """Pooled lag-1 autocorrelation of normalized residuals and its number of pairs.

        ``series`` is a list of (t, z) per dataset. Pairs are taken in time order within each dataset
        and never across a gap of more than 5 median spacings. For white noise the result is about
        0 ± 1/sqrt(pairs).
        """
        num = den = 0.0
        pairs = 0
        for t, z in series:
            order = np.argsort(t)
            t, z = t[order], z[order] - np.mean(z)
            if t.size < 3:
                continue
            linked = np.diff(t) <= 5 * np.median(np.diff(t))
            num += np.sum((z[:-1] * z[1:])[linked])
            den += np.sum(z**2)
            pairs += int(linked.sum())
        return (num / den if den else np.nan), pairs


    @staticmethod
    def _fmt(value):
        return f"{value:.2f}" if abs(value) < 1e3 else f"{value:.2e}"


    @staticmethod
    def plot_residuals(
        source,
        kind="postfit",
        iteration="final",
        normalized=None,
        datasets=None,
        groups=None,
        units=None,
        time_unit="auto",
        histogram=True,
        trend=False,
        title=None,
        row_height=2.2,
        width=11.0,
    ):
        """Residuals by measurement type, colored by station, with a histogram of each row.

        Each row is one measurement type (range, Doppler, ...); colors are the stations. The header of
        each row reports n, mean, RMS and χ²/n of the normalized residuals; χ²/n is followed by its
        expected spread for white noise, 1 ± sqrt(2/n). Rows whose RMS is far above σ (pre-fit residuals
        against a poor reference) are drawn as a signal, without noise bands or outlier marks.

        Parameters
        ----------
        source : str, Path, dict
            A ``SolutionOD``, a saved one (path or loaded JSON), a ``MeasurementSpec`` after
            ``compute()`` (its residuals against that trajectory, edited points as crosses), or
            ``{dataset: (epochs_tdb_sec, residual, sigma)}``.
        kind : {"postfit", "prefit", "smoothed"}
            Post-fit, pre-fit, or the smoother's post-fit residuals (a SolutionOD or a saved solution
            of a smoothed fit).
            Which residuals to read from a saved solution.
        iteration : str
            ``"final"`` or ``"iter_<n>"``, for a saved solution.
        normalized : bool, optional
            Plot residual / σ, or residuals in display units (``DISPLAY_UNITS``, from the units each
            dataset records, or its measurement type's when it records none). Default: normalized
            for post-fit residuals, units for pre-fit residuals.
        datasets : list of str, optional
            Datasets to include, in this order. Default: all.
        groups : dict, optional
            ``{dataset: (row label, legend label)}`` overriding the guess from the dataset name.
        units : dict, optional
            ``{row label: (factor, unit)}``, the factor from the recorded units, overriding the
            display units.
        time_unit : {"auto", "day", "hr", "min"}
        histogram : bool
            Add the histogram panel on the right of each row.
        trend : bool
            Draw a running median per dataset and pass, to show systematic signatures.
        title : str, optional
            Figure title. Default: the kind, iteration, number of observations and χ²/n.

        Click a station in the legend to hide or show it on every row; the row statistics, the
        histograms and the default title are recomputed from the stations still shown. The "beyond 3σ"
        and "running median" entries toggle those layers. Needs an interactive backend
        (``%matplotlib macosx`` or ``qt``); see :func:`interactive_legend`.

        Returns
        -------
        matplotlib.figure.Figure
        """
        # A MeasurementSpec has pre-fit residuals only
        if hasattr(source, "computed_datasets"):
            kind = "prefit"
        # Residuals per dataset; the edited points are drawn but left out of the statistics
        everything, iteration_label, known, recorded = Plotting._load(source, kind, iteration)
        data = {n: tuple(v[~arrays[3]] for v in arrays[:3]) for n, arrays in everything.items()}
        if normalized is None:
            normalized = kind != "prefit"
        # One row per measurement type, one color per station
        names = [n for n in (datasets or data) if n in data and len(data[n][0])]
        labels = {n: (groups or {}).get(n) or known[n] for n in names}
        rows = list(dict.fromkeys(labels[n][0] for n in names))
        observers = list(dict.fromkeys(labels[n][1] for n in names))
        color = {obs: Plotting.T.cycle[i % len(Plotting.T.cycle)] for i, obs in enumerate(observers)}
        t0, t_scale, t_label = Plotting._elapsed_time_axis(np.concatenate([data[n][0] for n in names]), time_unit)
        shade = Plotting.T.shade
        any_outliers = any_edited = False

        with Plotting._styled():
            # Layout: one row per type, histogram on the right
            height = 0.9 + row_height * len(rows)
            fig = plt.figure(figsize=(width, height))
            grid = fig.add_gridspec(len(rows), 2 if histogram else 1, width_ratios=[6, 1] if histogram else [1],
                                    wspace=0.02, hspace=0.6, top=1.0 - 0.95 / height)
            axes, row_state = [], []
            for i, row in enumerate(rows):
                ax = fig.add_subplot(grid[i, 0], sharex=axes[0][0] if axes else None)
                hx = fig.add_subplot(grid[i, 1], sharey=ax) if histogram else None
                axes.append((ax, hx))
                # Datasets of this row and their display units
                members = [n for n in names if labels[n][0] == row]
                shown_in = {n: (units or {}).get(row) or Plotting._display_unit(recorded[n], row) for n in members}
                factor = {n: shown_in[n][0] for n in members}
                unit = " | ".join(dict.fromkeys(shown_in[n][1] for n in members))

                # At the noise level (RMS under 5 sigma) or a signal?
                z_row = np.concatenate([data[n][1] / data[n][2] for n in members])
                sigma_row = np.concatenate([data[n][2] * factor[n] for n in members])
                rms_z = float(np.sqrt(np.mean(z_row**2)))
                noise_like = rms_z < 5.0  # residuals at the noise level: draw bands and outliers
                values = {n: ((data[n][0] - t0) / t_scale,
                              data[n][1] / data[n][2] if normalized else data[n][1] * factor[n]) for n in members}
                y_all = np.concatenate([v[1] for v in values.values()])
                band = 1.0 if normalized else float(np.median(sigma_row))

                # Noise: 1 and 3 sigma bands, symmetric range; a signal: fit the range to the data
                if noise_like:
                    for k, alpha in [(3, 0.07), (1, 0.12)]:
                        ax.axhspan(-k * band, k * band, color=shade, alpha=alpha, lw=0, zorder=0)
                    limit = max(4.0 * band, 1.15 * np.percentile(np.abs(y_all), 99.5))
                    y_range = (-limit, limit)
                else:  # a signal: fit the axis to the data, keeping zero in view
                    low, high = min(0.0, y_all.min()), max(0.0, y_all.max())
                    pad = 0.08 * (high - low)
                    y_range = (low - pad, high + pad)
                ax.axhline(0, color=shade, lw=0.6, zorder=1)

                # Each dataset: its points (edited ones greyed), outliers beyond 3 sigma, arrows beyond the axis
                for n in members:
                    x, y = values[n]
                    c = color[labels[n][1]]
                    who = labels[n][1]
                    inside = (y >= y_range[0]) & (y <= y_range[1])
                    t_all, r_all, sigma_all, edited = everything[n]
                    shown_y = r_all / sigma_all if normalized else r_all * factor[n]
                    on_axes = (shown_y >= y_range[0]) & (shown_y <= y_range[1])
                    drawn = Plotting.draw_residuals(
                        ax, (t_all[on_axes] - t0) / t_scale, shown_y[on_axes], outlier=edited[on_axes], point_color=c,
                        outlier_color=Plotting.T.muted, marker="o", markersize=2.6, mew=0, alpha=0.8 if not trend else 0.45,
                        zorder=3)
                    Plotting._tag(drawn["points"], who)
                    if drawn["outliers"] is not None:
                        any_edited = True
                        Plotting._tag(drawn["outliers"], who, "edited")
                    if noise_like:
                        outlier = inside & (np.abs(data[n][1] / data[n][2]) > 3)
                        any_outliers |= bool(outlier.any())
                        Plotting._tag(ax.plot(x[outlier], y[outlier], "o", ms=6, mfc="none", mec=Plotting.T.flag, mew=0.9, zorder=4)[0],
                             who, "beyond 3σ")
                        for edge, marker in [(y_range[1], "^"), (y_range[0], "v")]:
                            clip = (y > edge) if marker == "^" else (y < edge)
                            Plotting._tag(ax.plot(x[clip], np.full(clip.sum(), 0.97 * edge), marker, ms=5, color=c, zorder=4)[0],
                                 who)
                    # Optional running median
                    if trend:
                        window = max(5, x.size // 15)
                        Plotting._tag(ax.plot(*Plotting._running_median(x, y, window), color=c, lw=1.6, zorder=5)[0], who, "running median")
                ax.set_ylim(*y_range)
                ax.set_ylabel(f"[{'σ' if normalized else unit}]" if (normalized or unit) else "")
                ax.margins(x=0.01)
                if i < len(rows) - 1:
                    plt.setp(ax.get_xticklabels(), visible=False)

                ax.set_title(row, loc="left", fontsize=10, color=Plotting.T.text, pad=15)
                # Statistics line above the panel, filled in by refresh
                header = ax.text(0, 1.02, "", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=Plotting.T.axis)
                row_state.append(dict(members=members, ax=ax, hx=hx, header=header, y_range=y_range, band=band,
                                      noise_like=noise_like, unit=unit, values=values, bars=[]))

                # Histogram panel: the white-noise curve; the bars come from refresh
                if histogram and not noise_like:  # the distribution of a signal says nothing
                    hx.set_visible(False)
                elif histogram:
                    if noise_like:
                        grid_y = np.linspace(*y_range, 300)
                        pdf = np.exp(-0.5 * (grid_y / band) ** 2) / (band * np.sqrt(2 * np.pi))
                        hx.plot(pdf, grid_y, color=Plotting.T.text, lw=1.0)
                        for k, alpha in [(3, 0.07), (1, 0.12)]:
                            hx.axhspan(-k * band, k * band, color=shade, alpha=alpha, lw=0)
                    hx.axhline(0, color=shade, lw=0.6)
                    hx.set_xticks([])
                    hx.tick_params(axis="y", labelleft=False)
                    hx.grid(False)
                    hx.spines["bottom"].set_visible(False)

            def refresh(hidden):
                """Row statistics, histograms and the title from the datasets still shown."""
                # Statistics of the shown datasets, row by row
                shown_z = []
                for r in row_state:
                    shown = [n for n in r["members"] if labels[n][1] not in hidden]
                    # Drop the previous histogram bars
                    if r["bars"]:
                        for bar in r["bars"]:
                            bar.remove()
                        r["bars"] = []
                    if not shown:
                        r["header"].set_text("all datasets hidden")
                        continue
                    z_row = np.concatenate([data[n][1] / data[n][2] for n in shown])
                    y_all = np.concatenate([r["values"][n][1] for n in shown])
                    shown_z.append(z_row)
                    rms_z = float(np.sqrt(np.mean(z_row**2)))
                    chi2 = float(np.mean(z_row**2))
                    # n, mean, RMS, chi2/n against white noise
                    stats = [f"n {z_row.size}", f"mean {'+' if np.mean(z_row) >= 0 else ''}{Plotting._fmt(float(np.mean(z_row)))}σ",
                             f"RMS {Plotting._fmt(rms_z)}σ"]
                    if not normalized and r["unit"]:
                        stats.insert(1, f"RMS {np.sqrt(np.mean(y_all**2)):.3g} {r['unit']}")
                    stats.append(f"χ²/n {Plotting._fmt(chi2)}" + (f" (white noise: 1 ± {np.sqrt(2 / z_row.size):.2f})"
                                                          if r["noise_like"] else ""))
                    if r["noise_like"]:  # whiteness: χ²/n can be 1 while the residuals carry a signature
                        rho, pairs = Plotting._lag1([(data[n][0], data[n][1] / data[n][2]) for n in shown])
                        if pairs >= 10:
                            stats.append(f"lag-1 corr {rho:+.2f} (white: 0 ± {1 / np.sqrt(pairs):.2f})")
                    # Points beyond 3 sigma
                    beyond = int(np.sum(np.abs(z_row) > 3))
                    if r["noise_like"] and beyond:
                        stats.append(f"{beyond} beyond 3σ")
                    if hidden & {labels[n][1] for n in r["members"]}:
                        stats.append("shown datasets only")
                    r["header"].set_text("  ·  ".join(stats))
                    # Histogram of the shown residuals
                    if histogram and r["noise_like"]:
                        bins = np.linspace(*r["y_range"], 41)
                        bars = Plotting._horizontal_histogram(r["hx"], y_all, bins, color=Plotting.T.muted, alpha=0.6)
                        r["bars"] = [bars]
                        r["hx"].relim()  # lines and patches only: the bars are a collection
                        r["hx"].update_datalim(np.concatenate([p.vertices for p in bars.get_paths()]))
                        r["hx"].autoscale_view(scalex=True, scaley=False)
                # Title with the shown count and chi2/n
                if auto_title is not None:
                    z = np.concatenate(shown_z) if shown_z else np.zeros(0)
                    fig._suptitle.set_text(auto_title(z))


            # Axis labels and the legend: one entry per station
            axes[-1][0].set_xlabel(t_label)
            if histogram:
                axes[-1][1].set_xlabel("histogram\n(curve: white noise)", fontsize=8, color=Plotting.T.axis)

            handles = [Line2D([], [], ls="", marker="o", ms=5, color=color[o], label=o) for o in observers]
            if any_outliers:
                handles.append(Line2D([], [], ls="", marker="o", ms=6, mfc="none", mec=Plotting.T.flag, label="beyond 3σ"))
            if any_edited:
                handles.append(Line2D([], [], ls="", marker="x", ms=4, color=Plotting.T.muted, label="edited"))
            if trend:
                handles.append(Line2D([], [], color=Plotting.T.axis, lw=1.6, label="running median"))
            # Default title, updated with what is shown
            auto_title = None
            if title is None:
                what = {"postfit": "Post-fit residuals", "prefit": "Pre-fit residuals",
                        "smoothed": "Smoothed post-fit residuals"}[kind]

                def auto_title(z):
                    return "  ·  ".join([what] + ([iteration_label] if iteration_label else [])
                                        + [f"{z.size} observations"]
                                        + ([f"χ²/n = {Plotting._fmt(float(np.mean(z**2)))}"] if z.size else []))
            top = 1.0 - 0.1 / fig.get_figheight()
            fig.suptitle(title or "", x=0.125, ha="left", y=top, fontsize=11)
            refresh(set())
            fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.9, top + 0.005), ncol=len(handles),
                       handletextpad=0.2, columnspacing=1.2)
            # Clicking a station hides it and recomputes the statistics
            Plotting.interactive_legend(fig, on_toggle=refresh)
        return fig


    # ------------------------------------------------------------------------------------------------
    # State errors and their consistency with the covariance
    # ------------------------------------------------------------------------------------------------

    # χ² with 3 degrees of freedom: mean 3, 95 % and 99.73 % (3σ-equivalent) quantiles
    CHI2_3 = {"mean": 3.0, "95%": 7.815, "99.73%": 14.16}


    @staticmethod
    def _frame_axes(frame, center):
        """Center, axis labels and description of an error frame (:meth:`~scarabaeus.SolutionOD.mapped_state_errors`)."""
        return scb.SolutionOD._error_frame(frame, center)


    @staticmethod
    def state_errors(solution_it, true_trajectory, epochs=None, source="updates", use_smoothed=True, rtn_about=None):
        """Deprecated: use :meth:`SolutionOD.state_errors <scarabaeus.SolutionOD.state_errors>`.

        ``Plotting.state_errors(solution, truth, ...)`` is ``solution.state_errors(truth, ...)``.
        """
        warnings.warn("Plotting.state_errors is deprecated; use solution.state_errors(truth, ...)",
                      DeprecationWarning, stacklevel=2)
        return solution_it.state_errors(true_trajectory, epochs, source, use_smoothed, rtn_about)


    @staticmethod
    def _length_unit(values_km, quantity):
        """Display factor and unit for errors given in km or km/s."""
        peak = np.nanmax(np.abs(values_km))
        if quantity == "position":
            return (1e3, "m") if peak < 2.0 else (1.0, "km")
        return (1e6, "mm/s") if peak < 2e-3 else (1e3, "m/s")


    @staticmethod
    def _passes(t_meas, gap):
        """(start, end) of each group of measurement epochs separated by more than ``gap`` seconds."""
        t_meas = np.sort(t_meas)
        breaks = np.nonzero(np.diff(t_meas) > gap)[0] + 1
        return [(seg[0], seg[-1]) for seg in np.split(t_meas, breaks)]


    @staticmethod
    def plot_consistency(errors, truth=None, epochs=None, quantity="both", physical=True, style="line",
                         time_unit="auto", title=None, label=None, width=11.0, **mapping):
        """Is the estimation error consistent with the covariance?

        Rows, sharing the time axis, for position and velocity (``quantity="both"``, the default) or
        one of them:

        1. (``physical=True``) the error of each axis inside its ±3σ band, in display units, one row
           per quantity;
        2. the normalized errors e/σ of the three axes, with ±1σ and ±3σ bands and their histogram,
           one row per quantity;
        3. the Mahalanobis distance χ² = δᵀ P⁻¹ δ of the 3-D error of each quantity (position solid,
           velocity dashed), against the χ²(3) mean (3) and its 95 % and 99.73 % bounds, with its
           histogram against the χ²(3) density.

        Tracking periods (from the solution's measurement epochs) are shaded and the last measurement
        is marked, so the data arc and the prediction read at a glance. The samples are correlated in
        time, so the histograms are a visual check, not a statistical test. The same check for the
        parameters, at each update, is :meth:`plot_parameter_consistency`.

        Parameters
        ----------
        errors : dict or SolutionOD
            The output of :meth:`SolutionOD.mapped_state_errors <scarabaeus.SolutionOD.mapped_state_errors>`,
            or a solution, whose errors are then mapped here:
            ``plot_consistency(solution, truth, epochs, frame=..., source=...)`` is
            ``plot_consistency(solution.mapped_state_errors(truth, epochs, frame=..., source=...))``.
            Map them first when several plots use the same errors.
        truth, epochs : optional
            With a solution only: the truth and the epochs, as
            :meth:`~scarabaeus.SolutionOD.mapped_state_errors` takes them.
        quantity : {"both", "position", "velocity"}
        physical : bool
            Include the rows of physical errors.
        style : {"line", "scatter"}
            Lines through the evaluated epochs (default), or markers only. Scatter shows the tracking
            pattern when ``errors`` is evaluated at the measurement epochs, but the statistics are then
            averaged over those epochs, weighting the tracked periods; a uniform grid weights every
            epoch equally.
        time_unit : {"auto", "day", "hr", "min"}
        title, label : str, optional
            Figure title, and a short name of the solution for the default title.
        **mapping
            With a solution only: the other arguments of
            :meth:`~scarabaeus.SolutionOD.mapped_state_errors` (``frame``, ``center``, ``source``,
            ``body``, ...).

        Returns
        -------
        matplotlib.figure.Figure

        Raises
        ------
        TypeError
            For a solution without ``truth``, or for ``truth``, ``epochs`` or mapping arguments given
            with errors already mapped.

        Examples
        --------
        .. code-block:: python

            scb.Plotting.plot_consistency(solution, truth, frame="RTN", center="EARTH", source="updates")
        """
        # A solution: map its errors here; mapped errors: take them as they are
        if hasattr(errors, "mapped_state_errors"):
            if truth is None:
                raise TypeError("plot_consistency(solution, truth, ...) needs the truth")
            errors = errors.mapped_state_errors(truth, epochs, **mapping)
        elif truth is not None or epochs is not None or mapping:
            given = (["truth"] if truth is not None else []) + (["epochs"] if epochs is not None else []) + sorted(mapping)
            raise TypeError(f"{', '.join(given)}: only with a solution, not with errors already mapped")
        # Line or scatter style for the errors
        style_name = style
        draw = {"line": dict(lw=1.4),
                "scatter": dict(lw=0, marker="o", ms=2.6, mew=0, ls="")}[style]
        markers = {"line": dict(linestyle="-", marker="", linewidth=1.4),
                   "scatter": dict(markersize=2.6, mew=0)}[style]
        # Per quantity: errors, sigmas, normalized errors and chi2
        quantities = ["position", "velocity"] if quantity == "both" else [quantity]
        t = errors["t"]
        data = {}
        for q in quantities:
            block = slice(0, 3) if q == "position" else slice(3, 6)
            e = errors["error"][:, block]
            P = errors["covariance"][:, block, block]
            sigma = np.sqrt(np.einsum("nii->ni", P))
            data[q] = dict(e=e, sigma=sigma, z=e / sigma,
                           chi2=np.einsum("ni,ni->n", e, np.linalg.solve(P, e[..., None])[..., 0]))
        # Time axis, tracking passes and the data cutoff
        t0, t_scale, t_label = Plotting._elapsed_time_axis(t, time_unit)
        x = (t - t0) / t_scale
        passes = Plotting._passes(errors["measurement_epochs"], gap=3 * 3600.0)
        cutoff = (np.max(errors["measurement_epochs"]) - t0) / t_scale
        axis_colors = Plotting.T.cycle[:3]
        chi2_styles = {"position": (Plotting.T.ink, "-"), "velocity": (Plotting.T.axis, "--")}
        shade = Plotting.T.shade

        # Shade the tracking passes and mark the last measurement
        def mark_data(ax):
            for a, b in passes:
                ax.axvspan((a - t0) / t_scale, (b - t0) / t_scale, color=Plotting.T.tracking, alpha=0.10, lw=0, zorder=0)
            if cutoff < x.max():
                ax.axvline(cutoff, color=Plotting.T.label, lw=0.9, ls="--", zorder=1)

        n_q = len(quantities)
        with Plotting._styled():
            # Rows: physical errors (optional), normalized errors, chi2; histograms on the right
            heights = ([1.0] * n_q if physical else []) + [1.0] * n_q + [1.15]
            height = 0.9 + 2.0 * sum(heights)
            fig = plt.figure(figsize=(width, height))
            outer = fig.add_gridspec(len(heights), 1, height_ratios=heights, hspace=0.75, top=1.0 - 0.95 / height,
                                     bottom=0.45 / height)
            lower = [outer[r].subgridspec(1, 2, width_ratios=[6, 1], wspace=0.02) for r in range(len(heights))]
            row = 0
            shared = None

            # Physical errors: one panel per axis, with 1-3 sigma shaded
            if physical:
                for q in quantities:
                    e, sigma = data[q]["e"], data[q]["sigma"]
                    for j, name in enumerate(errors["axes"]):
                        factor, unit = Plotting._length_unit(np.concatenate([e[:, j], 3 * sigma[:, j]]), q)
                        ax = fig.add_subplot(outer[row].subgridspec(1, 3, wspace=0.3)[0, j], sharex=shared)
                        shared = shared or ax
                        mark_data(ax)
                        Plotting.draw_errors([ax], x, e[:, [j]] * factor, sigma[:, [j]] * factor, n_sigma=3,
                                                 error_color=axis_colors[j], sigma_color=Plotting.T.sigma, **markers)
                        ax.axhline(0, color=shade, lw=0.6)
                        ax.set_title(f"{q} {name}  (1, 2, 3σ shaded)", loc="left", fontsize=9.5, color=Plotting.T.text)
                        ax.set_ylabel(f"[{unit}]")
                        plt.setp(ax.get_xticklabels(), visible=False)
                    row += 1

            # Normalized errors, one row per quantity
            histograms = []
            for k, q in enumerate(quantities):
                z = data[q]["z"]
                ax_z = fig.add_subplot(lower[row][0, 0], sharex=shared)
                shared = shared or ax_z
                mark_data(ax_z)
                for n_sig, alpha in [(3, 0.07), (1, 0.12)]:
                    ax_z.axhspan(-n_sig, n_sig, color=shade, alpha=alpha, lw=0, zorder=0)
                ax_z.axhline(0, color=shade, lw=0.6)
                for j, name in enumerate(errors["axes"]):
                    ax_z.plot(x, z[:, j], color=axis_colors[j], label=name, **draw)
                z_limit = max(4.0, 1.1 * np.nanmax(np.abs(z)))
                ax_z.set_ylim(-z_limit, z_limit)
                ax_z.set_ylabel("e / σ")
                inside = np.mean(np.abs(z) <= 3, axis=0)
                ax_z.set_title(f"Normalized {q} error", loc="left", fontsize=10, color=Plotting.T.text, pad=15)
                ax_z.text(0, 1.02, "  ·  ".join(f"{name}: max |e/σ| {np.nanmax(np.abs(z[:, j])):.1f}, "
                                                f"{inside[j]:.0%} within 3σ" for j, name in enumerate(errors["axes"])),
                          transform=ax_z.transAxes, fontsize=8, color=Plotting.T.axis, va="bottom")
                if k == 0:
                    data_handles = [plt.Rectangle((0, 0), 1, 1, color=Plotting.T.tracking, alpha=0.25, label="tracking"),
                                    Line2D([], [], color=Plotting.T.label, lw=0.9, ls="--", label="last measurement")]
                    ax_z.legend(handles=ax_z.get_legend_handles_labels()[0] + data_handles, loc="lower right", ncol=5,
                                bbox_to_anchor=(1.0, 1.08), handlelength=1.5)
                plt.setp(ax_z.get_xticklabels(), visible=False)
                # Histogram of e/sigma against a unit Gaussian
                hz = fig.add_subplot(lower[row][0, 1], sharey=ax_z)
                bins = np.linspace(-z_limit, z_limit, 41)
                hz.hist(z.ravel(), bins=bins, orientation="horizontal", density=True, color=Plotting.T.muted, alpha=0.6, lw=0)
                grid_z = np.linspace(-z_limit, z_limit, 300)
                hz.plot(np.exp(-0.5 * grid_z**2) / np.sqrt(2 * np.pi), grid_z, color=Plotting.T.text, lw=1.0)
                for n_sig, alpha in [(3, 0.07), (1, 0.12)]:
                    hz.axhspan(-n_sig, n_sig, color=shade, alpha=alpha, lw=0)
                histograms.append(hz)
                row += 1

            # Mahalanobis χ² of each quantity (3 dof each, so they share the bounds)
            all_chi2 = np.concatenate([data[q]["chi2"] for q in quantities])
            ax_c = fig.add_subplot(lower[row][0, 0], sharex=shared)
            mark_data(ax_c)
            low = max(1e-2, 0.5 * np.nanmin(all_chi2[all_chi2 > 0])) if np.any(all_chi2 > 0) else 1e-2
            c_range = (min(low, 0.3), max(30.0, 2.0 * np.nanmax(all_chi2)))
            ax_c.axhspan(Plotting.CHI2_3["95%"], Plotting.CHI2_3["99.73%"], color=Plotting.T.warn, alpha=0.10, lw=0)
            ax_c.axhspan(Plotting.CHI2_3["99.73%"], c_range[1], color=Plotting.T.flag, alpha=0.10, lw=0)
            ax_c.axhline(Plotting.CHI2_3["mean"], color=shade, lw=0.8, ls=":")
            # chi2 per quantity, with its statistics
            stats = []
            for q in quantities:
                chi2 = data[q]["chi2"]
                color, line_style = chi2_styles[q]
                ax_c.plot(x, chi2, color=color, label=q, **{**draw, "ls": "" if style_name == "scatter" else line_style})
                stats.append(f"{q}: mean {np.nanmean(chi2):.3g}, {np.mean(chi2 <= Plotting.CHI2_3['95%']):.0%} below 95 %, "
                             f"max {np.nanmax(chi2):.3g}")
            ax_c.set_yscale("log")
            ax_c.set_ylim(*c_range)
            ax_c.set_ylabel("χ²  (3 dof)")
            ax_c.set_xlabel(t_label)
            ax_c.set_title("Mahalanobis distance of the error", loc="left", fontsize=10, color=Plotting.T.text, pad=27)
            ax_c.text(0, 1.02, "  ·  ".join(stats) + "\nconsistent: mean 3, median 2.37, 95 % of epochs below the 95 % "
                      "bound  ·  shaded: beyond 95 % / 99.73 %", transform=ax_c.transAxes, fontsize=8, color=Plotting.T.axis,
                      va="bottom", linespacing=1.4)
            if n_q > 1:
                ax_c.legend(loc="lower right", ncol=2, handlelength=2.2)
            # Histogram of chi2 against the chi2(3) density
            hc = fig.add_subplot(lower[row][0, 1], sharey=ax_c)
            log_bins = np.logspace(np.log10(c_range[0]), np.log10(c_range[1]), 41)
            hc.hist(np.clip(all_chi2, *c_range), bins=log_bins, orientation="horizontal", density=True, color=Plotting.T.muted,
                    alpha=0.6, lw=0)
            grid_c = np.logspace(np.log10(c_range[0]), np.log10(c_range[1]), 300)
            hc.plot(np.sqrt(grid_c / (2 * np.pi)) * np.exp(-grid_c / 2), grid_c, color=Plotting.T.text, lw=1.0)  # χ²(3) pdf
            hc.axhspan(Plotting.CHI2_3["95%"], Plotting.CHI2_3["99.73%"], color=Plotting.T.warn, alpha=0.10, lw=0)
            hc.axhspan(Plotting.CHI2_3["99.73%"], c_range[1], color=Plotting.T.flag, alpha=0.10, lw=0)
            # Histograms: no ticks or grid
            for h in histograms + [hc]:
                h.set_xticks([])
                h.tick_params(axis="y", labelleft=False)
                h.grid(False)
                h.spines["bottom"].set_visible(False)
            hc.set_xlabel("histogram\n(curve: consistent)", fontsize=8, color=Plotting.T.axis)

            # Default title: what, and in which frame
            if title is None:
                frame_text = errors.get("frame_text", "J2000 axes")
                what = "State" if n_q > 1 else quantity.title()
                title = "  ·  ".join(([label] if label else []) + [f"{what} error vs. covariance", frame_text])
            top = 1.0 - 0.1 / height
            fig.suptitle(title, x=0.125, ha="left", y=top, fontsize=11)
        return fig


    # ------------------------------------------------------------------------------------------------
    # Residuals pass by pass
    # ------------------------------------------------------------------------------------------------

    @staticmethod
    def _split_passes(data, labels, gap):
        """``[(observer, start, end, {dataset: index mask})]`` in time order.

        A pass is a run of one observer's epochs, all measurement types together, without a gap of
        more than ``gap`` seconds.
        """
        passes = []
        for observer in dict.fromkeys(obs for _, obs in labels.values()):
            members = [n for n in data if labels[n][1] == observer]
            t_all = np.sort(np.concatenate([data[n][0] for n in members]))
            breaks = np.nonzero(np.diff(t_all) > gap)[0] + 1
            for segment in np.split(t_all, breaks):
                a, b = segment[0], segment[-1]
                passes.append((observer, a, b, {n: (data[n][0] >= a) & (data[n][0] <= b) for n in members}))
        return sorted(passes, key=lambda p: p[1])


    @staticmethod
    def plot_residual_summary(source, kind="postfit", iteration="final", datasets=None, groups=None, gap_hours=2.0,
                              title=None, width=11.0, row_height=0.24):
        """Residual statistics pass by pass.

        One row per pass (an observer's continuous tracking; a gap of more than ``gap_hours`` starts a
        new pass), in time order. For each measurement type, two columns of the normalized residuals:

        - **mean** with its white-noise band ±3/√n: a mean outside it is a bias the fit did not absorb
          (a calibration error, a mismodeled delay, a dynamics error that differs from pass to pass);
        - **spread** (standard deviation) against 1 and its band 1 ± 3/√(2n): too large means the
          data are noisier than their weight, too small that they are over-weighted.

        Rows that fail either test are drawn in vermillion; the label of a pass gives its date, observer
        and number of points.

        Parameters
        ----------
        source, kind, iteration, datasets, groups
            As in :func:`plot_residuals`.
        gap_hours : float
            A gap longer than this starts a new pass.

        Returns
        -------
        matplotlib.figure.Figure
        """
        # Residuals without the edited points, by type and station
        data, iteration_label, known, _ = Plotting._load(source, kind, iteration)
        data = {n: tuple(v[~arrays[3]] for v in arrays[:3]) for n, arrays in data.items()}
        names = [n for n in (datasets or data) if n in data and len(data[n][0])]
        data = {n: data[n] for n in names}
        labels = {n: (groups or {}).get(n) or known[n] for n in names}
        types = list(dict.fromkeys(labels[n][0] for n in names))
        observers = list(dict.fromkeys(labels[n][1] for n in names))
        color = {obs: Plotting.T.cycle[i % len(Plotting.T.cycle)] for i, obs in enumerate(observers)}
        # Split into passes at gaps; colors and the day label of each pass
        passes = Plotting._split_passes(data, labels, gap_hours * 3600.0)
        flag_color = Plotting.T.flag
        shade = Plotting.T.shade

        # Row label of a pass: its UTC date, or days from the first pass without a leapseconds kernel
        def day(et):
            try:
                return scb.SpiceManager.et2utc(et)[5:10]  # MM-DD
            except Exception:
                return f"{(et - passes[0][1]) / 86400:.1f} d"

        # Statistics per (pass, type): mean, std, n of the normalized residuals
        stats = {}
        for p, (observer, a, b, masks) in enumerate(passes):
            for kind_label in types:
                z = np.concatenate([(data[n][1] / data[n][2])[masks[n]] for n in masks if labels[n][0] == kind_label]
                                   or [np.empty(0)])
                if z.size:
                    stats[p, kind_label] = (float(np.mean(z)), float(np.std(z, ddof=1)) if z.size > 1 else np.nan, z.size)

        with Plotting._styled():
            # Layout: one row per pass; per type, a mean and a spread panel
            n_rows = len(passes)
            height = 1.6 + row_height * n_rows
            fig = plt.figure(figsize=(width, height))
            outer = fig.add_gridspec(1, len(types), wspace=0.08, top=1.0 - 0.7 / height, bottom=0.9 / height)
            y = np.arange(n_rows)[::-1]
            # Row labels: day, station and point count
            row_labels = []
            for p, (observer, a, b, masks) in enumerate(passes):
                n_pass = sum(int(m.sum()) for m in masks.values())
                row_labels.append(f"{day(a)}  {observer}  ({n_pass})")
            flagged_rows = set()
            first_axis = None
            # Per type: mean and spread of each pass against white-noise bands
            for c, kind_label in enumerate(types):
                inner = outer[0, c].subgridspec(1, 2, width_ratios=[1.6, 1], wspace=0.08)
                ax_m = fig.add_subplot(inner[0, 0], sharey=first_axis)
                ax_s = fig.add_subplot(inner[0, 1], sharey=ax_m)
                first_axis = first_axis or ax_m
                means, spreads = [], []
                for p in range(n_rows):
                    if (p, kind_label) not in stats:
                        continue
                    mean, std, n = stats[p, kind_label]
                    # 3 sigma bands of the mean and of the spread for n points
                    mean_band, std_band = 3 / np.sqrt(n), 3 / np.sqrt(2 * max(n - 1, 1))
                    bad_mean = abs(mean) > mean_band
                    bad_std = np.isfinite(std) and abs(std - 1) > std_band
                    if bad_mean or bad_std:
                        flagged_rows.add(p)
                    c_obs = color[passes[p][0]]
                    # Mean with the band white noise allows for this n
                    ax_m.plot([-mean_band, mean_band], [y[p], y[p]], color=Plotting.T.band, lw=3.2, solid_capstyle="butt",
                              zorder=1)
                    ax_m.plot(mean, y[p], "o", ms=4.5, color=flag_color if bad_mean else c_obs, zorder=3,
                              mec=Plotting.T.background, mew=0.5)
                    # Spread against 1 ± its band
                    if np.isfinite(std):
                        ax_s.plot([1 - std_band, 1 + std_band], [y[p], y[p]], color=Plotting.T.band, lw=3.2,
                                  solid_capstyle="butt", zorder=1)
                        ax_s.plot(std, y[p], "D", ms=3.8, color=flag_color if bad_std else c_obs, zorder=3,
                                  mec=Plotting.T.background, mew=0.5)
                    means.append(mean)
                    spreads.append(std)
                # A thin line through each observer's means shows drifts from pass to pass
                for observer in observers:
                    rows_obs = [p for p in range(n_rows) if passes[p][0] == observer and (p, kind_label) in stats]
                    if len(rows_obs) > 2:
                        ax_m.plot([stats[p, kind_label][0] for p in rows_obs], [y[p] for p in rows_obs],
                                  color=color[observer], lw=0.7, alpha=0.45, zorder=2)
                # Reference lines, limits and labels
                ax_m.axvline(0, color=shade, lw=0.7)
                ax_s.axvline(1, color=shade, lw=0.7)
                m_limit = max(1.0, 1.15 * np.nanmax(np.abs(means)))
                ax_m.set_xlim(-m_limit, m_limit)
                ax_s.set_xlim(0, max(2.0, 1.1 * np.nanmax(spreads)))
                for ax in (ax_m, ax_s):
                    ax.grid(axis="y", visible=False)
                    ax.tick_params(axis="y", length=0)
                ax_m.set_xlabel("mean [σ]")
                ax_s.set_xlabel("spread [σ]")
                ax_m.set_title(kind_label, loc="left", fontsize=10, color=Plotting.T.text)
                plt.setp(ax_s.get_yticklabels(), visible=False)
                if c > 0:
                    plt.setp(ax_m.get_yticklabels(), visible=False)
            # Pass labels, flagged ones in red
            first_axis.set_yticks(y)
            first_axis.set_yticklabels(row_labels, fontsize=8, family="monospace")
            for p in flagged_rows:
                first_axis.get_yticklabels()[p].set_color(flag_color)
            first_axis.set_ylim(-0.7, n_rows - 0.3)

            # Title and legend
            if title is None:
                what = {"postfit": "Post-fit residuals by pass", "prefit": "Pre-fit residuals by pass"}[kind]
                title = "  ·  ".join([what] + ([iteration_label] if iteration_label else [])
                                     + [f"{n_rows} pass{'es' if n_rows != 1 else ''}", f"{len(flagged_rows)} flagged"])
            top = 1.0 - 0.1 / height
            fig.suptitle(title, x=0.125, ha="left", y=top, fontsize=11)
            handles = [Line2D([], [], ls="", marker="o", ms=5, color=color[o], label=o) for o in observers]
            handles += [Line2D([], [], color=Plotting.T.band, lw=3.2, label="white-noise band (3σ of the statistic)"),
                        Line2D([], [], ls="", marker="o", ms=5, color=flag_color, label="outside the band")]
            fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.12, 0.05 / height), ncol=len(handles),
                       handletextpad=0.3, columnspacing=1.2)
        return fig


    # ------------------------------------------------------------------------------------------------
    # What the data taught the filter
    # ------------------------------------------------------------------------------------------------

    @staticmethod
    def _epoch_record(source, epoch=None):
        """:meth:`SolutionOD.epoch_record <scarabaeus.SolutionOD.epoch_record>`, a saved file read once
        while it is unchanged (:meth:`_read_saved`)."""
        if epoch is None and isinstance(source, (str, Path)):
            source = Plotting._read_saved(source)
        return scb.SolutionOD.epoch_record(source, epoch)


    @staticmethod
    def _rows_from_solution(record, frame, center, origin, truth, truth_values):
        """One dict per state element: label, prior/posterior value and σ, truth, display unit."""
        # A priori, posterior and truth in the frame asked for
        epoch_solution = scb.SolutionOD.solution_at_epoch(record, frame, center, origin, truth, truth_values)
        prior_x, prior_P, post_x, post_P, true_x = (epoch_solution[k] for k in
                                                    ("prior_x", "prior_P", "post_x", "post_P", "true_x"))
        components, axes = epoch_solution["components"], epoch_solution["axes"]
        shared = Plotting._shared_names(components)

        rows = []
        for c in components:
            name, start, dim = c["name"], c["index_start"], c["dim"]
            owner = Plotting._owner_suffix(c, shared)
            # Display units of the component
            unit = c["units"]["name"] if c.get("units") else ""
            factor = 1.0
            if name == "position":
                factor, unit = 1.0, "km"
            elif name == "velocity":
                factor, unit = 1e6, "mm/s"
            elif "RU" in name:
                unit = "RU"
            elif unit == "unitless":
                unit = ""
            # One row per element, labelled by axis or index
            for k in range(dim):
                i = start + k
                if name in ("position", "velocity"):
                    label = f"{name} {axes[k]}{owner}"
                else:
                    label = name + (f"[{k}]" if dim > 1 else "") + owner
                rows.append(dict(label=label, group=name, owner=c.get("owner", ""), considered=c["estimation"] == "considered",
                                 prior=prior_x[i], prior_sigma=np.sqrt(prior_P[i, i]), post=post_x[i],
                                 post_sigma=np.sqrt(post_P[i, i]), truth=true_x[i], factor=factor, unit=unit))
        return rows


    @staticmethod
    def _shared_names(components) -> set:
        """Names of the components that more than one owner has (two bodies' positions, two stations' biases)."""
        owners = {}
        for c in components:
            owners.setdefault(c["name"], set()).add((c.get("spice_id"), c.get("owner")))
        return {name for name, held in owners.items() if len(held) > 1}


    @staticmethod
    def _owner_suffix(component, shared) -> str:
        """`` (owner)`` for a component whose name another owner shares, else nothing."""
        owner = component.get("owner")
        return f" ({owner})" if component["name"] in shared and owner else ""


    @staticmethod
    def _value_text(value, sigma, unit):
        """'12.3 ± 0.4 km' with a precision set by σ."""
        if not np.isfinite(sigma) or sigma == 0:
            return f"{value:.4g} {unit}".strip()
        digits = max(0, -int(np.floor(np.log10(sigma))) + 1)
        if abs(value) >= 1e5 or digits > 6:
            return f"{value:.3e} ± {sigma:.2g} {unit}".strip()
        return f"{value:.{digits}f} ± {sigma:.2g} {unit}".strip()


    @staticmethod
    def plot_parameter_learning(source, truth=None, truth_values=None, frame="LOS", center="SUN", origin="SUN",
                                components=None, title=None, width=11.0, row_height=0.32):
        """What did the data teach the filter?

        One row per estimated (or considered) quantity at the solution epoch, grouped by state
        component. Position and velocity are shown along the line of sight from Earth and in the plane
        of sky by default (``frame="LOS"``), where what tracking determines and what it does not is
        plain.

        - **Left: σ_post / σ_prior** on a log scale. Near 1, the data added nothing and the result is
          the a priori (shaded "prior-dominated"); far below 1, the data determined the quantity.
        - **Middle: the move**, (value − a priori) / σ_prior. The a-priori ±1σ is the gray band, the
          posterior ±1σ the dark bar, the estimate the dot, the truth (when given) the diamond.
        - **Right:** a priori → estimate, in physical units.

        With considered parameters the posterior σ include their uncertainty (the consider covariance).

        Parameters
        ----------
        source : SolutionOD, str, Path or dict
            A solution, or a saved one (Scarabaeus 2.0 JSON, which stores the a priori and the solution at its
            epoch).
        truth : Body, optional
            Body whose ephemeris gives the true position and velocity (simulations).
        truth_values : dict, optional
            ``{component name: true value(s)}`` for the parameters, e.g. ``{"eta_srp": 11 / 15}``.
        frame : {"LOS", "RTN", "J2000"}
            As in :meth:`SolutionOD.mapped_state_errors <scarabaeus.SolutionOD.mapped_state_errors>`.
        center, origin : str
            Center of the orbit for ``frame="RTN"`` (the Sun by default), and origin of the solution's state.
        components : list of str, optional
            State components to show, in order. Default: all.

        Returns
        -------
        matplotlib.figure.Figure
        """
        # One row per estimated element, optionally only some components
        source = Plotting._epoch_record(source)
        rows = Plotting._rows_from_solution(source, frame, center, origin, truth, truth_values)
        if components:
            rows = [r for c in components for r in rows if r["group"] == c]
        n = len(rows)
        y = np.arange(n)[::-1]
        shade, dark, flag = Plotting.T.shade, Plotting.T.accent, Plotting.T.flag

        # Posterior/prior sigma, and the move from the a priori in prior sigmas
        ratio = np.array([r["post_sigma"] / r["prior_sigma"] for r in rows])
        move = np.array([(r["post"] - r["prior"]) / r["prior_sigma"] for r in rows])
        post_band = np.array([r["post_sigma"] / r["prior_sigma"] for r in rows])
        true_move = np.array([(r["truth"] - r["prior"]) / r["prior_sigma"] for r in rows])

        with Plotting._styled():
            # Three columns: information gained, move, values
            height = 1.5 + row_height * n
            fig = plt.figure(figsize=(width, height))
            grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.2, 1.35], wspace=0.05,
                                    top=1.0 - 0.8 / height, bottom=0.75 / height, left=0.17, right=0.98)
            ax_r = fig.add_subplot(grid[0, 0])
            ax_m = fig.add_subplot(grid[0, 1], sharey=ax_r)
            ax_t = fig.add_subplot(grid[0, 2], sharey=ax_r)

            # Group separators (between components, and between owners of one)
            for k in range(1, n):
                if (rows[k]["group"], rows[k]["owner"]) != (rows[k - 1]["group"], rows[k - 1]["owner"]):
                    for ax in (ax_r, ax_m, ax_t):
                        ax.axhline(y[k] + 0.5, color=Plotting.T.rule, lw=0.6)

            # σ_post / σ_prior
            smallest = np.nanmin(ratio[ratio > 0]) if np.any(ratio > 0) else 1e-2
            # Log axis down to the smallest ratio
            low = 10.0 ** np.floor(np.log10(0.5 * smallest))
            ax_r.axvspan(0.7, 1.5, color=shade, alpha=0.10, lw=0)
            for k, r in enumerate(rows):
                c = Plotting.T.muted if r["considered"] else dark
                ax_r.plot([ratio[k], 1.0], [y[k], y[k]], color=c, lw=2.4, alpha=0.35, solid_capstyle="butt")
                ax_r.plot(ratio[k], y[k], "o", ms=5, color=c, mec=Plotting.T.background, mew=0.5, zorder=3)
            ax_r.set_xscale("log")
            ax_r.set_xlim(low, 1.5)
            ax_r.axvline(1.0, color=shade, lw=0.7)
            ax_r.set_xlabel("σ posterior / σ a priori")
            ax_r.set_title("Information from the data", loc="left", fontsize=10, color=Plotting.T.text)

            # Move from the a priori
            limit = max(3.0, 1.15 * np.nanmax(np.abs(np.r_[move + post_band, move - post_band,
                                                             true_move[np.isfinite(true_move)]])))
            # Symmetric axis wide enough for every estimate, its band and the truth; +-1 prior sigma shaded
            ax_m.axvspan(-1, 1, color=shade, alpha=0.10, lw=0)
            ax_m.axvline(0, color=shade, lw=0.7)
            for k, r in enumerate(rows):
                c = Plotting.T.muted if r["considered"] else dark
                ax_m.plot([move[k] - post_band[k], move[k] + post_band[k]], [y[k], y[k]], color=c, lw=3.0,
                          solid_capstyle="butt", alpha=0.55)
                ax_m.plot(move[k], y[k], "o", ms=5, color=c, mec=Plotting.T.background, mew=0.5, zorder=3)
                if np.isfinite(true_move[k]):
                    off = abs(move[k] - true_move[k]) > 3 * post_band[k]
                    ax_m.plot(true_move[k], y[k], "D", ms=4.5, mfc="none", mec=flag if off else Plotting.T.text, mew=1.1, zorder=4)
            ax_m.set_xlim(-limit, limit)
            ax_m.set_xlabel("(value − a priori) / σ a priori")
            ax_m.set_title("Estimate against the a priori", loc="left", fontsize=10, color=Plotting.T.text)

            # Values
            ax_t.set_xlim(0, 1)
            ax_t.axis("off")
            for k, r in enumerate(rows):
                # Position and velocity as changes; other values as a priori -> estimate
                f, u = r["factor"], r["unit"]
                if r["group"] in ("position", "velocity"):  # changes: absolute positions are ~1e8 km
                    text = f"{(r['post'] - r['prior']) * f:+8.3g} ± {r['post_sigma'] * f:<7.2g} {u:<4s} (σ a priori {r['prior_sigma'] * f:.3g})"
                else:
                    text = (f"{Plotting._value_text(r['prior'] * f, r['prior_sigma'] * f, '')}  →  "
                            f"{Plotting._value_text(r['post'] * f, r['post_sigma'] * f, u)}")
                if r["considered"]:
                    text += "   (considered)"
                ax_t.text(0.03, y[k], text, va="center", fontsize=7.5, family="monospace", color=Plotting.T.label)
            ax_t.set_title("a priori → estimate\n(position, velocity: change from the a priori)", loc="left", fontsize=8.5,
                           color=Plotting.T.axis)

            # Row labels on the left panel only
            for ax in (ax_r, ax_m):
                ax.grid(axis="y", visible=False)
                ax.tick_params(axis="y", length=0)
            ax_r.set_yticks(y)
            ax_r.set_yticklabels([r["label"] for r in rows], fontsize=8.5)
            plt.setp(ax_m.get_yticklabels(), visible=False)
            ax_r.set_ylim(-0.7, n - 0.3 + 0.9)

            if title is None:
                frame_text = "position and velocity: " + Plotting._frame_axes(frame, center)[2]
                title = f"What the data determined  ·  {frame_text}"
            top = 1.0 - 0.1 / height
            fig.suptitle(title, x=0.17, ha="left", y=top, fontsize=11)
            # Legend
            handles = [Line2D([], [], ls="", marker="o", ms=5, color=dark, label="estimate"),
                       Line2D([], [], color=dark, lw=3, alpha=0.55, label="± 1σ posterior"),
                       plt.Rectangle((0, 0), 1, 1, color=shade, alpha=0.18, label="± 1σ a priori  /  prior-dominated (ratio > 0.7)")]
            if np.any(np.isfinite(true_move)):
                handles += [Line2D([], [], ls="", marker="D", ms=5, mfc="none", mec=Plotting.T.text, label="truth"),
                            Line2D([], [], ls="", marker="D", ms=5, mfc="none", mec=flag, label="truth beyond 3σ")]
            if any(r["considered"] for r in rows):
                handles.append(Line2D([], [], ls="", marker="o", ms=5, color=Plotting.T.muted, label="considered"))
            fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.17, 0.05 / height), ncol=len(handles),
                       handletextpad=0.3, columnspacing=1.2)
        return fig


    # ------------------------------------------------------------------------------------------------
    # Parameters over time
    # ------------------------------------------------------------------------------------------------

    # Base names of the piecewise Gauss–Markov parameters: three elements per batch, one batch active at a time
    _PIECEWISE = ("a_pfogm", "beta_pfogm")
    # Stochastic parameters, for an estimate history that does not record its components' dynamics
    _STOCHASTIC = ("a_fogm", "a_pfogm")
    # Base units shown with an SI prefix that suits the values: (factor to the base, base unit)
    _PREFIXED = {"km": (1e3, "m"), "km/sec": (1e3, "m/s"), "km/sec^2": (1e3, "m/s²")}


    @staticmethod
    def _parameter_source(source, use_smoothed):
        """The estimate history of a source, the a priori of its components (:meth:`_apriori_components`), its
        measurement epochs and the solution it came from (``None`` for an estimate history)."""
        if isinstance(source, scb.EstimateHistory):
            return source, {}, np.asarray(source.epochs.et, dtype=float).ravel(), None
        if hasattr(source, "estimate_history"):
            history = source.estimate_history(smoothed=bool(use_smoothed))
            sequence = getattr(getattr(source, "filter", None), "flag_sequence", False)
            apriori = Plotting._apriori_components(source._apriori_metadata(), getattr(source, "_state_components", None),
                                                   source._legs_metadata() if sequence else None)
            return history, apriori, np.asarray(source.timestamps, dtype=float).ravel(), source
        raise TypeError(
            f"The parameter plots read a SolutionOD or an EstimateHistory, not {type(source).__name__}: a saved solution "
            "does not keep the reference trajectory the estimate at each update is formed on"
        )


    @staticmethod
    def _apriori_components(apriori, components, legs=None):
        """``{(name, spice_id, owner name): (value, sigma)}`` of a solution's a priori (``_apriori_metadata`` and its
        ``state_components``), NaN where it is unknown; P0 of a sequence covers its first leg only."""
        if not apriori or not components:
            return {}
        state = apriori.get("state")
        out = {}
        for c in components:
            value = (np.asarray(state, dtype=float)[c["index_start"]:c["index_end"]] if state is not None
                     else np.full(c["dim"], np.nan))
            out[(c["name"], c.get("spice_id"), c.get("owner"))] = (value, np.full(c["dim"], np.nan))
        P0 = apriori.get("covariance")
        layout = components if apriori.get("covariance_layout", "state_components") == "state_components" else (
            (legs or [{}])[0].get("components"))
        if P0 is not None and layout:
            sigma = np.sqrt(np.clip(np.diag(np.asarray(P0, dtype=float)), 0.0, None))
            for c in layout:
                key = (c["name"], c.get("spice_id"), c.get("owner"))
                if key in out and sigma.size >= c["index_end"]:
                    out[key] = (out[key][0], sigma[c["index_start"]:c["index_end"]])
        return out


    @staticmethod
    def _apriori_of(apriori, key):
        """The a priori ``(value, sigma)`` of an estimate-history key ``(name, owner)``, or ``None``.

        The owner is matched by SPICE id and, when both have one, by name: a station at the geocentre shares the
        Earth's id."""
        name, owner = key
        sid, owner_name = getattr(owner, "spice_id", None), getattr(owner, "name", None)
        for (c_name, c_sid, c_owner), prior in apriori.items():
            if c_name != name:
                continue
            if owner_name is not None and c_owner is not None and c_owner != owner_name:
                continue
            if (sid is not None and c_sid == sid) or (sid is None and c_owner == owner_name):
                return prior
        return None


    @staticmethod
    def _piecewise_grid(solution, owner):
        """``(t0, batch length, n_batches)`` of ``owner``'s piecewise Gauss–Markov batches, TDB seconds, from a
        solution's force models; ``None`` when they cannot be found."""
        filt = getattr(solution, "filter", None)
        sid = getattr(owner, "spice_id", None)
        sequence = getattr(getattr(filt, "trajectory", None), "sequence_definition", None)
        propagators = [getattr(filt, "propagator", None)] + list(getattr(sequence, "props", None) or [])
        for propagator in propagators:
            models = getattr(propagator, "_force_models", None)
            for fm in (models if isinstance(models, (list, tuple)) else [models] if models is not None else []):
                if getattr(getattr(fm, "_primary_body", None), "spice_id", None) != sid:
                    continue
                # The model built for the propagation knows its grid; otherwise its configuration does
                built = (getattr(fm, "_force_models", None) or {}).get("PiecewiseFirstOrderGaussMarkov")
                if built is not None:
                    return float(built._t0), float(built._batch_length), int(built._n_batches)
                t0, length, n = getattr(fm, "_t0_config", None), getattr(fm, "pfogm_batch_length", None), \
                    getattr(fm, "pfogm_n_batches", None)
                if t0 is not None and length is not None and n:
                    seconds = float(np.ravel(scb.ArrayWUnits.values_in(length, scb.Units.get_units("sec")))[0])
                    return float(np.ravel(getattr(t0, "et", t0))[0]), seconds, int(n)
        return None


    @staticmethod
    def _active_batch(ets, grid):
        """The batch active at each epoch, as PiecewiseFirstOrderGaussMarkov finds it (the closing epoch of the
        grid in the last batch)."""
        t0, length, n = grid
        return np.clip(np.floor((np.asarray(ets, dtype=float) - t0) / length).astype(int), 0, n - 1)


    @staticmethod
    def _prefixed_unit(units, peak):
        """(factor, label) to show values in ``units`` whose size is ``peak``: km, km/s and km/s² with the SI
        prefix that brings ``peak`` between 1 and 1000, any other units as they are."""
        text = "" if units is None else str(units)
        if text not in Plotting._PREFIXED:
            return 1.0, "" if text in ("unitless", "None") else text
        to_base, base = Plotting._PREFIXED[text]
        exponent = 0 if not np.isfinite(peak) or peak <= 0 else int(np.floor(np.log10(peak * to_base) / 3) * 3)
        exponent = int(np.clip(exponent, -9, 3))
        prefix = {3: "k", 0: "", -3: "m", -6: "µ", -9: "n"}[exponent]
        return to_base / 10.0 ** exponent, prefix + base


    @staticmethod
    def _parameter_elements(history, keys, solution, ets, truth, truth_values, apriori):
        """Each parameter of ``keys`` as :meth:`plot_parameters` and :meth:`plot_parameter_consistency` show it.

        A dict per parameter: ``key``, ``units``, ``dynamics``, ``considered``, ``piecewise``, ``size`` (of the
        whole parameter), a label per element shown, and at every row (N, m) the estimate, its sigma, the truth
        (``None`` without one), the a priori value and sigma, and ``columns``, the column of each element in the
        parameter's covariance block; ``breaks`` are the rows after which a line breaks (tracking gaps of more
        than three hours, and batch changes). A piecewise Gauss–Markov parameter is shown per axis in the batch
        active at each row, when the solution's force models give its batch grid; every element otherwise."""
        from scarabaeus.environment.ParameterHistory import ParameterHistory
        from scarabaeus.environment.StateDefinition import StateDefinition

        gaps = np.diff(ets) > 3 * 3600.0
        out = []
        for key in keys:
            name, owner = key
            value = history[key]
            units = getattr(getattr(value, "quantity", value), "units", None)
            est, sig = Plotting._values(value), Plotting._values(history.sigma(key))
            size = est.shape[1]
            dynamics = history.dynamics(key) or ("dynamic" if (StateDefinition.numbered_base_name(name) or name)
                                                 in Plotting._STOCHASTIC else "static")
            true = Plotting._truth_of(key, ets, units, size, truth, truth_values)
            true = None if true is None else np.asarray(true, dtype=float)
            prior = Plotting._apriori_of(apriori, key)
            prior_x = np.tile(prior[0], (len(ets), 1)) if prior is not None else np.full_like(est, np.nan)
            prior_s = np.tile(prior[1], (len(ets), 1)) if prior is not None else np.full_like(est, np.nan)
            columns = np.tile(np.arange(size), (len(ets), 1))
            breaks = gaps.copy()
            # A piecewise parameter: per axis, the batch active at each row
            grid = (Plotting._piecewise_grid(solution, owner)
                    if StateDefinition.numbered_base_name(name) in Plotting._PIECEWISE and size % 3 == 0 and size > 3
                    else None)
            piecewise = grid is not None and size == 3 * grid[2]
            if piecewise:
                batch = Plotting._active_batch(ets, grid)
                columns = 3 * batch[:, None] + np.arange(3)
                est, sig, prior_x, prior_s = (np.take_along_axis(a, columns, axis=1)
                                              for a in (est, sig, prior_x, prior_s))
                true = None if true is None else np.take_along_axis(true, columns, axis=1)
                breaks |= np.diff(batch) != 0
            shown = est.shape[1]
            owner_label = owner if isinstance(owner, str) else ParameterHistory._owner_label(owner)
            labels = [f"{name}{f'[{j}]' if shown > 1 else ''}  ·  {owner_label}" for j in range(shown)]
            out.append(dict(key=key, units=units, dynamics=dynamics, considered=history.estimation(key) == "considered",
                            piecewise=piecewise, size=size, labels=labels, est=est, sig=sig, truth=true, prior=prior_x,
                            prior_sigma=prior_s, columns=columns, breaks=breaks))
        return out


    @staticmethod
    def _truth_of(key, ets, units, size, truth, truth_values):
        """The truth of a parameter at ``ets``, (N, size) in ``units``: a constant of ``truth_values`` (by
        ``(name, owner name)``, then by name), else ``truth``'s parameters; ``None`` without either."""
        name, owner = key
        owner_name = str(getattr(owner, "name", owner)).lower()
        values = truth_values or {}
        mine = [v for k, v in values.items() if isinstance(k, tuple) and k[0] == name
                and str(getattr(k[1], "name", k[1])).lower() == owner_name]
        value = mine[0] if mine else values.get(name)
        if value is not None:
            return np.broadcast_to(np.atleast_1d(np.asarray(value, dtype=float)).ravel()[:size], (len(ets), size))
        if truth is not None:
            values = Plotting._truth_parameter(truth, key, ets, units, size)
            return None if np.all(np.isnan(values)) else values
        return None


    @staticmethod
    def _candle_rows(x, finite, n):
        """Rows drawn as candles: every finite row, or, past ``n``, the last one of each of ``n`` equal bins of
        ``x``."""
        rows = np.flatnonzero(finite)
        if rows.size <= n:
            return rows
        edges = np.linspace(x[rows[0]], x[rows[-1]], n + 1)
        bins = np.clip(np.searchsorted(edges, x[rows], side="right") - 1, 0, n - 1)
        return rows[np.r_[np.flatnonzero(np.diff(bins)), rows.size - 1]]


    @staticmethod
    def _broken(x, ys, breaks):
        """``x`` and each of ``ys`` with NaN between the rows ``breaks`` separates, so lines and bands do not join
        them."""
        cut = np.flatnonzero(breaks) + 1
        return np.insert(np.asarray(x, dtype=float), cut, np.nan), [np.insert(np.asarray(y, dtype=float), cut, np.nan)
                                                                    for y in ys]


    @staticmethod
    def plot_parameters(source, parameters=None, truth=None, truth_values=None, use_smoothed=False, candles=40,
                        time_unit="auto", title=None, width=11.0, row_height=1.9):
        """How did each parameter's estimate move with the data?

        One row of panels per parameter, grouped by owner (spacecraft, station or body) in state order and
        sharing the time axis; a parameter with several elements has a panel per element, three to a row. Each
        panel follows the estimate after every update (:meth:`SolutionOD.estimate_history
        <scarabaeus.SolutionOD.estimate_history>`), in the units the solution gives the parameter (lengths, speeds
        and accelerations with the SI prefix that suits their size):

        - **static** parameters as candles: at each update the estimate (tick), its ±1σ (box) and ±3σ (whiskers),
          over the a priori value (dashed) with its ±1σ and ±3σ shaded, when the source has them. With more updates
          than ``candles``, the last update of each of ``candles`` equal stretches of time is drawn, and a thin line
          follows the estimate through every update;
        - **stochastic** parameters (Gauss–Markov ones, and any other the state defines as dynamic) as a band: the
          estimate with its ±1σ and ±3σ, broken where the tracking stops for more than three hours. A piecewise
          Gauss–Markov parameter (``a_pfogm``, ``beta_pfogm``) shows, per axis, the batch active at each update when
          the solution's force models give its batch grid, and every element otherwise.

        With a truth, the true value is a line (the whiskers of the candles it falls outside of are flagged), and the
        line under each panel's title gives the largest |e/σ| and the share of updates whose estimate is within 3σ
        of it, as :meth:`plot_consistency` does for position and velocity (:meth:`plot_parameter_consistency` gives
        e/σ of every parameter on one axis and their joint χ²). Considered parameters are drawn in gray.
        Tracking periods are shaded and a sequence's leg changes dashed.

        Parameters
        ----------
        source : SolutionOD or EstimateHistory
            A solution (its estimate history, and the a priori it started from) or an estimate history (without an
            a priori).
        parameters : list, optional
            The parameters, in the order shown: names, or ``(name, owner)`` with the owner as an object, its name or
            its SPICE id (a name two owners share needs its owner). Default: every component but positions and
            velocities, grouped by owner.
        truth : Trajectory, optional
            A trajectory carrying the parameters (:meth:`Trajectory.parameter_history
            <scarabaeus.Trajectory.parameter_history>`), matched as :meth:`plot_parameters_errors` matches them and
            read at each update, so a stochastic parameter's truth varies in time.
        truth_values : dict, optional
            True values as constants, ``{name: value(s)}`` or ``{(name, owner name): value(s)}``, as in
            :meth:`plot_parameter_learning`; they take precedence over ``truth``.
        use_smoothed : bool, optional
            The smoothed estimates (a solution with a smoother pass) instead of the filtered ones, which show what
            each update did. Defaults to ``False``.
        candles : int, optional
            Most candles in a panel. Defaults to 40.
        time_unit : {"auto", "day", "hr", "min"}
        title : str, optional
        width, row_height : float, optional
            Width of the figure and height of a row of panels, in inches.

        Returns
        -------
        matplotlib.figure.Figure

        Raises
        ------
        TypeError
            For a source other than a SolutionOD or an EstimateHistory.
        ValueError
            If there is no parameter to show, or no covariance history to give the sigmas.
        KeyError
            If ``parameters`` names a component the source does not have.

        Examples
        --------
        .. code-block:: python

            scb.Plotting.plot_parameters(solution, truth=truth_trajectory)
            scb.Plotting.plot_parameters(solution.estimate_history(), parameters=["eta_srp", ("range_bias", "DSS-14")])
        """
        from scarabaeus.environment.ParameterHistory import ParameterHistory

        # The estimates, their a priori and the epochs to read them on
        history, apriori, t_meas, solution = Plotting._parameter_source(source, use_smoothed)
        keys = history.parameters() if parameters is None else [history._entry(p)[:2] for p in parameters]
        if not keys:
            raise ValueError("The source has no parameter to plot: its state holds only positions and velocities.")
        if parameters is None:  # grouped by owner, in order of appearance; state order within
            owners = list(dict.fromkeys(ParameterHistory._owner_label(owner) for _, owner in keys))
            keys = sorted(keys, key=lambda k: owners.index(ParameterHistory._owner_label(k[1])))
        ets = np.asarray(history.epochs.et, dtype=float).ravel()
        t0, t_scale, t_label = Plotting._elapsed_time_axis(ets, time_unit)
        x = (ets - t0) / t_scale

        # One panel per element shown: estimate, sigma, truth and a priori at every row, and how to draw it
        panels = []
        for group, p in enumerate(Plotting._parameter_elements(history, keys, solution, ets, truth, truth_values,
                                                                apriori)):
            for j, label in enumerate(p["labels"]):
                panels.append(dict(
                    group=group, label=label, notes=["active batch"] * p["piecewise"] + ["considered"] * p["considered"],
                    est=p["est"][:, j], sig=p["sig"][:, j], truth=None if p["truth"] is None else p["truth"][:, j],
                    prior=p["prior"][:, j], prior_sigma=p["prior_sigma"][:, j], static=p["dynamics"] != "dynamic",
                    breaks=p["breaks"], units=p["units"], considered=p["considered"]))

        # Rows of at most three panels, a parameter's elements together
        rows = []
        for group in range(len(keys)):
            elements = [p for p in panels if p["group"] == group]
            rows += [elements[k:k + 3] for k in range(0, len(elements), 3)]
        n_rows = len(rows)
        passes = Plotting._passes(t_meas if t_meas.size else ets, gap=3 * 3600.0)
        legs = history.legs
        accent, muted = Plotting.T.accent, Plotting.T.muted
        flagged_any = False

        with Plotting._styled():
            # Header: the title, the legend's rows and the first row's panel titles; between rows, the panel titles
            n_legend = (3 * len({p["static"] for p in panels}) + 1 + any(np.any(np.isfinite(p["prior"])) for p in panels)
                        + 2 * any(p["truth"] is not None for p in panels))
            header = 0.55 + 0.22 * int(np.ceil(n_legend / 6)) + 0.45
            gap = 0.62
            height = header + 0.55 + row_height * n_rows
            fig = plt.figure(figsize=(width, height))
            outer = fig.add_gridspec(n_rows, 1, hspace=gap / max(row_height - gap, 0.3), top=1.0 - header / height,
                                     bottom=0.55 / height, left=0.085, right=0.98)
            shared_x = None
            for r, row in enumerate(rows):
                grid_r = outer[r].subgridspec(1, len(row), wspace=0.22)
                panel_inches = width * 0.9 / len(row)
                for c, p in enumerate(row):
                    ax = fig.add_subplot(grid_r[0, c], sharex=shared_x)
                    shared_x = shared_x or ax
                    color = muted if p["considered"] else accent
                    finite = np.isfinite(p["est"]) & np.isfinite(p["sig"])
                    true = p["truth"]
                    # Display units: from the size of the estimates, their 3σ, the truth and the a priori
                    sizes = np.r_[np.abs(p["est"][finite]) + 3 * p["sig"][finite],
                                  [] if true is None else np.abs(true[np.isfinite(true)]),
                                  np.abs(p["prior"][np.isfinite(p["prior"])])]
                    factor, unit = Plotting._prefixed_unit(p["units"], np.nanmax(sizes) if sizes.size else np.nan)
                    e, s, pr, ps = (a * factor for a in (p["est"], p["sig"], p["prior"], p["prior_sigma"]))
                    t_true = None if true is None else true * factor
                    # Tracking periods and leg changes
                    for a, b in passes:
                        ax.axvspan((a - t0) / t_scale, (b - t0) / t_scale, color=Plotting.T.tracking, alpha=0.10,
                                   lw=0, zorder=0)
                    if legs is not None:
                        for i in np.flatnonzero(np.diff(legs) != 0):
                            ax.axvline(x[i + 1], color=Plotting.T.label, lw=0.8, ls="--", zorder=1)
                    # A priori: its value dashed, its 1σ and 3σ shaded (step-wise: a piecewise batch's changes)
                    if np.any(np.isfinite(pr)):
                        for k_sig, alpha in ((3, 0.05), (1, 0.10)):
                            ax.fill_between(x, pr - k_sig * ps, pr + k_sig * ps, step="post", color=Plotting.T.shade,
                                            alpha=alpha, lw=0, zorder=0.5)
                        ax.plot(x, pr, drawstyle="steps-post", color=Plotting.T.label, lw=0.9, ls="--", zorder=1.5)
                    shown = finite.copy()
                    if p["static"]:
                        # Candles: whiskers ±3σ, box ±1σ, tick at the estimate; a thin line through every update
                        rows_c = Plotting._candle_rows(x, finite, candles)
                        shown = np.zeros_like(finite)
                        shown[rows_c] = True
                        box = float(np.clip(0.5 * panel_inches * 72.0 / max(rows_c.size, 1), 2.5, 7.0))
                        xl, yl = Plotting._broken(x[finite], [e[finite]], np.zeros(max(finite.sum() - 1, 0), bool))
                        ax.plot(xl, yl[0], color=color, lw=0.7, alpha=0.45, zorder=2)
                        off = np.zeros(rows_c.size, dtype=bool)
                        if t_true is not None:
                            off = np.abs(e[rows_c] - t_true[rows_c]) > 3 * s[rows_c]
                            flagged_any |= bool(np.any(off))
                        for mask, whisker in ((~off, color), (off, Plotting.T.flag)):
                            if np.any(mask):
                                rr = rows_c[mask]
                                ax.vlines(x[rr], e[rr] - 3 * s[rr], e[rr] + 3 * s[rr], color=whisker, lw=1.0, zorder=3)
                        ax.vlines(x[rows_c], e[rows_c] - s[rows_c], e[rows_c] + s[rows_c], color=color, lw=box,
                                  alpha=0.45, zorder=3)
                        ax.plot(x[rows_c], e[rows_c], ls="", marker="_", ms=1.7 * box, mew=1.5, color=color, zorder=4)
                    else:
                        # Band: ±3σ and ±1σ around the estimate, broken at tracking gaps (and batch changes)
                        xb, (eb, sb) = Plotting._broken(x, [np.where(finite, e, np.nan), np.where(finite, s, np.nan)],
                                                       p["breaks"])
                        ax.fill_between(xb, eb - 3 * sb, eb + 3 * sb, color=Plotting.T.sigma, alpha=0.35, lw=0, zorder=2)
                        ax.fill_between(xb, eb - sb, eb + sb, color=Plotting.T.sigma, alpha=0.75, lw=0, zorder=2)
                        ax.plot(xb, eb, color=color, lw=1.3, zorder=3)
                    # The truth, and how the estimate sits about it
                    notes = list(p["notes"])
                    if t_true is not None:
                        # A static parameter's truth is a constant: one line; a stochastic one's breaks with its band
                        xt, (tt,) = Plotting._broken(x, [t_true], np.zeros_like(p["breaks"]) if p["static"] else p["breaks"])
                        ax.plot(xt, tt, color=Plotting.T.text, lw=1.0, zorder=5)
                        ok = finite & np.isfinite(t_true)
                        z = np.abs(e[ok] - t_true[ok]) / np.where(s[ok] > 0, s[ok], np.nan)
                        if np.any(np.isfinite(z)):
                            notes.append(f"max |e/σ| {np.nanmax(z):.1f}, {np.mean(z[np.isfinite(z)] <= 3):.0%} within 3σ")
                    # Limits: the estimates shown with their 3σ, the truth and the a priori value
                    span = np.r_[e[shown] - 3 * s[shown], e[shown] + 3 * s[shown],
                                 [] if t_true is None else t_true[np.isfinite(t_true)], pr[np.isfinite(pr)]]
                    span = span[np.isfinite(span)]
                    if span.size:
                        lo, hi = span.min(), span.max()
                        pad = 0.06 * (hi - lo) if hi > lo else max(abs(hi), 1.0) * 0.05
                        ax.set_ylim(lo - pad, hi + pad)
                    ax.set_title(p["label"], loc="left", fontsize=9.5, color=Plotting.T.text, pad=15)
                    ax.text(0, 1.02, "  ·  ".join(notes), transform=ax.transAxes, fontsize=8, color=Plotting.T.axis,
                            va="bottom")
                    ax.set_ylabel(f"[{unit}]" if unit else "")
                    ax.ticklabel_format(axis="y", useOffset=False)
                    if r < n_rows - 1:
                        plt.setp(ax.get_xticklabels(), visible=False)
                    else:
                        ax.set_xlabel(t_label)

            # Legend of what is drawn, and the title
            kinds = {p["static"] for p in panels}
            handles = []
            if True in kinds:
                handles += [Line2D([], [], ls="", marker="_", ms=9, mew=1.5, color=accent, label="static: estimate"),
                            Line2D([], [], color=accent, lw=5, alpha=0.45, label="± 1σ"),
                            Line2D([], [], color=accent, lw=1.0, label="± 3σ")]
            if False in kinds:
                handles += [Line2D([], [], color=accent, lw=1.3, label="stochastic: estimate"),
                            plt.Rectangle((0, 0), 1, 1, color=Plotting.T.sigma, alpha=0.75, label="± 1σ"),
                            plt.Rectangle((0, 0), 1, 1, color=Plotting.T.sigma, alpha=0.35, label="± 3σ")]
            if any(np.any(np.isfinite(p["prior"])) for p in panels):
                handles.append(Line2D([], [], color=Plotting.T.label, lw=0.9, ls="--", label="a priori (± 1σ, 3σ shaded)"))
            if any(p["truth"] is not None for p in panels):
                handles.append(Line2D([], [], color=Plotting.T.text, lw=1.0, label="truth"))
            if flagged_any:
                handles.append(Line2D([], [], color=Plotting.T.flag, lw=1.0, label="truth beyond 3σ"))
            handles.append(plt.Rectangle((0, 0), 1, 1, color=Plotting.T.tracking, alpha=0.25, label="tracking"))
            fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08, 1.0 - 0.4 / height),
                       ncol=min(len(handles), 6), handlelength=1.6, columnspacing=1.2)
            what = "smoothed" if history.smoothed else "filtered"
            fig.suptitle(title or f"Parameter estimates at each update  ·  {what}", x=0.085, ha="left",
                         y=1.0 - 0.1 / height, fontsize=11)
        return fig


    @staticmethod
    def plot_parameter_consistency(source, truth=None, truth_values=None, parameters=None, use_smoothed=False,
                                   considered=False, style="line", time_unit="auto", title=None, width=11.0):
        """Are the parameter estimates consistent with their covariance?

        The parameter counterpart of :meth:`plot_consistency`, at each update (:meth:`SolutionOD.estimate_history
        <scarabaeus.SolutionOD.estimate_history>`) against a truth. Two rows share the time axis:

        1. the normalized error e/σ of every parameter element, with ±1σ and ±3σ bands and its histogram against a
           unit Gaussian;
        2. the Mahalanobis distance χ² = δᵀ P⁻¹ δ of the parameters' joint error, with their covariance block at the
           update (k degrees of freedom, the elements with a truth there), against the χ²(k) mean and its 95 % and
           99.73 % bounds, with its histogram against the χ²(k) density. Without a covariance history (an estimate
           history built without one) the sigmas alone give it, as Σ (e/σ)², and the title says so.

        A piecewise Gauss–Markov parameter counts, per axis, the batch active at each update, as :meth:`plot_parameters`
        shows it. Parameters without a truth are left out. Tracking periods are shaded and a sequence's leg changes
        dashed. The updates are correlated in time, so the histograms are a visual check, not a statistical test.
        The errors themselves, with their sigma, a priori and truth, are :meth:`plot_parameters`'s.

        Parameters
        ----------
        source : SolutionOD or EstimateHistory
            A solution (its estimate history) or an estimate history.
        truth, truth_values : optional
            The truth, as :meth:`plot_parameters` takes it: a Trajectory carrying the parameters, and/or constants
            ``{name: value(s)}`` or ``{(name, owner name): value(s)}``, which take precedence.
        parameters : list, optional
            The parameters, as :meth:`plot_parameters` names them. Default: every parameter with a truth.
        use_smoothed : bool, optional
            The smoothed estimates instead of the filtered ones. Defaults to ``False``.
        considered : bool, optional
            Include the considered parameters, whose estimate is their a priori value. Defaults to ``False``.
        style : {"line", "scatter"}
        time_unit : {"auto", "day", "hr", "min"}
        title : str, optional
        width : float, optional

        Returns
        -------
        matplotlib.figure.Figure

        Raises
        ------
        TypeError
            For a source other than a SolutionOD or an EstimateHistory.
        ValueError
            If no parameter has a truth, or the source has no covariance history to give the sigmas.
        KeyError
            If ``parameters`` names a component the source does not have.

        Examples
        --------
        .. code-block:: python

            scb.Plotting.plot_parameter_consistency(solution, truth=truth_trajectory)
            scb.Plotting.plot_parameter_consistency(solution, truth_values={"eta_srp": 1.2, ("range_bias", "DSS-14"): 2e-3})
        """
        from scipy.stats import chi2 as chi2_dist

        history, _, t_meas, solution = Plotting._parameter_source(source, use_smoothed)
        keys = history.parameters() if parameters is None else [history._entry(p)[:2] for p in parameters]
        if not considered:
            keys = [k for k in keys if history.estimation(k) != "considered"]
        ets = np.asarray(history.epochs.et, dtype=float).ravel()
        params = [p for p in Plotting._parameter_elements(history, keys, solution, ets, truth, truth_values, {})
                  if p["truth"] is not None]
        if not params:
            raise ValueError("No parameter shown has a truth: give truth (a Trajectory carrying the parameters) or "
                             "truth_values.")

        # Every element's error and sigma, and its column in the joint covariance of the parameters shown
        labels = [label for p in params for label in p["labels"]]
        error = np.hstack([p["est"] - p["truth"] for p in params])
        sigma = np.hstack([p["sig"] for p in params])
        offsets = np.cumsum([0] + [p["size"] for p in params])[:-1]
        columns = np.hstack([offset + p["columns"] for offset, p in zip(offsets, params)])
        breaks = [p["breaks"] for p in params for _ in p["labels"]]  # each element's: gaps and batch changes
        gaps = np.diff(ets) > 3 * 3600.0
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(sigma > 0, error / sigma, np.nan)
        try:
            joint = np.concatenate([np.concatenate([history.covariance(a["key"], b["key"]) for b in params], axis=2)
                                    for a in params], axis=1)
        except ValueError:  # no covariance history: the sigmas alone
            joint = None

        # The Mahalanobis distance at each update, over the elements it has a truth and a sigma of
        n = ets.size
        chi2, dof = np.full(n, np.nan), np.zeros(n, dtype=int)
        for k in range(n):
            ok = np.isfinite(z[k])
            dof[k] = int(ok.sum())
            if not dof[k]:
                continue
            if joint is None:
                chi2[k] = float(np.sum(z[k, ok] ** 2))
                continue
            block = joint[k][np.ix_(columns[k, ok], columns[k, ok])]
            try:
                chi2[k] = float(error[k, ok] @ np.linalg.solve(block, error[k, ok]))
            except np.linalg.LinAlgError:
                continue
        dofs = np.unique(dof[dof > 0])

        # Time axis, tracking passes and leg changes
        t0, t_scale, t_label = Plotting._elapsed_time_axis(ets, time_unit)
        x = (ets - t0) / t_scale
        passes = Plotting._passes(t_meas if t_meas.size else ets, gap=3 * 3600.0)
        legs = history.legs
        shade = Plotting.T.shade
        draw = {"line": dict(lw=1.3), "scatter": dict(lw=0, marker="o", ms=2.6, mew=0, ls="")}[style]

        def mark_data(ax):
            for a, b in passes:
                ax.axvspan((a - t0) / t_scale, (b - t0) / t_scale, color=Plotting.T.tracking, alpha=0.10, lw=0,
                           zorder=0)
            if legs is not None:
                for i in np.flatnonzero(np.diff(legs) != 0):
                    ax.axvline(x[i + 1], color=Plotting.T.label, lw=0.8, ls="--", zorder=1)

        with Plotting._styled():
            heights = [1.0, 1.15]
            height = 1.3 + 2.0 * sum(heights)
            fig = plt.figure(figsize=(width, height))
            outer = fig.add_gridspec(len(heights), 1, height_ratios=heights, hspace=0.75, top=1.0 - 1.35 / height,
                                     bottom=0.45 / height)
            lower = [outer[r].subgridspec(1, 2, width_ratios=[6, 1], wspace=0.02) for r in range(len(heights))]

            # Normalized errors: one line per element, broken at tracking gaps and batch changes
            ax_z = fig.add_subplot(lower[0][0, 0])
            mark_data(ax_z)
            for n_sig, alpha in [(3, 0.07), (1, 0.12)]:
                ax_z.axhspan(-n_sig, n_sig, color=shade, alpha=alpha, lw=0, zorder=0)
            ax_z.axhline(0, color=shade, lw=0.6)
            cycle = Plotting.T.cycle
            for j, label in enumerate(labels):
                xb, (zb,) = Plotting._broken(x, [z[:, j]], breaks[j])
                ax_z.plot(xb, zb, color=cycle[j % len(cycle)], label=label,
                          **{**draw, "ls": draw.get("ls", ("-", "--", ":")[(j // len(cycle)) % 3])})
            finite = np.isfinite(z)
            z_limit = max(4.0, 1.1 * np.nanmax(np.abs(z))) if finite.any() else 4.0
            ax_z.set_ylim(-z_limit, z_limit)
            ax_z.set_ylabel("e / σ")
            worst = int(np.nanargmax(np.nanmax(np.abs(np.where(finite, z, np.nan)), axis=0))) if finite.any() else 0
            ax_z.set_title("Normalized parameter error", loc="left", fontsize=10, color=Plotting.T.text, pad=15)
            ax_z.text(0, 1.02, f"max |e/σ| {np.nanmax(np.abs(z)):.1f} ({labels[worst]})  ·  "
                      f"{np.mean(np.abs(z[finite]) <= 3):.0%} within 3σ" if finite.any() else "no error with a sigma",
                      transform=ax_z.transAxes, fontsize=8, color=Plotting.T.axis, va="bottom")
            handles = ax_z.get_legend_handles_labels()[0] + [
                plt.Rectangle((0, 0), 1, 1, color=Plotting.T.tracking, alpha=0.25, label="tracking")]
            fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.115, 1.0 - 0.4 / height),
                       ncol=min(len(handles), 4), handlelength=1.6, columnspacing=1.2)
            plt.setp(ax_z.get_xticklabels(), visible=False)
            hz = fig.add_subplot(lower[0][0, 1], sharey=ax_z)
            hz.hist(z[finite], bins=np.linspace(-z_limit, z_limit, 41), orientation="horizontal", density=True,
                    color=Plotting.T.muted, alpha=0.6, lw=0)
            grid_z = np.linspace(-z_limit, z_limit, 300)
            hz.plot(np.exp(-0.5 * grid_z**2) / np.sqrt(2 * np.pi), grid_z, color=Plotting.T.text, lw=1.0)
            for n_sig, alpha in [(3, 0.07), (1, 0.12)]:
                hz.axhspan(-n_sig, n_sig, color=shade, alpha=alpha, lw=0)

            # χ² against the bounds of its degrees of freedom: bands when they are the same at every update
            ax_c = fig.add_subplot(lower[1][0, 0], sharex=ax_z)
            mark_data(ax_c)
            valid = np.isfinite(chi2)
            positive = chi2[valid & (chi2 > 0)]
            low = max(1e-3, 0.5 * positive.min()) if positive.size else 1e-2
            top = max(chi2_dist.ppf(0.9999, dofs.max()) if dofs.size else 30.0,
                      2.0 * np.nanmax(chi2) if valid.any() else 0.0)
            c_range = (min(low, 0.3), top)
            b95, b9973 = chi2_dist.ppf(0.95, np.maximum(dof, 1)), chi2_dist.ppf(0.9973, np.maximum(dof, 1))
            if dofs.size == 1:
                k = int(dofs[0])
                ax_c.axhspan(b95[valid][0], b9973[valid][0], color=Plotting.T.warn, alpha=0.10, lw=0)
                ax_c.axhspan(b9973[valid][0], c_range[1], color=Plotting.T.flag, alpha=0.10, lw=0)
                ax_c.axhline(k, color=shade, lw=0.8, ls=":")
            else:
                carried = np.where(dof > 0, 1.0, np.nan)
                ax_c.fill_between(x, b95 * carried, b9973 * carried, step="mid", color=Plotting.T.warn, alpha=0.10, lw=0)
                ax_c.fill_between(x, b9973 * carried, c_range[1] * carried, step="mid", color=Plotting.T.flag,
                                  alpha=0.10, lw=0)
                ax_c.plot(x, dof * carried, drawstyle="steps-mid", color=shade, lw=0.8, ls=":")
            xb, (cb,) = Plotting._broken(x, [chi2], gaps)
            ax_c.plot(xb, cb, color=Plotting.T.ink, **draw)
            ax_c.set_yscale("log")
            ax_c.set_ylim(*c_range)
            dof_text = f"{int(dofs[0])} dof" if dofs.size == 1 else "dof: elements with a truth"
            ax_c.set_ylabel(f"χ²  ({dof_text})")
            ax_c.set_xlabel(t_label)
            below = np.mean(chi2[valid] <= b95[valid]) if valid.any() else np.nan
            covariance_text = ("with the joint covariance" if joint is not None
                               else "Σ (e/σ)²: the source holds no covariance history")
            ax_c.set_title(f"Mahalanobis distance of the parameter error  ·  {covariance_text}", loc="left",
                           fontsize=10, color=Plotting.T.text, pad=27)
            consistent = (f"consistent: mean {int(dofs[0])}, " if dofs.size == 1 else "consistent: ")
            ax_c.text(0, 1.02, (f"mean {np.nanmean(chi2):.3g}, {below:.0%} below 95 %, max {np.nanmax(chi2):.3g}"
                                if valid.any() else "no update with a truth")
                      + f"\n{consistent}95 % of updates below the 95 % bound  ·  shaded: beyond 95 % / 99.73 %",
                      transform=ax_c.transAxes, fontsize=8, color=Plotting.T.axis, va="bottom", linespacing=1.4)
            hc = fig.add_subplot(lower[1][0, 1], sharey=ax_c)
            if dofs.size == 1:
                k = int(dofs[0])
                bins = np.logspace(np.log10(c_range[0]), np.log10(c_range[1]), 41)
                hc.hist(np.clip(chi2[valid], *c_range), bins=bins, orientation="horizontal", density=True,
                        color=Plotting.T.muted, alpha=0.6, lw=0)
                grid_c = np.logspace(np.log10(c_range[0]), np.log10(c_range[1]), 300)
                hc.plot(chi2_dist.pdf(grid_c, k), grid_c, color=Plotting.T.text, lw=1.0)
                hc.axhspan(b95[valid][0], b9973[valid][0], color=Plotting.T.warn, alpha=0.10, lw=0)
                hc.axhspan(b9973[valid][0], c_range[1], color=Plotting.T.flag, alpha=0.10, lw=0)
                hc.set_xlabel("histogram\n(curve: consistent)", fontsize=8, color=Plotting.T.axis)
            else:
                hc.set_xlabel("no histogram:\nthe dof vary", fontsize=8, color=Plotting.T.axis)
            for h in (hz, hc):
                h.set_xticks([])
                h.tick_params(axis="y", labelleft=False)
                h.grid(False)
                h.spines["bottom"].set_visible(False)

            what = "smoothed" if history.smoothed else "filtered"
            fig.suptitle(title or f"Parameter error vs. covariance at each update  ·  {what}", x=0.125, ha="left",
                         y=1.0 - 0.1 / height, fontsize=11)
        return fig


    # ------------------------------------------------------------------------------------------------
    # Covariance shape
    # ------------------------------------------------------------------------------------------------

    CHI2_2 = {"95%": 5.991, "99.73%": 11.83}  # χ² with 2 degrees of freedom


    @staticmethod
    def _ellipse(P2, k):
        """Points of the k-σ ellipse of a 2x2 covariance."""
        values, vectors = np.linalg.eigh(P2)
        angle = np.linspace(0, 2 * np.pi, 200)
        circle = np.stack([np.cos(angle), np.sin(angle)])
        return (vectors @ (k * np.sqrt(np.clip(values, 0, None))[:, None] * circle)).T


    @staticmethod
    def _scale_unit(peak, quantity):
        if quantity == "position":
            return (1e3, "m") if peak < 2.0 else (1.0, "km")
        return (1e6, "mm/s") if peak < 2e-3 else (1e3, "m/s")


    MARKERS = ["o", "s", "D", "^", "v", "P", "X", "h"]


    @staticmethod
    def _sky_layer(ax, labels, colors, markers, covs, errors, factor):
        """Ellipses and errors of every solution on a plane-of-sky axis."""
        for lab in labels:
            c = colors[lab]
            P2 = covs[lab][1:3, 1:3]
            one, three = Plotting._ellipse(P2, 1) * factor, Plotting._ellipse(P2, 3) * factor
            ax.fill(one[:, 0], one[:, 1], color=c, alpha=0.12, lw=0)
            ax.plot(one[:, 0], one[:, 1], color=c, lw=1.4)
            ax.plot(three[:, 0], three[:, 1], color=c, lw=1.0, ls="--")
        for lab in labels:  # errors on top of every ellipse
            ax.plot(*(errors[lab][1:3] * factor), markers[lab], ms=7, color=colors[lab], mec=Plotting.T.background, mew=0.8, zorder=4)
        ax.axhline(0, color=Plotting.T.shade, lw=0.6)
        ax.axvline(0, color=Plotting.T.shade, lw=0.6)


    @staticmethod
    def plot_covariance_shape(at_epoch, index=0, title=None, width=11.0):
        """Compare the covariance of several solutions at one epoch, with their actual errors.

        Earth-based radiometric tracking measures along the line of sight and infers the plane of sky
        through the dynamics, so the two differ by orders of magnitude and get their own panels:

        - **left, plane of sky (PoS 1, PoS 2):** the 1σ (filled) and 3σ (dashed) ellipses of each solution,
          and its actual error (dot). The legend gives the 2-D χ² of the error (consistent: below 5.99
          for 95 %, 11.83 for 99.73 %);
        - **right, line of sight (LOS):** position and velocity, ±1σ (dark) and ±3σ (light) per solution,
          with the error. The line-of-sight velocity is what the first minutes of Doppler measure.

        Parameters
        ----------
        at_epoch : dict
            ``{label: solution.mapped_state_errors(...)}`` in the default ``frame="LOS"``, all at the same epoch(s).
        index : int
            Which epoch of the ``mapped_state_errors`` output to use.

        Returns
        -------
        matplotlib.figure.Figure
        """
        # Each solution's error and covariance at the epoch; LOS axes only
        labels = list(at_epoch)
        colors = {lab: Plotting.T.cycle[i % len(Plotting.T.cycle)] for i, lab in enumerate(labels)}
        markers = {lab: Plotting.MARKERS[i % len(Plotting.MARKERS)] for i, lab in enumerate(labels)}
        errors = {lab: at_epoch[lab]["error"][index] for lab in labels}
        covs = {lab: at_epoch[lab]["covariance"][index] for lab in labels}
        axes_names = at_epoch[labels[0]]["axes"]
        if axes_names[0] != "LOS":
            raise ValueError("plot_covariance_shape needs solution.mapped_state_errors(..., frame='LOS')")
        t = at_epoch[labels[0]]["t"][index]
        shade = Plotting.T.shade

        # One unit for the plane of sky, from the largest 3 sigma or error
        peak_sky = max(max(3 * np.sqrt(np.max(np.diag(covs[lab])[1:3])), np.nanmax(np.abs(errors[lab][1:3])))
                       for lab in labels)
        f_sky, u_sky = Plotting._scale_unit(peak_sky, "position")

        with Plotting._styled():
            # Plane of sky on the left; LOS position and velocity on the right
            height = 5.0
            fig = plt.figure(figsize=(width, height))
            grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], wspace=0.35, hspace=0.75,
                                    top=1.0 - 0.9 / height, bottom=0.6 / height)
            ax_sky = fig.add_subplot(grid[:, 0])
            ax_pos = fig.add_subplot(grid[0, 1])
            ax_vel = fig.add_subplot(grid[1, 1])

            # Plane of sky
            Plotting._sky_layer(ax_sky, labels, colors, markers, covs, errors, f_sky)
            # Legend entries with the plane-of-sky chi2 of each error
            handles = []
            for lab in labels:
                P2, e2 = covs[lab][1:3, 1:3], errors[lab][1:3]
                chi2 = float(e2 @ np.linalg.solve(P2, e2)) if np.all(np.isfinite(e2)) else np.nan
                text = f"{lab}" + (f"   χ² = {chi2:.3g}" if np.isfinite(chi2) else "")
                handles.append(Line2D([], [], color=colors[lab], lw=1.4, marker=markers[lab], ms=6, mec=Plotting.T.background, label=text))
            ax_sky.set_aspect("equal", adjustable="datalim")
            ax_sky.set_xlabel(f"T [{u_sky}]")
            ax_sky.set_ylabel(f"N [{u_sky}]")
            ax_sky.set_title("Plane of sky", loc="left", fontsize=10, color=Plotting.T.text, pad=15)
            ax_sky.text(0, 1.02, "1σ filled, 3σ dashed, marker: actual error", transform=ax_sky.transAxes,
                        fontsize=8, color=Plotting.T.axis, va="bottom")

            # Zoom inset when one ellipse dwarfs the others
            extent = {lab: 3 * np.sqrt(np.max(np.linalg.eigvalsh(covs[lab][1:3, 1:3]))) for lab in labels}
            if max(extent.values()) > 5 * min(extent.values()):
                # The small ellipses, drawn again in an inset
                small = [lab for lab in labels if extent[lab] <= 5 * min(extent.values())]
                zoom = 1.3 * max(extent[lab] for lab in small) * f_sky
                fig.canvas.draw()  # final limits of the main panel
                x_lim, y_lim = ax_sky.get_xlim(), ax_sky.get_ylim()
                points = np.vstack([Plotting._ellipse(covs[lab][1:3, 1:3], 3) * f_sky for lab in labels])
                # Inset in the corner with the fewest ellipse points
                corners = {(0.6, 0.6): (1, 1), (0.02, 0.6): (-1, 1), (0.02, 0.02): (-1, -1), (0.6, 0.02): (1, -1)}
                crowd = {}
                for place, (sx, sy) in corners.items():  # least crowded corner of the main panel
                    x0 = x_lim[0] + (place[0]) * (x_lim[1] - x_lim[0])
                    y0 = y_lim[0] + (place[1]) * (y_lim[1] - y_lim[0])
                    w, h = 0.38 * (x_lim[1] - x_lim[0]), 0.38 * (y_lim[1] - y_lim[0])
                    crowd[place] = np.sum((points[:, 0] > x0) & (points[:, 0] < x0 + w)
                                          & (points[:, 1] > y0) & (points[:, 1] < y0 + h))
                place = min(crowd, key=crowd.get)
                inset = ax_sky.inset_axes([place[0], place[1], 0.38, 0.38])
                Plotting._sky_layer(inset, small, colors, markers, covs, errors, f_sky)
                inset.set_xlim(-zoom, zoom)
                inset.set_ylim(-zoom, zoom)
                inset.set_aspect("equal")
                inset.tick_params(labelsize=7)
                inset.set_facecolor(Plotting.T.background)
                inset.set_title(f"zoom ±{zoom:.2g} {u_sky}", fontsize=7.5, color=Plotting.T.axis, pad=2)
                for spine in inset.spines.values():
                    spine.set_visible(True)
                    spine.set_color(Plotting.T.faint)

            # Line of sight: position and velocity
            y = np.arange(len(labels))[::-1]
            for ax, k, quantity, name in [(ax_pos, 0, "position", "Line-of-sight position (R)"),
                                          (ax_vel, 3, "velocity", "Line-of-sight velocity (R)")]:
                # Per solution: +-1 and +-3 sigma bars and the error, outlined in red beyond 3 sigma
                sig = np.array([np.sqrt(covs[lab][k, k]) for lab in labels])
                err = np.array([errors[lab][k] for lab in labels])
                factor, unit = Plotting._scale_unit(max(np.nanmax(3 * sig), np.nanmax(np.abs(err))), quantity)
                for row, lab in enumerate(labels):
                    c = colors[lab]
                    ax.plot([-3 * sig[row] * factor, 3 * sig[row] * factor], [y[row]] * 2, color=c, lw=5, alpha=0.18,
                            solid_capstyle="butt")
                    ax.plot([-sig[row] * factor, sig[row] * factor], [y[row]] * 2, color=c, lw=5, alpha=0.45,
                            solid_capstyle="butt")
                    outside = abs(err[row]) > 3 * sig[row]
                    ax.plot(err[row] * factor, y[row], markers[lab], ms=6.5, color=c, mec=Plotting.T.flag if outside else Plotting.T.background,
                            mew=1.4 if outside else 0.8, zorder=4)
                # Limits and labels; tick labels give e/sigma
                ax.axvline(0, color=shade, lw=0.6)
                limit = 1.1 * np.nanmax(np.r_[3 * sig, np.abs(err)]) * factor
                ax.set_xlim(-limit, limit)
                ax.set_yticks(y)
                ax.set_yticklabels([f"{e / s:+.1f}σ" for e, s in zip(err, sig)], fontsize=8, color=Plotting.T.axis)
                ax.grid(axis="y", visible=False)
                ax.tick_params(axis="y", length=0)
                ax.set_ylim(-0.6, len(labels) - 0.4)
                ax.set_xlabel(f"[{unit}]")
                ax.set_title(name, loc="left", fontsize=10, color=Plotting.T.text)

            # Epoch in UTC for the title
            try:
                when = scb.SpiceManager.et2utc(float(t))[:16].replace("T", " ") + " UTC"
            except Exception:
                when = f"{t:.0f} s TDB"
            top = 1.0 - 0.1 / height
            fig.suptitle(title or f"Covariance and error at {when}  ·  line of sight and plane of sky from Earth",
                         x=0.125, ha="left", y=top, fontsize=11)
            fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.12, -0.04), ncol=min(len(handles), 4),
                       handletextpad=0.4, columnspacing=1.5)
        return fig


    @staticmethod
    def _short_labels(components, axes):
        """A short label per state element, with the owner where another owner has the same component, and the
        ``(name, owner)`` group of each."""
        labels, groups = [], []
        shared = Plotting._shared_names(components)
        for c in components:
            owner = Plotting._owner_suffix(c, shared)
            for k in range(c["dim"]):
                if c["name"] == "position":
                    labels.append(f"pos {axes[k]}{owner}")
                elif c["name"] == "velocity":
                    labels.append(f"vel {axes[k]}{owner}")
                else:
                    labels.append(c["name"] + (f"[{k}]" if c["dim"] > 1 else "") + owner)
                groups.append((c["name"], c.get("owner")))
        return labels, groups


    @staticmethod
    def plot_correlation(source, frame="LOS", center="SUN", origin="SUN", annotate=None, title=None, size=None,
                         epoch=None):
        """Correlation matrix of a solution at its epoch, or at any update.

        Position and velocity are in ``frame`` (as in :meth:`SolutionOD.mapped_state_errors <scarabaeus.SolutionOD.mapped_state_errors>`). Only the lower triangle is drawn;
        cells are annotated when the matrix is small enough to read. Correlations near ±1 mark
        quantities the data cannot separate: they constrain a combination of them, and the a priori
        decides how it is shared. With considered parameters, the consider covariance is used.

        Parameters
        ----------
        source : SolutionOD, str, Path or dict
            A solution, or a saved one (Scarabaeus 2.0 JSON).
        annotate : bool, optional
            Print the coefficients. Default: when the state has at most 16 elements.
        epoch : EpochArray or float, optional
            An update epoch (TDB seconds): the covariance of that update, from the estimate history
            of ``source`` (a SolutionOD or an EstimateHistory). Default: the solution epoch.

        Returns
        -------
        matplotlib.figure.Figure
        """
        # Posterior covariance at the epoch, in the frame asked for
        source = Plotting._epoch_record(source, epoch)
        epoch_solution = scb.SolutionOD.solution_at_epoch(source, frame, center, origin)
        P = epoch_solution["post_P"]
        labels, groups = Plotting._short_labels(epoch_solution["components"], epoch_solution["axes"])
        n = len(labels)
        # Correlation matrix, lower triangle only
        d = np.sqrt(np.clip(np.diag(P), 1e-300, None))
        rho = P / np.outer(d, d)
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        shown = np.where(mask, np.nan, rho)
        annotate = n <= 16 if annotate is None else annotate

        with Plotting._styled():
            side = size or min(9.0, 2.2 + 0.42 * n)
            fig, ax = plt.subplots(figsize=(side + 1.0, side))
            # Heat map, -1 to 1
            image = ax.imshow(shown, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(labels, rotation=90, fontsize=8.5)
            ax.set_yticklabels(labels, fontsize=8.5)
            ax.tick_params(length=0)
            # Group separators (between state components)
            for k in range(1, n):
                if groups[k] != groups[k - 1]:
                    ax.plot([-0.5, k - 0.5], [k - 0.5, k - 0.5], color=Plotting.T.background, lw=2)
                    ax.plot([k - 0.5, k - 0.5], [k - 0.5, n - 0.5], color=Plotting.T.background, lw=2)
            # Values in the cells (default: up to 16 elements)
            if annotate:
                for i in range(n):
                    for j in range(i + 1):
                        if i == j:
                            continue
                        value = rho[i, j]
                        # on a colormap cell, whatever the theme
                        Plotting.fixed_color(ax.text(j, i, f"{value:+.2f}".replace("-", "−"), ha="center", va="center",
                                            fontsize=7.5, color="white" if abs(value) > 0.6 else "#333333"))
            # Color bar and title, saying which covariance
            bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
            bar.set_label("correlation", fontsize=8.5)
            bar.outline.set_visible(False)
            consider = source["final"]["epoch_solution"].get("covariance_consider") is not None
            what = "consider covariance" if consider else "covariance"
            frame_text = "position and velocity: " + Plotting._frame_axes(frame, center)[2]
            ax.set_title(title or f"Correlations of the solution ({what})\n{frame_text}", loc="left", fontsize=10.5,
                         color=Plotting.T.text)
        return fig


    # ------------------------------------------------------------------------------------------------
    # Convergence
    # ------------------------------------------------------------------------------------------------

    @staticmethod
    def plot_convergence(source, by_dataset=True, title=None, width=11.0):
        """How the iterations of a fit converged, from a saved solution.

        Top row, one point per iteration:

        - **cost:** χ²/n of the pre-fit residuals (on that iteration's reference, hollow) and of the
          post-fit residuals (filled), on a log scale, with the white-noise band 1 ± √(2/n). The
          pre-fit cost of iteration 1 measures the a-priori error; once the two coincide, the reference
          has stopped moving in any way the data can see;
        - **deviation test:** the RMS of the state correction against its threshold;
        - **cost test:** the relative change of the post-fit cost against its threshold.

        Points that pass a test are filled; the title says which test stopped the fit (with the
        ``convergence_criterion`` of the run), or that it did not converge. The bottom row
        (``by_dataset``) shows the pre-fit RMS/σ of every dataset per iteration.

        The deviation test mixes units: it is the RMS of all state components in the filter's units
        (km, km/s, and whatever the parameters use), so its threshold is in practice a position
        threshold in km.

        Parameters
        ----------
        source : str, Path or dict
            A saved solution (Scarabaeus 2.0 JSON, which records the convergence test per iteration).

        Returns
        -------
        matplotlib.figure.Figure
        """
        # The saved solution and its iterations in order
        if isinstance(source, (str, Path)):
            source = Plotting._read_saved(source)
        meta = source["metadata"]
        summary = meta.get("convergence", {})
        keys = sorted((k for k in source if k.startswith("iter_")), key=lambda k: int(k.split("_")[1]))
        records = [source[k].get("convergence", {}) for k in keys]
        iters = np.arange(1, len(keys) + 1)

        # Cost of a set of residuals: chi2/n of the normalized residuals
        def cost(block):
            z = np.concatenate([np.asarray(v, dtype=float)[:, 0] / np.asarray(v, dtype=float)[:, 1]
                                for v in block.values()])
            return float(np.mean(z**2)), z.size

        # Per iteration: costs, the two convergence statistics and whether each passed
        pre = np.array([cost(source[k]["prefits"])[0] for k in keys])
        post = np.array([cost(source[k]["postfits"])[0] for k in keys])
        n_res = cost(source[keys[-1]]["postfits"])[1]
        deviation = np.array([r.get("rms_deviation", np.nan) for r in records], dtype=float)
        change = np.array([np.nan if r.get("cost_relative_change") is None else r["cost_relative_change"]
                           for r in records], dtype=float)
        pass_dev = np.array([bool(r.get("converged_deviation")) for r in records])
        pass_cost = np.array([bool(r.get("converged_cost")) for r in records])
        # Thresholds and the outcome, from the solution's convergence record
        dev_threshold = summary.get("rms_deviation_threshold")
        cost_threshold = summary.get("cost_relative_change_threshold")
        criterion = summary.get("criterion", "?")
        converged = summary.get("converged", bool(records and records[-1].get("converged")))
        ok, bad, shade = Plotting.T.ok, Plotting.T.flag, Plotting.T.shade

        with Plotting._styled():
            # Top row: cost, deviation test, cost test; per-dataset RMS below (optional)
            height = 0.9 + 2.6 + (2.1 if by_dataset else 0.0)
            fig = plt.figure(figsize=(width, height))
            outer = fig.add_gridspec(2 if by_dataset else 1, 1, hspace=0.65, top=1.0 - 0.95 / height,
                                     bottom=0.55 / height)
            top_row = outer[0].subgridspec(1, 3, wspace=0.42)
            ax_cost, ax_dev, ax_change = (fig.add_subplot(top_row[0, k]) for k in range(3))

            # Cost of the pre- and post-fit residuals
            band = np.sqrt(2 / n_res)
            # White-noise band of chi2/n: 1 +- 3 sqrt(2/n)
            ax_cost.axhspan(1 - 3 * band, 1 + 3 * band, color=shade, alpha=0.12, lw=0)
            ax_cost.plot(iters, pre, "o-", color=Plotting.T.accent, mfc=Plotting.T.background, ms=6, lw=1.2, label="pre-fit")
            ax_cost.plot(iters, post, "o-", color=Plotting.T.accent, ms=5, lw=1.2, label="post-fit")
            ax_cost.set_yscale("log")
            ax_cost.set_ylabel("χ²/n")
            ax_cost.set_title("Cost of the residuals", loc="left", fontsize=10, color=Plotting.T.text, pad=15)
            ax_cost.text(0, 1.02, f"final post-fit {post[-1]:.3f}  (white noise 1 ± {band:.2f})",
                         transform=ax_cost.transAxes, fontsize=8, color=Plotting.T.axis, va="bottom")
            ax_cost.legend(loc="upper right")

            # The two convergence tests
            for ax, values, passed, threshold, name, what in [
                (ax_dev, deviation, pass_dev, dev_threshold, "Deviation test", "RMS of the correction"),
                (ax_change, change, pass_cost, cost_threshold, "Cost test", "relative change of the cost"),
            ]:
                # Each iteration: filled when the test passed, hollow red when not
                finite = np.isfinite(values) & (values > 0)
                ax.plot(iters[finite], values[finite], "-", color=Plotting.T.faint, lw=1.0)
                for i in np.nonzero(finite)[0]:
                    ax.plot(iters[i], values[i], "o", ms=6, color=ok if passed[i] else bad,
                            mfc=(ok if passed[i] else Plotting.T.background), mew=1.3)
                if threshold:
                    ax.axhline(threshold, color=shade, lw=0.9, ls="--")
                    what += f"  ·  threshold {threshold:.0e} (dashed)"
                ax.set_yscale("log")
                ax.set_title(name, loc="left", fontsize=10, color=Plotting.T.text, pad=15)
                ax.text(0, 1.02, what, transform=ax.transAxes, fontsize=8, color=Plotting.T.axis, va="bottom")
            # Shared iteration axis
            ax_dev.set_ylabel("km, km/s (mixed)")
            for ax in (ax_cost, ax_dev, ax_change):
                ax.set_xticks(iters)
                ax.set_xlim(0.5, len(iters) + 0.5)
                ax.set_xlabel("iteration")

            # Pre-fit RMS per dataset
            if by_dataset:
                ax_ds = fig.add_subplot(outer[1])
                names = list(source[keys[0]]["prefits"])
                labels = {n: Plotting.classify(n) for n in names}
                observers = list(dict.fromkeys(obs for _, obs in labels.values()))
                kinds = list(dict.fromkeys(kind for kind, _ in labels.values()))
                styles = ["-", "--", ":", "-."]
                # Line style by measurement type, color by station
                for n in names:
                    rms = [np.sqrt(np.mean((np.asarray(source[k]["prefits"][n], dtype=float)[:, 0]
                                            / np.asarray(source[k]["prefits"][n], dtype=float)[:, 1]) ** 2)) for k in keys]
                    kind, obs = labels[n]
                    ax_ds.plot(iters, rms, styles[kinds.index(kind) % len(styles)], marker="o", ms=4,
                               color=Plotting.T.cycle[observers.index(obs) % len(Plotting.T.cycle)], lw=1.3, label=n)
                ax_ds.axhspan(0, 1, color=shade, alpha=0.08, lw=0)
                ax_ds.set_yscale("log")
                ax_ds.set_xticks(iters)
                ax_ds.set_xlim(0.5, len(iters) + 0.5)
                ax_ds.set_xlabel("iteration")
                ax_ds.set_ylabel("pre-fit RMS / σ")
                ax_ds.set_title("Pre-fit residuals by dataset", loc="left", fontsize=10, color=Plotting.T.text)
                ax_ds.legend(loc="upper right", ncol=min(3, len(names)), fontsize=7.5)

            # Title: converged or not, after how many iterations, by which test
            if title is None:
                n_it = len(iters)
                if converged:
                    tests = [t for t, passed in [("deviation", pass_dev[-1]), ("cost", pass_cost[-1])] if passed]
                    status = f"converged after {n_it} iteration{'s' if n_it > 1 else ''} ({' and '.join(tests)} test)"
                else:
                    status = f"NOT converged after {n_it} iterations"
                title = f"Convergence  ·  {status}  ·  criterion \"{criterion}\""
            top = 1.0 - 0.1 / height
            fig.suptitle(title, x=0.125, ha="left", y=top, fontsize=11, color=Plotting.T.text if converged else bad)
        return fig


    # ------------------------------------------------------------------------------------------------
    # Tracking timeline
    # ------------------------------------------------------------------------------------------------

    _COMPLEXES = {1: "Goldstone", 2: "Goldstone", 3: "Canberra", 4: "Canberra", 5: "Madrid", 6: "Madrid"}


    @staticmethod
    def _complex(station_name):
        match = re.search(r"(\d+)", station_name)
        return Plotting._COMPLEXES.get(int(match.group(1)) // 10, "") if match else ""


    @staticmethod
    def observation_epochs(measurements):
        """``{dataset: TDB seconds}`` from a ``MeasurementSpec`` collection."""
        return {spec["dataset_name"]: np.asarray(spec["observed_meas"].meas_time_et.times.values, dtype=float).ravel()
                for spec in measurements}


    @staticmethod
    def plot_tracking_timeline(stations, target, epochs, observations=None, elevation_mask=10.0, geometry=True,
                               title=None, width=11.0):
        """When could each station see the spacecraft, and when did it take data?

        One row per station. The band shows when the spacecraft is above the elevation mask, shaded by
        elevation (darker is higher, less atmosphere on the path); a thin line marks the time above the
        horizon but below the mask. Ticks show the observations of each data type (range on top,
        range-rate or Doppler below). The right margin gives the fraction of time visible and the
        number of observations.

        With ``geometry=True``, a strip on top shows the Sun-Earth-probe (SEP) angle: below about 10-20°
        the solar corona adds noise and delay to radiometric data.

        Parameters
        ----------
        stations : dict or list
            ``{name: GroundStation}`` or a list of ``GroundStation``.
        target : Body
            The spacecraft (its ephemeris must be in the kernel pool).
        epochs : EpochArray
            Grid on which visibility and geometry are evaluated (e.g. every 10 minutes).
        observations : dict or MeasurementSpec collection, optional
            ``{dataset: epochs (TDB seconds or EpochArray)}``, or the filter's measurements. Datasets are
            assigned to stations through their names (``classify``).
        elevation_mask : float
            Degrees.

        Returns
        -------
        matplotlib.figure.Figure
        """
        # Stations by name, and observation epochs per dataset
        if not isinstance(stations, dict):
            stations = {gs.name: gs for gs in stations}
        if observations is not None and not isinstance(observations, dict):
            observations = Plotting.observation_epochs(observations)
        observations = {n: np.asarray(getattr(t, "times", t).values if hasattr(t, "times") else t, dtype=float).ravel()
                        for n, t in (observations or {}).items()}
        # Elapsed-time axis
        t = np.asarray(epochs.times.values, dtype=float).ravel()
        t0, t_scale, t_label = Plotting._elapsed_time_axis(t, "auto")
        x = (t - t0) / t_scale
        cmap = plt.get_cmap("Blues")

        # The spacecraft seen from the Earth, queried once: the geometry strip needs it, and every
        # station's visibility is computed from it (when the stations read the same epochs as SPICE)
        sc, shared = None, {}
        if geometry:
            ets = scb.SpiceManager._epochs_to_ets(epochs)
            sc = np.asarray(scb.SpiceManager.get_states(target, ets, "J2000", "EARTH").values, dtype=float)[:, :3]
            if np.array_equal(ets, t):
                shared = {"target_position": sc}

        # Elevation of the target from each station, and that station's observations
        rows = []
        for name, gs in stations.items():
            _, elevation, _ = gs.station_visibility(target, epochs, elevation_mask=elevation_mask, return_angles=True,
                                                    **shared)
            elevation = np.asarray(elevation, dtype=float).ravel()
            mine = {n: v for n, v in observations.items() if Plotting.classify(n)[1] == name.upper()}
            rows.append((name, elevation, mine))

        with Plotting._styled():
            # Layout: geometry strip (optional) above one row per station, colorbar on the right
            row_h = 0.62
            height = 1.3 + (1.3 if geometry else 0.0) + row_h * len(rows)
            fig = plt.figure(figsize=(width, height))
            ratios = ([1.3] if geometry else []) + [row_h * len(rows)]
            grid = fig.add_gridspec(len(ratios), 2, height_ratios=ratios, width_ratios=[40, 1], hspace=0.35, wspace=0.02,
                                    top=1.0 - 0.75 / height, bottom=0.6 / height, left=0.17, right=0.9)
            ax = fig.add_subplot(grid[-1, 0])

            if geometry:
                # Sun-Earth-probe angle and Earth range
                sun_body = scb.CelestialBody.from_constants("SUN")
                sun = np.asarray(scb.SpiceManager.get_states(sun_body, epochs, "J2000", "EARTH").values, dtype=float)[:, :3]
                cosine = np.einsum("ij,ij->i", sc, sun) / (np.linalg.norm(sc, axis=1) * np.linalg.norm(sun, axis=1))
                sep = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
                distance_au = np.linalg.norm(sc, axis=1) / 1.495978707e8
                # Geometry strip: SEP (solid, low values shaded) and range (dashed)
                ax_geo = fig.add_subplot(grid[0, 0], sharex=ax)
                ax_geo.plot(x, sep, color=Plotting.T.flag, lw=1.4)
                if sep.min() < 25:
                    ax_geo.axhspan(0, 15, color=Plotting.T.flag, alpha=0.08, lw=0)
                ax_geo.set_ylabel("SEP [deg]", color=Plotting.T.flag)
                ax_geo.tick_params(axis="y", colors=Plotting.T.flag)
                ax_dist = ax_geo.twinx()
                ax_dist.plot(x, distance_au, color=Plotting.T.axis, lw=1.0, ls="--")
                ax_dist.set_ylabel("Earth range [AU]", color=Plotting.T.axis)
                ax_dist.grid(False)
                ax_dist.spines["right"].set_visible(True)
                ax_geo.set_title("Geometry", loc="left", fontsize=10, color=Plotting.T.text, pad=15)
                ax_geo.text(0, 1.04, f"Sun-Earth-probe angle {sep.min():.0f}-{sep.max():.0f}° (solid; corona noise below ~15°)"
                                     f"  ·  Earth range {distance_au.min():.3f}-{distance_au.max():.3f} AU (dashed)",
                            transform=ax_geo.transAxes, fontsize=8, color=Plotting.T.axis, va="bottom")
                plt.setp(ax_geo.get_xticklabels(), visible=False)

            # Station rows
            norm = plt.Normalize(0, 90)
            dx = np.median(np.diff(x)) if x.size > 1 else 1.0
            type_offsets = {"Range": 0.27, "Sequential ranging": 0.27}
            for row, (name, elevation, mine) in enumerate(rows):
                y = len(rows) - 1 - row
                # Thin line: above the horizon
                above_horizon = elevation > 0
                ax.fill_between(x, y - 0.03, y + 0.03, where=above_horizon, color=Plotting.T.rule, lw=0, step="mid")
                visible = elevation >= elevation_mask
                # One rectangle per visible epoch, drawn as one collection: a bar per epoch is a patch per
                # epoch, which is most of the time this plot takes
                left, right = x[visible] - dx / 2, x[visible] + dx / 2
                bottom, top = np.full(left.size, y - 0.18), np.full(left.size, y + 0.18)
                corners = np.stack([np.column_stack(c) for c in ((left, bottom), (right, bottom), (right, top), (left, top))],
                                   axis=1)
                ax.add_collection(PolyCollection(corners, facecolors=cmap(0.25 + 0.75 * norm(elevation[visible])),
                                                 linewidths=0), autolim=False)
                # Observation ticks: range above the band, Doppler below
                n_obs = 0
                for dataset, t_obs in mine.items():
                    kind = Plotting.classify(dataset)[0]
                    offset = type_offsets.get(kind, -0.27)
                    ax.plot((t_obs - t0) / t_scale, np.full(t_obs.size, y + offset), "|", ms=5, mew=0.8,
                            color=Plotting.T.text if offset > 0 else Plotting.T.warn)
                    n_obs += t_obs.size
                # Station name and its visibility summary on the left
                complex_name = Plotting._complex(name)
                ax.text(-0.012, y + 0.12, f"{name}  {complex_name}".strip(), transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=8.5, color=Plotting.T.text)
                summary = f"{visible.mean():.0%} visible" + (f" · {n_obs} obs" if mine else "")
                ax.text(-0.012, y - 0.18, summary, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=7.5, color=Plotting.T.axis)
            # Axes, title and the legend line
            ax.set_yticks([])
            ax.set_ylim(-0.6, len(rows) - 0.4)
            ax.grid(axis="y", visible=False)
            ax.spines["left"].set_visible(False)
            ax.set_xlabel(t_label)
            ax.set_xlim(x.min(), x.max())
            legend_text = f"band: above the {elevation_mask:g}° mask, shaded by elevation  ·  gray line: above the horizon"
            if observations:
                legend_text += "  ·  ticks: range (black, top), range-rate / Doppler (orange, bottom)"
            ax.set_title("Visibility and tracking" if observations else "Visibility", loc="left", fontsize=10,
                         color=Plotting.T.text, pad=15)
            ax.text(0, 1.02, legend_text, transform=ax.transAxes, fontsize=8, color=Plotting.T.axis, va="bottom")

            # Elevation color scale
            cax = fig.add_subplot(grid[-1, 1])
            scale = plt.cm.ScalarMappable(norm=norm, cmap=plt.matplotlib.colors.ListedColormap(cmap(np.linspace(0.25, 1, 256))))
            bar = fig.colorbar(scale, cax=cax)
            bar.set_label("elevation [deg]", fontsize=8)
            bar.outline.set_visible(False)
            cax.tick_params(labelsize=7.5)
            if geometry:
                fig.add_subplot(grid[0, 1]).axis("off")

            top = 1.0 - 0.1 / height
            fig.suptitle(title or f"Tracking of {target.name}", x=0.17, ha="left", y=top, fontsize=11)
        return fig


    # ------------------------------------------------------------------------------------------------
    # Measurement editing
    # ------------------------------------------------------------------------------------------------

    @staticmethod
    def plot_editing(editor, n_sigma=5.0, mad_scale=1.4826, dataset_names=None, units=None, title=None, width=11.0):
        """Preview of ``MeasurementEditing.huber_mad_filter`` on an editor that has not run it yet.

        One row per dataset:

        - **left:** the residuals against time with the robust trend of each pass (line) and the
          acceptance band, trend ± n_sigma × robust scale (shaded). Kept points are dots, points the
          filter would flag are vermillion crosses, points flagged before (e.g. no-data rows of the
          file) are gray crosses. The axis is fitted to the band; points far beyond it are drawn as edge
          markers and counted in the header, so a −4×10⁵ Hz outlier does not flatten the rest;
        - **right:** the detrended residuals in units of the robust scale, with the ±n_sigma limits
          and the normal curve.

        The header gives the counts, the robust scale (MAD × ``mad_scale``) and the σ the filter would
        re-estimate from the kept points, next to the σ the model assumes.

        Parameters
        ----------
        editor : MeasurementEditing
            Built on datasets that carry residuals (e.g. from ``generate_measurement_dataset`` against a
            reference trajectory), before ``huber_mad_filter`` is called.
        n_sigma, mad_scale : float
            As in ``huber_mad_filter``.
        units : dict, optional
            ``{row label: (factor, unit)}``, the factor from the recorded units, overriding the
            display units (``DISPLAY_UNITS``, from the units each dataset records).

        Returns
        -------
        matplotlib.figure.Figure
        """
        names = list(dataset_names or editor.outlier_flags)
        rows = []
        for name in names:
            # The editor's own trend and scale, so the band drawn is the filter's
            fit = editor.huber_mad_trend(name, mad_scale)
            times, residuals, keep, scale = fit["times"], fit["residuals"], fit["keep"], fit["scale"]
            center = fit["trend"] + fit["center"]
            # The filter's verdict and refit sigma, from the same trend
            flags_new, sigma_new = editor._huber_mad_evaluate(name, n_sigma, mad_scale, True)
            rows.append((name, times, residuals, center, scale, keep, np.asarray(flags_new, dtype=bool), sigma_new))

        # Shared elapsed-time axis and colors
        t0, t_scale, t_label = Plotting._elapsed_time_axis(np.concatenate([r[1] for r in rows]), "auto")
        shade, kept_color, flag_color, old_color = Plotting.T.shade, Plotting.T.accent, Plotting.T.flag, Plotting.T.muted

        with Plotting._styled():
            # One row per dataset: residuals on the left, histogram on the right
            height = 1.0 + 2.7 * len(rows)
            fig = plt.figure(figsize=(width, height))
            grid = fig.add_gridspec(len(rows), 2, width_ratios=[5, 1.2], wspace=0.08, hspace=0.75,
                                    top=1.0 - 0.95 / height, bottom=0.55 / height)
            first = None
            for i, (name, times, residuals, center, scale, keep, flagged, sigma_new) in enumerate(rows):
                # Display units of this measurement type
                kind = Plotting.classify(getattr(editor._get_dataset(name), "measurement_type", None) or name)[0]
                factor, unit = (units or {}).get(kind) or Plotting._display_unit(
                    Plotting._recorded_units(editor._get_dataset(name)), kind
                )
                x = (times - t0) / t_scale
                y, c, half = residuals * factor, center * factor, n_sigma * scale * factor
                # Residual panel and its histogram
                ax = fig.add_subplot(grid[i, 0], sharex=first)
                first = first or ax
                hx = fig.add_subplot(grid[i, 1])

                # Trend and acceptance band
                order = np.argsort(x)
                ax.fill_between(x[order], (c - half)[order], (c + half)[order], color=shade, alpha=0.10, lw=0)
                ax.plot(x[order], c[order], color=Plotting.T.text, lw=1.0)
                # y range: the band plus margin; points beyond are drawn as arrows at the edge
                low, high = np.min(c - half), np.max(c + half)
                pad = 0.6 * (high - low)
                y_range = (low - pad, high + pad)
                kept = keep & ~flagged
                groups = [(kept, "o", kept_color, 3.0, "kept"), (flagged, "x", flag_color, 5.5, "flagged now"),
                          (~keep, "x", old_color, 5.0, "flagged before")]
                beyond_total = 0
                # Points inside the range, then arrows for those beyond
                for mask, marker, color, size, _ in groups:
                    inside = mask & (y >= y_range[0]) & (y <= y_range[1])
                    ax.plot(x[inside], y[inside], marker, ms=size, color=color, mew=1.1 if marker == "x" else 0,
                            alpha=0.85, zorder=3)
                    for edge, edge_marker in [(y_range[1], "^"), (y_range[0], "v")]:
                        clip = mask & ((y > edge) if edge_marker == "^" else (y < edge))
                        beyond_total += int(clip.sum())
                        ax.plot(x[clip], np.full(clip.sum(), edge - 0.03 * (y_range[1] - y_range[0]) * np.sign(edge - np.mean(y_range))),
                                edge_marker, ms=5, color=color, zorder=4)
                ax.set_ylim(*y_range)
                ax.set_ylabel(f"O − C [{unit}]" if unit else "O − C")
                if i < len(rows) - 1:
                    plt.setp(ax.get_xticklabels(), visible=False)
                # Counts, robust scale and refit sigma above the panel
                extreme = y[(y < y_range[0]) | (y > y_range[1])]
                line1 = [f"n {residuals.size}", f"flagged now {int(flagged.sum())}", f"flagged before {int((~keep).sum())}"]
                if beyond_total:
                    line1.append(f"{beyond_total} beyond the axis (largest {extreme[np.argmax(np.abs(extreme))]:.3g} {unit})")
                line2 = [f"robust scale {scale * factor:.3g} {unit}".rstrip(), f"band ±{n_sigma:g} × scale"]
                if sigma_new is not None:
                    line2.append(f"σ refit from the kept points {sigma_new * factor:.3g} {unit}".rstrip())
                ax.set_title(name, loc="left", fontsize=10, color=Plotting.T.text, pad=27)
                ax.text(0, 1.02, "  ·  ".join(line1) + "\n" + "  ·  ".join(line2), transform=ax.transAxes, fontsize=8,
                        color=Plotting.T.axis, va="bottom", linespacing=1.4)

                # Detrended residuals in units of the robust scale
                z = (residuals - center) / scale
                limit = 1.6 * n_sigma
                bins = np.linspace(-limit, limit, 41)
                hx.hist(np.clip(z[kept], -limit, limit), bins=bins, color=kept_color, alpha=0.55, lw=0, density=True,
                        label="kept")
                if flagged.any():
                    hx.hist(np.clip(z[flagged], -limit, limit), bins=bins, color=flag_color, alpha=0.8, lw=0,
                            density=True, label="flagged now")
                grid_z = np.linspace(-limit, limit, 300)
                hx.plot(grid_z, np.exp(-0.5 * grid_z**2) / np.sqrt(2 * np.pi), color=Plotting.T.text, lw=1.0)
                for edge in (-n_sigma, n_sigma):
                    hx.axvline(edge, color=flag_color, lw=0.9, ls="--")
                hx.set_yticks([])
                hx.grid(False)
                hx.spines["left"].set_visible(False)
                hx.set_xlabel(f"detrended / scale\n(±{n_sigma:g} dashed, clipped at ±{limit:g})", fontsize=8)
            # Time label on the bottom panel, legend and title
            first.set_xlabel(t_label) if len(rows) == 1 else ax.set_xlabel(t_label)

            handles = [Line2D([], [], ls="", marker="o", ms=5, color=kept_color, label="kept"),
                       Line2D([], [], ls="", marker="x", ms=6, mew=1.2, color=flag_color, label="flagged now"),
                       Line2D([], [], ls="", marker="x", ms=6, mew=1.2, color=old_color, label="flagged before"),
                       Line2D([], [], color=Plotting.T.text, lw=1.0, label="robust trend per pass"),
                       plt.Rectangle((0, 0), 1, 1, color=shade, alpha=0.15, label=f"acceptance band (±{n_sigma:g} × scale)")]
            top = 1.0 - 0.1 / height
            fig.suptitle(title or f"Measurement editing preview  ·  Huber trend + MAD threshold ({n_sigma:g}×)",
                         x=0.125, ha="left", y=top, fontsize=11)
            fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.9, top - 0.2 / height), ncol=5,
                       handletextpad=0.3, columnspacing=1.0, fontsize=7.5)
        return fig


    # ------------------------------------------------------------------------------------------------
    # Corner plots: a priori vs posterior, and Monte Carlo
    # ------------------------------------------------------------------------------------------------

    @staticmethod
    def _corner_axes(fig, n, top, bottom, left=0.1, right=0.97):
        """Lower-triangle grid of axes: ``{(row, col): Axes}`` for row >= col, shared columns."""
        grid = fig.add_gridspec(n, n, wspace=0.08, hspace=0.08, top=top, bottom=bottom, left=left, right=right)
        axes = {}
        for i in range(n):
            for j in range(i + 1):
                ax = fig.add_subplot(grid[i, j])
                axes[i, j] = ax
        for (i, j), ax in axes.items():
            if i < n - 1:
                ax.tick_params(labelbottom=False)
            if j > 0 or i == 0:
                ax.tick_params(labelleft=False)
            ax.tick_params(labelsize=7.5)
        return axes


    @staticmethod
    def _gaussian(x, mean, sigma):
        return np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


    @staticmethod
    def _display(component, label):
        """(subtract the a priori?, factor, unit) for a state element in the corner plots."""
        name = component["name"]
        if name == "position":
            return True, 1.0, "km"
        if name == "velocity":
            return True, 1e6, "mm/s"
        unit = "RU" if "RU" in name else ("" if component["units"]["name"] == "unitless" else component["units"]["name"])
        return False, 1.0, unit


    @staticmethod
    def plot_prior_posterior(source, variables=None, truth=None, truth_values=None, view="posterior", frame="LOS",
                             center="SUN", origin="SUN", title=None, size=None, epoch=None):
        """Corner plot of the a priori and the posterior of a saved solution (Gaussian, no samples).

        Each pair of variables shows the a-priori 1σ and 3σ ellipses (gray, dashed for 3σ), the
        posterior ones (filled 1σ, outlined 3σ), the estimate (dot) and the truth (star) when known,
        with the posterior correlation ρ in the corner. The diagonal shows the two 1-D Gaussians and
        σ_post / σ_prior. Position and velocity are changes from the a priori, in RTN about ``center``;
        parameters are absolute values.

        Parameters
        ----------
        source : SolutionOD, str, Path or dict
            A solution, or a saved one (Scarabaeus 2.0 JSON).
        variables : list of str, optional
            Short labels to include (``"pos LOS"``, ``"vel PoS 1"``, ``"eta_srp"``, ...; with ``frame="RTN"``, ``"pos R"``, ``"vel T"``). Default: the
            position axes and every parameter, at most 6.
        truth, truth_values
            As in :func:`plot_parameter_learning`.
        view : {"posterior", "prior"}
            Frame each axis on the posterior (±4σ; the shape and the degeneracies show) or on the a
            priori (±3.5σ; how much the data reduced it shows).
        epoch : EpochArray or float, optional
            An update epoch (TDB seconds): the estimate and covariance of that update, from the
            estimate history of ``source`` (a SolutionOD or an EstimateHistory), with every component
            it carries. There is no a priori there, so only the posterior is drawn. Default: the
            solution epoch.

        Returns
        -------
        matplotlib.figure.Figure
        """
        # The solution (or an update) at its epoch, in the frame asked for
        source = Plotting._epoch_record(source, epoch)
        if epoch is not None and view != "posterior":
            raise ValueError("at an update epoch there is no a priori: use view='posterior'")
        state = scb.SolutionOD.solution_at_epoch(source, frame, center, origin, truth, truth_values)
        # Which variables: by default position plus parameters, at most six
        labels, groups = Plotting._short_labels(state["components"], state["axes"])
        component_of = [c for c in state["components"] for _ in range(c["dim"])]
        if variables is None:
            variables = [l for l, g in zip(labels, groups) if g[0] == "position"] + \
                        [l for l, g in zip(labels, groups) if g[0] not in ("position", "velocity")]
            variables = variables[:6]
        # Selected elements of the state and covariance
        idx = [labels.index(v) for v in variables]
        n = len(idx)
        prior_x, prior_P, post_x, post_P, true_x = (state[k] for k in ("prior_x", "prior_P", "post_x", "post_P", "true_x"))

        # Display transform: position and velocity relative to the estimate (posterior view) or to the
        # a priori (prior view), in units set by the spread shown; parameters as absolute values
        center_x = post_x if view == "posterior" else prior_x
        spread = np.sqrt(np.diag(post_P if view == "posterior" else prior_P))
        ref, fac, units, axis_labels = np.zeros(n), np.ones(n), [], []
        for a, i in enumerate(idx):
            relative, _, unit = Plotting._display(component_of[i], labels[i])
            if relative:
                quantity = "velocity" if component_of[i]["name"] == "velocity" else "position"
                fac[a], unit = Plotting._scale_unit(4 * spread[i], quantity)
                ref[a] = center_x[i]
                axis_labels.append(f"{labels[i]} − {'estimate' if view == 'posterior' else 'a priori'}")
            else:
                axis_labels.append(labels[i])
            units.append(unit)
        # Means and covariances in display units
        def shown(x):
            return (np.asarray(x)[idx] - ref) * fac
        prior_m, post_m, true_m = shown(prior_x), shown(post_x), shown(true_x)
        S = np.diag(fac)
        prior_C = S @ prior_P[np.ix_(idx, idx)] @ S
        post_C = S @ post_P[np.ix_(idx, idx)] @ S
        prior_s, post_s = np.sqrt(np.diag(prior_C)), np.sqrt(np.diag(post_C))
        # Axis limits: +-4 sigma of the posterior, or +-3.5 sigma of the a priori
        if view == "posterior":
            lims = [(post_m[a] - 4 * post_s[a], post_m[a] + 4 * post_s[a]) for a in range(n)]
        else:
            lims = [(prior_m[a] - 3.5 * prior_s[a], prior_m[a] + 3.5 * prior_s[a]) for a in range(n)]
        post_color, prior_color, truth_color = Plotting.T.accent, Plotting.T.muted, Plotting.T.flag
        # No a priori at an update (NaN)
        has_prior = bool(np.all(np.isfinite(prior_C)))

        with Plotting._styled():
            side = size or min(10.0, 1.9 * n + 1.2)
            fig = plt.figure(figsize=(side, side))
            axes = Plotting._corner_axes(fig, n, top=1.0 - 0.9 / side, bottom=0.6 / side + 0.05, left=0.12)
            # Corner: densities on the diagonal, ellipses below
            for (i, j), ax in axes.items():
                if i == j:
                    grid_x = np.linspace(*lims[i], 400)
                    ax.fill_between(grid_x, Plotting._gaussian(grid_x, post_m[i], post_s[i]), color=post_color, alpha=0.25, lw=0)
                    ax.plot(grid_x, Plotting._gaussian(grid_x, post_m[i], post_s[i]), color=post_color, lw=1.3)
                    if has_prior:
                        prior_curve = Plotting._gaussian(grid_x, prior_m[i], prior_s[i])
                        ax2 = ax.twinx()  # the prior is far flatter: its own scale
                        ax2.plot(grid_x, prior_curve, color=prior_color, lw=1.2, ls="--")
                        ax2.set_yticks([])
                        ax2.set_ylim(0, 1.15 * max(prior_curve.max(), 1e-300))
                        ax2.grid(False)
                        for spine in ax2.spines.values():
                            spine.set_visible(False)
                    ax.set_ylim(0, 1.15 * Plotting._gaussian(post_m[i], post_m[i], post_s[i]))
                    ax.set_yticks([])
                    if np.isfinite(true_m[i]):
                        ax.axvline(true_m[i], color=truth_color, lw=1.0)
                    ax.set_title(f"{variables[i]}\nσ post/prior {post_s[i] / prior_s[i]:.2g}" if has_prior
                                 else variables[i], fontsize=8, color=Plotting.T.label)
                else:
                    # A priori 1 and 3 sigma, then the posterior, its estimate and the truth
                    for k, style in [(3, "--"), (1, "-")] if has_prior else []:
                        e = Plotting._ellipse(prior_C[np.ix_([j, i], [j, i])], k) + prior_m[[j, i]]
                        ax.plot(e[:, 0], e[:, 1], color=prior_color, lw=0.9, ls=style)
                    one = Plotting._ellipse(post_C[np.ix_([j, i], [j, i])], 1) + post_m[[j, i]]
                    three = Plotting._ellipse(post_C[np.ix_([j, i], [j, i])], 3) + post_m[[j, i]]
                    ax.fill(one[:, 0], one[:, 1], color=post_color, alpha=0.3, lw=0)
                    ax.plot(three[:, 0], three[:, 1], color=post_color, lw=1.0)
                    ax.plot(post_m[j], post_m[i], "o", ms=4, color=post_color, mec=Plotting.T.background, mew=0.5, zorder=4)
                    if np.isfinite(true_m[j]) and np.isfinite(true_m[i]):
                        ax.plot(true_m[j], true_m[i], "*", ms=9, color=truth_color, mec=Plotting.T.background, mew=0.5, zorder=5)
                    # Posterior correlation of the pair
                    rho = post_C[i, j] / (post_s[i] * post_s[j])
                    ax.text(0.04, 0.95, f"ρ {rho:+.2f}".replace("-", "−"), transform=ax.transAxes, fontsize=7.5,
                            va="top", color=Plotting.T.label, bbox=dict(facecolor=Plotting.T.background, edgecolor="none", alpha=0.7, pad=1))
                    ax.set_ylim(*lims[i])
                ax.set_xlim(*lims[j])
                # Labels on the outer row and column only
                if i == n - 1:
                    ax.set_xlabel(f"{axis_labels[j]}" + (f" [{units[j]}]" if units[j] else ""), fontsize=8)
                if j == 0 and i > 0:
                    ax.set_ylabel(f"{axis_labels[i]}" + (f" [{units[i]}]" if units[i] else ""), fontsize=8)
                ax.ticklabel_format(useOffset=False, style="plain") if ax.get_xscale() == "linear" else None
            # Legend, title and frame note
            handles = [plt.Rectangle((0, 0), 1, 1, color=post_color, alpha=0.4, label="posterior 1σ (3σ outlined)")]
            if has_prior:
                handles.append(Line2D([], [], color=prior_color, lw=1.0, label="a priori 1σ, 3σ dashed"))
            if np.any(np.isfinite(true_m)):
                handles.append(Line2D([], [], ls="", marker="*", ms=9, color=truth_color, label="truth"))
            fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 1.0 - 0.95 / side), fontsize=8)
            frame_text = ("position, velocity: " + Plotting._frame_axes(frame, center)[2] + ", relative to the "
                          + ("estimate" if view == "posterior" else "a priori"))
            default_title = (f"A priori and posterior  ·  {view} view" if has_prior else
                             f"Posterior at {Plotting._et2dt([state['epoch']])[0]:%Y-%m-%d %H:%M} TDB")
            fig.suptitle(title or default_title, x=0.12, ha="left",
                         y=1.0 - 0.12 / side, fontsize=11)
            fig.text(0.12, 1.0 - 0.42 / side, frame_text, fontsize=8, color=Plotting.T.axis)
        return fig


    @staticmethod
    def plot_monte_carlo(errors, covariances, labels=None, title=None, size=None):
        """Monte Carlo test of covariance realism: the errors of many fits against the filter covariance.

        Each run (new measurement noise and a-priori error) gives one estimation error. Every pair
        panel shows the runs as points, the 1σ and 3σ ellipses of the filter's average covariance and
        the sample mean (cross); the diagonal shows each error's histogram against N(0, σ).

        The header gives two tests:

        - **NEES** (normalized estimation error squared) eᵀP⁻¹e, averaged over the runs: for a
          consistent filter it follows χ²(N·d)/N, so its mean lies near d (the number of variables)
          with the 95 % interval shown. Above it, the covariance is optimistic; below, pessimistic;
        - **bias** per axis: the sample mean against its standard error σ/√N. Beyond 3, the errors are
          biased (a systematic error the covariance cannot describe), flagged in vermillion. The spread
          (sample standard deviation / filter σ) separates the two failure modes: a wrong spread is a
          wrong covariance, a right spread with an offset mean is an unmodeled systematic error.

        Parameters
        ----------
        errors : array (N, d)
            One error per run, e.g. ``solution.mapped_state_errors(...)["error"][0]`` of each fit, in RTN.
        covariances : array (N, d, d) or (d, d)
            The filter's covariance of each run (or one for all).
        labels : list of str, optional
            Variable names; default ``R, T, N`` position then velocity.

        Returns
        -------
        matplotlib.figure.Figure
        """
        from scipy.stats import chi2 as chi2_dist

        # One covariance per run (a single one is shared)
        errors = np.asarray(errors, dtype=float)
        covariances = np.asarray(covariances, dtype=float)
        if covariances.ndim == 2:
            covariances = np.broadcast_to(covariances, (errors.shape[0],) + covariances.shape)
        N, d = errors.shape
        labels = labels or ["pos R", "pos T", "pos N", "vel R", "vel T", "vel N"][:d]
        # Statistics: NEES with its 95% interval, bias of the mean, spread against sigma
        mean_cov = covariances.mean(axis=0)
        sigma = np.sqrt(np.diag(mean_cov))
        nees = np.einsum("ni,ni->n", errors, np.linalg.solve(covariances, errors[..., None])[..., 0])
        nees_mean = float(np.mean(nees))
        nees_low, nees_high = chi2_dist.ppf([0.025, 0.975], N * d) / N
        sample_mean = errors.mean(axis=0)
        bias_z = sample_mean / (sigma / np.sqrt(N))
        spread = errors.std(axis=0, ddof=1) / sigma

        # Display units per variable: positions km -> m or km, velocities km/s -> mm/s
        fac, units = np.ones(d), []
        for a, label in enumerate(labels):
            quantity = "velocity" if label.startswith("vel") else "position"
            factor, unit = Plotting._scale_unit(max(3 * sigma[a], np.max(np.abs(errors[:, a]))), quantity)
            fac[a] = factor
            units.append(unit)
        # Scaled errors, covariance and axis limits (at least +-3.6 sigma)
        E = errors * fac
        C = mean_cov * np.outer(fac, fac)
        s = sigma * fac
        m = sample_mean * fac
        lims = [(min(-3.6 * s[a], E[:, a].min()) * 1.05, max(3.6 * s[a], E[:, a].max()) * 1.05) for a in range(d)]
        point_color, cov_color, flag = Plotting.T.accent, Plotting.T.text, Plotting.T.flag

        with Plotting._styled():
            side = size or min(10.5, 1.6 * d + 1.6)
            fig = plt.figure(figsize=(side, side))
            axes = Plotting._corner_axes(fig, d, top=1.0 - 1.15 / side, bottom=0.6 / side + 0.05, left=0.12)
            # Corner: histograms on the diagonal, scatter plus 1 and 3 sigma ellipses below
            for (i, j), ax in axes.items():
                biased_j = abs(bias_z[j]) > 3
                if i == j:
                    bins = np.linspace(*lims[i], 25)
                    ax.hist(E[:, i], bins=bins, density=True, color=point_color, alpha=0.45, lw=0)
                    grid_x = np.linspace(*lims[i], 300)
                    ax.plot(grid_x, Plotting._gaussian(grid_x, 0.0, s[i]), color=cov_color, lw=1.1)
                    ax.axvline(m[i], color=flag if biased_j else point_color, lw=1.2, ls="--")
                    ax.set_yticks([])
                    bias_text = f"{bias_z[i]:+.1f}" if abs(bias_z[i]) < 1e3 else f"{bias_z[i]:+.1e}"
                    ax.set_title(f"{labels[i]}\nmean {bias_text} σ/√N\nspread {spread[i]:.2f}σ", fontsize=7.5,
                                 color=flag if biased_j else Plotting.T.label)
                else:
                    # Each run, the filter ellipses and the sample mean
                    ax.plot(E[:, j], E[:, i], "o", ms=2.6, color=point_color, alpha=0.6, mew=0)
                    for k, style in [(1, "-"), (3, "--")]:
                        e = Plotting._ellipse(C[np.ix_([j, i], [j, i])], k)
                        ax.plot(e[:, 0], e[:, 1], color=cov_color, lw=1.0, ls=style)
                    biased = biased_j or abs(bias_z[i]) > 3
                    ax.plot(m[j], m[i], "X", ms=7, color=flag if biased else point_color, mec=Plotting.T.background, mew=0.6, zorder=5)
                    ax.set_ylim(*lims[i])
                ax.set_xlim(*lims[j])
                # Labels on the outer row and column only
                if i == d - 1:
                    ax.set_xlabel(f"{labels[j]} [{units[j]}]", fontsize=8)
                if j == 0 and i > 0:
                    ax.set_ylabel(f"{labels[i]} [{units[i]}]", fontsize=8)

            # Verdict: biased, consistent, optimistic or pessimistic
            biased_axes = [labels[a] for a in range(d) if abs(bias_z[a]) > 3]
            consistent = nees_low <= nees_mean <= nees_high
            if biased_axes:
                verdict = "biased: the errors are offset, which no covariance describes"
            elif consistent:
                verdict = "consistent"
            else:
                verdict = "covariance optimistic" if nees_mean > nees_high else "covariance pessimistic"
            lines = [f"{N} runs  ·  mean NEES {Plotting._fmt(nees_mean)} (consistent: {d}, 95 % interval {nees_low:.2f}–{nees_high:.2f})"
                     f"  ·  {verdict}",
                     f"biased axes (|mean| > 3 σ/√N): {', '.join(biased_axes) if biased_axes else 'none'}"
                     "  ·  spread: sample std / filter σ (consistent: about 1)"]
            # Title, statistics and legend
            fig.suptitle(title or "Monte Carlo: errors against the filter covariance", x=0.12, ha="left",
                         y=1.0 - 0.12 / side, fontsize=11)
            fig.text(0.12, 1.0 - 0.62 / side, "\n".join(lines), fontsize=8.5,
                     color=Plotting.T.text if consistent and not biased_axes else flag, linespacing=1.5)
            handles = [Line2D([], [], ls="", marker="o", ms=5, color=point_color, label="one run"),
                       Line2D([], [], color=cov_color, lw=1.0, label="filter 1σ (3σ dashed)"),
                       Line2D([], [], ls="", marker="X", ms=7, color=point_color, label="sample mean")]
            fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 1.0 - 1.2 / side), fontsize=8)
        return fig


    # ------------------------------------------------------------------------------------------------
    # B-plane
    # ------------------------------------------------------------------------------------------------

    @staticmethod
    def _ellipse_axes(P2):
        """1σ semi-major, semi-minor axes and the orientation of the major axis from T toward R [deg]."""
        values, vectors = np.linalg.eigh(P2)
        major = vectors[:, 1]
        theta = np.degrees(np.arctan2(major[1], major[0]))
        theta = (theta + 90) % 180 - 90  # an axis, not a direction
        return np.sqrt(max(values[1], 0)), np.sqrt(max(values[0], 0)), theta


    @staticmethod
    def plot_bplane(mappings, target=None, body_radius=None, sigma=3, title=None, width=11.0):
        """B-plane of one or several solutions: aimpoint, error ellipses, and the time of flight.

        Three panels:

        - **overview:** the flyby body (and its impact radius, the B magnitude below which the
          trajectory hits it, b = R √(1 + 2μ / (R v∞²))), the B-vector of each solution and the
          target. Ellipses smaller than the panel collapse to their dot;
        - **zoom:** B·T, B·R relative to the target (or the first solution), with the 1σ (filled) and
          ``sigma`` (dashed) ellipses, the mapped Monte Carlo samples if any, and the target;
        - **LTOF:** linearized time of flight to the B-plane relative to the same reference,
          ±1σ and ±``sigma``.

        Click a legend entry to hide or show that solution (interactive backends only; the zoom panel
        refits to what is shown). The legend gives each ellipse's 1σ semi-major and semi-minor axes, the orientation θ of the
        major axis (from T toward R) and σ(LTOF); with a target, also the miss in units of the 2-D
        covariance (√χ², 1 ≈ the 1σ ellipse). R points down, the usual B-plane convention.

        Parameters
        ----------
        mappings : dict
            ``{label: bplane.map_state_covariance(...)}``, e.g. one per data cutoff.
        target : sequence, optional
            Target ``(B·T, B·R)`` or ``(B·T, B·R, LTOF)`` [km, km, s].
        body_radius : float, optional
            Radius of the flyby body [km]. Default: the mean radius from ``scarabaeus.constants``.
        sigma : float
            The outer ellipse and interval.

        Returns
        -------
        matplotlib.figure.Figure
        """
        # A color and marker per solution
        labels = list(mappings)
        colors = {lab: Plotting.T.cycle[i % len(Plotting.T.cycle)] for i, lab in enumerate(labels)}
        markers = {lab: Plotting.MARKERS[i % len(Plotting.MARKERS)] for i, lab in enumerate(labels)}
        tags = {}  # label -> its legend text, which the clickable legend matches
        extents = {}
        first = mappings[labels[0]]
        # Body radius from constants, when known
        if body_radius is None:
            try:
                body_radius = float(getattr(scb.constants, first["body"]).mean_radius.values)
            except Exception:
                body_radius = None
        # Reference point: the target, or the first solution
        ref = np.asarray(target if target is not None else first["b"], dtype=float)
        ref_ltof = ref[2] if ref.size > 2 else first["b"][2]
        ref_name = "target" if target is not None else labels[0]
        for lab in labels:  # legend text: the ellipse in numbers
            m = mappings[lab]
            d, P2 = m["b"][:2] - ref[:2], m["P"][:2, :2]
            smaa, smia, theta = Plotting._ellipse_axes(P2)
            text = f"{lab}   SMAA {smaa:.3g}, SMIA {smia:.3g} km, θ {theta:+.0f}°, σ LTOF {np.sqrt(m['P'][2, 2]):.3g} s"
            if target is not None:
                text += f"   miss {np.hypot(*d):.3g} km = {np.sqrt(d @ np.linalg.solve(P2, d)):.2g}σ"
            tags[lab] = text
        shade = Plotting.T.shade

        with Plotting._styled():
            # Three panels: overview, aimpoint zoom, time of flight
            height = 5.4
            fig = plt.figure(figsize=(width, height))
            grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.25, 0.6], wspace=0.32,
                                    top=1.0 - 0.95 / height, bottom=1.2 / height)
            ax_all, ax_zoom, ax_t = (fig.add_subplot(grid[0, k]) for k in range(3))

            # Overview: body, impact radius, B-vectors
            if body_radius:
                ax_all.add_patch(plt.Circle((0, 0), body_radius, color=Plotting.T.body, lw=0, zorder=1))
                b_impact = body_radius * np.sqrt(1 + 2 * first["mu"] / (body_radius * first["vinf"] ** 2))
                ax_all.add_patch(plt.Circle((0, 0), b_impact, fill=False, ec=shade, ls=":", lw=0.9, zorder=1))
                ax_all.text(0, -b_impact, "impact radius", ha="center", va="bottom", fontsize=7, color=Plotting.T.axis)
            for lab in labels:
                bt, br = mappings[lab]["b"][:2]
                Plotting._tag(ax_all.plot([0, bt], [0, br], color=colors[lab], lw=0.8, alpha=0.6)[0], tags[lab])
                Plotting._tag(ax_all.plot(bt, br, markers[lab], ms=5, color=colors[lab], mec=Plotting.T.background, mew=0.6, zorder=4)[0], tags[lab])
            if target is not None:
                Plotting._tag(ax_all.plot(ref[0], ref[1], "+", ms=11, mew=1.6, color=Plotting.T.text, zorder=5)[0], "target")
            ax_all.plot(0, 0, ".", color=shade, ms=3)
            # Overview limits: every B-vector and the impact radius; R points down
            reach = max([np.hypot(*mappings[lab]["b"][:2]) for lab in labels] + [np.hypot(*ref[:2])]
                        + ([b_impact] if body_radius else []))
            ax_all.set_xlim(-1.15 * reach, 1.15 * reach)
            ax_all.set_ylim(1.15 * reach, -1.15 * reach)  # R down
            ax_all.set_aspect("equal")
            ax_all.set_xlabel("B·T [km]")
            ax_all.set_ylabel("B·R [km]")
            ax_all.set_title(f"B-plane, {first['body'].title()}-centered", loc="left", fontsize=10, color=Plotting.T.text, pad=15)
            ax_all.text(0, 1.02, f"v∞ {first['vinf']:.2f} km/s  ·  R down", transform=ax_all.transAxes,
                        fontsize=8, color=Plotting.T.axis, va="bottom")

            # Zoom on the aimpoint
            handles = []
            for lab in labels:
                m, c = mappings[lab], colors[lab]
                d = m["b"][:2] - ref[:2]
                P2 = m["P"][:2, :2]
                # 1 sigma and n sigma ellipses about each solution's offset from the reference
                one, outer = Plotting._ellipse(P2, 1) + d, Plotting._ellipse(P2, sigma) + d
                text = tags[lab]
                extents[lab] = float(np.max(np.abs(np.r_[outer.ravel(), d])))
                # Monte Carlo samples, when mapped
                if m["samples"] is not None:
                    s = m["samples"][:, :2] - ref[:2]
                    Plotting._tag(ax_zoom.plot(s[:, 0], s[:, 1], "o", ms=1.6, mew=0, color=c, alpha=0.35, zorder=2)[0], text)
                Plotting._tag(ax_zoom.fill(one[:, 0], one[:, 1], color=c, alpha=0.15, lw=0, zorder=2)[0], text)
                Plotting._tag(ax_zoom.plot(one[:, 0], one[:, 1], color=c, lw=1.4, zorder=3)[0], text)
                Plotting._tag(ax_zoom.plot(outer[:, 0], outer[:, 1], color=c, lw=1.0, ls="--", zorder=3)[0], text)
                Plotting._tag(ax_zoom.plot(*d, markers[lab], ms=7, color=c, mec=Plotting.T.background, mew=0.8, zorder=5)[0], text)
                handles.append(Line2D([], [], color=c, lw=1.4, marker=markers[lab], ms=6, mec=Plotting.T.background, label=text))
            if target is not None:
                Plotting._tag(ax_zoom.plot(0, 0, "+", ms=13, mew=1.8, color=Plotting.T.text, zorder=6)[0], "target")
                handles.append(Line2D([], [], ls="", marker="+", ms=10, mew=1.6, color=Plotting.T.text, label="target"))
            ax_zoom.axhline(0, color=shade, lw=0.6)
            ax_zoom.axvline(0, color=shade, lw=0.6)

            # Zoom limits follow the solutions shown
            def rescale(hidden):
                """Fit the zoom panel to the solutions still shown."""
                shown = [extents[lab] for lab in labels if tags[lab] not in hidden] or list(extents.values())
                extent = max(shown)
                ax_zoom.set_xlim(-1.08 * extent, 1.08 * extent)
                ax_zoom.set_ylim(1.08 * extent, -1.08 * extent)

            rescale(set())
            ax_zoom.set_aspect("equal")
            ax_zoom.set_xlabel(f"Δ B·T from {ref_name} [km]")
            ax_zoom.set_ylabel(f"Δ B·R from {ref_name} [km]")
            ax_zoom.set_title("Aimpoint dispersion", loc="left", fontsize=10, color=Plotting.T.text, pad=15)
            note = f"1σ filled, {sigma:g}σ dashed" + (", dots: mapped samples" if any(
                mappings[lab]["samples"] is not None for lab in labels) else "")
            ax_zoom.text(0, 1.02, note, transform=ax_zoom.transAxes, fontsize=8, color=Plotting.T.axis, va="bottom")

            # Linearized time of flight
            x = np.arange(len(labels))
            dt = np.array([mappings[lab]["b"][2] - ref_ltof for lab in labels])
            sig_t = np.array([np.sqrt(mappings[lab]["P"][2, 2]) for lab in labels])
            # Per solution: +-1 and +-n sigma bars, the offset, and the sample spread
            for k, lab in enumerate(labels):
                c = colors[lab]
                Plotting._tag(ax_t.plot([k, k], [dt[k] - sigma * sig_t[k], dt[k] + sigma * sig_t[k]], color=c, lw=5, alpha=0.18,
                               solid_capstyle="butt")[0], tags[lab])
                Plotting._tag(ax_t.plot([k, k], [dt[k] - sig_t[k], dt[k] + sig_t[k]], color=c, lw=5, alpha=0.45,
                               solid_capstyle="butt")[0], tags[lab])
                Plotting._tag(ax_t.plot(k, dt[k], markers[lab], ms=6.5, color=c, mec=Plotting.T.background, mew=0.8, zorder=4)[0], tags[lab])
                if mappings[lab]["samples"] is not None:
                    spread = np.std(mappings[lab]["samples"][:, 2], ddof=1)
                    for edge in (dt[k] + spread, dt[k] - spread):
                        Plotting._tag(ax_t.plot([k - 0.28, k + 0.28], [edge] * 2, color=c, lw=0.9)[0], tags[lab])
            # Axis and labels
            ax_t.axhline(0, color=shade, lw=0.6)
            ax_t.set_xticks(x)
            ax_t.set_xticklabels([f"{i + 1}" for i in x])
            ax_t.set_xlim(-0.6, len(labels) - 0.4)
            ax_t.grid(axis="x", visible=False)
            ax_t.set_xlabel("solution (legend order)")
            ax_t.set_ylabel(f"Δ LTOF from {ref_name} [s]")
            ax_t.set_title("Time of flight", loc="left", fontsize=10, color=Plotting.T.text, pad=15)
            ax_t.text(0, 1.02, f"±1σ dark, ±{sigma:g}σ light" + (", ticks: sample σ" if any(
                mappings[lab]["samples"] is not None for lab in labels) else ""), transform=ax_t.transAxes,
                      fontsize=8, color=Plotting.T.axis, va="bottom")

            # Title and a clickable legend
            top = 1.0 - 0.1 / height
            fig.suptitle(title or "B-plane targeting uncertainty", x=0.125, ha="left", y=top, fontsize=11)
            fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.12, 0.0), ncol=1, handletextpad=0.5,
                       fontsize=8)
            Plotting.interactive_legend(fig, on_toggle=rescale)
        return fig

    # The data colors of the navigation plots' light theme, the color cycle of use_style()
    style_palette = PALETTE

    # endregion Navigation plots #
    # ----------------------------#


Plotting.register_theme(Plotting.LIGHT)
Plotting.register_theme(Plotting.DARK)

# Light is these plots' look as it always was; under another theme (Plotting.set_theme) each plot
# is drawn as before and its figure recolored to the theme as soon as it is drawn, and the style
# setters set the theme's counterparts of their colors. The navigation plots read the theme
# themselves and are not wrapped.
_READS_THE_THEME = frozenset((
    "plot_bplane",
    "plot_consistency",
    "plot_convergence",
    "plot_correlation",
    "plot_covariance_shape",
    "plot_editing",
    "plot_monte_carlo",
    "plot_parameter_learning",
    "plot_prior_posterior",
    "plot_residual_summary",
    "plot_residuals",
    "plot_tracking_timeline",
))
_STYLE_SETTERS = ("set_custom_styling", "_apply_tutorial_style", "_apply_showcase_style")
for _name, _attr in list(vars(Plotting).items()):
    if not isinstance(_attr, staticmethod):
        continue
    if _name.startswith(("plot_", "draw_")) and _name not in _READS_THE_THEME:
        setattr(Plotting, _name, staticmethod(Plotting.themed_plot(_attr.__func__)))
    elif _name in _STYLE_SETTERS:
        setattr(Plotting, _name, staticmethod(Plotting.themed_style(_attr.__func__)))
del _name, _attr


@Plotting.on_switch
def _palettes_follow_the_theme(swap):
    """Give Plotting's color tables the new theme's colors, so a plot or a user that reads
    ``Plotting.color_palettes[...]`` gets the active theme's. Colors that are not a theme's (a
    palette a user added) stay. New lists, so a copy of the old table keeps the old colors."""

    def one(color):
        try:
            return swap(color)
        except (ValueError, TypeError):
            return color

    for key, colors in list(Plotting.color_palettes.items()):
        Plotting.color_palettes[key] = [one(c) for c in colors]
    for key, color in list(Plotting.timeline_colors.items()):
        Plotting.timeline_colors[key] = one(color)
    style = Plotting.trajectory_difference_style
    style["colors"] = [one(c) for c in style["colors"]]
    style["encounter_color"] = one(style["encounter_color"])
    Plotting._SHOWCASE_PALETTE = [one(c) for c in Plotting._SHOWCASE_PALETTE]
