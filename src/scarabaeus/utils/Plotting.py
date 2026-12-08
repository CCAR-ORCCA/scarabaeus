# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import os
import json

from scarabaeus import (
    constants,
    Units,
    EpochArray,
    ArrayWUnits,
    MonteCarloSamples,
    SolutionOD,
    Trajectory,
    Bplane,
    FilterOD,
    Utils,
    ScenarioSetup,
    MediaCorrections,
)

import scarabaeus.utils.NumpyWrapper as np
import pickle
import warnings
from cycler import cycler

from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import matplotlib.gridspec as gridspec

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.lines as mlines
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib import ticker as mtick
import matplotlib.cm as cm
from matplotlib.patches import Ellipse
from matplotlib.ticker import AutoMinorLocator
import matplotlib.ticker as mticker
from matplotlib.ticker import LogLocator
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset


from scarabaeus import SolutionOD
from scarabaeus import Trajectory
from scarabaeus import EpochArray
from scarabaeus import Bplane
from scarabaeus import FilterOD
from scarabaeus import Utils
from scarabaeus import ScenarioSetup
from scarabaeus.utils.NavigationPlots import NavigationPlots


# ----------------------#
#   Class Definition   #
# ----------------------#
class Plotting(NavigationPlots):
    """
    Collection of standardised plotting utilities for Scarabaeus output data.

    Provides methods to visualise OD solutions, trajectories, residuals,
    covariance ellipses, B-plane maps, and more.  All methods apply a
    consistent style defined in :meth:`set_custom_styling`.

    Notes
    -----
    Scarabaeus' plotting library contains multiple color palettes. See below
    for the colors contained within each:

    .. plot:: api_ref/utils/plotting/show_colors.py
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
                "grid.color": "#E0E0E0",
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
                "grid.color": "gray",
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
    _STATE_ERROR_LABELS_RTN = (
        r"$\varepsilon_R$ [km]", r"$\varepsilon_T$ [km]", r"$\varepsilon_N$ [km]",
        r"$\varepsilon_{\dot{R}}$ [km/s]", r"$\varepsilon_{\dot{T}}$ [km/s]",
        r"$\varepsilon_{\dot{N}}$ [km/s]",
    )
    _STATE_ERROR_LABELS = (
        r"$\varepsilon_x$ [km]", r"$\varepsilon_y$ [km]", r"$\varepsilon_z$ [km]",
        r"$\varepsilon_{\dot{x}}$ [km/s]", r"$\varepsilon_{\dot{y}}$ [km/s]",
        r"$\varepsilon_{\dot{z}}$ [km/s]",
    )

    @staticmethod
    def state_errors(
        solution_it: SolutionOD,
        true_trajectory: Trajectory,
        epochs: EpochArray = None,
        source: str = "updates",
        use_smoothed: bool = True,
        rtn_about=None,
    ):
        """ Position and velocity errors of a solution against a truth, with
            their one-sigma.

            Two sources, which answer different questions:

            * ``"updates"``: the filter's estimate at each update
              (:meth:`~scarabaeus.SolutionOD.estimate_history`, smoothed when asked
              for and available) with that update's own covariance. A consistency
              check of the filter. ``epochs`` must be update epochs; ``None`` takes
              every row.
            * ``"post_fit"``: the post-fit state
              (:meth:`~scarabaeus.SolutionOD.propagate_state`) with the propagated
              covariance (:meth:`~scarabaeus.SolutionOD.propagate_covariance`), at
              any epochs, outside the arc included. ``None`` takes the reference
              trajectory's epochs.

            The truth is read at the same epochs in the estimate's own frame and
            about its origin, so the two are compared in the same coordinates.

            Parameters
            ----------
            solution_it : :class:`~scarabaeus.SolutionOD`
                The solution.
            true_trajectory : :class:`~scarabaeus.Trajectory`
                The truth.
            epochs : :class:`~scarabaeus.EpochArray`, optional
                Epochs to evaluate. Defaults to ``None``, the source's own (see
                above).
            source : str, optional
                ``"updates"`` or ``"post_fit"``. Defaults to ``"updates"``.
            use_smoothed : bool, optional
                Use the smoothed estimates and covariances when the solution has
                them. Defaults to ``True``.
            rtn_about : Body, str or int, optional
                A body (or its name or SPICE id, e.g. ``"EARTH"``) whose RTN axes
                the errors and covariance are rotated into. Defaults to ``None``,
                no rotation.

            Returns
            -------
            ets : numpy.ndarray
                (N,) epochs, TDB seconds past J2000.
            errors : numpy.ndarray
                (N, 6) estimate minus truth, km and km/s.
            sigmas : numpy.ndarray
                (N, 6) one-sigma, km and km/s.

            Raises
            ------
            ValueError
                If ``source`` is neither ``"updates"`` nor ``"post_fit"``, or, for
                ``"updates"``, the solution has no covariance history.

            Notes
            -----
            With ``rtn_about`` the errors and the covariance are rotated, row by
            row, into the RTN axes of the truth's state relative to that body: R
            along the position from the body, N along the orbit normal r × v,
            T = N × R. About the Earth, R is the line of sight from the Earth (what
            range and Doppler see) and T, N span the plane of the sky. The velocity
            errors are the inertial velocity errors resolved along R, T, N (the
            frame's rotation is not removed). The sigmas are those of the rotated
            covariance.
        """
        from scarabaeus import SpiceManager

        km, kms = SpiceManager._spc_pos_units, SpiceManager._spc_vel_units
        ref = solution_it.filter.trajectory
        body = ref._single_body() if ref._is_multi_leg() else ref.body

        if source == "updates":
            smoothed = bool(use_smoothed and solution_it.deviation_smooth is not None)
            hist = solution_it.estimate_history(smoothed=smoothed)
            if epochs is not None:
                hist = hist.select(hist.rows(epochs))
            ets = np.asarray(hist.epochs.et, dtype=float).ravel()
            pos, vel = hist["position", body], hist["velocity", body]
            est = np.hstack([
                pos.quantity.convert_to(km).values, vel.quantity.convert_to(kms).values
            ])
            hist.sigma(("position", body))  # raises without a covariance history
            f = np.concatenate([
                np.full(3, float(np.asarray(ArrayWUnits(1.0, pos.quantity.units).convert_to(km).values).ravel()[0])),
                np.full(3, float(np.asarray(ArrayWUnits(1.0, vel.quantity.units).convert_to(kms).values).ravel()[0])),
            ])
            keys = [("position", body), ("velocity", body)]
            cov = np.block([[hist.covariance(a, b) for b in keys] for a in keys]) * np.outer(f, f)
            legs = hist.legs if hist.legs is not None else np.full(len(ets), -1)
            frames = [pos.frame] * len(ets)
            origins = [
                solution_it._state_template(None if leg < 0 else int(leg)).origin for leg in legs
            ]
        elif source == "post_fit":
            if epochs is None:
                epochs = ref.epoch
            ets = np.asarray(epochs.to(sys="TDB").et, dtype=float).ravel()
            epoch_array = EpochArray(ets, sys="TDB")
            states = solution_it.propagate_state(epoch_array, use_smoothed=use_smoothed)
            covs = solution_it.propagate_covariance(epoch_array, use_smoothed=use_smoothed)
            est = np.zeros((len(ets), 6))
            cov = np.zeros((len(ets), 6, 6))
            frames, origins = [], []
            for k, state in enumerate(states):
                row, found = 0, {}
                for name, size, _, _, owner, value in state.state:
                    if name in ("position", "velocity") and name not in found and (
                        getattr(owner, "spice_id", None) == getattr(body, "spice_id", None)
                    ):
                        found[name] = (row, value)
                    row += size
                P = np.asarray(covs[k], dtype=float)
                idx, f = [], []
                for col, name, units in ((0, "position", km), (3, "velocity", kms)):
                    start, value = found[name]
                    q = value.quantity
                    factor = float(np.asarray(ArrayWUnits(1.0, q.units).convert_to(units).values))
                    est[k, col : col + 3] = np.asarray(q.values, dtype=float).ravel()[:3] * factor
                    idx += list(range(start, start + 3))
                    f += [factor] * 3
                cov[k] = P[np.ix_(idx, idx)] * np.outer(f, f)
                frames.append(found["position"][1].frame)
                origins.append(state.origin)
        else:
            raise ValueError(f"source must be 'updates' or 'post_fit', not {source!r}.")

        truth = np.full((len(ets), 6), np.nan)
        about = np.full((len(ets), 6), np.nan)
        groups = {}
        for k, (frame, origin) in enumerate(zip(frames, origins)):
            key = (frame.with_origin(None).name, getattr(origin, "spice_id", origin))
            groups.setdefault(key, (frame.with_origin(None), origin, []))[2].append(k)
        for frame, origin, rows in groups.values():
            ep = EpochArray(ets[rows], sys="TDB")
            _, p, v = true_trajectory.get_states(ep, frame=frame, origin=origin)
            truth[rows] = np.hstack([p.quantity.values, v.quantity.values])
            if rtn_about is not None:
                # The truth about the RTN body, in the same axes as the errors
                _, p, v = true_trajectory.get_states(ep, frame=frame, origin=rtn_about)
                about[rows] = np.hstack([p.quantity.values, v.quantity.values])
        err = est - truth
        if rtn_about is not None:
            C = Plotting._rtn_axes(about)
            R6 = np.zeros((len(ets), 6, 6))
            R6[:, :3, :3] = C
            R6[:, 3:, 3:] = C
            err = np.einsum("nij,nj->ni", R6, err)
            cov = R6 @ cov @ np.transpose(R6, (0, 2, 1))
        sig = np.sqrt(np.clip(np.diagonal(cov, axis1=1, axis2=2), 0.0, None))
        return ets, err, sig

    @staticmethod
    def _rtn_axes(states) -> np.ndarray:
        """
        (N, 3, 3) rotations whose rows are R, T, N of each (N, 6) state:
        R along the position, N along r × v, T = N × R.
        """
        states = np.asarray(states, dtype=float).reshape(-1, 6)
        r, v = states[:, :3], states[:, 3:]
        R = r / np.linalg.norm(r, axis=1, keepdims=True)
        h = np.cross(r, v)
        N = h / np.linalg.norm(h, axis=1, keepdims=True)
        T = np.cross(N, R)
        return np.stack([R, T, N], axis=1)

    @staticmethod
    def _time_axis_days(ets, relative_to: str = "first"):
        """Days from the first (or last) epoch, and the axis label."""
        ets = np.asarray(ets, dtype=float)
        if relative_to == "last":
            return (ets - ets[-1]) / 86400.0, "Time - $t_f$ [days]"
        if relative_to == "first":
            return (ets - ets[0]) / 86400.0, "Time - $t_0$ [days]"
        return ets, "Time [TDB s]"

    @staticmethod
    def plot_state_errors(
        solution_it: SolutionOD,
        true_trajectory: Trajectory,
        epochs: EpochArray,
        n_sigma: int,
        title: str = "State Errors",
        t_0: bool = True,
        scale: str = "linxy",
        x_offset_flag: bool = False,
        use_smoothed: bool = True,
        source: str = "updates",
        axs=None,
        rtn_about=None,
    ):
        """ Plot the position and velocity errors and their sigma bands.

            Parameters
            ----------
            solution_it : :class:`~scarabaeus.SolutionOD`
                The solution.
            true_trajectory : :class:`~scarabaeus.Trajectory`
                The truth.
            epochs : :class:`~scarabaeus.EpochArray` or None
                Epochs to plot; ``None`` for the source's own (see
                :meth:`state_errors`).
            n_sigma : int
                Number of sigma bands.
            title : str, optional
                Figure title, used only on a new figure. Defaults to
                ``"State Errors"``.
            t_0 : bool, optional
                Time axis in days from the first epoch; TDB seconds otherwise.
                Defaults to ``True``.
            scale : str, optional
                Axis scaling, see :meth:`apply_scale_to_axes`. Defaults to
                ``"linxy"``.
            x_offset_flag : bool, optional
                Offset the time axis, see :meth:`plot_with_x_offset`. Defaults to
                ``False``.
            use_smoothed : bool, optional
                Use the smoothed estimates and covariances when available. Defaults
                to ``True``.
            source : str, optional
                ``"updates"`` (each update's estimate and covariance) or
                ``"post_fit"`` (post-fit state and propagated covariance, at any
                epochs); see :meth:`state_errors`. Defaults to ``"updates"``.
            axs : array_like of matplotlib.axes.Axes, optional
                (2, 3) axes to draw on: rows position, velocity; columns the three
                components. Defaults to ``None``, a new figure.
            rtn_about : Body, str or int, optional
                Body (e.g. ``"EARTH"``) whose RTN axes, from the truth's state about
                it, the errors and sigmas are rotated into; see
                :meth:`state_errors`. Defaults to ``None``, the estimate's frame.

            Returns
            -------
            matplotlib.figure.Figure
                The figure (that of ``axs`` when given).
        """
        colors = Plotting.color_palettes["cu_palette"]
        ets, err, sig = Plotting.state_errors(
            solution_it, true_trajectory, epochs, source, use_smoothed, rtn_about=rtn_about
        )
        t, x_label = Plotting._time_axis_days(ets, "first" if t_0 else None)
        if x_offset_flag:
            t = np.asarray(Plotting.plot_with_x_offset(t, x_offset_flag), dtype=float)

        fig, axs = Plotting._new_axes(2, 3, axs, figsize=(19, 9), title=title)
        for ax in axs.flat:
            Plotting.apply_scale_to_axes(ax, scale)
        Plotting.draw_errors(
            axs, t, err, sig, n_sigma, error_color=colors[1], sigma_color=colors[0]
        )
        labels = Plotting._STATE_ERROR_LABELS if rtn_about is None else Plotting._STATE_ERROR_LABELS_RTN
        for ax, ylabel in zip(axs.flat, labels):
            Plotting._style_axes(ax, x_label, ylabel)
            ax.set_xlim(np.min(t), np.max(t))
        fig.tight_layout()
        return fig

    @staticmethod
    def plot_state_errors_norm(
        solution_it: SolutionOD,
        true_trajectory: Trajectory,
        epochs: EpochArray,
        n_sigma: int,
        title: str = "State Errors Norm",
        t_0: bool = True,
        scale: str = "linxy",
        x_offset_flag: bool = False,
        use_smoothed: bool = True,
        source: str = "updates",
        axs=None,
        rtn_about=None,
    ):
        """ Plot the absolute position and velocity errors on a log scale.

            The sigma bands run from 0 to kσ.

            Parameters
            ----------
            solution_it : :class:`~scarabaeus.SolutionOD`
                The solution.
            true_trajectory : :class:`~scarabaeus.Trajectory`
                The truth.
            epochs : :class:`~scarabaeus.EpochArray` or None
                Epochs to plot; ``None`` for the source's own (see
                :meth:`state_errors`).
            n_sigma : int
                Number of sigma bands.
            title : str, optional
                Figure title, used only on a new figure. Defaults to
                ``"State Errors Norm"``.
            t_0 : bool, optional
                Time axis in days from the first epoch; TDB seconds otherwise.
                Defaults to ``True``.
            scale : str, optional
                Axis scaling, see :meth:`apply_scale_to_axes`. Defaults to
                ``"linxy"``.
            x_offset_flag : bool, optional
                Offset the time axis, see :meth:`plot_with_x_offset`. Defaults to
                ``False``.
            use_smoothed : bool, optional
                Use the smoothed estimates and covariances when available. Defaults
                to ``True``.
            source : str, optional
                ``"updates"`` (each update's estimate and covariance) or
                ``"post_fit"`` (post-fit state and propagated covariance, at any
                epochs); see :meth:`state_errors`. Defaults to ``"updates"``.
            axs : array_like of matplotlib.axes.Axes, optional
                (2, 3) axes to draw on: rows position, velocity; columns the three
                components. Defaults to ``None``, a new figure.
            rtn_about : Body, str or int, optional
                Body (e.g. ``"EARTH"``) whose RTN axes, from the truth's state about
                it, the errors and sigmas are rotated into; see
                :meth:`state_errors`. Defaults to ``None``, the estimate's frame.

            Returns
            -------
            matplotlib.figure.Figure
                The figure (that of ``axs`` when given).
        """
        colors = Plotting.color_palettes["cu_palette"]
        ets, err, sig = Plotting.state_errors(
            solution_it, true_trajectory, epochs, source, use_smoothed, rtn_about=rtn_about
        )
        t, x_label = Plotting._time_axis_days(ets, "first" if t_0 else None)
        if x_offset_flag:
            t = np.asarray(Plotting.plot_with_x_offset(t, x_offset_flag), dtype=float)

        fig, axs = Plotting._new_axes(2, 3, axs, figsize=(19, 9), title=title)
        for ax in axs.flat:
            Plotting.apply_scale_to_axes(ax, scale)
        Plotting.draw_errors(
            axs, t, err, sig, n_sigma, absolute=True,
            error_color=colors[1], sigma_color=colors[0],
        )
        labels = Plotting._STATE_ERROR_LABELS if rtn_about is None else Plotting._STATE_ERROR_LABELS_RTN
        for ax, ylabel in zip(axs.flat, labels):
            Plotting._style_axes(ax, x_label, ylabel)
        for ax in axs[1]:
            ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1e"))
        fig.tight_layout()
        return fig

    @staticmethod
    def plot_compare_state_error_norm(
        solutions,
        true_trajectory,
        epochs_list,
        n_sigma,
        title="State Error Comparison",
        labels=None,
        t_0=True,
        scale="linxy",
        x_offset_flag=False,
        use_smoothed=True,
        source: str = "updates",
        axs=None,
    ):
        """ Plot the absolute state errors of several solutions on the same
            axes.

            For example, the iterations of a fit. The sigma bands are those of the
            first solution. The axes are the estimate's frame (no RTN option).

            Parameters
            ----------
            solutions : list of :class:`~scarabaeus.SolutionOD`
                The solutions.
            true_trajectory : :class:`~scarabaeus.Trajectory`
                The truth.
            epochs_list : list
                One :class:`~scarabaeus.EpochArray` (or ``None``) per solution; see
                :meth:`state_errors`.
            n_sigma : int
                Number of sigma bands.
            title : str, optional
                Figure title, used only on a new figure. Defaults to
                ``"State Error Comparison"``.
            labels : list of str, optional
                One label per solution. Defaults to ``None``: IT1, IT2, ...
            t_0 : bool, optional
                Time axis in days from each solution's first epoch; TDB seconds
                otherwise. Defaults to ``True``.
            scale : str, optional
                Axis scaling, see :meth:`apply_scale_to_axes`. Defaults to
                ``"linxy"``.
            x_offset_flag : bool, optional
                Offset the time axis, see :meth:`plot_with_x_offset`. Defaults to
                ``False``.
            use_smoothed : bool, optional
                Use the smoothed estimates and covariances when available. Defaults
                to ``True``.
            source : str, optional
                ``"updates"`` or ``"post_fit"``; see :meth:`state_errors`. Defaults
                to ``"updates"``.
            axs : array_like of matplotlib.axes.Axes, optional
                (2, 3) axes to draw on. Defaults to ``None``, a new figure.

            Returns
            -------
            matplotlib.figure.Figure
                The figure (that of ``axs`` when given).
        """
        sigma_color = Plotting.color_palettes["scb_palette"][2]
        it_colors = Plotting.color_palettes["colorblind_friendly_palette"]
        colors = [it_colors[6], it_colors[1], it_colors[2]]
        if labels is None:
            labels = [f"IT{i+1}" for i in range(len(solutions))]

        fig, axs = Plotting._new_axes(2, 3, axs, figsize=(19, 9), title=title)
        for ax in axs.flat:
            Plotting.apply_scale_to_axes(ax, scale)
        x_label = None
        for i, (solution, epochs) in enumerate(zip(solutions, epochs_list)):
            ets, err, sig = Plotting.state_errors(
                solution, true_trajectory, epochs, source, use_smoothed
            )
            t, x_label = Plotting._time_axis_days(ets, "first" if t_0 else None)
            if x_offset_flag:
                t = np.asarray(Plotting.plot_with_x_offset(t, x_offset_flag), dtype=float)
            Plotting.draw_errors(
                axs, t, err, sig if i == 0 else None, n_sigma, absolute=True,
                error_color=colors[i % len(colors)], sigma_color=sigma_color,
                label=labels[i], linestyle="-", marker=None,
            )
        for ax, ylabel in zip(axs.flat, Plotting._STATE_ERROR_LABELS):
            Plotting._style_axes(ax, x_label, ylabel, legend=False)
        for ax in axs[1]:
            ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1e"))
        axs[0, 0].legend(loc="upper left")
        fig.tight_layout()
        return fig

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
            ax.axvline(t_axis[i + 1], color="gray", linestyle="--", linewidth=0.8)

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
    def plot_parameters_estimate(
        solution_it: SolutionOD,
        epochs: EpochArray,
        n_sigma: int,
        title="Parameters Estimates",
        sample_points: int = 40,
        t_0: bool = True,
        use_smoothed: bool = True,
    ):
        """ Plot each parameter's estimate after each update.

            Each component gets ±nσ error bars and shaded bands. Only
            ``sample_points`` evenly spaced rows are drawn.

            Parameters
            ----------
            solution_it : :class:`~scarabaeus.SolutionOD`
                The solution.
            epochs : :class:`~scarabaeus.EpochArray` or None
                Update epochs to plot; ``None`` plots every row.
            n_sigma : int
                Half-length of the error bars in sigmas, and the number of shaded
                bands (at most 3).
            title : str, optional
                Prefix of each figure's title. Defaults to
                ``"Parameters Estimates"``.
            sample_points : int, optional
                Number of rows drawn. Defaults to ``40``.
            t_0 : bool, optional
                Time axis in days relative to the first epoch; TDB seconds
                otherwise. Defaults to ``True``.
            use_smoothed : bool, optional
                Use the smoothed estimates and sigmas when available. Defaults to
                ``True``.

            Returns
            -------
            list of matplotlib.figure.Figure
                One per parameter.
        """
        colors = Plotting.color_palettes["scb_palette"]
        error_point_color, sigma_color = colors[0], colors[2]

        hist = Plotting._parameter_estimates(solution_it, epochs, use_smoothed)
        ets = np.asarray(hist.epochs.et, dtype=float).ravel()
        t = (ets - ets[0]) / 86400.0 if t_0 else ets
        rows = np.linspace(0, len(t) - 1, min(sample_points, len(t)), dtype=int)

        figures = []
        for key in hist.parameters():
            est = Plotting._values(hist[key])[rows]
            sig = Plotting._values(hist.sigma(key))[rows]
            label = Plotting._parameter_label(hist, key)
            size = est.shape[1]
            fig, axs = Plotting._new_axes(
                size, 1, figsize=(10, 3.5 * size), title=f"{title} - {label}"
            )
            for j, ax in enumerate(axs[:, 0]):
                Plotting.draw_estimates(
                    ax, t[rows], est[:, j], sig[:, j], n_sigma,
                    point_color=error_point_color, sigma_color=sigma_color,
                )
                Plotting._draw_leg_changes(ax, hist.select(rows), t[rows])
                Plotting._style_axes(
                    ax, "Time - $t_0$ [days]" if t_0 else "Time [TDB s]",
                    f"{key[0]}[{j}]" if size > 1 else key[0],
                )
            plt.tight_layout()
            figures.append(fig)
        return figures

    @staticmethod
    def plot_fogm_parameters_estimate(
        solution_it: SolutionOD,
        epochs: EpochArray,
        n_sigma: int,
        title: str = "FOGM Parameter Estimates",
        sample_points: int = 40,
        t_0: bool = True,
        use_smoothed: bool = True,
    ):
        """ Plot the estimates of the Gauss-Markov parameters only.

            Parameters
            ----------
            solution_it : :class:`~scarabaeus.SolutionOD`
                The solution.
            epochs : :class:`~scarabaeus.EpochArray` or None
                Update epochs to plot; ``None`` plots every row.
            n_sigma : int
                Half-length of the error bars in sigmas, and the number of shaded
                bands (at most 3).
            title : str, optional
                Prefix of each figure's title. Defaults to
                ``"FOGM Parameter Estimates"``.
            sample_points : int, optional
                Number of evenly spaced rows drawn. Defaults to ``40``.
            t_0 : bool, optional
                Time axis in days relative to the first epoch; TDB seconds
                otherwise. Defaults to ``True``.
            use_smoothed : bool, optional
                Use the smoothed estimates and sigmas when available. Defaults to
                ``True``.

            Returns
            -------
            list of matplotlib.figure.Figure
                One per Gauss-Markov parameter.

            Raises
            ------
            ValueError
                If a piecewise parameter's size is not a multiple of 3.

            Notes
            -----
            Supported parameters: ``a_fogm``, ``beta_fogm``, ``a_pfogm``,
            ``beta_pfogm``.

            A piecewise parameter (``a_pfogm``, ``beta_pfogm``) is stored with size
            3 * n_batches, but only the batch active at each epoch is plotted, so
            its figure always has 3 rows (x, y, z).
        """
        colors = Plotting.color_palettes["scb_palette"]
        error_point_color, sigma_color = colors[0], colors[2]

        hist = Plotting._parameter_estimates(solution_it, epochs, use_smoothed)
        t_raw = np.asarray(hist.epochs.et, dtype=float).ravel()
        if t_0:
            t = (t_raw - t_raw[0]) / 86400.0
            x_label = "Time - $t_0$ [days]"
        else:
            t = t_raw
            x_label = "Time [TDB s]"
        rows = np.linspace(0, len(t) - 1, min(sample_points, len(t)), dtype=int)
        t_sampled, t_raw_sampled = t[rows], t_raw[rows]

        def _get_piecewise_model():
            prop = getattr(solution_it.filter, "propagator", None)
            if prop is None:
                return None
            fms = getattr(prop, "_force_models", None)
            if fms is None:
                fms = getattr(prop, "force_models", None)
            if fms is None:
                return None
            iterable = fms.values() if isinstance(fms, dict) else fms
            # Prefer the built sub-model: it owns the batch grid in raw ET and
            # the authoritative index lookup. The force model wrapping it also
            # answers to `t0`, but that one is rebound to each propagation leg.
            for fm in iterable:
                if hasattr(fm, "_get_active_batch_index"):
                    return fm
                inner = getattr(fm, "force_models", None)
                if isinstance(inner, dict):
                    sub = inner.get("PiecewiseFirstOrderGaussMarkov")
                    if sub is not None:
                        return sub
            for fm in iterable:
                if hasattr(fm, "t0") and (
                    hasattr(fm, "n_batches") or hasattr(fm, "pfogm_n_batches")
                ):
                    return fm
            return None

        pfogm_model = _get_piecewise_model()

        def _active_batch_index(epoch_value, full_size):
            """Resolve active batch index for a piecewise stochastic state."""
            if pfogm_model is None:
                return 0
            if hasattr(pfogm_model, "_get_active_batch_index"):
                try:
                    return pfogm_model._get_active_batch_index(epoch_value)
                except Exception:
                    pass
            if hasattr(pfogm_model, "batch_length") and hasattr(pfogm_model, "n_batches"):
                batch_length = pfogm_model.batch_length
                n_batches = pfogm_model.n_batches
                t0 = pfogm_model.t0
            elif hasattr(pfogm_model, "pfogm_batch_length") and hasattr(
                pfogm_model, "pfogm_n_batches"
            ):
                # Configured as an ArrayWUnits duration on the force model
                batch_length = ArrayWUnits.values_in(
                    pfogm_model.pfogm_batch_length, Units.get_units("sec")
                ).reshape(-1)[0]
                n_batches = pfogm_model.pfogm_n_batches
                t0 = pfogm_model.t0
            else:
                return 0
            # t0 arrives either as an EpochArray (as configured) or as raw
            # ephemeris seconds (as bound to a leg); .et is the raw value.
            t0_et = float(np.asarray(getattr(t0, "et", t0)).ravel()[0])
            k = int(np.floor((float(epoch_value) - t0_et) / float(batch_length)))
            n_batches = min(n_batches, full_size // 3)
            return max(0, min(k, n_batches - 1))

        def _compress_piecewise(mean_block, sigma_block, epochs_block):
            """(Ns, 3*n_batches) to (Ns, 3): the active batch at each epoch."""
            ns, full_size = mean_block.shape
            out_mean = np.zeros((ns, 3))
            out_sigma = np.zeros((ns, 3))
            for ii in range(ns):
                i0 = 3 * _active_batch_index(epochs_block[ii], full_size)
                out_mean[ii, :] = mean_block[ii, i0 : i0 + 3]
                out_sigma[ii, :] = sigma_block[ii, i0 : i0 + 3]
            return out_mean, out_sigma

        figures = []
        for key in hist.parameters():
            param = key[0]
            if param not in {"a_fogm", "beta_fogm", "a_pfogm", "beta_pfogm"}:
                continue
            mean_values_sampled = Plotting._values(hist[key])[rows]
            sigma_values_sampled = Plotting._values(hist.sigma(key))[rows]
            size = mean_values_sampled.shape[1]

            if param in {"a_fogm", "beta_fogm"}:
                plot_mean, plot_sigma, nrows = mean_values_sampled, sigma_values_sampled, size
            else:
                if size % 3 != 0:
                    raise ValueError(f"{param} should have size multiple of 3, got {size}.")
                plot_mean, plot_sigma = _compress_piecewise(
                    mean_values_sampled, sigma_values_sampled, t_raw_sampled
                )
                nrows = 3

            fig, axs = Plotting._new_axes(
                nrows, 1, figsize=(10, 3.5 * nrows),
                title=f"{title} - {Plotting._parameter_label(hist, key)}",
            )
            component_labels = ["x", "y", "z"] if nrows == 3 else [str(i) for i in range(nrows)]
            for j, ax in enumerate(axs[:, 0]):
                Plotting.draw_estimates(
                    ax, t_sampled, plot_mean[:, j], plot_sigma[:, j], n_sigma,
                    point_color=error_point_color, sigma_color=sigma_color,
                )
                ylabel = f"{param}[{component_labels[j]}]" if nrows == 3 else param
                Plotting._style_axes(ax, x_label, ylabel)
            fig.tight_layout()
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
                sigma_color="red", linestyle="-", marker=None,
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
        outlier_color="0.6",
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
                Colour of the edited points. Defaults to ``"0.6"`` (grey).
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
    def draw_residual_histogram(
        ax, residuals, bins: int = 40, color=None, edge_color=None, fit_color=None,
        stacked: bool = False, labels=None,
    ):
        """ Draw a horizontal density histogram of residuals, with a Gaussian
            fit.

            The Gaussian has the residuals' mean and standard deviation, and μ and σ
            are printed in a box. The histogram is horizontal so that it can share
            the y axis of a residual plot beside it. Non-finite residuals are
            dropped.

            Parameters
            ----------
            ax : matplotlib.axes.Axes
                The axes to draw on.
            residuals : array_like or list of array_like
                (N,) residuals, or a list of arrays, one per data arc (dataset).
            bins : int, optional
                Number of bins. Defaults to ``40``.
            color : color or list of colors, optional
                Bar colour, or one per array with ``stacked``. Defaults to ``None``.
            edge_color : color, optional
                Bar edge colour. Defaults to ``None``.
            fit_color : color, optional
                Colour of the Gaussian. Defaults to ``None``.
            stacked : bool, optional
                With a list of two or more arrays, one histogram per array, stacked
                on the same bins, each in its own colour. Otherwise the arrays are
                pooled. The Gaussian, μ and σ are always of the pooled residuals, so
                the stacked total has the height of the pooled histogram. Defaults
                to ``False``.
            labels : list of str, optional
                One label per array, with ``stacked``. Defaults to ``None``.

            Returns
            -------
            dict
                ``"bars"``: the bar container, or a list of them when stacked;
                ``"fit"``: the Gaussian's line, or ``None`` with fewer than two
                points or no spread; ``"mean"`` and ``"std"``: floats. With no
                finite residuals nothing is drawn, ``"bars"`` is ``None`` and the
                statistics are NaN.
        """
        # Deferred: scipy.stats is slow to import
        from scipy.stats import norm

        parts = residuals if isinstance(residuals, (list, tuple)) else [residuals]
        parts = [np.asarray(p, dtype=float).ravel() for p in parts]
        keep = [np.isfinite(p) for p in parts]
        parts = [p[k] for p, k in zip(parts, keep)]
        r = np.concatenate(parts) if parts else np.zeros(0)
        out = {"bars": None, "fit": None, "mean": float("nan"), "std": float("nan")}
        if r.size == 0:
            return out
        mu, std = float(np.mean(r)), float(np.std(r))
        out["mean"], out["std"] = mu, std
        style = dict(orientation="horizontal", alpha=0.6, edgecolor=edge_color, linewidth=0.5)
        if stacked and len(parts) > 1:
            # Shared edges, so the stack lines up, and weights that make the
            # total a density of the pooled residuals
            edges = np.histogram_bin_edges(r, bins=bins)
            width = np.diff(edges)[0] if edges.size > 1 else 1.0
            weights = [np.full(p.size, 1.0 / (r.size * width)) for p in parts]
            out["bars"] = ax.hist(
                parts, bins=edges, weights=weights, stacked=True, color=color,
                label=labels, **style,
            )[2]
        else:
            out["bars"] = ax.hist(r, bins=bins, density=True, color=color, **style)[2]
        if r.size > 1 and std > 0:
            y = np.linspace(r.min(), r.max(), 200)
            out["fit"] = ax.plot(norm.pdf(y, mu, std), y, color=fit_color, linestyle="--", linewidth=1.2)[0]
        ax.text(
            0.95, 0.95, f"$\\mu$ = {mu:.3g}\n$\\sigma$ = {std:.3g}", transform=ax.transAxes,
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray"),
        )
        return out

    @staticmethod
    def _as_floats(values):
        """Plain floats from a list, an array or an ArrayWUnits."""
        values = getattr(values, "values", values)
        return np.asarray(values, dtype=float).ravel()

    @staticmethod
    def _spec_datasets(spec):
        """
        The computed MeasurementDataSets of a spec, by name. A two-component
        stream is two scalar datasets, ``{name}_{label}``, as the filter sees it.
        """
        return spec.computed_datasets()

    @staticmethod
    def _dataset_units(dataset):
        """
        A dataset's units for a label: its ``units_label`` (e.g. ``"RU"``),
        else its ``units``, else ``None`` (also for ``dataset=None``).
        """
        return getattr(dataset, "units_label", None) or getattr(dataset, "units", None)

    @staticmethod
    def _residual_ylabel(name, units):
        """``name [units]``, or the name alone without units."""
        return f"{name} [{units}]" if units is not None else name

    @staticmethod
    def _pick_datasets(available, datasets, what):
        """The requested dataset names, in order; all of ``available`` by default."""
        if datasets is None:
            return list(available)
        names = [datasets] if isinstance(datasets, str) else list(datasets)
        missing = [n for n in names if n not in available]
        if missing:
            raise KeyError(f"No {what} for {missing}. Present: {list(available)}")
        return names

    @staticmethod
    def plot_prefit_residuals_spec(
        spec,
        datasets: str | list[str] | None = None,
        n_sigma: int = 3,
        show_edited: bool = True,
        by_type: bool = False,
        histogram: bool | str = False,
        t_ref: float | None = None,
        title: str = "Prefit Residuals",
        axs=None,
    ):
        """ Plot the prefit residuals of a computed
            :class:`~scarabaeus.MeasurementSpec`.

            One axes per dataset, or per measurement type with ``by_type``. These
            are the residuals against the trajectory the spec was computed on
            (``spec.compute(target=...)``), not the filter's reference. Edited
            points are drawn as grey crosses unless ``show_edited`` is False. The y
            labels carry each dataset's units (its ``units_label``, e.g. ``"RU"``,
            when it has one).

            Parameters
            ----------
            spec : :class:`~scarabaeus.MeasurementSpec`
                A spec after ``compute()``.
            datasets : str or list of str, optional
                Dataset name(s) to plot. A two-component stream is two datasets,
                ``{name}_{label}``. Defaults to ``None``, all of them.
            n_sigma : int, optional
                Number of sigma bands. Defaults to ``3``.
            show_edited : bool, optional
                Draw the edited points. Defaults to ``True``.
            by_type : bool, optional
                One axes per measurement type (e.g. every pass's range on one
                axes), each dataset in its own colour. Defaults to ``False``.
            histogram : bool or str, optional
                ``True`` draws a histogram of each axes' kept residuals beside
                it, sharing its y axis, with a Gaussian fit and μ/σ
                (:meth:`draw_residual_histogram`). ``"stacked"`` stacks one
                histogram per dataset (data arc), coloured as its points. Defaults
                to ``False``.
            t_ref : float, optional
                Reference epoch of the time axis, TDB seconds. Defaults to ``None``,
                the earliest plotted epoch. Pass the same value to layer plots.
            title : str, optional
                Figure title, used only on a new figure. Defaults to
                ``"Prefit Residuals"``.
            axs : array_like of matplotlib.axes.Axes, optional
                Axes to draw on, one row per dataset (or type): (rows, 1), or
                (rows, 2) with ``histogram``. Residuals drawn on axes that already
                hold some widen the y limits to cover both. Defaults to ``None``, a
                new figure.

            Returns
            -------
            matplotlib.figure.Figure
                The figure (that of ``axs`` when given).

            Raises
            ------
            KeyError
                If a requested dataset is not in the spec.
            ValueError
                If there is nothing to plot, or ``histogram`` is not ``False``,
                ``True`` or ``"stacked"``.
        """
        found = Plotting._spec_datasets(spec)
        names = Plotting._pick_datasets(found, datasets, "computed dataset")
        series = []
        for name in names:
            d = found[name]
            flagged = Plotting._as_floats(d.data["outlier_flag"]) != 0
            t, r, sig = (Plotting._as_floats(d.data[k]) for k in ("t2", "residuals", "sigma"))
            if not show_edited:
                t, r, sig, flagged = t[~flagged], r[~flagged], sig[~flagged], flagged[~flagged]
            series.append({
                "name": name, "t": t, "r": r, "sigma": sig, "outlier": flagged,
                "units": Plotting._dataset_units(d), "type": d.measurement_type,
            })
        rows = Plotting._residual_rows(series, by_type)
        return Plotting._plot_residual_rows(rows, n_sigma, t_ref, title, axs, histogram)

    @staticmethod
    def plot_postfit_residuals(
        solution_it: SolutionOD,
        datasets: str | list[str] | None = None,
        n_sigma: int = 3,
        use_smoothed: bool = True,
        spec=None,
        by_type: bool = False,
        histogram: bool | str = False,
        t_ref: float | None = None,
        title: str = None,
        axs=None,
    ):
        """ Plot the postfit residuals of a solution against the reception
            epoch ``t2``.

            One axes per dataset, or per measurement type with ``by_type``. Only
            the measurements the filter processed are present; edited points do
            not exist for the filter and are not drawn.

            Parameters
            ----------
            solution_it : :class:`~scarabaeus.SolutionOD`
                The solution.
            datasets : str or list of str, optional
                Dataset name(s) to plot. Defaults to ``None``, every dataset with
                postfits.
            n_sigma : int, optional
                Number of sigma bands. Defaults to ``3``.
            use_smoothed : bool, optional
                Use the smoothed postfits when the solution has them. Defaults to
                ``True``.
            spec : :class:`~scarabaeus.MeasurementSpec`, optional
                The spec the filter ran on, after ``compute()``, for each dataset's
                units and measurement type. Only needed for a solution that does
                not carry them itself (``dataset_types``, ``dataset_units``), such
                as one saved before they existed: without either the axes carry
                no units and ``by_type`` is refused. Defaults to ``None``.
            by_type : bool, optional
                One axes per measurement type and units, each dataset in its
                own colour, titled by the type's label ("Range", "OpNav sample").
                Defaults to ``False``.
            histogram : bool or str, optional
                ``True`` draws a histogram of each axes' residuals beside
                it, sharing its y axis, with a Gaussian fit and μ/σ
                (:meth:`draw_residual_histogram`). ``"stacked"`` stacks one
                histogram per dataset (data arc), coloured as its points. Defaults
                to ``False``.
            t_ref : float, optional
                Reference epoch of the time axis, TDB seconds. Defaults to ``None``,
                the earliest plotted epoch. Pass the same value to layer plots.
            title : str, optional
                Figure title, used only on a new figure. Defaults to ``None``:
                "Postfit Residuals", or "Postfit Residuals (Smoothed)".
            axs : array_like of matplotlib.axes.Axes, optional
                Axes to draw on, one row per dataset (or type): (rows, 1), or
                (rows, 2) with ``histogram``. Residuals drawn on axes that already
                hold some widen the y limits to cover both. Defaults to ``None``, a
                new figure.

            Returns
            -------
            matplotlib.figure.Figure
                The figure (that of ``axs`` when given).

            Raises
            ------
            ValueError
                If the solution has no postfit residuals or epochs, ``by_type`` is
                given and neither the solution nor ``spec`` says what the datasets
                measure, there is nothing to plot, or ``histogram``
                is not ``False``, ``True`` or ``"stacked"``.
            KeyError
                If a requested dataset has no postfit residuals.
        """
        smoothed = use_smoothed and solution_it.postfits_smoother is not None
        if smoothed:
            residuals, epochs = solution_it.postfits_smoother, solution_it.postfit_epochs_smooth
        else:
            residuals, epochs = solution_it.postfits, solution_it.postfit_epochs
        if residuals is None or epochs is None:
            raise ValueError(
                "The solution has no postfit residuals or epochs "
                "(OutputSettings.save_postfit_residuals)."
            )
        types = dict(getattr(solution_it, "dataset_types", None) or {})
        units = dict(getattr(solution_it, "dataset_units", None) or {})
        if spec is not None:
            for name, d in Plotting._spec_datasets(spec).items():
                types[name], units[name] = d.measurement_type, Plotting._dataset_units(d)
        if by_type and not types:
            raise ValueError(
                "by_type needs each dataset's measurement type, which this solution "
                "does not carry (it was saved before SolutionOD.dataset_types "
                "existed); pass spec=."
            )
        available = [n for n in residuals if len(residuals[n]) > 0]
        names = Plotting._pick_datasets(available, datasets, "postfit residuals")
        series = []
        for name in names:
            rows = np.asarray(residuals[name], dtype=float).reshape(-1, 2)
            series.append({
                "name": name, "t": np.asarray(epochs[name], dtype=float),
                "r": rows[:, 0], "sigma": rows[:, 1], "outlier": None,
                "units": units.get(name), "type": types.get(name),
            })
        if title is None:
            title = "Postfit Residuals (Smoothed)" if smoothed else "Postfit Residuals"
        rows = Plotting._residual_rows(series, by_type)
        return Plotting._plot_residual_rows(rows, n_sigma, t_ref, title, axs, histogram)

    @staticmethod
    def _measurement_kind(name, type_tag, units):
        """
        What a dataset measures, as the residual plots group and label it.

        Parameters
        ----------
        name : str
            Dataset name. Never read for its type; it only titles a dataset
            whose type is not known.
        type_tag : str or None
            ``MeasurementDataSet.measurement_type`` of the dataset.
        units : object or None
            Units of the dataset.

        Returns
        -------
        tuple of (str, str or None)
            ``(label, units)``: the label
            :meth:`~scarabaeus.MeasurementRegistry.describe` gives the type
            (``"Range"``, ``"OpNav sample"``), so a simulated and a real
            stream of one type share it, and the units as text. A dataset
            without a type is a kind of its own, labelled by its name.
        """
        from scarabaeus.measurements.MeasurementRegistry import MeasurementRegistry

        label = name if type_tag is None else MeasurementRegistry.describe(type_tag)
        return label, None if units is None else str(units)

    @staticmethod
    def _measurement_kinds(dataset_names, solution_it=None, spec=None):
        """
        The kind (:meth:`_measurement_kind`) of each dataset of a solution.

        Parameters
        ----------
        dataset_names : iterable of str
            Datasets to describe.
        solution_it : SolutionOD, optional
            Solution whose ``dataset_types`` and ``dataset_units`` say what
            each dataset measures. Defaults to ``None``.
        spec : MeasurementSpec, optional
            The spec the filter ran on, after ``compute()``. Its datasets take
            precedence, and it is what describes the datasets of a solution
            saved before those attributes existed. Defaults to ``None``.

        Returns
        -------
        dict
            ``{dataset name: (label, units)}``, in the order given.
        """
        types = dict(getattr(solution_it, "dataset_types", None) or {})
        units = dict(getattr(solution_it, "dataset_units", None) or {})
        if spec is not None:
            for name, dataset in Plotting._spec_datasets(spec).items():
                types[name] = dataset.measurement_type
                units[name] = Plotting._dataset_units(dataset)
        return {
            name: Plotting._measurement_kind(name, types.get(name), units.get(name))
            for name in dataset_names
        }

    @staticmethod
    def _residual_rows(series, by_type):
        """
        ``[(title, [series, ...]), ...]``: one row per series, or with
        ``by_type`` one per kind of measurement (:meth:`_measurement_kind`),
        in first-seen order and titled by its label.
        """
        if not by_type:
            return [(s["name"], [s]) for s in series]
        rows = {}
        for s in series:
            kind = Plotting._measurement_kind(s["name"], s["type"], s["units"])
            rows.setdefault(kind, []).append(s)
        return [(label, row) for (label, _), row in rows.items()]

    @staticmethod
    def _plot_residual_rows(rows, n_sigma, t_ref, title, axs, histogram):
        """
        Draw each row's series on one axes (and its histogram beside it), the
        RMS of each series' kept points in the legend, y scaled to the kept
        points and their bands.
        """
        if not rows:
            raise ValueError("No residuals to plot.")
        if histogram not in (False, True, "stacked", None):
            raise ValueError(f"histogram must be False, True or 'stacked', not {histogram!r}.")
        stacked = histogram == "stacked"
        palette = Plotting.color_palettes["scb_palette"]
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        if t_ref is None:
            t_ref = min(float(np.min(s["t"])) for _, ss in rows for s in ss if s["t"].size)
        n, ncols = len(rows), 2 if histogram else 1
        created = axs is None
        # A row with several datasets carries its legend underneath
        height = sum(3.2 if len(row) == 1 else 3.2 + 0.25 * ((len(row) + 3) // 3) for _, row in rows)
        if created and histogram:
            fig, axs = plt.subplots(
                n, 2, figsize=(14, height), squeeze=False, sharey="row",
                gridspec_kw={"width_ratios": [3, 1]},
            )
            if title:
                fig.suptitle(title, fontweight="bold")
        else:
            fig, axs = Plotting._new_axes(n, ncols, axs=axs, figsize=(12, height), title=title)
        for i, (row_title, row) in enumerate(rows):
            ax = axs[i, 0]
            kept_r, kept_bound, arc_colors = [], [], []
            for j, s in enumerate(row):
                r, sig, outlier = s["r"], s["sigma"], s["outlier"]
                kept = np.ones(r.size, dtype=bool) if outlier is None else ~np.asarray(outlier, dtype=bool)
                rms = float(np.sqrt(np.mean(r[kept] ** 2))) if np.any(kept) else float("nan")
                arc_colors.append(palette[0] if len(row) == 1 else cycle[j % len(cycle)])
                out = Plotting.draw_residuals(
                    ax, (s["t"] - t_ref) / 86400.0, r, sig, n_sigma=n_sigma, outlier=outlier,
                    point_color=arc_colors[-1],
                    sigma_color=palette[2], label=f"{s['name']} (RMS {rms:.3g})",
                    band_labels=j == 0,
                )
                if j > 0 and out["outliers"] is not None:
                    out["outliers"].set_label(None)
                s["_out"], s["_kept"] = out, kept
                kept_r.append(r[kept])
                kept_bound.append(np.abs(r[kept]))
                if sig is not None:
                    kept_bound.append(n_sigma * np.abs(sig[kept]))
            arcs = kept_r
            kept_r = np.concatenate(kept_r) if kept_r else np.zeros(0)
            # Scale to the kept points and their bands; an edited point can be
            # orders of magnitude off and would flatten everything else
            if kept_r.size:
                half = 1.1 * float(np.nanmax(np.concatenate(kept_bound))) or 1.0
                lo, hi = min(-half, float(kept_r.min())), max(half, float(kept_r.max()))
                prev = getattr(ax, "_scb_residual_ylim", None)
                if prev is not None:
                    lo, hi = min(lo, prev[0]), max(hi, prev[1])
                ax._scb_residual_ylim = (lo, hi)
                ax.set_ylim(lo, hi)
                off = sum(
                    int(np.sum((s["r"][~s["_kept"]] < lo) | (s["r"][~s["_kept"]] > hi)))
                    for s in row
                )
                first = next((s["_out"]["outliers"] for s in row if s["_out"]["outliers"] is not None), None)
                if first is not None:
                    first.set_label(f"Edited ({off} off scale)" if off else "Edited")
            units = row[0]["units"]
            Plotting._style_axes(
                ax, xlabel="Time - $t_0$ [days]",
                ylabel=Plotting._residual_ylabel("Residual", units), legend=len(row) == 1,
            )
            if len(row) > 1:
                ax.legend(
                    loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3,
                    fontsize="small", frameon=False,
                )
            ax.set_title(row_title, fontsize="medium")
            if histogram:
                hax = axs[i, 1]
                if stacked:
                    Plotting.draw_residual_histogram(
                        hax, arcs, color=arc_colors, edge_color=palette[3], fit_color=palette[3],
                        stacked=True, labels=[s["name"] for s in row],
                    )
                else:
                    Plotting.draw_residual_histogram(
                        hax, kept_r, color=palette[2], edge_color=palette[3], fit_color=palette[1],
                    )
                hax.set_ylim(ax.get_ylim())
                hax.set_xlabel("Density")
                hax.grid(True)
        if created:
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / height))
        return fig

    @staticmethod
    def plot_postfits_scatter(
        solution_it: SolutionOD,
        epochs: EpochArray,
        dataset_names,
        n_sigma=3,
        scale: str = "linxy",
        x_offset_flag: bool = False,
        use_smoothed: bool = True,
        spec=None,
    ):
        """
        Plots the postfit residuals in a scatter plot for various measurements (e.g., range, range rate, OpNav u, OpNav v) grouped by
        measurement type and units, never by dataset name. It handles residuals from any ground station (e.g., GS1, GS2) and groups them by measurement type.

        :param solution_it: The SolutionOD object.
        :type solution_it: SolutionOD

        :param epochs: Array of epochs.
        :type epochs: EpochArray

        :param dataset_names: List of dataset names.
        :type dataset_names: list

        :param n_sigma: Number of standard deviations for the sigma lines.
        :type n_sigma: float

        :param scale: Scale type for plots.
        :type scale: str, optional

        :param x_offset_flag: If True, apply x-axis offset.
        :type x_offset_flag: bool, optional

        :param use_smoothed: If True and smoothed solution is available, uses smoothed postfits.
        :type use_smoothed: bool

        :param spec: The spec the filter ran on, after ``compute()``. Only needed for a
            solution that does not carry ``dataset_types`` itself; a dataset neither
            describes is plotted on its own, under its name.
        :type spec: MeasurementSpec, optional

        :returns: Tuple of (cleaned_dict, list of figures).
        :rtype: tuple(dict, list of matplotlib.figure.Figure)
        """

        # Setting custom color for data point and sigma fill
        colors = Plotting.color_palettes["scb_palette"]
        scatter_point_color = colors[0]
        sigma_color = colors[2]

        # Select postfit source (smoothed if available and requested, otherwise filtered)
        if use_smoothed and solution_it.postfits_smoother is not None:
            postfits_source = solution_it.postfits_smoother
        else:
            postfits_source = solution_it.postfits

        # Initialize
        t = epochs.times.values
        n = len(t)

        # Residuals and sigmas of each kind of measurement, in first-seen order
        kinds = Plotting._measurement_kinds(dataset_names, solution_it, spec)
        residuals_dict = {kind: [] for kind in kinds.values()}
        sigmas_dict = {kind: [] for kind in kinds.values()}

        # Group the datasets by what they measure (type and units), whatever they are called
        for dataset in dataset_names:
            measurement_type = kinds[dataset]

            # Retrieve residuals and sigmas for the current dataset
            residuals = [postfits_source[dataset][k][0] for k in range(n)]
            sigmas = [postfits_source[dataset][k][1] for k in range(n)]

            # Append to the appropriate measurement type
            residuals_dict[measurement_type].append((dataset, residuals))
            sigmas_dict[measurement_type].append(sigmas)

        # Determine which measurement types are available
        available_measurements = [
            m for m in residuals_dict if len(residuals_dict[m]) > 0
        ]

        figs = []
        removed_indices_dict = {}

        # Plot residuals for each available measurement type
        for measurement_type in available_measurements:
            fig, ax = plt.subplots(figsize=(15, 8))
            # Apply scaling
            ax = Plotting.apply_scale_to_axes(ax, scale)

            # Make a copy of t for plotting (to avoid modifying original)
            t_plot = t.copy()
            # Apply x_axis offset
            if x_offset_flag:
                t_plot = Plotting.plot_with_x_offset(t_plot, x_offset_flag)

            # Levels for sigma bounds
            sigma_levels = [i for i in range(1, n_sigma + 1)]
            # Sigma - alpha mapping
            alpha_values = {1: 0.6, 2: 0.45, 3: 0.3}

            # Plot each dataset within the current measurement type (for all ground stations)
            for j, (label, residuals) in enumerate(residuals_dict[measurement_type]):
                # Get sigma values for the current dataset
                sigmas = sigmas_dict[measurement_type][j]
                # Fill-between for multiple sigma bounds with varying transparency
                for level in sigma_levels:
                    ax.fill_between(
                        t_plot,
                        -level * np.array(sigmas),
                        level * np.array(sigmas),
                        color=sigma_color,
                        alpha=alpha_values[level],
                        label=f"{level}σ" if j == 0 else "",
                    )
                # Every dataset of this type
                ax.scatter(
                    t_plot,
                    residuals,
                    marker=".",
                    label=label,
                    color=scatter_point_color if j == 0 else colors[(2 * j + 1) % len(colors)],
                )

            # Set appropriate y-label and title based on the measurement type
            label, units = measurement_type
            title_suffix = (
                " (Smoothed)"
                if use_smoothed and solution_it.postfits_smoother is not None
                else ""
            )
            ax.set_ylabel(Plotting._residual_ylabel(f"{label} residual", units))
            ax.set_title(f"{label} Residuals{title_suffix}", fontweight="bold")

            ax.set_xlim(
                min(t_plot), max(t_plot)
            )  # Ensure x-axis starts at first data point
            ax.set_xlabel(f"Time [{epochs.times.units}]")
            ax.grid(True, which="minor", linestyle="--")
            ax.legend(loc="upper left")

            plt.tight_layout()

            figs.append(fig)

        cleaned_dict = {
            key: [int(x) for x in value] for key, value in removed_indices_dict.items()
        }
        return cleaned_dict, figs

    @staticmethod
    def plot_postfits_histogram(
        solution_it: SolutionOD,
        epochs: EpochArray,
        dataset_names,
        n_sigma: int = 3,
        log_scale: bool = True,
        x_offset_flag: bool = False,
        use_smoothed: bool = True,
        spec=None,
    ):
        """
        Plots the postfit residuals in a histogram for various measurements (e.g., range, range rate, OpNav u, OpNav v) grouped by
        measurement type and units, never by dataset name. It handles residuals from any ground station (e.g., GS1, GS2) and groups them by measurement type.

        .. deprecated::
            Use :meth:`plot_postfit_residuals` (``by_type=True``, ``histogram=True``),
            which works for any dataset name and reads units from the spec.
            This function groups the datasets by measurement type, as that one does.

        :param solution_it: The SolutionOD object.
        :type solution_it: SolutionOD

        :param epochs: Array of epochs.
        :type epochs: EpochArray

        :param dataset_names: List of dataset names.
        :type dataset_names: list

        :param n_sigma: Number of standard deviations for the sigma lines.
        :type n_sigma: int


        :param log_scale: If True, use absolute values for residuals.
        :type log_scale: bool, optional

        :param x_offset_flag: If True, apply x-axis offset.
        :type x_offset_flag: bool, optional

        :param use_smoothed: If True and smoothed solution is available, uses smoothed postfits.
        :type use_smoothed: bool

        :param spec: The spec the filter ran on, after ``compute()``. Only needed for a
            solution that does not carry ``dataset_types`` itself; a dataset neither
            describes is plotted on its own, under its name.
        :type spec: MeasurementSpec, optional

        :returns: Tuple of (cleaned_dict, list of figures).
        :rtype: tuple(dict, list of matplotlib.figure.Figure)
        """
        warnings.warn(
            "Plotting.plot_postfits_histogram is deprecated; use Plotting.plot_postfit_residuals "
            "(by_type=True, histogram=True).",
            DeprecationWarning, stacklevel=2,
        )

        # Setting custom color for data point and sigma fill
        colors = Plotting.color_palettes["scb_palette"]
        histogram_color = colors[0]
        sigma_color = colors[2]

        # Select postfit source (smoothed if available and requested, otherwise filtered)
        if use_smoothed and solution_it.postfits_smoother is not None:
            postfits_source = solution_it.postfits_smoother
        else:
            postfits_source = solution_it.postfits

        # Initialize
        t = epochs.times.values
        n = len(t)

        # Residuals and sigmas of each kind of measurement, in first-seen order
        kinds = Plotting._measurement_kinds(dataset_names, solution_it, spec)
        residuals_dict = {kind: [] for kind in kinds.values()}
        sigmas_dict = {kind: [] for kind in kinds.values()}

        # Group the datasets by what they measure (type and units), whatever they are called
        for dataset in dataset_names:
            measurement_type = kinds[dataset]

            # Retrieve residuals and sigmas for the current dataset
            residuals = [postfits_source[dataset][k][0] for k in range(n)]
            sigmas = [postfits_source[dataset][k][1] for k in range(n)]

            # Append to the appropriate measurement type
            residuals_dict[measurement_type].append((dataset, residuals))
            sigmas_dict[measurement_type].append(sigmas)

        # Determine which measurement types are available
        available_measurements = [
            m for m in residuals_dict if len(residuals_dict[m]) > 0
        ]

        figs = []
        removed_indices_dict = {}

        # Plot residuals for each available measurement type
        for measurement_type in available_measurements:
            # Plot each dataset within the current measurement type (for all ground stations)
            for j, (label, residuals) in enumerate(residuals_dict[measurement_type]):

                fig, ax = plt.subplots(figsize=(15, 8))

                # If log scale, take absolute values
                if log_scale:
                    residuals = np.abs(residuals)
                data = np.array(residuals)

                ax.set_ylabel("Frequency")

                # Set appropriate x-label and title based on the measurement type
                title_suffix = (
                    " (Smoothed)"
                    if use_smoothed and solution_it.postfits_smoother is not None
                    else ""
                )

                kind, units = measurement_type
                ax.set_xlabel(Plotting._residual_ylabel(f"{kind} residual", units))
                ax.set_title(f"{kind} Residuals{title_suffix}", fontweight="bold")

                ax.grid(True, which="minor", linestyle="--")
                ax.minorticks_on()
                ax.set_axisbelow(True)
                ax.legend(loc="upper left")
                plt.tight_layout()

                ax.hist(
                    data,
                    bins=20,
                    color=histogram_color,
                    label=label,
                    edgecolor="black",
                )

                figs.append(fig)
                plt.show()

        cleaned_dict = {
            key: [int(x) for x in value] for key, value in removed_indices_dict.items()
        }
        return cleaned_dict, figs

    @staticmethod
    def plot_postfits_asynchronous(
        solution_it: SolutionOD,
        dataset_names,
        n_sigma,
        title="Postfit Residuals Asynchronous",
        time_vectors=None,
        scale: str = "linxy",
        x_offset_flag: bool = False,
        use_smoothed: bool = True,
        spec=None,
    ):
        """
        Plots the postfit residuals for various measurements (e.g., range, range rate, OpNav u, OpNav v) grouped by
        measurement type and units, never by dataset name. It handles residuals from any ground station (e.g., GS1, GS2) and groups them by measurement type.
        Datasets can have different lengths, and the x-axis will represent either the time vector or the number of measurements
        if no time vector is provided.

        .. deprecated::
            Use :meth:`plot_postfit_residuals` (``by_type=True``, ``histogram=True``),
            which works for any dataset name and reads units from the spec.
            This function groups the datasets by measurement type, as that one does.

        :param solution_it: The SolutionOD object.
        :type solution_it: SolutionOD

        :param dataset_names: List of dataset names.
        :type dataset_names: list

        :param n_sigma: Number of standard deviations for the sigma lines.
        :type n_sigma: float

        :param title: Title of the plot.
        :type title: str

        :param time_vectors: List of time vectors for each measurement type, in the order the types first appear in ``dataset_names``. If only one time vector is provided, it will be used for all measurement types.
                            If not provided, the x-axis will represent the number of measurements.
        :type time_vectors: list, optional

        :param scale: Scale type for plots.
        :type scale: str, optional

        :param x_offset_flag: If True, apply x-axis offset.
        :type x_offset_flag: bool, optional

        :param use_smoothed: If True and smoothed solution is available, uses smoothed postfits.
        :type use_smoothed: bool

        :param spec: The spec the filter ran on, after ``compute()``. Only needed for a
            solution that does not carry ``dataset_types`` itself; a dataset neither
            describes is plotted on its own, under its name.
        :type spec: MeasurementSpec, optional
        """
        warnings.warn(
            "Plotting.plot_postfits_asynchronous is deprecated; use Plotting.plot_postfit_residuals "
            "(by_type=True, histogram=True).",
            DeprecationWarning, stacklevel=2,
        )
        # Predefined list of colors, one per plot
        colors = Plotting.color_palettes["matplot_default_palette"]
        error_color = colors[0]

        # Select postfit source (smoothed if available and requested, otherwise filtered)
        if use_smoothed and solution_it.postfits_smoother is not None:
            postfits_source = solution_it.postfits_smoother
            title_suffix = " (Smoothed)"
        else:
            postfits_source = solution_it.postfits
            title_suffix = ""

        # Residuals and sigmas of each kind of measurement, in first-seen order
        kinds = Plotting._measurement_kinds(dataset_names, solution_it, spec)
        residuals_dict = {kind: [] for kind in kinds.values()}
        sigmas_dict = {kind: [] for kind in kinds.values()}

        # Group the datasets by what they measure (type and units), whatever they are called
        for dataset in dataset_names:
            measurement_type = kinds[dataset]

            # Retrieve residuals and sigmas for the current dataset
            residuals = [
                postfits_source[dataset][k][0]
                for k in range(len(postfits_source[dataset]))
            ]
            sigmas = [
                postfits_source[dataset][k][1]
                for k in range(len(postfits_source[dataset]))
            ]

            # Append to the appropriate measurement type
            residuals_dict[measurement_type].append((dataset, residuals))
            sigmas_dict[measurement_type].append(sigmas)

        # Determine which measurement types are available
        available_measurements = [
            m for m in residuals_dict if len(residuals_dict[m]) > 0
        ]

        # Check if only one time vector is provided
        single_time_vector = isinstance(time_vectors, list) and len(time_vectors) == 1

        # Create subplots dynamically based on available measurements
        num_plots = len(available_measurements)
        fig, axs = plt.subplots(num_plots, 1, figsize=(8, 2 * num_plots), sharex=False)

        # Iterate over each subplot and enable minor ticks
        if num_plots == 1:
            axs = [axs]  # Ensure axs is always a list for consistent iteration

        for ax in axs:
            # Set minor locators explicitly for both axes
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            # Enable minor ticks
            ax.minorticks_on()

        plt.subplots_adjust(wspace=0.5, hspace=0.3)
        fig.suptitle(f"{title}{title_suffix}", fontweight="bold")

        # Apply scaling
        for ax in axs:
            Plotting.apply_scale_to_axes(ax, scale)

        # Note: x_offset_flag logic moved to plotting section where x_values are defined

        # Plot residuals for each available measurement type
        for i, measurement_type in enumerate(available_measurements):
            ax = axs[i]
            color = colors[
                i % len(colors)
            ]  # Assign a unique color for each measurement type plot

            # Retrieve time vector for this measurement type
            if single_time_vector:
                x_values = time_vectors[0]
            elif time_vectors and len(time_vectors) > i:
                x_values = time_vectors[i]
            else:
                x_values = None  # Will use measurement number as x-axis if no time vector is available

            # Apply x_axis offset if time vector is available
            if x_values is not None and x_offset_flag:
                x_values = Plotting.plot_with_x_offset(x_values, x_offset_flag)

            # Plot each dataset within the current measurement type (for all ground stations)
            for j, (label, residuals) in enumerate(residuals_dict[measurement_type]):
                # Use time vector or default to the number of measurements
                if x_values is not None:
                    ax.scatter(
                        x_values[: len(residuals)],
                        residuals,
                        marker=".",
                        label=label,
                        color=color,
                    )
                    sigmas = sigmas_dict[measurement_type][j]
                    ax.plot(
                        x_values[: len(sigmas)],
                        n_sigma * np.array(sigmas),
                        "r--",
                        label=str(n_sigma) + "σ" if j == 0 else "",
                    )
                    ax.plot(x_values[: len(sigmas)], -n_sigma * np.array(sigmas), "r--")
                else:
                    x_vals_default = np.arange(len(residuals))
                    ax.scatter(
                        x_vals_default, residuals, marker=".", label=label, color=color
                    )
                    sigmas = sigmas_dict[measurement_type][j]
                    ax.plot(
                        x_vals_default,
                        n_sigma * np.array(sigmas),
                        "r--",
                        label=str(n_sigma) + "σ" if j == 0 else "",
                    )
                    ax.plot(x_vals_default, -n_sigma * np.array(sigmas), "r--")

            # Set appropriate y-label and title based on the measurement type
            kind, units = measurement_type
            ax.set_ylabel(Plotting._residual_ylabel(f"{kind} residual", units))
            ax.set_title(f"{kind} Residuals")

            ax.grid()
            ax.legend(loc="upper left")

        # Set the x-label only on the bottom plot
        if time_vectors:
            axs[-1].set_xlabel("Time [TDB]")
        else:
            axs[-1].set_xlabel("Measurement Number [-]")

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_postfits_asynchronous_with_hist(
        solution_it,
        dataset_names,
        n_sigma=3,
        title="",
        time_vectors=None,
        scale="linxy",
        x_offset_flag=False,
        plot_sigmas=False,
        iter_num=None,
        use_smoothed=True,
        spec=None,
    ):
        """
        Plots postfit residuals with histograms for various measurement types.

        .. deprecated::
            Use :meth:`plot_postfit_residuals` (``by_type=True``, ``histogram=True``),
            which works for any dataset name and reads units from the spec.
            This function groups the datasets by measurement type, as that one does.

        :param solution_it: The SolutionOD object.
        :type solution_it: SolutionOD

        :param dataset_names: List of dataset names.
        :type dataset_names: list

        :param n_sigma: Number of standard deviations for the sigma lines.
        :type n_sigma: int

        :param title: Title of the plot.
        :type title: str

        :param time_vectors: List of time vectors for each measurement type, in the order the types first appear in ``dataset_names``.
        :type time_vectors: list, optional

        :param scale: Scale type for plots.
        :type scale: str

        :param x_offset_flag: If True, apply x-axis offset.
        :type x_offset_flag: bool

        :param plot_sigmas: If True, plot sigma bounds.
        :type plot_sigmas: bool

        :param iter_num: Iteration number for file naming.
        :type iter_num: int, optional

        :param use_smoothed: If True and smoothed solution is available, uses smoothed postfits.
        :type use_smoothed: bool

        :param spec: The spec the filter ran on, after ``compute()``. Only needed for a
            solution that does not carry ``dataset_types`` itself; a dataset neither
            describes is plotted on its own, under its name.
        :type spec: MeasurementSpec, optional
        """
        warnings.warn(
            "Plotting.plot_postfits_asynchronous_with_hist is deprecated; use Plotting.plot_postfit_residuals "
            "(by_type=True, histogram=True).",
            DeprecationWarning, stacklevel=2,
        )
        # Deferred: scipy.stats is slow to import, and only two plots use it
        from scipy.stats import norm

        # Use SCB palette
        colors = Plotting.color_palettes[
            "scb_palette"
        ]  # ['#4067BE', '#15788c', '#E4B542', '#000000']

        # Select postfit source (smoothed if available and requested, otherwise filtered)
        if use_smoothed and solution_it.postfits_smoother is not None:
            postfits_source = solution_it.postfits_smoother
            title_suffix = " (Smoothed)"
        else:
            postfits_source = solution_it.postfits
            title_suffix = ""

        # Residuals and sigmas of each kind of measurement, in first-seen order
        kinds = Plotting._measurement_kinds(dataset_names, solution_it, spec)
        residuals_dict = {kind: [] for kind in kinds.values()}
        sigmas_dict = {kind: [] for kind in kinds.values()}

        # Group the datasets by what they measure (type and units), whatever they are called
        for dataset in dataset_names:
            measurement_type = kinds[dataset]

            residuals = [
                postfits_source[dataset][k][0]
                for k in range(len(postfits_source[dataset]))
            ]
            sigmas = [
                postfits_source[dataset][k][1]
                for k in range(len(postfits_source[dataset]))
            ]
            residuals_dict[measurement_type].append((dataset, residuals))
            sigmas_dict[measurement_type].append(sigmas)

        # Filter available measurement types
        available_measurements = [
            m for m in residuals_dict if len(residuals_dict[m]) > 0
        ]
        single_time_vector = isinstance(time_vectors, list) and len(time_vectors) == 1
        num_plots = len(available_measurements)

        # Set up figure and grid
        fig = plt.figure(figsize=(12, 2.5 * num_plots))
        outer_grid = gridspec.GridSpec(
            num_plots, 2, width_ratios=[3, 1], wspace=0.35, hspace=0.4
        )

        for i, measurement_type in enumerate(available_measurements):
            ax_scatter = plt.Subplot(fig, outer_grid[i, 0])
            ax_hist = plt.Subplot(fig, outer_grid[i, 1], sharey=ax_scatter)
            fig.add_subplot(ax_scatter)
            fig.add_subplot(ax_hist)

            # Plot scatter for each dataset
            for j, (label, residuals) in enumerate(residuals_dict[measurement_type]):
                x_values = (
                    time_vectors[0]
                    if single_time_vector
                    else (
                        time_vectors[i]
                        if time_vectors and len(time_vectors) > i
                        else np.arange(len(residuals))
                    )
                )
                x_values = Plotting.plot_with_x_offset(
                    x_values, x_offset_flag
                )  # Apply x-offset if flagged
                ax_scatter.scatter(
                    x_values[: len(residuals)],
                    residuals,
                    marker=".",
                    label=label,
                    color=colors[0],
                    s=40,
                    alpha=0.7,
                )

                if plot_sigmas:
                    sigmas = sigmas_dict[measurement_type][j]
                    ax_scatter.plot(
                        x_values[: len(sigmas)],
                        n_sigma * np.array(sigmas),
                        linestyle="--",
                        color=colors[-1],
                        label=f"+{n_sigma}σ" if j == 0 else "",
                    )
                    ax_scatter.plot(
                        x_values[: len(sigmas)],
                        -n_sigma * np.array(sigmas),
                        linestyle="--",
                        color=colors[-1],
                    )

            # Apply scaling and styling
            ax_scatter = Plotting.apply_scale_to_axes(ax_scatter, scale)
            ax_scatter.grid(True)
            ax_scatter.legend(loc="upper left", fontsize=10)
            ax_scatter.set_ylabel(
                Plotting._residual_ylabel(f"{measurement_type[0]} residual", measurement_type[1]), fontsize=plt.rcParams["axes.labelsize"]
            )

            # Histogram
            all_resids = np.concatenate(
                [r for _, r in residuals_dict[measurement_type]]
            )
            mu, std = np.mean(all_resids), np.std(all_resids)
            ax_hist.hist(
                all_resids,
                bins=40,
                orientation="horizontal",
                color=colors[2],
                alpha=0.6,
                density=True,
                edgecolor=colors[3],
                linewidth=0.5,
            )
            x_vals = np.linspace(min(all_resids), max(all_resids), 200)
            ax_hist.plot(
                norm.pdf(x_vals, mu, std),
                x_vals,
                color=colors[1],
                linestyle="--",
                linewidth=1.2,
            )
            ax_hist.text(
                0.95,
                0.95,
                f"$\\mu$ = {mu:.3f}\n$\\sigma$ = {std:.3f}",
                transform=ax_hist.transAxes,
                verticalalignment="top",
                horizontalalignment="right",
                fontsize=10,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray"),
            )
            ax_hist.grid(True)

            # Set y-limits for sigma plots
            if plot_sigmas:
                max_sigma = max([np.max(sig) for sig in sigmas_dict[measurement_type]])
                ylim = 3 * n_sigma * max_sigma
                ax_scatter.set_ylim(-ylim, ylim)

            # Set x-label for the last plot
            if i == num_plots - 1:
                ax_scatter.set_xlabel(
                    "Time [TDB]" if time_vectors else "Measurement Number [-]",
                    fontsize=plt.rcParams["axes.labelsize"],
                )

        if title:
            fig.suptitle(
                f"{title}{title_suffix}",
                fontsize=plt.rcParams["axes.titlesize"],
                fontweight=plt.rcParams["axes.titleweight"],
            )

        # Save to HTML (commented out, but ready to use)
        # import mpld3
        # html_str = mpld3.fig_to_html(fig)
        # if iter_num == None:
        #    with open("postfits.html", "w") as f:
        #        f.write(html_str)
        #        fig.savefig("postfits.pdf", bbox_inches="tight")
        # else:
        #    with open(f"postfits_it{iter_num}.html", "w") as f:
        #        f.write(html_str)
        #        fig.savefig(f"postfits_it{iter_num}.pdf", bbox_inches="tight")

        return fig

    @staticmethod
    def plot_covariance_est(
        solution_it,
        n_sigma,
        title: str = "Covariance History",
        scale: str = "linxy",
        x_offset_flag: bool = False,
        use_smoothed: bool = True,
    ):
        """
        Plots the covariance history.

        :param solution_it: The SolutionOD object.
        :type solution_it: SolutionOD

        :param n_sigma: The number of standard deviations to plot.
        :type n_sigma: int

        :param title: Title of the plot.
        :type title: str

        :param scale: Scale type for plots.
        :type scale: str, optional

        :param x_offset_flag: If True, apply x-axis offset.
        :type x_offset_flag: bool, optional

        :param use_smoothed: If True and smoothed solution is available, uses smoothed covariance.
        :type use_smoothed: bool

        :returns: Matplotlib figure object.
        :rtype: matplotlib.figure.Figure
        """
        prop_cycle = plt.rcParams["axes.prop_cycle"]
        colors = prop_cycle.by_key()["color"]
        error_color = colors[0]

        # Select covariance source (smoothed if available and requested, otherwise filtered)
        if use_smoothed and solution_it.covariance_smooth is not None:
            covariance_source = solution_it.covariance_smooth
            title_suffix = " (Smoothed)"
        else:
            covariance_source = solution_it.covariance_est
            title_suffix = ""

        # Initialize
        n = len(covariance_source)
        sigmas = np.zeros(shape=(n, solution_it.filter.n))

        # Retrieve sigmas (covariances already stored as matrices)
        for k in range(n):
            marginal_variances = np.diag(covariance_source[k])
            sigmas[k] = np.sqrt(marginal_variances)

        # Plot the covariance history
        t = [x[0] for x in solution_it.filter.measurement_data]
        fig, axs = plt.subplots(
            2,
            3,
            figsize=(8, 8),
            sharex=False,
        )

        # Iterate over each subplot and enable minor ticks
        for ax in axs.flat:
            # Set minor locators explicitly for both axes
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())

            # Enable minor ticks
            ax.minorticks_on()

        plt.subplots_adjust(wspace=0.5, hspace=0.2)
        # Add title
        fig.suptitle(f"{title}{title_suffix}", fontweight="bold")

        # Apply scaling
        for row in axs:
            for ax in row:
                ax = Plotting.apply_scale_to_axes(ax, scale)

        # Apply x_axis offset
        if x_offset_flag:
            t = Plotting.plot_with_x_offset(t, x_offset_flag)

        # Position x
        axs[0, 0].semilogy(t, n_sigma * sigmas[:, 0], "r--", label=f"{n_sigma}σ-bound")
        axs[0, 0].fill_between(
            t, -n_sigma * sigmas[:, 0], n_sigma * sigmas[:, 0], alpha=0.25, color="red"
        )
        axs[0, 0].set(xlabel="Time [TBD]", ylabel=r"$\varepsilon_x$ [km]")
        axs[0, 0].grid(True, which="minor", linestyle="--")
        axs[0, 0].legend(loc="upper left")

        # Position y
        axs[0, 1].semilogy(t, n_sigma * sigmas[:, 1], "r--", label=f"{n_sigma}σ-bound")
        axs[0, 1].fill_between(
            t, -n_sigma * sigmas[:, 1], n_sigma * sigmas[:, 1], alpha=0.25, color="red"
        )
        axs[0, 1].set(xlabel="Time [TBD]", ylabel=r"$\varepsilon_y$ [km]")
        axs[0, 1].grid(True, which="minor", linestyle="--")
        axs[0, 1].legend(loc="upper left")

        # Position z
        axs[0, 2].semilogy(t, n_sigma * sigmas[:, 2], "r--", label=f"{n_sigma}σ-bound")
        axs[0, 2].fill_between(
            t, -n_sigma * sigmas[:, 2], n_sigma * sigmas[:, 2], alpha=0.25, color="red"
        )
        axs[0, 2].set(xlabel="Time [TBD]", ylabel=r"$\varepsilon_z$ [km]")
        axs[0, 2].grid(True, which="minor", linestyle="--")
        axs[0, 2].legend(loc="upper left")

        # Velocity x
        axs[1, 0].semilogy(t, n_sigma * sigmas[:, 3], "r--", label=f"{n_sigma}σ-bound")
        axs[1, 0].fill_between(
            t, -n_sigma * sigmas[:, 3], n_sigma * sigmas[:, 3], alpha=0.25, color="red"
        )
        axs[1, 0].set(xlabel="Time [TBD]", ylabel=r"$\varepsilon_{\dot{x}}$ [km/s]")
        axs[1, 0].yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1e"))
        axs[1, 0].grid(True, which="minor", linestyle="--")
        axs[1, 0].legend(loc="upper left")

        # Velocity y
        axs[1, 1].semilogy(t, n_sigma * sigmas[:, 4], "r--", label=f"{n_sigma}σ-bound")
        axs[1, 1].fill_between(
            t, -n_sigma * sigmas[:, 4], n_sigma * sigmas[:, 4], alpha=0.25, color="red"
        )
        axs[1, 1].set(xlabel="Time [TBD]", ylabel=r"$\varepsilon_{\dot{y}}$ [km/s]")
        axs[1, 1].yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1e"))
        axs[1, 1].grid(True, which="minor", linestyle="--")
        axs[1, 1].legend(loc="upper left")

        # Velocity z
        axs[1, 2].semilogy(t, n_sigma * sigmas[:, 5], "r--", label=f"{n_sigma}σ-bound")
        axs[1, 2].fill_between(
            t, -n_sigma * sigmas[:, 5], n_sigma * sigmas[:, 5], alpha=0.25, color="red"
        )
        axs[1, 2].set(xlabel="Time [TBD]", ylabel=r"$\varepsilon_{\dot{z}}$ [km/s]")
        axs[1, 2].yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1e"))
        axs[1, 2].grid(True, which="minor", linestyle="--")
        axs[1, 2].legend(loc="upper left")

        return fig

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

    @staticmethod
    def plot_covariance_corner(
        source,
        epoch,
        keys=None,
        n_sigma=(1, 2, 3),
        centered: bool = True,
        use_smoothed: bool = True,
        truths=None,
        tol: float = 1.0,
        title: str = None,
        fig=None,
    ):
        """ Corner plot of the covariance at one epoch, with no sampling.

            Every pair of scalar elements gets the ``n_sigma`` ellipses of
            their 2-D marginal, every element its 1-D Gaussian marginal, and
            the upper triangle the correlation coefficient of the pair. The
            ``n``-sigma ellipse encloses :math:`1 - e^{-n^2/2}` of the 2-D
            marginal, the level :meth:`plot_corner` draws its contours at, so
            the two plots can be compared.

            Parameters
            ----------
            source : :class:`~scarabaeus.SolutionOD` or :class:`~scarabaeus.EstimateHistory`
                The covariance history. A solution gives its
                :meth:`~scarabaeus.SolutionOD.estimate_history`.
            epoch : :class:`~scarabaeus.EpochArray` or float
                The epoch (TDB seconds past J2000), matched to the nearest
                estimate row within ``tol``; at a sequence node, the later row.
            keys : sequence, optional
                Components to plot, each a name or ``(name, owner)``. Defaults
                to ``None``, every component the row carries.
            n_sigma : sequence of float, optional
                Ellipse levels, in standard deviations. Defaults to
                ``(1, 2, 3)``.
            centered : bool, optional
                Plot the deviation from the estimate, centred on zero, rather
                than the estimate itself. Defaults to ``True``, which keeps the
                axes readable for positions of 1e8 km.
            use_smoothed : bool, optional
                For a solution, use the smoothed estimate and covariance when
                available. Defaults to ``True``.
            truths : array_like, optional
                Reference value of each scalar element, marked by lines, on
                the same footing as the axes (deviations when ``centered``).
                Defaults to ``None``.
            tol : float, optional
                Epoch matching tolerance, seconds. Defaults to ``1.0``.
            title : str, optional
                Figure title. Defaults to ``None``, the epoch.
            fig : matplotlib.figure.Figure, optional
                Figure to draw into. Defaults to ``None``, a new one.

            Returns
            -------
            matplotlib.figure.Figure
                The corner plot.

            Raises
            ------
            ValueError
                If ``epoch`` matches no row, a requested component has no
                covariance at that row, or ``truths`` has the wrong length.

            Notes
            -----
            **Future work: samples.** A ``samples=`` option is planned that
            overlays samples at the epoch from a
            :class:`~scarabaeus.SolutionOD`, an
            :class:`~scarabaeus.EstimateHistory`, or a list of either
            (e.g. Monte Carlo runs, or several filters' estimates), as
            :meth:`plot_corner` does with its 2-D histograms. Each source's
            estimate at the epoch is then a point (or, many runs, a cloud)
            to compare with the ellipses. Points to settle: whether the
            ellipses stay centred on the first source's estimate or on the
            sample mean; matching the components of sources whose state
            definitions differ (by ``(name, owner)``, dropping missing ones);
            and whether a long list should be drawn as points or as
            :func:`corner.corner` contours.

            Examples
            --------
            .. code-block:: python

                Plotting.plot_covariance_corner(solution, epochs[-1], keys=["position"])
        """
        from scipy.stats import norm

        hist = Plotting._covariance_source(source, use_smoothed)
        row = int(hist.rows(epoch, tol=tol)[0])
        keys = list(hist.keys()) if keys is None else list(keys)

        # Assemble the covariance over the requested components at this row,
        # block by block, in the order given
        sizes = [Plotting._values(hist[k]).shape[1] for k in keys]
        edges = np.concatenate([[0], np.cumsum(sizes)])
        n = int(edges[-1])
        cov = np.empty((n, n))
        for a, ka in enumerate(keys):
            for b, kb in enumerate(keys):
                cov[edges[a]:edges[a + 1], edges[b]:edges[b + 1]] = hist.covariance(ka, kb)[row]
        estimate = np.concatenate([Plotting._values(hist[k])[row] for k in keys])
        labels = Plotting._estimate_component_labels(hist, keys)
        units = [
            Plotting._units_text(Plotting._component_units(hist, k))
            for k, size in zip(keys, sizes) for _ in range(size)
        ]

        # Components the row does not carry (a sequence's later legs) are
        # dropped when they were not asked for, refused when they were
        carried = np.isfinite(np.diag(cov))
        if not carried.all():
            missing = [labels[i] for i in np.flatnonzero(~carried)]
            if keys != list(hist.keys()):
                raise ValueError(
                    f"No covariance for {missing} at this epoch; leave them out of `keys`."
                )
            keep = np.flatnonzero(carried)
            cov, estimate = cov[np.ix_(keep, keep)], estimate[keep]
            labels, units = [labels[i] for i in keep], [units[i] for i in keep]
            n = keep.size
        if truths is not None:
            truths = np.asarray(truths, dtype=float).ravel()
            if truths.size != n:
                raise ValueError(f"truths has {truths.size} values for {n} elements.")

        mean = np.zeros(n) if centered else estimate
        sigma = np.sqrt(np.clip(np.diag(cov), 0.0, None))

        # Show each element in a power of ten that keeps its ticks short,
        # written into its label, instead of matplotlib's offset text, which
        # collides with the labels of a corner plot. Centred, the sigma sets
        # the power; otherwise the value does.
        size = np.where(sigma > 0, sigma, 1.0) if centered else np.abs(mean) + sigma
        power = np.floor(np.log10(np.where(size > 0, size, 1.0))).astype(int)
        power = np.where((power < -2) | (power > 3), power, 0)
        scale = 10.0 ** (-power)
        mean, sigma = mean * scale, sigma * scale
        cov = cov * np.outer(scale, scale)
        if truths is not None:
            truths = truths * scale
        units = [
            u if p == 0 else (f" [1e{p} {u.strip()[1:-1]}]" if u else f" [1e{p}]")
            for u, p in zip(units, power)
        ]
        # Axis limits: a little beyond the widest ellipse
        reach = (np.max(n_sigma) + 0.5) * np.where(sigma > 0, sigma, 1.0)
        color = plt.rcParams["axes.prop_cycle"].by_key()["color"][0]
        prefix = r"$\delta$" if centered else ""

        if fig is None:
            fig = plt.figure(figsize=(2.2 * n + 1, 2.2 * n + 1))
        axes = np.asarray(fig.subplots(n, n, squeeze=False))
        for i in range(n):
            for j in range(n):
                ax = axes[i, j]
                if j > i:
                    # Upper triangle: the correlation coefficient of the pair
                    rho = cov[i, j] / (sigma[i] * sigma[j]) if sigma[i] * sigma[j] > 0 else np.nan
                    ax.axis("off")
                    ax.text(0.5, 0.5, rf"$\rho = {rho:.2f}$", ha="center", va="center",
                            transform=ax.transAxes, fontsize=10)
                    continue
                if i == j:
                    # Diagonal: the 1-D Gaussian marginal
                    x = np.linspace(mean[i] - reach[i], mean[i] + reach[i], 300)
                    ax.plot(x, norm.pdf(x, mean[i], sigma[i]) if sigma[i] > 0 else np.zeros_like(x),
                            color=color)
                    ax.set_xlim(x[0], x[-1])
                    ax.set_yticks([])
                    if truths is not None:
                        ax.axvline(truths[i], color="gray", linewidth=1.0)
                else:
                    # Lower triangle: the 2-D marginal's ellipses
                    Plotting._draw_covariance_ellipses(
                        ax, mean[[j, i]], cov[np.ix_([j, i], [j, i])], n_sigma, color=color
                    )
                    ax.plot(mean[j], mean[i], "+", color=color)
                    ax.set_xlim(mean[j] - reach[j], mean[j] + reach[j])
                    ax.set_ylim(mean[i] - reach[i], mean[i] + reach[i])
                    if truths is not None:
                        ax.axvline(truths[j], color="gray", linewidth=1.0)
                        ax.axhline(truths[i], color="gray", linewidth=1.0)
                        ax.plot(truths[j], truths[i], "s", color="gray", markersize=3)
                # Labels on the outer edge only, as corner plots do
                ax.tick_params(labelsize=8)
                ax.xaxis.set_major_locator(MaxNLocator(3))
                if i != j:
                    ax.yaxis.set_major_locator(MaxNLocator(3))
                if i == n - 1:
                    ax.set_xlabel(f"{prefix}{labels[j]}{units[j]}", fontsize=10)
                else:
                    ax.set_xticklabels([])
                if j == 0 and i > 0:
                    ax.set_ylabel(f"{prefix}{labels[i]}{units[i]}", fontsize=10)
                elif i != j:
                    ax.set_yticklabels([])
                ax.grid(False)

        if title is None:
            epoch_tdb = float(np.asarray(hist.epochs.to(sys="TDB").et, dtype=float).ravel()[row])
            title = f"Covariance at {epoch_tdb:.1f} s TDB"
        fig.suptitle(title, fontweight="bold")
        fig.tight_layout()
        return fig

    # endregion SolutionOD #
    # ----------------------#

    # ------------------#
    # region BPlane    #
    # ------------------#
    @staticmethod
    def plot_covariance(
        bplane: Bplane, P_bplane_parameters, title: str = "B-plane Covariance"
    ):
        """
        Given a B-plane covariance, plot a graphical representation. It assumes no correlation between
        position in the B-plane and linearized time of flight.

        :param bplane: The Bplane Object
        :type bplane: Bplane

        :param P_bplane_parameters: The B-plane covariance matrix.
        :type P_bplane_parameters: numpy.ndarray


        """

        # Setting custom color for sigma fill and error line
        colors = Plotting.color_palettes["cu_palette"]
        ellipse_color = colors[0]
        target_color = colors[1]

        # Plot the B-plane
        plt.figure(figsize=(8, 8))
        # plt.plot(
        #    [0, self._bt_ref.values],
        #    [0, self._br_ref.values],
        #    "k-",
        #    label=r"$\mathbf{B}$ vector",
        # )
        # plt.plot(
        #    0,
        #    0,
        #    marker="D",
        #    color="blue",
        #    linestyle="",
        #    label=r"Fly-by Body",
        # )

        # Plot the covariance ellipse
        eigenvalues, eigenvectors = np.linalg.eig(P_bplane_parameters[:2, :2].values)
        angle = np.degrees(np.arctan2(eigenvectors[1, 0].imag, eigenvectors[0, 0].real))
        width, height = 2 * np.sqrt(eigenvalues.real)
        ellipse = Ellipse(
            xy=(bplane._bt_ref.values, bplane._br_ref.values),
            width=width,
            height=height,
            angle=angle,
            color=ellipse_color,
            alpha=0.6,
            label=r"1$\sigma$ Ellipse",
        )
        plt.gca().add_patch(ellipse)
        plt.scatter(
            bplane._bt_ref.values,
            bplane._br_ref.values,
            marker="D",
            color=target_color,
            label=r"Target",
            edgecolors="black",
        )
        # Add a title to the plot
        plt.title(title, fontweight="bold")

        # Set plot limits and labels
        plt.xlabel(r"$\mathbf{\hat{T}}$ [km]")
        plt.gca().invert_yaxis()
        plt.ylabel(r"$\mathbf{\hat{R}}$ [km]")
        plt.legend(loc="upper right")

        # Show plot
        plt.grid(True)
        # plt.gca().set_aspect("equal", adjustable="box")
        plt.show()

    # Method to plot multiple covariances
    @staticmethod
    def plot_multiple_covariance(
        bplane: Bplane,
        sc_states,
        sc_covariances,
        labels=None,
        zoom_flag=True,
        ast_covariances=None,
        scale: str = "linxy",
        x_offset_flag: bool = False,
    ):
        """
        Plot multiple covariances corresponding to different spacecraft positions and their covariances in the B-plane.

        :param bplane: The Bplane Object
        :type bplane: Bplane

        :param sc_states: List of relative spacecraft states (position and velocity in J2000) at different epochs.
        :type sc_states: list of numpy.ndarray

        :param sc_covariances: List of covariance matrices for the spacecraft states in J2000.
        :type sc_covariances: list of numpy.ndarray

        :param labels: List of labels for each ellipse (optional).
        :type labels: list of str

        :param zoom_flag: Flag to indicate whether to apply zoom on the last ellipse and hide axes when zoomed.
        :type zoom_flag: bool

        :param scale: Scale type for plots.
        :type scale: str, optional

        :param x_offset_flag: If True, apply x-axis offset.
        :type x_offset_flag: bool, optional

        :returns: None
        :rtype: None
        """

        # Predefined list of colors, one per plot
        prop_cycle = plt.rcParams["axes.prop_cycle"]
        colors = prop_cycle.by_key()["color"]

        # Check if labels are provided
        if labels is None:
            labels = [f"Ellipse {i+1}" for i in range(len(sc_states))]

        # First plot: One subplot for each covariance ellipse
        num_ellipses = len(sc_states)
        fig1, axs = plt.subplots(1, num_ellipses, figsize=(15, 8))

        # Ensure axs is always iterable
        if num_ellipses == 1:
            axs = [axs]

        # Apply scaling
        axs = [Plotting.apply_scale_to_axes(ax, scale) for ax in axs]

        for i, (state, cov) in enumerate(zip(sc_states, sc_covariances)):
            # Compute B-plane parameters for this state
            bpar_vec = bplane.compute_parameters(sc_rel_state_j2000=state)

            # Compute B-plane covariance
            if ast_covariances is not None:
                P_bplane_parameters = bplane.target_spacecraft_covariance(
                    np.block(
                        [
                            [cov, np.zeros((6, 6))],
                            [np.zeros((6, 6)), ast_covariances[i]],
                        ]
                    ),
                    state,
                )
            else:
                P_bplane_parameters = bplane.target_covariance(cov, state)

            # Extract the covariance matrix for the B-plane position (bt, br)
            P_bplane_2D = P_bplane_parameters[:2, :2].values

            # Eigenvalue decomposition of covariance matrix
            eigenvalues, eigenvectors = np.linalg.eig(P_bplane_2D)
            angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
            width, height = 6 * np.sqrt(eigenvalues)  # 3-sigma ellipse dimensions

            # Apply x_axis offset
            if x_offset_flag:
                bpar_vec[0].values = Plotting.plot_with_x_offset(
                    bpar_vec[0].values, x_offset_flag
                )
            # Plot each ellipse in its own subplot
            ellipse = Ellipse(
                xy=(bpar_vec[0].values, bpar_vec[1].values),
                width=width,
                height=height,
                angle=angle,
                edgecolor=colors[i % len(colors)],
                facecolor="none",
                label="3σ Ellipse",
            )
            axs[i].add_patch(ellipse)
            axs[i].plot(
                bpar_vec[0].values,
                bpar_vec[1].values,
                "o",
                color=colors[i],
                label=r"Target",
            )
            axs[i].set_xlabel(r"$\mathbf{\hat{T}}$ [km]")
            axs[i].invert_yaxis()
            axs[i].set_ylabel(r"$\mathbf{\hat{R}}$ [km]")
            axs[i].grid(True)
            axs[i].set_title(labels[i])
            axs[i].ticklabel_format(useOffset=False, style="plain")
            axs[i].legend(loc="upper right")
            axs[i].set_aspect("equal", "datalim")
            axs[i].tick_params(axis="x", rotation=45)  # Rotate x-axis ticks
        plt.subplots_adjust(wspace=0.3)  # Increase horizontal space between subplots
        plt.tight_layout()

        # Second plot: All ellipses together around (self._bt_ref.values, self._br_ref.values)
        plt.figure(figsize=(10, 10))
        ax = plt.gca()  # Main axis
        plt.grid(True)

        # Plot all ellipses on the main plot
        for i, (state, cov) in enumerate(zip(sc_states, sc_covariances)):
            # Compute B-plane parameters for this state
            bpar_vec = bplane.compute_parameters(sc_rel_state_j2000=state)

            # Compute B-plane covariance

            # Compute B-plane covariance
            if ast_covariances is not None:
                P_bplane_parameters = bplane.target_spacecraft_covariance(
                    np.block(
                        [
                            [cov, np.zeros((6, 6))],
                            [np.zeros((6, 6)), ast_covariances[i]],
                        ]
                    ),
                    state,
                )
            else:
                P_bplane_parameters = bplane.target_covariance(cov, state)

            # Extract the covariance matrix for the B-plane position (bt, br)
            P_bplane_2D = P_bplane_parameters[:2, :2].values

            # Eigenvalue decomposition of covariance matrix
            eigenvalues, eigenvectors = np.linalg.eig(P_bplane_2D)
            angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
            width, height = 6 * np.sqrt(eigenvalues)  # 3-sigma ellipse dimensions

            # Plot all ellipses together around reference point
            ellipse = Ellipse(
                xy=(bplane._bt_ref.values, bplane._br_ref.values),
                width=width,
                height=height,
                angle=angle,
                edgecolor=colors[i % len(colors)],
                facecolor="none",
                label=f"{labels[i]} 3σ Ellipse",
            )
            ax.add_patch(ellipse)

        # Apply x_axis offset
        if x_offset_flag:
            bplane._bt_ref.values = Plotting.plot_with_x_offset(
                bplane._bt_ref.values, x_offset_flag
            )

        # Plot the reference point
        plt.scatter(
            bplane._bt_ref.values,
            bplane._br_ref.values,
            marker="o",
            color=colors[i + 1],
            edgecolors="black",
            label="CA Target",
        )

        if zoom_flag:
            # Zoomed inset plot for the last ellipse
            axins = zoomed_inset_axes(ax, zoom=10, loc="lower right")
            bpar_vec = bplane.compute_parameters(sc_rel_state_j2000=sc_states[-1])
            if ast_covariances is not None:
                P_bplane_parameters = bplane.target_spacecraft_covariance(
                    np.block(
                        [
                            [sc_covariances[-1], np.zeros((6, 6))],
                            [np.zeros((6, 6)), ast_covariances[-1]],
                        ]
                    ),
                    sc_states[-1],
                )
            else:
                P_bplane_parameters = bplane.target_covariance(
                    sc_covariances[-1], sc_states[-1]
                )

            P_bplane_2D = P_bplane_parameters[:2, :2].values
            eigenvalues, eigenvectors = np.linalg.eig(P_bplane_2D)
            angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
            width, height = 6 * np.sqrt(eigenvalues)

            # Plot the last ellipse in the inset
            last_ellipse = Ellipse(
                xy=(bplane._bt_ref.values, bplane._br_ref.values),
                width=width,
                height=height,
                angle=angle,
                edgecolor=colors[i % len(colors)],
                facecolor="none",
            )
            axins.add_patch(last_ellipse)

            # Plot the reference point in the inset as well
            axins.plot(
                bplane._bt_ref.values, bplane._br_ref.values, "o", color=colors[i + 1]
            )
            axins.plot(
                [
                    bplane._bt_ref.values - width / 2,
                    bplane._bt_ref.values + width / 2,
                    bplane._bt_ref.values + width / 2,
                    bplane._bt_ref.values - width / 2,
                    bplane._bt_ref.values - width / 2,
                ],
                [
                    bplane._br_ref.values - height / 2,
                    bplane._br_ref.values - height / 2,
                    bplane._br_ref.values + height / 2,
                    bplane._br_ref.values + height / 2,
                    bplane._br_ref.values - height / 2,
                ],
                linestyle="--",
                color="black",
            )

            # Set the limits for the inset to zoom in around the last ellipse
            xlim = [
                bplane._bt_ref.values - width / 2,
                bplane._bt_ref.values + width / 2,
            ]
            ylim = [
                bplane._br_ref.values - height / 2,
                bplane._br_ref.values + height / 2,
            ]
            axins.set_xlim(xlim)
            axins.set_ylim(ylim)

            axins.axis("off")
            axins.grid(True)
            axins.ticklabel_format(useOffset=False, style="plain")
            axins.invert_yaxis()  # Invert the y-axis as in the main plot

            # Mark the region of the main plot being zoomed in
            mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.5")

        # Set plot limits and labels for the combined plot
        plt.xlabel(r"$\mathbf{\hat{T}}$ [km]")
        plt.ylabel(r"$\mathbf{\hat{R}}$ [km]")
        ax.invert_yaxis()
        ax.set_aspect("equal", "datalim")
        ax.legend(loc="upper right")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(axis="x", rotation=45)  # Rotate x-axis ticks
        plt.show()

    # endregion BPlane #
    # ------------------#

    # --------------------#
    # region FilterOD    #
    # --------------------#
    @staticmethod
    def plot_prefit_residuals(
        filterOD: FilterOD,
        n_sigma,
        title: str = "Prefit Residuals",
        scale: str = "linxy",
        x_offset_flag: bool = False,
    ):
        """
        Plots the prefit residuals for range and range rate measurements.

        :param filterOD: The FilterOD object.
        :type filterOD: FilterOD

        :param n_sigma: The number of standard deviations to use for the sigma bounds.
        :type n_sigma: float

        :param scale: Scale type for plots.
        :type scale: str, optional

        :param x_offset_flag: If True, apply x-axis offset.
        :type x_offset_flag: bool, optional

        :returns: None
        :rtype: None

        """
        # Initialize variables
        tlength = len(FilterOD.range_residuals.data["GS1 residuals"])
        t = range(tlength)

        # Plot prefit residuals
        fig, axs = plt.subplots(2, 1)
        # Add title
        fig.suptitle(title, fontweight="bold")

        # Apply scaling
        for row in axs:
            for ax in row:
                ax = Plotting.apply_scale_to_axes(ax, scale)
        # Apply x_axis offset
        if x_offset_flag:
            t = Plotting.plot_with_x_offset(t, x_offset_flag)

        # enable minor ticks for minor grid
        ax.minorticks_on()

        axs[0].scatter(t, filterOD.range_residuals.data["GS1 residuals"], label="GS1")
        axs[0].scatter(t, filterOD.range_residuals.data["GS2 residuals"], label="GS2")
        axs[0].plot(
            t,
            n_sigma * 1e-3 * np.ones((tlength, 1)),
            "r--",
            label=str(n_sigma) + " sigma bounds",
        )
        axs[0].plot(t, -n_sigma * 1e-3 * np.ones((tlength, 1)), "r--")
        axs[0].set(xlabel="time index", ylabel="range residual [km]")
        axs[0].set_ylim(-3 * n_sigma * 1e-3, 3 * n_sigma * 1e-3)
        axs[0].grid(True, which="both")
        axs[0].legend(loc="lower right")
        axs[1].scatter(
            t, filterOD.range_rate_residuals.data["GS1 residuals"], label="GS1"
        )
        axs[1].scatter(
            t, filterOD.range_rate_residuals.data["GS2 residuals"], label="GS2"
        )
        axs[1].plot(
            t,
            n_sigma * 1e-7 * np.ones((tlength, 1)),
            "r--",
            label=str(n_sigma) + " sigma bounds",
        )
        axs[1].plot(t, -n_sigma * 1e-7 * np.ones((tlength, 1)), "r--")
        axs[1].set(xlabel="time index", ylabel="range rate residual [km/s]")
        axs[1].set_ylim(-3 * n_sigma * 1e-7, 3 * n_sigma * 1e-7)
        axs[1].grid(True, which="minor")
        axs[1].legend(loc="lower right")
        plt.show()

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
    # standardized time-series scatter (2D)
    @staticmethod
    def time_series_basic_scatter(
        time,
        data,
        title: str = "Scatter Plot",
        x_axis_label: str = "Time",
        y_axis_label: str = "Value",
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
        scale: str = "linxy",
        x_offset_flag: bool = False,
    ):
        """
        Method for plotting time series data on a scatter plot.

        :param time: timestamps values
        :type time: np.array()

        :param data: data values
        :type data: np.array()

        :param title: Title of plot. Defaults to "Scatter Plot".
        :type title: str

        :param x_axis_label: X-axis label of plot. Defaults to "Time".
        :type x_axis_label: str

        :param y_axis_label: Y-axis label of plot. Defaults to "Value".
        :type y_axis_label: str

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

        fig, ax = plt.subplots()
        # Apply x_axis offset
        if x_offset_flag:
            time = Plotting.plot_with_x_offset(time, x_offset_flag)
        # Apply Scaling
        ax = Plotting.apply_scale_to_axes(ax, scale)
        ax.scatter(time, data)
        ax.set(title=title, xlabel=x_axis_label, ylabel=y_axis_label)
        ax.grid(True, which="both")

        if save_name is not None:
            Plotting.save_plot(
                fig, save_dir=save_dir, save_name=save_name, save_format=save_format
            )

        if show:
            plt.show()

    # standardized time-series line (2D)
    @staticmethod
    def time_series_basic_line(
        time,
        data,
        title: str = "Line Plot",
        x_axis_label: str = "Time",
        y_axis_label: str = "Value",
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
        scale: str = "linxy",
        x_offset_flag: bool = False,
    ):
        """
        Method for plotting time series data on a line plot.

        :param time: timestamps values
        :type time: np.array()

        :param data: data values
        :type data: np.array()

        :param title: Title of plot. Defaults to "Line Plot".
        :type title: str

        :param x_axis_label: X-axis label of plot. Defaults to "Time".
        :type x_axis_label: str

        :param y_axis_label: Y-axis label of plot. Defaults to "Value".
        :type y_axis_label: str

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

        fig, ax = plt.subplots()
        # Apply x_axis offset
        if x_offset_flag:
            time = Plotting.plot_with_x_offset(time, x_offset_flag)
        # Apply Scaling
        ax = Plotting.apply_scale_to_axes(ax, scale)
        ax.plot(time, data)
        ax.set(title=title, xlabel=x_axis_label, ylabel=y_axis_label)
        ax.grid(True, which="both")

        if save_name is not None:
            Plotting.save_plot(
                fig, save_dir=save_dir, save_name=save_name, save_format=save_format
            )

        if show:
            plt.show()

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
            ax.scatter(0, 0, 0, color="red", marker=".", s=100, label=origin)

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

    # ground-stations visibility plot
    @staticmethod
    def plot_gs_visibility(
        visibility_windows: dict,
        title: str = "Ground Station Visibility Windows",
        epoch_start: str = None,
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
        scale: str = "linxy",
    ):
        """
        Method to plot when the spacecraft can be seen by a set of ground stations

        :param visibility_windows: dictionary of the GS visibilities
        :type visibility_windows: dict

        :param epoch_start: Starting epoch
        :type epoch_start: str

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

        """

        # Method to plot when the spacecraft can be seen by a set of ground stations

        # Create figure and axis
        fig = plt.figure()
        ax = fig.subplots()

        # Setting custom color
        colors = Plotting.color_palettes["scb_palette"]
        line_color = colors[0]

        # Apply Scaling
        ax = Plotting.apply_scale_to_axes(ax, scale)
        y_values = []
        y_labels = []

        counter = 1
        for gs, windows in visibility_windows.items():
            y_values.append(counter)
            y_labels.append(gs.name)

            if not windows:  # Check for empty list
                continue

            for window in windows:
                # Ensure xmin and xmax are always defined
                if epoch_start is not None:
                    xmin = window[0] - epoch_start
                    xmax = window[1] - epoch_start
                else:
                    xmin = window[0]
                    xmax = window[1]

                ax.hlines(y=counter, xmin=xmin, xmax=xmax, colors=[line_color])

            counter += 1

        # Set y labels
        ax.set_yticks(y_values, y_labels)
        plt.gcf().autofmt_xdate()

        # Set labels and title
        ax.set_xlabel("Time")
        ax.set_ylabel("Ground Station")
        ax.set_title(title, fontweight="bold")

        # Save the figure if requested
        if save_name is not None:
            Plotting.save_plot(
                fig, save_dir=save_dir, save_name=save_name, save_format=save_format
            )

        # Show plot if requested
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
    def plot_measurements_dataset(
        measurement_data,
        title: str = None,
        show: bool = False,
        save_dir: str = None,
        save_name: str = None,
        save_format: str = None,
    ):
        """
        Method to plot the radiometric measurements as function of time.
        """
        names = [x[8] for x in measurement_data]
        times = [x[0] for x in measurement_data]
        observed = [x[1] for x in measurement_data]
        computed = [x[2] for x in measurement_data]
        residuals = [x[3] for x in measurement_data]
        variances = [x[5] for x in measurement_data]
        instruments = [x[6] for x in measurement_data]
        types = [x[7] for x in measurement_data]

        unique_names = sorted(set(item for sublist in names for item in sublist))
        n_measurement_data = len(unique_names)

        list_names = []
        list_times = []
        list_observed = []
        list_computed = []
        list_residuals = []
        list_variances = []
        for ii in range(0, len(measurement_data)):
            indices = [unique_names.index(name) for name in names[ii]]
            for jj in range(0, len(indices)):
                list_names.append(unique_names[indices[jj]])
                list_times.append(times[ii])
                list_observed.append(observed[ii][jj])
                list_computed.append(computed[ii][jj])
                list_residuals.append(residuals[ii][jj])
                list_variances.append(variances[ii][jj])

        for jj in range(0, len(indices)):
            indices = [i for i, x in enumerate(list_names) if x == unique_names[jj]]
            plot_times = [list_times[i] for i in indices]
            plot_observed = [list_observed[i] for i in indices]
            plot_computed = [list_computed[i] for i in indices]
            plot_residuals = [list_residuals[i] for i in indices]
            plot_variances = [list_variances[i] for i in indices]

            fig1_jj = plt.figure()
            plt.scatter(plot_times, plot_observed, marker="o", edgecolors="black")
            plt.scatter(plot_times, plot_computed, marker="o", edgecolors="black")

            xlabel_str = "Time [et]"
            if title is not None:
                fig1_jj.suptitle(title)
            else:
                fig1_jj.suptitle("Observed and Computed - " + unique_names[jj])
            plt.xlabel(xlabel_str)
            plt.grid("on", "both")

            fig2_jj = plt.figure()
            plt.scatter(plot_times, plot_residuals, marker="o", edgecolors="black")

            xlabel_str = "Time [et]"
            if title is not None:
                fig2_jj.suptitle(title)
            else:
                fig2_jj.suptitle("Residuals - " + unique_names[jj])
            plt.xlabel(xlabel_str)
            plt.grid("on", "both")

            fig3_jj = plt.figure()

            plt.scatter(plot_times, plot_variances, marker="o", edgecolors="black")

            xlabel_str = "Time [et]"
            if title is not None:
                fig3_jj.suptitle(title)
            else:
                fig3_jj.suptitle("Variances - " + unique_names[jj])
            plt.xlabel(xlabel_str)
            plt.grid("on", "both")

        if show:
            plt.show()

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
            mesh = trimesh.load_mesh(obj_file)
            vertices = np.array(mesh.vertices) * scale_factor
            faces = mesh.faces
        else:
            # Generate a simple spherical mesh
            u, v = np.mgrid[0 : 2 * np.pi : 20j, 0 : np.pi : 10j]
            x = radius * np.cos(u) * np.sin(v)
            y = radius * np.sin(u) * np.sin(v)
            z = radius * np.cos(v)
            vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
            faces = trimesh.creation.icosphere(subdivisions=3).faces

        if obj_file:
            # Plot the 3D mesh from the object file
            asteroid_mesh = Poly3DCollection(
                [vertices[face] for face in faces],
                facecolor="gray",
                edgecolor="k",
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
                color="gray",
                edgecolor="k",
                linewidth=0.5,
                alpha=0.8,
                label=name,
            )

        # Return the axes object with the plot
        return ax

    @staticmethod
    def compare_state_errors_norm(
        solution1,
        solution2,
        true_trajectory,
        epochs,
        n_sigma: int,
        labels: list[str] = ["w SNC", "w/o SNC"],
        t_0: bool = True,
        use_smoothed: bool = True,
        source: str = "updates",
    ):
        """
        Compares the state errors and sigma values of two solutions by plotting them together.

        Parameters
        ----------
        solution1 :
            The first SolutionOD object to compare.
        solution2 :
            The second SolutionOD object to compare.
        true_trajectory : Trajectory
            The true trajectory.
        epochs : EpochArray or None
            Epochs to plot, for both solutions; see :meth:`state_errors`.
        n_sigma : int
            The number of standard deviations for sigma.
        labels : list of str
            Labels for the solutions to be compared.
        t_0 : bool
            If True, convert the x-axis to time in days relative to the initial epoch.
        use_smoothed : bool
            If True and smoothed solution is available, uses smoothed covariance.
        source : str, optional
            ``"updates"`` or ``"post_fit"``; see :meth:`state_errors`. Defaults
            to ``"updates"``.

        Returns
        -------
        matplotlib.figure.Figure
            The figure object.
        """

        # Retrieve the errors and sigmas for both solutions
        def get_errors_and_sigmas(solution, true_trajectory, epochs, use_smoothed):
            ets, err, sig = Plotting.state_errors(
                solution, true_trajectory, epochs, source, use_smoothed
            )
            return ets, err[:, :3], err[:, 3:], sig

        t1, err_pos1, err_vel1, sigmas1 = get_errors_and_sigmas(
            solution1, true_trajectory, epochs, use_smoothed
        )
        t2, err_pos2, err_vel2, sigmas2 = get_errors_and_sigmas(
            solution2, true_trajectory, epochs, use_smoothed
        )

        # Optionally convert time to days relative to the initial epoch
        if t_0:
            t1 = (t1 - t1[0]) / (86400)  # Convert to time in days
            t2 = (t2 - t2[0]) / (86400)  # Convert to time in days

        # Plot the state errors and sigma values for both solutions
        fig, axs = plt.subplots(2, 3, figsize=(15, 5))
        plt.subplots_adjust(wspace=0.6, hspace=0.3)

        # state_errors gives TDB seconds past J2000, whatever epochs were asked for
        x_label_time = r"Time - $t_0$ [days]" if t_0 else "Time [TDB s]"

        # Helper function to plot comparisons
        def plot_comparison(
            ax, t1, t2, err1, err2, sigma1, sigma2, idx, idx_sig, label, unit
        ):
            # Retrieve color cycle from Matplotlib (which follows set_custom_styling)
            prop_cycle = plt.rcParams["axes.prop_cycle"]
            colors = prop_cycle.by_key()["color"]
            error_color = colors[0]
            # enable minor ticks for minor grid
            ax.minorticks_on()
            # ax.semilogy(t1, np.abs(err1[:, idx]), label=f"{labels[0]}", color="k")
            # ax.semilogy(t2, np.abs(err2[:, idx]), label=f"{labels[1]}", color="g")
            ax.semilogy(
                t1,
                np.abs(n_sigma * sigma1[:, idx_sig]),
                "r--",
                label=f"{labels[0]} {n_sigma}σ-bound",
            )
            ax.fill_between(
                t1, np.abs(n_sigma * sigma1[:, idx_sig]), color="red", alpha=0.2
            )

            ax.semilogy(
                t2,
                np.abs(n_sigma * sigma2[:, idx_sig]),
                error_color,
                label=f"{labels[1]} {n_sigma}σ-bound",
            )
            ax.fill_between(
                t2, np.abs(n_sigma * sigma2[:, idx_sig]), color=error_color, alpha=0.2
            )
            ax.set(xlabel=x_label_time, ylabel=f"{label} [{unit}]")
            ax.grid(True, which="minor", linestyle="--")
            ax.legend(loc="upper right")

        # Position x-axis
        plot_comparison(
            axs[0, 0],
            t1,
            t2,
            err_pos1,
            err_pos2,
            sigmas1,
            sigmas2,
            0,
            0,
            r"$\varepsilon_x$",
            "km",
        )

        # Position y-axis
        plot_comparison(
            axs[0, 1],
            t1,
            t2,
            err_pos1,
            err_pos2,
            sigmas1,
            sigmas2,
            1,
            1,
            r"$\varepsilon_y$",
            "km",
        )

        # Position z-axis
        plot_comparison(
            axs[0, 2],
            t1,
            t2,
            err_pos1,
            err_pos2,
            sigmas1,
            sigmas2,
            2,
            2,
            r"$\varepsilon_z$",
            "km",
        )

        # Velocity vx-axis
        plot_comparison(
            axs[1, 0],
            t1,
            t2,
            err_vel1,
            err_vel2,
            sigmas1,
            sigmas2,
            0,
            3,
            r"$\varepsilon_{\dot{x}}$",
            "km/s",
        )

        # Velocity vy-axis
        plot_comparison(
            axs[1, 1],
            t1,
            t2,
            err_vel1,
            err_vel2,
            sigmas1,
            sigmas2,
            1,
            4,
            r"$\varepsilon_{\dot{y}}$",
            "km/s",
        )

        # Velocity vz-axis
        plot_comparison(
            axs[1, 2],
            t1,
            t2,
            err_vel1,
            err_vel2,
            sigmas1,
            sigmas2,
            2,
            5,
            r"$\varepsilon_{\dot{z}}$",
            "km/s",
        )

        # Adjust plot layout
        plt.tight_layout()

        return fig

    # ------------------------------------------------------------------ #
    #  JSON-driven boilerplate plots                                      #
    #                                                                     #
    #  These read a ``SolutionOD`` JSON file directly (no live filter),   #
    #  so a solution can be replotted from disk. They rely on the         #
    #  self-describing fields written by ``SolutionOD`` (per-residual     #
    #  epoch tags, ``timeline_epochs``, ``leg_index``, ``legs``).         #
    # ------------------------------------------------------------------ #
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

        data = _load_serialized(json_path)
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
                "grid.color": "gray",
                "figure.autolayout": False,
            }
        )

    # Curated palette used by the showcase-styled JSON replots (mirrors the
    # per-component colors of the flagship plotters such as plot_state_errors).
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
                "grid.color": "gray",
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
                color="0.4",
                ls=":",
                lw=0.9,
                alpha=0.7,
                label="leg boundary" if i == 0 else None,
            )

    @staticmethod
    def plot_residuals_json(
        json_path,
        iteration: str = "final",
        kind: str = "both",
        weighted: bool = False,
        n_sigma: float = 3.0,
        time_unit: str = "hr",
        save_dir: str = None,
        save_name: str = None,
        show: bool = False,
    ):
        """Plot prefit/postfit residuals directly from a solution JSON file.

        One stacked subplot per dataset (measurement type). Each residual is
        plotted against its reception epoch from the per-entry time tag
        (``[residual, sigma, epoch]``) written by ``SolutionOD``; older files
        without the tag fall back to the measurement index. Per-group RMS and
        count are shown in the legend, ``n_sigma`` reference lines are drawn,
        and sequence leg boundaries are marked.

        Parameters
        ----------
        json_path : str or path-like
            Path to a ``SolutionOD`` JSON file.
        iteration : str, optional
            Which iteration to plot for multi-iteration files (``"iter_1"`` is
            the raw first pass, ``"final"`` the converged solution). Defaults to
            ``"final"``.
        kind : {"both", "prefit", "postfit"}, optional
            Which residual set(s) to draw. Defaults to ``"both"``.
        weighted : bool, optional
            If True, plot ``residual / sigma`` (dimensionless); the ``n_sigma``
            lines become flat at plus and minus ``n_sigma``. Otherwise plot raw residuals with
            an envelope of plus and minus ``n_sigma * sigma``. Defaults to False.
        n_sigma : float, optional
            Multiplier for the sigma reference lines. Defaults to ``3``.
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

        groups = {
            "prefit": ["prefits"],
            "postfit": ["postfits"],
            "both": ["prefits", "postfits"],
        }.get(kind)
        if groups is None:
            raise ValueError("kind must be one of 'both', 'prefit', 'postfit'.")

        datasets = sorted(
            {ds for g in groups if solution.get(g) for ds in solution[g]}
        )
        if not datasets:
            raise ValueError(
                f"No {' / '.join(groups)} residuals found in {json_path}."
            )

        # Shared epoch origin across every plotted point.
        all_eps = [
            e[2]
            for g in groups
            if solution.get(g)
            for ds in solution[g]
            for e in solution[g][ds]
            if len(e) > 2 and e[2] is not None
        ]
        t0 = float(np.min(all_eps)) if all_eps else None
        have_dates = t0 is not None

        colors = Plotting._SHOWCASE_PALETTE
        n = len(datasets)
        fig, axes = plt.subplots(
            n, 1, figsize=(13, 3.2 * n + 1.2), squeeze=False, sharex=True
        )
        axes = axes[:, 0]

        for ax, ds in zip(axes, datasets):
            sig_drawn = False
            for gi, g in enumerate(groups):
                entries = (solution.get(g) or {}).get(ds)
                if not entries:
                    continue
                res = np.array([e[0] for e in entries], dtype=float)
                sig = np.array([e[1] for e in entries], dtype=float)
                use_dates = have_dates and all(
                    len(e) > 2 and e[2] is not None for e in entries
                )
                if use_dates:
                    x = Plotting._et2dt([e[2] for e in entries])
                    order = np.argsort([e[2] for e in entries])
                else:
                    x = np.arange(len(entries), dtype=float)
                    order = np.argsort(x)

                y = res / sig if weighted else res
                rms = float(np.sqrt(np.mean(y**2))) if y.size else float("nan")
                ax.plot(
                    x,
                    y,
                    ".",
                    ms=7,
                    alpha=0.75,
                    color=colors[(gi * 2) % len(colors)],
                    label=f"{g[:-1]} (n={y.size}, RMS={rms:.2e})",
                )
                # Raw mode: per-point ±n_sigma*sigma envelope (drawn once).
                if not weighted and not sig_drawn:
                    xo = [x[i] for i in order] if use_dates else x[order]
                    ax.plot(xo, (n_sigma * sig)[order], color="r", lw=0.9, ls="--",
                            alpha=0.7, label=f"±{n_sigma:g}σ")
                    ax.plot(xo, (-n_sigma * sig)[order], color="r", lw=0.9, ls="--",
                            alpha=0.7)
                    sig_drawn = True

            # Weighted mode: flat ±n_sigma reference lines.
            if weighted:
                ax.axhline(n_sigma, color="r", lw=0.9, ls="--", alpha=0.7,
                           label=f"±{n_sigma:g}σ")
                ax.axhline(-n_sigma, color="r", lw=0.9, ls="--", alpha=0.7)

            ax.axhline(0.0, color="k", lw=0.6, ls="--")
            if have_dates:
                Plotting._draw_leg_boundaries(ax, solution)
            ax.set_ylabel(f"{ds}\n(res/σ)" if weighted else ds)
            Plotting._showcase_grid(ax, date_axis=have_dates)
            ax.legend(loc="upper right", framealpha=0.85)

        if have_dates:
            Plotting._fmt_calendar(axes[-1])
            Plotting._add_hours_axis(axes[0], t0, time_unit)
        else:
            axes[-1].set_xlabel("Measurement index")
        fig.suptitle(
            f"{'Weighted ' if weighted else ''}Residuals — {iteration}",
            fontweight="bold",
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
            ax.axhline(0.0, color="k", lw=0.6, ls="--")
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
            color="red",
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

    # Plotting the availability of each measurement over time
    @staticmethod
    def plot_measurement_availability(
        combined_times,
        measurement_mask,
        measurement_names,
        scale: str = "linxy",
        x_offset_flag: bool = False,
    ):
        """
        Plots the availability of each measurement over time with x-axis labels as 'time - t_0' in integer days,
        where t_0 is the last time in combined_times.

        Parameters
        ----------
        combined_times : np.ndarray
            Array of combined unique epochs.
        measurement_mask : np.ndarray
            Mask array showing the availability of each measurement at each time.
        measurement_names : list of str
            List of names corresponding to each measurement type.
        scale : str
            Scaling option ['logx', 'logy', 'logxy', 'linx', 'liny', 'linxy'].
        x_offset_flag : bool
            Offset value for X axis.
        """
        # Use the last time in combined_times as t_0 (initial time)
        t_0 = combined_times[0]

        # Calculate time difference in days (time - t_0)
        time_diff_days = (combined_times - t_0) / constants.day_to_sec

        # Round time differences to integer days
        time_diff_days_int = np.floor(time_diff_days).astype(int)

        # Get unique integer day ticks
        unique_days = np.unique(time_diff_days_int)

        # Create figure and axis
        fig, ax = plt.subplots(figsize=(15, 5))

        # Apply Scaling
        ax = Plotting.apply_scale_to_axes(ax, scale)

        # Adjust y-values for each measurement to plot on separate lines
        for i, (measurement_name, marker) in enumerate(
            zip(measurement_names, ["o", "x", "s", "^", "v"])
        ):
            available_times = combined_times[measurement_mask[:, i] == 1]
            available_times_diff = (
                available_times - t_0
            ) / constants.day_to_sec  # Convert to days

            # Apply x_axis offset
            if x_offset_flag:
                available_times_diff = Plotting.plot_with_x_offset(
                    available_times_diff, x_offset_flag
                )

            ax.scatter(
                available_times_diff,
                [i + 1] * len(available_times_diff),
                marker=marker,
                label=measurement_name,
                s=40,
            )

        # Formatting the plot
        ax.set_title("Measurement Visibility Over Time")
        ax.set_xlabel(r"Time - $t_0$ [days]")

        # Set y-ticks and labels
        ax.set_yticks(range(1, len(measurement_names) + 1))
        ax.set_yticklabels(measurement_names)

        # Set x-ticks and labels to integer days
        ax.set_xticks(unique_days)
        ax.set_xticklabels([f"{int(day)}" for day in unique_days])

        # Display the legend and grid
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        ax.grid(True)

        # Adjust layout
        plt.tight_layout()

        # Show the plot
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
        colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
        for (start, dur), dsn_row in zip(x, y):
            ax.broken_barh(
                [(start, dur)],
                (dsn_row - 0.4, 0.8),
                facecolors=colors.get(dsn_row, "gray"),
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

                ax.axhspan(1e-12, 1e-2, color="#E8F5E9", alpha=0.5)
                ax.axhspan(1e-2, 2e-2, color="#FFF8E1", alpha=0.5)
                ax.axhspan(2e-2, 1e2, color="#FFEBEE", alpha=0.5)
                ax.axhline(1e-2, color="#2E7D32", linestyle="--", linewidth=1.0)
                ax.axhline(2e-2, color="#EF6C00", linestyle="--", linewidth=1.0)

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
                va="center", fontsize=7, color="0.3",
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
            mlines.Line2D([], [], color="gray", linestyle=segments["burn"]["linestyle"],
                          linewidth=segments["burn"]["linewidth"], label="Finite Burn"),
            mlines.Line2D([], [], color="gray", linestyle=segments["coast"]["linestyle"],
                          linewidth=segments["coast"]["linewidth"], label="Coast"),
            mlines.Line2D([], [], color="gray", linestyle=segments["leg"]["linestyle"],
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
