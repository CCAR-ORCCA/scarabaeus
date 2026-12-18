# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    FilterOD,
    EpochArray,
    OutputSettings,
    RangeIdeal,
    RangeRateIdeal,
    ArrayWUnits,
    Spacecraft,
    Units,
    Propagator,
    ArrayWFrame,
    StateArray,
    StateDefinition,
    SpiceManager,
    Trajectory,
    EstimateHistory,
    GroundStation,
)
from typing import Optional, Dict, List, Tuple, Union
import scarabaeus.utils.NumpyWrapper as np
import json
import pickle
import warnings
from datetime import datetime, timezone
from pathlib import Path

import scarabaeus
from scarabaeus.utils.Verbosity import Verbosity
from scarabaeus.utils.Serialization import (
    awu_to_dict,
    dump_json,
    dump,
    format_suffix,
    to_jsonable,
    with_format_suffix,
)

# ------------------#
#  Generate Units  #
# ------------------#
sec = Units.get_units("sec")


# --------------------#
#  Class Definition  #
# --------------------#
class SolutionOD:
    r"""Stores and manages the results of an orbit determination process.

    Encapsulates all outputs from a filter including state deviations, covariances,
    residuals, and optional debugging quantities. Storage is controlled by OutputSettings.

    Parameters
    ----------
    filter_obj : FilterOD
        The filter object that produced this solution.
    output_settings : OutputSettings, optional
        Configuration controlling what quantities are stored.

    Attributes
    ----------
    filter : FilterOD
        Reference to the filter object.
    output_settings : OutputSettings
        Output configuration.
    timestamps : np.ndarray
        Epoch timestamps for the solution.
    deviation_est : np.ndarray, optional
        Estimated state deviation wrt the **last iteration's** reference trajectory
        [n_epochs x n_states].
    deviation_cumulative : np.ndarray, optional
        Cumulative state deviation wrt the **first** (initial) reference trajectory,
        accumulated across all iterations up to and including this one
        [n_epochs x n_states].
        Equal to ``deviation_est`` for single-iteration runs.
    state_est : np.ndarray, optional
        Absolute state estimate (reference + deviation_est) at each measurement
        epoch [n_epochs x n_states].  Layout: [pos_x, pos_y, pos_z, vel_x, vel_y,
        vel_z, param_0, ...].  Computed lazily on first access (SPICE queries).
    deviation_smooth : np.ndarray, optional
        Smoothed state deviation history [n_epochs x n_states].
    covariance_est : list of np.ndarray, optional
        Estimated covariance matrices at each epoch. With considered states
        this is the "no-consider" covariance ``[[Pxx, 0], [0, Pcc]]``: the
        estimated block leaves out the considered states' uncertainty, so it
        carries no correlation with them. Use :attr:`covariance_consider` for
        the covariance that includes it.
    covariance_smooth : list of np.ndarray, optional
        Smoothed covariance matrices (from RTS smoother), laid out like
        ``covariance_est``.
    covariance_consider : list of np.ndarray, optional
        Consider covariance matrices ``[[Pc, Pxc], [Pxc^T, Pcc]]``, with
        ``Pc = Pxx + Sxc Pcc Sxc^T`` the estimated states' covariance inflated
        by the considered states' uncertainty and ``Pxc = Sxc Pcc``.
    covariance_consider_smooth : list of np.ndarray, optional
        Smoothed consider covariance matrices, ``None`` rows on legs without
        considered states.
    covariance_states : list of np.ndarray, optional
        With stochastic batches (:attr:`FilterSettings.stochastic_batches`),
        the full-state indices each covariance row covers: the states the
        filter carried at that epoch and the considered ones. ``None`` when
        every row covers its leg's full state. :meth:`covariance_at` lays a
        row over the full state.
    covariance_fill, covariance_fill_smooth : list of np.ndarray, optional
        The filtered and smoothed variances of the states a row does not
        cover (NaN at those it does).
    covariance_epoch, covariance_consider_epoch : list of np.ndarray, optional
        Per leg (one entry on a single arc), the full covariance a batch
        filter's (LSB, SRIFB) history rows of that leg are mapped from, laid
        out like ``covariance_est`` and ``covariance_consider``: the row at
        :math:`t` is :math:`\Phi(t) P \Phi(t)^T` with the leg's STM. A leg
        without considered states has ``None`` in
        ``covariance_consider_epoch``. With stochastic batches the rows do not
        hold it all, so :meth:`propagate_covariance` and the epoch solution
        map this instead. ``None`` for other filters.
    prefits : list, optional
        Pre-fit measurement residuals.
    postfits : list, optional
        Post-fit measurement residuals.
    postfits_smoother : list, optional
        Post-fit residuals for smoothed solution.
    uq_metrics : dict, optional
        Uncertainty quantification metrics (mean, std, skewness, kurtosis, etc.).
    debug : dict, optional
        Debug quantities (Kalman gains, innovation covariances, NIS).

    See Also
    --------
    scarabaeus.FilterOD : Base filter class that produces this solution.
    scarabaeus.OutputSettings : Controls which quantities are stored.

    Notes
    -----
    Storage of each quantity is controlled by the flags in the associated
    :class:`~scarabaeus.OutputSettings` instance.  Quantities not selected are
    left as ``None`` and not computed during the filter run.

    :meth:`save` and :meth:`create_JSON` write self-describing files: the
    metadata labels every state index (owner, SPICE ID, frame, units) and
    records the a priori state and covariance, the convergence test and the
    provenance; the solution blocks add the estimate at the initial epoch.
    Covariances are written either in full or as diagonals, never both.

    **Choosing a mapped solution.** State and covariance mapping use the same
    data-cutoff convention. For an existing ``solution`` and target
    :class:`~scarabaeus.EpochArray` called ``epochs``:

    .. code-block:: python

        # Filtered: each target uses measurements through that target time.
        filtered = solution.propagate_state_covariance(
            epochs, use_smoothed=False, lookback_s=0.0)

        # Rolling prediction: each target uses measurements through 14 days earlier.
        prediction_14d = solution.propagate_state_covariance(
            epochs, use_smoothed=False, lookback_s=14 * 86400.0)

        # Reconstruction: every target uses the final filter update.
        reconstructed = solution.propagate_state_covariance(
            epochs, use_smoothed=False, use_all_data=True)

    Each result is a list of ``(StateArray, covariance)`` pairs in requested
    epoch order. For covariance-only analyses, use
    :meth:`propagate_covariance` with the same cutoff keywords; such analyses
    do not store state deviations. Covariance rows follow the nominal state
    component order, and entry ``(i, j)`` has the product of component ``i``
    and ``j`` units.

    For a selected update at epoch :math:`r`, mapping to :math:`t` uses

    .. math::

        A(t,r) &= \Phi(t,t_0)\Phi(r,t_0)^{-1}, \\
        \hat x(t) &= x_{\mathrm{nom}}(t) + A(t,r)\delta x(r), \\
        P(t) &= A(t,r)P(r)A(t,r)^T.

    These are linearized mappings around the fitted nominal reference. They
    add no measurements or process noise. Reconstruction maps the final
    covariance; it is not a stochastic backward smoother. When coverage is
    insufficient or STM interpolation is rejected, mapping reintegrates the
    nominal reference on copies of the propagator. The correction is added
    once.

    The default ``lookback_s=None`` retains the older API convention: a
    continuous arc maps its final update inside/after the measurement arc and
    its first update before it. On a sequence, :meth:`propagate_state` maps a
    sequential filter's final update; batch and smoothed histories, whose rows
    already use all the data, and :meth:`propagate_covariance` map the last
    update at or before each target. Specify ``lookback_s=0.0, use_smoothed=False``
    for a causal filtered product. An explicit cutoff before the first update
    uses the prior; the prior covariance must be available. Simultaneous
    updates retain their order, and the last one at a cutoff is selected.

    Consider-augmented covariance is included by default when considered
    parameters are present, smoothed or filtered. A paired query requires both
    smoothed histories or neither, preventing mixed state and covariance
    products.

    Sequences use local leg STMs, with shared nodes assigned to the later leg.
    A correction selected on another leg is carried across each node in
    between as the filters carry it: forward through the definition change
    and the event, backward by undoing the event and recovering the states the
    earlier leg drops from its stored node solution.

    **Reading and saving results.** :meth:`estimated_trajectory` reads each
    measurement epoch's own update and requires an epoch match within one
    microsecond. Use :meth:`propagate_state` for arbitrary epochs. Sequence
    parameter results are grouped by leg and contain only the requested rows
    for each leg, in request order. :meth:`map_state_deviation_to_epoch` maps
    corrections to nominal initial epochs and returns one vector per sequence
    leg in either sequence mapping mode.

    :meth:`UQ_compute` uses normalized particle weights consistently for the
    mean, population covariance, intervals and effective sample size. Its
    covariance diagonal equals the squared reported standard deviations; this
    is not an unbiased sample covariance with an N-1 correction.

    :meth:`serialize` preserves the update timeline, component frame/units,
    residual epochs, sequence layout and multi-arc global results alongside
    stored arrays. :meth:`deserialize` can inspect and export those results
    without the original filter. Trajectory queries and propagation require
    reattaching the matching fitted filter, since the pickle does not embed
    its propagator or SPICE kernels.

    References
    ----------
    .. [1] Tapley, B. D., Schutz, B. E., & Born, G. H. (2004). *Statistical Orbit
       Determination*. Elsevier Academic Press. ISBN 978-0-12-683630-1.
    """

    class ElementConversionError(ValueError):
        """Raised when the estimate cannot be expressed in orbital elements —
        the body is not in the state vector, or its gravitational parameter is
        not available."""

    class DebugHistoryError(ValueError):
        """Raised when filter debug histories that pair up per measurement
        update differ in length."""

    class ReferenceSupersededError(ValueError):
        """Raised when the solution of an earlier iteration is asked for its
        reference at an epoch it did not keep.

        A later pass of the filter re-propagated the reference, and SPICE now
        answers for its bodies from the new trajectory, so the solution kept
        its own reference only at its own epochs (:meth:`_pin_reference`).
        :meth:`propagate_state` still gives its state at any epoch, integrating
        from the reference it was formed on."""

    class UncarriedStatesWarning(UserWarning):
        """Issued when a covariance mapped to another epoch needs the
        correlations of batches a filter with stochastic batches did not carry
        at the epoch of the row it maps (see
        :attr:`FilterSettings.stochastic_batches`): the result lays them
        uncorrelated with the other states, which the solution they belong to
        does not.

        Silence it with ``warnings.filterwarnings("ignore",
        category=SolutionOD.UncarriedStatesWarning)``.
        """

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        filter_obj: FilterOD,
        output_settings: Optional[OutputSettings] = None,
    ):
        """Initialize stored results and metadata from a filter.

        Parameters
        ----------
        filter_obj : FilterOD
            Filter whose available results and measurement epochs are read.
            The solution retains this object for subsequent trajectory queries.
        output_settings : OutputSettings or None, optional
            Quantities to retain. None uses ``filter_obj.settings.output`` when
            available, otherwise a new OutputSettings instance.

        Notes
        -----
        Initializes optional result attributes, captures initial frame/units,
        and calls :meth:`_store_solution_data`. Particle UQ and requested debug
        quantities may be computed during storage. The absolute state remains
        lazy, and construction does not run the orbit-determination filter.
        Stored filter arrays are not necessarily independent copies.
        """
        self._filter = filter_obj
        # The reference this solution is formed on is the filter's until a
        # later pass replaces it; the filter then has the solution keep it
        # (_pin_reference)
        self._pinned = None
        open_solutions = getattr(filter_obj, "_open_solutions", None)
        if isinstance(open_solutions, list):
            open_solutions.append(self)

        # Use filter's output settings if not provided
        if output_settings is None:
            if hasattr(filter_obj.settings, "output"):
                self.output_settings = filter_obj.settings.output
            else:
                self.output_settings = OutputSettings()
        else:
            self.output_settings = output_settings

        # Extract timestamps
        self.timestamps = self._extract_timestamps()

        # Frame + units of the estimated state, captured once here from the
        # filter's initial state vector. The filter runs on raw numbers and
        # never carries this metadata through the computation; it is recorded
        # at the start so the saved outputs can be labelled correctly.
        (self._state_frame, self._state_units,
         self._state_components) = self._capture_initial_frame_units()
        # Creation time, written as provenance by save()/create_JSON().
        self._created_utc = datetime.now(timezone.utc).isoformat()

        # Initialize all attributes to None
        self.deviation_est = None
        self.deviation_cumulative = None
        self._state_est_cache = None  # backing store for lazy state_est property
        self.deviation_smooth = None
        self.covariance_est = None
        self.covariance_smooth = None
        self.covariance_consider = None
        self.covariance_consider_smooth = None
        self.covariance_states = None
        self.covariance_fill = None
        self.covariance_fill_smooth = None
        self.covariance_epoch = None
        self.covariance_consider_epoch = None
        self.prefits = None
        self.postfits = None
        self.postfits_smoother = None
        # Per-entry epochs (TDB seconds) paralleling prefits/postfits, keyed by
        # dataset name: {dataset: [t2, ...]}. These are t2, the spacecraft time
        # of each observation, not the reception time t3. Captured from the
        # filter so serialized residuals can carry a time tag.
        self.prefit_epochs = None
        self.postfit_epochs = None
        self.postfit_epochs_smooth = None
        # What each dataset measures, keyed like the residuals:
        # {dataset: MeasurementDataSet.measurement_type} and {dataset: units}.
        # The residual plots group and label by these, never by a dataset name.
        self.dataset_types = None
        self.dataset_units = None
        # Epoch of every state-deviation / covariance row (= filter timeline grid,
        # measurements ∪ events). Longer than ``timestamps`` for sequences.
        self.timeline = None
        # Forward solution at each sequence node in the previous leg's definition
        # (sequential filters), used to map the final estimate back through it.
        self._node_deviations = None
        self._node_covariances = None
        self._node_informations = None
        self.uq_metrics = None
        self.debug = None
        # Multi-arc joint solution (set by MultiFilterOD.fit, which lists its keys)
        self.multi_arc_global: Optional[dict] = None

        # Store quantities based on output settings
        self._store_solution_data()

    # endregion Constructor #
    # -----------------------#

    # ----------------------#
    # region    Properties #
    # ----------------------#

    @property
    def filter(self) -> FilterOD:
        """The filter object used for orbit determination."""
        return self._filter

    @property
    def _reference_trajectory(self):
        """The reference trajectory this solution was formed on: the filter's,
        or the one it kept when a later pass replaced it
        (:meth:`_pin_reference`). ``None`` when the filter has none."""
        pinned = getattr(self, "_pinned", None)
        if pinned is not None:
            return pinned["trajectory"]
        return getattr(self.filter, "trajectory", None)

    @property
    def _reference_initial_state(self):
        """The reference initial state this solution was formed on
        (``propagator.full_state_vector``, the global layout of a sequence),
        kept as :attr:`_reference_trajectory` is. ``None`` when the filter has
        none."""
        pinned = getattr(self, "_pinned", None)
        if pinned is not None:
            return pinned["state"]
        return getattr(getattr(self.filter, "propagator", None), "full_state_vector", None)

    @property
    def _reference_legs(self):
        """The state model of each sequence leg (``filter.legs_model``) this
        solution was formed on, kept as :attr:`_reference_trajectory` is.
        ``None`` for a single arc."""
        pinned = getattr(self, "_pinned", None)
        if pinned is not None:
            return pinned["legs_model"]
        return getattr(self.filter, "legs_model", None)

    @property
    def n_epochs(self) -> int:
        """Number of epochs in the solution."""
        return len(self.timestamps)

    @property
    def n_states(self) -> int:
        """Number of states in the state vector (the full union for a sequence)."""
        # filter.n holds the width of the leg the filter last processed
        return getattr(self.filter, "n_global", self.filter.n)

    @property
    def is_covariance_analysis(self) -> bool:
        """Whether this is a covariance analysis."""
        return self.filter.covariance_analysis

    @property
    def state_est(self) -> Optional[np.ndarray]:
        """
        Absolute state estimate at each measurement epoch [n_epochs x n_states].

        Computed lazily on first access (reference nominal + deviation_est at each
        epoch via trajectory SPICE queries) and cached. Returns None if
        ``deviation_est`` is not available or the filter has no trajectory.
        """
        if self._state_est_cache is None and self.deviation_est is not None:
            self._state_est_cache = self._compute_state_est()
        return self._state_est_cache

    @state_est.setter
    def state_est(self, value) -> None:
        """Allow direct assignment (e.g. from deserialize)."""
        self._state_est_cache = value

    # endregion Properties #
    # ----------------------#

    # ----------------#
    # region Methods #
    # ----------------#

    def global_std_devs(self) -> np.ndarray:
        """
        Standard deviations of the combined global parameter estimate.

        Only meaningful when this solution was produced by ``MultiFilterOD.fit()``,
        which populates ``multi_arc_global`` with the combined covariance ``P_G``.

        Raises
        ------
        ValueError
            If ``multi_arc_global`` has not been set (single-arc solution).
        """
        if self.multi_arc_global is None:
            raise ValueError(
                "global_std_devs() is only available on solutions returned by "
                "MultiFilterOD.fit() (multi_arc_global is None)."
            )
        return np.sqrt(np.diag(self.multi_arc_global["P_G"]))

    def _extract_timestamps(self) -> np.ndarray:
        """Read spacecraft measurement epochs from the filter's measurement data.

        Returns
        -------
        ndarray
            TDB seconds returned by ``measurement_data.get_spacecraft_times()``,
            converted to a NumPy array without additional sorting or deduplication.

        Notes
        -----
        This is the measurement grid, not the deviation/covariance update grid.
        Sequence event epochs are provided separately by :meth:`_timeline_epochs`.
        """
        return np.array(self.filter.measurement_data.get_spacecraft_times())

    def _dataset_metadata(self):
        """Read what each dataset of the filter measures.

        Returns
        -------
        tuple of (dict or None, dict or None)
            ``{dataset name: measurement type}`` and ``{dataset name: units}``,
            keyed by ``MeasurementDataSet.set_name`` like the residuals. The
            type is the dataset's ``measurement_type`` tag, which
            :meth:`~scarabaeus.MeasurementRegistry.describe` turns into a
            label; the units are its ``units_label`` when it has one (``"RU"``),
            else its ``units``, as text, or ``None`` for a dataset without
            either. Both are ``None`` when the filter holds no datasets.
        """
        datasets = getattr(getattr(self.filter, "measurement_data", None), "datasets", None)
        if not datasets:
            return None, None
        types, units = {}, {}
        for dataset in datasets:
            types[dataset.set_name] = dataset.measurement_type
            label = dataset.units_label or dataset.units
            units[dataset.set_name] = None if label is None else str(label)
        return types, units

    # ---------------------------------------------------------------------
    # Sequence layout helpers
    #
    # The state-deviation and covariance histories are built over the filter
    # *timeline* (unique union of measurement and event epochs), which for a
    # sequence is longer than the measurement-only ``timestamps``. These helpers
    # attach an epoch and a leg index to every row, and describe each leg's state
    # layout, so the saved solution is self-describing for sequence runs.
    # ---------------------------------------------------------------------
    def _timeline_epochs(self) -> Optional[np.ndarray]:
        """Select the epoch grid used to index deviation and covariance rows.

        Returns
        -------
        ndarray or None
            Flattened floating-point TDB seconds, preserving stored row order
            and duplicate epochs. None means no nonempty grid is available.

        Notes
        -----
        Uses ``self.timeline`` when it is not None, otherwise the filter's
        ``timeline_times``. If that selected grid is empty or missing, falls
        back to measurement ``timestamps``. An explicitly empty solution timeline
        therefore also falls back to measurements. This helper neither sorts
        nor validates row counts; consumers must check alignment with histories.
        """
        tl = self.timeline if self.timeline is not None else getattr(
            self.filter, "timeline_times", None
        )
        if tl is not None and len(tl) > 0:
            return np.asarray(tl, dtype=float).ravel()
        if self.timestamps is not None and len(self.timestamps) > 0:
            return np.asarray(self.timestamps, dtype=float).ravel()
        return None

    def _leg_index_for_epoch(self, t: float) -> Optional[int]:
        """Return the leg index a timeline epoch ``t`` belongs to.

        Parameters
        ----------
        t : float
            Epoch in TDB seconds.

        Returns
        -------
        int or None
            Zero-based index into ``filter.legs_epochs``. The later leg wins
            at shared boundaries or overlaps. Epochs at/after the final leg end
            map to the final leg. None is returned if legs are absent, t is
            before the first leg, or t falls in an uncovered interior gap.

        Notes
        -----
        Membership uses each leg's first and last stored epochs as an inclusive
        span, not exact membership in its sampling grid. Comparisons are exact;
        no relative tolerance is applied to large TDB timestamps.
        """
        legs = getattr(self.filter, "legs_epochs", None)
        if not legs:
            return None
        nlegs = len(legs)
        for i in reversed(range(nlegs)):
            leg = legs[i]
            leg_arr = np.asarray(leg, dtype=float).ravel()
            if leg_arr.size == 0:
                continue
            t0, t1 = leg_arr[0], leg_arr[-1]
            if t0 <= t <= t1:
                return i
        # Epoch at/after the final leg end, or otherwise unmatched.
        last = np.asarray(legs[-1], dtype=float).ravel()
        if last.size and t >= last[-1]:
            return nlegs - 1
        return None

    def _deviation_history(self, use_smoothed=True):
        """Return deviation rows aligned with a validated, sorted timeline.

        Parameters
        ----------
        use_smoothed : bool, optional
            Select a nonempty smoothed history when True; otherwise, or when
            smoothing is unavailable, select the filtered history. Defaults
            to ``True``.

        Returns
        -------
        timeline : ndarray, shape (n_updates,)
            Ascending TDB seconds, retaining event rows and simultaneous updates.
        deviations : list of ndarray
            Flattened corrections in timeline order and nominal component units.
            Sequence rows can have padding for shorter state definitions.
        smoothing : bool
            Whether the selected history contains smoothed corrections.

        Raises
        ------
        ValueError
            If the history is absent/empty, row counts differ, or epochs are
            nonfinite.

        Notes
        -----
        Sorting is stable: simultaneous rows keep their filter order, so callers
        can select the last update. Stored histories are not reordered in place.
        """
        smoothing = (use_smoothed and self.deviation_smooth is not None
                     and len(self.deviation_smooth) > 0)
        source = self.deviation_smooth if smoothing else self.deviation_est
        if source is None or len(source) == 0:
            raise ValueError("No state deviation history available.")
        timeline = self._timeline_epochs()
        if timeline is None or len(timeline) != len(source):
            raise ValueError("State deviation history and filter timeline lengths differ.")
        if not np.isfinite(timeline).all():
            raise ValueError("State deviation history epochs must be finite.")
        order = np.argsort(timeline, kind="stable")
        return timeline[order], [np.asarray(source[i], float).ravel() for i in order], smoothing

    @staticmethod
    def _matching_epoch_index(timeline, t):
        """Match a stored epoch to microsecond precision.

        Parameters
        ----------
        timeline : ndarray, shape (n_updates,)
            Finite TDB seconds; sorting is not required.
        t : float
            Requested epoch in TDB seconds.

        Returns
        -------
        int
            Closest stored epoch's index. If several rows share that exact
            stored time, return the last row in their original order.

        Raises
        ------
        ValueError
            If the timeline is empty or no epoch is within 1e-6 seconds.

        Notes
        -----
        This selects a row without propagating its correction. Callers evaluate
        the nominal state at the matched stored time, not at a nearby input time.
        """
        distances = np.abs(timeline - t)
        if (len(distances) == 0 or not np.isfinite(distances).all()
                or distances.min() > 1e-6):
            raise ValueError(f"Epoch {t} does not match a stored filter epoch.")
        nearest = int(np.argmin(distances))
        return int(np.flatnonzero(timeline == timeline[nearest])[-1])

    def _reference_model(self, leg=None):
        """Select the nominal initial state for an arc or sequence leg.

        Parameters
        ----------
        leg : int or None, optional
            Zero-based continuous-leg index, excluding event nodes. None selects
            the continuous arc's ``propagator.full_state_vector``. Defaults to
            ``None``.

        Returns
        -------
        StateArray
            Initial state with its actual epoch, component order, owners, units
            and frames. This references the filter's model; copy before editing.
        """
        if leg is not None:
            return self._reference_legs[leg]
        return self._reference_initial_state

    def _integrate_reference(self, times, leg=None):
        """Sample the nominal state and STMs without changing the fitted propagator.

        Parameters
        ----------
        times : iterable of float
            Sample epochs in TDB seconds; order and duplicates do not matter.
        leg : int or None, optional
            Zero-based sequence leg, or None for a continuous arc. A leg is
            extended with its own dynamics, without executing sequence events.
            Defaults to ``None``.

        Returns
        -------
        stms : dict of float to ndarray
            STMs at requested times and the nominal initial epoch, referenced
            to that initial epoch with identity STM0.
        states : dict of float to StateArray
            Uncorrected nominal states at the same epochs, retaining the selected
            model's component layout, units and frames.

        Raises
        ------
        ValueError
            If sequence propagators cannot be matched to their leg models.
            Integration and sampling failures also propagate to the caller.

        Notes
        -----
        Every matrix is integrated from the actual initial state epoch. Both
        sides of that epoch use separate copies, so mixed forward/backward
        requests share the same reference and never apply a correction twice.
        """
        from copy import deepcopy
        from scarabaeus import Trajectory

        model = self._reference_model(leg)
        propagator = self.filter.propagator
        if leg is not None:
            sequence = self._reference_trajectory.sequence_definition
            # Nodes and impulsive burns hold a propagator too; legs_model keeps
            # only the StateArray models, so pair each leg with its own.
            propagators = [p for m, p in zip(sequence.models, sequence.props)
                           if isinstance(m, StateArray) and isinstance(p, Propagator)]
            if len(propagators) != len(self._reference_legs):
                raise ValueError("Sequence leg propagators do not match its state models.")
            propagator = propagators[leg]
            # A leg starts from the state the sequence carried across its node,
            # not from its model's values (a template after the first leg).
            leg_start = float(np.asarray(self.filter.legs_epochs[leg], float).ravel()[0])
            model = self._nominal_state(leg_start, leg)
        epoch0 = float(np.asarray(model.epoch.et).ravel()[0])
        identity = np.eye(model.size)
        stms, states = {epoch0: identity}, {epoch0: deepcopy(model)}
        for backward in (True, False):
            targets = sorted(set(float(t) for t in times
                                 if (t < epoch0 if backward else t > epoch0)))
            if not targets:
                continue
            grid = np.unique(np.r_[epoch0, targets])
            prop = deepcopy(propagator)
            prop.reinitialize(
                state_vector=deepcopy(model),
                tspan=EpochArray(grid[::-1] if backward else grid, sys="TDB"),
                backward=backward, propagate_STM=True, STM0=identity.copy(),
            )
            prop.propagate(display_progress=False)
            sampled = prop.propagated_state_array
            trajectory = Trajectory(state_array=sampled)
            # Structured history kept factored, not rebuilt dense
            trajectory.add_STMs(
                prop.STM if prop.structured_STM is None else prop.structured_STM,
                timestamps=sampled.epoch,
            )
            for t in targets:
                stms[t] = np.asarray(trajectory.get_STM(epoch=t), float)
                states[t] = sampled.get_state_at_epoch(EpochArray(t, sys="TDB"))
        return stms, states

    def _nominal_state(self, t, leg=None):
        """Read all nominal components in their original state-vector order.

        Parameters
        ----------
        t : float
            Requested epoch in TDB seconds.
        leg : int or None, optional
            Zero-based sequence leg, or None for a continuous arc. Defaults
            to ``None``.

        Returns
        -------
        StateArray
            Single-epoch uncorrected state with original component owners,
            units, frames and estimation/dynamics modes.

        Raises
        ------
        ValueError
            If a primary-body query cannot represent the full state, nominal
            parameters are missing, or parameter dimensions disagree. Messages
            containing ``Cannot extrapolate`` request integration fallback in
            :meth:`propagate_state`. Other trajectory query failures propagate.

        Notes
        -----
        Exact stored samples contain all bodies. Otherwise a single-body query
        provides Cartesian coordinates, converted to the model's units, and
        nominal parameters. Multiple-body states require integration when the
        requested epoch has no exact stored sample. Once a later iteration has
        replaced the reference (:meth:`_pin_reference`), the values the
        solution kept at its own epochs answer, and any other epoch requires
        integration.
        """
        trajectory = self._reference_trajectory
        sampled = getattr(trajectory, "_state_array", None)
        if sampled is not None and leg is None:
            et = np.asarray(sampled.epoch.et, float).ravel()
            indices = np.flatnonzero(et == t)
            if len(indices):
                epoch = (sampled.epoch if np.ndim(sampled.epoch.et) == 0 else
                         sampled.epoch[int(indices[0])])
                return sampled.get_state_at_epoch(epoch)
        model = self._reference_model(leg)
        if getattr(self, "_pinned", None) is not None:
            # A later iteration replaced the reference and SPICE answers for
            # its bodies from the new one: the values this solution kept at its
            # own epochs, and integration (propagate_state) anywhere else
            try:
                kept = self._reference_values([t], list(model.state), leg)
            except SolutionOD.ReferenceSupersededError as error:
                raise ValueError(
                    f"Cannot extrapolate the reference this solution was formed on to "
                    f"{t}: a later iteration replaced it."
                ) from error
            components = [
                (name, size, est, dyn, owner, ArrayWFrame(ArrayWUnits(
                    np.asarray(values[0], dtype=float).ravel(), template.quantity.units),
                    template.frame))
                for (name, size, est, dyn, owner, template), values in zip(model.state, kept)
            ]
            return StateArray(EpochArray(t, sys="TDB"), model.origin,
                              StateDefinition.from_components(components))
        if sum(entry[0] == "position" for entry in model.state) != 1:
            # Trajectory.get_state exposes only its primary body's Cartesian
            # state. Integrate all bodies together rather than duplicating it.
            raise ValueError("Cannot extrapolate the full state from a primary-body query.")
        nominal = trajectory.get_state(
            epoch_input=EpochArray(t, sys="TDB"), idx_leg_input=leg)
        # The trajectory's parameters at t (a ParameterHistory), by name and
        # owner; a parameter it does not carry keeps the reference state's value
        parameters = nominal.get("parameters")
        components = []
        for name, size, est, dyn, owner, template in model.state:
            if name in ("position", "velocity"):
                values = nominal[name].convert_to(template.quantity.units).values
            elif parameters is not None and (name, owner) in parameters:
                value = parameters[name, owner]
                value = getattr(value, "quantity", value)
                if template.quantity.units is not None and value.units is not None:
                    value = value.convert_to(template.quantity.units)
                values = np.asarray(value.values, float).ravel()[:size]
            else:
                values = np.asarray(template.quantity.values, float).ravel()[:size]
            if len(values) != size:
                raise ValueError("Nominal parameter vector does not match the state definition.")
            components.append((name, size, est, dyn, owner, ArrayWFrame(
                ArrayWUnits(np.asarray(values).ravel(), template.quantity.units), template.frame)))
        return StateArray(EpochArray(t, sys="TDB"), model.origin,
                          StateDefinition.from_components(components))

    @staticmethod
    def _correct_state(nominal, deviation):
        """Add one correction, retaining each component's owner, units and frame.

        Parameters
        ----------
        nominal : StateArray
            Uncorrected state at a single epoch.
        deviation : array_like, shape (nominal.size,)
            Additive correction in nominal component order, units and frames.
            Remove sequence storage padding before calling this helper.

        Returns
        -------
        StateArray
            Corrected state at the same epoch with all component metadata
            preserved. Neither input is modified.

        Raises
        ------
        ValueError
            If the correction dimension differs from the nominal state size.
        """
        deviation = np.asarray(deviation, float).ravel()
        if len(deviation) != nominal.size:
            raise ValueError("State deviation size does not match the nominal state.")
        components, offset = [], 0
        for name, size, est, dyn, owner, template in nominal.state:
            values = np.asarray(template.quantity.values).ravel() + deviation[offset:offset + size]
            components.append((name, size, est, dyn, owner, ArrayWFrame(
                ArrayWUnits(values, template.quantity.units), template.frame)))
            offset += size
        return StateArray(nominal.epoch, nominal.origin,
                          StateDefinition.from_components(components))

    def _in_given_frames(self, state: StateArray, covariance=None, epoch=None) -> tuple:
        """Express a state and its covariance in the frames and units it was given in.

        The filters work in the base frame and the units the state is
        integrated in (km and km/s, and
        :attr:`~scarabaeus.StateDefinition.MODEL_UNITS`), so every state and
        covariance this solution maps is in them. This takes one back to the
        frames and units the filter's state was given in
        (:meth:`FilterOD._given_frames_units`), as
        :class:`~scarabaeus.Propagator` gives back its states
        (``convert_to_original_frame``): each body's position and velocity go
        to their frame together (:meth:`~scarabaeus.StateArray.convert_components_frames`),
        so a rotating frame gets the rotation term in the velocity, then each
        component goes to its units.

        The covariance goes through the same transformation,
        :math:`P' = S J P J^T S`, with :math:`J` the Jacobian of the frame
        change at the state's epoch
        (:meth:`~scarabaeus.StateArray.frame_change_jacobian`) and
        :math:`S` the diagonal of each component's unit conversion factor.
        NaN rows and columns (states a row does not carry) stay NaN.

        Parameters
        ----------
        state : StateArray
            Single-epoch state, in the frames and units it is integrated in.
        covariance : array_like, optional
            Its covariance, in the same component order.
        epoch : EpochArray, optional
            The state's epoch in the time system to give it in, e.g. the one
            it was asked for in. Defaults to the state's own epoch.

        Returns
        -------
        tuple of (StateArray, ndarray or None)
            The state and its covariance (``None`` when none was given) in
            the frames and units the state was given in. A component the
            filter was not given keeps its frame and units.
        """
        t = float(np.asarray(state.epoch.et, dtype=float).ravel()[0])
        leg = (self._leg_index_for_epoch(t)
               if getattr(self.filter, "flag_sequence", False) else None)
        given = self.filter._given_frames_units(leg)
        components = list(state.state)
        frames, units = [], []
        for name, _, _, _, owner, value in components:
            frame, unit = given.get((name, StateArray._owner_key(owner)),
                                    (value.frame, value.quantity.units))
            frames.append(frame)
            units.append(unit)

        framed = StateArray.convert_components_frames(components, frames, state.epoch, state.origin)
        converted = Propagator._components_in_units(framed, lambda i, _name: units[i])
        out = StateArray(state.epoch if epoch is None else epoch, state.origin,
                         StateDefinition.from_components(converted))
        if covariance is None:
            return out, None

        P = np.atleast_2d(np.asarray(covariance, dtype=float))
        J = StateArray.frame_change_jacobian(components, frames, t, state.origin)
        missing = ~np.isfinite(P)
        P = J @ np.where(missing, 0.0, P) @ J.T
        P[missing] = np.nan

        scale = []
        for (_, size, _, _, _, value), unit in zip(components, units):
            factor = 1.0
            if unit is not None and value.quantity.units is not None and unit != value.quantity.units:
                factor = float(np.ravel(ArrayWUnits.values_in(
                    ArrayWUnits(1.0, value.quantity.units), unit))[0])
            scale.extend([factor] * int(size))
        scale = np.asarray(scale, dtype=float)
        return out, P * np.outer(scale, scale)

    def _state_layout_at(self, t: float) -> StateArray:
        """The filter's state layout at ``t``, with ``t`` as its epoch.

        Gives the components, owners, integrated frames and units, and origin
        of what the solution maps to ``t`` (on a sequence, those of the leg
        ``t`` falls in); the values are the nominal ones of the leg's start.
        """
        template = self._state_template(None, t)
        return StateArray(EpochArray(float(t), sys="TDB"), template.origin,
                          StateDefinition.from_components(list(template.state)))

    def _legs_metadata(self) -> Optional[List[Dict]]:
        """Describe each sequence leg's epoch span and state-vector columns.

        Returns
        -------
        list of dict or None
            One entry per ``filter.legs_model``, in leg order, with ``index``,
            ``epoch_start``/``epoch_end`` in TDB seconds, ``n_states`` and a
            ``components`` list in the schema of :meth:`_components_metadata`.
            None means leg models or epoch grids are unavailable.

        Notes
        -----
        Column offsets restart at zero for each leg and exclude storage padding
        from wider legs. An unreadable model state yields an empty component
        list and zero size; a missing epoch grid yields None bounds. The result
        describes layouts without copying the propagated state histories.
        """
        legs_model = self._reference_legs
        legs_epochs = getattr(self.filter, "legs_epochs", None)
        if not legs_model or not legs_epochs:
            return None

        out = []
        for i, model in enumerate(legs_model):
            try:
                state_def = model.state
            except Exception:
                state_def = []

            components = self._components_metadata(state_def)
            cursor = components[-1]["index_end"] if components else 0

            leg_arr = (
                np.asarray(legs_epochs[i], dtype=float).ravel()
                if i < len(legs_epochs)
                else np.array([])
            )
            out.append(
                {
                    "index": i,
                    "epoch_start": float(leg_arr[0]) if leg_arr.size else None,
                    "epoch_end": float(leg_arr[-1]) if leg_arr.size else None,
                    "n_states": cursor,
                    "components": components,
                }
            )
        return out

    def _sequence_extras(self) -> Dict:
        """Assemble timeline and sequence-layout fields for serialization.

        Returns
        -------
        dict
            Available fields among ``timeline_epochs``, ``events_epochs``,
            ``leg_index`` and ``legs``. Epochs are lists of TDB seconds;
            ``leg_index`` parallels timeline rows and may contain None for
            uncovered epochs. ``legs`` uses :meth:`_legs_metadata`'s schema.

        Notes
        -----
        Starts with a shallow copy of metadata retained during deserialization.
        A current timeline replaces its saved counterpart. Event and leg fields
        are refreshed only when the filter exposes nonempty event epochs, so
        saved layout metadata remains usable without an attached live filter.
        This helper constructs a dictionary; it does not write a file.
        """
        extras: Dict = dict(getattr(self, "_saved_sequence_extras", {}))

        timeline = self._timeline_epochs()
        if timeline is not None:
            extras["timeline_epochs"] = [float(t) for t in timeline]

        events = getattr(self.filter, "events_epochs", None)
        if events is not None and len(events) > 0:
            extras["events_epochs"] = [
                float(e) for e in np.asarray(events, dtype=float).ravel()
            ]
            if timeline is not None:
                extras["leg_index"] = [
                    self._leg_index_for_epoch(float(t)) for t in timeline
                ]
            legs_meta = self._legs_metadata()
            if legs_meta is not None:
                extras["legs"] = legs_meta

        return extras

    @staticmethod
    def _components_metadata(state_def) -> List[Dict]:
        """Describe each component of a state definition, in state order.

        Parameters
        ----------
        state_def : iterable of tuple
            Entries ``(name, dim, estimation, dynamics, owner, value)`` of a
            ``StateDefinition`` (``StateArray.state``); trailing fields may be
            missing.

        Returns
        -------
        list of dict
            One dict per component with ``name``, ``dim``, ``estimation``,
            ``dynamics``, the owning body's ``owner`` name and ``spice_id``, the
            ``frame`` name, ``units`` (``Units.to_dict()``) and zero-based
            ``index_start``/``index_end`` (end exclusive) into the state vector.
            Fields the entry does not provide are None.

        Notes
        -----
        Labels only: values are not read, converted or copied.
        """
        components = []
        cursor = 0
        for entry in state_def:
            dim = int(entry[1])
            owner = entry[4] if len(entry) > 4 else None
            value = entry[5] if len(entry) > 5 else None
            units = getattr(getattr(value, "quantity", None), "units", None)
            components.append(
                {
                    "name": entry[0],
                    "dim": dim,
                    "estimation": entry[2] if len(entry) > 2 else None,
                    "dynamics": entry[3] if len(entry) > 3 else None,
                    "owner": getattr(owner, "name", None),
                    "spice_id": getattr(owner, "spice_id", None),
                    "frame": getattr(getattr(value, "frame", None), "name", None),
                    "units": units.to_dict() if hasattr(units, "to_dict") else None,
                    "index_start": cursor,
                    "index_end": cursor + dim,
                }
            )
            cursor += dim
        return components

    @staticmethod
    def _state_labels(components: List[Dict]) -> List[str]:
        """Name every state-vector index, e.g. ``"Sat.position[0] [km]"``.

        Parameters
        ----------
        components : list of dict
            Component descriptions as returned by :meth:`_components_metadata`.

        Returns
        -------
        list of str
            One label per state index: owner (when known), component name,
            element index (for components of dimension > 1) and units name
            (when known).
        """
        labels = []
        for c in components:
            owner = f"{c['owner']}." if c.get("owner") else ""
            units = (c.get("units") or {}).get("name")
            units = f" [{units}]" if units else ""
            for k in range(c["dim"]):
                element = f"[{k}]" if c["dim"] > 1 else ""
                labels.append(f"{owner}{c['name']}{element}{units}")
        return labels

    @staticmethod
    def _series_alignment(d: Dict) -> Dict:
        """Map each per-epoch array in a solution dict to its timestamp axis.

        Inspects the arrays actually present in the serialized solution ``d`` and,
        by matching row counts, records for each one the timestamp field that
        indexes it (``"timestamps"`` = measurement grid, ``"timeline_epochs"`` =
        deviation/covariance grid = measurements and event nodes) together with its
        length. Matching is based on lengths, not on the physical meaning of
        each row or a comparison of individual epoch values.

        Parameters
        ----------
        d : dict
            A serialized solution dict (as built by :meth:`create_JSON` or the
            per-iteration writer in :meth:`save`).

        Returns
        -------
        dict
            ``{array_name: {"n_rows": int, "timestamps": <field name or None>}}``
            for every recognised per-epoch array present in ``d``.

        Notes
        -----
        Only list-valued fields are inspected. ``timeline_epochs`` takes
        precedence over ``timestamps`` when both lengths match; None marks a
        series whose row count matches neither axis. The input is not modified.
        """
        # Candidate timestamp axes, longest first so an exact-length match prefers
        # the most specific axis when the two happen to be equal length.
        axes = {
            name: len(d[name])
            for name in ("timeline_epochs", "timestamps")
            if isinstance(d.get(name), list)
        }
        series = (
            "state_estimated",
            "deviation_estimated",
            "deviation_cumulative",
            "deviation_smoothed",
            "covariance_diagonals",
            "covariance_smooth_diagonals",
            "covariance_consider_diagonals",
            "covariance_consider_smooth_diagonals",
            "covariance_full",
            "covariance_smooth_full",
            "covariance_consider_full",
            "covariance_consider_smooth_full",
            "leg_index",
            "nis_statistics",
        )
        alignment = {}
        for name in series:
            arr = d.get(name)
            if not isinstance(arr, list):
                continue
            n = len(arr)
            match = next((ax for ax, ln in axes.items() if ln == n), None)
            alignment[name] = {"n_rows": n, "timestamps": match}
        return alignment

    @staticmethod
    def _has_consider_rows(rows) -> bool:
        """
        Whether a consider covariance history holds any covariance.

        A sequence may consider states on some legs only, its rows being
        ``None`` elsewhere, while the filter's ``has_consider`` is its last
        leg's.

        Parameters
        ----------
        rows : list of (numpy.ndarray or None) or None
            Consider covariance history, one entry per timeline epoch.

        Returns
        -------
        bool
            Whether any entry of ``rows`` is a covariance.
        """
        return rows is not None and any(P is not None for P in rows)

    def _store_solution_data(self) -> None:
        """
        Populate solution attributes from available filter results.

        Returns
        -------
        None
            Updates this solution in place according to ``output_settings``.

        Notes
        -----
        Covariance-analysis mode stores selected covariance histories and the
        update timeline, then returns without deviations, residuals or UQ.
        Full-filter mode also retains selected deviations, cumulative deviations,
        residuals and their epochs, and smoothed quantities. Ragged deviation
        rows are right-padded with zeros to the widest state definition.

        Particle data triggers :meth:`UQ_compute`, and debug flags trigger
        :meth:`_collect_debug_data`. Absolute states are left for lazy evaluation
        through ``state_est``. Available arrays may be retained by reference;
        this is not a deep snapshot of the filter. Disabled or unavailable
        quantities are not cleared when this helper is called again.
        """
        # The states each covariance row covers, with stochastic batches
        self.covariance_states = getattr(self.filter, "covariance_states", None)
        self.covariance_fill = getattr(self.filter, "covariance_fill", None)
        self.covariance_fill_smooth = getattr(self.filter, "smoothed_covariance_fill", None)
        # A batch filter's full covariance at its epoch
        self.covariance_epoch = getattr(self.filter, "covariance_epoch", None)
        self.covariance_consider_epoch = getattr(self.filter, "covariance_consider_epoch", None)

        # Covariance analysis mode: only covariances
        if self.is_covariance_analysis:
            if self.output_settings.save_covariance_history:
                self.covariance_est = self.filter.covariance_history
            if (self.output_settings.save_consider_covariance_history
                    and self._has_consider_rows(
                        getattr(self.filter, "covariance_consider_history", None))):
                self.covariance_consider = self.filter.covariance_consider_history
            # Smoothed covariances (the smoother leaves no deviation here)
            if self.output_settings.save_smoothed_solution:
                if hasattr(self.filter, "smoothed_covariance"):
                    self.covariance_smooth = self.filter.smoothed_covariance
                if (self.output_settings.save_consider_covariance_history
                        and self._has_consider_rows(
                            getattr(self.filter, "smoothed_covariance_consider", None))):
                    self.covariance_consider_smooth = (
                        self.filter.smoothed_covariance_consider
                    )
            self.timeline = getattr(self.filter, "timeline_times", None)
            return

        # Full filter mode: store based on settings

        # Estimated state deviations
        if self.output_settings.save_state_deviation_history:
            if hasattr(self.filter, "state_deviation_history"):
                hist = self.filter.state_deviation_history

                # Fast path: already a numeric ndarray
                if isinstance(hist, np.ndarray) and hist.dtype != object:
                    self.deviation_est = np.atleast_2d(hist)
                else:
                    rows = [np.asarray(x).ravel() for x in hist]
                    widths = np.array([r.size for r in rows], dtype=int)

                    w_max = int(widths.max()) if widths.size else 0

                    # If all same, stack normally
                    if widths.size == 0:
                        self.deviation_est = np.zeros((0, 0), dtype=float)
                    elif np.all(widths == w_max):
                        self.deviation_est = np.vstack(rows).astype(float, copy=False)
                    else:
                        # Right-pad (left-aligned) with zeros: [x0..xk, 0..0]
                        dev = np.zeros((len(rows), w_max), dtype=float)
                        for i, r in enumerate(rows):
                            if r.size:
                                dev[i, : r.size] = r
                        self.deviation_est = dev

        # Cumulative deviation wrt first reference (across all iterations): the
        # deviation earlier iterations applied to the reference, plus this one.
        # Rows are paired by epoch, since the filter epochs move between passes.
        if self.deviation_est is not None:
            self.deviation_cumulative = self.deviation_est.copy()
            applied = getattr(self.filter, "_cumulative_deviation", None)
            if applied is not None:
                self.deviation_cumulative = FilterOD._accumulate_deviation(
                    np.atleast_2d(np.asarray(applied, dtype=float)),
                    getattr(self.filter, "_cumulative_epochs", None),
                    self.deviation_est,
                    np.asarray(getattr(self.filter, "timeline_times", []), dtype=float),
                )
            # state_est is computed lazily on first access via the property

        # Estimated covariances
        if self.output_settings.save_covariance_history:
            if hasattr(self.filter, "covariance_history"):
                self.covariance_est = self.filter.covariance_history

        # Filter timeline (epoch of every deviation/covariance row)
        self.timeline = getattr(self.filter, "timeline_times", None)

        # Forward node solutions of this pass (rebuilt by every filter run)
        self._node_deviations = getattr(self.filter, "_node_deviations", None)
        self._node_covariances = getattr(self.filter, "_node_covariances", None)
        self._node_informations = getattr(self.filter, "_node_informations", None)

        # What each dataset measures (type tag and units), for the residual plots
        self.dataset_types, self.dataset_units = self._dataset_metadata()

        # Pre-fit residuals
        if self.output_settings.save_prefit_residuals:
            if hasattr(self.filter, "prefit_residuals"):
                self.prefits = self.filter.prefit_residuals
                self.prefit_epochs = getattr(self.filter, "prefit_epochs", None)

        # Post-fit residuals
        if self.output_settings.save_postfit_residuals:
            if hasattr(self.filter, "postfit_residuals"):
                self.postfits = self.filter.postfit_residuals
                self.postfit_epochs = getattr(self.filter, "postfit_epochs", None)

        # Consider covariances
        if self.output_settings.save_consider_covariance_history and self._has_consider_rows(
            getattr(self.filter, "covariance_consider_history", None)
        ):
            self.covariance_consider = self.filter.covariance_consider_history

        # Smoothed solution
        if self.output_settings.save_smoothed_solution:
            if hasattr(self.filter, "smoothed_state_deviation"):
                _ssd = self.filter.smoothed_state_deviation
                if _ssd is not None and len(_ssd) > 0:
                    rows = [np.asarray(row, float).ravel() for row in _ssd]
                    width = max(len(row) for row in rows)
                    self.deviation_smooth = np.zeros((len(rows), width))
                    for i, row in enumerate(rows):
                        self.deviation_smooth[i, :len(row)] = row
            if hasattr(self.filter, "smoothed_covariance"):
                self.covariance_smooth = self.filter.smoothed_covariance
            if self.output_settings.save_consider_covariance_history and self._has_consider_rows(
                getattr(self.filter, "smoothed_covariance_consider", None)
            ):
                self.covariance_consider_smooth = self.filter.smoothed_covariance_consider
            if hasattr(self.filter, "postfit_residuals_smooth"):
                self.postfits_smoother = self.filter.postfit_residuals_smooth
                self.postfit_epochs_smooth = getattr(
                    self.filter, "postfit_epochs_smooth", None
                )

        # UQ metrics (always for particle filters)
        if hasattr(self.filter, "particles"):
            self.uq_metrics = self.UQ_compute()

        # Debug data
        if any(
            [
                self.output_settings.save_kalman_gains,
                self.output_settings.save_innovation_covariances,
                self.output_settings.save_nis_statistics,
            ]
        ):
            self.debug = self._collect_debug_data()

    def covariance_at(self, index: int, smoothed: bool = False, consider: bool = False):
        """
        A covariance of the per-epoch history over its leg's full state.

        With stochastic batches (:attr:`FilterSettings.stochastic_batches`) a
        row holds only the states the filter carried at its epoch and the
        considered ones; the others are laid on the diagonal at their
        variance (:attr:`covariance_fill`, :attr:`covariance_fill_smooth`),
        uncorrelated (:meth:`FilterOD.expand_history_covariance`). Other rows
        are returned as stored.

        Parameters
        ----------
        index : int
            Row of the history (filter timeline index).
        smoothed : bool, optional
            Read the smoothed history. Default False.
        consider : bool, optional
            Read the consider-augmented history. Default False.

        Returns
        -------
        numpy.ndarray or None
            ``None`` when the row is (no considered states on its leg).
        """
        # Pick the history, then lay the row out
        if consider:
            rows = self.covariance_consider_smooth if smoothed else self.covariance_consider
        else:
            rows = self.covariance_smooth if smoothed else self.covariance_est
        return self._full_history_covariance(rows, index, smoothed)

    def _full_history_covariance(self, rows, index: int, smoothed: bool = False):
        """Row ``index`` of the covariance history ``rows`` (filtered, or
        smoothed with ``smoothed``) over its leg's full state; see
        :meth:`covariance_at`."""
        P = rows[index]
        states = getattr(self, "covariance_states", None)
        # Already full (no stochastic batches) or no row
        if P is None or states is None or states[index] is None:
            return P
        # Same states either way; the fill differs (filtered vs smoothed)
        fills = self.covariance_fill_smooth if smoothed else self.covariance_fill
        return FilterOD.expand_history_covariance(P, states[index], fills[index])

    def _uncarried_states(self, index: int, t_row: float, t_to: float,
                          smoothed: bool = False, include_row: bool = False) -> np.ndarray:
        """
        The states a covariance row does not hold that mapping it moves.

        With stochastic batches (:attr:`FilterSettings.stochastic_batches`) a
        row holds only the states the filter carried at its epoch, and
        :meth:`covariance_at` lays the others uncorrelated. Mapped with the
        STMs to another epoch, the row moves every batch acting between the
        two epochs, and a moved batch needs its correlations with the other
        states, which the row does not have. The exception is a causal row (an
        unsmoothed sequential filter's) and a batch it has not taken in yet:
        no measurement has reached the batch, so it is uncorrelated. Single
        arc only.

        Parameters
        ----------
        index : int
            Row of the history.
        t_row, t_to : float
            Epoch of the row and epoch it is mapped to, TDB seconds.
        smoothed : bool, optional
            Whether the row is smoothed. Default False.
        include_row : bool, optional
            Also give the states the row lays uncorrelated whose solution is
            correlated, moved or not. Default False.

        Returns
        -------
        numpy.ndarray
            Sorted full-state indices of those states; empty when the mapped
            row is exact.
        """
        states = getattr(self, "covariance_states", None)
        if states is None or states[index] is None:
            return np.zeros(0, dtype=int)
        lo, hi = min(t_row, t_to), max(t_row, t_to)
        # The row itself, not mapped
        if lo == hi and not include_row:
            return np.zeros(0, dtype=int)
        held = {int(i) for i in np.asarray(states[index]).ravel()}
        # Smoothed and batch filter rows hold all the data
        causal = not (smoothed or getattr(self.filter, "_maps_back_sequence", False))
        found = set()
        for a0, a1, cols in self._reference_trajectory.batch_windows() or ():
            # Batches a causal row has not taken in yet
            if causal and a0 >= t_row:
                continue
            # Arcs outside the span move nothing
            if not include_row and (a1 <= lo or a0 >= hi):
                continue
            found.update(int(j) for j in cols if int(j) not in held)
        return np.array(sorted(found), dtype=int)

    def _uncarried_sequence(self, index: int, t_row: float, t_to: float,
                            smoothed: bool = False) -> list:
        """
        :meth:`_uncarried_states` on a sequence, where a mapping may cross
        nodes and the legs index their states differently: the batches, by
        identity, whose window lies between the two epochs and that the row
        does not hold.

        Parameters
        ----------
        index : int
            Row of the history.
        t_row, t_to : float
            Epoch of the row and epoch it is mapped to, TDB seconds.
        smoothed : bool, optional
            Whether the row is smoothed. Default False.

        Returns
        -------
        list of str
            ``name[component]`` of each such batch, sorted; empty when the
            mapped row is exact.
        """
        states = getattr(self, "covariance_states", None)
        stochastic = getattr(self.filter, "_stochastic", None)
        if states is None or states[index] is None or not stochastic:
            return []
        lo, hi = min(t_row, t_to), max(t_row, t_to)
        if lo == hi:
            return []
        # The row's states by identity, in its own leg
        ident = self.filter._state_identities(self._leg_index_for_epoch(t_row) or 0)
        held = {ident[int(i)] for i in np.asarray(states[index]).ravel()}
        causal = not (smoothed or getattr(self.filter, "_maps_back_sequence", False))
        found = set()
        for key, (a0, a1) in stochastic["windows"].items():
            # Not taken in yet by a causal row, or outside the span
            if (causal and a0 >= t_row) or a1 <= lo or a0 >= hi:
                continue
            if key not in held:
                found.add(f"{key[0][0]}[{key[1]}]")
        return sorted(found)

    def _batch_row_covariance(self, index: int, joint: bool = False):
        """
        Row ``index`` of a batch filter's covariance history over its leg's
        full state, rebuilt from :attr:`covariance_epoch` as LSB and SRIFB
        form it before keeping the states they held (stochastic batches):
        :math:`\\Phi(t) P \\Phi(t)^T` with the STM of the row's leg.

        Parameters
        ----------
        index : int
            Row of the history.
        joint : bool, optional
            The joint state-consider covariance where the leg has considered
            states; otherwise the no-consider one, split from it. Default
            False.

        Returns
        -------
        numpy.ndarray or None
            ``None`` without :attr:`covariance_epoch`.
        """
        if self.covariance_epoch is None:
            return None
        t = float(self._timeline_epochs()[index])
        trajectory = self._reference_trajectory
        if getattr(self.filter, "flag_sequence", False):
            leg = self._leg_index_for_epoch(t) or 0
            Phi = trajectory.get_STM_sequence(epoch=t, idx_leg=leg)
        else:
            leg = 0
            Phi = trajectory.get_STM(epoch=t)
        Phi = np.asarray(Phi, dtype=float)
        P_joint = (self.covariance_consider_epoch or [None] * (leg + 1))[leg]
        if P_joint is None:
            return Phi @ np.asarray(self.covariance_epoch[leg], dtype=float) @ Phi.T
        # The joint one is mapped, the no-consider one split at the epoch
        P_joint = Phi @ np.asarray(P_joint, dtype=float) @ Phi.T
        return P_joint if joint else self.filter._split_consider_covariance(leg, P_joint)[0]

    def _compute_state_est(self) -> Optional[np.ndarray]:
        """
        Compute the absolute state estimate at each measurement epoch.

        Returns
        -------
        ndarray or None
            Array with one row per measurement epoch and as many columns as the
            stored deviation history (or the state, if wider): every component
            of the state, in state order (the leg's, for a sequence), its
            reference value plus its filtered correction, in the units of the
            filter's state (the deviation's), on the reference this solution
            was formed on. Each body's position and velocity are that body's
            on the reference, wherever they sit in the state, and each
            parameter its owner's (:meth:`_reference_values`). Missing reference
            rows and inactive sequence padding remain NaN. None means the
            trajectory/deviation history is absent or every reference query
            failed.

        Raises
        ------
        ValueError
            If the deviation timeline is empty, nonfinite or has the wrong row
            count, a measurement epoch has no matching update, or a deviation
            fits neither the full state nor its estimated partition.

        Warns
        -----
        RuntimeWarning
            If the reference cannot be read at one or more epochs. A partial
            failure returns the remaining rows; failure at every epoch returns
            None.

        Notes
        -----
        ``deviation_est`` is indexed on the filter *timeline* (measurements and
        event nodes), which is longer than the measurement-only ``timestamps``
        for sequences. Each measurement epoch is therefore mapped to its row in
        that timeline before the deviation is read; indexing ``deviation_est``
        directly by the measurement counter would misalign every row after the
        first event node that does not coincide with a measurement.

        The last simultaneous update wins. A row holds the values of
        :meth:`_estimated_state_at`'s state; the reference is read once for
        the epochs of each leg. It uses filtered deviations without STM
        propagation or smoothing. Caching is performed by the ``state_est``
        property, not here.
        """
        if self._reference_trajectory is None or self.deviation_est is None:
            return None

        timeline, deviations, _ = self._deviation_history(use_smoothed=False)
        sequence = getattr(self.filter, "flag_sequence", False)
        ts = np.array([float(getattr(t, "values", t)) for t in self.timestamps], dtype=float).ravel()
        n = ts.size
        # Each measurement epoch's update (the last simultaneous one) and leg
        rows = [self._matching_epoch_index(timeline, t) for t in ts]
        legs = [self._leg_index_for_epoch(t) if sequence else None for t in ts]
        groups = {}
        for k, leg in enumerate(legs):
            groups.setdefault(leg, []).append(k)
        templates = {leg: list(self._state_template(leg, ts[ks[0]]).state)
                     for leg, ks in groups.items()}

        width = (self.deviation_est.shape[1] if self.deviation_est.ndim > 1
                 else self.deviation_est.shape[0])
        width = max([width] + [sum(int(e[1]) for e in entries) for entries in templates.values()])
        out = np.full((n, width), np.nan, dtype=float)
        failures = []
        for leg, ks in groups.items():
            entries = templates[leg]
            # The reference of every component, all of the leg's epochs at once
            answered, values, errors = self._read_reference(ts[ks], entries, leg)
            failures.extend(errors)
            if values is None:
                continue
            reference = np.hstack([np.asarray(v, dtype=float).reshape(len(v), -1) for v in values])
            for row, k in zip(reference, np.asarray(ks)[answered]):
                state = row + self._full_deviation(deviations[rows[k]], entries)
                out[k, : state.size] = state

        # An epoch outside the reference span is a legitimate miss, so single
        # failures are tolerated — but they must not leave a row of zeros, which reads
        # as a spacecraft at the centre of the origin body rather than as
        # missing data. Say so, and refuse to return an array that is entirely
        # made up of those rows.
        if failures:
            first = failures[0]
            if len(failures) == n:
                warnings.warn(
                    "state_est is unavailable: the reference state could not be "
                    f"read at any of the {n} measurement epochs "
                    f"(first error: {type(first).__name__}: {first}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return None
            warnings.warn(
                f"state_est is missing {len(failures)} of {n} rows: the "
                "reference state could not be read at those epochs, which are "
                f"left as NaN (first error: {type(first).__name__}: {first}).",
                RuntimeWarning,
                stacklevel=2,
            )

        return out

    def _collect_debug_data(self) -> Dict:
        """
        Collect available debug quantities selected by output settings.

        Returns
        -------
        dict or None
            Selected keys among ``kalman_gains``, ``innovation_covariances`` and
            ``nis_statistics``. Filter histories are retained by reference;
            NIS, when available, is a newly computed array. None means no
            requested quantity was available.

        Notes
        -----
        This helper returns the dictionary without assigning ``self.debug``.
        See :meth:`_compute_nis_statistics` for the histories NIS is built from.
        """
        debug_data = {}

        # Kalman gains
        if self.output_settings.save_kalman_gains:
            if hasattr(self.filter, "kalman_gains"):
                debug_data["kalman_gains"] = self.filter.kalman_gains

        # Innovation covariances
        if self.output_settings.save_innovation_covariances:
            if hasattr(self.filter, "innovation_covariances"):
                debug_data["innovation_covariances"] = (
                    self.filter.innovation_covariances
                )

        # NIS statistics
        if self.output_settings.save_nis_statistics:
            nis = self._compute_nis_statistics()
            if nis is not None:
                debug_data["nis_statistics"] = nis

        return debug_data if debug_data else None

    def _compute_nis_statistics(self) -> Optional[np.ndarray]:
        r"""Normalized innovation squared of every filter measurement update.

        Returns
        -------
        ndarray or None
            One dimensionless value :math:`\nu_k^T S_k^{-1}\nu_k` per
            measurement update, in processing order. A singular :math:`S_k`
            gives NaN. None when the filter stores no innovations (covariance
            analysis, a filter other than LKF, or ``save_nis_statistics``
            off during the pass).

        Raises
        ------
        DebugHistoryError
            If the filter's innovation and innovation covariance histories
            differ in length.

        Notes
        -----
        :math:`\nu_k = y_k - H_k\bar{x}_k` is the pre-update innovation and
        :math:`S_k = H_k\bar{P}_k H_k^T + R_k` its covariance, read from the
        filter's ``innovations`` and ``innovation_covariances``, which hold one
        entry per update. Post-fit residuals do not give the statistic: they
        are correlated with the update and, once unwrapped, no longer grouped
        by update. For a consistent filter each value is chi-squared with as
        many degrees of freedom as measurements in its update.
        """
        innovations = getattr(self.filter, "innovations", None)
        covariances = getattr(self.filter, "innovation_covariances", None)
        if not innovations or covariances is None:
            return None
        if len(innovations) != len(covariances):
            raise SolutionOD.DebugHistoryError(
                f"{len(innovations)} innovations but {len(covariances)} innovation "
                "covariances; both must hold one entry per measurement update."
            )

        nis_values = []
        for nu, S in zip(innovations, covariances):
            nu = np.asarray(nu, dtype=float).ravel()
            try:
                nis_values.append(float(nu @ np.linalg.solve(np.asarray(S, dtype=float), nu)))
            except np.linalg.LinAlgError:
                nis_values.append(np.nan)

        return np.array(nis_values)

    def propagate_covariance(
        self,
        epochs: EpochArray,
        use_smoothed: bool = True,
        *,
        lookback_s: Optional[float] = None,
        use_all_data: bool = False,
        include_consider: bool = True,
        apriori_covariance: Optional[np.ndarray] = None,
        apriori_epoch: Optional[float] = None,
        original_frames: bool = False,
    ) -> List[np.ndarray]:
        r"""Map covariance to arbitrary epochs using the trajectory STMs.

        With ``lookback_s=0`` the forward product uses the last update at or
        before each epoch; a positive lookback moves that data cutoff earlier.
        Reconstruction explicitly selects the final update with ``use_all_data``.
        In both cases :math:`P(t)=\Phi(t,t_k)P(t_k)\Phi(t,t_k)^T` with the full
        STM, including considered parameters and their cross-covariances.
        No process noise or measurement updates are added during this mapping.

        Stored STMs are used throughout their coverage, including before the
        first measurement and after the last one. For a continuous arc, missing
        or insufficiently accurate STMs are integrated on a copy of the
        propagator along the same nominal reference; this never changes the
        selected covariance or the filter's propagator.

        Parameters
        ----------
        epochs : EpochArray
            Epochs where you want the propagated covariance.
        use_smoothed : bool, optional
            If True and a smoothed solution is available, uses the smoothed covariance
            history (``covariance_smooth``) instead of the forward-filter history
            (``covariance_est``). Defaults to True. Set False for a causal
            filtered product or rolling forecast.
        lookback_s : float or None, optional
            Nonnegative interval between the plotted epoch and its data cutoff.
            Zero uses measurements through t; 14*86400 uses measurements only
            through t - 14 days. A cutoff cannot use a smoothed history, and
            a positive lookback cannot be combined with ``use_all_data=True``.
            On a sequence the selected covariance is carried across the nodes
            between its leg and the requested one (see Notes). With None (the
            default), preserve the original mapping convention: continuous
            arcs use the final covariance inside/after the measurement arc and
            the first covariance before it; sequences use the last timeline
            update. This default is not a causal filtered product.
        use_all_data : bool, optional
            Map the final covariance to every requested epoch (deterministic
            reconstruction). Defaults to False. On a sequence the final
            covariance is carried backward across the nodes; this is not a
            stochastic backward smoother.
        include_consider : bool, optional
            Include the consider-augmented covariance when the filter has
            considered parameters (on a sequence, on the legs that consider
            any; the others have no augmented one). Defaults to True. False
            gives the no-consider covariance ``[[Pxx, 0], [0, Pcc]]`` of
            ``covariance_est`` (see Notes). The augmented histories, filtered
            and smoothed, are only stored with
            ``save_consider_covariance_history``; without them the
            no-consider covariance is given and a RuntimeWarning is issued.
        apriori_covariance : ndarray, optional
            Prior for cutoffs before the first update. Defaults to the filter's
            initial covariance. A missing prior raises instead of using a
            posterior containing future measurements.
        apriori_epoch : float, optional
            TDB epoch of the prior. Defaults to the filter's initial state epoch.
        original_frames : bool, optional
            If True, give each covariance in the frames and units the filter's
            state was given in (see :meth:`_in_given_frames`). Defaults to
            False: the base frame and the units the state is integrated in,
            those of the stored histories.

        Returns
        -------
        list of ndarray
            Covariances in requested epoch order, including repeated epochs.
            Each matrix follows the full nominal state order and frames (the
            given ones with ``original_frames``); element (i,j) has the
            product of component i and j units. Sequence
            legs may have different matrix sizes. Empty input returns [].

        Raises
        ------
        ValueError
            If histories or trajectory are unavailable; timeline lengths,
            epochs, cutoffs or dimensions are invalid; an explicit cutoff uses
            smoothing; the required prior/consider covariance is missing; or a
            no-consider covariance would cross a node out of a leg with
            considered states without the consider-augmented history.
        numpy.linalg.LinAlgError
            If a reference STM is singular.

        Warns
        -----
        UncarriedStatesWarning
            When a sequential filter's mapped row lacks a stochastic batch the
            mapping moves (see Notes).

        Notes
        -----
        For a selected covariance P(r), define A = Phi(t,t0) Phi(r,t0)^(-1).
        The mapped covariance is P(t) = A P(r) A.T, explicitly symmetrized to
        remove floating-point asymmetry. Mapping adds no process noise and
        performs no new measurement update. All-data reconstruction is a
        deterministic mapping of the final covariance, not a stochastic
        backward smoother. All STMs in a ratio use the same nominal reference.

        With considered states, the STM couples them to the estimated ones:
        mapped with it, the no-consider covariance ``[[Pxx, 0], [0, Pcc]]``
        gains :math:`\Psi P_{cc} \Psi^T` in its estimated block. The joint
        (consider-augmented) covariance is mapped instead, and the
        no-consider one at each epoch is split from it
        (:meth:`FilterOD._split_consider_covariance`), as LSB and SRIFB do:
        :math:`P_{xx} = P_c - P_{xc} P_{cc}^{-1} P_{xc}^T` and the considered
        block. Within a leg this is :math:`\Phi_x P_{xx} \Phi_x^T`, the
        filters' time update. Without the joint history the no-consider
        covariance is mapped and split the same way, which within a leg gives
        the same result; across a node out of a leg with considered states it
        needs their sensitivity, and raises.

        With stochastic batches (:attr:`FilterSettings.stochastic_batches`) a
        row holds only the states the filter carried at its epoch, the others
        laid uncorrelated (:meth:`covariance_at`). A batch filter's rows are
        then rebuilt whole from its leg's full covariance
        (:attr:`covariance_epoch`) before they are mapped, so the result is
        the one without stochastic batches, across nodes as well. A
        sequential filter's rows are mapped as they are, and when a mapping
        moves a batch a row does not hold (for example the final covariance
        mapped back across a closed batch, within a leg or across a node) an
        :class:`UncarriedStatesWarning` is issued: the batch's correlations
        were not kept.

        On a sequence with an explicit cutoff or ``use_all_data``, a covariance
        selected in another leg crosses each node as the filter crossed it.
        Forward, it is mapped to the end of its leg, changed to the next leg's
        definition with newly augmented states at their a priori variance
        (:meth:`FilterOD._map_covariance_definition_node`), and multiplied by
        the event jump, the next leg's STM at its start. Backward, the jump is
        undone and the result reduced to the earlier leg's definition; states
        that leg drops at the node (for example the velocity change of a
        previous impulsive burn) are recovered from its forward solution
        stored at the node (:meth:`FilterOD._map_back_across_node`). A prior
        selected before
        the first update starts at ``apriori_epoch``, by default the start of
        the first leg, in that leg's definition.

        Examples
        --------
        For an existing solution and target EpochArray ``epochs``::

            filtered = solution.propagate_covariance(
                epochs, use_smoothed=False, lookback_s=0.0)
            prediction_14d = solution.propagate_covariance(
                epochs, use_smoothed=False, lookback_s=14 * 86400.0)
            reconstructed = solution.propagate_covariance(
                epochs, use_smoothed=False, use_all_data=True)

        See Also
        --------
        propagate_state, propagate_state_covariance
        """
        if epochs is None or getattr(epochs, "size", 0) == 0:
            return []
        if original_frames:
            covariances = self.propagate_covariance(
                epochs, use_smoothed, lookback_s=lookback_s, use_all_data=use_all_data,
                include_consider=include_consider, apriori_covariance=apriori_covariance,
                apriori_epoch=apriori_epoch)
            t_req = np.asarray(epochs.et, dtype=float).ravel()
            return [self._in_given_frames(self._state_layout_at(t), P)[1]
                    for t, P in zip(t_req, covariances)]
        legacy_reference = lookback_s is None
        lookback_s = 0.0 if lookback_s is None else float(lookback_s)
        if not np.isfinite(lookback_s) or lookback_s < 0:
            raise ValueError("lookback_s must be finite and nonnegative.")
        if use_all_data and lookback_s != 0:
            raise ValueError("use_all_data and lookback_s cannot be combined.")
        is_sequence = getattr(self.filter, "flag_sequence", False)

        traj = self._reference_trajectory
        if traj is None:
            raise ValueError("Filter has no trajectory attached.")

        smoothing = (use_smoothed and self.covariance_smooth is not None
                     and len(self.covariance_smooth) > 0)
        if smoothing and not legacy_reference and not use_all_data:
            raise ValueError("A rolling data cutoff cannot use smoothed covariance.")
        # -------------------------
        # Helpers
        # -------------------------
        def _as_matrix(Phi) -> np.ndarray:
            Phi = np.asarray(Phi, dtype=float)
            if Phi.ndim == 1:
                n = int(np.sqrt(Phi.size))
                Phi = Phi.reshape(n, n)
            return Phi

        def _phi_ratio(Phi_t, Phi_ref) -> np.ndarray:
            Phi_t = _as_matrix(Phi_t)
            Phi_ref = _as_matrix(Phi_ref)
            return Phi_t @ np.linalg.solve(Phi_ref, np.eye(Phi_ref.shape[0]))

        def _prop(P_ref, Phi_t_ref) -> np.ndarray:
            Phi = _as_matrix(Phi_t_ref)
            P   = np.asarray(P_ref, float)
            n_phi, n_P = Phi.shape[0], P.shape[0]
            if n_phi != n_P:
                raise ValueError(
                    f"STM size ({n_phi}) does not match covariance size ({n_P}). "
                    "The propagator must integrate the full state (estimated + consider) "
                    "so that the STM encodes Phi_c and Psi for all parameter dynamics."
                )
            result = Phi @ P @ Phi.T
            return 0.5 * (result + result.T)

        def _build_epoch_array(t_arr):
            return EpochArray(np.asarray(t_arr, dtype=float), sys="TDB")

        def _conditioned(covariances, leg_of) -> List[np.ndarray]:
            # The no-consider covariance of each mapped one, in its leg
            if not condition:
                return covariances
            return [self.filter._split_consider_covariance(leg_of(t), P)[0]
                    for t, P in zip(t_req, covariances)]

        def _get_stm_seq(traj_obj, t, idx_leg):
            return _as_matrix(
                traj_obj.get_STM_sequence(epoch=float(t), idx_leg=idx_leg)
            )

        def _propagate_from_reference(t_ref, P_ref, t_targets, leg=None) -> dict:
            if len(t_targets) == 0:
                return {}
            if leg is None:
                leg = self._leg_index_for_epoch(float(t_ref))
            stms, _ = self._integrate_reference([t_ref, *t_targets], leg)
            return {float(t): _prop(P_ref, _phi_ratio(stms[float(t)], stms[t_ref]))
                    for t in t_targets}

        # -------------------------
        # Setup
        # -------------------------
        t_req = np.asarray(epochs.et, dtype=float).ravel()
        if not np.isfinite(t_req).all():
            raise ValueError("Covariance mapping epochs must be finite.")
        t_hist = self._timeline_epochs()
        P_hist = self.covariance_smooth if smoothing else self.covariance_est
        if smoothing:
            P_consider = self.covariance_consider_smooth
        else:
            P_consider = self.covariance_consider
            if P_consider is None or len(P_consider) == 0:
                P_consider = getattr(self.filter, "covariance_consider_history", None)
        # With considered states the joint covariance is mapped, and the
        # no-consider one is split from the mapped result at each epoch
        # (``condition``): the STM couples estimated and considered states,
        # so a mapped no-consider covariance is no longer conditional.
        condition = joint_rows = False
        if (getattr(self.filter, "has_consider", False)
                or self._has_consider_rows(P_consider)):
            if not self._has_consider_rows(P_consider):
                reason = (f"no {'smoothed ' if smoothing else ''}consider-augmented "
                          "covariance history was saved")
            elif P_hist is None and any(P_c is None for P_c in P_consider):
                reason = "the legs without considered states have no saved covariance"
            else:
                reason = None
                # legs without considered states have no consider row: their
                # covariance is already the full one
                P_hist = list(P_consider) if P_hist is None else [
                    P if P_c is None else P_c for P, P_c in zip(P_hist, P_consider)]
            joint_rows = reason is None
            # Without the joint history the no-consider rows are mapped, and
            # the split removes what the STM adds to their estimated block
            condition = not (include_consider and joint_rows)
            if include_consider and reason is not None:
                warnings.warn(
                    f"Mapping the {'smoothed' if smoothing else 'filtered'} "
                    f"covariance without considered-parameter uncertainty: "
                    f"{reason}. Pass include_consider=False to silence this.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if P_hist is None or len(P_hist) == 0:
            raise ValueError("No covariance history available.")
        if t_hist is None or len(t_hist) != len(P_hist):
            raise ValueError("Covariance history and filter timeline lengths differ.")
        if not np.isfinite(t_hist).all():
            raise ValueError("Covariance history epochs must be finite.")
        # Simultaneous updates retain their filter order; the last one wins.
        order = np.argsort(t_hist, kind="stable")
        t_hist = t_hist[order]
        # Over each leg's full state (stochastic batches: the batches the
        # filter did not carry at an epoch are uncorrelated there)
        P_hist = [
            np.asarray(self._full_history_covariance(P_hist, i, smoothing), dtype=float)
            for i in order
        ]

        # =========================================================
        # NON-SEQUENCE CASE
        # =========================================================
        if not is_sequence:
            propagator = self.filter.propagator
            initial_state = self._reference_initial_state
            epoch0 = float(np.asarray(initial_state.epoch.et).ravel()[0])
            prior_t = epoch0 if apriori_epoch is None else float(apriori_epoch)
            if apriori_covariance is None:
                prior = getattr(self.filter, "initial_covariance", None)
                if prior is None:
                    prior = getattr(getattr(self.filter, "settings", None),
                                    "initial_covariance", None)
                if prior is not None:
                    apriori_covariance = prior.matrix_without_units()

            # The rows hold only some states (stochastic batches): a batch
            # filter's full covariance at its epoch stands in for every row
            P_epoch = None
            if self.covariance_states is not None and self.covariance_epoch is not None:
                P_joint = (self.covariance_consider_epoch or [None])[0]
                P_epoch = (P_joint if joint_rows and P_joint is not None
                           else self.covariance_epoch[0])
                Phi_0 = _as_matrix(traj.get_STM(epoch=epoch0))
                P_epoch = Phi_0 @ np.asarray(P_epoch, float) @ Phi_0.T

            references, uncarried = [], set()
            for t in t_req:
                index = (len(t_hist) - 1 if (use_all_data or
                         (legacy_reference and t >= t_hist[0])) else
                         int(np.searchsorted(t_hist, t - lookback_s, side="right")) - 1)
                if index < 0 and (smoothing or legacy_reference):
                    # Preserve boundary mapping for the legacy/smoothed product.
                    index = 0
                if index < 0:
                    if apriori_covariance is None:
                        raise ValueError("A prior covariance is required before the first update.")
                    references.append((prior_t, np.asarray(apriori_covariance, float)))
                elif P_epoch is not None:
                    references.append((epoch0, P_epoch))
                else:
                    references.append((float(t_hist[index]), P_hist[index]))
                    # Batches the row does not hold that the mapping moves
                    uncarried.update(self._uncarried_states(
                        int(order[index]), float(t_hist[index]), float(t), smoothing).tolist())
            if uncarried:
                warnings.warn(
                    f"The mapped covariances move the states {sorted(uncarried)}, "
                    "batches the filter did not carry at the epochs of the rows "
                    "mapped, whose correlations it did not keep: they are mapped "
                    "as uncorrelated. Set FilterSettings.stochastic_batches=False "
                    "for exact mapped covariances.",
                    self.UncarriedStatesWarning,
                    stacklevel=2,
                )

            # Look up by epoch, never by measurement index on an unrelated STM
            # grid. Cache repeated reference STMs across mapping epochs.
            needed = {float(t) for t, (base_t, _) in zip(t_req, references) if t != base_t}
            needed.update(base_t for t, (base_t, _) in zip(t_req, references) if t != base_t)
            stms, missing = {}, []
            for t in sorted(needed):
                try:
                    stms[t] = _as_matrix(traj.get_STM(epoch=t))
                except ValueError as error:
                    message = str(error).lower()
                    # Off the stored grid, dense or structured history
                    if ("interpolation error" in message
                            or "cannot extrapolate" in message
                            or isinstance(error, Trajectory.STMEpochOutOfRangeError)):
                        missing.append(t)
                    else:
                        raise

            if missing:
                from copy import deepcopy

                # Reintegrate from the actual nominal state epoch, not from a
                # boundary time with the initial state's coordinates relabelled.
                # All STMs in a ratio must come from the same integration.
                stms = {epoch0: np.eye(P_hist[0].shape[0])}
                for backward in (True, False):
                    targets = sorted(t for t in needed
                                     if (t < epoch0 if backward else t > epoch0))
                    if not targets:
                        continue
                    times = np.unique(np.r_[epoch0, targets])
                    prop = deepcopy(propagator)
                    prop.reinitialize(
                        state_vector=deepcopy(initial_state),
                        tspan=_build_epoch_array(times[::-1] if backward else times),
                        backward=backward, propagate_STM=True,
                        STM0=np.eye(P_hist[0].shape[0]),
                    )
                    prop.propagate(display_progress=False)
                    tmp_traj = Trajectory(
                        state_array=prop.propagated_state_array,
                    )
                    # Structured history kept factored, not rebuilt dense
                    tmp_traj.add_STMs(
                        prop.STM if prop.structured_STM is None else prop.structured_STM,
                        timestamps=prop.propagated_state_array.epoch,
                    )
                    for t in targets:
                        stms[t] = _as_matrix(tmp_traj.get_STM(epoch=t))

            out = []
            for t, (base_t, P_ref) in zip(t_req, references):
                if t == base_t:
                    out.append(0.5 * (P_ref + P_ref.T))
                else:
                    out.append(_prop(P_ref, _phi_ratio(stms[float(t)], stms[base_t])))
            return _conditioned(out, lambda t: 0)

        # =========================================================
        # SEQUENCE CASE
        # =========================================================
        legs_epochs = self.filter.legs_epochs
        nlegs = len(legs_epochs)

        # Stochastic batches: a batch filter's rows are rebuilt whole, and the
        # batches a sequential filter's mapped rows lack are collected
        batch_rows = self.covariance_states is not None and self.covariance_epoch is not None
        rebuilt, uncarried = {}, set()

        def _row(j):
            # Row j of the sorted timeline over its leg's full state
            if not batch_rows:
                return P_hist[j]
            j = int(j) % len(P_hist)
            if j not in rebuilt:
                rebuilt[j] = np.asarray(
                    self._batch_row_covariance(int(order[j]), joint_rows), dtype=float)
            return rebuilt[j]

        def _note_uncarried(j, t):
            # Batches row j lacks that mapping it to t moves
            if not batch_rows and j >= 0:
                uncarried.update(self._uncarried_sequence(
                    int(order[j]), float(t_hist[j]), float(t), smoothing))

        def _warn_uncarried():
            if uncarried:
                warnings.warn(
                    f"The mapped covariances move the batches {sorted(uncarried)}, "
                    "which the filter did not carry at the epochs of the rows "
                    "mapped, so their correlations were not kept: they are mapped "
                    "as uncorrelated. Set FilterSettings.stochastic_batches=False "
                    "for exact mapped covariances.",
                    self.UncarriedStatesWarning,
                    stacklevel=3,
                )

        def _leg_bounds(i):
            leg = legs_epochs[i]
            if isinstance(leg, np.ndarray):
                return float(leg[0]), float(leg[-1])
            return float(leg), float(leg)

        def _find_leg(t) -> int:
            # Shared event epochs belong to the newly initialized leg.
            for i in reversed(range(nlegs)):
                t0, t1 = _leg_bounds(i)
                if t0 - 1e-12 <= float(t) <= t1 + 1e-12:
                    return i
            if float(t) < float(_leg_bounds(0)[0]):
                return -1
            return nlegs

        # Use the actual covariance-row timeline, including event epochs and
        # simultaneous updates, rather than rebuilding a unique measurement grid.
        _timeline = t_hist

        def _timeline_idx_at_or_before(t: float) -> int:
            """Index into _timeline (and P_hist) of the last entry <= t."""
            j = int(np.searchsorted(_timeline, float(t), side="right") - 1)
            return max(0, min(j, len(P_hist) - 1))

        t_arc_global_start = float(_leg_bounds(0)[0])
        t_arc_global_end = float(_leg_bounds(nlegs - 1)[1])

        if use_all_data or not legacy_reference:
            # The selected covariance may lie in another leg. Carry it across
            # each node in between as the filter does: forward, change the
            # definition (new states at their a priori) and apply the event
            # jump Phi_L(start); backward, undo the jump and condition the
            # states the earlier leg drops on its forward node solution.
            node_covariances = (getattr(self, "_node_covariances", None)
                                or getattr(self.filter, "_node_covariances", None) or [])
            node_informations = (getattr(self, "_node_informations", None)
                                 or getattr(self.filter, "_node_informations", None) or [])
            prior_t = t_arc_global_start if apriori_epoch is None else float(apriori_epoch)
            if apriori_covariance is None:
                prior = getattr(self.filter, "initial_covariance", None)
                if prior is None:
                    prior = getattr(getattr(self.filter, "settings", None),
                                    "initial_covariance", None)
                if prior is not None:
                    apriori_covariance = prior.matrix_without_units()

            def _clamped_leg(t) -> int:
                return max(0, min(_find_leg(t), nlegs - 1))

            def _check_leaving(i, index):
                # A no-consider row leaving a leg with considered states: the
                # states the node drops or changes need its sensitivity
                if condition and not joint_rows and index >= 0:
                    definition = self.filter._leg_state_definition(i)
                    if self.filter._partition_indices(definition)[1].size:
                        raise ValueError(
                            "Carrying the no-consider covariance across a node "
                            "needs the consider-augmented covariance history: "
                            "enable save_consider_covariance_history."
                        )

            def _cross_forward(i, t_ref, P_ref):
                # leg i at t_ref -> leg i + 1 at its start, after the event
                t_node = _leg_bounds(i)[1]
                P_node = _prop(P_ref, _phi_ratio(_get_stm_seq(traj, t_node, i),
                                                 _get_stm_seq(traj, t_ref, i)))
                P_next = self.filter._map_covariance_definition_node(i + 1, P_node)
                return _prop(P_next, _get_stm_seq(traj, t_node, i + 1))

            def _cross_backward(i, t_ref, P_ref):
                # leg i at t_ref -> leg i - 1 at its end, before the event
                t_node = _leg_bounds(i)[0]
                Phi_ref = _get_stm_seq(traj, t_ref, i)
                P_node = np.linalg.solve(Phi_ref, np.linalg.solve(Phi_ref, P_ref).T)
                P_node = 0.5 * (P_node + P_node.T)
                if i - 1 < len(node_covariances):
                    _, P_prev = self.filter._map_back_across_node(
                        i, None, P_node, None, node_covariances[i - 1],
                        node_informations[i - 1] if i - 1 < len(node_informations)
                        else None)
                else:
                    P_prev = self.filter._map_covariance_definition_node(
                        i, P_node, flag_forward=False)
                return t_node, P_prev

            # Reference per request: the prior (-1) or a timeline row
            references = []
            for t in t_req:
                index = (len(t_hist) - 1 if use_all_data else
                         int(np.searchsorted(t_hist, t - lookback_s, side="right")) - 1)
                if index < 0 and smoothing:
                    index = 0
                if index < 0 and apriori_covariance is None:
                    raise ValueError("A prior covariance is required before the first update.")
                references.append(index)

            # The reference carried into each target leg, shared by requests
            crossed = {}
            def _reference_in_leg(index, leg):
                if (index, leg) not in crossed:
                    if index < 0:
                        t_ref, P_ref = prior_t, np.asarray(apriori_covariance, float)
                    else:
                        t_ref, P_ref = float(t_hist[index]), _row(index)
                    i_ref = _clamped_leg(t_ref)
                    while i_ref < leg:
                        _check_leaving(i_ref, index)
                        P_ref = _cross_forward(i_ref, t_ref, P_ref)
                        i_ref += 1
                        t_ref = _leg_bounds(i_ref)[0]
                    while i_ref > leg:
                        _check_leaving(i_ref, index)
                        t_ref, P_ref = _cross_backward(i_ref, t_ref, P_ref)
                        i_ref -= 1
                    crossed[(index, leg)] = (t_ref, P_ref)
                return crossed[(index, leg)]

            out_map, fallback_groups = {}, {}
            for t, index in zip(t_req, references):
                _note_uncarried(index, t)
                leg = _clamped_leg(t)
                t_ref, P_ref = _reference_in_leg(index, leg)
                if t_ref == float(t):
                    out_map[float(t)] = 0.5 * (P_ref + P_ref.T)
                    continue
                t0_leg, t1_leg = _leg_bounds(leg)
                if not t0_leg <= float(t) <= t1_leg:
                    # outside the arc: extend the boundary leg's dynamics
                    fallback_groups.setdefault((index, leg), []).append(float(t))
                    continue
                try:
                    out_map[float(t)] = _prop(P_ref, _phi_ratio(
                        _get_stm_seq(traj, t, leg), _get_stm_seq(traj, t_ref, leg)))
                except ValueError as error:
                    if "interpolation error" in str(error).lower():
                        fallback_groups.setdefault((index, leg), []).append(float(t))
                    else:
                        raise
            for (index, leg), t_targets in fallback_groups.items():
                t_ref, P_ref = _reference_in_leg(index, leg)
                out_map.update(_propagate_from_reference(
                    t_ref, P_ref, np.asarray(t_targets, float), leg=leg))
            _warn_uncarried()
            return _conditioned([out_map[float(t)] for t in t_req], _clamped_leg)

        t_before_all = t_req[t_req < t_arc_global_start]
        t_after_all = t_req[t_req > t_arc_global_end]
        t_inside_all = t_req[
            (t_req >= t_arc_global_start) & (t_req <= t_arc_global_end)
        ]

        out_map = {}
        fallback_groups = {}

        for t in t_inside_all:
            i_leg = _find_leg(float(t))
            i_leg = max(0, min(i_leg, nlegs - 1))

            # Use the last timeline epoch at or before t as the forward reference.
            # This propagates covariance FORWARD in time so newly-introduced
            # parameters (e.g. dv_man after a burn) correctly start large and
            # shrink as measurements inform them.
            idx_ref = _timeline_idx_at_or_before(float(t))
            t_ref = float(_timeline[idx_ref])
            P_ref = np.asarray(_row(idx_ref), float)
            _note_uncarried(idx_ref, t)

            # Exact match: t lands on a known filter epoch — return directly.
            if t_ref == float(t):
                out_map[float(t)] = 0.5 * (P_ref + P_ref.T)
                continue

            try:
                Phi_ref = _get_stm_seq(traj, t_ref, i_leg)
                Phi_t = _get_stm_seq(traj, float(t), i_leg)
                # _phi_ratio gives the full n_full × n_full one-step STM, which already
                # encodes Phi_c and Psi for dynamic consider parameters — no idx_est
                # partitioning needed or desired here.
                out_map[float(t)] = _prop(P_ref, _phi_ratio(Phi_t, Phi_ref))
            except ValueError as e:
                if "interpolation error" in str(e).lower():
                    fallback_groups.setdefault(idx_ref, []).append(float(t))
                else:
                    raise

        for idx_ref, t_targets in fallback_groups.items():
            out_map.update(
                _propagate_from_reference(
                    float(_timeline[idx_ref]),
                    np.asarray(_row(idx_ref), float),
                    np.asarray(t_targets, float),
                )
            )

        if len(t_before_all) > 0:
            for t in t_before_all:
                _note_uncarried(0, t)
            out_map.update(
                _propagate_from_reference(
                    float(t_hist[0]), np.asarray(_row(0), float), t_before_all
                )
            )

        if len(t_after_all) > 0:
            for t in t_after_all:
                _note_uncarried(len(t_hist) - 1, t)
            out_map.update(
                _propagate_from_reference(
                    float(t_hist[-1]), np.asarray(_row(len(t_hist) - 1), float), t_after_all
                )
            )

        _warn_uncarried()
        return _conditioned([out_map[float(t)] for t in t_req],
                            lambda t: max(0, min(_find_leg(t), nlegs - 1)))

    def propagate_state(
        self,
        epochs: EpochArray,
        use_smoothed: bool = True,
        *,
        lookback_s: Optional[float] = None,
        use_all_data: bool = False,
        apriori_deviation=None,
        apriori_epoch: Optional[float] = None,
        original_frames: bool = False,
    ) -> List[StateArray]:
        r"""Map deviations with STMs and add them to the nominal state once.

        Parameters
        ----------
        epochs : EpochArray
            Target epochs, converted to TDB seconds internally. None or an empty
            array returns an empty list. Input order and duplicates are retained.
        use_smoothed : bool, optional
            Use a nonempty smoothed deviation history when available; otherwise
            use filtered deviations. Defaults to True.
        lookback_s : float or None, optional
            Nonnegative data-cutoff interval in seconds. Zero selects the last
            update at or before t; positive values select the last update at or
            before t-lookback_s. None preserves the legacy convention: continuous
            arcs use the final update inside/after the measurement arc and the
            first update before it; on sequences, sequential filters use the
            final update and batch or smoothed histories the last update at or
            before t. The default is not a causal filtered estimate.
        use_all_data : bool, optional
            Reconstruct every target from the final update. Defaults to False.
            Cannot be combined with positive lookback.
        apriori_deviation : array_like, optional
            Prior correction for an explicit cutoff before the first update,
            in full nominal component order and units (on a sequence, those of
            the leg holding ``apriori_epoch``). Defaults to the filter's
            initial deviation, then its settings, then a zero vector.
        apriori_epoch : float, optional
            TDB epoch of the prior correction. Defaults to the nominal initial
            state epoch (the first leg start on a sequence). Ignored when all
            references are stored updates.
        original_frames : bool, optional
            If True, give the result in the frames and units the filter's
            state was given in (see :meth:`_in_given_frames`), as
            ``Propagator(convert_to_original_frame=True)`` gives its states.
            Defaults to False: the base frame and the units the state is
            integrated in (km and km/s, and
            :attr:`~scarabaeus.StateDefinition.MODEL_UNITS`), those of the
            stored histories.

        Returns
        -------
        list of StateArray
            One corrected state per target. Component owners and ordering
            follow the nominal model; frames and units too, unless
            ``original_frames``. Sequence leg sizes may differ.

        Raises
        ------
        ValueError
            If a history or trajectory is absent; histories, epochs, cutoffs or
            dimensions are invalid; an explicit cutoff selects smoothed data;
            or a sequence target lies in a gap between legs.
        numpy.linalg.LinAlgError
            If the reference STM is singular.

        Notes
        -----
        For a selected correction at r and STMs sharing nominal origin t0,

        .. math::

            \hat x(t) = x_{\mathrm{nom}}(t)
                + \Phi(t,t_0)\Phi(r,t_0)^{-1}\delta x_r.

        This is linearized mapping about the fitted reference. It performs no
        new filter update, adds no process noise, and is not a nonlinear
        integration of the corrected state. The correction is added once.
        Missing coverage or rejected STM interpolation triggers nominal
        reintegration on copies, preserving the selected reference update and
        the live filter. Shared sequence boundaries belong to the later leg.

        On a sequence, a correction from another leg is first carried to the
        target leg node by node: forward with
        :meth:`FilterOD._map_deviation_definition_node` (new states at their a
        priori mean) and the next leg's event STM; backward by undoing the
        event and recovering the dropped states with
        :meth:`FilterOD._map_back_across_node`.

        Examples
        --------
        For an existing solution and target EpochArray ``epochs``::

            filtered = solution.propagate_state(
                epochs, use_smoothed=False, lookback_s=0.0)
            prediction_14d = solution.propagate_state(
                epochs, use_smoothed=False, lookback_s=14 * 86400.0)
            reconstructed = solution.propagate_state(
                epochs, use_smoothed=False, use_all_data=True)

        See Also
        --------
        propagate_covariance : Covariance mapping with the same cutoff options.
        propagate_state_covariance : Return matched state/covariance pairs.
        estimated_trajectory : Read each measurement epoch's own filter update.
        """
        if epochs is None or epochs.size == 0:
            return []
        if original_frames:
            states = self.propagate_state(
                epochs, use_smoothed, lookback_s=lookback_s, use_all_data=use_all_data,
                apriori_deviation=apriori_deviation, apriori_epoch=apriori_epoch)
            # Each at its epoch as asked for, in that time system
            return [self._in_given_frames(state, epoch=epochs.atleast_1d()[k])[0]
                    for k, state in enumerate(states)]
        t_hist, deviations, smoothing = self._deviation_history(use_smoothed)
        traj = self._reference_trajectory
        if traj is None:
            raise ValueError("Filter has no trajectory attached.")
        legacy_reference = lookback_s is None
        lookback_s = 0.0 if legacy_reference else float(lookback_s)
        if not np.isfinite(lookback_s) or lookback_s < 0:
            raise ValueError("lookback_s must be finite and nonnegative.")
        if use_all_data and lookback_s != 0:
            raise ValueError("use_all_data and lookback_s cannot be combined.")
        if smoothing and not legacy_reference and not use_all_data:
            raise ValueError("A rolling data cutoff cannot use smoothed deviations.")
        sequence = getattr(self.filter, "flag_sequence", False)
        t_req = np.asarray(epochs.et, float).ravel()
        if not np.isfinite(t_req).all():
            raise ValueError("State mapping epochs must be finite.")
        # Sequence STM lookups say "(no extrapolation)" off the leg grid, a
        # structured history raises STMEpochOutOfRangeError.
        off_grid = ("interpolation error", "cannot extrapolate", "no extrapolation")

        def _off_grid(error):
            return (isinstance(error, Trajectory.STMEpochOutOfRangeError)
                    or any(key in str(error).lower() for key in off_grid))

        if sequence:
            legs = [np.asarray(times, float).ravel() for times in self.filter.legs_epochs]
            node_deviations = (getattr(self, "_node_deviations", None)
                               or getattr(self.filter, "_node_deviations", None) or [])
            node_covariances = (getattr(self, "_node_covariances", None)
                                or getattr(self.filter, "_node_covariances", None) or [])
            node_informations = (getattr(self, "_node_informations", None)
                                 or getattr(self.filter, "_node_informations", None) or [])
            # Batch legs and smoothed histories already hold the solution of
            # all the data; a sequential filter's rows only the data so far.
            all_data_rows = smoothing or getattr(self.filter, "_maps_back_sequence", False)

            def _on_leg(leg, t, t_ref, dx):
                # dx carried from t_ref to t with the leg's local STMs
                if t == t_ref:
                    return dx
                try:
                    phi_t, phi_ref = [np.asarray(traj.get_STM_sequence(epoch=s, idx_leg=leg), float)
                                      for s in (t, t_ref)]
                except ValueError as error:
                    if not _off_grid(error):
                        raise
                    stms, _ = self._integrate_reference({t, t_ref}, leg)
                    phi_t, phi_ref = stms[t], stms[t_ref]
                return phi_t @ np.linalg.solve(phi_ref, dx)

            def _cross_forward(i, t_ref, dx):
                # leg i at t_ref -> leg i + 1 at its start, after the event
                at_node = _on_leg(i, float(legs[i][-1]), t_ref, dx)
                dx_next = self.filter._map_deviation_definition_node(i + 1, at_node)
                start = float(legs[i + 1][0])
                jump = np.asarray(traj.get_STM_sequence(epoch=start, idx_leg=i + 1), float)
                return start, jump @ dx_next

            def _cross_backward(i, t_ref, dx):
                # leg i at t_ref -> leg i - 1 at its end, before the event
                start = float(legs[i][0])
                jump = np.asarray(traj.get_STM_sequence(epoch=start, idx_leg=i), float)
                before_event = np.linalg.solve(jump, _on_leg(i, start, t_ref, dx))
                if i - 1 < min(len(node_deviations), len(node_covariances)):
                    # States the earlier leg drops at the node are recovered
                    # from its forward solution there
                    at_node, _ = self.filter._map_back_across_node(
                        i, before_event, None, node_deviations[i - 1], node_covariances[i - 1],
                        node_informations[i - 1] if i - 1 < len(node_informations) else None)
                else:
                    at_node = self.filter._map_deviation_definition_node(
                        i, before_event, flag_forward=False)
                return float(legs[i - 1][-1]), np.asarray(at_node, float).ravel()

        # The selected update (or the prior, index -1) carried into the target
        # leg across each node in between, shared by the requests selecting it
        crossed = {}
        def _reference_in_leg(index, leg):
            if (index, leg) not in crossed:
                if index < 0:
                    t_ref = (float(apriori_epoch) if apriori_epoch is not None else
                             float(legs[0][0]) if sequence else
                             float(np.asarray(self._reference_model().epoch.et).ravel()[0]))
                else:
                    t_ref = float(t_hist[index])
                i = self._leg_index_for_epoch(t_ref) if sequence else None
                if sequence and i is None:
                    i = 0
                if index < 0:
                    dx = apriori_deviation
                    if dx is None:
                        dx = getattr(self.filter, "initial_deviation", None)
                    if dx is None:
                        dx = getattr(getattr(self.filter, "settings", None), "initial_deviation", None)
                    dx = (np.zeros(self._reference_model(i).size) if dx is None
                          else np.asarray(dx, float).ravel())
                else:
                    dx = deviations[index]
                    if sequence:
                        dx = dx[:self._reference_model(i).size]  # storage pads shorter definitions
                while sequence and i < leg:
                    t_ref, dx = _cross_forward(i, t_ref, dx)
                    i += 1
                while sequence and i > leg:
                    t_ref, dx = _cross_backward(i, t_ref, dx)
                    i -= 1
                crossed[(index, leg)] = (t_ref, dx)
            return crossed[(index, leg)]

        # Group by leg so local STMs are never mixed across a definition change.
        groups = {}
        for t in t_req:
            leg = self._leg_index_for_epoch(t) if sequence else None
            if sequence and leg is None:
                if t > legs[0][0]:
                    raise ValueError(f"Epoch {t} lies in a gap between sequence legs.")
                leg = 0
            final = use_all_data or (legacy_reference and (
                not all_data_rows if sequence else t >= t_hist[0]))
            index = (len(t_hist) - 1 if final else
                     int(np.searchsorted(t_hist, t - lookback_s, side="right")) - 1)
            if index < 0 and (smoothing or legacy_reference):
                index = 0
            base_t, dx = _reference_in_leg(index, leg)
            if not np.isfinite(base_t) or not np.isfinite(dx).all():
                raise ValueError("State reference epoch and deviation must be finite.")
            groups.setdefault(leg, []).append((float(t), base_t, dx))

        result = {}
        for leg, requests in groups.items():
            needed = {t for target, base, _ in requests for t in (target, base)}
            try:
                stms = {}
                for target, base, _ in requests:
                    if target == base:
                        continue
                    for t in (target, base):
                        if t not in stms:
                            value = (traj.get_STM(epoch=t) if leg is None else
                                     traj.get_STM_sequence(epoch=t, idx_leg=leg))
                            stms[t] = np.asarray(value, float)
                nominal = {t: self._nominal_state(t, leg) for t, _, _ in requests}
            except ValueError as error:
                if not _off_grid(error):
                    raise
                # Rebuild *both* numerator and denominator on one reference.
                stms, nominal = self._integrate_reference(needed, leg)
            for t, base_t, dx in requests:
                mapped = dx if t == base_t else stms[t] @ np.linalg.solve(stms[base_t], dx)
                result[t] = self._correct_state(nominal[t], mapped)
        return [result[float(t)] for t in t_req]

    def trajectory(self, epochs: EpochArray = None, use_smoothed: bool = True) -> Trajectory:
        """
        The post-fit trajectory, as an in-memory :class:`~scarabaeus.Trajectory`.

        Each sample is :meth:`propagate_state` there, with its default
        reference: the deviation mapped with the STMs and added to the
        reference nominal, outside the arc along the reference extended by
        integration. Parameters follow the trajectory rule (see
        :class:`~scarabaeus.ParameterHistory`): a static parameter has one
        value per leg, the latest estimate among the samples; a dynamic one a
        value at each epoch.

        This is not the filter's estimate history (see
        :meth:`estimate_history`). For a continuous arc every sample inside
        and after the arc maps the final update; in a sequence each epoch is
        mapped from the last update at or before it on its leg.

        Parameters
        ----------
        epochs : :class:`~scarabaeus.EpochArray`, optional
            Where to sample; sorted and deduplicated. Defaults to the reference
            trajectory's own epochs (each leg's, for a sequence). For a
            sequence, given epochs are split among the legs covering them; a
            burn node is sampled in both legs (before and after the burn), and
            epochs before the first leg or after the last go to that leg.
        use_smoothed : bool, optional
            Use the smoothed deviations when there are any. Defaults to ``True``.

        Returns
        -------
        :class:`~scarabaeus.Trajectory`
            In memory, with no SPK and no STMs. :meth:`Trajectory.get_states`
            (at its own samples), :meth:`Trajectory.parameter_history`,
            :meth:`Trajectory.to` and subtraction work on it. Writing it with
            :meth:`Trajectory.write_to_spk` gives an SPK for the same body as
            the reference trajectory, which then shadows the reference in the
            SPICE pool.

        Raises
        ------
        ValueError
            If the filter has no trajectory or no deviation history, or a leg
            of a sequence gets no epochs.
        """
        ref = self._reference_trajectory
        if ref is None:
            raise ValueError("Filter has no trajectory attached.")
        degree = getattr(ref, "_degree_poly", 3)

        def _states(ets):
            return self.propagate_state(EpochArray(ets, sys="TDB"), use_smoothed=use_smoothed)

        # Single arc: sample propagate_state at the requested (or reference)
        # epochs and stack the samples into one history
        if not getattr(self.filter, "flag_sequence", False):
            ets = (
                np.asarray(ref.epoch.et, dtype=float).ravel()
                if epochs is None
                else np.asarray(epochs.to(sys="TDB").et, dtype=float).ravel()
            )
            ets = np.unique(ets)
            stacked = self._stack_states(_states(ets), ets)
            # The reference trajectory's own body is this one's too
            return Trajectory(state_array=stacked, degree_poly=degree,
                              body=Trajectory._propagated_body(stacked, getattr(ref, "body", None)))

        # Sequence: each leg's [start, end] span, used to split epochs among legs
        legs_epochs = self.filter.legs_epochs
        bounds = [
            (float(np.min(leg)), float(np.max(leg)))
            for leg in (np.atleast_1d(np.asarray(leg, dtype=float)) for leg in legs_epochs)
        ]
        if epochs is None:
            # Default sampling: the reference trajectory's own per-leg epochs,
            # or the filter's leg epochs when the reference is a single leg
            if ref._is_multi_leg():
                leg_ets = [np.asarray(leg["epoch_leg"].et, dtype=float) for leg in ref._legs]
            else:
                leg_ets = [np.atleast_1d(np.asarray(leg, dtype=float)) for leg in legs_epochs]
        else:
            # Give each leg the epochs inside its span (a shared burn node
            # lands in both); epochs outside all legs go to the first or last
            ets = np.unique(np.asarray(epochs.to(sys="TDB").et, dtype=float).ravel())
            leg_ets = []
            for i, (t0, t1) in enumerate(bounds):
                keep = (ets >= t0 - 1e-9) & (ets <= t1 + 1e-9)
                if i == 0:
                    keep |= ets < t0
                if i == len(bounds) - 1:
                    keep |= ets > t1
                leg_ets.append(ets[keep])
        leg_states = []
        for i, ets in enumerate(leg_ets):
            if ets.size == 0:
                raise ValueError(f"No epochs fall on leg {i}; each leg needs at least one.")
            # propagate_state gives a node to the later leg (after the burn);
            # this leg's own end node is its state before the burn
            last = i == len(leg_ets) - 1
            at_end = np.zeros(ets.size, bool) if last else ets >= bounds[i][1] - 1e-9
            states = dict(zip(ets[~at_end], _states(ets[~at_end]))) if np.any(~at_end) else {}
            for t in ets[at_end]:
                states[t] = self._state_on_leg(float(t), i, use_smoothed)
            # Back in epoch order, one stacked history per leg
            leg_states.append(self._stack_states([states[t] for t in ets], ets))
        # Each leg's own body is the reference's on that leg
        bodies = ([leg["body"] for leg in ref._legs]
                  if ref._is_multi_leg() and len(ref._legs) == len(leg_states) else None)
        return Trajectory.from_leg_states(leg_states, degree_poly=degree, bodies=bodies)

    def _state_on_leg(self, t: float, leg: int, use_smoothed: bool = True) -> StateArray:
        """
        The post-fit state at ``t`` on sequence leg ``leg``, from that leg's
        last update at or before ``t``.

        :meth:`propagate_state` with the same mapping, but held to one leg: at
        a burn node, which belongs to the later leg, it gives the earlier leg's
        state, before the burn.

        Parameters
        ----------
        t : float
            Epoch, TDB seconds past J2000, within the leg.
        leg : int
            Index of the sequence leg.
        use_smoothed : bool, optional
            Use the smoothed deviations when there are any. Defaults to ``True``.

        Returns
        -------
        StateArray
            The state in the leg's definition.

        Raises
        ------
        ValueError
            If the leg has no update at or before ``t``.
        """
        t_hist, deviations, _ = self._deviation_history(use_smoothed)
        start, end = (float(v) for v in np.asarray(self.filter.legs_epochs[leg], float).ravel()[[0, -1]])
        # Updates on this leg at or before t; the end node belongs to the next
        # leg, so it counts here only for the last leg
        last = leg == len(self.filter.legs_epochs) - 1
        on_leg = (t_hist >= start - 1e-9) & (t_hist <= t + 1e-9)
        on_leg &= (t_hist <= end + 1e-9) if last else (t_hist < end - 1e-9)
        rows = np.flatnonzero(on_leg)
        if rows.size == 0:
            raise ValueError(f"Leg {leg} has no update at or before {t}.")
        # Latest of those updates, trimmed of any padding past this leg's state
        base_t = float(t_hist[rows[-1]])
        model = self._reference_model(leg)
        dx = deviations[rows[-1]][: model.size]
        # Map it to t with the leg's STMs: Phi(t) Phi(base_t)^-1 dx
        traj = self._reference_trajectory
        if t == base_t:
            mapped = dx
        else:
            stm_t = np.asarray(traj.get_STM_sequence(epoch=t, idx_leg=leg), float)
            stm_base = np.asarray(traj.get_STM_sequence(epoch=base_t, idx_leg=leg), float)
            mapped = stm_t @ np.linalg.solve(stm_base, dx)
        return self._correct_state(self._nominal_state(t, leg), mapped)

    @staticmethod
    def _stack_states(states: List[StateArray], ets) -> StateArray:
        """
        Single-epoch states (one layout) as one history over ``ets``.

        Laid out as a propagator lays out its output: a static component
        holds one value, every other one a row per epoch. A static
        parameter's value is the last state's: the latest estimate among the
        samples. Every sample agrees when they all come from one estimate
        (the STM carries a static parameter unchanged): a batch or smoothed
        fit, or a single arc inside the measurement span. They can differ
        where samples come from other deviation rows: before the arc an
        unsmoothed sequential filter starts from its first update, and an
        unsmoothed sequence maps each epoch from its own leg's rows. The last
        sample is mapped from the latest of those rows.
        """
        # The first state sets the layout, units and frames; every other state
        # must match it component by component
        first = states[0]
        last = states[-1]
        components = []
        for j, (name, size, est_type, dyn_type, body, value) in enumerate(first.state):
            if dyn_type == "static":
                # Static: one value, taken from the last (latest-estimate) state
                final = last.state[j]
                if final[0] != name:
                    raise ValueError(
                        f"Post-fit states change layout: '{final[0]}' where '{name}' was."
                    )
                # In the first state's units
                q = final[5].quantity
                if q.units is not None and value.quantity.units is not None:
                    q = q.convert_to(value.quantity.units)
                values = np.asarray(q.values, dtype=float).ravel()[:size]
            else:
                # Everything else: one row per epoch, each in the first state's units
                rows = []
                for state in states:
                    other = state.state[j]
                    if other[0] != name:
                        raise ValueError(
                            f"Post-fit states change layout: '{other[0]}' where '{name}' was."
                        )
                    q = other[5].quantity
                    if q.units is not None and value.quantity.units is not None:
                        q = q.convert_to(value.quantity.units)
                    rows.append(np.asarray(q.values, dtype=float).ravel()[:size])
                values = np.vstack(rows)
            # Rewrap with the first state's units and frame
            components.append((
                name, size, est_type, dyn_type, body,
                ArrayWFrame(ArrayWUnits(values, value.quantity.units), value.frame),
            ))
        return StateArray(
            epoch=EpochArray(np.asarray(ets, dtype=float), sys="TDB"),
            origin=first.origin,
            state=StateDefinition.from_components(components),
        )

    def estimate_history(self, smoothed: bool = False) -> EstimateHistory:
        """
        The filter's estimate after each update, with its sigmas.

        One row per row of the deviation history (measurement epochs, and
        event nodes for a sequence): every state component's estimate, the
        reference nominal plus that row's deviation, and its one-sigma
        uncertainty from that row's covariance, keyed by ``(name, owner)``.
        See :class:`~scarabaeus.EstimateHistory` for what a row means for each filter;
        :meth:`trajectory` gives the post-fit trajectory instead.

        Parameters
        ----------
        smoothed : bool, optional
            The smoothed rows instead of the filtered ones. Defaults to ``False``.

        Returns
        -------
        :class:`~scarabaeus.EstimateHistory`
            Values, sigmas and the full covariance of each row. Sigmas and
            covariance are absent when no covariance history was stored, or
            when it is on a different grid from the deviations.

        Raises
        ------
        ValueError
            If there is no deviation history (covariance analysis, or not
            stored), ``smoothed`` is asked for and there is none, or the
            deviation rows match neither the timeline nor the measurement
            epochs.
        """
        # Pick the filtered or smoothed deviation and covariance histories
        if smoothed:
            dev_source, cov_source = self.deviation_smooth, self.covariance_smooth
            if dev_source is None:
                raise ValueError("This solution has no smoothed deviations.")
        else:
            dev_source, cov_source = self.deviation_est, self.covariance_est
            if dev_source is None:
                raise ValueError("No state deviation history available.")
        dev_source = np.atleast_2d(np.asarray(dev_source, dtype=float).reshape(len(dev_source), -1))
        n_rows = dev_source.shape[0]
        if cov_source is not None and len(cov_source) != n_rows:
            cov_source = None  # on another grid; no sigmas rather than wrong ones

        # Epoch of each row: the timeline (which includes sequence event nodes)
        # if it matches, otherwise the measurement epochs
        timeline = self._timeline_epochs()
        if timeline is None or len(timeline) != n_rows:
            timeline = np.asarray(self.timestamps, dtype=float).ravel()
        if len(timeline) != n_rows:
            raise ValueError(
                f"The deviation history has {n_rows} rows, but neither the timeline nor "
                f"the measurement epochs ({len(timeline)}) match it."
            )
        flag_seq = getattr(self.filter, "flag_sequence", False)

        # Every component seen on any row, in order of appearance, one slot each:
        # [name, owner, estimation, units, frame, size, {row: (value, sigma)}]
        table, legs, row_covs = [], [], []
        # A single arc has one layout on every row: its estimates come in one batch
        batch = self._estimated_rows(timeline, dev_source)
        slot_index = []  # the batch's component j fills slot slot_index[j] on every row
        for k in range(n_rows):
            # This row's estimate (nominal plus deviation) on its own leg's layout
            t_k = float(timeline[k])
            if batch is not None:
                legs.append(-1)
                entries = batch[0]
                row_values = [v[k] for v in batch[1]]
            else:
                idx_leg = self._leg_index_for_epoch(t_k) if flag_seq else None
                legs.append(-1 if idx_leg is None else idx_leg)
                state = self._estimated_state_at(t_k, dev_source[k], idx_leg)
                entries = list(state.state)
                row_values = [np.asarray(e[5].quantity.values, dtype=float).ravel()[: e[1]] for e in entries]
            # Its covariance in state order, and the sigmas from its diagonal
            sigma_k = cov_k = None
            if cov_source is not None:
                cov_k = self._state_order_covariance(
                    self._full_history_covariance(cov_source, k, smoothed), entries
                )
                sigma_k = np.sqrt(np.clip(np.diag(cov_k), 0.0, None))
            row = 0
            placed = []  # (slot index, size, unit factor) of this row's components
            for j, (name, size, est_type, dyn_type, owner, value) in enumerate(entries):
                # Find this component's slot by (name, owner), or open a new one
                if batch is not None and k > 0:
                    slot = table[slot_index[j]]
                else:
                    slot = next(
                        (e for e in table if e[0] == name and self._owner_key_match(e[1], owner)),
                        None,
                    )
                    if slot is None:
                        slot = [name, owner, est_type, value.quantity.units, value.frame, size, {}, dyn_type]
                        table.append(slot)
                    if batch is not None:
                        slot_index.append(table.index(slot))
                q = value.quantity
                vals = row_values[j]
                sig = None if sigma_k is None else sigma_k[row : row + size]
                # Convert to the slot's units (set by the first row that had it);
                # the factor is kept to scale the covariance the same way
                factor = 1.0
                if q.units is not None and slot[3] is not None and q.units != slot[3]:
                    factor = float(np.asarray(ArrayWUnits(1.0, q.units).convert_to(slot[3]).values).ravel()[0])
                    vals = vals * factor
                    sig = None if sig is None else sig * factor
                slot[6][k] = (vals, sig)
                placed.append((table.index(slot), size, factor))
                row += size
            row_covs.append((cov_k, placed))

        # One (n_rows, size) array per slot; NaN on rows that lack the component
        entries = []
        for name, owner, est_type, units, frame, size, by_row, dyn_type in table:
            values = np.full((n_rows, size), np.nan)
            sigmas = None if cov_source is None else np.full((n_rows, size), np.nan)
            for k, (vals, sig) in by_row.items():
                values[k] = vals
                if sigmas is not None and sig is not None:
                    sigmas[k] = sig
            value = ArrayWUnits(values, units)
            if frame is not None:
                value = ArrayWFrame(value, frame)
            entries.append((
                name, owner, est_type, value,
                None if sigmas is None else ArrayWUnits(sigmas, units), dyn_type,
            ))
        # Full covariance per row in the history's component order and units;
        # NaN for components a row does not carry
        covariance = None
        if cov_source is not None:
            offsets = np.concatenate([[0], np.cumsum([e[5] for e in table])]).astype(int)
            n_tab = int(offsets[-1])
            covariance = np.full((n_rows, n_tab, n_tab), np.nan)
            for k, (cov_k, placed) in enumerate(row_covs):
                # Scatter the row's covariance into its slots' indices, scaled
                # by the same unit factors as the values
                idx = np.concatenate([offsets[i] + np.arange(size) for i, size, _ in placed])
                f = np.concatenate([np.full(size, factor) for _, size, factor in placed])
                covariance[k][np.ix_(idx, idx)] = cov_k * np.outer(f, f)
        return EstimateHistory(
            EpochArray(np.asarray(timeline, dtype=float), sys="TDB"),
            entries,
            legs=legs if flag_seq else None,
            smoothed=smoothed,
            covariance=covariance,
        )

    @staticmethod
    def _owner_key_match(a, b) -> bool:
        """Whether two owner objects are the same body, station or spacecraft."""
        from scarabaeus.environment.ParameterHistory import ParameterHistory

        return ParameterHistory._same_owner(a, b)

    def _state_order_covariance(self, P, entries) -> np.ndarray:
        """
        The covariance of every component of ``entries``, in state order, from
        a stored covariance.

        The filters store a full covariance in state order, the considered
        components wherever the state puts them (FilterOD._joint_covariance,
        FilterOD._no_consider_covariance). A covariance larger than the state
        (padded sequence legs) is trimmed. A covariance over the estimated
        partition only leaves NaN for the considered components.
        """
        P = np.atleast_2d(np.asarray(P, dtype=float))
        sizes = [int(e[1]) for e in entries]
        considered = np.concatenate([
            np.full(n, e[2] == "considered") for n, e in zip(sizes, entries)
        ]) if entries else np.zeros(0, bool)
        n_full = int(sum(sizes))
        n = P.shape[0]
        # Padded past this leg's state: trim
        if n > n_full:
            return P[:n_full, :n_full].copy()
        # Estimated partition only: NaN for the considered rows and columns
        if n == int((~considered).sum()) and n < n_full:
            out = np.full((n_full, n_full), np.nan)
            out[np.ix_(~considered, ~considered)] = P
            return out
        # Any other size cannot be placed; all NaN rather than a wrong guess
        if n != n_full:
            return np.full((n_full, n_full), np.nan)
        return P.copy()

    def _pin_reference(self) -> None:
        """
        Keep the reference this solution was formed on, before the filter
        replaces it.

        :meth:`FilterOD._reinitialize <scarabaeus.FilterOD._reinitialize>`
        calls it on the solutions formed since the filter last re-linearized,
        before it re-propagates: the filter then holds a new trajectory, a new
        initial state and new sequence leg models, and SPICE answers for the
        same bodies from the new SPK. The solution keeps the objects it was
        formed on (the trajectory, with its STMs and its in-memory samples, the
        initial state and the leg models), and the reference value of every
        component at its own epochs (its timeline and measurement epochs, and
        each sequence leg's ends), read now, while SPICE still answers from its
        kernel. Pinning a solution again keeps what it kept first.

        An epoch the reference cannot answer is not kept; asking for it later
        raises :class:`ReferenceSupersededError`, from the error reading it
        gave.
        """
        if getattr(self, "_pinned", None) is not None:
            return
        filt = self.filter
        trajectory = getattr(filt, "trajectory", None)
        if trajectory is None:
            return
        propagator = getattr(filt, "propagator", None)
        sequence = getattr(filt, "flag_sequence", False)
        x_ref = getattr(propagator, "_x_ref0", None)
        pinned = {
            "trajectory": trajectory,
            "state": getattr(propagator, "full_state_vector", None),
            "legs_model": list(getattr(filt, "legs_model", None) or []) if sequence else None,
            "x_ref0": None if x_ref is None else np.array(x_ref, dtype=float),
            "delta0_total": None if (applied := getattr(filt, "_delta0_total", None)) is None
                            else np.array(applied, dtype=float),
            "propagated": getattr(propagator, "propagated_state_array", None),
            "STM": getattr(propagator, "STM", None),
            "values": {},
        }

        # The solution's own epochs, by the leg the reference answers them on
        times = [np.asarray(t, dtype=float).ravel()
                 for t in (self._timeline_epochs(), self.timestamps) if t is not None]
        ts = np.unique(np.concatenate(times)) if times else np.zeros(0)
        ts = ts[np.isfinite(ts)]
        groups = {}
        if sequence and trajectory._is_multi_leg():
            spans = [np.asarray(s, dtype=float).ravel() for s in getattr(filt, "legs_epochs", None) or []]
            for i, span in enumerate(spans):
                if span.size == 0:
                    continue
                # The last leg also answers past its end, as _leg_index_for_epoch has it
                end = np.inf if i == len(spans) - 1 else span[-1]
                inside = ts[(ts >= span[0]) & (ts <= end)]
                groups[i] = np.unique(np.r_[inside, span[0], span[-1]])
        else:
            groups[None] = ts

        for leg, epochs in groups.items():
            if epochs.size == 0:
                continue
            template = self._state_template(leg, epochs[0])
            if template is None:
                continue
            entries = list(template.state)
            answered, values, errors = self._read_reference(epochs, entries, leg)
            pinned["values"][leg] = {
                "layout": self._layout_key(entries),
                "epochs": epochs[answered],
                "values": values,
                "error": errors[0] if errors else None,
            }
        self._pinned = pinned

    def _read_reference(self, epochs, entries, leg):
        """
        :meth:`_reference_values` at ``epochs``, skipping those the reference
        cannot answer.

        The epochs are read at once; if that fails, one at a time, so that
        an epoch outside the reference (an SPK's coverage, a leg's span) costs
        only its own value.

        Parameters
        ----------
        epochs : array_like
            TDB seconds past J2000, shape (N,).
        entries : list
            The components, as :meth:`_reference_values` takes them.
        leg : int or None
            The sequence leg, as :meth:`_reference_values` takes it.

        Returns
        -------
        answered : numpy.ndarray of bool, shape (N,)
            Which epochs were read.
        values : list of numpy.ndarray or None
            One (M, size) array per entry, at the M epochs read, in order;
            ``None`` when none was.
        errors : list of Exception
            The error of each epoch that was not read.
        """
        epochs = np.atleast_1d(np.asarray(epochs, dtype=float)).ravel()
        try:
            values = self._reference_values(epochs, entries, leg)
            return np.ones(epochs.size, dtype=bool), [np.array(v, dtype=float) for v in values], []
        except Exception:  # noqa: BLE001 — retried epoch by epoch below
            pass
        answered, rows, errors = np.zeros(epochs.size, dtype=bool), [], []
        for k, t in enumerate(epochs):
            try:
                rows.append(self._reference_values([t], entries, leg))
                answered[k] = True
            except Exception as error:  # noqa: BLE001 — the caller reports it
                errors.append(error)
        if not rows:
            return answered, None, errors
        values = [np.concatenate([np.asarray(row[j], dtype=float) for row in rows])
                  for j in range(len(entries))]
        return answered, values, errors

    @staticmethod
    def _layout_key(entries) -> list:
        """The layout of a state's components, as the values kept for it are
        matched: name, size and owner (SPICE id and name) of each."""
        key = []
        for entry in entries:
            owner = entry[4]
            name = owner if isinstance(owner, str) else getattr(owner, "name", None)
            key.append((entry[0], int(entry[1]), getattr(owner, "spice_id", None), name))
        return key

    def _pinned_reference_values(self, ts, entries, idx_leg=None) -> list:
        """
        :meth:`_reference_values` from what :meth:`_pin_reference` kept.

        Raises
        ------
        ReferenceSupersededError
            If an epoch was not kept, or ``entries`` is not the layout kept.
        """
        pinned = self._pinned
        trajectory = pinned["trajectory"]
        ts = np.atleast_1d(np.asarray(ts, dtype=float)).ravel()
        leg = None
        if trajectory._is_multi_leg():
            leg = trajectory._leg_index(float(ts[0])) if idx_leg is None else idx_leg
        kept = pinned["values"].get(leg)

        def superseded(why):
            error = kept.get("error") if kept else None
            raise SolutionOD.ReferenceSupersededError(
                f"A later iteration replaced the reference this solution was "
                f"formed on, which it kept only at its own epochs; {why}. "
                "propagate_state gives its state at any epoch."
            ) from error

        if kept is None or kept["values"] is None:
            superseded("none were kept" + ("" if leg is None else f" on leg {leg}"))
        if self._layout_key(entries) != kept["layout"]:
            superseded("the components asked for are not those of its state")
        epochs = kept["epochs"]
        if epochs.size == 1:
            index = np.zeros(ts.size, dtype=int)
        else:
            right = np.clip(np.searchsorted(epochs, ts), 1, epochs.size - 1)
            index = np.where(np.abs(ts - epochs[right - 1]) <= np.abs(epochs[right] - ts),
                             right - 1, right)
        missing = np.abs(epochs[index] - ts) > 1e-6
        if missing.any():
            superseded(f"epoch {float(ts[missing][0])} is not one of them")
        return [values[index] for values in kept["values"]]

    def _reference_values(self, ts, entries, idx_leg=None) -> list:
        """
        The reference nominal of every component of ``entries`` at ``ts``.

        Every component is matched by its owner, wherever it sits in the
        state. Each body's position and velocity are that body's on the
        reference trajectory (a second propagated body included), read at
        ``ts``. A parameter is read, at ``ts``, from the parameters the
        trajectory of its owner carries (:meth:`Trajectory._body_parameter_history
        <scarabaeus.Trajectory._body_parameter_history>`), or, for an owner
        that is not propagated (a station's range bias), from those of the
        body that carries it. A component no trajectory carries keeps its
        value in ``entries``, the same at every epoch.

        Parameters
        ----------
        ts : array_like
            Epochs, TDB seconds past J2000, shape (N,).
        entries : list
            The state's components, ``(name, size, estimation, dynamics,
            owner, value)``, as :meth:`_state_template` gives them.
        idx_leg : int, optional
            The leg every epoch is read on, for a sequence; found from the
            first epoch when omitted.

        Returns
        -------
        list of numpy.ndarray
            One (N, size) array per entry, in its units.

        Raises
        ------
        Trajectory.BodyNotPropagatedError
            If a body of the state is not propagated by the reference
            trajectory (on that leg).
        ReferenceSupersededError
            If a later iteration replaced the reference this solution was
            formed on, and it did not keep its values at ``ts``
            (:meth:`_pin_reference`).
        """
        if getattr(self, "_pinned", None) is not None:
            return self._pinned_reference_values(ts, entries, idx_leg)
        trajectory = self._reference_trajectory
        ts = np.atleast_1d(np.asarray(ts, dtype=float)).ravel()
        n = ts.size
        # The leg, frame and origin the reference is read on, as Trajectory.get_state reads it
        multi = trajectory._is_multi_leg()
        leg = idx_leg
        if multi:
            leg = trajectory._leg_index(float(ts[0])) if idx_leg is None else idx_leg
            frame, origin = trajectory._legs[leg]["frame"], trajectory._legs[leg]["origin"]
        else:
            frame, origin = trajectory.ref_frame, trajectory.origin
        own_id = getattr(trajectory._legs[leg]["body"] if multi else trajectory.body, "spice_id", None)

        # Position and velocity of each body, read once per body; parameters of
        # each trajectory, evaluated once at ts
        posvel, at_ts = {}, {}

        def states_of(owner):
            sid = getattr(owner, "spice_id", None)
            if sid not in posvel:
                posvel[sid] = trajectory._reference_posvel(
                    ts, frame, origin, idx_leg, idx_leg, body=None if sid == own_id else owner
                )
            return posvel[sid]

        def parameters_of(sid):
            if sid not in at_ts:
                if sid == own_id:
                    history = (trajectory.parameter_history(idx_leg)
                               if multi or idx_leg in (None, 0) else None)
                else:
                    history = trajectory._body_parameter_history(sid, leg if multi else None)
                at_ts[sid] = (history.at(ts, degree=trajectory._degree_poly)
                              if history is not None and len(history) else None)
            return at_ts[sid]

        km, kms = SpiceManager._spc_pos_units, SpiceManager._spc_vel_units
        holders = [b.spice_id for b in trajectory.bodies()]
        values = []
        for name, size, _, _, owner, value in entries:
            size = int(size)
            units = value.quantity.units
            sid = getattr(owner, "spice_id", None)
            if name in ("position", "velocity"):
                # The owner's position or velocity, km or km/s, in the template's units
                col = slice(0, 3) if name == "position" else slice(3, 6)
                base = states_of(owner)[:, col]
                native = km if name == "position" else kms
                if units is not None and units != native:
                    base = np.asarray(ArrayWUnits(base, native).convert_to(units).values, dtype=float)
                values.append(np.asarray(base, dtype=float)[:, :size])
                continue
            # A parameter: its owner's trajectory, else the one that carries it
            # (an owner that is not propagated goes with the first propagated
            # body; a station is never propagated, whatever its SPICE id)
            base = None
            own = [sid] if sid in holders and not isinstance(owner, GroundStation) else []
            for holder in dict.fromkeys(own + [own_id] + holders):
                parameters = parameters_of(holder)
                if parameters is not None and (name, owner) in parameters:
                    dynamic = parameters._entry((name, owner))[2] == "dynamic"
                    ref_value = parameters[name, owner]
                    ref_value = getattr(ref_value, "quantity", ref_value)
                    if units is not None and ref_value.units is not None:
                        ref_value = ref_value.convert_to(units)
                    base = np.asarray(ref_value.values, dtype=float)
                    base = (base.reshape(n, -1)[:, :size] if dynamic
                            else np.broadcast_to(base.ravel()[:size], (n, size)))
                    break
            # Neither: the template's value, the same at every epoch
            if base is None:
                base = np.broadcast_to(np.asarray(value.quantity.values, dtype=float).ravel()[:size], (n, size))
            values.append(np.asarray(base, dtype=float))
        return values

    def _estimated_state_at(self, t: float, dev, idx_leg=None) -> StateArray:
        """
        The post-fit state at ``t``: the reference nominal plus ``dev``.

        ``t`` must lie on the reference trajectory; :meth:`propagate_state`
        gives the post-fit state at any epoch. Each component's nominal is its
        owner's on the reference trajectory at ``t`` (:meth:`_reference_values`):
        every propagated body's position and velocity, and the parameters the
        trajectory carries; any other component keeps the nominal value of
        :meth:`_state_template`.

        Parameters
        ----------
        t : float
            Epoch, TDB seconds past J2000.
        dev : array_like
            State deviation at ``t`` (full state, padded, or the estimated
            partition only).
        idx_leg : int, optional
            Sequence leg ``dev`` belongs to; found from ``t`` when omitted.

        Returns
        -------
        StateArray
            Every component of the filter state, at ``t``.
        """
        if idx_leg is None and getattr(self.filter, "flag_sequence", False):
            idx_leg = self._leg_index_for_epoch(float(t))
        # The leg's state layout, with nominal values for components the
        # reference trajectory does not carry
        template = self._state_template(idx_leg, t)
        entries = list(template.state)
        epoch = EpochArray(np.array([float(t)]), sys="TDB")

        # Each component's nominal at t, matched by owner, plus its deviation slice
        nominal = self._reference_values([float(t)], entries, idx_leg)
        dev = self._full_deviation(dev, entries)
        components = []
        row = 0
        for entry, base in zip(entries, nominal):
            name, size, est_type, dyn_type, body, value = entry
            units = value.quantity.units
            values = base[0] + dev[row : row + size]
            row += size
            components.append((
                name, size, est_type, dyn_type, body,
                ArrayWFrame(ArrayWUnits(values, units), value.frame),
            ))
        return StateArray(
            epoch=epoch,
            origin=template.origin,
            state=StateDefinition.from_components(components),
        )

    def _estimated_rows(self, ts, devs):
        """
        :meth:`_estimated_state_at` for every row of a single arc at once.

        The reference trajectory is read once for all epochs and the post-fit
        values are formed with array arithmetic, instead of one trajectory
        query and one :class:`StateArray` per row. Each epoch is answered on
        its own and each element formed by the same operation, so the numbers
        are those of :meth:`_estimated_state_at`; the first row is built both
        ways and compared, and any difference sends the caller back to the
        row-by-row path.

        Parameters
        ----------
        ts : array_like
            Epochs, TDB seconds past J2000, shape (N,).
        devs : numpy.ndarray
            State deviations, one row per epoch, as :meth:`_estimated_state_at`
            takes them.

        Returns
        -------
        (entries, values) or None
            ``entries``: the components of the post-fit state (layout, units
            and frames, as the first row's :class:`StateArray` holds them);
            ``values``: one (N, size) array per entry. ``None`` for a sequence,
            or when the batch does not reproduce the first row.
        """
        # Sequences keep the row-by-row path
        if getattr(self.filter, "flag_sequence", False):
            return None
        ts = np.asarray(ts, dtype=float).ravel()
        devs = np.atleast_2d(np.asarray(devs, dtype=float))
        n = ts.size
        if n == 0:
            return None
        # First row the slow way: its layout is what the batch must match
        first = self._estimated_state_at(float(ts[0]), devs[0], None)
        entries = list(first.state)
        template = list(self._state_template(None, ts[0]).state)
        if [(e[0], int(e[1]), e[2]) for e in entries] != [(e[0], int(e[1]), e[2]) for e in template]:
            return None

        # Every component's nominal at every epoch, as _estimated_state_at reads each
        nominal = self._reference_values(ts, template, None)

        # Full deviations: trimmed, as _full_deviation trims a full or padded one; an
        # estimated-only one goes row by row through _full_deviation for its zeros
        total = sum(int(e[1]) for e in template)
        if devs.shape[1] >= total:
            dev = devs[:, :total]
        else:
            dev = np.stack([self._full_deviation(d, template) for d in devs])

        # Reference value of each component plus its deviation, all rows at once
        values, row = [], 0
        for (_, size, _, _, _, _), base in zip(template, nominal):
            size = int(size)
            values.append(base + dev[:, row : row + size])
            row += size

        # The first row both ways: any difference means the batch is not the row-by-row result
        for entry, v in zip(entries, values):
            built = np.asarray(entry[5].quantity.values, dtype=float).ravel()[: int(entry[1])]
            if not np.array_equal(built, v[0]):
                return None
        return entries, values

    @staticmethod
    def _full_deviation(dev, entries) -> np.ndarray:
        """
        A deviation over every component of ``entries``.

        A deviation right-padded past the state (sequence legs of different
        widths are stacked) is trimmed; one over the estimated partition only
        gets zeros for the considered components.
        """
        dev = np.asarray(dev, dtype=float).ravel()
        sizes = [int(entry[1]) for entry in entries]
        considered = [entry[2] == "considered" for entry in entries]
        # Full or padded: trim to the state
        if dev.size >= sum(sizes):
            return dev[: sum(sizes)]
        # Estimated partition only: walk the state, zeros for considered components
        if dev.size == sum(n for n, c in zip(sizes, considered) if not c):
            pieces, k = [], 0
            for n, c in zip(sizes, considered):
                pieces.append(np.zeros(n) if c else dev[k : k + n])
                k += 0 if c else n
            return np.concatenate(pieces)
        raise ValueError(
            f"State deviation size ({dev.size}) fits neither the full state "
            f"({sum(sizes)}) nor its estimated partition."
        )

    def _state_template(self, idx_leg=None, t=None) -> StateArray:
        """
        The filter's state at its epoch, for a single arc or a sequence leg.

        It gives the layout, units, frames and origin of a post-fit state, and
        the nominal value of every component the reference trajectory does not
        carry.
        """
        # A sequence leg has its own state model; fall back to the propagator's
        # state when the leg is unknown or has none
        if getattr(self.filter, "flag_sequence", False):
            if idx_leg is None and t is not None:
                idx_leg = self._leg_index_for_epoch(float(t))
            legs = self._reference_legs
            if legs and idx_leg is not None and 0 <= idx_leg < len(legs):
                if isinstance(legs[idx_leg], StateArray):
                    return legs[idx_leg]
        return self._reference_initial_state

    def propagate_state_covariance(
        self,
        epochs: EpochArray,
        use_smoothed: bool = True,
        *,
        lookback_s: Optional[float] = None,
        use_all_data: bool = False,
        include_consider: bool = True,
        apriori_deviation=None,
        apriori_covariance=None,
        apriori_epoch: Optional[float] = None,
        original_frames: bool = False,
    ) -> List[tuple]:
        """Map state and covariance using the same data cutoff and smoothing.

        Parameters
        ----------
        epochs : EpochArray
            Target epochs. None or an empty array returns an empty list.
        use_smoothed : bool, optional
            Use both smoothed histories if available. Defaults to True. If
            neither is stored, use filtered histories. If only one is stored,
            raise instead of mixing smoothed and filtered solution products.
        lookback_s : float or None, optional
            Data-cutoff interval in seconds, as in :meth:`propagate_state`.
            None preserves legacy reference selection; zero uses data through
            t; positive values use data through t-lookback_s.
        use_all_data : bool, optional
            Reconstruct every target from the final update. Defaults to False;
            cannot be combined with positive lookback.
        include_consider : bool, optional
            Include consider-augmented covariance when the filter has considered
            parameters. Defaults to True. False gives the no-consider
            covariance, as :meth:`propagate_covariance`, which is also given,
            with a RuntimeWarning, when no augmented history fits.
        apriori_deviation : array_like, optional
            Prior correction in nominal component units for cutoffs before data.
            Defaults to the filter's initial deviation or zero.
        apriori_covariance : array_like, optional
            Full prior covariance for cutoffs before data. Defaults to the
            filter's initial covariance. Element (i,j) has the product of
            component i and j units, in the same order as the nominal state.
        apriori_epoch : float, optional
            Shared TDB epoch of the prior deviation and covariance. Defaults to
            the nominal initial state epoch.
        original_frames : bool, optional
            If True, give the result in the frames and units the filter's
            state was given in (see :meth:`_in_given_frames`), as
            ``Propagator(convert_to_original_frame=True)`` gives its states.
            Defaults to False: the base frame and the units the state is
            integrated in (km and km/s, and
            :attr:`~scarabaeus.StateDefinition.MODEL_UNITS`), those of the
            stored histories.

        Returns
        -------
        list of tuple of (StateArray, ndarray)
            One pair per target in request order, retaining duplicates. Each
            covariance has shape (state.size, state.size) and uses its state's
            component ordering, frames and units, the given ones with
            ``original_frames``.

        Raises
        ------
        ValueError
            If only one smoothed history is stored, output counts/dimensions
            differ, or either mapper rejects the input/history.
        numpy.linalg.LinAlgError
            If an STM needed by either mapper is singular.

        Notes
        -----
        Both quantities are mapped about the fitted reference. Mapping adds no
        process noise; reconstruction is not a stochastic backward smoother.
        See the individual mappers for prior selection and integration fallback.
        On a sequence, the legacy state of a sequential filter is its final
        update, so the covariance is then reconstructed from that update too.

        Examples
        --------
        Return causal state/covariance pairs without later measurements::

            pairs = solution.propagate_state_covariance(
                epochs, use_smoothed=False, lookback_s=0.0)
            for state, covariance in pairs:
                sigma = np.sqrt(np.diag(covariance))

        See Also
        --------
        propagate_state, propagate_covariance, state_covariance_to_elements
        """
        if epochs is None or epochs.size == 0:
            return []
        smooth_state = self.deviation_smooth is not None and len(self.deviation_smooth) > 0
        smooth_cov = self.covariance_smooth is not None and len(self.covariance_smooth) > 0
        if use_smoothed and smooth_state != smooth_cov:
            raise ValueError("Both smoothed deviations and covariance are required for a paired mapping.")
        # A sequential filter's legacy sequence state is its final update;
        # pair it with that update's covariance, not the leg's filtered one
        if (lookback_s is None and getattr(self.filter, "flag_sequence", False)
                and not (use_smoothed and smooth_state)
                and not getattr(self.filter, "_maps_back_sequence", False)):
            use_all_data = True
        common = dict(use_smoothed=use_smoothed, lookback_s=lookback_s,
                      use_all_data=use_all_data, apriori_epoch=apriori_epoch)
        states = self.propagate_state(epochs, apriori_deviation=apriori_deviation, **common)
        covariances = self.propagate_covariance(
            epochs, include_consider=include_consider,
            apriori_covariance=apriori_covariance, **common)
        if len(states) != len(covariances) or len(states) != epochs.size:
            raise ValueError("State and covariance mappings returned different epoch counts.")
        for state, covariance in zip(states, covariances):
            if covariance.shape != (state.size, state.size):
                raise ValueError("Mapped state and covariance dimensions differ.")
        if original_frames:
            # Each at its epoch as asked for, in that time system
            return [self._in_given_frames(state, covariance, epoch=epochs.atleast_1d()[k])
                    for k, (state, covariance) in enumerate(zip(states, covariances))]
        return list(zip(states, covariances))

    def state_covariance_to_elements(
        self,
        epochs: Optional[EpochArray] = None,
        body=None,
        grav_param=None,
        use_smoothed: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """
        Express the estimate and its covariance in Keplerian elements.

        Pairs the estimated state and covariance with
        :meth:`~scarabaeus.OrbitalElements.covariance_to_elements`, so the
        result is the same solution read in ``(a, e, i, RAAN, argp, M)``
        instead of Cartesian components. The state and covariance are taken
        from :meth:`propagate_state_covariance`, which keeps the two consistent
        with each other and with ``use_smoothed``.

        Parameters
        ----------
        epochs : EpochArray, optional
            Epochs to report. Defaults to the solution's measurement epochs,
            which for a long arc means one state and covariance propagation per
            measurement — pass a coarser set if that is more than you need.
        body : Body or int, optional
            Which object in the state vector to convert, as the body itself or
            its SPICE ID. Only needed when more than one body carries a
            position, as in a spacecraft-plus-asteroid estimate.
        grav_param : float, ArrayWUnits or CelestialBody, optional
            Gravitational parameter of the attracting body. Defaults to that of
            the state's own origin.
        use_smoothed : bool, optional
            Passed through to :meth:`propagate_state_covariance`. Defaults to
            True.

        Returns
        -------
        times : numpy.ndarray
            Epochs, seconds past J2000 TDB, one per row of ``elements``.
        elements : numpy.ndarray
            ``(n_epochs, 6)`` mean elements, ordered by
            :attr:`~scarabaeus.OrbitalElements.MEAN_ELEMENT_NAMES`, in km and
            radians.
        covariances : list of numpy.ndarray
            One ``(6, 6)`` element covariance per epoch.

        Raises
        ------
        ElementConversionError
            If ``body`` is ambiguous or absent from the state vector, or the
            gravitational parameter cannot be resolved.

        See Also
        --------
        scarabaeus.OrbitalElements.covariance_to_elements : The transformation applied here.
        SolutionOD.propagate_state_covariance : Supplies the state and covariance.

        Notes
        -----
        The mapping is linearised about the estimate, so it holds while the
        Cartesian uncertainty is small against the curvature of the element
        map. A near-circular or near-equatorial orbit leaves ``argp`` and
        ``RAAN`` weakly defined, and their variances inflate accordingly —
        that is the geometry showing through, not a defect in the transform.

        The elements are only Keplerian in an inertial frame centred on the
        attracting body; reading them off a state expressed otherwise gives
        numbers without the usual meaning.

        References
        ----------
        .. [1] Montenbruck, O., & Gill, E. (2000). Satellite Orbits: Models, Methods and
           Applications. Springer. ISBN 978-3-540-67280-7.
        """
        from scarabaeus import OrbitalElements

        if epochs is None:
            epochs = EpochArray(np.asarray(self.timestamps, dtype=float), sys="TDB")

        pairs = self.propagate_state_covariance(epochs, use_smoothed=use_smoothed)
        if not pairs:
            return np.zeros(0), np.zeros((0, 6)), []

        mu = self._resolve_grav_param(pairs[0][0], grav_param)
        km = Units.get_units("km")
        km_per_sec = km / sec

        times = np.zeros(len(pairs))
        elements = np.zeros((len(pairs), 6))
        covariances = []
        for k, (state, cov) in enumerate(pairs):
            (position, velocity), indices = self._body_state_entries(state, body)
            r = position.convert_to(km).values.ravel()
            v = velocity.convert_to(km_per_sec).values.ravel()
            # The covariance is ordered like the flat state vector, so the same
            # indices cut this body's block out of a multi-body matrix.
            block = np.asarray(cov, dtype=float)[np.ix_(indices, indices)]
            el, cov_el, _ = OrbitalElements.covariance_to_elements(mu, r, v, block)
            times[k] = float(np.asarray(state.epoch.et, dtype=float).ravel()[0])
            elements[k] = el
            covariances.append(cov_el)

        return times, elements, covariances

    # ------------------------------------------------------------------------
    # State errors against a truth
    # ------------------------------------------------------------------------

    #: Axes :meth:`mapped_state_errors` resolves errors in.
    ERROR_FRAMES = ("LOS", "RTN", "J2000")

    @staticmethod
    def _error_frame(frame, center):
        """
        Center of the rotation, axis labels and a description for a frame name.

        ``"LOS"``: the line of sight from Earth and two axes spanning the plane
        of sky, built as the RTN axes of the spacecraft's motion relative to
        Earth (PoS 1 along that motion, PoS 2 normal to it). ``"RTN"``: radial,
        transverse and normal axes of the orbit about ``center``. ``"J2000"``:
        no rotation.
        """
        if frame == "LOS":
            return "EARTH", ("LOS", "PoS 1", "PoS 2"), "line of sight (LOS) and plane of sky (PoS) from Earth"
        if frame == "RTN":
            return center, ("R", "T", "N"), f"RTN about the {str(center).title()}"
        if frame == "J2000":
            return None, ("x", "y", "z"), "J2000 axes"
        raise ValueError(f"frame must be one of {SolutionOD.ERROR_FRAMES}, got {frame!r}")

    @staticmethod
    def _truth_states(truth, epochs, frame, origin, body=None) -> np.ndarray:
        """
        (N, 6) states of a truth at ``epochs``, km and km/s: a Trajectory, read
        with its ``get_states``, or a body whose trajectory is in the kernel pool.

        A Trajectory that propagates ``body`` (one of several bodies of a
        truth state) gives that body's states; any other gives its own body's.
        """
        # A Trajectory answers itself, for the body asked for when it holds it;
        # a body is read from the kernel pool
        if hasattr(truth, "get_states"):
            holds = body is not None and hasattr(truth, "propagates") and truth.propagates(body)
            _, p, v = truth.get_states(epochs, frame=frame, origin=origin, **({"body": body} if holds else {}))
            return np.hstack([p.quantity.values, v.quantity.values])
        return np.asarray(scarabaeus.SpiceManager.get_states(truth, epochs, frame, origin).values, dtype=float)

    @staticmethod
    def _rtn_axes(states) -> np.ndarray:
        """
        (N, 3, 3) rotations whose rows are R, T, N of each (N, 6) state: R along
        the position, N along r × v, T = N × R.
        """
        states = np.asarray(states, dtype=float).reshape(-1, 6)
        r, v = states[:, :3], states[:, 3:]
        # R along r, N along r x v, T = N x R; rows of each 3x3
        R = r / np.linalg.norm(r, axis=1, keepdims=True)
        h = np.cross(r, v)
        N = h / np.linalg.norm(h, axis=1, keepdims=True)
        T = np.cross(N, R)
        return np.stack([R, T, N], axis=1)

    def _error_body(self, body=None):
        """The body whose errors are taken: ``body``, or the reference trajectory's."""
        if body is not None:
            return body
        ref = self._reference_trajectory
        return ref._single_body() if ref._is_multi_leg() else ref.body

    def state_errors(self, truth, epochs=None, source: str = "updates", use_smoothed: bool = True,
                     rtn_about=None, body=None):
        """
        Position and velocity errors against a truth, with their one-sigma.

        Two sources, which answer different questions:

        * ``"updates"``: the filter's estimate at each update
          (:meth:`estimate_history`, smoothed when asked for and available)
          with that update's own covariance. A consistency check of the
          filter. ``epochs`` must be update epochs; ``None`` takes every row.
        * ``"post_fit"``: the post-fit state (:meth:`propagate_state`) with
          the propagated covariance (:meth:`propagate_covariance`), at any
          epochs, outside the arc included. ``None`` takes the reference
          trajectory's epochs.

        The truth is read at the same epochs in the estimate's own frame and
        about its origin, so the two are compared in the same coordinates.

        Parameters
        ----------
        truth : :class:`~scarabaeus.Trajectory`, Body or str
            The truth: a trajectory, or a body whose trajectory is in the
            kernel pool.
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
        body : Body, str or int, optional
            The estimated body whose errors are taken, when the state holds
            several. Defaults to ``None``, the reference trajectory's body.
            ``truth`` is that body's truth.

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
        ets, err, cov = self._state_errors_covariance(truth, epochs, source, use_smoothed, rtn_about, body)
        return ets, err, np.sqrt(np.clip(np.diagonal(cov, axis1=1, axis2=2), 0.0, None))

    def mapped_state_errors(self, truth, epochs=None, frame: str = "LOS", center="SUN", source: str = "post_fit",
                            body=None, **mapping) -> dict:
        """
        Estimate minus truth and the estimate's covariance, in the axes that
        say most about a deep-space solution.

        What :meth:`state_errors` gives, resolved along the line of sight from
        Earth and the plane of sky, or the RTN axes about a body, with the full
        covariance. The input of :meth:`~scarabaeus.Plotting.plot_consistency`
        and :meth:`~scarabaeus.Plotting.plot_covariance_shape`: computed once,
        it feeds several plots.

        Parameters
        ----------
        truth : :class:`~scarabaeus.Trajectory`, Body or str
            The truth: a :class:`~scarabaeus.Trajectory` (a multi-leg one
            included), or a body whose trajectory is in the kernel pool (a
            truth SPK, or a reference ephemeris such as the flight
            reconstruction).
        epochs : :class:`~scarabaeus.EpochArray`, optional
            ``source="post_fit"``: any epochs, inside or after the data arc
            (required). ``"updates"``: update epochs, or ``None`` (default) for
            every update.
        frame : {"LOS", "RTN", "J2000"}
            ``"LOS"`` (default): the line of sight from Earth and the plane of
            sky, what Earth-based radiometric tracking does and does not
            measure. ``"RTN"``: the axes of the orbit about ``center``, in
            which a trajectory error evolves. ``"J2000"``: the estimate's own
            axes.
        center : str
            Center of the orbit for ``frame="RTN"``. Defaults to the Sun.
        source : {"post_fit", "updates"}
            ``"post_fit"`` (default): the post-fit state and covariance mapped
            to ``epochs`` (:meth:`propagate_state_covariance`). ``"updates"``:
            the filter's estimate and covariance at each update, smoothed when
            the solution has it (a consistency check of the filter).
        body : Body, str or int, optional
            The estimated body, when the state holds several. Defaults to the
            reference trajectory's body.
        **mapping
            ``"post_fit"``: passed to :meth:`propagate_state_covariance`
            (``use_smoothed``, ``lookback_s``, ``use_all_data``, ...).
            ``"updates"``: ``use_smoothed`` only.

        Returns
        -------
        dict
            ``t`` (TDB seconds), ``error`` (n, 6), ``covariance`` (n, 6, 6),
            ``axes`` (labels), ``frame``, ``center``, ``frame_text`` and
            ``measurement_epochs`` (the solution's timestamps, to mark the
            tracking periods).

        Raises
        ------
        ValueError
            If ``source`` is unknown, or ``"post_fit"`` has no ``epochs``.
        TypeError
            If ``"updates"`` is given a mapping option other than
            ``use_smoothed``.
        """
        # Axes and labels of the frame; LOS is RTN about the Earth
        center, axes, frame_text = self._error_frame(frame, center)
        use_smoothed = mapping.pop("use_smoothed", True)
        # Check the arguments each source takes
        if source == "updates":
            if mapping:
                raise TypeError(f"source='updates' takes use_smoothed only, not {sorted(mapping)}")
        elif source == "post_fit":
            if epochs is None:
                raise ValueError("source='post_fit' needs the epochs to map the solution to")
        else:
            raise ValueError(f"source must be 'post_fit' or 'updates', not {source!r}")
        # Errors and covariance rotated into the frame, plus what the plots label
        t, error, P = self._state_errors_covariance(truth, epochs, source, use_smoothed, center, body,
                                                    paired=True, **mapping)
        return {"t": t, "error": error, "covariance": P, "axes": axes, "frame": frame, "center": center,
                "frame_text": frame_text, "measurement_epochs": np.asarray(self.timestamps, dtype=float)}

    def _state_errors_covariance(self, truth, epochs, source, use_smoothed, rtn_about, body=None,
                                 paired=False, **mapping):
        """
        :meth:`state_errors` with the full (N, 6, 6) covariance instead of its
        sigmas.

        ``paired`` maps the post-fit state and covariance together
        (:meth:`propagate_state_covariance`, with ``mapping``), as
        :meth:`mapped_state_errors` does; otherwise they are mapped one after
        the other, as :meth:`state_errors` always has.
        """
        # Everything in km and km/s, for the body asked for
        km, kms = scarabaeus.SpiceManager._spc_pos_units, scarabaeus.SpiceManager._spc_vel_units
        body = self._error_body(body)

        if source == "updates":
            # The estimate and covariance of each update, read from the estimate history
            smoothed = bool(use_smoothed and self.deviation_smooth is not None)
            hist = self.estimate_history(smoothed=smoothed)
            if epochs is not None:
                hist = hist.select(hist.rows(epochs))
            ets = np.asarray(hist.epochs.et, dtype=float).ravel()
            pos, vel = hist["position", body], hist["velocity", body]
            est = np.hstack([
                pos.quantity.convert_to(km).values, vel.quantity.convert_to(kms).values
            ])
            hist.sigma(("position", body))  # raises without a covariance history
            # Unit factors to km and km/s, applied to the covariance blocks
            f = np.concatenate([
                np.full(3, float(np.asarray(ArrayWUnits(1.0, pos.quantity.units).convert_to(km).values).ravel()[0])),
                np.full(3, float(np.asarray(ArrayWUnits(1.0, vel.quantity.units).convert_to(kms).values).ravel()[0])),
            ])
            keys = [("position", body), ("velocity", body)]
            cov = np.block([[hist.covariance(a, b) for b in keys] for a in keys]) * np.outer(f, f)
            # Each row's frame and origin: its leg's
            legs = hist.legs if hist.legs is not None else np.full(len(ets), -1)
            frames = [pos.frame] * len(ets)
            origins = [
                self._state_template(None if leg < 0 else int(leg)).origin for leg in legs
            ]
        elif source == "post_fit":
            # The post-fit state and covariance mapped to the epochs
            if epochs is None:
                epochs = self._reference_trajectory.epoch
            ets = np.asarray(epochs.to(sys="TDB").et, dtype=float).ravel()
            epoch_array = EpochArray(ets, sys="TDB")
            if paired:
                pairs = self.propagate_state_covariance(epoch_array, use_smoothed=use_smoothed, **mapping)
                states, covs = [p[0] for p in pairs], [p[1] for p in pairs]
            else:
                states = self.propagate_state(epoch_array, use_smoothed=use_smoothed)
                covs = self.propagate_covariance(epoch_array, use_smoothed=use_smoothed)
            # Pick the body's position/velocity and their covariance block, row by row
            est = np.zeros((len(ets), 6))
            cov = np.zeros((len(ets), 6, 6))
            frames, origins = [], []
            for k, state in enumerate(states):
                # The body's position and velocity rows in this state
                row, found = 0, {}
                for name, size, _, _, owner, value in state.state:
                    if name in ("position", "velocity") and name not in found and self._owner_key_match(owner, body):
                        found[name] = (row, value)
                    row += size
                if len(found) < 2:
                    raise ValueError(f"the post-fit state has no position and velocity of {getattr(body, 'name', body)!r}")
                # Values and covariance block in km and km/s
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

        # The truth in each row's frame and about its origin, one read per (frame, origin)
        truth_states = np.full((len(ets), 6), np.nan)
        about = np.full((len(ets), 6), np.nan)
        groups = {}
        for k, (frame, origin) in enumerate(zip(frames, origins)):
            key = (frame.with_origin(None).name, getattr(origin, "spice_id", origin))
            groups.setdefault(key, (frame.with_origin(None), origin, []))[2].append(k)
        for frame, origin, rows in groups.values():
            ep = EpochArray(ets[rows], sys="TDB")
            truth_states[rows] = self._truth_states(truth, ep, frame, origin, body)
            if rtn_about is not None:
                # The truth about the RTN body, in the same axes as the errors
                about[rows] = self._truth_states(truth, ep, frame, rtn_about, body)
        # Errors: estimate minus truth
        err = est - truth_states
        if rtn_about is not None:
            # Rotate errors and covariance into the RTN axes of the truth about that body
            C = self._rtn_axes(about)
            R6 = np.zeros((len(ets), 6, 6))
            R6[:, :3, :3] = C
            R6[:, 3:, 3:] = C
            err = np.einsum("nij,nj->ni", R6, err)
            cov = R6 @ cov @ np.transpose(R6, (0, 2, 1))
        return ets, err, cov

    # ------------------------------------------------------------------------
    # The solution at one epoch
    # ------------------------------------------------------------------------

    @staticmethod
    def epoch_record(source, epoch=None) -> dict:
        """
        The metadata and epoch solution of a solution, laid out as
        :meth:`save` writes them.

        Parameters
        ----------
        source : SolutionOD, str, Path, dict or EstimateHistory
            A solution (its record is built with the full covariance), a saved
            one (a path, read; or its loaded dict, returned as it is), or, with
            ``epoch``, an estimate history.
        epoch : EpochArray or float, optional
            An update epoch: the estimate and covariance of that update
            (:meth:`EstimateHistory.epoch_record
            <scarabaeus.EstimateHistory.epoch_record>`), from the solution's
            estimate history (smoothed when it has one). Defaults to ``None``,
            the solution epoch.

        Returns
        -------
        dict
            ``metadata`` (``apriori``, ``state_components``, ...) and
            ``final["epoch_solution"]`` (``state``, ``covariance``, ``epoch``).
        """
        # At an update: from the (smoothed, if any) estimate history
        if epoch is not None:
            if hasattr(source, "estimate_history"):
                smoothed = getattr(source, "deviation_smooth", None) is not None
                source = source.estimate_history(smoothed=smoothed)
            return source.epoch_record(epoch)
        # A saved solution file
        if isinstance(source, (str, Path)):
            with open(source) as f:
                return json.load(f)
        if hasattr(source, "_epoch_solution") and hasattr(source, "_output_metadata"):  # a solution
            return {"metadata": source._output_metadata("full"), "final": {"epoch_solution": source._epoch_solution()}}
        # Already a record
        return source

    @staticmethod
    def solution_at_epoch(record, frame: str = "J2000", center="SUN", origin="SUN", truth=None,
                          truth_values=None) -> dict:
        """
        The a priori and the posterior of a solution at its epoch, position and
        velocity resolved in ``frame``.

        Parameters
        ----------
        record : dict
            What :meth:`epoch_record` returns: a solution's, a saved one's, or
            an update's (with a NaN a priori).
        frame : {"LOS", "RTN", "J2000"}, optional
            Axes of position and velocity, as in :meth:`mapped_state_errors`:
            the line of sight from Earth and the plane of sky, RTN about
            ``center`` (of the posterior state), or J2000. Defaults to
            ``"J2000"``.
        center : str, optional
            Center of ``frame="RTN"``. Defaults to the Sun.
        origin : str, optional
            Origin of the solution's state. Defaults to the Sun.
        truth : Body or Trajectory, optional
            Read at the epoch for the true position and velocity. With several
            bodies in the state, it is the truth of the body it names (same
            SPICE id or name), or of the first one when it names none.
        truth_values : dict, optional
            ``{component name: true value}`` for the other components, or
            ``{(name, owner name): true value}`` for one owner's.

        Returns
        -------
        dict
            ``prior_x``, ``prior_P``, ``post_x``, ``post_P`` and ``true_x``
            (NaN where unknown), ``components`` (the record's
            ``state_components``), ``axes`` (labels of the position and
            velocity axes) and ``epoch`` (TDB seconds). With considered
            parameters ``post_P`` is the consider covariance. Each body's
            position and velocity are rotated into the axes of its own state.
        """
        # A priori and posterior state and covariance from the record
        meta, final = record["metadata"], record["final"]["epoch_solution"]
        prior_x = np.asarray(meta["apriori"]["state"], dtype=float)
        prior_P = np.asarray(meta["apriori"]["covariance"], dtype=float)
        post_x = np.asarray(final["state"], dtype=float)
        # With considered parameters the data-only covariance is not the honest one (and in 2.0 it is not
        # even positive semi-definite); the consider covariance includes their uncertainty.
        consider = final.get("covariance_consider")
        post_P = np.asarray(consider if consider is not None else final["covariance"], dtype=float)
        epoch = float(final["epoch"])
        true_x = np.full(prior_x.size, np.nan)

        # Position and velocity indices of each body (owner) with both, in state order
        components = meta["state_components"]
        bodies = {}
        for c in components:
            if c["name"] in ("position", "velocity"):
                owner = (c.get("spice_id"), c.get("owner"))
                bodies.setdefault(owner if any(o is not None for o in owner) else None, {})[c["name"]] = c
        bodies = {owner: np.r_[c["position"]["index_start"]:c["position"]["index_end"],
                               c["velocity"]["index_start"]:c["velocity"]["index_end"]]
                  for owner, c in bodies.items() if set(c) == {"position", "velocity"}}
        axes = ("x", "y", "z")
        if bodies:
            epochs = EpochArray([epoch], sys="TDB")
            if truth is not None:
                # The body the truth names, else the first one
                named = [owner for owner in bodies if owner is not None and (
                    (owner[0] is not None and owner[0] == getattr(truth, "spice_id", None))
                    or (owner[1] is not None and str(owner[1]).lower() == str(getattr(truth, "name", "")).lower()))]
                pv = bodies[named[0] if named else next(iter(bodies))]
                true_x[pv] = truth.get_state(epochs, reference_frame="J2000", origin=origin).quantity.values
            center, frame_axes, _ = SolutionOD._error_frame(frame, center)
            if center is not None:
                # Rotate each body's position and velocity into the RTN axes of its posterior about the center
                center_state = scarabaeus.CelestialBody.from_constants(center).get_state(
                    epochs, reference_frame="J2000", origin=origin).quantity.values
                R = np.eye(prior_x.size)
                for pv in bodies.values():
                    relative = post_x[pv] - center_state
                    A = scarabaeus.DynamicalUtils.rtn(relative[:3], relative[3:])[0].T
                    R[np.ix_(pv, pv)] = np.kron(np.eye(2), A)
                # Rotate deviations about the a priori, so the a-priori value maps to itself
                unknown = np.isnan(true_x)  # elements without a truth stay without one
                prior_x, post_x, true_x = R @ prior_x, R @ post_x, R @ np.nan_to_num(true_x, nan=0.0)
                true_x[unknown] = np.nan
                prior_P, post_P = R @ prior_P @ R.T, R @ post_P @ R.T
                axes = frame_axes
        # Known true values of the other components: by (name, owner), else by name
        values = {(k if isinstance(k, tuple) else (k, None)): v for k, v in (truth_values or {}).items()}
        for c in components:
            owner = str(c.get("owner") or "").lower()
            match = next((v for (name, who), v in values.items() if name == c["name"] and who is not None
                          and str(getattr(who, "name", who)).lower() == owner), values.get((c["name"], None)))
            if match is not None:
                true_x[c["index_start"]:c["index_end"]] = np.atleast_1d(match)

        return dict(prior_x=prior_x, prior_P=prior_P, post_x=post_x, post_P=post_P, true_x=true_x,
                    components=components, axes=axes, epoch=epoch)

    @staticmethod
    def _body_state_entries(state: StateArray, body=None):
        """
        Pick one body's position and velocity out of the state vector.

        Walks the state components once, so the values and the rows they occupy
        in the flat state vector — and therefore in the covariance — come back
        together.

        Parameters
        ----------
        state : StateArray
            State to search.
        body : Body or int, optional
            The body, or its SPICE ID. May be omitted when the state carries a
            single position.

        Returns
        -------
        quantities : tuple of ArrayWUnits
            Position and velocity, in whatever units the state carries them.
        indices : numpy.ndarray
            The six rows those components occupy, position first.

        Raises
        ------
        ElementConversionError
            If the body is absent, or omitted while the state holds several.

        Notes
        -----
        The values cannot be read off ``StateArray.values0`` by index: that
        array carries one unit per component rather than one per element, so
        indexing it element-wise walks off the end of the units.
        """
        spice_id = getattr(body, "spice_id", body)
        found = {"position": [], "velocity": []}
        start = 0
        for entry in state.state:
            name, size, owner = entry[0], entry[1], entry[4]
            if name in found:
                owner_id = getattr(owner, "spice_id", None)
                if spice_id is None or owner_id == spice_id:
                    found[name].append(
                        (entry[5].quantity, np.arange(start, start + size), owner_id)
                    )
            start += size

        for name, matches in found.items():
            if len(matches) == 1:
                continue
            if not matches:
                raise SolutionOD.ElementConversionError(
                    f"no '{name}' for body {spice_id!r} in the state vector."
                )
            raise SolutionOD.ElementConversionError(
                f"the state vector carries {len(matches)} '{name}' components, "
                f"owned by {[owner_id for _, _, owner_id in matches]}; name the "
                "one to convert with the 'body' argument."
            )

        position, position_rows, _ = found["position"][0]
        velocity, velocity_rows, _ = found["velocity"][0]
        return (position, velocity), np.concatenate([position_rows, velocity_rows])

    @staticmethod
    def _resolve_grav_param(state: StateArray, grav_param=None) -> float:
        """
        Gravitational parameter to build elements with, in km^3/s^2.

        Parameters
        ----------
        state : StateArray
            State whose ``origin`` supplies the default.
        grav_param : float, ArrayWUnits or CelestialBody, optional
            An explicit value, or a body to read it from. A bare number is
            interpreted as km^3/s^2; a unit-bearing value is converted. Defaults
            to the state's origin.

        Returns
        -------
        float
            The gravitational parameter in km^3/s^2.

        Raises
        ------
        ElementConversionError
            If the selected body/value has no gravitational parameter.
        TypeError or ValueError
            If the resolved value cannot be converted to a floating-point scalar.

        Notes
        -----
        Unit-conversion errors propagate to the caller. For an ArrayWUnits
        value, only the first flattened entry is read; this helper does not
        check positivity or finiteness of the resulting gravitational parameter.
        """
        if grav_param is None:
            grav_param = state.origin
        # A body was handed in rather than a number.
        grav_param = getattr(grav_param, "grav_param", grav_param)
        if grav_param is None:
            raise SolutionOD.ElementConversionError(
                f"no gravitational parameter for origin {state.origin!r}; pass one "
                "with the 'grav_param' argument."
            )
        if isinstance(grav_param, ArrayWUnits):
            grav_param = grav_param.convert_to(Units.get_units("km") ** 3 / sec**2)
            return float(np.asarray(grav_param.values).ravel()[0])
        return float(grav_param)

    def create_JSON(
        self,
        filepath: Union[str, Path],
        fmt: str = None,
    ) -> None:
        """
        Export solution results to a JSON or pickle file.

        Parameters
        ----------
        filepath : str or Path
            Path to the output file.
        fmt : {"json", "pickle"}, optional
            On-disk format. When ``None`` (default) it is inferred from the file
            extension (``.pkl`` gives pickle, otherwise JSON); when given explicitly,
            the file extension is normalised to match.

        Notes
        -----
        Holds the same fields as the ``final`` block of :meth:`save`, with
        the metadata of :meth:`save` plus ``n_epochs`` at the top level, but
        no iteration history.
        """
        filepath = with_format_suffix(filepath, fmt)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        output_dict = {
            "metadata": {
                "n_epochs": self.n_epochs,
                "n_states": self.n_states,
                "is_covariance_analysis": self.is_covariance_analysis,
                **self._output_metadata(
                    "full" if self._full_covariance_output(True) else "diagonals"
                ),
            },
            **self._solution_to_dict(final=True),
            "epoch_solution": self._guarded_epoch_solution(),
        }

        dump(output_dict, filepath, fmt=fmt)
        if Verbosity.resolve() >= Verbosity.SUMMARY:
            print(f"SolutionOD: saved to {filepath}")

    def UQ_compute(
        self,
        particle_states: Optional[np.ndarray] = None,
        confidence_levels: Optional[List[float]] = None,
    ) -> Dict:
        """
        Compute and store weighted uncertainty metrics for particle filters.

        Computes mean, std, covariances, high-order statistical moments (skewness, kurtosis),
        weighted percentiles, and effective sample size from particle distributions.

        Parameters
        ----------
        particle_states : np.ndarray, optional
            Finite states with nonempty shape (n_particles, n_states, n_epochs).
            If None, read ``filter.particles``. Values use each state component's
            native units.
        confidence_levels : list of float, optional
            Central interval probabilities strictly between 0 and 1. Defaults
            to [0.68, 0.95, 0.997]. Bounds use weighted empirical quantiles.

        Returns
        -------
        dict
            Mean, standard deviation, skewness and excess kurtosis arrays of
            shape (n_epochs, n_states); a list of (n_states, n_states)
            population covariances; ``percentiles[level]`` arrays of shape
            (n_epochs, n_states, 2), lower bound first; and an
            ``effective_sample_size`` array of shape (n_epochs,). Mean, standard
            deviation and bounds use component units; covariance uses their
            pairwise products. The same dictionary is saved as ``uq_metrics``.

        Raises
        ------
        ValueError
            If particle data is missing/nonfinite or its shape is invalid;
            weights are invalid or have zero mass; or levels are outside (0,1).

        Notes
        -----
        ``filter.weights`` may have shape (n_particles,) for static weights or
        (n_particles, n_epochs) for time-dependent weights. Missing weights
        imply a uniform distribution. Weights must be finite and nonnegative;
        they are normalized separately at each epoch without changing the
        filter. Covariance uses the weighted population moment (no N-1 sample
        correction), so its diagonal agrees with the squared returned standard
        deviations. Effective sample size is 1 / sum(w**2) using normalized w.
        Zero-variance components have zero skewness and excess kurtosis.
        """
        if particle_states is None:
            if hasattr(self.filter, "particles"):
                particle_states = self.filter.particles
            else:
                raise ValueError("No particle data available for UQ computation")

        particle_states = np.asarray(particle_states, dtype=float)
        if (particle_states.ndim != 3 or min(particle_states.shape) == 0
                or not np.isfinite(particle_states).all()):
            raise ValueError("Particles must be finite with nonempty shape (particles, states, epochs).")
        confidence_levels = list([0.68, 0.95, 0.997] if confidence_levels is None else confidence_levels)
        if any(not np.isfinite(level) or not 0 < level < 1 for level in confidence_levels):
            raise ValueError("Confidence levels must be finite and strictly between zero and one.")
        n_particles, n_states, n_epochs = particle_states.shape

        uq_results = {
            "n_particles": n_particles,
            "n_epochs": n_epochs,
            "confidence_levels": confidence_levels,
        }

        # Initialize arrays
        means = np.zeros((n_epochs, n_states))
        stds = np.zeros((n_epochs, n_states))
        skewness = np.zeros((n_epochs, n_states))
        kurtosis = np.zeros((n_epochs, n_states))
        covariances = []
        percentiles = {
            level: np.zeros((n_epochs, n_states, 2)) for level in confidence_levels
        }

        # Extract weights if available
        weights = None
        if hasattr(self.filter, "weights"):
            weights = self.filter.weights
        if weights is None:
            weights = np.ones((n_particles, n_epochs))
        else:
            weights = np.asarray(weights, float)
            if weights.shape == (n_particles,):
                weights = np.broadcast_to(weights[:, None], (n_particles, n_epochs))
        if (weights.shape != (n_particles, n_epochs) or not np.isfinite(weights).all()
                or (weights < 0).any() or (weights.max(axis=0) <= 0).any()):
            raise ValueError("Weights must be finite, nonnegative and have positive mass at each epoch.")
        # Scale first to avoid overflow when unnormalized weights are large.
        weights = weights / weights.max(axis=0)
        weights = weights / weights.sum(axis=0)

        for k in range(n_epochs):
            particles_k = particle_states[:, :, k]

            w_k = weights[:, k]

            # Mean, std, covariance
            mean_k = np.average(particles_k, weights=w_k, axis=0)
            var_k = np.average((particles_k - mean_k) ** 2, weights=w_k, axis=0)
            std_k = np.sqrt(var_k)
            means[k] = mean_k
            stds[k] = std_k
            centered = particles_k - mean_k
            # Population covariance of the weighted empirical distribution,
            # consistent with the returned standard deviations (also for N=1).
            covariances.append((centered.T * w_k) @ centered)

            # High-order moments
            for i in range(n_states):
                if std_k[i] > 1e-12:
                    z = (particles_k[:, i] - mean_k[i]) / std_k[i]
                    skewness[k, i] = np.average(z**3, weights=w_k)
                    kurtosis[k, i] = np.average(z**4, weights=w_k) - 3.0

            # Weighted percentiles
            for level in confidence_levels:
                lower_pct = (1 - level) / 2 * 100
                upper_pct = (1 + level) / 2 * 100
                for i in range(n_states):
                    sorted_idx = np.argsort(particles_k[:, i])
                    sorted_particles = particles_k[sorted_idx, i]
                    cumsum_weights = np.cumsum(w_k[sorted_idx])
                    lower_idx = min(
                        np.searchsorted(cumsum_weights, lower_pct / 100.0),
                        n_particles - 1,
                    )
                    upper_idx = min(
                        np.searchsorted(cumsum_weights, upper_pct / 100.0),
                        n_particles - 1,
                    )
                    percentiles[level][k, i, 0] = sorted_particles[lower_idx]
                    percentiles[level][k, i, 1] = sorted_particles[upper_idx]

        uq_results["mean"] = means
        uq_results["std"] = stds
        uq_results["covariances"] = covariances
        uq_results["skewness"] = skewness
        uq_results["kurtosis"] = kurtosis
        uq_results["percentiles"] = percentiles

        # Effective sample size
        uq_results["effective_sample_size"] = 1.0 / np.sum(weights**2, axis=0)
        self.uq_metrics = uq_results
        return uq_results

    def print_stats(
        self,
        verbose: Union[int, bool] = True,
    ) -> None:
        """
        Print a statistical summary of the OD solution.

        A report: it prints when called, whatever the library default
        (:class:`~scarabaeus.Verbosity`).

        Parameters
        ----------
        verbose : int or bool, optional
            ``2`` (or ``True``, the default) prints every section; ``1`` the
            overview, particle, NIS and smoother sections, without the
            chi-squared test and the covariance; ``0`` (or ``False``) nothing.
        """
        level = Verbosity.resolve(verbose)
        if level < Verbosity.SUMMARY:
            return
        full = level >= Verbosity.FULL

        Verbosity.banner("SolutionOD: statistics")
        Verbosity.fields([
            ("epochs", self.n_epochs),
            ("states", self.n_states),
            ("covariance analysis", "yes" if self.is_covariance_analysis else "no"),
        ])

        # Particle statistics, as written by UQ_compute
        if self.uq_metrics is not None:
            ess = np.asarray(self.uq_metrics["effective_sample_size"], dtype=float)
            std_final = np.asarray(self.uq_metrics["std"], dtype=float)[-1]
            skew_final = np.abs(np.asarray(self.uq_metrics["skewness"][-1], dtype=float))
            kurt_final = np.abs(np.asarray(self.uq_metrics["kurtosis"][-1], dtype=float))
            Verbosity.heading("SolutionOD: particles")
            Verbosity.fields([
                ("particles", self.uq_metrics["n_particles"]),
                ("epochs", self.uq_metrics["n_epochs"]),
                ("mean effective sample size", f"{float(np.mean(ess)):.1f}"),
                ("final max std", f"{float(np.max(std_final)):.6e}"),
                ("final max |skewness|", f"{float(np.max(skew_final)):.4f}"),
                ("final max |kurtosis|", f"{float(np.max(kurt_final)):.4f}"),
            ])

        # Chi-squared test
        # ``postfits`` is the ``{dataset: [[residual, sigma], ...]}`` mapping;
        # the cost is the sum of the squared normalized residuals.
        chi_squared, n_measurements = (
            self.filter._cost_function(self.postfits)
            if self.postfits is not None
            else (float("nan"), 0)
        )
        degrees_of_freedom = n_measurements - self.n_states
        if n_measurements > 0 and degrees_of_freedom > 0 and full:
            normalized_chi_squared = chi_squared / degrees_of_freedom
            # Rule of thumb: normalized chi-squared should be close to 1. Below,
            # the residuals are smaller than their sigmas: the noise assumed is
            # too large and the covariance pessimistic. Above, the reverse.
            if normalized_chi_squared < 0.5:
                status = "the filter may be under-confident (χ²/dof < 0.5)"
            elif normalized_chi_squared > 2.0:
                status = "the filter may be over-confident (χ²/dof > 2)"
            else:
                status = "the filter appears well tuned"
            Verbosity.heading("SolutionOD: chi-squared test")
            Verbosity.fields([
                ("chi-squared", f"{chi_squared:.4f}"),
                ("degrees of freedom", degrees_of_freedom),
                ("χ²/dof", f"{normalized_chi_squared:.4f}, {status}"),
            ])

        # NIS statistics
        if self.debug is not None and "nis_statistics" in self.debug:
            nis = self.debug["nis_statistics"]
            nis_clean = nis[~np.isnan(nis)]
            if len(nis_clean) > 0:
                Verbosity.heading("SolutionOD: normalized innovation squared")
                Verbosity.fields([
                    ("mean", f"{np.mean(nis_clean):.4f}"),
                    ("std", f"{np.std(nis_clean):.4f}"),
                    ("min", f"{np.min(nis_clean):.4f}"),
                    ("max", f"{np.max(nis_clean):.4f}"),
                ])

        # Covariance information, 1-sigma, at the first and last epochs
        if self.covariance_est is not None and full:
            def sigmas(covariance, block, unit):
                std = np.sqrt(np.diag(covariance)[block])
                values = "  ".join(f"{value:.6e}" for value in std)
                return f"{values} {unit}, RSS {np.linalg.norm(std):.6e} {unit}"

            Verbosity.heading("SolutionOD: covariance (1σ)")
            Verbosity.fields([
                ("initial position", sigmas(self.covariance_est[0], slice(0, 3), "km")),
                ("final position", sigmas(self.covariance_est[-1], slice(0, 3), "km")),
                ("initial velocity", sigmas(self.covariance_est[0], slice(3, 6), "km/s")),
                ("final velocity", sigmas(self.covariance_est[-1], slice(3, 6), "km/s")),
            ])

        # Smoothed solution info
        if self.deviation_smooth is not None:
            Verbosity.heading("SolutionOD: smoothed solution")
            if self.covariance_smooth is not None:
                smoothed_pos_std = np.sqrt(np.diag(self.covariance_smooth[-1])[:3])
                Verbosity.fields([
                    ("final position 1σ, RSS", f"{np.linalg.norm(smoothed_pos_std):.6e} km"),
                ])
            else:
                Verbosity.fields([("covariance", "not kept")])

    def serialize(
        self,
        filepath: Union[str, Path],
        protocol: int = pickle.HIGHEST_PROTOCOL,
    ) -> None:
        """
        Serialize SolutionOD object to binary format using pickle.

        Parameters
        ----------
        filepath : str or Path
            Path to output pickle file.
        protocol : int, optional
            Pickle protocol version. Defaults to highest available.

        Notes
        -----
        The filter object reference is NOT serialized to avoid circular dependencies
        and large file sizes. Stored solution arrays, any already-computed
        absolute-state cache, residual epochs, full update timeline, frame/units,
        state components, sequence layout, run metadata (a priori, convergence,
        provenance), the epoch solution and multi-arc global results are
        preserved. Serializing does not force the lazy absolute-state cache to
        be evaluated.
        Reattach the matching fitted filter on deserialization to use trajectory
        or STM methods; propagators and SPICE kernels are not embedded.
        """
        filepath = Path(filepath)

        # Run metadata and the epoch solution need the live filter; failing to
        # build them must not block the pickle.
        try:
            run_metadata = self._run_metadata()
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"SolutionOD: run metadata not serialized: {exc}", RuntimeWarning)
            run_metadata = {}

        # Create a copy of the object's state without the filter reference
        state_dict = {
            "output_settings": self.output_settings,
            "timestamps": self.timestamps,
            "deviation_est": self.deviation_est,
            "deviation_cumulative": self.deviation_cumulative,
            "state_est": self._state_est_cache,
            "deviation_smooth": self.deviation_smooth,
            "covariance_est": self.covariance_est,
            "covariance_smooth": self.covariance_smooth,
            "covariance_consider": self.covariance_consider,
            "covariance_consider_smooth": self.covariance_consider_smooth,
            "covariance_states": self.covariance_states,
            "covariance_fill": self.covariance_fill,
            "covariance_fill_smooth": self.covariance_fill_smooth,
            "covariance_epoch": self.covariance_epoch,
            "covariance_consider_epoch": self.covariance_consider_epoch,
            "prefits": self.prefits,
            "postfits": self.postfits,
            "postfits_smoother": self.postfits_smoother,
            "uq_metrics": self.uq_metrics,
            "debug": self.debug,
            "n_states": self.n_states,
            "is_covariance_analysis": self.is_covariance_analysis,
            "timeline": self._timeline_epochs(),
            "state_frame": self._state_frame,
            "state_units": self._state_units,
            "state_components": getattr(self, "_state_components", []),
            "run_metadata": run_metadata,
            "epoch_solution": self._guarded_epoch_solution(),
            "prefit_epochs": self.prefit_epochs,
            "postfit_epochs": self.postfit_epochs,
            "postfit_epochs_smooth": self.postfit_epochs_smooth,
            "dataset_types": self.dataset_types,
            "dataset_units": self.dataset_units,
            "multi_arc_global": self.multi_arc_global,
            "sequence_extras": self._sequence_extras(),
            "filter_metadata": {
                name: getattr(self.filter, name, default)
                for name, default in (("has_consider", False), ("flag_sequence", False),
                                      ("legs_epochs", None), ("legs_n", None),
                                      ("events_epochs", None))
            },
        }

        # Serialize to file
        with open(filepath, "wb") as f:
            pickle.dump(state_dict, f, protocol=protocol)

        if Verbosity.resolve() >= Verbosity.SUMMARY:
            print(
                f"SolutionOD: serialized to {filepath}, "
                f"{filepath.stat().st_size / 1024:.2f} KB"
            )

    @classmethod
    def deserialize(
        cls,
        filepath: Union[str, Path],
        filter_obj: Optional[FilterOD] = None,
    ) -> "SolutionOD":
        """
        Deserialize SolutionOD object from binary file.

        Parameters
        ----------
        filepath : str or Path
            Path to pickle file.
        filter_obj : FilterOD, optional
            Matching fitted filter, needed for trajectory queries and STM
            mappings. If None, create a metadata-only placeholder for inspecting
            stored results and exporting them again.

        Returns
        -------
        SolutionOD
            Deserialized solution object.

        Raises
        ------
        FileNotFoundError
            If file does not exist.

        Notes
        -----
        Files written before timeline, residual-epoch and frame/unit metadata
        were saved remain readable: absent metadata defaults to None and the
        measurement timestamps serve as the fallback timeline. Missing sequence
        event metadata cannot be reconstructed without the original filter.
        Loading does not initialize or rerun the supplied filter. Only load
        pickle files from trusted sources.
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        # Load state dictionary
        with open(filepath, "rb") as f:
            state_dict = pickle.load(f)

        # Create a minimal filter object if none provided
        if filter_obj is None:
            # Create placeholder - user will need to provide actual filter for full functionality
            class PlaceholderFilter:
                def __init__(self, n_states, is_cov_analysis):
                    self.n = n_states
                    self.covariance_analysis = is_cov_analysis
                    self.settings = type(
                        "obj", (object,), {"output": state_dict["output_settings"]}
                    )()

            filter_obj = PlaceholderFilter(
                state_dict["n_states"], state_dict["is_covariance_analysis"]
            )
            for name, value in state_dict.get("filter_metadata", {}).items():
                setattr(filter_obj, name, value)

        # Create solution object
        solution = cls.__new__(cls)
        solution._filter = filter_obj
        solution.output_settings = state_dict["output_settings"]
        solution.timestamps = state_dict["timestamps"]
        solution.deviation_est = state_dict["deviation_est"]
        solution.deviation_cumulative = state_dict.get("deviation_cumulative")
        solution.state_est = state_dict.get("state_est")
        solution.deviation_smooth = state_dict["deviation_smooth"]
        solution.covariance_est = state_dict["covariance_est"]
        solution.covariance_smooth = state_dict["covariance_smooth"]
        solution.covariance_consider = state_dict["covariance_consider"]
        solution.covariance_consider_smooth = state_dict.get("covariance_consider_smooth")
        solution.covariance_states = state_dict.get("covariance_states")
        solution.covariance_fill = state_dict.get("covariance_fill")
        solution.covariance_fill_smooth = state_dict.get("covariance_fill_smooth")
        solution.covariance_epoch = state_dict.get("covariance_epoch")
        solution.covariance_consider_epoch = state_dict.get("covariance_consider_epoch")
        solution.prefits = state_dict["prefits"]
        solution.postfits = state_dict["postfits"]
        solution.postfits_smoother = state_dict["postfits_smoother"]
        solution.uq_metrics = state_dict["uq_metrics"]
        solution.debug = state_dict["debug"]
        solution.timeline = state_dict.get("timeline")
        solution._state_frame = state_dict.get("state_frame")
        solution._state_units = state_dict.get("state_units")
        solution._state_components = state_dict.get("state_components", [])
        solution._saved_run_metadata = state_dict.get("run_metadata", {})
        solution._created_utc = solution._saved_run_metadata.get(
            "provenance", {}).get("created_utc")
        solution._saved_epoch_solution = state_dict.get("epoch_solution")
        solution.prefit_epochs = state_dict.get("prefit_epochs")
        solution.postfit_epochs = state_dict.get("postfit_epochs")
        solution.postfit_epochs_smooth = state_dict.get("postfit_epochs_smooth")
        solution.dataset_types = state_dict.get("dataset_types")
        solution.dataset_units = state_dict.get("dataset_units")
        solution.multi_arc_global = state_dict.get("multi_arc_global")
        solution._saved_sequence_extras = state_dict.get("sequence_extras", {})

        if Verbosity.resolve() >= Verbosity.SUMMARY:
            print(f"SolutionOD: deserialized from {filepath}")
        return solution

    def estimated_trajectory(self, epochs: EpochArray, use_smoothed: bool = True):
        """
        Computes the estimated trajectory (position, velocity, parameters) at filter
        measurement epochs.

        This method is only valid at the epochs where the filter processed measurements
        (i.e. the epochs stored in ``solution.timestamps``).  Passing any other epoch
        raises a ``ValueError`` — use :meth:`propagate_state` for arbitrary epochs,
        including epochs outside the measurement arc.

        Parameters
        ----------
        epochs : EpochArray
            The measurement epochs at which to evaluate the estimated trajectory.
            Every epoch must match an entry in ``solution.timestamps`` to within
            one microsecond. Queries snap to the matched stored epoch.
        use_smoothed : bool, optional
            If True and a smoothed solution is available, use the smoothed deviations;
            otherwise use the filtered deviations.  Defaults to True.

        Returns
        -------
        estimated_pos : numpy.ndarray, shape (n, 3)
            Estimated position at each epoch [km], of the reference
            trajectory's own body (each leg's), wherever it sits in the state.
        estimated_vel : numpy.ndarray, shape (n, 3)
            Estimated velocity at each epoch [km/s], of the same body.
        estimated_params : numpy.ndarray or list or None
            Estimated parameters at each requested epoch, in state order and
            the units of the filter's state, or ``None`` if absent: those the
            reference trajectory carries (its body's, and those of owners no
            trajectory propagates, such as a station's bias). For sequences, a
            list per leg holding every parameter of the leg, containing only
            the requested rows for that leg, in request order (empty for
            unrequested legs).

        Raises
        ------
        ValueError
            If any requested epoch does not correspond to a filter measurement epoch
            (use :meth:`propagate_state` for arbitrary epochs), or the state holds
            no position and velocity of the reference trajectory's body.
        """
        t_req = np.asarray(epochs.et, float).ravel()
        if len(t_req) == 0:
            return np.empty((0, 3)), np.empty((0, 3)), None
        t_meas = np.asarray(self.timestamps, float).ravel()
        if not np.isfinite(t_req).all():
            raise ValueError("Estimated trajectory epochs must be finite.")
        try:
            matched = [float(t_meas[self._matching_epoch_index(t_meas, t)]) for t in t_req]
        except ValueError as error:
            raise ValueError(
                "estimated_trajectory() requires filter measurement epochs; "
                "use solution.propagate_state(epochs) for arbitrary epochs."
            ) from error
        timeline, deviations, _ = self._deviation_history(use_smoothed)
        trajectory = self._reference_trajectory
        if trajectory is None:
            raise ValueError("Filter has no trajectory attached.")
        sequence = getattr(self.filter, "flag_sequence", False)
        legs = [self._leg_index_for_epoch(t) if sequence else None for t in matched]
        for t, leg in zip(matched, legs):
            if sequence and leg is None:
                raise ValueError(f"Measurement epoch {t} does not belong to a sequence leg.")
        groups = {}
        for k, leg in enumerate(legs):
            groups.setdefault(leg, []).append(k)

        km, kms = SpiceManager._spc_pos_units, SpiceManager._spc_vel_units
        n = len(matched)
        positions, velocities = np.zeros((n, 3)), np.zeros((n, 3))
        parameters = [np.empty(0)] * n
        for leg, ks in groups.items():
            ts = np.asarray([matched[k] for k in ks], dtype=float)
            entries = list(self._state_template(leg, ts[0]).state)
            # Every component's reference at the leg's epochs, plus its correction
            reference = self._reference_values(ts, entries, leg)
            dev = np.stack([self._full_deviation(deviations[self._matching_epoch_index(timeline, t)], entries)
                            for t in ts])
            estimated, column = {}, 0
            for entry, base in zip(entries, reference):
                size = int(entry[1])
                estimated[id(entry)] = np.asarray(base, dtype=float).reshape(len(ts), -1) + dev[:, column:column + size]
                column += size
            # The reference trajectory's own body, wherever it sits in the state
            own = (trajectory._legs[leg]["body"] if leg is not None and trajectory._is_multi_leg()
                   else trajectory.body)
            key = Trajectory._body_key(own)
            for name, native, out in (("position", km, positions), ("velocity", kms, velocities)):
                entry = next((e for e in entries if e[0] == name and Trajectory._is_body(e[4], key)), None)
                if entry is None:
                    raise ValueError(
                        f"The state holds no {name} of {getattr(own, 'name', own)}, "
                        "the reference trajectory's body.")
                values = estimated[id(entry)][:, :3]
                units = entry[5].quantity.units
                if units is not None and units != native:
                    values = np.asarray(ArrayWUnits(values, units).convert_to(native).values, dtype=float)
                out[ks] = values
            # The parameters the reference trajectory carries: its body's, and
            # those of owners nobody propagates (a sequence leg carries them all)
            own_id = None if sequence else getattr(own, "spice_id", None)
            selected = StateDefinition.parameter_entries(entries, own_id, own_id)
            for j, k in enumerate(ks):
                parameters[k] = (np.concatenate([estimated[id(e)][j] for e in selected])
                                 if selected else np.empty(0))
        if not any(len(p) for p in parameters):
            output_parameters = None
        elif sequence:
            output_parameters = [[parameters[k] for k in range(n) if legs[k] == leg]
                                 for leg in range(len(self.filter.legs_epochs))]
        else:
            output_parameters = np.stack(parameters)
        return positions, velocities, output_parameters

    def map_state_deviation_to_epoch(
        self, map_back_sequence: bool = False, use_smoothed: bool = True
    ):
        r"""Map corrections to their nominal initial epochs using STM ratios.

        Parameters
        ----------
        map_back_sequence : bool, optional
            For sequences, False (default) maps each leg's own correction to
            its start. True starts with the final leg's correction and maps
            backward through earlier legs using the filter's definition-node
            maps. Both modes return a list in forward leg order. Ignored for
            continuous arcs.
        use_smoothed : bool, optional
            Use the first smoothed epoch in each selected arc/leg if a nonempty
            smoothed history is stored. Otherwise use its last filtered epoch.
            Defaults to True. The last update wins at simultaneous epochs.

        Returns
        -------
        ndarray or list of ndarray
            Correction at the nominal initial epoch for a continuous arc, or
            one correction per sequence leg start. Each vector uses its model's
            component order, units and frames, with storage padding removed.
            If no deviation history exists, return a zero vector sized from
            ``filter.n`` (falling back to ``filter.n_states`` or 6 for minimal
            filter objects).

        Raises
        ------
        ValueError
            If the timeline is invalid, the trajectory is unavailable, or a
            sequence leg contains no deviation rows.
        numpy.linalg.LinAlgError
            If a reference STM is singular.

        Notes
        -----
        A correction at stored epoch r is mapped to initial epoch s as

        .. math::

            \delta x(s) = \Phi(s,t_0)\Phi(r,t_0)^{-1}\delta x(r).

        The first measurement may follow the initial epoch, and the stored
        initial STM need not be identity. Both are handled explicitly. Shared
        sequence nodes belong to the later leg. A later leg's correction is
        first taken back across that leg's first STM (an impulsive burn's jump,
        identity otherwise), since the node lies before the burn. Mapping
        through nodes uses the filter's existing definition transformations;
        it does not run a smoother or add new observations. States a later leg
        drops (e.g. the
        parameters of a burn followed by a coast) are recovered from the
        forward solution at the node when the filter stored one (LKF, SRIF,
        SRIFB, LSB), see :meth:`FilterOD._map_back_across_node`.

        See Also
        --------
        propagate_state : Map and combine corrections with nominal states.
        """
        smooth = (use_smoothed and self.deviation_smooth is not None
                  and len(self.deviation_smooth) > 0)
        source = self.deviation_smooth if smooth else self.deviation_est
        if source is None or len(source) == 0:
            n = getattr(self.filter, "n", getattr(self.filter, "n_states", 6))
            return np.zeros(n)
        timeline, deviations, _ = self._deviation_history(use_smoothed)
        trajectory = self._reference_trajectory
        if trajectory is None:
            raise ValueError("Filter has no trajectory attached.")

        def map_to_start(t, dx, leg=None):
            r"""Map a deviation from a stored epoch to the initial epoch.

            Parameters
            ----------
            t : float
                Stored epoch of ``dx``, TDB seconds past J2000.
            dx : numpy.ndarray
                Deviation at ``t``, in state order.
            leg : int, optional
                Sequence leg ``t`` belongs to; the deviation is then trimmed
                to that leg's states and mapped to the leg's first epoch.
                Defaults to ``None``, a single arc mapped to the epoch of
                ``propagator.full_state_vector``.

            Returns
            -------
            numpy.ndarray
                :math:`\Phi(s,t_0)\Phi(t,t_0)^{-1}\delta x(t)`.

            Raises
            ------
            numpy.linalg.LinAlgError
                If the STM at ``t`` is singular.
            """
            if leg is None:
                initial = self._reference_initial_state
                start = None if initial is None else float(np.asarray(initial.epoch.et).ravel()[0])
                phi = np.asarray(trajectory.get_STM(epoch=t), float)
                phi0 = np.eye(phi.shape[0]) if start is None else np.asarray(trajectory.get_STM(epoch=start), float)
            else:
                start = float(np.asarray(self.filter.legs_epochs[leg]).ravel()[0])
                phi = np.asarray(trajectory.get_STM_sequence(epoch=t, idx_leg=leg), float)
                phi0 = np.asarray(trajectory.get_STM_sequence(epoch=start, idx_leg=leg), float)
                dx = dx[:self.filter.legs_n[leg]]
            return phi0 @ np.linalg.solve(phi, dx)

        if not getattr(self.filter, "flag_sequence", False):
            index = self._matching_epoch_index(timeline, timeline[0]) if smooth else len(timeline) - 1
            return map_to_start(float(timeline[index]), deviations[index])

        indices = []
        for leg, times in enumerate(self.filter.legs_epochs):
            rows = [i for i, t in enumerate(timeline) if self._leg_index_for_epoch(t) == leg]
            # Do not treat rows after the final leg span as belonging to it.
            end = float(np.asarray(times).ravel()[-1])
            rows = [i for i in rows if timeline[i] <= end]
            if not rows:
                raise ValueError(f"No state deviation history within sequence leg {leg}.")
            index = (self._matching_epoch_index(timeline, timeline[rows[0]])
                     if smooth else rows[-1])
            indices.append(index)
        if not map_back_sequence:
            return [map_to_start(float(timeline[index]), deviations[index], leg)
                    for leg, index in enumerate(indices)]

        last = len(indices) - 1
        index = indices[last]
        result = [map_to_start(float(timeline[index]), deviations[index], last)]
        node_deviations = getattr(self, "_node_deviations", None) or []
        node_covariances = getattr(self, "_node_covariances", None) or []
        node_informations = getattr(self, "_node_informations", None) or []
        for leg in range(last, 0, -1):
            # The node lies before the leg's event: undo the jump of its
            # impulsive burn, the leg's first STM, as the covariance does
            start = float(np.asarray(self.filter.legs_epochs[leg]).ravel()[0])
            before_event = np.linalg.solve(
                np.asarray(trajectory.get_STM_sequence(epoch=start, idx_leg=leg), float),
                np.asarray(result[0], float))
            if leg - 1 < min(len(node_deviations), len(node_covariances)):
                # States the previous leg drops at the node are recovered from
                # its forward solution there, conditioned on the mapped estimate
                at_node, _ = self.filter._map_back_across_node(
                    leg, before_event, None,
                    node_deviations[leg - 1], node_covariances[leg - 1],
                    node_informations[leg - 1] if leg - 1 < len(node_informations)
                    else None)
            else:
                at_node = self.filter._map_deviation_definition_node(
                    leg, before_event, flag_forward=False)
            end = float(np.asarray(self.filter.legs_epochs[leg - 1]).ravel()[-1])
            result.insert(0, map_to_start(end, np.asarray(at_node).ravel(), leg - 1))
        return result

    def _applied_corrections(self) -> Optional[np.ndarray]:
        """The corrections :meth:`FilterOD.fit` had applied to the reference
        when this solution was formed (``filter._delta0_total``), kept as
        :meth:`_reference_state_values` is. None if the filter has none."""
        pinned = getattr(self, "_pinned", None)
        if pinned is not None:
            return pinned["delta0_total"]
        return getattr(self.filter, "_delta0_total", None)

    def _reference_state_values(self) -> Optional[np.ndarray]:
        """The reference initial state this solution was formed on, as one
        flat vector, in state order.

        Returns
        -------
        ndarray or None
            ``propagator._x_ref0`` (a sequence's global layout) when present,
            otherwise the values of ``propagator.full_state_vector`` at its
            epoch. None if the filter has neither.

        Notes
        -----
        :meth:`FilterOD.fit` moves this reference by every correction it
        applies, so it is this pass's reference, not the a priori state; a
        solution of an earlier pass keeps its own (:meth:`_pin_reference`).
        """
        pinned = getattr(self, "_pinned", None)
        x_ref = (pinned["x_ref0"] if pinned is not None
                 else getattr(getattr(self.filter, "propagator", None), "_x_ref0", None))
        if x_ref is not None:
            return np.asarray(x_ref, dtype=float).ravel()
        state = self._reference_initial_state
        if state is None:
            return None
        return np.asarray(state.values0.values, dtype=float).ravel()

    def _initial_epoch(self) -> Optional[float]:
        """Epoch of the filter's initial state.

        Returns
        -------
        float or None
            Epoch of ``propagator.full_state_vector``, TDB seconds past J2000,
            or None when the filter has no propagator or initial state.
        """
        state = self._reference_initial_state
        if state is None:
            return None
        return float(np.asarray(state.epoch.et).ravel()[0])

    def _apriori_metadata(self) -> Optional[Dict]:
        """Describe the a priori state and covariance the filter started from.

        Returns
        -------
        dict or None
            ``epoch`` (TDB seconds); ``state``, the first reference (current
            reference minus the corrections :meth:`FilterOD.fit` applied);
            ``reference_state_current``; ``initial_deviation`` from the filter
            settings (None if not given); ``covariance`` (P0) and its
            ``sigmas``; ``covariance_layout``; and ``extra_apriori_sigmas``
            with their units. None if the filter has neither a propagator nor
            an initial covariance.

        Notes
        -----
        States and P0 use the units and frames of ``state_components``. For a
        sequence, states use the global layout while P0 is the first leg's
        (``covariance_layout`` is ``"legs[0]"``, see ``legs[0].components``).
        """
        initial_covariance = getattr(self.filter, "initial_covariance", None)
        reference = self._reference_state_values()
        if reference is None and initial_covariance is None:
            return None

        apriori: Dict = {"epoch": self._initial_epoch()}
        if reference is not None:
            applied = self._applied_corrections()
            applied = (np.zeros_like(reference) if applied is None
                       else np.asarray(applied, dtype=float).ravel())
            apriori["state"] = ((reference - applied).tolist()
                                if applied.size == reference.size else None)
            apriori["reference_state_current"] = reference.tolist()
        initial_deviation = getattr(self.filter, "initial_deviation", None)
        apriori["initial_deviation"] = (
            None if initial_deviation is None
            else np.asarray(initial_deviation, dtype=float).ravel().tolist()
        )
        if initial_covariance is not None:
            P0 = np.asarray(initial_covariance.matrix_without_units(), dtype=float)
            apriori["covariance"] = P0.tolist()
            apriori["sigmas"] = np.sqrt(np.clip(np.diag(P0), 0.0, None)).tolist()
            apriori["covariance_layout"] = (
                "legs[0]" if getattr(self.filter, "flag_sequence", False)
                else "state_components"
            )
            extra = getattr(initial_covariance, "extra_apriori_sigmas", None) or {}
            apriori["extra_apriori_sigmas"] = {}
            for name, sigma in extra.items():
                try:
                    apriori["extra_apriori_sigmas"][name] = awu_to_dict(sigma)
                except Exception:  # noqa: BLE001 - units without a dict form
                    apriori["extra_apriori_sigmas"][name] = {
                        "values": np.asarray(getattr(sigma, "values", sigma)).tolist(),
                        "units": None,
                    }
        return apriori

    def _run_metadata(self) -> Dict:
        """Describe the run that produced this solution, for saved metadata.

        Returns
        -------
        dict
            Available fields among ``state_components`` and ``state_labels``
            (:meth:`_components_metadata`, :meth:`_state_labels`), ``apriori``
            (:meth:`_apriori_metadata`), ``convergence`` (the filter's
            ``convergence_info``) and ``provenance`` (filter class, package
            version, UTC time the solution was created), as JSON-native types.

        Notes
        -----
        Starts from the metadata :meth:`serialize` stored, so a solution loaded
        without its filter keeps it; an attached filter refreshes each field.
        """
        meta: Dict = dict(getattr(self, "_saved_run_metadata", {}))

        components = getattr(self, "_state_components", None)
        if components:
            meta["state_components"] = components
            meta["state_labels"] = self._state_labels(components)
        apriori = self._apriori_metadata()
        if apriori is not None:
            meta["apriori"] = apriori
        convergence = getattr(self.filter, "convergence_info", None)
        if convergence is not None:
            meta["convergence"] = to_jsonable(convergence)
            # a single pass has no previous cost: null, not Infinity
            change = meta["convergence"].get("cost_relative_change")
            if change is not None and not np.isfinite(change):
                meta["convergence"]["cost_relative_change"] = None
        if getattr(self.filter, "propagator", None) is not None or "provenance" not in meta:
            meta["provenance"] = {
                "filter": type(self.filter).__name__,
                "scarabaeus_version": getattr(scarabaeus, "__version__", None),
                "created_utc": getattr(self, "_created_utc", None),
            }
        return to_jsonable(meta)

    def _epoch_solution(self) -> Optional[Dict]:
        r"""Estimate at the nominal initial epoch, as :meth:`FilterOD.fit` applies it.

        Returns
        -------
        dict or None
            ``epoch`` (TDB seconds); ``deviation``, the correction to the
            current reference; ``deviation_cumulative``, the correction to the
            first (a priori) reference; ``state``, the corrected initial state;
            and ``covariance`` and ``covariance_consider`` at that epoch. Fields
            that cannot be formed are None. Without an attached propagator,
            the epoch solution :meth:`serialize` stored, or None.

        Raises
        ------
        ValueError
            If the deviation history, timeline or trajectory is unusable, see
            :meth:`map_state_deviation_to_epoch`.
        numpy.linalg.LinAlgError
            If a reference STM is singular.

        Warns
        -----
        UncarriedStatesWarning
            When stochastic batches leave the covariance incomplete (see
            Notes).

        Notes
        -----
        The deviation is the one :meth:`FilterOD.fit` tests for convergence
        (:meth:`map_state_deviation_to_epoch`, mapped to the global layout for
        a sequence). The reference and the corrections already applied are
        read from the filter, so this describes the filter's latest solution.

        The covariance comes from the same row r as the deviation (first
        smoothed, else last filtered; in a covariance analysis, first smoothed
        when the covariances were smoothed) and is mapped as :math:`A P A^T` with
        :math:`A = \Phi(t_0)\Phi(r)^{-1}`, then symmetrized, and so is the
        consider covariance of that row. With stochastic batches
        (:attr:`FilterSettings.stochastic_batches`) a row holds only the states
        the filter carried at its epoch: a batch filter's full covariance at
        its epoch (:attr:`covariance_epoch`) is mapped instead, with
        :math:`A = \Phi(t_0)`; for a sequential filter the row is mapped when
        the mapping moves no batch it does not hold (the first smoothed row:
        the batches that have not started are laid uncorrelated, and an
        :class:`UncarriedStatesWarning` says so), else the covariances are left
        None with that warning (the last filtered row, whose closed batches the
        filter dropped). With considered states, ``covariance``
        is the no-consider covariance split from the mapped consider covariance
        (:meth:`FilterOD._split_consider_covariance`), or from the mapped
        no-consider one when no consider covariance was saved: the STM couples
        estimated and considered states, so the mapped no-consider covariance
        is not conditional on them. A covariance whose size differs from the
        STM's, and any sequence covariance (the legs' layouts differ), is left
        None. A covariance analysis has no deviation fields.
        """
        prop = getattr(self.filter, "propagator", None)
        t0 = self._initial_epoch()
        if t0 is None:
            return getattr(self, "_saved_epoch_solution", None)
        out: Dict = {
            "epoch": t0,
            "deviation": None,
            "deviation_cumulative": None,
            "state": None,
            "covariance": None,
            "covariance_consider": None,
        }
        sequence = getattr(self.filter, "flag_sequence", False)

        if not self.is_covariance_analysis and self.deviation_est is not None:
            if sequence:
                # Smoothed legs already hold the solution of all the data
                smoothed = self.deviation_smooth is not None and len(self.deviation_smooth) > 0
                dx = self.map_state_deviation_to_epoch(
                    map_back_sequence=not (self.filter._maps_back_sequence or smoothed))
                dx = prop._deviation_history_to_global_dx(dx)
            else:
                dx = self.map_state_deviation_to_epoch()
            dx = np.asarray(dx, dtype=float).ravel()
            applied = self._applied_corrections()
            applied = (np.zeros_like(dx) if applied is None
                       else np.asarray(applied, dtype=float).ravel())
            reference = self._reference_state_values()
            out["deviation"] = dx.tolist()
            if applied.size == dx.size:
                out["deviation_cumulative"] = (applied + dx).tolist()
            if reference is not None and reference.size == dx.size:
                out["state"] = (reference + dx).tolist()

        # A covariance analysis smooths the covariances alone
        smooth = ((self.is_covariance_analysis
                   or (self.deviation_smooth is not None and len(self.deviation_smooth) > 0))
                  and self.covariance_smooth is not None and len(self.covariance_smooth) > 0)
        rows = self.covariance_smooth if smooth else self.covariance_est
        timeline = self._timeline_epochs()
        if (sequence or rows is None or len(rows) == 0 or timeline is None
                or len(timeline) != len(rows)):
            return out

        order = np.argsort(timeline, kind="stable")
        ordered = timeline[order]
        k = self._matching_epoch_index(ordered, ordered[0]) if smooth else len(ordered) - 1
        r = int(order[k])
        t_r = float(timeline[r])
        trajectory = self._reference_trajectory
        phi0 = np.asarray(trajectory.get_STM(epoch=t0), dtype=float)
        consider = self.covariance_consider_smooth if smooth else self.covariance_consider
        has_joint = (consider is not None and len(consider) == len(rows)
                     and consider[r] is not None)
        states = self.covariance_states
        if states is not None and self.covariance_epoch is not None:
            # The rows hold only some states (stochastic batches): the batch
            # filter's full covariance at its epoch instead
            A = phi0
            P_row = self.covariance_epoch[0]
            P_joint = (self.covariance_consider_epoch or [None])[0] if has_joint else None
        else:
            phi = np.asarray(trajectory.get_STM(epoch=t_r), dtype=float)
            A = phi0 @ np.linalg.solve(phi, np.eye(phi.shape[0]))
            # Batches the row does not hold that the mapping moves
            uncarried = self._uncarried_states(r, t_r, t0, smooth)
            if uncarried.size:
                warnings.warn(
                    f"Epoch covariance not formed: mapping the "
                    f"{'smoothed' if smooth else 'filtered'} covariance of epoch "
                    f"{t_r} to {t0} moves the states {uncarried.tolist()}, "
                    "batches the filter did not carry there, so their "
                    "correlations were not kept. Smooth the solution "
                    "(if_sequential_smooth) or set "
                    "FilterSettings.stochastic_batches=False.",
                    self.UncarriedStatesWarning,
                    stacklevel=2,
                )
                return out
            if self._uncarried_states(r, t_r, t0, smooth, include_row=True).size:
                warnings.warn(
                    f"Epoch covariance from the {'smoothed' if smooth else 'filtered'} "
                    f"covariance of epoch {t_r}: the batches the filter did not "
                    "carry there are laid uncorrelated with the other states, "
                    "which their solution does not compute.",
                    self.UncarriedStatesWarning,
                    stacklevel=2,
                )
            P_row = self._full_history_covariance(rows, r, smooth)
            P_joint = self._full_history_covariance(consider, r, smooth) if has_joint else None

        def _map(P):
            r"""Map a covariance to the initial epoch.

            Parameters
            ----------
            P : array_like
                Covariance at the epoch ``A`` maps from, (n, n).

            Returns
            -------
            numpy.ndarray or None
                :math:`A P A^T`, symmetrized, or None when ``P`` does not match
                the STM size.
            """
            P = np.asarray(P, dtype=float)
            if P.shape != A.shape:
                return None
            P = A @ P @ A.T
            return 0.5 * (P + P.T)

        covariance = _map(P_row)
        joint = None if P_joint is None else _map(P_joint)
        if getattr(self.filter, "has_consider", False):
            # The STM couples estimated and considered states: the mapped
            # no-consider covariance is split from the mapped joint one, or
            # from the mapped no-consider row, which gives the same in a leg
            source = covariance if joint is None else joint
            if source is not None:
                covariance = self.filter._split_consider_covariance(0, source)[0]
        if covariance is not None:
            out["covariance"] = covariance.tolist()
        if joint is not None:
            out["covariance_consider"] = joint.tolist()
        return out

    @staticmethod
    def _residuals_to_list(res_dict, epoch_dict):
        """Serialize residuals with their epochs as ``[residual, sigma, epoch]`` rows.

        Parameters
        ----------
        res_dict : dict or None
            ``{dataset: [[residual, sigma], ...]}``.
        epoch_dict : dict or None
            Parallel ``{dataset: [t2, ...]}`` reception epochs in TDB seconds.

        Returns
        -------
        dict or None
            ``{dataset: [[residual, sigma, epoch], ...]}``, a missing epoch
            written as None. None if ``res_dict`` is None.
        """
        if res_dict is None:
            return None
        epoch_dict = epoch_dict or {}
        out = {}
        for name, entries in res_dict.items():
            eps = epoch_dict.get(name, [])
            out[name] = [
                [
                    float(r),
                    float(s),
                    float(eps[j]) if j < len(eps) else None,
                ]
                for j, (r, s) in enumerate(entries)
            ]
        return out

    def _full_covariance_output(self, final: bool) -> bool:
        """Whether a solution block stores full covariances, not diagonals.

        Parameters
        ----------
        final : bool
            Whether the block is the final solution.

        Returns
        -------
        bool
            True only for the final block with
            ``output_settings.save_full_covariance`` set.
        """
        return final and bool(getattr(self.output_settings, "save_full_covariance", False))

    def _solution_to_dict(self, final: bool = False) -> Dict:
        """Collect this solution's histories for :meth:`save` and :meth:`create_JSON`.

        Parameters
        ----------
        final : bool, optional
            Whether this is the final solution, whose covariances are written
            in full when ``output_settings.save_full_covariance`` is set.
            Defaults to False.

        Returns
        -------
        dict
            ``timestamps``, the fields of :meth:`_sequence_extras`, the available
            deviation, state and covariance histories, ``prefits``/``postfits``
            (plus ``postfits_smoother``), ``nis_statistics`` when computed, and
            ``timestamps_alignment``.

        Notes
        -----
        Covariances are written either as full matrices (``covariance_full``,
        ``covariance_smooth_full``, ``covariance_consider_full``,
        ``covariance_consider_smooth_full``) or as their
        diagonals (``*_diagonals``), never both: the diagonals of a full matrix
        are redundant. Consider rows of epochs without consider states are None.
        """
        d = {
            "timestamps": self.timestamps.tolist(),
            **self._sequence_extras(),
        }
        if self.deviation_est is not None:
            d["deviation_estimated"] = self.deviation_est.tolist()
        if self.deviation_cumulative is not None:
            d["deviation_cumulative"] = self.deviation_cumulative.tolist()
        if self.state_est is not None:
            d["state_estimated"] = self.state_est.tolist()
        if self.deviation_smooth is not None:
            d["deviation_smoothed"] = self.deviation_smooth.tolist()

        full = self._full_covariance_output(final)
        for name, rows, smoothed in (
            ("covariance", self.covariance_est, False),
            ("covariance_smooth", self.covariance_smooth, True),
            ("covariance_consider", self.covariance_consider, False),
            ("covariance_consider_smooth", self.covariance_consider_smooth, True),
        ):
            if rows is None:
                continue
            # Over each leg's full state (stochastic batches)
            expanded = (self._full_history_covariance(rows, i, smoothed) for i in range(len(rows)))
            d[f"{name}_full" if full else f"{name}_diagonals"] = [
                None if P is None
                else (np.asarray(P).tolist() if full else np.diag(P).tolist())
                for P in expanded
            ]

        d["prefits"] = self._residuals_to_list(self.prefits, self.prefit_epochs)
        d["postfits"] = self._residuals_to_list(self.postfits, self.postfit_epochs)
        if self.postfits_smoother is not None:
            d["postfits_smoother"] = self._residuals_to_list(
                self.postfits_smoother, self.postfit_epochs_smooth
            )
        if self.dataset_types is not None:
            d["dataset_types"] = dict(self.dataset_types)
            d["dataset_units"] = dict(self.dataset_units)
        nis = (self.debug or {}).get("nis_statistics")
        if nis is not None:
            d["nis_statistics"] = np.asarray(nis).tolist()
        # Self-verifying map: which timestamp axis indexes each per-epoch array.
        d["timestamps_alignment"] = self._series_alignment(d)
        return d

    def _guarded_epoch_solution(self) -> Optional[Dict]:
        """:meth:`_epoch_solution`, or None with a printed reason if it fails.

        Returns
        -------
        dict or None
            The epoch solution, or None when building it raised; the error is
            printed rather than propagated so the rest of the file is saved.
        """
        try:
            return self._epoch_solution()
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"SolutionOD: epoch solution not saved: {exc}", RuntimeWarning)
            return None

    def _output_metadata(self, covariance_storage) -> Dict:
        """Metadata fields shared by :meth:`save` and :meth:`create_JSON`.

        Parameters
        ----------
        covariance_storage : str or dict
            How the covariances are written: ``"full"`` or ``"diagonals"``, or
            a dict giving that per solution block.

        Returns
        -------
        dict
            ``frame`` and ``units`` of the state, the residual and epoch
            conventions, ``covariance_storage``, the fields of
            :meth:`_run_metadata`, then ``output_settings.metadata``, which
            overrides any of them.
        """
        return {
            # Frame/units of the estimated state and covariances, captured at
            # construction so the solution is self-describing on disk.
            "frame": self._state_frame,
            "units": self._state_units,
            # Schema notes: each residual entry is [residual, sigma, epoch];
            # deviation/covariance rows are tagged by ``timeline_epochs`` and,
            # for sequences, ``leg_index`` (+ per-leg layout in ``legs``).
            "residual_columns": ["residual", "sigma", "epoch_tdb_sec"],
            "epoch_system": "TDB",
            "epoch_units": "s",
            "covariance_storage": covariance_storage,
            **self._run_metadata(),
            **self.output_settings.metadata,
        }

    def save(self, filepath: Union[str, Path] = None, fmt: str = None) -> None:
        """
        Save all filter iterations to a single JSON or pickle file.

        If filepath is None, uses output_settings.output_dir /
        output_settings.solution_json_filename + the format extension.

        Each iteration is a key 'iter_1', 'iter_2', etc.
        The current (final) solution is also stored under 'final'.

        Parameters
        ----------
        filepath : str or Path, optional
            Destination file. When None, derived from the output settings.
        fmt : {"json", "pickle"}, optional
            On-disk format. When ``None`` (default) it is inferred from the file
            extension (``.pkl`` gives pickle, otherwise JSON); when given explicitly,
            the file extension is normalised to match.

        Notes
        -----
        ``metadata`` describes the state (``frame``, ``units``,
        ``state_components``, ``state_labels``), the a priori state and
        covariance (``apriori``), the last convergence test
        (``convergence``), ``provenance`` and ``covariance_storage``. Each
        block holds the fields of :meth:`_solution_to_dict`.

        Iteration blocks store covariance diagonals. ``final`` stores full
        covariances when ``output_settings.save_full_covariance`` is set and
        diagonals otherwise, never both. Each ``iter_<k>`` block adds that
        pass's ``convergence`` test and its ``epoch_solution`` (the deviation
        from the a priori state at the initial epoch). ``final`` adds the full
        ``epoch_solution`` of :meth:`_epoch_solution`, or None if it cannot be
        formed.
        """
        # Resolve path
        if filepath is None:
            out_dir = (
                getattr(self.output_settings, "solution_output_path", None) or "."
            )
            basename = (
                getattr(self.output_settings, "solution_output_name", None)
                or "solution"
            )
            filepath = Path(out_dir) / f"{basename}{format_suffix(fmt)}"
        filepath = with_format_suffix(filepath, fmt)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Collect all iterations from filter history
        history = getattr(self._filter, "_solution_history", [])
        convergence = getattr(self._filter, "_convergence_hist", [])
        totals = getattr(self._filter, "_delta0_hist", [])
        t0 = self._initial_epoch()

        output = {
            "metadata": {
                "n_states": self.n_states,
                "is_covariance_analysis": self.is_covariance_analysis,
                "n_iterations": len(history),
                **self._output_metadata({
                    "iterations": "diagonals",
                    "final": "full" if self._full_covariance_output(True) else "diagonals",
                }),
            }
        }

        for i, sol in enumerate(history):
            block = sol._solution_to_dict()
            # Per-pass convergence test and correction w.r.t. the a priori state;
            # skipped when the histories do not run parallel to the solutions
            # (covariance analysis, or a filter without fit()).
            if len(convergence) == len(history):
                block["convergence"] = to_jsonable(convergence[i])
            if len(totals) == len(history):
                block["epoch_solution"] = {
                    "epoch": t0,
                    "deviation_cumulative": np.asarray(totals[i]).ravel().tolist(),
                }
            output[f"iter_{i + 1}"] = block

        # Final solution (this object itself, same as last iter but explicit)
        output["final"] = self._solution_to_dict(final=True)
        output["final"]["epoch_solution"] = self._guarded_epoch_solution()

        dump(output, filepath, fmt=fmt)
        if Verbosity.resolve() >= Verbosity.SUMMARY:
            print(f"SolutionOD: all iterations saved to {filepath}")

        # ------------------------------------------------------------------
        # Companion artifacts (reference trajectory + estimated trajectory).
        # Written next to the solution JSON; each is independently guarded so a
        # failure never blocks the primary solution output.
        # ------------------------------------------------------------------
        base = str(filepath.with_suffix(""))
        if getattr(self.output_settings, "save_reference_trajectory", True):
            try:
                ref_bsp = self._save_reference_trajectory(base)
                if Verbosity.resolve() >= Verbosity.SUMMARY:
                    print(f"SolutionOD: reference trajectory saved to {ref_bsp}")
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"SolutionOD: reference trajectory not saved: {exc}", RuntimeWarning
                )
        if getattr(self.output_settings, "save_estimated_trajectory", True):
            try:
                est_json = self._save_estimated_trajectory(base)
                if est_json is None:
                    warnings.warn(
                        "SolutionOD: estimated trajectory not saved: no estimated "
                        "parameters in the state",
                        RuntimeWarning,
                    )
                elif Verbosity.resolve() >= Verbosity.SUMMARY:
                    print(f"SolutionOD: estimated trajectory saved to {est_json}")
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"SolutionOD: estimated trajectory not saved: {exc}", RuntimeWarning
                )

    def _capture_initial_frame_units(self):
        """
        Read frame and unit labels from the filter's initial state vector.

        Returns
        -------
        frame_name : str or None
            Name of the first non-None component frame, or None if absent.
        units : dict
            Component name to serialized units from ``Units.to_dict()``. An
            unavailable serialization is recorded as None.
        components : list of dict
            Per-component layout from :meth:`_components_metadata`. The triple
            is ``(None, {}, [])`` if ``propagator.full_state_vector`` is absent.

        Notes
        -----
        Called at construction to label saved results. It does not convert
        values or modify the state. ``full_state_vector`` is the state the
        filter estimates: the working frames of a single arc, or the global
        layout of a sequence. Units are keyed only by component name, so later
        components overwrite earlier entries with the same name; ``components``
        is the complete description of mixed-frame or multiple-body layouts.
        """
        prop = getattr(self._filter, "propagator", None)
        state = getattr(prop, "full_state_vector", None)
        try:
            components = self._components_metadata(state.state)
        except Exception:
            return None, {}, []

        frame_name = next(
            (c["frame"] for c in components if c["frame"] is not None), None
        )
        units = {c["name"]: c["units"] for c in components}
        return frame_name, units, components

    def _save_reference_trajectory(self, base: str) -> str:
        """
        Write the filter's propagated nominal reference as an SPK and sidecars.

        Parameters
        ----------
        base : str
            Output path prefix without the ``_reference.bsp`` suffix.

        Returns
        -------
        str
            Path ``<base>_reference.bsp`` returned after a successful write.

        Raises
        ------
        ValueError
            If the filter has no propagator or propagated state array.
        OSError
            If the existing SPK cannot be removed or an output cannot be written.
            Trajectory/SPICE serialization errors also propagate to the caller.

        Notes
        -----
        Uses the nominal states and STMs the propagator held when this solution
        was formed (kept by :meth:`_pin_reference` once a later iteration
        replaced them); estimated corrections are not applied. An existing SPK at this path is
        removed before writing. Sidecar formats and STM inclusion follow
        :meth:`_trajectory_write_formats`. If propagator settings cannot be
        serialized with ``to_dict()``, the trajectory is written without them.
        """
        from scarabaeus import Trajectory

        prop = getattr(self._filter, "propagator", None)
        # The reference this solution was formed on, kept when a later pass
        # replaced the filter's (_pin_reference)
        pinned = getattr(self, "_pinned", None)
        states = (pinned["propagated"] if pinned is not None
                  else getattr(prop, "propagated_state_array", None))
        if prop is None or states is None:
            raise ValueError("Filter has no propagated reference trajectory.")
        stms = pinned["STM"] if pinned is not None else getattr(prop, "STM", None)
        try:
            settings = prop.to_dict()
        except Exception:
            settings = None

        # The propagator's primary body is the trajectory's own, with the STMs
        ref = Trajectory(
            state_array=states,
            STMs=stms,
            STMs_timestamp=list(np.atleast_1d(states.epoch.et)),
            propagator_settings_dict=settings,
            body=Trajectory._propagated_body(states, getattr(prop, "primary_body", None)),
        )
        bsp = f"{base}_reference.bsp"
        if Path(bsp).exists():
            Path(bsp).unlink()
        ref.write_to_spk(bsp, **self._trajectory_write_formats())
        return bsp

    def _trajectory_write_formats(self) -> dict:
        """
        Build sidecar-writing options from the solution's output settings.

        Returns
        -------
        dict
            Keyword arguments ``stm_format``, ``sidecar_format`` and
            ``write_stms`` for :meth:`~scarabaeus.Trajectory.write_to_spk`.
            Both formats use ``trajectory_output_format``, falling back to
            ``"json"`` when missing or false-valued. ``write_stms`` is the
            boolean value of ``save_trajectory_stms``, defaulting to True.

        Notes
        -----
        This helper selects options without validating formats or writing files.
        Choosing a binary sidecar format can reduce storage for large STM
        histories. The underlying trajectory writer handles format validation.
        """
        fmt = getattr(self.output_settings, "trajectory_output_format", "json")
        return {
            "stm_format": fmt or "json",
            "sidecar_format": fmt or "json",
            "write_stms": bool(
                getattr(self.output_settings, "save_trajectory_stms", True)
            ),
        }

    def _save_estimated_trajectory(self, base: str) -> Optional[str]:
        """
        Write estimated Cartesian and parameter samples at measurement epochs.

        Parameters
        ----------
        base : str
            Output path prefix without the ``_estimated.json`` suffix.

        Returns
        -------
        str or None
            Path ``<base>_estimated.json`` after writing, or None when
            ``n_states <= 6``; that guard skips the file without querying states.

        Raises
        ------
        ValueError
            If :meth:`estimated_trajectory` rejects the stored epochs/history,
            or the parameter rows of one sequence leg differ in width.
        OSError
            If the output file cannot be written. Trajectory query and JSON
            serialization errors also propagate to the caller.

        Notes
        -----
        Calls :meth:`estimated_trajectory` with its default smoothing selection.
        The JSON contains frame/unit metadata, measurement timestamps in TDB
        seconds, position in km, velocity in km/s, and parameters in the
        units of the filter's state (or None). Existing output is replaced by the JSON writer.

        For a continuous arc the parameters are one ``(n_epochs, n_params)``
        array. For a sequence they are a list with one such array per leg, in
        leg order, since legs estimate different parameters (a burn leg its
        burn, a coast leg none) and need not share a width; a leg without
        measurement epochs gives an empty list.

        The size guard assumes a single body's six Cartesian components; it
        does not inspect component names to establish whether parameters exist.
        These errors propagate here and are handled by the enclosing
        :meth:`save` method.
        """
        # No estimated parameters (position + velocity = 6) -> nothing to save.
        if self.n_states <= 6:
            return None

        epochs = EpochArray(np.asarray(self.timestamps, dtype=float), sys="TDB")
        est_pos, est_vel, est_params = self.estimated_trajectory(epochs)

        if est_params is None:
            parameters = None
        elif isinstance(est_params, list):
            # Sequence: one block per leg, each as wide as its own parameters
            parameters = [np.stack(rows) if rows else [] for rows in est_params]
        else:
            parameters = np.asarray(est_params)

        payload = {
            "frame": self._state_frame,
            "units": self._state_units,
            "timestamps": np.asarray(self.timestamps),
            "position": np.asarray(est_pos),
            "velocity": np.asarray(est_vel),
            "parameters": parameters,
        }
        path = f"{base}_estimated.json"
        dump_json(payload, path)
        return path
