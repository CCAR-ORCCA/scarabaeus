# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# Multi-arc orbit determination combining any FilterOD instances.

import time

import numpy as _np
from typing import Callable, List, Optional

from scarabaeus import ArrayWUnits, CovarianceMatrix, SpiceManager, Units
from scarabaeus.utils.Verbosity import Verbosity


class MultiFilterOD:
    """ Multi-arc orbit determination combining N independent FilterOD instances.

    Each arc has its own propagator, measurements, settings, and filter type
    (SRIF, LKF, LSB, SRIFB, or any :class:`~scarabaeus.FilterOD` subclass).
    The parameters named in ``global_param_names`` are shared by every arc;
    every other estimated state is local to its arc. :meth:`fit` solves the
    joint least-squares problem of all the arcs' data for the local states of
    every arc and the global parameters together, the problem a single batch
    filter over all the arcs would solve, following the multi-arc formulation
    of French et al. [1]_ and NAPEOS [2]_. Consecutive arcs can also be tied
    by continuity constraints on the spacecraft position and velocity
    (constrained multi-arc, [5]_).

    The derivation is in the :ref:`multi-arc section <multi-arc-estimation>`
    of the Estimation Framework page. Each outer iteration of :meth:`fit`:

    1. Runs every arc, to convergence in the first outer iteration and one
       pass in the later ones, and takes from its solution at its initial
       epoch the normal equations of its data,

       .. math::

           N_i = P_{0,i}^{-1} - J_{g,i}, \\qquad
           \\mathbf{b}_i = P_{0,i}^{-1}\\,\\delta\\mathbf{x}_{0,i}
                          - J_{g,i}\\,\\delta\\bar{\\mathbf{x}}_{0,i},

       where :math:`J_{g,i}` is the information of the arc's own prior on the
       global parameters, removed so that the prior on them counts once
       (``subtract_arc_priors``). The arc's prior on its local states stays.

    2. Adds the prior on the global parameters and the continuity
       constraints, and solves the joint normal equations for the correction
       of every arc's local states and the global parameters.

    3. Moves every arc's reference to the joint solution, keeping the arc's
       a priori state where it was, and repeats until the joint correction or
       the cost stops changing.

    Parameters
    ----------
    filters : list of FilterOD
        One filter per arc, fully configured (propagator, measurements,
        settings), in time order. Every arc must estimate the same global
        parameters, plus its own local ones, and follow its own spacecraft
        body (its own SPICE ID), since the arcs' trajectories are written to
        SPICE side by side.
    global_param_names : list of str
        Base names of parameters shared across arcs (e.g. ``["gm", "cnm_2_0"]``).
        The global vector holds them in the order of ``sorted(global_param_names)``,
        a name estimated twice in an arc in the order of the arc's state.
    global_apriori_cov : np.ndarray of shape (n_G, n_G) or CovarianceMatrix, optional
        A priori covariance of the global parameters, counted once. An array
        is in the global units (see below); a CovarianceMatrix may be in any
        units, and is converted to them. Defaults to None: with
        ``subtract_arc_priors`` the arcs' own prior on them, which must then
        be the same in every arc; without it no extra prior.
    subtract_arc_priors : bool, optional
        If ``True`` (default), each arc's prior on the global parameters is
        removed from its normal equations and the prior on them enters once,
        from ``global_apriori_cov``. If ``False``, every arc keeps its own
        prior on them, so it counts once per arc (and ``global_apriori_cov``,
        when given, once more).
    global_apriori_state : np.ndarray of shape (n_G,) or list of ArrayWUnits, optional
        A priori values of the global parameters, the mean of the prior on
        them: numbers in the global units, or one ArrayWUnits per global
        component in any units of its dimension. Defaults to None: the arcs'
        a priori values, which must then be the same in every arc.

    The global parameters are combined in the units arc 0 integrates them in
    (:attr:`~scarabaeus.StateDefinition.MODEL_UNITS` for those the force
    models read, the units they are given in otherwise). Another arc may give
    them in other units of the same dimension: its normal equations, values
    and corrections are converted. Continuity constraints compare two arcs in
    the frame and about the origin of the earlier one, whatever frames and
    origins they are integrated in.
    continuity_sigma : tuple or list, optional
        Continuity constraints between consecutive arcs: a pair
        ``(position_sigma, velocity_sigma)`` of :class:`~scarabaeus.ArrayWUnits`
        (one value, or one per component, numbers being km and km/s) applied
        to every two consecutive arcs, or a list with one such pair, or None,
        per consecutive pair (None leaves that pair free, e.g. across a
        maneuver the arcs do not model). The position and velocity of the
        earlier arc's body at the constraint epoch must match the later arc's
        within these sigmas. Defaults to None, unconstrained arcs.
    continuity_epochs : list, optional
        One epoch per consecutive pair (TDB seconds past J2000, an
        :class:`~scarabaeus.EpochArray`, or None), where the constraint
        applies. It must be a propagation epoch of both arcs. Defaults to
        None: the later arc's initial epoch, which the earlier arc's ``tspan``
        must then reach.

    Raises
    ------
    ValueError
        If any arc filter has ``flag_sequence=True`` (multi-leg arcs are not
        supported).
    ValueError
        If an arc filter estimates no parameter whose name appears in
        ``global_param_names`` and no continuity constraint ties it to a
        neighbouring arc.
    ContinuityError
        If ``continuity_sigma`` or ``continuity_epochs`` is malformed.

    See Also
    --------
    scarabaeus.FilterOD : Base filter class used per-arc.
    scarabaeus.LKF : Sequential covariance-form filter.
    scarabaeus.SRIF : Sequential square-root information filter.
    scarabaeus.LSB : Batch least-squares estimator.
    scarabaeus.SRIFB : Batch square-root information estimator.

    Notes
    -----
    * Multi-leg (sequence) arcs are not supported; each arc must be a
      single-leg filter.
    * The arc's normal equations are exact for an arc without process noise,
      and for a smoothed one with it (``if_sequential_smooth=True``). A
      filtered arc with process noise is taken from its last filtered epoch
      mapped back without the noise, an approximation.
    * Without a prior on a global parameter, the solution of that parameter is
      determined by the arcs' data alone.

    References
    ----------
    .. [1] French, A. S., Leonard, J. M., Geeraert, J. L., Page, B. R., Antreasian, P. G.,
       Moreau, M. C., McMahon, J. W., Scheeres, D. J., & the OSIRIS-REx Team.
       "Multi-Arc Filtering During the Navigation Campaign of the OSIRIS-REx Mission."
       KinetX / NASA GSFC / University of Colorado. (Primary reference for the
       partitioned normal-equation and Schur-complement multi-arc formulation.)
    .. [2] European Space Operations Centre (2009).
       "NAPEOS — Navigation Package for Earth Orbiting Satellites," May 2009,
       pp. 1–150.
    .. [3] Tapley, B. D., Schutz, B. E., & Born, G. H. (2004). *Statistical Orbit
       Determination*. Elsevier Academic Press. ISBN 978-0-12-683630-1.
    .. [4] Bierman, G. J. (1977).
       *Factorization Methods for Discrete Sequential Estimation*. Academic Press.
    .. [5] Alessi, E. M., Cicalò, S., Milani, A., & Tommei, G. (2012).
       "Desaturation manoeuvres and precise orbit determination for the
       BepiColombo mission." *Monthly Notices of the Royal Astronomical
       Society*, 423(3), 2270–2278.
    """

    # ------------------#
    # region   Errors  #
    # ------------------#
    class ConvergenceCriterionError(ValueError):
        """Raised when an unknown convergence criterion is requested."""

    class ArcSolutionError(ValueError):
        """Raised when an arc solution lacks the histories needed at t_0."""

    class GlobalLayoutError(ValueError):
        """Raised when the arcs do not estimate the same global parameters."""

    class GlobalAprioriError(ValueError):
        """Raised when the prior on the global parameters is ambiguous or malformed."""

    class ContinuityError(ValueError):
        """Raised when a continuity constraint between two arcs cannot be formed."""

    # endregion Errors #
    # ------------------#

    def __init__(
        self,
        filters: list,
        global_param_names: List[str],
        global_apriori_cov: Optional[_np.ndarray] = None,
        subtract_arc_priors: bool = True,
        global_apriori_state: Optional[_np.ndarray] = None,
        continuity_sigma=None,
        continuity_epochs: Optional[list] = None,
    ):
        self.filters = filters
        self.global_param_names = set(global_param_names)
        self.global_apriori_cov = global_apriori_cov
        self.global_apriori_state = global_apriori_state
        self.subtract_arc_priors = subtract_arc_priors
        self.continuity_sigma = self._continuity_pairs(continuity_sigma, len(filters))
        self.continuity_epochs = self._continuity_epoch_list(
            continuity_epochs, len(filters)
        )

        # Arcs tied to a neighbour by a continuity constraint
        tied = set()
        for k, pair in enumerate(self.continuity_sigma):
            if pair is not None:
                tied.update((k, k + 1))

        for i, filt in enumerate(filters):
            if getattr(filt, "flag_sequence", False):
                raise ValueError(
                    f"Arc filter {i} uses a MissionSequence (flag_sequence=True). "
                    "MultiFilterOD does not support sequence/multi-leg filters as arcs."
                )
            _, global_est_idx, _, _ = self._get_partition(filt)
            if len(global_est_idx) == 0 and i not in tied:
                raise ValueError(
                    f"Arc filter {i} has no estimated parameters matching "
                    f"{sorted(self.global_param_names)}.  Every arc must estimate "
                    "at least one global parameter or be tied to a neighbouring "
                    "arc by a continuity constraint."
                )

    # ─────────────────────────────────────────────────────────
    # Constructor input
    # ─────────────────────────────────────────────────────────

    @classmethod
    def _continuity_pairs(cls, spec, n_arcs: int) -> list:
        """
        One ``(position_sigma, velocity_sigma)`` pair, or None, per consecutive pair of arcs.

        Parameters
        ----------
        spec : tuple, list or None
            ``continuity_sigma`` as given to the constructor.
        n_arcs : int
            Number of arcs.

        Returns
        -------
        list
            ``n_arcs - 1`` entries, each a pair or None.

        Raises
        ------
        ContinuityError
            If an entry is neither a pair nor None.
        """
        n_pairs = max(n_arcs - 1, 0)
        if spec is None:
            return [None] * n_pairs
        # A list of pairs (or None), one per consecutive pair of arcs
        per_pair = (
            isinstance(spec, (list, tuple))
            and len(spec) == n_pairs
            and all(s is None or isinstance(s, (list, tuple)) for s in spec)
        )
        pairs = list(spec) if per_pair else [spec] * n_pairs
        for k, pair in enumerate(pairs):
            if pair is not None and not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                raise cls.ContinuityError(
                    f"continuity_sigma between arcs {k} and {k + 1} must be a "
                    f"(position_sigma, velocity_sigma) pair or None, not {pair!r}."
                )
        return pairs

    @classmethod
    def _continuity_epoch_list(cls, epochs, n_arcs: int) -> list:
        """
        One continuity epoch (TDB seconds past J2000), or None, per consecutive pair of arcs.

        Parameters
        ----------
        epochs : list or None
            ``continuity_epochs`` as given to the constructor.
        n_arcs : int
            Number of arcs.

        Returns
        -------
        list
            ``n_arcs - 1`` entries, each a float or None.

        Raises
        ------
        ContinuityError
            If the list does not hold one entry per consecutive pair.
        """
        n_pairs = max(n_arcs - 1, 0)
        if epochs is None:
            return [None] * n_pairs
        epochs = list(epochs)
        if len(epochs) != n_pairs:
            raise cls.ContinuityError(
                f"continuity_epochs holds {len(epochs)} entries; {n_arcs} arcs "
                f"need one per consecutive pair, {n_pairs}."
            )
        out = []
        for epoch in epochs:
            if epoch is None:
                out.append(None)
                continue
            if hasattr(epoch, "system"):
                if epoch.system != "TDB":
                    epoch = epoch.to(sys="TDB")
                epoch = epoch.et
            out.append(float(_np.asarray(epoch, dtype=float).ravel()[0]))
        return out

    # ─────────────────────────────────────────────────────────
    # State partitioning
    # ─────────────────────────────────────────────────────────

    def _global_entries(self, filt) -> list:
        """
        Estimated global entries of an arc, in the order of the global vector.

        The global vector holds the global names sorted, and a name estimated
        twice in the order of the arc's state.

        Parameters
        ----------
        filt : FilterOD
            Arc filter.

        Returns
        -------
        list of tuple
            ``(name, est_indices, full_indices)`` per global entry.
        """
        entries = []
        est_cursor = 0
        full_cursor = 0
        for name, dim, est_flag, *_ in filt.trajectory.state_definition:
            if est_flag == "estimated":
                if name in self.global_param_names:
                    entries.append((
                        name,
                        list(range(est_cursor, est_cursor + dim)),
                        list(range(full_cursor, full_cursor + dim)),
                    ))
                est_cursor += dim
            full_cursor += dim
        # Stable: a repeated name keeps the arc's order
        return sorted(entries, key=lambda entry: entry[0])

    def _get_partition(self, filt) -> tuple:
        """
        Partition state indices into local and global sub-sets for one arc filter.

        Iterates over the filter's trajectory state definition and classifies
        each **estimated** parameter as either *local* (arc-specific) or
        *global* (shared across arcs, whose name appears in
        ``self.global_param_names``). Global indices are in the order of the
        global vector (:meth:`_global_entries`).

        Parameters
        ----------
        filt : FilterOD
            Arc filter whose state definition is to be partitioned.

        Returns
        -------
        local_est_idx : list of int
            Column indices in the *estimated* subspace (``n_est``-dimensional)
            for arc-local parameters.
        global_est_idx : list of int
            Column indices in the estimated subspace for global parameters.
        local_full_idx : list of int
            Column indices in the *full* state vector (``n``-dimensional,
            including consider parameters) for arc-local parameters.
        global_full_idx : list of int
            Column indices in the full state vector for global parameters.
        """
        local_est_idx: list = []
        local_full_idx: list = []
        est_cursor = 0
        full_cursor = 0
        for name, dim, est_flag, *_ in filt.trajectory.state_definition:
            if est_flag == "estimated":
                if name not in self.global_param_names:
                    local_est_idx.extend(range(est_cursor, est_cursor + dim))
                    local_full_idx.extend(range(full_cursor, full_cursor + dim))
                est_cursor += dim
            full_cursor += dim

        entries = self._global_entries(filt)
        global_est_idx = [k for _, est, _ in entries for k in est]
        global_full_idx = [k for _, _, full in entries for k in full]
        return local_est_idx, global_est_idx, local_full_idx, global_full_idx

    # ─────────────────────────────────────────────────────────
    # Absolute global values from propagator reference state
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def _extract_global_abs(filt, global_est_idx: list) -> _np.ndarray:
        """
        Extract absolute (physical) values of global parameters from the arc's reference state.

        Reads the current propagator reference state and concatenates the
        numeric values of all *estimated* parameters in order, then indexes
        into that array at the global positions to return only the global subset.

        Parameters
        ----------
        filt : FilterOD
            Arc filter whose propagator reference state is queried.
        global_est_idx : list of int
            Indices into the estimated-parameter sub-vector that correspond to
            global parameters (as returned by :meth:`_get_partition`).

        Returns
        -------
        np.ndarray
            1-D array of length ``n_G`` containing the absolute (non-deviation)
            reference values of the global parameters for this arc.
        """
        est_vals: list = []
        for (
            name,
            dim,
            est_flag,
            dyn_flag,
            body,
            value,
        ) in filt.propagator.full_state_vector.state:
            if est_flag != "estimated":
                continue
            est_vals.extend(value.quantity.values.flatten()[:dim].tolist())
        return _np.array(est_vals)[global_est_idx]

    # ─────────────────────────────────────────────────────────
    # Numerics helpers
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def _safe_inv(A, min_svd=1e-14):
        """Invert a symmetric matrix, equilibrated by its diagonal, falling back to a floored-SVD pseudo-inverse.

        Covariance and information matrices here mix states of very different
        units (a GM in km^3/s^2 next to a position in km), and the continuity
        constraints add large weights: unscaled, their condition number
        exceeds what float64 resolves. The matrix is scaled to unit diagonal,
        :math:`A_s = D^{-1} A D^{-1}` with :math:`D = \\mathrm{diag}(A)^{1/2}`,
        inverted, and scaled back, :math:`A^{-1} = D^{-1} A_s^{-1} D^{-1}`.

        Parameters
        ----------
        A : np.ndarray
            Square symmetric matrix to invert.
        min_svd : float, optional
            Floor applied to the singular values of the scaled matrix when the
            direct inverse fails. Defaults to ``1e-14``.

        Returns
        -------
        np.ndarray
            :math:`A^{-1}`, or :math:`D^{-1} V \\, \\mathrm{diag}(1/\\max(s_i,
            s_{min})) \\, U^T D^{-1}` when :math:`A_s` is singular.
        """
        A = _np.asarray(A, dtype=float)
        d = _np.diag(A).copy()
        # Rows with no positive diagonal are left unscaled
        d[~(_np.isfinite(d) & (d > 0.0))] = 1.0
        s = 1.0 / _np.sqrt(d)
        A_s = A * _np.outer(s, s)
        try:
            return _np.linalg.inv(A_s) * _np.outer(s, s)
        except _np.linalg.LinAlgError:
            pass
        U, S, Vt = _np.linalg.svd(A_s)
        S = _np.maximum(S, min_svd)
        return (Vt.T @ _np.diag(1.0 / S) @ U.T) * _np.outer(s, s)

    @staticmethod
    def _initial_epoch(filt) -> float:
        """The arc's initial epoch, TDB seconds past J2000."""
        epoch = filt.propagator.full_state_vector.epoch
        return float(_np.asarray(epoch.et, dtype=float).ravel()[0])

    @staticmethod
    def _est_index(filt, n: int) -> _np.ndarray:
        """Indices of the estimated states in the arc's full state of size ``n``."""
        idx_est = getattr(filt, "idx_est", None)
        return _np.arange(n) if idx_est is None else _np.asarray(idx_est, dtype=int)

    # ─────────────────────────────────────────────────────────
    # Extract (dx_0, P_0) at t_0  —  unified for all filter types
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def _extract_dx_P_at_t0(filt, solution) -> tuple:
        """
        Return the estimated deviation and covariance at :math:`t_0`.

        Parameters
        ----------
        filt : FilterOD
            Filter that has been run.
        solution : SolutionOD
            Solution returned by ``filt``.

        Returns
        -------
        tuple of np.ndarray
            ``(dx_0, P_0)`` in the estimated subspace.

        Raises
        ------
        ArcSolutionError
            If the arc's solution holds no deviation or covariance history
            aligned with its timeline (e.g. covariance analysis, or history
            storage turned off in its output settings), or a sequential
            filter's row lacks the correlations of stochastic batches it did
            not carry at its epoch.

        Notes
        -----
        The row used is the one :meth:`FilterOD.fit` maps back for the arc
        correction (:meth:`SolutionOD.map_state_deviation_to_epoch`): the first
        smoothed epoch when the arc was smoothed, otherwise the last filtered
        one. Every filter, sequential (LKF, SRIF) or batch (LSB, SRIFB), stores
        its deviation and covariance at the epoch :math:`t_r` of their row, so
        the row is mapped to :math:`t_0` with

        .. math::

            M = \\Phi(t_0) \\, \\Phi(t_r)^{-1}, \\qquad
            \\delta x_0 = M \\, \\delta x_r, \\qquad
            P_0 = M \\, P_r \\, M^T ,

        :math:`\\Phi` being the arc's cumulative STM. :math:`\\Phi(t_0)` is the
        identity unless the stored STM starts elsewhere.

        With stochastic batches (:attr:`FilterSettings.stochastic_batches`) a
        row holds only the states the filter carried at its epoch. A batch
        filter's full covariance at its epoch
        (:attr:`SolutionOD.covariance_epoch`) is then mapped with
        :math:`\\Phi(t_0)` instead; a sequential filter's row must hold every
        correlation :math:`P_0` needs, else :class:`ArcSolutionError`.

        With considered states (constant) only the estimated
        block :math:`M_{ee}` of :math:`M` is applied: the stored estimated
        covariance is conditional on the considered states, which is the
        information the arc's normal equations carry, and considered deviations
        are zero.
        """
        smoothed = all(
            h is not None and len(h) > 0
            for h in (solution.deviation_smooth, solution.covariance_smooth)
        )
        deviations = solution.deviation_smooth if smoothed else solution.deviation_est
        covariances = solution.covariance_smooth if smoothed else solution.covariance_est
        timeline = solution._timeline_epochs()
        if (
            timeline is None
            or deviations is None
            or covariances is None
            or len(deviations) == 0
            or not len(timeline) == len(deviations) == len(covariances)
        ):
            raise MultiFilterOD.ArcSolutionError(
                "The arc solution needs state deviation and covariance histories "
                "aligned with its timeline; enable save_state_deviation_history "
                "and save_covariance_history and run an estimation pass."
            )

        # The last update at the selected epoch wins
        t_r = timeline.min() if smoothed else timeline.max()
        k = int(_np.flatnonzero(timeline == t_r)[-1])
        dx_r = _np.asarray(deviations[k], dtype=float).ravel()
        # Over the full state when the rows hold only some of it (stochastic
        # batches, SolutionOD.covariance_at)
        P_r = _np.asarray(solution.covariance_at(k, smoothed=smoothed), dtype=float)

        epoch = filt.propagator.full_state_vector.epoch
        t_0 = float(_np.asarray(epoch.et, dtype=float).ravel()[0])
        Phi_r = _np.asarray(filt.trajectory.get_STM(epoch=float(t_r)), dtype=float)
        Phi_0 = _np.asarray(filt.trajectory.get_STM(epoch=t_0), dtype=float)
        M = Phi_0 @ _np.linalg.inv(Phi_r)

        est = MultiFilterOD._est_index(filt, dx_r.size)
        M_ee = M[_np.ix_(est, est)]
        dx_0 = M_ee @ dx_r[est]
        # The states each row holds, with stochastic batches
        states = getattr(solution, "covariance_states", None)
        P_epoch = getattr(solution, "covariance_epoch", None)
        if states is not None and P_epoch is not None:
            # The rows hold only some states: the batch filter's full
            # covariance at its epoch instead
            Phi_0_ee = Phi_0[_np.ix_(est, est)]
            # An arc is one leg
            P_epoch = _np.asarray(P_epoch[0], dtype=float)
            P_0 = Phi_0_ee @ P_epoch[_np.ix_(est, est)] @ Phi_0_ee.T
            return dx_0, 0.5 * (P_0 + P_0.T)
        # A row lacking correlations of the batches the filter did not carry
        uncarried = (_np.zeros(0) if states is None else solution._uncarried_states(
            k, float(t_r), t_0, smoothed, include_row=True))
        if uncarried.size:
            raise MultiFilterOD.ArcSolutionError(
                f"The arc's covariance at {float(t_r)} does not hold the "
                f"correlations of the states {uncarried.tolist()}, batches its "
                "filter did not carry there (stochastic batches), and the arc's "
                "normal equations need them. Run the arc with LSB or SRIFB, or "
                "set FilterSettings.stochastic_batches=False."
            )
        P_0 = M_ee @ P_r[_np.ix_(est, est)] @ M_ee.T
        return dx_0, 0.5 * (P_0 + P_0.T)

    # ─────────────────────────────────────────────────────────
    # Normal equations of one arc
    # ─────────────────────────────────────────────────────────

    def _arc_normal_equations(self, filt, solution) -> dict:
        """
        Normal equations of one arc's data about its reference, at its initial epoch.

        The arc's posterior at :math:`t_0` (:meth:`_extract_dx_P_at_t0`) is
        the solution of its data and its prior,

        .. math::

            P_0^{-1} = N_d + \\bar{P}^{-1}, \\qquad
            P_0^{-1}\\,\\delta x_0 = \\mathbf{b}_d
                + \\bar{P}^{-1}\\,\\delta\\bar{x}_0 ,

        :math:`\\delta\\bar{x}_0` being the a priori state minus the current
        reference (:meth:`FilterOD._apriori_deviation`). With
        ``subtract_arc_priors`` the prior's marginal on the global parameters,
        information :math:`J_g = (\\bar{P}_{gg})^{-1}` on the global block, is
        removed from both:

        .. math::

            N = P_0^{-1} - J_g, \\qquad
            \\mathbf{b} = P_0^{-1}\\,\\delta x_0 - J_g\\,\\delta\\bar{x}_{0,g} .

        What stays is the data plus the prior on the local states given the
        global ones, which every arc counts once.

        Parameters
        ----------
        filt : FilterOD
            Arc filter that has been run.
        solution : SolutionOD
            Its solution.

        Returns
        -------
        dict
            ``N`` and ``b`` over the estimated states, the partition
            (``local_idx``, ``global_idx``, ``local_full_idx``,
            ``global_full_idx``, ``n_full``), the reference values of the
            global parameters ``g_ref``, the arc's own estimate of them
            ``g_abs``, their a priori values ``g_apriori`` and covariance
            ``P_apriori_g``, the scale ``global_scale`` of the arc's units of
            them to the global ones, and ``solution``. The global elements of
            all of them are in the global units (:meth:`_global_unit_scale`).
        """
        local_idx, global_idx, local_full_idx, global_full_idx = self._get_partition(filt)
        dx_0, P_0 = self._extract_dx_P_at_t0(filt, solution)

        N = self._safe_inv(P_0)
        N = 0.5 * (N + N.T)
        b = N @ dx_0

        g = _np.asarray(global_idx, dtype=int)
        g_ref = self._extract_global_abs(filt, global_idx)
        P_apr = _np.asarray(filt.apriori_covariance_est, dtype=float)
        P_apriori_g = P_apr[_np.ix_(g, g)]
        # A priori state minus the current reference, estimated states only
        dx_bar_full = _np.asarray(filt._apriori_deviation(0), dtype=float).ravel()
        dx_bar = dx_bar_full[self._est_index(filt, dx_bar_full.size)]

        if self.subtract_arc_priors and g.size:
            # Remove the arc's prior on the global parameters
            J_g = self._safe_inv(P_apriori_g)
            N[_np.ix_(g, g)] -= J_g
            b[g] -= J_g @ dx_bar[g]

        # In the global units: with x = D x', D the inverse of the scale of
        # each estimated element to them, N' = D N D and b' = D b
        scale = self._global_unit_scale(filt)
        N = N / _np.outer(scale, scale)
        b = b / scale
        s_g = scale[g]

        return {
            "N": N,
            "b": b,
            "local_idx": local_idx,
            "global_idx": global_idx,
            "local_full_idx": local_full_idx,
            "global_full_idx": global_full_idx,
            "n_full": filt.n,
            "g_ref": s_g * g_ref,
            "g_abs": s_g * (g_ref + dx_0[g]),
            "g_apriori": s_g * (g_ref + dx_bar[g]),
            "P_apriori_g": P_apriori_g * _np.outer(s_g, s_g),
            "global_scale": s_g,
            "solution": solution,
        }

    def _check_global_layout(self, arcs: list) -> None:
        """
        Check that every arc estimates the same global entries.

        Raises
        ------
        GlobalLayoutError
            If an arc's global entries (name and size) differ from the first
            arc's.
        """
        layouts = [
            [(name, len(est)) for name, est, _ in self._global_entries(filt)]
            for filt in self.filters
        ]
        for i, layout in enumerate(layouts):
            if layout != layouts[0]:
                raise self.GlobalLayoutError(
                    f"Arc {i} has global components {layout}; expected "
                    f"{layouts[0]}, as arc 0. Every arc must estimate the same "
                    "global parameters."
                )

    def _global_prior(self, arcs: list):
        """
        Information and mean of the prior on the global parameters, counted once.

        Returns
        -------
        tuple or None
            ``(Lambda_0, g_prior)``: the prior information matrix and the a
            priori values. None when no prior enters here: no global
            parameters, or ``subtract_arc_priors=False`` without
            ``global_apriori_cov`` (each arc keeps its own).

        Raises
        ------
        GlobalAprioriError
            If ``global_apriori_cov`` or ``global_apriori_state`` does not
            match the global vector, or the prior is taken from the arcs and
            they disagree on it.
        """
        n_G = len(arcs[0]["global_idx"])
        if n_G == 0:
            return None
        if self.global_apriori_cov is not None:
            P_prior = self.global_apriori_cov
            if isinstance(P_prior, CovarianceMatrix):
                # Each element in the units of the global vector
                P_prior = P_prior.in_units(self._global_units()).matrix_without_units()
            P_prior = _np.asarray(P_prior, dtype=float)
            if P_prior.shape != (n_G, n_G):
                raise self.GlobalAprioriError(
                    f"global_apriori_cov has shape {P_prior.shape}; the global "
                    f"vector has {n_G} components, so it must be ({n_G}, {n_G})."
                )
        elif self.subtract_arc_priors:
            # The arcs' own prior, once
            P_prior = arcs[0]["P_apriori_g"]
            for i, d in enumerate(arcs[1:], start=1):
                if not _np.allclose(d["P_apriori_g"], P_prior, rtol=1e-12, atol=0.0):
                    raise self.GlobalAprioriError(
                        f"Arcs 0 and {i} have different a priori covariances of "
                        "the global parameters, and the prior on them counts "
                        "once: pass global_apriori_cov."
                    )
        else:
            return None

        if self.global_apriori_state is not None:
            g_prior = self.global_apriori_state
            if isinstance(g_prior, (list, tuple)) and any(
                    isinstance(value, ArrayWUnits) for value in g_prior):
                g_prior = self._values_in_global_units(g_prior)
            g_prior = _np.asarray(g_prior, dtype=float).ravel()
            if g_prior.size != n_G:
                raise self.GlobalAprioriError(
                    f"global_apriori_state has {g_prior.size} values; the global "
                    f"vector has {n_G}."
                )
        else:
            g_prior = arcs[0]["g_apriori"]
            for i, d in enumerate(arcs[1:], start=1):
                if not _np.allclose(d["g_apriori"], g_prior, rtol=1e-12, atol=0.0):
                    raise self.GlobalAprioriError(
                        f"Arcs 0 and {i} have different a priori values of the "
                        f"global parameters ({g_prior.tolist()} and "
                        f"{d['g_apriori'].tolist()}), and the prior on them "
                        "counts once: pass global_apriori_state."
                    )
        return self._safe_inv(P_prior), g_prior

    def _values_in_global_units(self, values: list) -> _np.ndarray:
        """
        Global values given as quantities, in the global units.

        Parameters
        ----------
        values : list of ArrayWUnits or float
            One entry per global component, in the order of the global
            vector; a number, or a quantity without units, is taken in the
            global units already.

        Returns
        -------
        np.ndarray
            Shape (n_G,).

        Raises
        ------
        GlobalAprioriError
            If the values do not match the global vector, or a quantity has
            units of another dimension.
        """
        units = self._global_units()
        unitless = Units.get_units("unitless")
        out = []
        for value in values:
            array = _np.ravel(getattr(value, "values", value)).astype(float)
            given = getattr(value, "units", None)
            target = units[len(out)] if len(out) < len(units) else None
            # Units refuse comparison with None: test for it first
            if (given is not None and target is not None
                    and given != unitless and given != target):
                try:
                    array = _np.ravel(ArrayWUnits.values_in(value, target)).astype(float)
                except ValueError as error:
                    raise self.GlobalAprioriError(
                        f"A global a priori value is in {given}, which do not convert "
                        f"to the {target} of the global vector."
                    ) from error
            out.extend(array.tolist())
        if len(out) != len(units):
            raise self.GlobalAprioriError(
                f"global_apriori_state has {len(out)} values; the global vector "
                f"has {len(units)}."
            )
        return _np.asarray(out)

    # ─────────────────────────────────────────────────────────
    # Continuity constraints
    # ─────────────────────────────────────────────────────────

    def _continuity_state(self, i: int, t_c: float) -> tuple:
        """
        Position and velocity of an arc's body at a continuity epoch, and their partials.

        Parameters
        ----------
        i : int
            Arc index.
        t_c : float
            Continuity epoch, TDB seconds past J2000.

        Returns
        -------
        X : np.ndarray
            Shape (6,), position and velocity on the reference, km and km/s.
        A : np.ndarray
            Shape (6, n_est), their partials with respect to the arc's
            estimated states at its initial epoch,
            :math:`\\Phi(t_c)\\,\\Phi(t_0)^{-1}` on the position and velocity
            rows, scaled to km and km/s.
        frame, origin
            The trajectory's frame and origin.

        Raises
        ------
        ContinuityError
            If ``t_c`` is not a propagation epoch of the arc, or the arc's
            state holds no position and velocity of its trajectory's body.
        """
        filt = self.filters[i]
        traj = filt.trajectory
        ets = _np.asarray(traj.epoch.et, dtype=float).ravel()
        hits = _np.flatnonzero(_np.abs(ets - t_c) <= 1e-6)
        if hits.size == 0:
            raise self.ContinuityError(
                f"The continuity epoch {t_c} is not a propagation epoch of arc "
                f"{i}, whose trajectory runs from {ets[0]} to {ets[-1]}. Add it to "
                "that arc's tspan: the earlier arc of a pair must be propagated "
                "to the later arc's initial epoch, or to the epoch given in "
                "continuity_epochs."
            )
        k = int(hits[0])
        km = SpiceManager._spc_pos_units
        kms = SpiceManager._spc_vel_units
        pos = _np.asarray(traj.position.convert_to(km).values, dtype=float).reshape(-1, 3)[k]
        vel = _np.asarray(traj.velocity.convert_to(kms).values, dtype=float).reshape(-1, 3)[k]

        # Rows of the body's position and velocity, and their scale to km, km/s
        sid = getattr(traj.body, "spice_id", None)
        rows = {}
        cursor = 0
        for name, dim, _est, _dyn, owner, value in traj.state_definition:
            if name in ("position", "velocity") and getattr(owner, "spice_id", None) == sid:
                target = km if name == "position" else kms
                scale = ArrayWUnits.values_in(
                    ArrayWUnits(_np.ones(dim), value.quantity.units), target
                )
                rows[name] = (_np.arange(cursor, cursor + dim), scale)
            cursor += dim
        if set(rows) != {"position", "velocity"}:
            raise self.ContinuityError(
                f"Arc {i}'s state holds no position and velocity of its "
                f"trajectory's body ({getattr(traj.body, 'name', sid)}), which "
                "a continuity constraint ties."
            )
        idx = _np.concatenate([rows["position"][0], rows["velocity"][0]])
        scale = _np.concatenate([rows["position"][1], rows["velocity"][1]])

        Phi_c = _np.asarray(traj.get_STM(epoch=float(ets[k])), dtype=float)
        Phi_0 = _np.asarray(traj.get_STM(epoch=self._initial_epoch(filt)), dtype=float)
        Phi = Phi_c @ _np.linalg.inv(Phi_0)
        est = self._est_index(filt, Phi.shape[0])
        A = scale[:, None] * Phi[_np.ix_(idx, est)]
        return _np.concatenate([pos, vel]), A, traj.ref_frame, traj.origin

    @staticmethod
    def _continuity_state_in(X, A, frame_from, origin_from, frame_to, origin_to, t_c: float):
        """
        An arc's position and velocity, and their partials, in another frame
        and about another origin.

        Parameters
        ----------
        X : np.ndarray
            Shape (6,), position and velocity, km and km/s.
        A : np.ndarray
            Shape (6, n_est), their partials (:meth:`_continuity_state`).
        frame_from, origin_from : Frame, str or Body
            Frame and origin they are in.
        frame_to, origin_to : Frame, str or Body
            Frame and origin to put them in.
        t_c : float
            Epoch, TDB seconds past J2000.

        Returns
        -------
        tuple of np.ndarray
            ``X`` through the SPICE state transformation, origin included, and
            ``A`` through its Jacobian, the 6x6 frame transformation (moving
            the origin adds a state the arc's deviations do not change).
        """
        def name_of(value):
            return getattr(value, "name", value)

        same_frame = name_of(frame_from) == name_of(frame_to)
        same_origin = (origin_from is origin_to
                       or getattr(origin_from, "spice_id", origin_from)
                       == getattr(origin_to, "spice_id", origin_to))
        if same_frame and same_origin:
            return X, A
        X = _np.asarray(SpiceManager.transform_states(
            _np.array([t_c]), _np.asarray(X, dtype=float)[None, :],
            origin_from, frame_from, origin_to, frame_to), dtype=float).reshape(6)
        if not same_frame:
            # The image of the identity about one origin: the frame Jacobian
            T = _np.asarray(SpiceManager.transform_states(
                _np.full(6, t_c), _np.eye(6), origin_from, frame_from,
                origin_from, frame_to), dtype=float).T
            A = T @ A
        return X, A

    @staticmethod
    def _estimated_units(filt) -> list:
        """
        Units of each estimated element of an arc's state, as integrated.

        Returns
        -------
        list of Units or None
            One entry per estimated element, in the order of the estimated
            states, from the state definition of the arc's reference
            trajectory (:meth:`_global_entries`); ``None`` for a component
            without a value.
        """
        units = []
        for _name, dim, est_flag, _dyn, _body, value in filt.trajectory.state_definition:
            if est_flag == "estimated":
                quantity = getattr(value, "quantity", value)
                units.extend([getattr(quantity, "units", None)] * int(dim))
        return units

    def _global_units(self) -> list:
        """
        Units of the global vector: those arc 0 integrates its global
        components in, one per element.
        """
        filt = self.filters[0]
        units = self._estimated_units(filt)
        return [units[k] for k in self._get_partition(filt)[1]]

    def _global_unit_scale(self, filt) -> _np.ndarray:
        """
        Value, in the global units, of one unit of each estimated element of
        an arc: 1 for its local states, the conversion factor of each global
        one from the units the arc integrates it in.

        Returns
        -------
        np.ndarray
            Shape (n_est,).

        Raises
        ------
        GlobalLayoutError
            If an arc holds a global component in units of another dimension
            than arc 0.
        """
        units = self._estimated_units(filt)
        scale = _np.ones(len(units))
        unitless = Units.get_units("unitless")
        global_idx = self._get_partition(filt)[1]
        for k, target in zip(global_idx, self._global_units()):
            given = units[k]
            # Units refuse comparison with None: test for it first
            if given is None or target is None or given == target:
                continue
            if unitless in (given, target):
                raise self.GlobalLayoutError(
                    f"A global component is in {given} in one arc and {target} in "
                    "arc 0: units of different dimensions."
                )
            try:
                scale[k] = float(_np.ravel(ArrayWUnits.values_in(ArrayWUnits(1.0, given), target))[0])
            except ValueError as error:
                raise self.GlobalLayoutError(
                    f"A global component is in {given} in one arc and {target} in "
                    "arc 0: units of different dimensions."
                ) from error
        return scale

    def _continuity_rows(self) -> list:
        """
        Linearized continuity constraints between consecutive arcs.

        For arcs :math:`i` and :math:`j = i + 1` at the epoch :math:`t_c`,

        .. math::

            X_i(t_c) - X_j(t_c) = \\boldsymbol{\\epsilon}, \\qquad
            \\boldsymbol{\\epsilon} \\sim N(0, \\Sigma_c),

        is one pseudo-observation of the position and velocity, linearized as
        :math:`\\mathbf{z} = A_i\\,\\delta x_i - A_j\\,\\delta x_j`, with
        :math:`\\mathbf{z} = -(X_i^*(t_c) - X_j^*(t_c))` on the references and
        :math:`A` from :meth:`_continuity_state`.

        Returns
        -------
        list of dict
            Per constrained pair: ``arcs`` (i, j), ``epoch``, ``A_i``, ``A_j``,
            ``z`` and the weights ``w`` (one over the sigmas squared), in km
            and km/s.

        The two arcs may be integrated in different frames and about
        different origins: the later one is put in the frame and about the
        origin of the earlier one (:meth:`_continuity_state_in`).

        Raises
        ------
        ContinuityError
            If a sigma is not positive and finite.
        """
        km = SpiceManager._spc_pos_units
        kms = SpiceManager._spc_vel_units
        rows = []
        for k, pair in enumerate(self.continuity_sigma):
            if pair is None:
                continue
            i, j = k, k + 1
            t_c = self.continuity_epochs[k]
            if t_c is None:
                t_c = self._initial_epoch(self.filters[j])
            X_i, A_i, frame_i, origin_i = self._continuity_state(i, t_c)
            X_j, A_j, frame_j, origin_j = self._continuity_state(j, t_c)
            # Both in the frame and about the origin of the earlier arc
            X_j, A_j = self._continuity_state_in(
                X_j, A_j, frame_j, origin_j, frame_i, origin_i, t_c)
            # Columns per unit of the global vector, as the normal equations
            A_i = A_i / self._global_unit_scale(self.filters[i])[None, :]
            A_j = A_j / self._global_unit_scale(self.filters[j])[None, :]
            sigma = _np.concatenate([
                _np.broadcast_to(ArrayWUnits.values_in(pair[0], km), (3,)),
                _np.broadcast_to(ArrayWUnits.values_in(pair[1], kms), (3,)),
            ]).astype(float)
            if not _np.all(_np.isfinite(sigma) & (sigma > 0.0)):
                raise self.ContinuityError(
                    f"The continuity sigmas between arcs {i} and {j} must be "
                    f"positive and finite, not {sigma.tolist()} (km, km/s)."
                )
            rows.append({
                "arcs": (i, j),
                "epoch": float(t_c),
                "A_i": A_i,
                "A_j": A_j,
                "z": -(X_i - X_j),
                "w": 1.0 / sigma**2,
            })
        return rows

    # ─────────────────────────────────────────────────────────
    # Joint solution
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def _solve_joint(arcs: list, constraints: list = (), prior=None) -> dict:
        """
        Solve the joint normal equations of every arc, the global prior and the constraints.

        The unknowns are every arc's local correction :math:`\\delta a_i` and
        the global parameters about a common reference :math:`\\bar{g}`
        (arc 0's reference values), :math:`y = g - \\bar{g}`. Arc :math:`i`'s
        deviation from its own reference is then
        :math:`\\delta x_i = S_i u + o_i`, :math:`S_i` placing its states in
        :math:`u = [\\delta a_1, \\dots, \\delta a_N, y]` and :math:`o_i`
        holding :math:`\\bar{g} - g_i^*` on its global entries. The normal
        equations

        .. math::

            \\Big( \\sum_i S_i^T N_i S_i + \\Lambda_0
                  + \\sum_c G_c^T W_c G_c \\Big) u
            = \\sum_i S_i^T (\\mathbf{b}_i - N_i o_i)
              + \\Lambda_0 (g_0 - \\bar{g})
              + \\sum_c G_c^T W_c \\mathbf{z}_c'

        are solved directly, :math:`\\Lambda_0` acting on the global block,
        :math:`G_c = A_i S_i - A_j S_j` and
        :math:`\\mathbf{z}_c' = \\mathbf{z}_c - A_i o_i + A_j o_j` for a
        constraint between arcs :math:`i` and :math:`j`. Without constraints
        the matrix is block-arrow, and eliminating the local blocks arc by arc
        (Schur complement) gives the same solution; a constraint couples two
        arcs' local blocks.

        Parameters
        ----------
        arcs : list of dict
            From :meth:`_arc_normal_equations`.
        constraints : list of dict, optional
            From :meth:`_continuity_rows`.
        prior : tuple, optional
            ``(Lambda_0, g_prior)`` from :meth:`_global_prior`.

        Returns
        -------
        dict
            ``x_G`` (absolute global estimate), ``P_G``, per arc ``delta_a``
            (local correction), ``delta_G`` (global correction about its own
            reference) and ``P_a`` (joint covariance of its local states), and
            per constraint ``mismatch``, the position and velocity difference
            the solution predicts at its epoch.
        """
        n_G = len(arcs[0]["global_idx"])
        sizes = [len(d["local_idx"]) for d in arcs]
        starts = _np.concatenate([[0], _np.cumsum(sizes)]).astype(int)
        n_L = int(starts[-1])
        dim = n_L + n_G
        G = _np.arange(n_L, dim)
        g_bar = _np.asarray(arcs[0]["g_ref"], dtype=float)

        N = _np.zeros((dim, dim))
        b = _np.zeros(dim)
        places, offsets = [], []
        for i, d in enumerate(arcs):
            place = _np.empty(d["N"].shape[0], dtype=int)
            place[d["local_idx"]] = starts[i] + _np.arange(sizes[i])
            place[d["global_idx"]] = G
            # Arc deviation dx_i = S_i u + o_i about its own reference
            offset = _np.zeros(place.size)
            offset[d["global_idx"]] = g_bar - d["g_ref"]
            N[_np.ix_(place, place)] += d["N"]
            b[place] += d["b"] - d["N"] @ offset
            places.append(place)
            offsets.append(offset)

        if prior is not None:
            Lambda_0, g_prior = prior
            N[_np.ix_(G, G)] += Lambda_0
            b[G] += Lambda_0 @ (g_prior - g_bar)

        rows = []
        for c in constraints:
            i, j = c["arcs"]
            A = _np.zeros((c["z"].size, dim))
            A[:, places[i]] += c["A_i"]
            A[:, places[j]] -= c["A_j"]
            z = c["z"] - c["A_i"] @ offsets[i] + c["A_j"] @ offsets[j]
            AW = A.T * c["w"]
            N += AW @ A
            b += AW @ z
            rows.append((A, z))

        P = MultiFilterOD._safe_inv(0.5 * (N + N.T))
        P = 0.5 * (P + P.T)
        u = P @ b

        x_G = g_bar + u[G]
        return {
            "x_G": x_G,
            "P_G": P[_np.ix_(G, G)],
            "delta_a": [u[starts[i]:starts[i + 1]] for i in range(len(arcs))],
            "delta_G": [x_G - d["g_ref"] for d in arcs],
            "P_a": [P[starts[i]:starts[i + 1], starts[i]:starts[i + 1]]
                    for i in range(len(arcs))],
            "mismatch": [A @ u - z for A, z in rows],
        }

    # ─────────────────────────────────────────────────────────
    # Reinitialize arc
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def _reinitialize_arc(
        filt,
        arc_d: dict,
        delta_a: _np.ndarray,
        delta_G: _np.ndarray,
        traj_name: Optional[str] = None,
        rebuild: bool = False,
    ) -> None:
        """
        Apply combined local and global corrections to an arc filter and re-propagate.

        Assembles the full-state correction vector by placing ``delta_a`` at
        the local parameter indices and ``delta_G`` at the global parameter
        indices, then calls :meth:`FilterOD._reinitialize` to re-propagate the
        reference trajectory and rebuild measurement datasets. The correction
        moves the reference only: it is added to the arc's applied total
        (``_delta0_total``), so its a priori state stays where it was, as
        between the iterations of :meth:`FilterOD.fit`, and to its per-epoch
        cumulative deviation.

        If the total correction norm is below ``1e-20`` the call is skipped to
        avoid unnecessary re-propagation, unless ``rebuild`` is set.

        Parameters
        ----------
        filt : FilterOD
            Arc filter to reinitialise.
        arc_d : dict
            Arc data dict from :meth:`_arc_normal_equations`, containing
            ``local_full_idx``, ``global_full_idx``, and ``n_full`` (and
            optionally the arc's ``solution``).
        delta_a : np.ndarray
            Local parameter correction, shape ``(n_a,)``.
        delta_G : np.ndarray
            Global parameter correction ``x_G_combined - x_G_ref``,
            shape ``(n_G,)``, in the global units.
        traj_name : str, optional
            Name for the new trajectory BSP file after reinitialisation.
        rebuild : bool
            Reinitialise even when the correction is zero, so that the
            datasets are rebuilt after a :meth:`fit` callback changed the
            data they are built from.
        """
        correction = _np.zeros(arc_d["n_full"])
        if len(arc_d["local_full_idx"]) > 0 and delta_a.size > 0:
            correction[arc_d["local_full_idx"]] = delta_a
        if len(arc_d["global_full_idx"]) > 0:
            # From the global units to those the arc integrates them in
            correction[arc_d["global_full_idx"]] = (
                _np.asarray(delta_G, dtype=float) / arc_d.get("global_scale", 1.0))

        if _np.linalg.norm(correction) < 1e-20 and not rebuild:
            return

        MultiFilterOD._shift_cumulative_deviation(filt, arc_d.get("solution"), correction)
        filt._reinitialize(
            state_deviation=correction.reshape(-1, 1),
            traj_name=traj_name,
        )
        # The a priori state stays: the correction moved the reference only
        applied = getattr(filt, "_delta0_total", None)
        if applied is not None:
            filt._delta0_total = (
                _np.asarray(applied, dtype=float).reshape(-1, 1) + correction.reshape(-1, 1)
            )

    @staticmethod
    def _shift_cumulative_deviation(filt, solution, correction: _np.ndarray) -> None:
        """
        Record a correction at :math:`t_0` in the arc's per-epoch cumulative deviation.

        The arc's last pass reported its deviation on top of what earlier
        passes applied (``deviation_cumulative - deviation_est`` at each
        epoch); the multi-arc correction replaces that pass's deviation, and
        reaches epoch :math:`t_k` as :math:`\\Phi(t_k)\\,\\Phi(t_0)^{-1}` times
        it. Nothing is recorded when the solution holds no aligned histories.
        """
        dev = getattr(solution, "deviation_est", None)
        cum = getattr(solution, "deviation_cumulative", None)
        times = getattr(filt, "timeline_times", None)
        if dev is None or cum is None or times is None:
            return
        dev = _np.atleast_2d(_np.asarray(dev, dtype=float))
        cum = _np.atleast_2d(_np.asarray(cum, dtype=float))
        times = _np.asarray(times, dtype=float).ravel()
        if not (dev.shape == cum.shape == (times.size, correction.size)):
            return
        Phi_0_inv = _np.linalg.inv(_np.asarray(
            filt.trajectory.get_STM(epoch=MultiFilterOD._initial_epoch(filt)), dtype=float))
        step = Phi_0_inv @ correction
        mapped = _np.array([
            _np.asarray(filt.trajectory.get_STM(epoch=float(t)), dtype=float) @ step
            for t in times
        ])
        filt._cumulative_deviation = cum - dev + mapped
        filt._cumulative_epochs = times.copy()

    # ─────────────────────────────────────────────────────────
    # Main fit
    # ─────────────────────────────────────────────────────────

    def fit(
        self,
        max_outer_iters: int = 5,
        max_inner_iters: int = 10,
        convergence_threshold: float = 1e-6,
        convergence_threshold_cost: float = 1e-3,
        convergence_criterion: str = "any",
        if_sequential_smooth: bool = False,
        traj_name: Optional[str] = None,
        verbose: int | bool | None = None,
        callback: Optional[Callable] = None,
    ) -> List["SolutionOD"]:
        """
        Run multi-arc orbit determination.

        Parameters
        ----------
        max_outer_iters : int
            Maximum outer (joint-solution) iterations.
        max_inner_iters : int
            Maximum iterations of each arc's own fit in the first outer
            iteration, which brings every arc near its own solution before the
            arcs are combined. Later outer iterations run one pass of each
            arc, linearized at the joint solution: further passes would move
            the arc back to its own solution.
        convergence_threshold : float
            Threshold on the outer correction (see Notes), and on the RMS
            deviation of the first outer iteration's arc fits.
        convergence_threshold_cost : float
            Threshold on the relative change of the normalised weighted cost
            :math:`J/n = \\sum_i (r_i/\\sigma_i)^2 / n` between iterations. In the
            outer loop the cost is that of every arc's pre-fit residuals, the
            data at the references the joint solution set (post-fit for an arc
            storing none). Weakly observable global parameters keep drifting
            between outer iterations without improving the fit; this test
            declares convergence in that case.
        convergence_criterion : str
            How the correction and cost tests are combined, for both loops:
            ``'any'`` (default), ``'deviation'``, ``'cost'``, or ``'both'``.
            See :meth:`~scarabaeus.FilterOD.fit`.
        if_sequential_smooth : bool
            Smooth each arc after every pass. An arc with process noise needs
            it for its normal equations to be exact.
        traj_name : str, optional
            Base name for trajectory files; arc index and outer iteration
            number are appended automatically.
        verbose : int, bool or None, optional
            Verbosity, as in :class:`~scarabaeus.Verbosity`: 0 prints nothing,
            1 one line per outer iteration and the outcome, 2 the banners and
            each arc's fit in full. ``False`` is 0 and ``True`` 2. Defaults to
            ``None``, the library default.
        callback : callable, optional
            Called as ``callback(multi_filter, outer, arc_solutions)`` after
            every outer iteration, with this object, the outer iteration number
            and the solution of each arc in the order of ``filters``. It runs
            once the outer convergence test is done and before the arcs are
            reinitialised for the next one.
            Its return value is ignored. It is the place to reweight or edit
            the data between outer iterations, as the ``callback`` of
            :meth:`~scarabaeus.FilterOD.fit` is between the iterations of one
            filter: a sigma set on an arc's model
            (:meth:`~scarabaeus.FilterOD.set_measurement_sigmas`, or
            ``model.sigma = ...``) or an outlier flagged through
            ``MeasurementSpec.flag`` takes effect when that arc's datasets are
            rebuilt for the next outer iteration, so one made after the last
            outer iteration does nothing within this call. The inner fit of
            each arc runs without a callback. Defaults to None.

        Returns
        -------
        list[SolutionOD]
            One solution per arc from the final outer iteration: each arc's
            own last pass, on a reference at the joint solution. Each
            solution's ``multi_arc_global`` attribute contains:

            * ``x_G``                — (n_G,) joint absolute estimate of the
              global parameters, in the order of ``global_param_names``
            * ``P_G``                — (n_G, n_G) its covariance
            * ``global_units``       — name of the units of each element of
              ``x_G``, ``P_G`` and ``arc_global_abs`` (arc 0's)
            * ``global_param_names`` — sorted list of global parameter names
            * ``arc_global_abs``     — per-arc absolute estimates from each
              arc's own data and prior
            * ``arc_local_covariance`` — per-arc joint covariance of the arc's
              estimated local states, in the order of its state
            * ``continuity_epochs``  — per consecutive pair, the constraint
              epoch, or None for a free pair
            * ``continuity_mismatch`` — per consecutive pair, the position and
              velocity of the earlier arc minus the later one at that epoch
              that the joint solution predicts (km, km/s), or None
            * ``n_outer``            — outer iterations performed
            * ``converged``          — True if outer loop converged
            * ``criterion``          — convergence criterion used
            * ``cost``               — total weighted cost of the last outer step
            * ``cost_normalized``    — that cost divided by ``n_residuals``
            * ``cost_relative_change`` — its relative change vs. the previous step
            * ``n_residuals``        — residuals contributing to ``cost``

        Raises
        ------
        ConvergenceCriterionError
            If ``convergence_criterion`` is not one of the accepted values.
        GlobalLayoutError
            If the arcs do not estimate the same global parameters.
        GlobalAprioriError
            If the prior on the global parameters is ambiguous or malformed.
        ContinuityError
            If a continuity constraint cannot be formed.

        Notes
        -----
        The outer correction test passes when the joint solution moves every
        arc's reference by little: the RMS of the local corrections (absolute,
        as in :meth:`~scarabaeus.FilterOD.fit`) and the RMS of the global
        corrections relative to :math:`\\max(|\\hat{x}_G|, 1)` must both be
        below ``convergence_threshold``. The last joint correction is not
        applied, as the last pass's deviation in
        :meth:`~scarabaeus.FilterOD.fit` is not.

        Reweighting the data from ``callback`` changes the scale of the cost, so
        the cost test of the next outer iteration compares two differently
        weighted costs; prefer ``convergence_criterion='deviation'`` across a
        change of sigmas.

        Examples
        --------
        >>> # Loosen the range sigma of every arc after the first outer iteration
        >>> def reweight(multi, outer, arc_solutions):
        ...     if outer == 1:
        ...         for filt in multi.filters:
        ...             filt.set_measurement_sigmas({"GS1 Range": ArrayWUnits(5.0, m)})
        >>> arc_solutions = multi.fit(callback=reweight)
        """
        criterion = str(convergence_criterion).lower()
        if criterion not in ("any", "deviation", "cost", "both"):
            raise self.ConvergenceCriterionError(
                f"Unknown convergence_criterion '{convergence_criterion}'. "
                "Choose 'any', 'deviation', 'cost', or 'both'."
            )

        cost_normalized_prev = float("nan")
        cost_total = float("nan")
        cost_normalized = float("nan")
        cost_change = float("inf")
        n_residuals_total = 0
        arc_solutions = [None] * len(self.filters)
        joint: Optional[dict] = None
        arcs: list = []
        constraints: list = []
        outer_converged = False
        converged_deviation = False
        converged_cost = False
        outer = 0

        level = Verbosity.resolve(verbose)
        full = level >= Verbosity.FULL
        # The arcs' fits are stages of the outer iteration
        inner = Verbosity.inner(level)

        if full:
            Verbosity.banner("MultiFilterOD: fit")
            n_tied = sum(pair is not None for pair in self.continuity_sigma)
            print(f"  arcs: {len(self.filters)}")
            print(f"  global parameters: {sorted(self.global_param_names)}")
            print(f"  continuity constraints: {n_tied}")
            print(f"  max outer / inner iterations: {max_outer_iters} / {max_inner_iters}")
            print(
                f"  convergence: {criterion} of RMS correction < "
                f"{convergence_threshold:.1e}, relative cost change < "
                f"{convergence_threshold_cost:.1e}"
            )

        # An outer iteration's time includes moving the arcs before it
        started = time.perf_counter()
        for outer in range(1, max_outer_iters + 1):
            # The later outer iterations open before the arcs move
            if full and outer == 1:
                Verbosity.heading(f"MultiFilterOD: outer iteration {outer}")

            arcs = []
            cost_total = 0.0
            n_residuals_total = 0

            # ── Arc passes: to convergence first, then one pass each ───────
            for i, filt in enumerate(self.filters):
                if full:
                    Verbosity.heading(f"MultiFilterOD: arc {i + 1} of {len(self.filters)}")

                arc_base = (
                    f"{traj_name.replace('.bsp','')}_arc{i+1}" if traj_name else None
                )
                arc_traj = f"{arc_base}_outer{outer}.bsp" if arc_base else None

                with Verbosity.scope(inner):
                    solution, n_inner, inner_conv = filt.fit(
                        max_iterations=max_inner_iters if outer == 1 else 1,
                        convergence_threshold=convergence_threshold,
                        convergence_threshold_cost=convergence_threshold_cost,
                        convergence_criterion=criterion,
                        if_sequential_smooth=if_sequential_smooth,
                        verbose=inner,
                        traj_name=arc_traj,
                    )
                arc_solutions[i] = solution

                # Data cost at the arc's reference, where the joint solution
                # put it; post-fit when no pre-fit residuals are stored
                cost_arc, n_res_arc = filt._cost_function(filt.prefit_residuals)
                if n_res_arc == 0:
                    cost_arc, n_res_arc = filt._cost_function()
                if n_res_arc > 0:
                    cost_total += cost_arc
                    n_residuals_total += n_res_arc

                arcs.append(self._arc_normal_equations(filt, solution))

            # ── Joint solution ─────────────────────────────────────────────
            self._check_global_layout(arcs)
            constraints = self._continuity_rows()
            joint = self._solve_joint(arcs, constraints, self._global_prior(arcs))

            if full:
                Verbosity.heading("MultiFilterOD: joint solution")
            if full and joint["x_G"].size:
                print(f"  global estimate: {joint['x_G']}")
                print(f"  global sigma: {_np.sqrt(_np.diag(joint['P_G']))}")
                for i, d in enumerate(arcs):
                    print(f"  arc {i + 1} alone: {d['g_abs']}")

            # ── Outer convergence check ────────────────────────────────────
            # Total weighted cost over all arcs, normalized by the number of
            # residuals so that measurement editing does not look like a change.
            cost_normalized = (
                cost_total / n_residuals_total
                if n_residuals_total > 0
                else float("nan")
            )
            cost_change = float("inf")
            if _np.isfinite(cost_normalized) and _np.isfinite(cost_normalized_prev):
                cost_change = abs(cost_normalized - cost_normalized_prev) / max(
                    abs(cost_normalized_prev), 1e-300
                )

            # Correction of every arc's reference: locals absolute, globals
            # relative to the estimate
            local_steps = _np.concatenate([_np.zeros(0)] + joint["delta_a"])
            scale = _np.maximum(_np.abs(joint["x_G"]), 1.0)
            global_steps = _np.concatenate(
                [_np.zeros(0)] + [d_G / scale for d_G in joint["delta_G"]])
            rms_local = float(_np.sqrt(_np.mean(local_steps**2))) if local_steps.size else 0.0
            rms_global = float(_np.sqrt(_np.mean(global_steps**2))) if global_steps.size else 0.0

            converged_deviation = bool(max(rms_local, rms_global) < convergence_threshold)
            converged_cost = bool(cost_change < convergence_threshold_cost)

            if criterion == "deviation":
                outer_converged = converged_deviation
            elif criterion == "cost":
                outer_converged = converged_cost
            elif criterion == "both":
                outer_converged = converged_deviation and converged_cost
            else:  # "any"
                outer_converged = converged_deviation or converged_cost

            if full:
                for c, mismatch in zip(constraints, joint["mismatch"]):
                    i, j = c["arcs"]
                    print(
                        f"  continuity of arcs {i + 1}-{j + 1}: |dr| "
                        f"{_np.linalg.norm(mismatch[:3]):.3e} km, |dv| "
                        f"{_np.linalg.norm(mismatch[3:]):.3e} km/s"
                    )
            if level >= Verbosity.SUMMARY:
                line = (
                    f"MultiFilterOD: outer iteration {outer}, RMS correction local "
                    f"{rms_local:.3e}, global (relative) {rms_global:.3e}"
                )
                if n_residuals_total > 0:
                    line += f", J/n {cost_normalized:.3e} (n = {n_residuals_total})"
                    if _np.isfinite(cost_change):
                        line += f", relative cost change {cost_change:.1e}"
                else:
                    line += ", no weighted residuals (cost test inactive)"
                line += f", {time.perf_counter() - started:.1f} s"
                triggers = [
                    label for label, met in (
                        ("RMS correction", converged_deviation),
                        ("cost", converged_cost),
                    ) if outer_converged and met
                ]
                if triggers:
                    line += f", converged ({' and '.join(triggers)})"
                print(line)
            started = time.perf_counter()

            if callback is not None:
                callback(self, outer, list(arc_solutions))

            if outer_converged:
                break

            cost_normalized_prev = cost_normalized

            # ── Move every arc to the joint solution ───────────────────────
            if outer < max_outer_iters:
                if full:
                    Verbosity.heading(f"MultiFilterOD: outer iteration {outer + 1}")
                for i, (filt, d) in enumerate(zip(self.filters, arcs)):
                    if full:
                        Verbosity.heading(
                            f"MultiFilterOD: arc {i + 1} of {len(self.filters)} "
                            "to the joint solution"
                        )

                    arc_base = (
                        f"{traj_name.replace('.bsp','')}_arc{i+1}"
                        if traj_name
                        else None
                    )
                    upd_traj = (
                        f"{arc_base}_outer{outer}_update.bsp" if arc_base else None
                    )
                    with Verbosity.scope(inner):
                        self._reinitialize_arc(
                            filt,
                            d,
                            joint["delta_a"][i],
                            joint["delta_G"][i],
                            traj_name=upd_traj,
                            rebuild=callback is not None,
                        )

        if not outer_converged and level >= Verbosity.SUMMARY:
            print(f"MultiFilterOD: did not converge in {max_outer_iters} outer iterations")

        # Constraint epoch and mismatch per consecutive pair
        mismatch_by_pair = {c["arcs"][0]: (c["epoch"], m)
                            for c, m in zip(constraints, joint["mismatch"] if joint else [])}
        multi_arc_global = {
            "x_G": None if joint is None else joint["x_G"],
            "P_G": None if joint is None else joint["P_G"],
            "global_param_names": sorted(self.global_param_names),
            # Units of x_G, P_G and arc_global_abs, per element, by name
            "global_units": [None if u is None else str(getattr(u, "name", u))
                             for u in self._global_units()],
            "arc_global_abs": [d["g_abs"].copy() for d in arcs],
            "arc_local_covariance": None if joint is None else joint["P_a"],
            "continuity_epochs": [
                mismatch_by_pair[k][0] if k in mismatch_by_pair else None
                for k in range(len(self.continuity_sigma))
            ],
            "continuity_mismatch": [
                mismatch_by_pair[k][1] if k in mismatch_by_pair else None
                for k in range(len(self.continuity_sigma))
            ],
            "n_outer": outer,
            "converged": outer_converged,
            "criterion": criterion,
            "cost": cost_total,
            "cost_normalized": cost_normalized,
            "cost_relative_change": cost_change,
            "n_residuals": n_residuals_total,
        }
        for sol in arc_solutions:
            if sol is not None:
                sol.multi_arc_global = multi_arc_global

        return arc_solutions
