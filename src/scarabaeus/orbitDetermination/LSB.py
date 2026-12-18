# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    FilterOD,
    SolutionOD,
    Propagator,
    FilterSettings,
    MissionSequence,
    MeasurementSpec,
)
from scarabaeus.utils.Verbosity import Verbosity
from typing import List, Dict, Optional, Tuple
import scarabaeus.utils.NumpyWrapper as np


#######################################################################
class LSB(FilterOD):
    """ Weighted Batch Least-Squares (LSB) estimator for spacecraft orbit determination.

    The LSB accumulates all measurements simultaneously ("batch") rather than
    processing them one by one as in a sequential filter.  All epochs contribute
    to a single linear system that is solved once to obtain the state deviation
    at the reference epoch :math:`t_0`.

    **Normal equations**

    Define :math:`A_k = H_k\\,\\Phi_{k,0}`, the measurement Jacobian at epoch
    :math:`t_k` mapped back to :math:`t_0` via the STM :math:`\\Phi_{k,0}`, and
    :math:`y_k` the prefit residual.  The weighted normal matrix and right-hand
    side are accumulated over all :math:`K` epochs:

    .. math::

        M = P_0^{-1} + \\sum_{k=1}^{K} A_k^T R_k^{-1} A_k, \\qquad
        b = \\sum_{k=1}^{K} A_k^T R_k^{-1} y_k

    where :math:`P_0^{-1}` is the a-priori information matrix.  The solution and
    its covariance are:

    .. math::

        \\hat{x}_0 = M^{-1} b, \\qquad \\hat{P}_0 = M^{-1}.

    :math:`M` is the **information matrix** :math:`\\Lambda` of the full batch,
    so the LSB solution is the maximum-likelihood estimate under Gaussian noise.

    **Consider parameters (Schmidt extension)**

    When consider parameters are present, the cross-term :math:`M_{xc}` is
    accumulated alongside :math:`M_{xx}` and the posterior covariance is
    inflated by the consider contribution:

    .. math::

        \\hat{P}_0 = M_{xx}^{-1} + S_{xc}\\,P_{cc}\\,S_{xc}^T

    where :math:`S_{xc} = -M_{xx}^{-1} M_{xc}` is the consider sensitivity
    matrix (Tapley et al., Chapter 7).

    **Numerical considerations**

    The LSB solves the normal equations directly via matrix inversion, which
    squares the condition number of the problem.  For ill-conditioned measurement
    geometries, :class:`~scarabaeus.SRIFB` provides the same solution through an orthogonal
    QR decomposition that avoids explicit normal-matrix inversion and is
    numerically preferable.

    **Process noise and stochastic parameters**

    Sequential process noise models such as SNC and DMC require intermediate
    time updates between measurement epochs and are therefore **not**
    supported in the purely batch formulation. Use :class:`~scarabaeus.SRIF` or
    :class:`~scarabaeus.LKF` when unmodelled accelerations must be compensated
    sequentially epoch by epoch.

    A batch analogue can still be constructed through so-called
    *"stochastics"*, where empirical accelerations are represented as
    estimated solve-for parameters: first-order Gauss–Markov or
    piecewise-constant accelerations parameterized over predefined
    intervals (``a_pfogm``, ``a_ppoly``) and estimated simultaneously with
    the orbital state. Each batch contributes columns to the design matrix
    :math:`A_k = H_k \\Phi_{k,0}`.

    With :attr:`FilterSettings.stochastic_batches` (the default) the normal
    equations do not hold every batch for the whole arc. Once a batch's
    window has closed its columns are :math:`\\Phi_{PP} G` at every later
    epoch, with :math:`P` the states that are not batches and
    :math:`G = \\Phi_{PP}^{-1} \\Phi_{Pg}` fixed at the window's end, so the
    pseudo-epoch state :math:`\\tilde x = x_0 + \\sum G p` carries its effect
    on the later data (Bierman 1977, appendix VII.B): the normal equations
    are moved onto it and the batch is taken out, its rows kept. They hold
    the pseudo-epoch state, the batches active at the current epoch and the
    permanent states, and the whole state's normal equations are put back
    together from the kept rows where the filter solves, at a node and at
    the end: the solution is the one with every batch in the state. The
    per-epoch covariances hold the states active at their epoch
    (:meth:`SolutionOD.covariance_at` lays them over the full state).

    Parameters
    ----------
    propagator : Propagator or MissionSequence
        Defines the reference trajectory and STMs.
    measurements : MeasurementSpec
        Measurement specification object.
    settings : FilterSettings
        Filter configuration.  ``settings.process_noise`` must be ``None``.
    traj_name : str, optional
        Name for the trajectory BSP file.
    traj_dir : str, optional
        Directory for the trajectory BSP file.
    overwrite_traj : bool, optional
        If ``True``, overwrite any existing trajectory file.
    verbose : int, bool or None, optional
        Verbosity of the construction, as in :class:`~scarabaeus.Verbosity`:
        0 prints nothing, 1 one line, 2 the banners and progress bars of the
        propagation and of every dataset. Defaults to ``None``, the library
        default.

    Raises
    ------
    NotImplementedError
        If ``settings.process_noise`` is not ``None`` (process noise is not
        supported in the batch formulation; use :class:`~scarabaeus.LKF` or :class:`~scarabaeus.SRIF`).

    See Also
    --------
    scarabaeus.SRIFB : Numerically superior batch estimator in the square-root
        information domain; produces the same solution with better conditioning.
    scarabaeus.LKF : Sequential covariance-form filter; supports process noise.
    scarabaeus.FilterOD : Base class providing trajectory and measurement handling.

    Notes
    -----
    The LSB inverts the normal matrix directly, squaring the condition number.
    For ill-conditioned measurement geometries prefer :class:`~scarabaeus.SRIFB`,
    which produces the same solution via an orthogonal QR decomposition.
    Process noise (SNC/DMC) is not supported; use :class:`~scarabaeus.LKF` or
    :class:`~scarabaeus.SRIF` when unmodelled accelerations must be compensated.

    References
    ----------
    .. [1] Tapley, B. D., Schutz, B. E., & Born, G. H. (2004). *Statistical Orbit
       Determination*. Elsevier Academic Press. ISBN 978-0-12-683630-1.
    """

    # Batch estimator: sequential process noise is not applicable.
    _supports_process_noise = False

    # The solution is mapped back through the sequence nodes in ``_compute``.
    _maps_back_sequence = True

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    # The history/residual properties (covariance_history,
    # covariance_consider_history, state_deviation_history, prefit_residuals,
    # postfit_residuals) are inherited from FilterOD.

    def __init__(
        self,
        propagator: Propagator | MissionSequence,
        measurements: MeasurementSpec,
        settings: FilterSettings,
        traj_name: Optional[str] = None,
        traj_dir: Optional[str] = None,
        overwrite_traj: bool = True,
        verbose: int | bool | None = None,
    ):
        super().__init__(
            propagator,
            measurements,
            settings,
            traj_name,
            traj_dir,
            overwrite_traj,
            verbose=verbose,
        )

        if Verbosity.resolve(verbose) >= Verbosity.SUMMARY:
            print(self._setup_summary())

    def _compute(
        self,
        meas_corr: list = None,
        map_back_sequence: bool = True,
        printOutput: bool = True,
    ) -> SolutionOD:
        """
        Compute the batch weighted least-squares solution.

        Iterates over all measurement epochs to accumulate the normal equations,
        then solves for the state deviation at the reference epoch and propagates
        the result forward to all epochs.

        For sequence trajectories, covariance and deviation are transferred
        across leg boundaries using
        :meth:`FilterOD._map_covariance_definition_node` and
        :meth:`FilterOD._map_deviation_definition_node`.  By default, the final
        leg solution is mapped backward through the entire sequence so that
        each leg's reference-epoch solution reflects the global batch estimate;
        states a leg drops at a node are recovered from that leg's forward
        solution (see :meth:`FilterOD._map_back_across_node`).

        Parameters
        ----------
        meas_corr : list, optional
            Correlation factors forwarded to :class:`~scarabaeus.CovarianceMatrix` for
            off-diagonal measurement noise terms.  Defaults to None.
        map_back_sequence : bool, optional
            If True, back-propagate the final leg solution to all previous legs
            through the sequence STMs. If False, each leg keeps the solution of
            the data up to its end, which is not a consistent update of the
            whole sequence. Defaults to True.
        printOutput : bool, optional
            Print per-epoch progress (norm of the normal vector).
            Defaults to True.

        Returns
        -------
        SolutionOD
            Solution object with state deviation history, covariance history,
            and prefit/postfit residuals.
        """

        ## Ensure assumptions
        if self.flag_sequence:
            self._validate_sequence_batch()

        # Initialize arrays for storing information. Start from the first leg:
        # the last pass left its last leg's size, partition and node flag.
        if self.flag_sequence:
            self.n = self.legs_n[0]
            self.flag_node = False
            self._init_consider_partition()

        # Initialize storage as instance attributes
        self.covariance_history = []
        self.covariance_consider_history = []
        self.state_deviation_history = []
        self.prefit_residuals = []
        self.postfit_residuals = []
        counter_events = 0

        # Initialize normal matrix and normal vector for least squares solution
        P0 = self.initial_covariance.matrix_without_units()
        I0 = self._safe_inv(P0)  # FULL info
        if self.has_consider:
            # estimated-only normal matrix starts from the estimated block prior
            Mxx = I0[np.ix_(self.idx_est, self.idx_est)]
            # coupling comes from the prior; keep as a fixed mapping term
            Mxc = I0[np.ix_(self.idx_est, self.idx_con)]
            # store the consider prior covariance (fixed, never updated)
            Pcc_bar_0 = P0[np.ix_(self.idx_con, self.idx_con)]
        else:
            Mxx = I0
        # normal vector of the prior, whose mean is the a-priori deviation
        dx_bar_0 = self._apriori_deviation(0)
        bx = Mxx @ (dx_bar_0[self.idx_est] if self.has_consider else dx_bar_0)

        # For sequence
        deviation_0_legs = []
        covariance_0_legs = []
        covariance_consider_0_legs = []
        last_STM_legs = []
        deviation_node_legs = []
        covariance_node_legs = []

        # Extract spacecraft times
        measurement_times, event_times, timeline_times = self._build_timeline()

        # Stochastic batches (FilterSettings.stochastic_batches): the normal
        # equations hold only the epoch state, the batches active at the
        # current epoch and the permanent states (see FilterOD, "Stochastic
        # batches in a batch filter"), none of the batches yet
        # [Mxc | bx] as one block of further columns, the info vector last
        def pack(Mxc, bx):
            bx = np.asarray(bx, dtype=float).reshape(-1, 1)
            return np.hstack((Mxc, bx)) if self.has_consider else bx

        def unpack(columns):
            if self.has_consider:
                return columns[:, :-1], columns[:, -1:]
            return None, columns

        self._stochastic_init(P0, dx_bar_0[self.idx_est] if self.has_consider else dx_bar_0)
        stoch = self._stochastic is not None
        if stoch:
            # Take out the batches not entered yet (none closed at the start)
            Mxx, columns = self._epoch_state_leg("normal", Mxx, pack(Mxc if self.has_consider else None, bx))
            Mxc, bx = unpack(columns)

        # Iterate through measurements
        if printOutput:
            Verbosity.heading("LSB: processing the measurements")
        for k in range(len(timeline_times)):
            current_time = timeline_times[k]
            idx_match = np.where(measurement_times == current_time)[0]
            has_measurement = len(idx_match) > 0
            self.update_flag = (
                has_measurement  # Only update if we have a measurement at this epoch
            )

            #### Events Handling ####
            if self.flag_sequence is True and counter_events < len(self.events_epochs):
                if current_time == self.events_epochs[counter_events]:
                    counter_events += 1
                    self.flag_node = True
                    self.update_flag = False
                    if printOutput:
                        self._print_event(current_time)
                    # Update size of the state vector (n)
                    self.n = self.legs_n[counter_events]

            # STM at this epoch, fetched once when the data or a leaving
            # batch need it
            stm_at_epoch = {}

            def epoch_stm():
                if "STM" not in stm_at_epoch:
                    stm_at_epoch["STM"] = (
                        self.trajectory.get_STM_sequence(
                            epoch=float(current_time), idx_leg=counter_events
                        )
                        if self.flag_sequence
                        else self.trajectory.get_STM(epoch=current_time, idx=k)
                    )
                return stm_at_epoch["STM"]

            # Batches entering/leaving at this epoch, before its data
            if stoch and not self.flag_node:
                Mxx, columns = self._epoch_state_step(
                    k,
                    current_time,
                    Mxx,
                    pack(Mxc, bx),
                    lambda: self._split_stm_phi_psi(epoch_stm())[0],
                )
                Mxc, bx = unpack(columns)

            #### Extract Measurement Data for Epoch t2 ####
            block = None
            if self.update_flag:
                block = self._epoch_measurement_block(current_time)
                sigmas = block["sigma"]
                partials = block["partials"][:, : self.n]
                residuals = block["residuals"]
                instruments = block["instruments"]
                measurement_types = block["measurement_types"]
                dataset_names = block["dataset_names"]
                t2_all = block["t2"]

            # If update flag
            if self.update_flag:
                # Extract STM
                STM_k = epoch_stm()

                # Split STM / H in estimated and considered
                Phi_k, Psi_k, Phi_c_k = self._split_stm_phi_psi(STM_k)
                Hx, Hc = self._split_partials_hx_hc(partials)

                # Measurement covariance matrix
                measurement_covariance = self._measurement_covariance(
                    sigmas, current_time, meas_corr
                )

                # Inverse of measurement covariance (W matrix)
                W = self._safe_inv(measurement_covariance)

                # Map partials back to the epoch (with stochastic batches, on
                # the states the normal equations hold)
                Ax = self._epoch_state_columns(Hx, Phi_k) if stoch else Hx @ Phi_k
                if self.has_consider:
                    Ac = Hx @ Psi_k + Hc @ Phi_c_k

                # Update normal matrix and normal vector
                Mxx += Ax.T @ W @ Ax
                if not self.covariance_analysis:
                    bx += Ax.T @ W @ residuals

                if self.has_consider:
                    # Keep coupling accumulation ONLY (needed for consider covariance inflation)
                    Mxc += Ax.T @ W @ Ac
                    # DO NOT build Mcc or bc from measurements in Tapley's consider

                # Print progress
                if printOutput:
                    epoch = current_time
                    progress = (
                        (epoch - measurement_times[0])
                        / (measurement_times[-1] - measurement_times[0])
                        * 100
                    )
                    norm_nv = np.linalg.norm(bx)
                    self._print_epoch(epoch, progress, {"‖normal vector‖": norm_nv})

            # If node augment deviation and covariance information
            if getattr(self, "flag_node", False):
                if stoch:
                    # The batches leaving at the node, at the end of the leg,
                    # then the normal equations of the leg's whole state
                    Mxx, columns = self._epoch_state_step(
                        k,
                        current_time,
                        Mxx,
                        pack(Mxc, bx),
                        lambda: self._split_stm_phi_psi(
                            self.trajectory.get_stored_STM(-1, idx_leg=counter_events - 1)
                        )[0],
                    )
                    Mxx, columns = self._epoch_state_full(Mxx, columns)
                    Mxc, bx = unpack(columns)

                # solve current leg at t0 (estimated-only, and keep Schur blocks if consider)
                prev_n = self.legs_n[counter_events - 1]

                if self.has_consider:
                    if self.covariance_analysis:
                        deviation_0_leg = np.zeros((self.n_est, 1))
                    else:
                        deviation_0_leg = np.linalg.solve(Mxx, bx)

                    # Pxx_leg = inv(Mxx) (prefer solve instead of inv in production)
                    Pxx_leg = self._safe_inv(Mxx)

                    # 2) inflate covariance with fixed consider prior
                    Sxc = -Pxx_leg @ Mxc
                    Pxc_leg = Sxc @ Pcc_bar_0
                    Pcc_leg = Pcc_bar_0
                    Pc_leg = Pxx_leg + Sxc @ Pcc_bar_0 @ Sxc.T

                    # Store covariances:
                    # - "no-consider" full block (x,c): x part = Pxx_leg (not
                    #   inflated) and Pcc, uncorrelated
                    P_leg_full = self._no_consider_covariance(
                        self.idx_est, self.idx_con, Pxx_leg, Pcc_leg
                    )

                    # - "consider-inflated" covariance block (x inflated)
                    P_cons_leg_full = self._joint_covariance(
                        self.idx_est, self.idx_con, Pc_leg, Pxc_leg, Pcc_leg
                    )

                    # Full-sized deviation, considered states at zero, so that it
                    # maps with the leg's STM like the last leg's one
                    deviation_0_leg_full = np.zeros((prev_n, 1))
                    deviation_0_leg_full[self.idx_est, :] = deviation_0_leg
                    deviation_0_legs.append(deviation_0_leg_full)
                    covariance_0_legs.append(P_leg_full)

                else:
                    if self.covariance_analysis:
                        deviation_0_leg = np.zeros((prev_n, 1))
                    else:
                        deviation_0_leg = np.linalg.solve(Mxx, bx)

                    Pxx_leg = self._safe_inv(Mxx)

                    deviation_0_legs.append(deviation_0_leg)
                    covariance_0_legs.append(Pxx_leg)
                covariance_consider_0_legs.append(
                    P_cons_leg_full if self.has_consider else None
                )

                # propagate to node with the last STM of prev leg
                STM_k_prev_leg = self.trajectory.get_stored_STM(-1, idx_leg=counter_events - 1)
                last_STM_legs.append(STM_k_prev_leg)

                dx_node_pre = STM_k_prev_leg @ deviation_0_legs[-1]
                # Covariance of the errors at the node: with consider states the
                # joint one, whose estimated block is the consider-inflated Pc.
                # P_leg_full drops the leg's correlation with them.
                P_node_pre = (
                    STM_k_prev_leg
                    @ (P_cons_leg_full if self.has_consider else covariance_0_legs[-1])
                    @ STM_k_prev_leg.T
                )

                # keep the node solution in the previous definition: mapping back
                # recovers from it the states dropped at this node
                deviation_node_legs.append(dx_node_pre)
                covariance_node_legs.append(P_node_pre)

                # map into next-leg definition
                dx_node = self._map_deviation_definition_node(
                    counter_events, dx_node_pre
                )
                P_node = self._map_covariance_definition_node(
                    counter_events, P_node_pre
                )

                # After mapping you can re-init consider partition safely
                self._init_consider_partition(idx_leg=counter_events)
                n_use = self.n_est if self.has_consider else self.n
                nc = self.n_con

                # re-initialize information-form quantities for next leg from the
                # joint node information, as the a priori at the start: its
                # estimated block is the information conditional on the
                # considered states
                I_node = self._safe_inv(P_node)
                Mxx = I_node[np.ix_(self.idx_est, self.idx_est)]
                Mxc = I_node[np.ix_(self.idx_est, self.idx_con)]
                Pcc_bar_0 = P_node[np.ix_(self.idx_con, self.idx_con)]
                bx = Mxx @ dx_node[self.idx_est]

                bx = np.atleast_2d(bx).reshape(-1, 1)

                if stoch:
                    # Back to the states the new leg's normal equations hold,
                    # with the shadow of the others from the node solution
                    columns = pack(Mxc, bx)
                    shadow_dx, shadow_var = self._epoch_state_shadow("normal", Mxx, columns)
                    # New leg's layout, then the batches due at the node epoch
                    self._stochastic_leg(counter_events, shadow_dx, shadow_var)
                    enter, drop = self._stochastic_step(current_time)
                    self._stochastic_commit(
                        k, enter, drop, shadow_dx[drop], shadow_var[drop]
                    )
                    # Restart the epoch state from the new leg's whole array
                    Mxx, columns = self._epoch_state_leg("normal", Mxx, columns)
                    Mxc, bx = unpack(columns)

                # Reset flags after node
                self.flag_node = False
                self.update_flag = True

        # Forward solution at each sequence node, in the previous leg's
        # definition: SolutionOD maps final estimates back through it
        self._node_deviations = deviation_node_legs
        self._node_covariances = covariance_node_legs

        # The normal equations of the last leg's whole state
        if stoch:
            Mxx, columns = self._epoch_state_full(Mxx, pack(Mxc, bx))
            Mxc, bx = unpack(columns)

        # Solve for final state deviation and covariance
        if self.covariance_analysis:
            dx_hat = np.zeros((self.n_est if self.has_consider else self.n, 1))
        else:
            dx_hat = np.linalg.solve(Mxx, bx)

        if self.has_consider:
            Pxx_hat = self._safe_inv(Mxx)

            # consider inflation with fixed prior
            Sxc = -Pxx_hat @ Mxc
            Pc = Pxx_hat + Sxc @ Pcc_bar_0 @ Sxc.T
            Pxc = Sxc @ Pcc_bar_0
            Pcc = Pcc_bar_0

            full_dev = np.zeros((self.n, 1))
            full_dev[self.idx_est, :] = dx_hat

            # no-consider: Pxx and Pcc, uncorrelated
            P_full = self._no_consider_covariance(
                self.idx_est, self.idx_con, Pxx_hat, Pcc
            )
            P_cons_full = self._joint_covariance(self.idx_est, self.idx_con, Pc, Pxc, Pcc)

            deviation_0_legs.append(full_dev)
            covariance_0_legs.append(P_full)
        else:
            Pxx_hat = self._safe_inv(Mxx)

            deviation_0_legs.append(dx_hat)
            covariance_0_legs.append(Pxx_hat)
        covariance_consider_0_legs.append(P_cons_full if self.has_consider else None)

        # Optionally map back final leg information to previous legs
        if self.flag_sequence and map_back_sequence:
            deviation_0_legs_mapped = deviation_0_legs.copy()
            covariance_0_legs_mapped = covariance_0_legs.copy()
            covariance_consider_0_legs_mapped = covariance_consider_0_legs.copy()
            last_leg_deviation = deviation_0_legs[-1]
            # Map the covariance of the errors, joint when the last leg considers
            # states, like the forward node covariances it is conditioned on
            last_leg_covariance = (
                covariance_0_legs[-1]
                if covariance_consider_0_legs[-1] is None
                else covariance_consider_0_legs[-1]
            )
            for idx in range(counter_events, 0, -1):
                # Map deviation and covariance across the node
                (
                    prev_leg_deviation_tnode,
                    prev_leg_covariance_tnode,
                ) = self._map_back_across_node(
                    idx,
                    last_leg_deviation,
                    last_leg_covariance,
                    deviation_node_legs[idx - 1],
                    covariance_node_legs[idx - 1],
                )

                # ... and from t_node to t_0 of leg idx-1
                (
                    prev_leg_deviation_t0,
                    prev_leg_covariance_t0,
                ) = self._map_node_to_leg_epoch(
                    last_STM_legs[idx - 1],
                    prev_leg_deviation_tnode,
                    prev_leg_covariance_tnode,
                    label=f"Leg {idx - 1} covariance",
                )
                deviation_0_legs_mapped[idx - 1] = prev_leg_deviation_t0
                # stored as the leg's own pair, whichever legs consider states
                (
                    covariance_0_legs_mapped[idx - 1],
                    covariance_consider_0_legs_mapped[idx - 1],
                ) = self._split_consider_covariance(idx - 1, prev_leg_covariance_t0)

                # Update last leg deviation and covariance
                last_leg_deviation = prev_leg_deviation_t0
                last_leg_covariance = prev_leg_covariance_t0

        # Per leg, the full covariance its history rows are mapped from, which
        # the rows do not hold with stochastic batches (SolutionOD)
        mapped = self.flag_sequence and map_back_sequence
        self.covariance_epoch = list(covariance_0_legs_mapped if mapped else covariance_0_legs)
        self.covariance_consider_epoch = list(
            covariance_consider_0_legs_mapped if mapped else covariance_consider_0_legs
        )

        # Map the final leg state deviation and covariance to all times
        counter_events = 0
        if self.flag_sequence:
            self.n = self.legs_n[0]
        if printOutput:
            Verbosity.heading("LSB: mapping the state and covariance")
        # Per-leg batch windows for _epoch_state_held
        held_cache = {}
        for k in range(len(timeline_times)):
            current_time = timeline_times[k]
            idx_match = np.where(measurement_times == current_time)[0]
            has_measurement = len(idx_match) > 0
            self.update_flag = (
                has_measurement  # Only update if we have a measurement at this epoch
            )

            #### Events Handling ####
            if self.flag_sequence is True and counter_events < len(self.events_epochs):
                if current_time == self.events_epochs[counter_events]:
                    counter_events += 1
                    self.flag_node = True
                    if printOutput:
                        self._print_event(current_time)
                    self.n = self.legs_n[counter_events]

            #### Extract Measurement Data for Epoch t2 ####
            block = None
            if self.update_flag:
                block = self._epoch_measurement_block(current_time)
                sigmas = block["sigma"]
                partials = block["partials"][:, : self.n]
                residuals = block["residuals"]
                instruments = block["instruments"]
                measurement_types = block["measurement_types"]
                dataset_names = block["dataset_names"]
                t2_all = block["t2"]

            # Extract STM
            if self.flag_sequence is True:
                STM_k = self.trajectory.get_STM_sequence(
                    epoch=float(current_time),
                    idx_leg=counter_events,
                )
            else:
                STM_k = self.trajectory.get_STM(epoch=current_time, idx=k)

            # Map state deviation and covariance
            if self.flag_sequence and map_back_sequence:
                deviation_source = deviation_0_legs_mapped
                covariance_source = covariance_0_legs_mapped
                covariance_consider_source = covariance_consider_0_legs_mapped
            else:
                deviation_source = deviation_0_legs
                covariance_source = covariance_0_legs
                covariance_consider_source = covariance_consider_0_legs
            dx = STM_k @ deviation_source[counter_events]
            # per leg: self.has_consider is the last leg's
            P_cons = covariance_consider_source[counter_events]
            if P_cons is None:
                P = STM_k @ covariance_source[counter_events] @ STM_k.T
            else:
                # Map the joint covariance and condition it at this epoch: the
                # STM couples estimated and considered states, so the mapped
                # conditional block would no longer be conditional
                P, P_cons = self._split_consider_covariance(
                    counter_events, STM_k @ P_cons @ STM_k.T
                )

            if stoch:
                # Keep the states the normal equations held at this epoch,
                # the others at their variance (covariance_at lays them out)
                states = self._epoch_state_held(counter_events, float(current_time), held_cache)
                # Full mapped covariance here: variances of the others as fill
                fill = np.diag(P).copy()
                fill[states] = np.nan
                P = P[np.ix_(states, states)]
                if P_cons is not None:
                    P_cons = P_cons[np.ix_(states, states)]
                self.covariance_states.append(states)
                self.covariance_fill.append(fill)

            # Store results
            self.state_deviation_history.append(dx)
            self.covariance_history.append(P)
            self.covariance_consider_history.append(P_cons)

            # Compute/store residuals only when meaningful
            if self.update_flag and not self.covariance_analysis:
                postfit = residuals - partials @ dx
                self.prefit_residuals.append(
                    [
                        residuals,
                        sigmas,
                        instruments,
                        measurement_types,
                        dataset_names,
                        t2_all,
                    ]
                )
                self.postfit_residuals.append(
                    [
                        postfit,
                        sigmas,
                        instruments,
                        measurement_types,
                        dataset_names,
                        t2_all,
                    ]
                )

            # Print progress
            if printOutput:
                epoch = current_time
                progress = (
                    (epoch - measurement_times[0])
                    / (measurement_times[-1] - measurement_times[0])
                    * 100
                )
                trace_P = np.trace(P if P_cons is None else P_cons)

                if self.update_flag and not self.covariance_analysis:
                    norm_prefit = np.linalg.norm(residuals)
                    norm_postfit = np.linalg.norm(postfit)
                    mean_sigma = float(np.mean(sigmas))

                    self._print_epoch(epoch, progress, {
                        "‖prefit‖": norm_prefit,
                        "‖postfit‖": norm_postfit,
                        "tr(P)": trace_P,
                        "⟨σ⟩": mean_sigma,
                    })
                else:
                    self._print_epoch(epoch, progress, {"tr(P)": trace_P})

        # Post-process residuals
        if not self.covariance_analysis:
            self.prefit_residuals = self._unwrap_residuals(
                self.prefit_residuals,
                self.measurement_data.dataset_names,
                epoch_attr="prefit_epochs",
            )
            self.postfit_residuals = self._unwrap_residuals(
                self.postfit_residuals,
                self.measurement_data.dataset_names,
                epoch_attr="postfit_epochs",
            )

        # Return SolutionOD object
        return SolutionOD(self)
