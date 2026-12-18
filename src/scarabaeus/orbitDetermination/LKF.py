# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    FilterOD,
    SolutionOD,
    Propagator,
    FilterSettings,
    MissionSequence,
    MeasurementSpec,
    ProcessNoise,
)
from scarabaeus.utils.Verbosity import Verbosity
from typing import List, Dict, Optional, Tuple
import scarabaeus.utils.NumpyWrapper as np


#######################################################################
class LKF(FilterOD):
    """Linearized Kalman Filter (LKF) for spacecraft orbit determination.

    The LKF is a sequential estimator that operates on a **fixed reference
    trajectory** computed once before filtering begins.  At each measurement
    epoch :math:`t_k` the filter estimates the *deviation* from that reference,
    :math:`\\hat{x}_k`, rather than the full state.  This is the key distinction
    from the Extended Kalman Filter (EKF): the EKF re-linearizes around the
    updated state after every measurement, effectively re-propagating a new
    reference at each step.

    **Why the LKF is preferred over the EKF in astrodynamics**

    For deep-space and interplanetary missions, tracking passes are typically
    short and separated by long coast arcs of hours to days.  In this sparse-
    measurement regime the EKF is prone to divergence: the re-linearization
    point drifts with each update, and the STM computed from the updated state
    can become inconsistent with the actual nonlinear dynamics over the long
    coast arcs, destabilizing the covariance propagation.  The LKF avoids
    this by keeping a single, dynamically consistent reference trajectory
    throughout the entire pass.  Iterated re-runs of the filter (outer
    iterations) progressively reduce the linearization error without
    sacrificing numerical stability.

    **Algorithm**

    Let :math:`\\hat{x}_k` be the estimated state deviation at epoch :math:`t_k`
    and :math:`\\hat{P}_k` be the associated covariance.

    *Time update* — propagate from :math:`t_{k-1}` to :math:`t_k` using the
    one-step STM :math:`\\Phi_{k,k-1} = \\Phi_k \\Phi_{k-1}^{-1}`:

    .. math::

        \\bar{x}_k = \\Phi_{k,k-1}\\,\\hat{x}_{k-1}

        \\bar{P}_k = \\Phi_{k,k-1}\\,\\hat{P}_{k-1}\\,\\Phi_{k,k-1}^T + Q_k

    where :math:`Q_k` is the discrete process noise covariance (zero when no
    SNC/DMC model is active).

    *Measurement update* — given the prefit residual
    :math:`y_k = z_k - h(\\bar{x}^*_k)`, the measurement Jacobian
    :math:`H_k`, and the measurement noise covariance :math:`R_k`:

    .. math::

        K_k = \\bar{P}_k H_k^T \\bigl(H_k \\bar{P}_k H_k^T + R_k\\bigr)^{-1}

        \\hat{x}_k = \\bar{x}_k + K_k\\,(y_k - H_k\\,\\bar{x}_k)

        \\hat{P}_k = (I - K_k H_k)\\,\\bar{P}_k\\,(I - K_k H_k)^T + K_k R_k K_k^T

    The last line uses the Joseph-stabilized form, which keeps the covariance
    positive definite under rounding better than :math:`(I - K_k H_k)\\bar{P}_k`.
    The result is symmetrized after each update: rounding leaves the product
    slightly asymmetric, and the next gain amplifies the asymmetry when the
    data are much more precise than :math:`\\bar{P}_k` (Doppler).

    **Consider parameters**

    When consider parameters :math:`c` are present, the filter runs a consider
    analysis, the same estimator as :class:`~scarabaeus.SRIF`,
    :class:`~scarabaeus.SRIFB` and :class:`~scarabaeus.LSB` ([1]_, Ch. 6). The
    estimate is conditioned on :math:`c = \\bar{c}`, so the gain uses
    :math:`\\bar{P}_{xx}`, the covariance with the considered states known:

    .. math::

        S_k = H_{x,k}\\,\\bar{P}_{xx,k}\\,H_{x,k}^T + R_k, \\quad
        K_k = \\bar{P}_{xx,k}\\,H_{x,k}^T S_k^{-1}

        \\hat{P}_{xx,k} = (I - K_k H_{x,k})\\,\\bar{P}_{xx,k}\\,
                          (I - K_k H_{x,k})^T + K_k R_k K_k^T

    The sensitivity :math:`S_x` carries the error in :math:`c` into the
    estimate:

    .. math::

        \\bar{S}_{x,k} = (\\Phi_{x}\\,\\hat{S}_{x,k-1} + \\Psi)\\,\\Phi_{c}^{-1},
        \\quad
        \\hat{S}_{x,k} = (I - K_k H_{x,k})\\,\\bar{S}_{x,k} - K_k H_{c,k}

    and the consider covariance is

    .. math::

        \\hat{P}_{c,k} = \\hat{P}_{xx,k} + \\hat{S}_{x,k}\\,P_{cc}\\,\\hat{S}_{x,k}^T,
        \\quad
        \\hat{P}_{xc,k} = \\hat{S}_{x,k}\\,P_{cc}

    At the first epoch and at sequence nodes,
    :math:`S_x = P_{xc} P_{cc}^{-1}` and :math:`P_{xx} = P_c - S_x P_{xc}^T`,
    so an a-priori correlation between :math:`x` and :math:`c` is kept.
    Process noise enters :math:`P_{xx}` only. The state deviation
    :math:`\\hat{x}_k` is **not** updated for consider parameters.

    **Smoother (Rauch–Tung–Striebel)**

    After the forward pass the LKF supports an optional
    Rauch–Tung–Striebel (RTS) backward smoother.  Starting from the last
    epoch :math:`K` and working backwards to :math:`k = 1`:

    .. math::

        G_k = \\hat{P}_k\\,\\Phi_{k+1,k}^T\\,\\bar{P}_{k+1}^{-1}

        \\hat{x}_k^s = \\hat{x}_k + G_k\\,(\\hat{x}_{k+1}^s - \\bar{x}_{k+1})

        \\hat{P}_k^s = \\hat{P}_k
                    + G_k\\,(\\hat{P}_{k+1}^s - \\bar{P}_{k+1})\\,G_k^T

    where :math:`G_k` is the smoother gain, and the superscript :math:`s`
    denotes smoothed quantities.  The smoother uses all measurements — past
    **and** future — to refine the estimate at each epoch, reducing uncertainty
    particularly over coast arcs between tracking passes.

    With consider parameters the recursion runs on :math:`P_{xx}` and the
    sensitivity is smoothed alongside,
    :math:`S_k^s = \\hat{S}_{x,k} + G_k (S_{k+1}^s - \\bar{S}_{x,k+1})\\,\\Phi_{c}`,
    so the smoothed consider covariance is
    :math:`P_{xx,k}^s + S_k^s P_{cc} S_k^{sT}`. On a sequence the smoothed
    solution crosses each node backward in the joint covariance of the
    estimated and considered states, recovering the states the next leg
    dropped (see :meth:`_smoother`).

    Parameters
    ----------
    propagator : Propagator or MissionSequence
        Propagator defining the reference trajectory and STMs.  A
        :class:`~scarabaeus.MissionSequence` can be used for multi-leg trajectories with
        maneuver events.
    measurements : MeasurementSpec
        Measurement specification object.
    settings : FilterSettings
        Filter configuration including initial covariance and optional process
        noise model.
    traj_name : str, optional
        Name for the trajectory BSP file.  Auto-generated if ``None``.
    traj_dir : str, optional
        Directory for the trajectory BSP file.
    overwrite_traj : bool, optional
        If ``True``, overwrite any existing trajectory file.
    verbose : int, bool or None, optional
        Verbosity of the construction, as in :class:`~scarabaeus.Verbosity`:
        0 prints nothing, 1 one line, 2 the banners and progress bars of the
        propagation and of every dataset. Defaults to ``None``, the library
        default.

    See Also
    --------
    scarabaeus.SRIF : Square-root information form of the same algorithm,
        with superior numerical conditioning for ill-posed problems.
    scarabaeus.FilterOD : Base class providing trajectory and measurement handling.
    scarabaeus.SolutionOD : Container for the estimated state history and covariance.

    Notes
    -----
    For dense tracking or when superior numerical conditioning is required,
    prefer :class:`~scarabaeus.SRIF`, which delivers the same solution with
    roughly double the effective floating-point precision.  When the data are
    much more precise than the a-priori (:math:`H\\bar{P}H^T/R \\gtrsim 10^8`,
    typical for Doppler), the covariance form can use up most of the float64
    digits, and the LKF covariances may then differ from the SRIF ones by a
    few percent.  When process noise
    is not needed, the batch estimators :class:`~scarabaeus.LSB` and
    :class:`~scarabaeus.SRIFB` are simpler alternatives.

    References
    ----------
    .. [1] Tapley, B. D., Schutz, B. E., & Born, G. H. (2004). *Statistical Orbit
       Determination*. Elsevier Academic Press. ISBN 978-0-12-683630-1.
    """

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    # The shared history/residual properties (covariance_history,
    # covariance_consider_history, state_deviation_history, prefit_residuals,
    # postfit_residuals) are defined on FilterOD. Only LKF-specific ones below.

    @property
    def kalman_gains(self) -> list:
        """Kalman gain :math:`K_k` at each measurement update.
        Populated when ``settings.output.save_kalman_gains`` is ``True``."""
        return self._kalman_gains

    @kalman_gains.setter
    def kalman_gains(self, value):
        self._kalman_gains = value

    @property
    def innovation_covariances(self) -> list:
        """Innovation covariance :math:`S_k = H_k \\bar{P}_k H_k^T + R_k` at each
        measurement update. With consider parameters it also holds their
        contribution :math:`H_y P_{cc} H_y^T`, :math:`H_y = H_x S_x + H_c`.
        Populated when ``settings.output.save_innovation_covariances``
        or ``settings.output.save_nis_statistics`` is ``True``."""
        return self._innovation_covariances

    @innovation_covariances.setter
    def innovation_covariances(self, value):
        self._innovation_covariances = value

    @property
    def innovations(self) -> list:
        """Pre-update innovation :math:`\\nu_k = y_k - H_k \\bar{x}_k` at each
        measurement update, paired with :attr:`innovation_covariances`. Populated
        when ``settings.output.save_nis_statistics`` is ``True`` (not in covariance
        analysis)."""
        return self._innovations

    @innovations.setter
    def innovations(self, value):
        self._innovations = value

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
        # Initialize base FilterOD class
        super().__init__(
            propagator,
            measurements,
            settings,
            traj_name,
            traj_dir,
            overwrite_traj,
            verbose=verbose,
        )

        # LKF-specific output containers (shared ones live on FilterOD).
        self._kalman_gains = []
        self._innovation_covariances = []
        self._innovations = []

        ## Print
        if Verbosity.resolve(verbose) >= Verbosity.SUMMARY:
            print(self._setup_summary())

    # -----------------------------------
    #             Methods
    # -----------------------------------

    def _compute(
        self,
        meas_corr: list = None,
        printOutput: bool = True,
        underweighting_factor: float = 1.0,
    ) -> SolutionOD:
        """
        Execute one forward pass of the Linearized Kalman Filter.

        Iterates over all measurement epochs (and any intervening event epochs
        for sequence trajectories), alternating between a **time update** and a
        **measurement update** at each step.

        Parameters
        ----------
        meas_corr : list, optional
            Correlation factor list forwarded to :class:`~scarabaeus.CovarianceMatrix` for
            off-diagonal measurement noise terms.  Defaults to None.
        printOutput : bool, optional
            Print per-epoch progress (norms of prefit/postfit residuals,
            covariance trace, innovation RMS).  Defaults to True.
        underweighting_factor : float, optional
            Multiplicative scale applied to the measurement covariance ``R_k``.
            Values greater than 1 de-weight measurements (useful for filter
            initialisation or robustness tuning).  Defaults to 1.0.

        Returns
        -------
        SolutionOD
            Solution object containing state deviation history, covariance
            history, prefit and postfit residuals, and optional debug quantities
            as configured by :class:`~scarabaeus.OutputSettings`.

        Notes
        -----
        The time update predicts the covariance as

        .. math::

            \\bar{P}_k = \\Phi_{k,k-1}\\, \\hat{P}_{k-1}\\, \\Phi_{k,k-1}^T + Q_k

        where :math:`\\Phi_{k,k-1} = \\Phi_k \\Phi_{k-1}^{-1}` is the one-step
        STM and :math:`Q_k` is the discrete process noise (SNC or DMC, if active).

        The measurement update forms the innovation covariance and the Kalman
        gain,

        .. math::

            S_k = H_x \\bar{P}_k H_x^T + R_k, \\quad
            K_k = \\bar{P}_k H_x^T S_k^{-1}

        State correction:

        .. math::

            \\hat{x}_k = \\bar{x}_k + K_k (y_k - H_x \\bar{x}_k)

        Covariance correction (Joseph stabilised form, then symmetrized):

        .. math::

            \\hat{P}_k = (I - K_k H_x)\\, \\bar{P}_k\\, (I - K_k H_x)^T
                       + K_k R_k K_k^T

        When **consider parameters** are active, the same
        gain uses ``Pxx``, the covariance with the considered states known,
        and the sensitivity ``Sx`` carries their error:
        ``Pc = Pxx + Sx Pcc Sx^T`` (consider analysis, as in the SRIF).

        With **stochastic batches** (:attr:`FilterSettings.stochastic_batches`)
        the state holds only the batches of a batched acceleration active
        over each step: a batch enters, uncorrelated, at its a priori before
        the step reaching into its window, and leaves after the prediction of
        the step reaching its end. The per-epoch histories hold the states
        carried (``covariance_states``).
        """

        # Initialize state length if sequence
        if self.flag_sequence is True:
            self.n = self.legs_n[0]

        # Initialize covariance and deviation
        P0 = self.initial_covariance.matrix_without_units()
        dx_bar_0 = self._apriori_deviation(0)
        if self.flag_MTM:
            MTM = self.trajectory.get_stored_STM(0)
            P0 = MTM @ P0 @ MTM.T
            dx_bar_0 = MTM @ dx_bar_0
            self.flag_MTM = False

        # Extract blocks if consider parameters are used
        if self.has_consider:
            Pxx_hat_k1 = P0[np.ix_(self.idx_est, self.idx_est)]
            Pcc_bar_k1 = P0[np.ix_(self.idx_con, self.idx_con)]
        else:
            Pxx_hat_k1 = P0

        dx_hat_k1 = dx_bar_0[self.idx_est] if self.has_consider else dx_bar_0
        STM_k1 = np.eye(self.n)
        t_k1 = None

        # Extract spacecraft times
        measurement_times, event_times, timeline_times = self._build_timeline()

        # Initialize Schmidt matrix Sx from the a-priori covariance, as at the
        # sequence nodes: Pc is the estimated block and Pxx = Pc - Sx Pxc^T the
        # part of it the considered states do not explain. The first
        # measurement is processed by the loop below, like every other one.
        if self.has_consider:
            Pxc_0 = P0[np.ix_(self.idx_est, self.idx_con)]
            Sx_hat_k1 = Pxc_0 @ self._safe_inv(Pcc_bar_k1)
            Pxx_hat_k1 = Pxx_hat_k1 - Sx_hat_k1 @ Pxc_0.T

        # Stochastic batches (FilterSettings.stochastic_batches): the filter
        # state holds only the batches active at the current epoch, and none
        # yet before the first step
        self._stochastic_init(P0, dx_hat_k1)
        stoch = self._stochastic is not None
        if stoch:
            # Restrict the a priori to the states carried from the start
            live = self._stochastic_live()
            Pxx_hat_k1 = Pxx_hat_k1[np.ix_(live, live)]
            dx_hat_k1 = dx_hat_k1[live]
            if self.has_consider:
                Sx_hat_k1 = Sx_hat_k1[live]
            # The a priori record the smoother's last step goes back into
            self._smoother_initial = dict(
                leg=0,
                live=live,
                Pxx_hat=Pxx_hat_k1,
                Sx_hat=Sx_hat_k1 if self.has_consider else None,
                Pcc=Pcc_bar_k1 if self.has_consider else None,
                dx_hat=dx_hat_k1 if self.covariance_analysis is False else None,
            )

        # Initialize storage arrays (these will be extracted by SolutionOD)
        self.covariance_history = []
        self.covariance_consider_history = []
        self.state_deviation_history = []
        self.prefit_residuals = []
        self.postfit_residuals = []
        # Forward solution at each sequence node, in the previous leg's definition
        self._node_deviations = []
        self._node_covariances = []
        # One record per timeline step for the backward smoother, and its
        # output of the previous pass, which this pass makes stale
        self._smoother_steps = []
        self.smoothed_state_deviation = []
        self.smoothed_covariance = []
        self.smoothed_covariance_consider = []

        # Debug storage, one entry per measurement update. Reset on every pass
        # so the histories of earlier iterations do not pile up.
        output = getattr(self.settings, "output", None)
        save_gains = bool(output is not None and output.save_kalman_gains)
        save_nis = bool(output is not None and output.save_nis_statistics)
        save_Sy = save_nis or bool(
            output is not None and output.save_innovation_covariances
        )
        self.kalman_gains = []
        self.innovation_covariances = []
        self.innovations = []
        counter_events = 0
        self.update_flag = True

        # Filter loop along measurement epochs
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

            #### Covariance Computations ####
            # STM step from the previous timeline epoch (at an event epoch, to
            # the end of the previous leg); STM_k is the new leg's burn there
            STM_kk1, STM_k = self._time_step(k, current_time, t_k1, counter_events, STM_k1)

            # Split STM / H in estimated and considered
            Phi_k, Psi_k, Phi_c_k = self._split_stm_phi_psi(STM_kk1)
            if self.update_flag and not self.flag_node:
                Hx, Hc = self._split_partials_hx_hc(partials)

            if stoch:
                # The batches reaching into the step enter at their a priori
                # (the shadow), uncorrelated with the filter state, before it
                st = self._stochastic
                enter, drop = self._stochastic_step(current_time)
                live = self._stochastic_live()
                # Union = carried + entering; p_* their positions in it
                union = np.union1d(live, enter)
                p_live = np.searchsorted(union, live)
                p_enter = np.searchsorted(union, enter)
                prior_dx = st["shadow_dx"][union].copy()
                prior_var = st["shadow_var"][union].copy()
                # Grow the solution to the union (entering at the shadow)
                Pxx_hat_k1 = self._stochastic_expand(
                    Pxx_hat_k1, p_live, union.size, "cov", prior_var
                )
                if self.covariance_analysis is False:
                    dx_hat_k1 = self._stochastic_expand(
                        dx_hat_k1, p_live, union.size, "vec", prior_dx
                    )
                if self.has_consider:
                    Sx_hat_k1 = self._stochastic_expand(Sx_hat_k1, p_live, union.size, "sens")
                # The step on the union (raises if it touches anything else)
                Phi_k = self._transition_on(Phi_k, union)
                Psi_k = Psi_k[union]

            # COVARIANCE PREDICTION
            # Time propagation using STM_kk1 only (STM_kk1 already handles node bridging in your logic)
            Pxx_bar_k = Phi_k @ Pxx_hat_k1 @ Phi_k.T
            if self.has_consider:
                # Schmidt matrix time update for dynamic consider
                # Sx_bar maps current consider deviation (at k) to x deviation
                Sx_bar_k = (Phi_k @ Sx_hat_k1 + Psi_k) @ self._safe_inv(Phi_c_k)
                Pcc_bar_k = Phi_c_k @ Pcc_bar_k1 @ Phi_c_k.T

            # Add process noise only to x
            if self.SNC_flag or self.DMC_flag:
                # The noise of the interval ending at t_k, which lies on the
                # leg the filter is leaving at an event epoch: it is added
                # before the node mapping below, sized for the estimated
                # states of that leg. The noise is not explained by the
                # considered states: Sx is unchanged.
                Q = ProcessNoise.combined_covariance_at(
                    self._process_noise_models(), k, self.idx_est.size
                )
                # Q is over the leg's estimated states: its union block
                Pxx_bar_k += Q[np.ix_(union, union)] if stoch else Q
            # Prediction the smoother's gain divides by: at an event epoch the
            # one before the node mapping, in the partition of Phi_k (on the
            # union, before the drop, with stochastic batches)
            Pxx_bar_pre = Pxx_bar_k.copy()
            Sx_bar_pre = Sx_bar_k.copy() if self.has_consider else None

            if stoch:
                # The batches whose window the step reached the end of leave
                # the filter state; their forward solution there is kept for
                # the smoother
                p_drop = np.searchsorted(union, drop)
                keep = np.setdiff1d(np.arange(union.size), p_drop)
                # Predicted deviation on the union, before the drop
                dx_bar_u = None
                if self.covariance_analysis is False:
                    dx_bar_u = Phi_k @ dx_hat_k1
                # Predicted mean and variance of the leaving = their shadow
                self._stochastic_commit(
                    k,
                    enter,
                    drop,
                    None if dx_bar_u is None else dx_bar_u[p_drop],
                    np.diag(Pxx_bar_k)[p_drop],
                )
                # Marginal of the kept: just the sub-block in covariance form
                Pxx_bar_k = Pxx_bar_k[np.ix_(keep, keep)]
                if self.has_consider:
                    Sx_bar_k = Sx_bar_k[keep]
                if dx_bar_u is not None:
                    dx_bar_kept = dx_bar_u[keep]
                # What the smoother needs to undo this step
                stoch_record = dict(
                    union=union,
                    p_enter=p_enter,
                    p_drop=p_drop,
                    enter_keys=[st["ident_est"][i] for i in enter],
                    drop_keys=[st["ident_est"][i] for i in drop],
                    prior_dx=prior_dx,
                    prior_var=prior_var,
                )
                if self.flag_node:
                    # Across the node in the previous leg's full estimated
                    # state: the states the filter does not carry at their
                    # shadow, uncorrelated, which the node mapping keeps apart
                    live = self._stochastic_live()
                    n_prev = self.idx_est.size
                    Pxx_bar_k = self._stochastic_expand(
                        Pxx_bar_k, live, n_prev, "cov", st["shadow_var"]
                    )
                    if self.has_consider:
                        Sx_bar_k = self._stochastic_expand(Sx_bar_k, live, n_prev, "sens")
                    if self.covariance_analysis is False:
                        dx_bar_kept = self._stochastic_expand(
                            dx_bar_kept, live, n_prev, "vec", st["shadow_dx"]
                        )

            if self.flag_node:
                # Forward solution at the node in the previous leg's definition,
                # taken before the partition is re-initialized for the new leg.
                # Mapping the final estimate back through the nodes recovers from
                # it the states dropped here. Covariance analysis carries no
                # deviation (dx_hat_k1 stays in the first leg's definition).
                if self.covariance_analysis is False:
                    dx_node_prev = dx_bar_kept if stoch else Phi_k @ dx_hat_k1
                    self._node_deviations.append(
                        self._full_leg_deviation(counter_events - 1, dx_node_prev)
                    )
                # Covariance of the errors at the node in the previous leg's
                # definition (blocks placed by index). With consider
                # states it is the joint one, whose estimated block is the
                # consider-inflated Pc: Pxx leaves out the considered states'
                # contribution, and the matrix it forms with Pxc and Pcc need
                # not be positive definite.
                if self.has_consider:
                    Pxc_bar_k = Sx_bar_k @ Pcc_bar_k
                    Pc_bar_k = Pxx_bar_k + Sx_bar_k @ Pxc_bar_k.T
                    P_node = self._joint_covariance(
                        self.idx_est, self.idx_con, Pc_bar_k, Pxc_bar_k, Pcc_bar_k
                    )
                else:
                    P_node = Pxx_bar_k
                self._node_covariances.append(P_node)
                P_full = self._map_covariance_definition_node(counter_events, P_node)

                # After mapping you can re-init consider partition safely
                self._init_consider_partition(idx_leg=counter_events)
                if self.update_flag:
                    Hx, Hc = self._split_partials_hx_hc(partials)

                # Apply impulse in covariance from burn
                P_full = STM_k @ P_full @ STM_k.T

                # Back into Schmidt objects in the new definition: Pc is the
                # estimated block and Pxx = Pc - Sx Pxc^T the part of it the
                # considered states do not explain. Considered states augmented
                # here enter uncorrelated, so their Sx is zero.
                Pc_bar_k = P_full[np.ix_(self.idx_est, self.idx_est)]
                Pxx_bar_k = Pc_bar_k
                if self.has_consider:
                    Pcc_bar_k = P_full[np.ix_(self.idx_con, self.idx_con)]
                    Pxc_bar_k = P_full[np.ix_(self.idx_est, self.idx_con)]
                    Sx_bar_k = Pxc_bar_k @ self._safe_inv(Pcc_bar_k)
                    Pxx_bar_k = Pc_bar_k - Sx_bar_k @ Pxc_bar_k.T

                if stoch:
                    # Back to the states the filter carries on the new leg;
                    # the deviation crosses the node and the burn here
                    dx_new = np.zeros((self.idx_est.size, 1))
                    if self.covariance_analysis is False:
                        dx_new = self._map_deviation_at_node(counter_events, dx_node_prev)
                        Phi_node, _, _ = self._split_stm_phi_psi(STM_k)
                        dx_new = Phi_node @ dx_new
                    # New leg's layout; the mapped solution is its shadow
                    self._stochastic_leg(counter_events, dx_new, np.diag(Pxx_bar_k).copy())
                    live = self._stochastic_live()
                    Pxx_bar_k = Pxx_bar_k[np.ix_(live, live)]
                    if self.has_consider:
                        Sx_bar_k = Sx_bar_k[live]
                    dx_bar_kept = dx_new[live]
                    # The new leg's shadow, for the smoother's node step
                    stoch_record.update(
                        shadow_dx=self._stochastic["shadow_dx"].copy(),
                        shadow_var=self._stochastic["shadow_var"].copy(),
                    )

            # Partials on the carried states only
            if stoch and self.update_flag:
                Hx = self._stochastic_partials(Hx)

            if self.update_flag:
                # Measurement covariance and partials
                measurement_covariance = self._measurement_covariance(
                    sigmas, current_time, meas_corr, underweighting_factor
                )

                # Kalman gain. With consider parameters it is the gain of the
                # estimate conditioned on c = c_bar (Pxx, not Pc), as in the
                # SRIF, SRIFB and LSB.
                Sy = Hx @ Pxx_bar_k @ Hx.T + measurement_covariance
                K = Pxx_bar_k @ Hx.T @ self._safe_inv(Sy)
                M = np.eye(Hx.shape[1]) - K @ Hx

                if save_Sy:
                    if self.has_consider:
                        # Covariance of the innovation, which the error in c
                        # also enters: Hy = Hx Sx + Hc
                        Hy = Hx @ Sx_bar_k + Hc
                        self.innovation_covariances.append(Sy + Hy @ Pcc_bar_k @ Hy.T)
                    else:
                        self.innovation_covariances.append(Sy)

            # COVARIANCE CORRECTION
            if self.update_flag:
                # Pxx Joseph
                Pxx_hat_k = M @ Pxx_bar_k @ M.T + K @ measurement_covariance @ K.T
                # Rounding leaves the product slightly asymmetric, and the next
                # gain, Pxx Hx^T, amplifies the asymmetry when the data are
                # much more precise than Pxx (Doppler)
                Pxx_hat_k = 0.5 * (Pxx_hat_k + Pxx_hat_k.T)
                if self.has_consider:
                    # Schmidt update for Sx
                    Sx_hat_k = M @ Sx_bar_k - K @ Hc
            else:
                Pxx_hat_k = Pxx_bar_k
                if self.has_consider:
                    Sx_hat_k = Sx_bar_k

            #### State Computations ####
            if self.covariance_analysis is False:
                # STATE PREDICTION
                if stoch:
                    # Formed with the covariance above (and across the node)
                    dx_bar_k = dx_bar_kept
                elif self.flag_node:
                    # Cross the node in the FULL leg definition, then come back
                    # to the estimated partition. Slicing `dx_full[:n_est]`
                    # instead silently drops the augmented components whenever
                    # a leg carries consider parameters. The prediction to the
                    # node used the previous leg's partition (dx_node_prev).
                    dx_bar_k = self._map_deviation_at_node(
                        counter_events, dx_node_prev
                    )
                    # The new leg starts before its impulsive burn: carry the
                    # deviation across the burn too, as the covariance is.
                    # Considered states carry no deviation.
                    Phi_node, _, _ = self._split_stm_phi_psi(STM_k)
                    dx_bar_k = Phi_node @ dx_bar_k
                else:
                    dx_bar_k = Phi_k @ dx_hat_k1

                # Save prefit residuals if requested
                prefit = residuals.copy()
                if (
                    hasattr(self.settings, "output")
                    and self.settings.output.save_prefit_residuals
                ):
                    self.prefit_residuals.append(
                        [
                            prefit,
                            sigmas,
                            instruments,
                            measurement_types,
                            dataset_names,
                            t2_all,
                        ]
                    )

                # Compute innovation (used for state update)
                if self.update_flag:
                    innovation = residuals - Hx @ dx_bar_k
                    if save_nis:
                        self.innovations.append(innovation)

                # STATE CORRECTION
                if self.update_flag:
                    dx_hat_k = dx_bar_k + K @ innovation

                    if save_gains:
                        self.kalman_gains.append(K)
                else:
                    dx_hat_k = dx_bar_k

                # Save state deviation history (with stochastic batches below)
                if stoch:
                    pass
                elif self.has_consider:
                    full_dev = np.zeros((self.n, 1))
                    full_dev[self.idx_est, :] = dx_hat_k
                    self.state_deviation_history.append(full_dev)
                else:
                    self.state_deviation_history.append(dx_hat_k)

                # True post-fit residual: residuals - H @ dx_hat_k (after update)
                # At k=0, dx_bar=0 so innovation==prefit; storing the true postfit
                # (I - H@K) @ innovation gives the physically correct value.
                if self.update_flag:
                    postfit = residuals - Hx @ dx_hat_k

                # Save prefit & postfit residuals if requested
                if self.update_flag:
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

                # Iterate
                dx_hat_k1 = dx_hat_k

            # Save covariance history (store as matrix, not flattened)
            if stoch:
                # The states the filter carries, the others at their shadow
                st = self._stochastic
                dev, P_store, P_full, states, fill = self._history_entry(
                    counter_events,
                    dx_hat_k if self.covariance_analysis is False else None,
                    Pxx_hat_k,
                    Sx_hat_k if self.has_consider else None,
                    Pcc_bar_k if self.has_consider else None,
                    live=self._stochastic_live(),
                    shadow_dx=st["shadow_dx"],
                    shadow_var=st["shadow_var"],
                )
                if dev is not None:
                    self.state_deviation_history.append(dev)
                # Covariance on the stored states, with what lays it out
                self.covariance_history.append(P_store)
                self.covariance_states.append(states)
                self.covariance_fill.append(fill)
            elif self.has_consider:
                Pxc_hat_k = Sx_hat_k @ Pcc_bar_k
                Pc_hat_k = Pxx_hat_k + Sx_hat_k @ Pcc_bar_k @ Sx_hat_k.T
                P_full = self._joint_covariance(
                    self.idx_est, self.idx_con, Pc_hat_k, Pxc_hat_k, Pcc_bar_k
                )
                # no-consider: Pxx and Pcc, uncorrelated
                P_full_no_cons = self._no_consider_covariance(
                    self.idx_est, self.idx_con, Pxx_hat_k, Pcc_bar_k
                )
                self.covariance_history.append(P_full_no_cons)
            else:
                self.covariance_history.append(Pxx_hat_k)

            self.covariance_consider_history.append(
                P_full if self.has_consider else None
            )

            # Iterate (STM_k is None on a structured history: t_k1 is used)
            STM_k1 = STM_k
            t_k1 = current_time
            Pxx_hat_k1 = Pxx_hat_k
            if self.has_consider:
                Sx_hat_k1 = Sx_hat_k
                Pcc_bar_k1 = Pcc_bar_k

            # Step record for the backward smoother. Phi, Psi, Phi_c and the
            # prediction map from the previous step in its leg's partition; at
            # an event epoch STM_k is the new leg's first STM (its burn), the
            # only one the smoother reads.
            self._smoother_steps.append(
                dict(
                    time=current_time,
                    leg=counter_events,
                    node=self.flag_node,
                    update=self.update_flag,
                    STM=STM_k if self.flag_node else None,
                    Phi=Phi_k,
                    Psi=Psi_k,
                    Phi_c=Phi_c_k,
                    Pxx_bar=Pxx_bar_pre,
                    Sx_bar=Sx_bar_pre,
                    Pxx_hat=Pxx_hat_k,
                    Sx_hat=Sx_hat_k if self.has_consider else None,
                    Pcc=Pcc_bar_k if self.has_consider else None,
                    dx_hat=dx_hat_k if self.covariance_analysis is False else None,
                    # Stochastic batches: the states carried, the step's record
                    live=self._stochastic_live() if stoch else None,
                    stochastic=stoch_record if stoch else None,
                )
            )

            # Reset flags
            if self.flag_node:
                self.flag_node = False
                self.update_flag = True

            # Print progress
            if printOutput is True:
                epoch = current_time
                progress = (
                    (epoch - measurement_times[0])
                    / (measurement_times[-1] - measurement_times[0])
                    * 100
                )

                trace_P = (
                    np.trace(Pxx_hat_k) if not self.has_consider else np.trace(P_full)
                )
                if self.update_flag:
                    trace_diag_S = np.sqrt(np.trace(np.diag(np.diag(Sy))))
                    mean_sigma = float(np.mean(sigmas))
                else:
                    trace_diag_S = np.nan
                    mean_sigma = np.nan

                if self.covariance_analysis:
                    self._print_epoch(epoch, progress, {
                        "tr(P)": trace_P, "√tr(S)": trace_diag_S, "⟨σ⟩": mean_sigma,
                    })

                else:
                    norm_prefit = np.linalg.norm(residuals)
                    norm_postfit = np.linalg.norm(postfit)
                    update_magnitude = np.linalg.norm(K @ innovation)

                    self._print_epoch(epoch, progress, {
                        "‖prefit‖": norm_prefit,
                        "‖postfit‖": norm_postfit,
                        "‖update‖": update_magnitude,
                        "tr(P)": trace_P,
                        "√tr(S)": trace_diag_S,
                        "⟨σ⟩": mean_sigma,
                    })

        # Post-process residuals if needed
        if self.covariance_analysis is False:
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

        # Return SolutionOD object (no longer pass covariance directly)
        return SolutionOD(self)

    def _smoother(self, printOutput: bool = True) -> SolutionOD:
        """
        Rauch-Tung-Striebel (RTS) backward smoother.

        Must be called after :meth:`compute`. Runs one backward pass over the
        step records the forward pass leaves, so that every epoch of the
        timeline gets an estimate that uses all the measurements, past and
        future. Considered states and sequence trajectories are supported.

        Parameters
        ----------
        printOutput : bool, optional
            Print per-epoch progress showing pre-fit, post-filter, and
            post-smoother residual norms and covariance trace. Defaults to
            ``True``.

        Returns
        -------
        SolutionOD
            Solution object with smoothed state deviations
            (``deviation_smooth``), smoothed covariance history
            (``covariance_smooth``, and ``covariance_consider_smooth`` with
            considered states), and smoothed postfit residuals
            (``postfits_smoother``).

        Notes
        -----
        The backward recursion runs from :math:`k = T-2` down to :math:`k = 0`.
        :math:`\\bar{P}_{k+1}` is the forward prediction, process noise
        included, and :math:`\\Phi_{k+1,k}` its transition matrix. The RTS
        gain is

        .. math::

            G_k = \\hat{P}_k\\, \\Phi_{k+1,k}^T\\, \\bar{P}_{k+1}^{-1},

        and the smoothed state and covariance are

        .. math::

            \\tilde{x}_k = \\hat{x}_k + G_k (\\tilde{x}_{k+1} - \\Phi_{k+1,k}\\hat{x}_k)

            \\tilde{P}_k = \\hat{P}_k + G_k (\\tilde{P}_{k+1} - \\bar{P}_{k+1}) G_k^T.

        **Considered states.** The smoothed error splits as the filtered one
        does, :math:`\\epsilon_x = \\epsilon' + S \\epsilon_c`, with
        :math:`\\epsilon'` independent of the considered errors
        :math:`\\epsilon_c`. Run on the conditional covariances
        :math:`P_{xx}`, the recursion above gives the covariance of
        :math:`\\epsilon'` (the forward gain is the one of the estimate
        conditioned on the considered states), and the sensitivity follows

        .. math::

            \\tilde{S}_k = \\hat{S}_k
            + G_k (\\tilde{S}_{k+1} - \\bar{S}_{k+1})\\, \\Phi_{c,k+1,k},

        so that the consider covariance is
        :math:`\\tilde{P}_k + \\tilde{S}_k P_{cc,k} \\tilde{S}_k^T`.

        **Sequences.** Within a leg the recursion is the one above. At an
        event epoch the smoothed solution, after the new leg's burn and in its
        definition, is taken back across the burn and the node in joint
        covariance form (:meth:`_smoother_node_back`), which recovers the
        states the new leg dropped from the forward solution at the node, and
        split again in the previous leg's partition. The gain of that step
        divides by the prediction to the node in the previous leg.

        **Covariance analysis.** The gain and the covariance and sensitivity
        recursions do not involve the state, so after a covariance analysis
        only those are smoothed: ``deviation_smooth`` and
        ``postfits_smoother`` stay empty.
        """
        if printOutput:
            Verbosity.heading("LKF: backward smoothing")

        steps = self._smoother_steps
        T = len(steps)
        last = steps[-1]
        x, P, S = last["dx_hat"], last["Pxx_hat"], last["Sx_hat"]
        smoothed = [None] * T
        smoothed[-1] = (x, P, S)
        stoch = last.get("stochastic") is not None

        # Backward pass
        for k in range(T - 2, -1, -1):
            nxt, rec = steps[k + 1], steps[k]
            if stoch:
                # Own step: union, drop recovery, node, entering batches
                x, P, S = self._stochastic_rts_step(k, nxt, rec, x, P, S)
                smoothed[k] = (x, P, S)
                continue
            if nxt["node"]:
                x, P, S = self._smoother_node_back(nxt, x, P, S)

            # RTS gain G = P_hat Phi^T P_bar^-1, from a solve with P_bar
            Phi, P_hat, P_bar = nxt["Phi"], rec["Pxx_hat"], nxt["Pxx_bar"]
            try:
                G = np.linalg.solve(P_bar, Phi @ P_hat).T
            except np.linalg.LinAlgError:
                G = P_hat @ Phi.T @ self._safe_inv(P_bar)

            if not self.covariance_analysis:
                x = rec["dx_hat"] + G @ (x - Phi @ rec["dx_hat"])
            P = P_hat + G @ (P - P_bar) @ G.T
            P = 0.5 * (P + P.T)
            if S is not None:
                S = rec["Sx_hat"] + G @ (S - nxt["Sx_bar"]) @ nxt["Phi_c"]
            smoothed[k] = (x, P, S)

        if stoch:
            # The step into the first epoch, from the a priori: it recovers
            # the batches that entered or left on it
            self._stochastic_rts_step(-1, steps[0], self._smoother_initial, x, P, S)

        self._store_smoothed_history(steps, smoothed, printOutput)

        # Return SolutionOD object (it will extract smoothed data)
        return SolutionOD(self)

    def _stochastic_rts_step(self, k: int, nxt: dict, rec: dict, x, P, S):
        """
        One RTS step from timeline epoch ``k + 1`` back to ``k`` with
        stochastic batches (see :attr:`FilterSettings.stochastic_batches`).

        Forward, the step augmented the filter state with the batches
        entering over it, predicted the union and removed the batches whose
        window ended. Backward, the smoothed solution of the states kept is
        completed with the ones that left, conditioned on it through the
        forward prediction (they act on nothing after the step, so the data
        reach them only through the kept states):

        .. math::

            \\tilde{x}_d = \\bar{x}_d + J (\\tilde{x}_k - \\bar{x}_k), \\quad
            J = \\bar{P}_{dk} \\bar{P}_{kk}^{-1}, \\quad
            \\tilde{P}_{dd} = \\bar{P}_{dd} + J (\\tilde{P}_{kk} - \\bar{P}_{kk}) J^T,

        the union is smoothed back through the step's transition, and the
        batches that entered over it, which the filter did not carry at
        :math:`t_k`, are marginalised out. The smoothed values of the batches
        at their window's start and end are kept for the histories. Across a
        node the solution of the new leg first goes back across the burn and
        the node (:meth:`_smoother_node_back`), its other states at their
        shadow.

        Parameters
        ----------
        k : int
            Timeline index of the earlier epoch; -1 for the a priori epoch
            before the first one.
        nxt, rec : dict
            Smoother records of epochs ``k + 1`` and ``k`` (``rec`` the a
            priori record for ``k = -1``).
        x, P, S : numpy.ndarray or None
            Smoothed deviation, covariance and sensitivity of the states the
            filter carried at ``k + 1``.

        Returns
        -------
        tuple
            ``(x, P, S)`` of the states it carried at ``k``.
        """
        st = self._stochastic
        sr = nxt["stochastic"]
        union, p_enter, p_drop = sr["union"], sr["p_enter"], sr["p_drop"]
        keep = np.setdiff1d(np.arange(union.size), p_drop)
        if nxt["node"]:
            # New leg's full estimated state (shadow elsewhere), back across
            # the burn and node, then the states kept in the old leg
            n_new = sr["shadow_var"].size
            live_new = nxt["live"]
            P = self._stochastic_expand(P, live_new, n_new, "cov", sr["shadow_var"])
            if x is not None:
                x = self._stochastic_expand(x, live_new, n_new, "vec", sr["shadow_dx"])
            if S is not None:
                S = self._stochastic_expand(S, live_new, n_new, "sens")
            x, P, S = self._smoother_node_back(nxt, x, P, S)
            kept = union[keep]
            P = P[np.ix_(kept, kept)]
            if x is not None:
                x = x[kept]
            if S is not None:
                S = S[kept]

        # The forward solution at k and prediction into k + 1, on the union
        p_live = np.searchsorted(union, rec["live"])
        # Entering batches at the a priori they entered with
        P_hat = self._stochastic_expand(
            rec["Pxx_hat"], p_live, union.size, "cov", sr["prior_var"]
        )
        Phi, P_bar = nxt["Phi"], nxt["Pxx_bar"]
        x_hat = x_bar = None
        if x is not None:
            x_hat = self._stochastic_expand(
                rec["dx_hat"], p_live, union.size, "vec", sr["prior_dx"]
            )
            x_bar = Phi @ x_hat
        S_hat = S_bar = None
        if S is not None:
            S_hat = self._stochastic_expand(rec["Sx_hat"], p_live, union.size, "sens")
            S_bar = nxt["Sx_bar"]

        # The batches that left at k + 1, from the prediction given the kept
        if p_drop.size:
            # Gain J = Pbar_dk Pbar_kk^-1
            P_kk = P_bar[np.ix_(keep, keep)]
            J = np.linalg.solve(P_kk, P_bar[np.ix_(keep, p_drop)]).T
            # Smoothed covariance of the union: kept block as is, cross
            # J P, dropped Pbar_dd + J (P - Pbar_kk) J^T
            P_u = np.zeros((union.size, union.size))
            P_u[np.ix_(keep, keep)] = P
            JP = J @ P
            P_u[np.ix_(p_drop, keep)] = JP
            P_u[np.ix_(keep, p_drop)] = JP.T
            P_u[np.ix_(p_drop, p_drop)] = (
                P_bar[np.ix_(p_drop, p_drop)] + J @ (P - P_kk) @ J.T
            )
            P = 0.5 * (P_u + P_u.T)
            if x is not None:
                # Deviation x_d = xbar_d + J (x_k - xbar_k)
                x_u = np.zeros((union.size, 1))
                x_u[keep] = x
                x_u[p_drop] = x_bar[p_drop] + J @ (x - x_bar[keep])
                x = x_u
            if S is not None:
                S_u = np.zeros((union.size, S.shape[1]))
                S_u[keep] = S
                S_u[p_drop] = S_bar[p_drop] + J @ (S - S_bar[keep])
                S = S_u
            # Their smoothed value at the window's end, for the histories
            for j, key in enumerate(sr["drop_keys"]):
                st["smooth_end"][key] = self._stochastic_smoothed_value(
                    p_drop[j], x, P, S, rec["Pcc"], rec["leg"]
                )

        # RTS on the union
        try:
            G = np.linalg.solve(P_bar, Phi @ P_hat).T
        except np.linalg.LinAlgError:
            G = P_hat @ Phi.T @ self._safe_inv(P_bar)
        if x is not None:
            x = x_hat + G @ (x - x_bar)
        P = P_hat + G @ (P - P_bar) @ G.T
        P = 0.5 * (P + P.T)
        if S is not None:
            S = S_hat + G @ (S - S_bar) @ nxt["Phi_c"]

        # The batches that entered over the step: their smoothed value before
        # their window, then out of the state
        for j, key in enumerate(sr["enter_keys"]):
            st["smooth_start"][key] = self._stochastic_smoothed_value(
                p_enter[j], x, P, S, rec["Pcc"], rec["leg"]
            )
        # Marginalise to the states carried at k
        P = P[np.ix_(p_live, p_live)]
        if x is not None:
            x = x[p_live]
        if S is not None:
            S = S[p_live]
        return x, P, S
