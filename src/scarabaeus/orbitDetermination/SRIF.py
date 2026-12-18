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
from scipy import linalg as spln
from scipy.linalg import solve_triangular
from scarabaeus.orbitDetermination.UtilsOD import UtilsOD


#######################################################################
class SRIF(FilterOD):
    """ Square Root Information Filter (SRIF) for spacecraft orbit determination.

    The SRIF is the **sequential** square-root information estimator.  It shares
    the fixed-reference-trajectory philosophy of the :class:`~scarabaeus.LKF` — the reference
    is never updated mid-pass — but represents the state uncertainty in the
    **square-root information domain** rather than the covariance domain.  This
    eliminates explicit matrix inversion from the inner loop and roughly doubles
    the effective numerical precision compared to the covariance-form LKF.

    **State representation**

    Instead of the covariance :math:`P` and deviation :math:`\\hat{x}`, the SRIF
    stores the pair :math:`(R_{xx},\\, z_x)` defined by:

    .. math::

        P = R_{xx}^{-1} R_{xx}^{-T}, \\qquad \\hat{x} = R_{xx}^{-1} z_x

    where :math:`R_{xx}` is the upper-triangular Cholesky factor of the
    information matrix :math:`\\Lambda = P^{-1} = R_{xx}^T R_{xx}`.

    **Time update**

    The square-root information matrix is propagated backward through the
    one-step STM :math:`\\Phi_{k,k-1}`:

    .. math::

        R_{xx,k|k-1} = R_{xx,k-1}\\,\\Phi_{k,k-1}^{-1}, \\qquad
        z_{x,k|k-1} = z_{x,k-1}

    (the information vector is unchanged when no process noise is active).
    When **SNC or DMC** process noise is present, the Thornton–Bierman
    augmented QR formulation updates both :math:`R_{xx}` and the process-noise
    sub-block in a single orthogonal transformation without ever forming
    :math:`Q_k` explicitly.

    **Measurement update**

    At each epoch :math:`t_k`, the whitened observation equation is appended
    below the current information block and the combined system is triangularized
    via a **Householder QR decomposition** (no matrix inversion):

    .. math::

        \\begin{bmatrix}
            R_{xx,k|k-1} & z_{x,k|k-1} \\\\
            \\tilde{R}_k^{-1} H_k & \\tilde{R}_k^{-1} y_k
        \\end{bmatrix}
        \\xrightarrow{\\text{QR}}
        \\begin{bmatrix}
            \\hat{R}_{xx,k} & \\hat{z}_{x,k} \\\\
            0 & e_k
        \\end{bmatrix}

    where :math:`\\tilde{R}_k` is the upper-triangular Cholesky factor of the
    measurement noise covariance :math:`R_k`, and :math:`e_k` is the normalized
    postfit residual.  The posterior estimate and covariance are recovered as:

    .. math::

        \\hat{x}_k = \\hat{R}_{xx,k}^{-1}\\,\\hat{z}_{x,k}, \\qquad
        \\hat{P}_k = \\hat{R}_{xx,k}^{-1}\\,\\hat{R}_{xx,k}^{-T}.

    This sequential update is numerically equivalent to the :class:`~scarabaeus.SRIFB`
    batch accumulation applied one epoch at a time, with intermediate time
    updates between epochs enabling SNC and DMC process noise.

    **Schmidt consider parameters**

    When consider parameters :math:`c` are present, the whitened measurement
    equation is augmented with the consider Jacobian :math:`H_{c,k}` before
    the QR step:

    .. math::

        \\begin{bmatrix}
            \\hat{R}_{xx,k|k-1} & 0 & \\hat{z}_{x,k|k-1} \\\\
            \\tilde{R}_k^{-1} H_{x,k} & \\tilde{R}_k^{-1} H_{c,k} &
            \\tilde{R}_k^{-1} y_k
        \\end{bmatrix}
        \\xrightarrow{\\text{QR}}
        \\begin{bmatrix}
            \\hat{R}_{xx,k} & \\hat{R}_{xc,k} & \\hat{z}_{x,k} \\\\
            0 & e_{c,k} & e_k
        \\end{bmatrix}

    The off-diagonal block :math:`\\hat{R}_{xc,k}` encodes the cross-
    correlation between estimated and consider uncertainties.  The consider
    covariance :math:`P_{cc}` is fixed throughout and only inflates the
    posterior covariance of the estimated state.

    **Backward smoother (Bierman)**

    The forward pass leaves at every epoch :math:`k` the posterior array
    :math:`[\\hat{R}_{xx,k}\\ \\hat{R}_{xc,k}\\ |\\ \\hat{z}_{x,k}]`, the
    transition :math:`\\Phi_{k,k-1}`, :math:`\\Psi_{k,k-1}`,
    :math:`\\Phi_{c,k,k-1}` and, with SNC/DMC, the process-noise rows
    :math:`[\\bar{R}_{u}\\ \\bar{R}_{ux}\\ \\bar{R}_{uc}\\ |\\ \\tilde{b}_u]` of
    the time update. The smoother starts from the filter's array at the last
    epoch and, at each backward step, substitutes the dynamics
    :math:`x_{k+1} = \\Phi x_k + \\Psi c_k + \\Gamma u_k` into the smoothed
    array at :math:`k+1` and into the noise rows:

    .. math::

        \\begin{bmatrix}
            \\bar{R}_u + \\bar{R}_{ux}\\Gamma & \\bar{R}_{ux}\\Phi
                & \\bar{R}_{ux}\\Psi + \\bar{R}_{uc}\\Phi_c & \\tilde{b}_u \\\\
            \\tilde{R}_{k+1}\\Gamma & \\tilde{R}_{k+1}\\Phi
                & \\tilde{R}_{k+1}\\Psi + \\tilde{R}_{c,k+1}\\Phi_c & \\tilde{z}_{k+1}
        \\end{bmatrix}
        \\xrightarrow{\\text{QR}}
        \\begin{bmatrix}
            * & * & * & * \\\\
            0 & \\tilde{R}_k & \\tilde{R}_{c,k} & \\tilde{z}_k
        \\end{bmatrix}

    Without process noise the first block row and column drop out. The
    smoothed estimate, covariance and consider sensitivity are

    .. math::

        \\tilde{x}_k = \\tilde{R}_k^{-1}\\,\\tilde{z}_k, \\qquad
        \\tilde{P}_k = \\tilde{R}_k^{-1}\\,\\tilde{R}_k^{-T}, \\qquad
        \\tilde{S}_k = -\\tilde{R}_k^{-1}\\,\\tilde{R}_{c,k},

    and the consider covariance is
    :math:`\\tilde{P}_k + \\tilde{S}_k P_{cc,k} \\tilde{S}_k^T`. On a
    :class:`~scarabaeus.MissionSequence` the smoothed array is taken back
    across each event, burn and node, into the previous leg's state
    definition (see :meth:`_smoother`).

    Parameters
    ----------
    propagator : Propagator or MissionSequence
        Defines the reference trajectory and STMs.  A :class:`~scarabaeus.MissionSequence`
        can be used for multi-leg trajectories with maneuver events.
    measurements : MeasurementSpec
        Measurement specification object.
    settings : FilterSettings
        Filter configuration including initial covariance and optional SNC/DMC
        process noise model.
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
    scarabaeus.LKF : Covariance-form sequential filter; same algorithm, lower
        numerical precision.
    scarabaeus.SRIFB : Batch (non-sequential) SRIF; no process noise support.
    scarabaeus.FilterOD : Base class providing trajectory and measurement handling.

    Notes
    -----
    The SRIF is preferred over :class:`~scarabaeus.LKF` when the problem
    is ill-conditioned (e.g., sparse tracking, very tight a-priori, or poorly
    observable parameters).  When no process noise is required, the batch
    formulation :class:`~scarabaeus.SRIFB` is simpler and equivalent.

    References
    ----------
    .. [1] Tapley, B. D., Schutz, B. E., & Born, G. H. (2004).
       Statistical Orbit Determination.
       Elsevier Academic Press.
       ISBN 978-0-12-683630-1.

    .. [2] Bierman, G. J. (1977).
       Factorization Methods for Discrete Sequential Estimation.
       Academic Press.
       ISBN 978-0-12-097650-8.
    """

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def q(self) -> int:
        """Dimension of the process-noise vector of the last time update (3 for
        SNC, 9 for DMC)."""
        return self._q

    @q.setter
    def q(self, value: int):
        self._q = value

    @property
    def rhat_k(self) -> list:
        """:math:`\\hat{R}_{xx,k}^{-1}` stored at each epoch during the forward
        pass for use by the backward smoother."""
        return self._rhat_k

    @rhat_k.setter
    def rhat_k(self, value):
        self._rhat_k = value

    @property
    def bhat_k(self) -> list:
        """Posterior information vectors :math:`\\hat{z}_{x,k}` stored during the
        forward pass for the backward smoother."""
        return self._bhat_k

    @bhat_k.setter
    def bhat_k(self, value):
        self._bhat_k = value

    @property
    def btilde_u_sub_k(self) -> list:
        """Process-noise sub-block :math:`\\tilde{b}_u` from the Thornton–Bierman
        augmented QR factorisation (SNC/DMC smoother)."""
        return self._btilde_u_sub_k

    @btilde_u_sub_k.setter
    def btilde_u_sub_k(self, value):
        self._btilde_u_sub_k = value

    @property
    def rbar_u_sub_k(self) -> list:
        """Upper-triangular noise sub-block :math:`\\bar{R}_{uu}` from the
        augmented QR factorisation (SNC/DMC smoother)."""
        return self._rbar_u_sub_k

    @rbar_u_sub_k.setter
    def rbar_u_sub_k(self, value):
        self._rbar_u_sub_k = value

    @property
    def rbar_ux_sub_k(self) -> list:
        """Cross sub-block :math:`\\bar{R}_{ux}` from the augmented QR factorisation
        (SNC/DMC smoother)."""
        return self._rbar_ux_sub_k

    @rbar_ux_sub_k.setter
    def rbar_ux_sub_k(self, value):
        self._rbar_ux_sub_k = value

    @property
    def rbar_uc_sub_k(self) -> list:
        """Cross sub-block :math:`\\bar{R}_{uc}` of the noise rows on the
        considered states, from the augmented QR factorisation (SNC/DMC
        smoother with consider parameters)."""
        return self._rbar_uc_sub_k

    @rbar_uc_sub_k.setter
    def rbar_uc_sub_k(self, value):
        self._rbar_uc_sub_k = value

    # The history/residual properties (covariance_history,
    # covariance_consider_history, state_deviation_history, prefit_residuals,
    # postfit_residuals) are inherited from FilterOD. SRIF-specific ones below.

    @property
    def smoothed_state_deviation(self) -> list:
        """Smoothed state deviation at each epoch.
        Populated when smoothing is enabled in :class:`~scarabaeus.OutputSettings`."""
        return self._smoothed_state_deviation

    @smoothed_state_deviation.setter
    def smoothed_state_deviation(self, value):
        self._smoothed_state_deviation = value

    @property
    def smoothed_covariance(self) -> list:
        """Smoothed covariance at each epoch.
        Populated when smoothing is enabled in :class:`~scarabaeus.OutputSettings`."""
        return self._smoothed_covariance

    @smoothed_covariance.setter
    def smoothed_covariance(self, value):
        self._smoothed_covariance = value

    @property
    def smoothed_covariance_consider(self) -> list:
        """Smoothed consider covariance at each epoch (``None`` on legs
        without considered states).
        Populated when smoothing is enabled in :class:`~scarabaeus.OutputSettings`."""
        return self._smoothed_covariance_consider

    @smoothed_covariance_consider.setter
    def smoothed_covariance_consider(self, value):
        self._smoothed_covariance_consider = value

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
        # parent class initialization
        super().__init__(
            propagator,
            measurements,
            settings,
            traj_name,
            traj_dir,
            overwrite_traj,
            verbose=verbose,
        )

        # Define q and n for extracting information from the transformed matrices
        self.q = 3  # Noise vector, resized by each time update

        # Track information needed for smoothing
        # Note the gamma matrices are stored in each process noise model
        # (see _process_noise_models)
        self.num_processed_steps = 0
        self.STM_k_from_k_minus_1 = []
        self.posterior_covariance = []
        self.rhat_k = []
        self.bhat_k = []
        self.btilde_u_sub_k = []
        self.rbar_u_sub_k = []
        self.rbar_ux_sub_k = []
        self.rbar_uc_sub_k = []

        # SRIF-specific output containers (shared ones live on FilterOD).
        self._smoothed_state_deviation = []
        self._smoothed_covariance = []
        self._smoothed_covariance_consider = []

        ## Print
        if Verbosity.resolve(verbose) >= Verbosity.SUMMARY:
            print(self._setup_summary())

    def _compute(
        self,
        meas_corr: list = None,
        printOutput: bool = True,
        underweighting_factor: float = 1.0,
    ) -> SolutionOD:
        """
        Execute one forward pass of the Square Root Information Filter.

        The SRIF propagates and updates the **square-root information matrix**
        :math:`R_{xx}` (upper triangular, such that :math:`P = (R_{xx}^T R_{xx})^{-1}`)
        and the **information vector** :math:`z_x = R_{xx}\\,\\hat{x}`, rather
        than the covariance or state deviation directly.  This improves
        numerical stability by avoiding explicit covariance inversion.

        Parameters
        ----------
        meas_corr : list, optional
            Correlation factors forwarded to :class:`~scarabaeus.CovarianceMatrix`.
        printOutput : bool, optional
            Print per-epoch progress. Defaults to True.
        underweighting_factor : float, optional
            Multiplicative scale on the measurement covariance.  Defaults to 1.0.

        Returns
        -------
        SolutionOD
            Solution object with state deviation history, covariance history,
            pre/postfit residuals, and smoother auxiliary arrays populated.

        Notes
        -----
        The square-root information matrix is propagated via:

        .. math::

            R_{xx,k|k-1} = R_{xx,k-1}\\,\\Phi_{k,k-1}^{-1}

        The information vector follows as
        :math:`z_{x,k|k-1} = R_{xx,k|k-1}\\,\\Phi_{k,k-1}\\,\\hat{x}_{k-1}`.
        Note that only :math:`R_{xx}` and :math:`z_x` are propagated forward;
        the state deviation :math:`\\hat{x}` is never stored directly during
        the time update — it is recovered at each epoch from
        :math:`\\hat{x}_k = R_{xx,k}^{-1} z_{x,k}`.

        When process noise is active (SNC or DMC), the predicted square-root
        information matrix and information vector are updated jointly via a
        QR factorisation of the augmented block matrix:

        .. math::

            \\begin{bmatrix}
                R_u & 0 & 0 \\\\
                -R_{xx} \\Gamma & R_{xx} & z_x
            \\end{bmatrix}

        where :math:`R_u = \\mathrm{chol}(Q^{-1})` and :math:`\\Gamma` is the
        discrete noise input matrix.  The factorisation is performed by
        ``_apply_process_noise_correction`` (defined locally inside
        ``_compute``).

        Whitened partials and residuals are appended below the current
        information block and a QR factorisation extracts the updated
        square-root information matrix and information vector:

        .. math::

            \\begin{bmatrix}
                R_{xx,k|k-1} & z_{x,k|k-1} \\\\
                R_y^{-1} H_x & R_y^{-1} y_k
            \\end{bmatrix}
            = Q_k \\begin{bmatrix} R_{xx,k} & z_{x,k} \\\\ * & * \\end{bmatrix}

        The posterior state deviation and covariance are recovered as:

        .. math::

            \\hat{x}_k = R_{xx,k}^{-1} z_{x,k}, \\quad
            \\hat{P}_k = R_{xx,k}^{-1} R_{xx,k}^{-T}

        With stochastic batches (:attr:`FilterSettings.stochastic_batches`)
        the array holds only the batches of a batched acceleration active
        over each step (Bierman 1977, ch. VII): a batch enters with its a
        priori rows :math:`1/\\sigma` before the step reaching into its
        window, and leaves after the time update of the step reaching its
        end, through a QR with its columns first whose leading rows are kept
        for the smoother (eq. VII.3.6). The per-epoch histories hold the
        states carried (``covariance_states``).
        """

        ## Utils
        def _propagate_information_deviation(Rxx_k1, Rxc_k1, dx_k1, STM_kk1, union=None):
            """
            SRIF time update: propagate square-root information matrix and information vector.

            Updates R_xx via  R_xx_bar = R_xx_hat @ Phi^{-1}  (Bierman 1977, Eq. 4.2.9)
            and carries dx forward only to form z_x_bar = R_xx_bar @ dx_bar on return.
            The state deviation dx is NOT the primary propagated quantity — R_xx and
            z_x = R_xx @ dx are. dx_bar is returned solely for the caller to reconstruct
            z_x_bar; it is not stored as a filter estimate.

            Shapes:
            Rxx_k1: (nx, nx) upper-tri  -- square-root information matrix at k-1
            Rxc_k1: (nx, nc) or None    -- consider cross-term at k-1
            dx_k1 : (nx, 1)             -- state deviation at k-1 (used to form z_x)
            STM_kk1: (n, n)             -- STM step from k-1 to k (FilterOD._time_step)
            union : states carried over the step (stochastic batches), or None
            Returns:
            Rxx_k : (nx, nx) upper-tri  -- predicted square-root information matrix
            Rxc_bar: (nx, nc) or None
            dx_k  : (nx, 1)             -- predicted dx (used only to form z_x_bar)
            """
            Phi_k, Psi_k, Phi_c_k = self._split_stm_phi_psi(STM_kk1)
            if union is not None:
                # Stochastic batches: on the states carried over the step
                Phi_k = self._transition_on(Phi_k, union)
                Psi_k = Psi_k[union]

            # Propagate square-root information matrix: R_xx_bar = R_xx_hat @ Phi^{-1}
            # Carry dx forward to form z_x_bar = R_xx_bar @ dx_bar (not stored directly)
            Rxx_k = Rxx_k1 @ self._safe_inv(Phi_k)
            dx_k = Phi_k @ dx_k1

            # Consider parameters cross-terms
            if self.has_consider:
                Rxc_bar = (Rxc_k1 - Rxx_k @ Psi_k) @ self._safe_inv(Phi_c_k)
            else:
                Rxc_bar = None

            # Store STM for smoothing
            self.STM_k_from_k_minus_1.append(Phi_k)
            return Rxx_k, Rxc_bar, dx_k, Phi_k, Psi_k, Phi_c_k

        def _apply_process_noise_correction(Rxx_k, zx_k, Rxc_k, k, rows=None):
            """
            SRIF time update with additive process noise on x only.
            If consider is enabled, also propagates Rxc consistently through the same QR.
            Shapes:
            Rxx_k: (nx, nx) upper-tri
            zx_k : (nx, 1)
            Rxc_k: (nx, nc)  (only if has_consider)
            Ru   : (q, q)
            gamma_k: (nx, q)
            """
            # Ru^T Ru = Q^-1 takes the lower factor Q = L L^T; the upper one
            # differs whenever Q is not diagonal (always, once RTN-rotated)
            noise_models = self._process_noise_models()
            Ru = self._safe_inv(
                spln.cholesky(
                    ProcessNoise.combined_input_covariance_at(noise_models, k),
                    lower=True,
                )
            )
            # At an event epoch the noise is added before the node mapping,
            # so it is sized for the estimated states of the leg the filter is
            # leaving, which self.n no longer is
            nx = Rxx_k.shape[0]
            # One noise component per column of the gamma matrices (one per
            # noised state)
            q = self.q = Ru.shape[0]
            if rows is None:
                gamma_k = ProcessNoise.combined_gamma_at(noise_models, k, nx)  # (nx, q)
            else:
                # Stochastic batches: the rows of the states carried
                gamma_k = ProcessNoise.combined_gamma_at(
                    noise_models, k, self.idx_est.size
                )[rows]

            if self.has_consider:
                nc = Rxc_k.shape[1]
                # Build augmented QR system:
                J = np.vstack(
                    (
                        np.hstack(
                            (
                                Ru,
                                np.zeros((q, nx)),
                                np.zeros((q, nc)),
                                np.zeros((q, 1)),
                            )
                        ),
                        np.hstack(
                            (
                                -Rxx_k @ gamma_k,
                                Rxx_k,
                                Rxc_k,
                                zx_k,
                            )
                        ),
                    )
                )

                _, Jhat = np.linalg.qr(J)

                # Extract updated info blocks (still upper-tri in the x columns)
                Rxx_k = Jhat[q : q + nx, q : q + nx]
                Rxc_k = Jhat[q : q + nx, q + nx : q + nx + nc]
                zx_k = Jhat[q : q + nx, q + nx + nc : q + nx + nc + 1].reshape(nx, 1)

                # Noise rows [Ru Rux Ruc | bu] for the smoother
                self.rbar_u_sub_k.append(Jhat[0:q, 0:q])
                self.rbar_ux_sub_k.append(Jhat[0:q, q : q + nx])
                self.rbar_uc_sub_k.append(Jhat[0:q, q + nx : q + nx + nc])
                self.btilde_u_sub_k.append(Jhat[0:q, q + nx + nc : q + nx + nc + 1])
            else:
                J = np.vstack(
                    (
                        np.hstack(
                            (
                                Ru,
                                np.zeros((q, nx)),
                                np.zeros((q, 1)),
                            )
                        ),
                        np.hstack(
                            (
                                -Rxx_k @ gamma_k,
                                Rxx_k,
                                zx_k,
                            )
                        ),
                    )
                )
                _, Jhat = np.linalg.qr(J)
                Rxx_k = Jhat[q : q + nx, q : q + nx]
                zx_k = Jhat[q : q + nx, q + nx : q + nx + 1].reshape(nx, 1)
                Rxc_k = None

                self.rbar_u_sub_k.append(Jhat[0:q, 0:q])
                self.rbar_ux_sub_k.append(Jhat[0:q, q : q + nx])
                self.btilde_u_sub_k.append(Jhat[0:q, q + nx : q + nx + 1])

            return Rxx_k, Rxc_k, zx_k, gamma_k

        ## Initialize state length if sequence
        if self.flag_sequence is True:
            self.n = self.legs_n[0]

        # Create initial square root information matrix from initial covariance
        P0 = self.initial_covariance.matrix_without_units()
        dx_bar_0 = self._apriori_deviation(0)
        if self.flag_MTM:
            MTM = self.trajectory.get_stored_STM(0)
            P0 = MTM @ P0 @ MTM.T
            dx_bar_0 = MTM @ dx_bar_0
            self.flag_MTM = False

        if self.has_consider:
            Pxx_hat_0 = P0[np.ix_(self.idx_est, self.idx_est)]
            Pcc_hat_0 = P0[np.ix_(self.idx_con, self.idx_con)]
            Pxc_hat_0 = P0[np.ix_(self.idx_est, self.idx_con)]
            Rxx_hat_k1, Rxc_hat_k1 = self._sqrt_info_partition(
                P0, self.idx_est, self.idx_con
            )
        else:
            Pxx_hat_0 = P0
            Rxx_hat_k1 = self._sqrt_info_matrix((Pxx_hat_0))
            Rxc_hat_k1 = None

        # Extract spacecraft times
        measurement_times, event_times, timeline_times = self._build_timeline()

        # Initialize storage as instance attributes
        STM_k1 = np.eye(self.n)
        t_k1 = None
        dx_hat_k1 = dx_bar_0[self.idx_est] if self.has_consider else dx_bar_0
        Pcc_hat_k1 = Pcc_hat_0 if self.has_consider else None

        # Stochastic batches (FilterSettings.stochastic_batches): the filter
        # state holds only the batches active at the current epoch, and none
        # yet before the first step
        self._stochastic_init(P0, dx_hat_k1)
        stoch = self._stochastic is not None
        if stoch:
            # Marginalise the a priori array to the states carried at start
            live = self._stochastic_live()
            Rxx_hat_k1, Rxc_hat_k1, _ = self._information_marginal(
                Rxx_hat_k1, Rxc_hat_k1, Rxx_hat_k1 @ dx_hat_k1, live
            )
            dx_hat_k1 = dx_hat_k1[live]
            # The a priori record the smoother's last step goes back into
            self._smoother_initial = dict(
                leg=0,
                live=live,
                Rxx_hat=Rxx_hat_k1,
                Rxc_hat=Rxc_hat_k1,
                zx_hat=Rxx_hat_k1 @ dx_hat_k1,
                Pcc=Pcc_hat_k1,
                dx_hat=dx_hat_k1,
            )
        self.covariance_history = []
        self.covariance_consider_history = []
        self.state_deviation_history = []
        self.prefit_residuals = []
        self.postfit_residuals = []
        # Forward solution at each sequence node, in the previous leg's definition
        self._node_deviations = []
        self._node_covariances = []
        self._node_informations = []
        # Reset smoother-related arrays each call so multiple compute() calls do not
        # accumulate stale entries that corrupt the backward smoother indexing.
        self.num_processed_steps = 0
        self.STM_k_from_k_minus_1 = []
        self.posterior_covariance = []
        self.rhat_k = []
        self.bhat_k = []
        self.btilde_u_sub_k = []
        self.rbar_u_sub_k = []
        self.rbar_ux_sub_k = []
        self.rbar_uc_sub_k = []
        self._smoother_steps = []
        self.smoothed_state_deviation = []
        self.smoothed_covariance = []
        self.smoothed_covariance_consider = []
        counter_events = 0
        n_use = self.n_est if self.has_consider else self.n
        self.update_flag = True

        # Iterate through measurements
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
                    n_use = self.n_est if self.has_consider else self.n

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

            #### Information Propagation ####
            # STM step from the previous timeline epoch (at an event epoch, to
            # the end of the previous leg); STM_k is the new leg's burn there
            STM_kk1, STM_k = self._time_step(k, current_time, t_k1, counter_events, STM_k1)

            union = None
            if stoch:
                # The batches reaching into the step enter at their a priori
                # (the shadow), uncorrelated with the filter state: rows
                # 1/sigma, triangular in the union's order
                st = self._stochastic
                enter, drop = self._stochastic_step(current_time)
                live = self._stochastic_live()
                # Union = carried + entering; p_* their positions in it
                union = np.union1d(live, enter)
                p_live = np.searchsorted(union, live)
                p_enter = np.searchsorted(union, enter)
                # Entering states: diagonal rows, no cross terms
                R_u = np.zeros((union.size, union.size))
                R_u[np.ix_(p_live, p_live)] = Rxx_hat_k1
                R_u[p_enter, p_enter] = 1.0 / np.sqrt(st["shadow_var"][enter])
                Rxx_hat_k1 = R_u
                dx_hat_k1 = self._stochastic_expand(
                    dx_hat_k1, p_live, union.size, "vec", st["shadow_dx"][union]
                )
                if self.has_consider:
                    Rxc_hat_k1 = self._stochastic_expand(Rxc_hat_k1, p_live, union.size, "sens")

            ## DEVIATION AND INFORMATION PREDICTION
            Rxx_bar_k, Rxc_bar_k, dx_bar_k, Phi_k, Psi_k, Phi_c_k = (
                _propagate_information_deviation(
                    Rxx_hat_k1, Rxc_hat_k1, dx_hat_k1, STM_kk1, union
                )
            )
            zx_bar_k = Rxx_bar_k @ dx_bar_k
            if self.has_consider:
                Pcc_bar_k = Phi_c_k @ Pcc_hat_k1 @ Phi_c_k.T

            # Add the process noise of the interval ending at t_k, which lies on
            # the leg the filter is leaving at an event epoch: before the node
            # mapping below. The noise has zero mean, so dx_bar_k is unchanged.
            noise_applied = self.SNC_flag or self.DMC_flag
            noise = None
            if noise_applied:
                Rxx_bar_k, Rxc_bar_k, zx_bar_k, gamma_k = (
                    _apply_process_noise_correction(
                        Rxx_bar_k, zx_bar_k, Rxc_bar_k, k, rows=union
                    )
                )
                # Noise rows of this interval for the smoother, in the
                # partition of the leg the noise lies on
                noise = (
                    self.rbar_u_sub_k[-1],
                    self.rbar_ux_sub_k[-1],
                    self.rbar_uc_sub_k[-1] if self.has_consider else None,
                    self.btilde_u_sub_k[-1],
                    gamma_k,
                )

            if stoch:
                # The batches whose window the step reached the end of leave
                # the filter state: a QR with their columns first (Bierman
                # 1977, eq. VII.3.6) splits the predicted array into their
                # rows, kept for the smoother, and the triangular array of the
                # states kept. Their forward deviation and variance there
                # become their shadow.
                p_drop = np.searchsorted(union, drop)
                keep = np.setdiff1d(np.arange(union.size), p_drop)
                # Predicted variances of the leaving: row norms of R^-1
                Rinv = np.linalg.inv(Rxx_bar_k)
                drop_var = np.sum(Rinv[p_drop] ** 2, axis=1)
                self._stochastic_commit(
                    k, enter, drop, dx_bar_k[p_drop], drop_var
                )
                # QR on [R | Rc z]: starred rows of the leaving, array of the kept
                columns = [Rxc_bar_k] if self.has_consider else []
                star, star_columns, Rxx_bar_k, columns = UtilsOD.sqrt_information_eliminate(
                    Rxx_bar_k, np.hstack(columns + [zx_bar_k]), p_drop
                )
                if self.has_consider:
                    Rxc_bar_k = columns[:, :-1]
                zx_bar_k = columns[:, -1:]
                dx_bar_k = dx_bar_k[keep]
                # What the smoother needs to undo this step
                stoch_record = dict(
                    union=union,
                    p_enter=p_enter,
                    p_drop=p_drop,
                    enter_keys=[st["ident_est"][i] for i in enter],
                    drop_keys=[st["ident_est"][i] for i in drop],
                    star=star,
                    star_columns=star_columns,
                )
                if self.flag_node:
                    # Across the node in the previous leg's full estimated
                    # state: the states the filter does not carry at their
                    # shadow, uncorrelated (rows 1/sigma, triangular), which
                    # the node mapping keeps apart
                    live = self._stochastic_live()
                    n_prev = self.idx_est.size
                    excluded = np.setdiff1d(np.arange(n_prev), live)
                    # Carried block + diagonal 1/sigma rows of the others
                    R_full = np.zeros((n_prev, n_prev))
                    R_full[np.ix_(live, live)] = Rxx_bar_k
                    R_full[excluded, excluded] = 1.0 / np.sqrt(st["shadow_var"][excluded])
                    Rxx_bar_k = R_full
                    if self.has_consider:
                        Rxc_bar_k = self._stochastic_expand(Rxc_bar_k, live, n_prev, "sens")
                    dx_bar_k = self._stochastic_expand(
                        dx_bar_k, live, n_prev, "vec", st["shadow_dx"]
                    )
                    zx_bar_k = Rxx_bar_k @ dx_bar_k

            # node handling applies AFTER time update, on BAR quantities
            if self.flag_node:
                # Forward solution at the node in the previous leg's definition:
                # mapping the final estimate back through the nodes recovers from
                # it the states dropped here.
                self._node_deviations.append(
                    self._full_leg_deviation(counter_events - 1, dx_bar_k)
                )
                # Covariance of the errors at the node in the previous leg's
                # definition (blocks placed by index). With consider
                # states it is the joint one, whose estimated block is the
                # consider-inflated Pc: Rxx^-1 Rxx^-T is the covariance
                # conditional on the considered states, and the matrix it forms
                # with Pxc and Pcc need not be positive definite.
                if noise_applied or stoch:
                    # Triangular after the process noise QR (or the QR that
                    # took the leaving batches out)
                    Rxx_bar_k_inv = solve_triangular(
                        Rxx_bar_k, np.eye(Rxx_bar_k.shape[0]), lower=False
                    )
                else:
                    # Rxx_bar_k = Rxx_hat_k1 Phi^-1 is not triangular yet (the
                    # QR comes after), so invert through the triangular
                    # Rxx_hat_k1.
                    Rxx_bar_k_inv = Phi_k @ solve_triangular(
                        Rxx_hat_k1, np.eye(Rxx_hat_k1.shape[0]), lower=False
                    )
                Pxx_bar_k = Rxx_bar_k_inv @ Rxx_bar_k_inv.T
                if self.has_consider:
                    Sxc_bar_k = -Rxx_bar_k_inv @ Rxc_bar_k
                    Pxc_bar_k = Sxc_bar_k @ Pcc_bar_k
                    Pc_bar_k = Pxx_bar_k + Sxc_bar_k @ Pxc_bar_k.T
                    P_node = self._joint_covariance(
                        self.idx_est, self.idx_con, Pc_bar_k, Pxc_bar_k, Pcc_bar_k
                    )
                else:
                    P_node = Pxx_bar_k
                self._node_covariances.append(P_node)
                # Its square-root information, so that crossing the node either
                # way does not re-factor P_node. With consider states Rxx alone
                # factors the conditional covariance: the joint array
                # [[Rxx, Rxc], [0, Rcc]] of the estimated and considered states
                # factors P_node.
                R_node = (
                    self._joint_information(
                        self.idx_est, self.idx_con, Rxx_bar_k, Rxc_bar_k, Pcc_bar_k
                    )
                    if self.has_consider
                    else Rxx_bar_k
                )
                self._node_informations.append(R_node.copy())

                # Apply node mapping (definition change). Carry the information
                # itself across the node and the impulsive burn,
                # R = R_full Phi^-1, as SRIFB does: re-factoring P_node would
                # invert a covariance too ill-conditioned after a dense arc.
                # The considered states carry no deviation, so their rows of
                # the information vector are zero.
                dx_bar_k = self._map_deviation_at_node(counter_events, dx_bar_k)
                z_node = np.zeros((R_node.shape[0], 1))
                z_node[: zx_bar_k.shape[0]] = zx_bar_k
                R_full, _ = self._map_information_definition_node(
                    counter_events, R_node, z_node
                )
                R_full = np.linalg.solve(STM_k.T, R_full.T).T

                # After mapping you can re-init consider partition safely
                self._init_consider_partition(idx_leg=counter_events)
                n_use = self.n_est if self.has_consider else self.n

                if self.has_consider:
                    # Back to SRIF-Schmidt BAR objects in the new leg's
                    # partition: with its estimated states first, a QR of the
                    # joint information gives [[Rxx, Rxc], [0, Rcc]], and
                    # Pcc = Rcc^-1 Rcc^-T
                    _, T = np.linalg.qr(
                        np.hstack((R_full[:, self.idx_est], R_full[:, self.idx_con]))
                    )
                    Rxx_bar_k = T[:n_use, :n_use]
                    Rxc_bar_k = T[:n_use, n_use:]
                    Rcc_inv = solve_triangular(
                        T[n_use:, n_use:], np.eye(self.n_con), lower=False
                    )
                    Pcc_bar_k = Rcc_inv @ Rcc_inv.T
                else:
                    Rxx_bar_k = R_full
                    Rxc_bar_k = None
                # The new leg starts before its impulsive burn: carry the
                # deviation across the burn too, as the information is.
                # Considered states carry no deviation.
                Phi_node, _, _ = self._split_stm_phi_psi(STM_k)
                dx_bar_k = Phi_node @ dx_bar_k
                zx_bar_k = Rxx_bar_k @ dx_bar_k

            # Re-triangularize the predicted information terms via QR, unless
            # the process noise QR already has and no node mapping followed
            if not noise_applied or self.flag_node:
                nx = Rxx_bar_k.shape[0]
                if self.has_consider:
                    nc = self.n_con
                    _, J_num_k = np.linalg.qr(
                        np.hstack((Rxx_bar_k, Rxc_bar_k, zx_bar_k))
                    )
                    Rxx_bar_k = J_num_k[:nx, :nx]
                    Rxc_bar_k = J_num_k[:nx, nx : nx + nc]
                    zx_bar_k = J_num_k[:nx, nx + nc : nx + nc + 1]
                else:
                    _, J_num_k = np.linalg.qr(np.hstack((Rxx_bar_k, zx_bar_k)))
                    Rxx_bar_k = J_num_k[:nx, :nx]
                    zx_bar_k = J_num_k[:nx, nx : nx + 1]

            if stoch and self.flag_node:
                # Back to the states the filter carries on the new leg: the
                # others are marginalised out, their solution their shadow
                Rinv = solve_triangular(Rxx_bar_k, np.eye(Rxx_bar_k.shape[0]), lower=False)
                # New leg's layout; the mapped solution is its shadow
                self._stochastic_leg(
                    counter_events, dx_bar_k, np.sum(Rinv**2, axis=1)
                )
                live = self._stochastic_live()
                Rxx_bar_k, Rxc_bar_k, zx_bar_k = self._information_marginal(
                    Rxx_bar_k, Rxc_bar_k, zx_bar_k, live
                )
                dx_bar_k = dx_bar_k[live]
                # The new leg's shadow, for the smoother's node step
                stoch_record.update(
                    shadow_dx=self._stochastic["shadow_dx"].copy(),
                    shadow_var=self._stochastic["shadow_var"].copy(),
                )

            #### Measurement information computations ####

            # Measurement information whitening and split H in estimated and considered
            if self.update_flag:
                Hx, Hc = self._split_partials_hx_hc(partials)
                if stoch:
                    # Partials on the carried states only
                    Hx = self._stochastic_partials(Hx)
                measurement_covariance = self._measurement_covariance(
                    sigmas, current_time, meas_corr, underweighting_factor
                )
                measurement_SRI = self._sqrt_info_matrix((measurement_covariance))
                partials_w = measurement_SRI @ Hx
                if self.has_consider:
                    partials_c_w = measurement_SRI @ Hc

            # Compute the posterior covariance and deviation
            if self.covariance_analysis is False:
                #### Measurement information state computations ####
                if self.update_flag:
                    residuals_w = measurement_SRI @ residuals

                    # Form cost function and minimize
                    if self.has_consider:
                        J_bar_k = np.vstack(
                            (
                                np.hstack((Rxx_bar_k, Rxc_bar_k, zx_bar_k)),
                                np.hstack((partials_w, partials_c_w, residuals_w)),
                            )
                        )
                    else:
                        J_bar_k = np.vstack(
                            (
                                np.hstack((Rxx_bar_k, zx_bar_k)),
                                np.hstack((partials_w, residuals_w)),
                            )
                        )
                    _, J_hat_k = np.linalg.qr(J_bar_k)

                    # Recover information terms (the states carried, with
                    # stochastic batches)
                    nx = Rxx_bar_k.shape[0]
                    Rxx_hat_k = J_hat_k[:nx, :nx]
                    if self.has_consider:
                        nc = self.n_con
                        Rxc_hat_k = J_hat_k[:nx, nx : nx + nc]
                        zx_hat_k = J_hat_k[:nx, nx + nc : nx + nc + 1].reshape(nx, 1)
                    else:
                        zx_hat_k = J_hat_k[:nx, nx : nx + 1].reshape(nx, 1)
                else:
                    Rxx_hat_k = Rxx_bar_k
                    Rxc_hat_k = Rxc_bar_k
                    zx_hat_k = zx_bar_k

                #### Save deviation, covariance ####
                Rxx_hat_k_inv = solve_triangular(
                    Rxx_hat_k, np.eye(Rxx_hat_k.shape[0]), lower=False
                )
                Pxx_hat_k = Rxx_hat_k_inv @ Rxx_hat_k_inv.T
                dx_hat_k = Rxx_hat_k_inv @ zx_hat_k

                # Compute postfit and save deviation
                if self.update_flag:
                    postfit = residuals - Hx @ dx_hat_k

                if stoch:
                    pass  # stored below, with the states not carried
                elif self.has_consider:
                    full_dev = np.zeros((self.n, 1))
                    full_dev[self.idx_est, :] = dx_hat_k
                    self.state_deviation_history.append(full_dev)
                else:
                    self.state_deviation_history.append(dx_hat_k)

                # Format residual output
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

            else:
                if self.update_flag:
                    # Form cost function and minimize
                    if self.has_consider:
                        J_bar_k = np.vstack(
                            (
                                np.hstack((Rxx_bar_k, Rxc_bar_k)),
                                np.hstack((partials_w, partials_c_w)),
                            )
                        )
                    else:
                        J_bar_k = np.vstack((Rxx_bar_k, partials_w))
                    _, J_hat_k = np.linalg.qr(J_bar_k)

                    # Recover information terms
                    nx = Rxx_bar_k.shape[0]
                    Rxx_hat_k = J_hat_k[:nx, :nx]
                    if self.has_consider:
                        Rxc_hat_k = J_hat_k[:nx, nx : nx + self.n_con]
                else:
                    Rxx_hat_k = Rxx_bar_k
                    Rxc_hat_k = Rxc_bar_k

                #### Save covariance ####
                Rxx_hat_k_inv = solve_triangular(
                    Rxx_hat_k, np.eye(Rxx_hat_k.shape[0]), lower=False
                )
                Pxx_hat_k = Rxx_hat_k_inv @ Rxx_hat_k_inv.T

                # Bookkeeping only: no estimated correction in covariance analysis
                zx_hat_k = zx_bar_k
                dx_hat_k = dx_bar_k

            # Make full posterior covariance in case of consider parameters
            if stoch:
                # The states the filter carries, the others at their shadow
                st = self._stochastic
                dev, P_full, P_full_cons, states, fill = self._history_entry(
                    counter_events,
                    dx_hat_k if self.covariance_analysis is False else None,
                    Pxx_hat_k,
                    # Sensitivity S = -Rxx^-1 Rxc
                    -Rxx_hat_k_inv @ Rxc_hat_k if self.has_consider else None,
                    Pcc_bar_k if self.has_consider else None,
                    live=self._stochastic_live(),
                    shadow_dx=st["shadow_dx"],
                    shadow_var=st["shadow_var"],
                )
                if dev is not None:
                    self.state_deviation_history.append(dev)
                self.covariance_states.append(states)
                self.covariance_fill.append(fill)
            elif self.has_consider:
                Sxc_hat_k = -self._safe_inv(Rxx_hat_k) @ Rxc_hat_k
                Pc_hat_k = Pxx_hat_k + Sxc_hat_k @ Pcc_bar_k @ Sxc_hat_k.T
                Pxc_hat_k = Sxc_hat_k @ Pcc_bar_k
                P_full_cons = self._joint_covariance(
                    self.idx_est, self.idx_con, Pc_hat_k, Pxc_hat_k, Pcc_bar_k
                )
                # no-consider: Pxx and Pcc, uncorrelated
                P_full = self._no_consider_covariance(
                    self.idx_est, self.idx_con, Pxx_hat_k, Pcc_bar_k
                )
            else:
                P_full = Pxx_hat_k

            # Save data for smoothing
            self.bhat_k.append(zx_hat_k)
            self.rhat_k.append(Rxx_hat_k_inv)
            self.posterior_covariance.append(P_full)

            # Store covariance as matrix (not flattened)
            self.covariance_history.append(P_full)
            self.covariance_consider_history.append(
                P_full_cons if self.has_consider else None
            )

            # Iterate (STM_k is None on a structured history: t_k1 is used)
            STM_k1 = STM_k
            t_k1 = current_time
            Rxx_hat_k1 = Rxx_hat_k
            dx_hat_k1 = dx_hat_k
            if self.has_consider:
                Rxc_hat_k1 = Rxc_hat_k
                Pcc_hat_k1 = Pcc_bar_k

            # Record how many steps have been processed
            self.num_processed_steps = k

            # Print progress
            if printOutput:
                epoch = current_time
                progress = (
                    (epoch - measurement_times[0])
                    / (measurement_times[-1] - measurement_times[0])
                    * 100
                )
                trace_P = np.trace(P_full)
                mean_sigma = float(np.mean(sigmas)) if self.update_flag else np.nan

                if self.covariance_analysis is True:
                    self._print_epoch(epoch, progress, {"tr(P)": trace_P, "⟨σ⟩": mean_sigma})
                else:
                    norm_prefit = np.linalg.norm(residuals)
                    norm_postfit = np.linalg.norm(postfit)

                    self._print_epoch(epoch, progress, {
                        "‖prefit‖": norm_prefit,
                        "‖postfit‖": norm_postfit,
                        "tr(P)": trace_P,
                        "⟨σ⟩": mean_sigma,
                    })

            # Step record for the backward smoother. Phi, Psi, Phi_c and the
            # noise rows map from the previous step in its leg's partition; at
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
                    noise=noise,
                    Rxx_hat=Rxx_hat_k,
                    Rxc_hat=Rxc_hat_k if self.has_consider else None,
                    zx_hat=zx_hat_k,
                    Pcc=Pcc_bar_k if self.has_consider else None,
                    dx_hat=dx_hat_k if self.covariance_analysis is False else None,
                    # Stochastic batches: the states carried, the step's record
                    live=self._stochastic_live() if stoch else None,
                    stochastic=stoch_record if stoch else None,
                )
            )

            # Reset flags after node
            if self.flag_node:
                self.flag_node = False
                self.update_flag = True

        # Reformat postfit residuals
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

        # Return SolutionOD object
        return SolutionOD(self)

    def _smoother(self, printOutput: bool = True) -> SolutionOD:
        """
        SRIF backward smoother (Bierman's square-root information smoother).

        Must be called after :meth:`compute`. Runs one backward pass over the
        step records the forward pass leaves, carrying the smoothed
        square-root information array :math:`[\\tilde{R}\\ \\tilde{R}_c\\ |\\ \\tilde{b}]`
        from the last epoch, where it is the filter's, down to the first.
        Considered states and sequence trajectories are supported.

        Each step substitutes the dynamics
        :math:`x_{k+1} = \\Phi x_k + \\Psi c_k + \\Gamma u_k`,
        :math:`c_{k+1} = \\Phi_c c_k` into the smoothed information at
        :math:`k+1` and into the noise rows
        :math:`[R_u\\ R_{ux}\\ R_{uc}\\ |\\ b_u]` the forward time update left,

        .. math::

            \\begin{bmatrix}
                R_u + R_{ux}\\Gamma & R_{ux}\\Phi & R_{ux}\\Psi + R_{uc}\\Phi_c & b_u \\\\
                \\tilde{R}\\Gamma & \\tilde{R}\\Phi & \\tilde{R}\\Psi + \\tilde{R}_c\\Phi_c & \\tilde{b}
            \\end{bmatrix}
            \\xrightarrow{\\text{QR}}
            \\begin{bmatrix}
                * & * & * & * \\\\
                0 & \\tilde{R}_k & \\tilde{R}_{c,k} & \\tilde{b}_k
            \\end{bmatrix},

        and keeps the rows that do not involve the noise. Without process
        noise the first block row and column drop out. The smoothed solution
        is

        .. math::

            \\tilde{x}_k = \\tilde{R}_k^{-1} \\tilde{b}_k, \\quad
            \\tilde{P}_k = \\tilde{R}_k^{-1} \\tilde{R}_k^{-T}, \\quad
            \\tilde{S}_k = -\\tilde{R}_k^{-1} \\tilde{R}_{c,k},

        with the consider covariance
        :math:`\\tilde{P}_k + \\tilde{S}_k P_{cc,k} \\tilde{S}_k^T`.

        At an event epoch of a sequence the smoothed information, after the
        new leg's burn, is taken back across the burn and the node in
        square-root information form (:meth:`_smoother_information_node_back`),
        with the considered states, if any, as columns of the joint array. The
        states the new leg dropped are recovered from the forward information
        at the node.

        The array is never turned into a covariance on the way:
        :math:`\\tilde{R}_c` takes the same orthogonal transformations as
        :math:`\\tilde{R}`, and the covariance and sensitivity are formed only
        for the output, at each epoch.

        A covariance analysis has no information vector: the array
        :math:`[\\tilde{R}\\ \\tilde{R}_c]` alone is carried, since its
        transformations do not depend on :math:`\\tilde{b}`, and only the
        covariances and sensitivities are smoothed.

        Parameters
        ----------
        printOutput : bool, optional
            Print per-epoch progress showing pre-fit, post-filter, and
            post-smoother residual norms and covariance trace. Defaults to
            ``True``.

        Returns
        -------
        SolutionOD
            Solution object with ``deviation_smooth``, ``covariance_smooth``
            (and ``covariance_consider_smooth`` with considered states), and
            ``postfits_smoother`` populated; after a covariance analysis
            ``covariance_smooth`` (and ``covariance_consider_smooth``) alone.
        """
        if printOutput:
            Verbosity.heading("SRIF: backward smoothing")

        steps = self._smoother_steps
        T = len(steps)
        last = steps[-1]
        R, Rc = last["Rxx_hat"], last["Rxc_hat"]
        b = None if self.covariance_analysis else last["zx_hat"]
        smoothed = [None] * T
        smoothed[-1] = self._information_solution(R, Rc, b)
        stoch = last.get("stochastic") is not None

        # Backward pass
        for k in range(T - 2, -1, -1):
            nxt = steps[k + 1]
            if stoch:
                # Own step: starred rows, node, entering batches
                R, Rc, b = self._stochastic_information_back(k, nxt, steps[k], R, Rc, b)
                smoothed[k] = self._information_solution(R, Rc, b)
                continue
            if nxt["node"]:
                R, Rc, b = self._smoother_information_node_back(nxt, R, Rc, b)
            R, Rc, b = self._smoother_information_step(nxt, R, Rc, b)
            smoothed[k] = self._information_solution(R, Rc, b)

        if stoch:
            # The step into the first epoch, from the a priori: it recovers
            # the batches that entered or left on it
            self._stochastic_information_back(
                -1, steps[0], self._smoother_initial, R, Rc, b
            )

        self._store_smoothed_history(steps, smoothed, printOutput)

        # Return SolutionOD object (it will extract smoothed data)
        return SolutionOD(self)

    @staticmethod
    def _information_marginal(R: np.ndarray, Rc, z, keep):
        """
        The square-root information array ``[R Rc | z]`` of the states at
        positions ``keep`` (ascending), the others marginalised out
        (:meth:`UtilsOD.sqrt_information_eliminate`).

        Returns
        -------
        tuple
            ``(R, Rc, z)`` of the kept states, ``R`` upper triangular, ``Rc``
            and ``z`` ``None`` when they were.
        """
        # Further columns [Rc z], whichever are present
        columns = [c for c in (Rc, None if z is None else np.reshape(z, (-1, 1))) if c is not None]
        # Eliminate the complement of keep; the starred rows are discarded
        _, _, R_k, C_k = UtilsOD.sqrt_information_eliminate(
            R,
            np.hstack(columns) if columns else None,
            np.setdiff1d(np.arange(R.shape[1]), keep),
        )
        nc = 0 if Rc is None else Rc.shape[1]
        return (
            R_k,
            None if Rc is None else C_k[:, :nc],
            None if z is None else C_k[:, nc : nc + 1],
        )

    def _stochastic_information_back(self, k: int, nxt: dict, rec: dict, R, Rc, b):
        """
        One step of the square-root information smoother from timeline
        epoch ``k + 1`` back to ``k`` with stochastic batches (see
        :attr:`FilterSettings.stochastic_batches`).

        Forward, the step added the batches entering over it with their a
        priori rows, mapped the union and took the batches whose window
        ended out with a QR, keeping their rows (Bierman 1977, eq.
        VII.3.6, the starred rows). Backward, those rows on top of the
        smoothed array of the states kept are the smoothed array of the
        union (Bierman, ch. X); it goes back through the step
        (:meth:`_smoother_information_step`), and the batches that entered
        over it, which the filter did not carry at :math:`t_k`, are
        marginalised out. The smoothed values of the batches at their
        window's start and end are kept for the histories. Across a node
        the array of the new leg first goes back across the burn and the node
        (:meth:`_smoother_information_node_back`), its other states at their
        shadow.

        Parameters
        ----------
        k : int
            Timeline index of the earlier epoch; -1 for the a priori epoch
            before the first one.
        nxt, rec : dict
            Smoother records of epochs ``k + 1`` and ``k`` (``rec`` the a
            priori record for ``k = -1``).
        R, Rc, b : numpy.ndarray or None
            Smoothed array of the states the filter carried at ``k + 1``.

        Returns
        -------
        tuple
            ``(R, Rc, b)`` of the states it carried at ``k``.
        """
        st = self._stochastic
        sr = nxt["stochastic"]
        union, p_enter, p_drop = sr["union"], sr["p_enter"], sr["p_drop"]
        keep = np.setdiff1d(np.arange(union.size), p_drop)
        if nxt["node"]:
            # New leg's full array (others at 1/sigma rows), back across the
            # burn and node, then marginalised to the old leg's kept states
            n_new = sr["shadow_var"].size
            live_new = nxt["live"]
            excluded = np.setdiff1d(np.arange(n_new), live_new)
            R_full = np.zeros((n_new, n_new))
            R_full[np.ix_(live_new, live_new)] = R
            R_full[excluded, excluded] = 1.0 / np.sqrt(sr["shadow_var"][excluded])
            if Rc is not None:
                Rc = self._stochastic_expand(Rc, live_new, n_new, "sens")
            if b is not None:
                # Information vector from the deviation, shadow included
                x_full = self._stochastic_expand(
                    solve_triangular(R, b, lower=False), live_new, n_new, "vec", sr["shadow_dx"]
                )
                b = R_full @ x_full
            R, Rc, b = self._smoother_information_node_back(nxt, R_full, Rc, b)
            R, Rc, b = self._information_marginal(R, Rc, b, union[keep])

        # The batches that left at k + 1: their rows of the forward QR on top
        # of the smoothed array of the kept states, in the union's order
        if p_drop.size:
            nd, nk = p_drop.size, keep.size
            nc = 0 if Rc is None else Rc.shape[1]
            star, star_columns = sr["star"], sr["star_columns"]
            # Stack [[R*_d R*_dk C*], [0 R_k C_k]], upper triangular in [d, k] order
            top = [star[:, p_drop], star[:, keep]]
            bottom = [np.zeros((nk, nd)), R]
            if Rc is not None:
                top.append(star_columns[:, :nc])
                bottom.append(Rc)
            if b is not None:
                top.append(star_columns[:, -1:])
                bottom.append(b)
            A = np.vstack((np.hstack(top), np.hstack(bottom)))
            # Values at the end of their window, from the array in [d, k]
            # order (triangular there)
            x_dk, P_dk, S_dk = self._information_solution(
                A[:, : nd + nk],
                None if Rc is None else A[:, nd + nk : nd + nk + nc],
                None if b is None else A[:, -1:],
            )
            for j, key in enumerate(sr["drop_keys"]):
                st["smooth_end"][key] = self._stochastic_smoothed_value(
                    j, x_dk, P_dk, S_dk, rec["Pcc"], rec["leg"]
                )
            # Columns back to the union's order
            R = np.zeros((nd + nk, union.size))
            R[:, p_drop] = A[:, :nd]
            R[:, keep] = A[:, nd : nd + nk]
            Rc = None if Rc is None else A[:, nd + nk : nd + nk + nc]
            b = None if b is None else A[:, -1:]

        # Back through the step on the union
        R, Rc, b = self._smoother_information_step(nxt, R, Rc, b)

        # The batches that entered over the step: their smoothed value before
        # their window, then out of the state
        if p_enter.size:
            x_u, P_u, S_u = self._information_solution(R, Rc, b)
            for j, key in enumerate(sr["enter_keys"]):
                st["smooth_start"][key] = self._stochastic_smoothed_value(
                    p_enter[j], x_u, P_u, S_u, rec["Pcc"], rec["leg"]
                )
            # Marginalise to the states carried at k
            p_live = np.searchsorted(union, rec["live"])
            R, Rc, b = self._information_marginal(R, Rc, b, p_live)
        return R, Rc, b

    @staticmethod
    def _information_solution(R: np.ndarray, Rc, b):
        """
        Solution of a square-root information array ``[R Rc | b]``.

        Parameters
        ----------
        R : numpy.ndarray
            Upper-triangular square-root information of the estimated states.
        Rc : numpy.ndarray or None
            Its block on the considered states, ``None`` without them.
        b : numpy.ndarray or None
            Information vector, ``None`` in a covariance analysis.

        Returns
        -------
        deviation : numpy.ndarray or None
            :math:`R^{-1} b`, the estimate for zero considered deviations;
            ``None`` when ``b`` is.
        covariance : numpy.ndarray
            :math:`R^{-1} R^{-T}`, conditional on the considered states.
        sensitivity : numpy.ndarray or None
            :math:`-R^{-1} R_c`, ``None`` without considered states.
        """
        R_inv = solve_triangular(R, np.eye(R.shape[0]), lower=False)
        S = None if Rc is None else -R_inv @ Rc
        return (None if b is None else R_inv @ b), R_inv @ R_inv.T, S

    def _smoother_information_step(self, step: dict, R: np.ndarray, Rc, b):
        """
        One backward step of the square-root information smoother.

        Takes the smoothed array at the epoch of ``step`` to the previous
        epoch through the step's dynamics and, with process noise, its noise
        rows (see :meth:`_smoother`).

        Parameters
        ----------
        step : dict
            Smoother record of the later epoch. Reads ``Phi``, ``Psi``,
            ``Phi_c`` and ``noise``, all in the partition of the leg the
            interval lies on.
        R : numpy.ndarray
            Smoothed square-root information of the estimated states at the
            later epoch, in that partition.
        Rc : numpy.ndarray or None
            Its block on the considered states, ``None`` without them.
        b : numpy.ndarray or None
            Smoothed information vector, ``None`` in a covariance analysis
            (the transformations do not depend on it).

        Returns
        -------
        R, Rc, b : numpy.ndarray
            The smoothed array at the earlier epoch, ``R`` upper triangular,
            ``Rc`` ``None`` without considered states and ``b`` ``None`` when
            it was.
        """
        Phi, Psi, Phi_c = step["Phi"], step["Psi"], step["Phi_c"]
        nx = Phi.shape[1]
        nc = 0 if Rc is None else Rc.shape[1]
        state_rows = [R @ Phi]
        if Rc is not None:
            state_rows.append(R @ Psi + Rc @ Phi_c)
        if b is not None:
            state_rows.append(b)

        if step["noise"] is None:
            _, T = np.linalg.qr(np.hstack(state_rows))
            rows = slice(0, nx)
            first = 0
        else:
            Ru, Rux, Ruc, bu, gamma = step["noise"]
            q = Ru.shape[0]
            noise_rows = [Ru + Rux @ gamma, Rux @ Phi]
            if Rc is not None:
                noise_rows.append(Rux @ Psi + Ruc @ Phi_c)
            if b is not None:
                noise_rows.append(bu)
            _, T = np.linalg.qr(
                np.vstack((np.hstack(noise_rows), np.hstack([R @ gamma] + state_rows)))
            )
            rows = slice(q, q + nx)
            first = q

        cols = first + nx
        R = T[rows, first:cols]
        Rc = None if Rc is None else T[rows, cols : cols + nc]
        b = None if b is None else T[rows, cols + nc : cols + nc + 1]
        return R, Rc, b

    def _joint_information(self, idx_est, idx_con, R: np.ndarray, Rc, Pcc, b=None):
        """
        Joint square-root information array of the estimated and considered states.

        The Schmidt filter carries the information of the estimated states
        conditional on the considered ones, :math:`[R\\ R_c\\ |\\ b]`, and
        the covariance :math:`P_{cc}` of the considered states, which carry no
        deviation. Together they form the array

        .. math::

            \\begin{bmatrix} R & R_c & b \\\\ 0 & R_{cc} & 0 \\end{bmatrix},
            \\qquad R_{cc}^T R_{cc} = P_{cc}^{-1},

        of the joint covariance
        :math:`[[P' + S P_{cc} S^T,\\ S P_{cc}], [P_{cc} S^T,\\ P_{cc}]]`,
        :math:`P' = R^{-1} R^{-T}`, :math:`S = -R^{-1} R_c`.

        Parameters
        ----------
        idx_est, idx_con : numpy.ndarray
            Indices of the estimated and considered states in the leg's full
            state definition (see :meth:`_partition_indices`).
        R : numpy.ndarray
            ``(n_est, n_est)`` square-root information of the estimated
            states; it need not be triangular.
        Rc : numpy.ndarray or None
            ``(n_est, n_con)`` block on the considered states, ``None``
            without them.
        Pcc : numpy.ndarray or None
            ``(n_con, n_con)`` covariance of the considered states, ``None``
            without them.
        b : numpy.ndarray, optional
            Information vector of the estimated states. Omitted (covariance
            analysis), the array has no last column.

        Returns
        -------
        numpy.ndarray
            ``(n, n)``, or ``(n, n + 1)`` with ``b``, with the columns in the
            order of the full state definition: the estimated states' rows
            first, then those of the considered states.
        """
        nx, nc = len(idx_est), len(idx_con)
        n_full = nx + nc
        A = np.zeros((n_full, n_full + (b is not None)))
        A[:nx, idx_est] = R
        if nc:
            A[:nx, idx_con] = Rc
            A[nx:, idx_con] = self._sqrt_info_matrix(np.asarray(Pcc, dtype=float))
        if b is not None:
            A[:nx, n_full:] = np.asarray(b, dtype=float).reshape(-1, 1)
        return A

    def _smoother_information_node_back(self, step: dict, R: np.ndarray, Rc, b):
        """
        Carry the smoothed square-root information backward across a node.

        The smoothed array of leg ``e = step["leg"]`` at the node, after the
        leg's burn, is completed into the joint array of its estimated and
        considered states (:meth:`_joint_information`). It is taken back
        across the burn, :math:`A\\, \\Phi_{burn}`, and the node
        (:meth:`_map_information_back_across_node`, which marginalises the
        states augmented at the node and recovers those the new leg dropped
        from the forward joint information at the node). A QR factorisation
        with the estimated states of leg ``e - 1`` first splits the result
        again: its leading rows are the array :math:`[\\tilde{R}\\
        \\tilde{R}_c\\ |\\ \\tilde{b}]` of those states, conditional on
        the considered ones, and the trailing rows, the information on the
        considered states alone, are left out, as the Schmidt filter does not
        update them (their covariance is the forward one of leg ``e - 1``).

        Each step is an orthogonal transformation or a change of variables of
        the array, so the solution never passes through a covariance. Without
        considered states on either side of the node this is the plain
        crossing of :meth:`_map_information_back_across_node`.

        Parameters
        ----------
        step : dict
            Smoother record of the node epoch, the first epoch of leg
            ``step["leg"]``. Reads ``leg``, ``STM`` (the new leg's first STM,
            i.e. its burn) and, with considered states, ``Pcc``.
        R : numpy.ndarray
            Smoothed square-root information of the estimated states at the
            node, after the burn, in that leg's partition.
        Rc : numpy.ndarray or None
            Its block on the considered states, ``None`` without them.
        b : numpy.ndarray or None
            Smoothed information vector, ``None`` in a covariance analysis.

        Returns
        -------
        R, Rc, b : numpy.ndarray
            The array at the node in the previous leg's partition, ``R`` upper
            triangular, ``Rc`` ``None`` when that leg has no considered states
            and ``b`` ``None`` when it was.
        """
        leg = step["leg"]
        idx_est, idx_con, n_full = self._partition_indices(
            self._leg_state_definition(leg)
        )
        A = self._joint_information(
            idx_est, idx_con, R, Rc, step["Pcc"] if idx_con.size else None, b
        )
        R_full, z = self._map_information_back_across_node(
            leg,
            A[:, :n_full] @ step["STM"],
            None if b is None else A[:, n_full:],
            None if b is None else self._node_deviations[leg - 1],
            self._node_informations[leg - 1],
        )

        # Split in the previous leg's partition
        idx_est, idx_con, _n = self._partition_indices(
            self._leg_state_definition(leg - 1)
        )
        if idx_con.size == 0:
            return R_full, None, z
        nx, nc = idx_est.size, idx_con.size
        z_col = [] if z is None else [z]
        _, T = np.linalg.qr(np.hstack([R_full[:, idx_est], R_full[:, idx_con]] + z_col))
        b = None if z is None else T[:nx, nx + nc : nx + nc + 1]
        return T[:nx, :nx], T[:nx, nx : nx + nc], b
