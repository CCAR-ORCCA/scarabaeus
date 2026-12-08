# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np
import scipy.linalg as spln
from typing import Optional
from scarabaeus import ArrayWUnits, CovarianceMatrix, ProcessNoise, Units


# --------------------#
#  Class Definition  #
# --------------------#
class DynamicalModelCompensation(ProcessNoise):
    """ Dynamic Model Compensation (DMC) process noise model.

    An alternative to SNC that models process noise through direct augmentation
    of the state vector with stochastic parameters representing unmodeled
    accelerations or forces, allowing their estimation alongside the spacecraft state.

    **Augmented state and dynamics**

    DMC augments the state vector with a stochastic acceleration vector
    :math:`\\mathbf{w} \\in \\mathbb{R}^3`:

    .. math::

        \\mathbf{x}^T = [\\,\\mathbf{r}^T \\quad \\mathbf{v}^T \\quad \\mathbf{w}^T\\,]

    The stochastic acceleration obeys a first-order Gauss-Markov (exponentially
    correlated) process:

    .. math::

        \\dot{\\mathbf{w}} = -\\mathbf{B}\\,\\mathbf{w} + \\mathbf{u}(t)

    where :math:`\\mathbf{B} = \\mathrm{diag}(\\beta_x, \\beta_y, \\beta_z)` contains
    the inverse correlation times (decay rates), and :math:`\\mathbf{u}(t)` is a
    zero-mean white noise of power spectral density :math:`\\mathbf{Q}_u`
    (3, 3),

    .. math::

        \\mathrm{E}\\big[\\mathbf{u}(t)\\,\\mathbf{u}(\\tau)^T\\big]
        = \\mathbf{Q}_u\\,\\delta(t - \\tau)

    of dimension length²/time⁵, the input of the model. Left to itself, the
    acceleration settles to the covariance :math:`\\mathbf{P}_{ss}` that
    solves :math:`\\mathbf{B}\\mathbf{P}_{ss} + \\mathbf{P}_{ss}\\mathbf{B}
    = \\mathbf{Q}_u`, :math:`P_{ss,ij} = Q_{u,ij}/(\\beta_i + \\beta_j)`, a
    natural a priori covariance of the ``a_fogm`` state.

    **Discretization**

    The white input is integrated exactly over each step :math:`\\Delta t`,
    approximating the motion as rectilinear over the step as SNC does, with the
    impulse response of each axis

    .. math::

        h_w(s) = e^{-\\beta s}, \\qquad
        h_v(s) = s\\,\\varphi_1(-\\beta s), \\qquad
        h_r(s) = s^2\\,\\varphi_2(-\\beta s)

    (:math:`\\varphi_1(z) = (e^z - 1)/z`, :math:`\\varphi_2(z) = (\\varphi_1(z)
    - 1)/z`), so that the discrete-time covariance of
    :math:`[\\mathbf{r}, \\mathbf{v}, \\mathbf{w}]` (9, 9) has entries

    .. math::

        Q_{k,(a,i),(b,j)} = Q_{u,ij} \\int_0^{\\Delta t}
            h_a^{(i)}(s)\\,h_b^{(j)}(s)\\,ds, \\qquad a, b \\in \\{r, v, w\\}

    It is full rank, depends only on the length of the interval, so an
    interval split in two by a timeline epoch accumulates the same noise, and
    its :math:`\\mathbf{w}` block is
    :math:`Q_{u,ij}\\,(1 - e^{-(\\beta_i + \\beta_j)\\Delta t})
    /(\\beta_i + \\beta_j)`, the exact discrete update of the Gauss-Markov
    process. On each axis the integrals equal the closed-form DMC covariance
    of [1]_, but are evaluated in the nondimensional time
    :math:`s/\\Delta t` through the exponential of a matrix whose eigenvalues
    are :math:`-\\beta\\Delta t` and zero (see
    :meth:`_unit_gramian`), accurate for any :math:`\\beta\\Delta t`. The
    gamma matrix is a (9, 9) factor,
    :math:`\\mathbf{Q}_k = \\mathbf{\\Gamma}_k\\,\\mathbf{\\Gamma}_k^T`, of a
    unit-covariance input, which the SRIF adds in full.

    **Decay rates**

    The filters discretize the noise with the decay rates the dynamics
    propagate the state with: the ``beta_fogm`` state of ``body`` when there
    is one, else the ``fogm_beta`` of the
    :class:`~scarabaeus.ForceModelTranslation` of that body. They are
    evaluated on each interval and again on every iteration, so an
    estimated decay rate is followed. ``beta`` is used only when no
    reference decay rates are given.

    **Covariance propagation**

    The propagated covariance is augmented identically to SNC:

    .. math::

        \\bar{\\mathbf{P}}_{k+1} =
            \\mathbf{\\Phi}_{k+1,k}\\,\\mathbf{P}_k\\,\\mathbf{\\Phi}_{k+1,k}^T
            + \\mathbf{Q}_k

    where :math:`\\mathbf{\\Phi}_{k+1,k}` is now the STM of the augmented
    :math:`[\\mathbf{r}, \\mathbf{v}, \\mathbf{w}]` system, including the exponential
    decay :math:`e^{-\\mathbf{B}\\Delta t}` in the :math:`\\mathbf{w}` partition.

    **Comparison with SNC**

    Unlike SNC, which treats the unmodeled acceleration as a white noise,
    uncorrelated in time, DMC retains memory of the stochastic acceleration
    across epochs via the exponential decay :math:`e^{-\\mathbf{B}\\Delta t}`.
    As :math:`\\beta \\to \\infty` (very short correlation time) with
    :math:`\\mathbf{B}^{-1}\\mathbf{Q}_u\\mathbf{B}^{-1}` held fixed, DMC
    approaches SNC of that spectral density; as :math:`\\beta \\to 0`
    (long correlation time) the stochastic acceleration becomes a random walk
    driven by :math:`\\mathbf{Q}_u`.

    Parameters
    ----------
    continuous_time_covariance : CovarianceMatrix
        Power spectral density :math:`\\mathbf{Q}_u` of the white noise
        driving the stochastic acceleration, in the RTN frame or in any SPICE
        frame, inertial (e.g. ``'J2000'``) or body-fixed (e.g.
        ``'IAU_MARS'``), rotated to the propagation frame at each interval (see
        :meth:`~scarabaeus.ProcessNoise._continuous_time_covariances`). Its
        entries are ArrayWUnits of dimension length²/time⁵ (standard
        deviations of length/time^2.5, e.g.
        ``ArrayWUnits(sigma, km * sec**-2.5)``).
    state_definition : optional
        State vector definition. Defaults to None.
    sequence_definition : optional
        Sequence definition for multi-leg trajectories. Defaults to None.
    beta : ArrayWUnits, optional
        Decay rates (inverse correlation times) of the Gauss-Markov process,
        of dimension 1/time: a scalar (isotropic) or a 3-element vector for
        the x, y, z components. Used only when
        :meth:`_compute_discrete_time_covariances` is given no reference
        decay rates, which the filters always give. Defaults to ``None``.
    max_interval : ArrayWUnits, optional
        Longest interval the noise is accumulated over, a time in any units;
        a longer one, such as a data gap, receives the noise of one this long
        (see :meth:`~scarabaeus.ProcessNoise._noise_intervals`). Defaults to
        ``None``, no limit.
    body : Body or int, optional
        Body whose position, velocity and ``a_fogm`` the noise drives, or its
        SPICE ID. Defaults to ``None``, the owner of the first position in
        the state.

    Raises
    ------
    DynamicalModelCompensation.BetaUnitsError
        If ``beta`` is not an ArrayWUnits of dimension 1/time.
    DynamicalModelCompensation.BetaSizeError
        If ``beta`` is neither a scalar nor a 3-element vector.
    DynamicalModelCompensation.NonPositiveBetaError
        If a component of ``beta`` is not strictly positive.

    See Also
    --------
    scarabaeus.StateNoiseCompensation : Simpler piecewise-constant SNC variant.
    scarabaeus.ProcessNoise : Abstract base class.
    scarabaeus.ProcessNoiseSettings : Configuration object consumed by the filter.

    Notes
    -----
    The noise drives the position, velocity and ``a_fogm`` of ``body``
    wherever they sit in the state; every other state, of that body or
    another, receives none.

    References
    ----------
    .. [1] Tapley, B. D., Schutz, B. E., & Born, G. H. (2004). *Statistical Orbit
       Determination*. Elsevier Academic Press. ISBN 978-0-12-683630-1.
    """

    # ------------------#
    # region   Errors  #
    # ------------------#
    class MissingBetaError(ValueError):
        """Raised when the noise is discretized with neither reference decay
        rates nor a ``beta`` given to the constructor."""

    class BetaUnitsError(ValueError):
        """Raised when ``beta`` is not given as a rate, an ArrayWUnits of
        dimension 1/time."""

    class BetaSizeError(ValueError):
        """Raised when ``beta`` is neither a scalar nor a 3-element vector."""

    class NonPositiveBetaError(ValueError):
        """Raised when a component of ``beta`` is not strictly positive."""

    # endregion Errors #
    # ------------------#

    # The Gauss-Markov acceleration is driven along with the position and
    # velocity
    _noise_states = ("position", "velocity", "a_fogm")

    # Units the spectral density is converted to: the filters propagate
    # positions in km and time in seconds
    _covariance_units = Units.get_units("km") ** 2 * Units.get_units("sec") ** -5
    _covariance_dimension = "length^2/time^5"
    _covariance_meaning = (
        "the power spectral density of the white noise driving the "
        "Gauss-Markov acceleration"
    )

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        continuous_time_covariance: CovarianceMatrix,
        state_definition=None,
        sequence_definition=None,
        beta: Optional[np.ndarray] = None,
        max_interval=None,
        body=None,
    ):
        super().__init__(
            continuous_time_covariance,
            state_definition,
            sequence_definition,
            max_interval,
            body,
        )

        # Validate beta if provided, in the inverse seconds of the timeline;
        # the filters take it from the dynamics
        self.beta = None
        if beta is not None:
            if not isinstance(beta, ArrayWUnits):
                raise self.BetaUnitsError(
                    "The DMC decay rates are rates: give them with units, as "
                    f"ArrayWUnits of dimension 1/time, not {beta!r}."
                )
            try:
                beta = ArrayWUnits.values_in(
                    beta, Units.get_units("sec") ** -1
                ).reshape(-1)
            except ValueError as error:
                raise self.BetaUnitsError(
                    f"The DMC decay rates are rates, of dimension 1/time: {error}"
                ) from error
            if beta.size == 1:
                # isotropic case
                beta = np.repeat(beta, 3)
            elif beta.size != 3:
                raise self.BetaSizeError(
                    "Beta must be either a scalar or a 3-element vector."
                )
            if not np.all(beta > 0):
                raise self.NonPositiveBetaError(
                    "All beta components must be strictly positive."
                )
            self.beta = beta

    # ----------------#
    # region Methods #
    # ----------------#
    def _compute_discrete_time_covariances(
        self,
        epochs: list,
        reference_state=None,
        reference_beta=None,
        reference_frame=None,
        propagation_frame=None,
    ) -> None:
        """
        Compute discrete-time process noise covariances using DMC model.

        For DMC, the process noise applies to augmented stochastic parameters
        following a first-order Gauss-Markov process with time-constant matrix B,
        integrated exactly over each interval (see the class description and
        :meth:`_construct_gamma_matrix_dmc`). Each interval is cut to
        ``max_interval``, as in
        :meth:`~scarabaeus.ProcessNoise._noise_intervals`; the
        :math:`\\mathbf{w}` block levels off by itself, at
        :math:`\\mathbf{P}_{ss}`, but the position and velocity blocks do not.
        Covariances and gamma matrices are stored for the
        ``[position, velocity, a_fogm]`` block of :attr:`body` only;
        :meth:`gamma_at` and :meth:`covariance_at` place them in the state
        they are added to.

        When the Gauss-Markov acceleration is expressed in a frame other than
        the propagation one (RTN or body-fixed), its components are
        :math:`\\mathbf w = \\mathbf T^T \\mathbf w_{\\mathrm{in}}` and it
        drives the translational state through :math:`\\mathbf T \\mathbf w`.
        The spectral density of its input in that frame is
        :math:`\\mathbf T^T \\mathbf Q_u \\mathbf T`, the one the decay
        rates of its axes act on, and the position and velocity rows of the
        gamma matrix are rotated by :math:`\\mathbf T`, held at its value at
        the interval's :meth:`~scarabaeus.ProcessNoise._noise_epochs` entry.

        Parameters
        ----------
        epochs : list
            Filtering timeline (measurement and sequence event epochs) the
            filters index the process noise by.
        reference_state : callable, optional
            Reference ``(positions, velocities)`` at an array of epochs, which
            an RTN covariance is rotated along (see
            :meth:`~scarabaeus.ProcessNoise._continuous_time_covariances`).
            Defaults to ``None``.
        reference_beta : callable, optional
            Decay rates the dynamics use at an array of epochs, of shape
            ``(len(epochs), 3)``, evaluated at
            :meth:`~scarabaeus.ProcessNoise._noise_epochs`; not finite on a
            leg that does not carry :attr:`body`, where the noise is zero.
            Defaults to ``None``, which uses ``beta``.
        reference_frame : callable, optional
            Rotation :math:`\\mathbf T` from the frame the Gauss-Markov
            acceleration is expressed in to the propagation frame, at an array
            of epochs, of shape ``(len(epochs), 3, 3)``, evaluated at
            :meth:`~scarabaeus.ProcessNoise._noise_epochs`. Defaults to
            ``None``, the identity: an inertial Gauss-Markov acceleration.
        propagation_frame : callable, optional
            Names of the SPICE frames the reference trajectory is propagated
            in at an array of epochs, which a covariance given in another
            SPICE frame is rotated into (see
            :meth:`~scarabaeus.ProcessNoise._continuous_time_covariances`).
            Defaults to ``None``, the frame of the covariance.

        Returns
        -------
        None

        Raises
        ------
        DynamicalModelCompensation.MissingBetaError
            If neither ``reference_beta`` nor ``beta`` is given.
        """
        epochs = np.asarray(epochs, dtype=float)
        if reference_beta is not None:
            betas = reference_beta(self._noise_epochs(epochs))
        elif self.beta is not None:
            betas = self.beta
        else:
            raise self.MissingBetaError(
                "DMC needs the decay rates of the Gauss-Markov process: give "
                "beta, or let the filter take them from the dynamics."
            )
        betas = np.broadcast_to(np.asarray(betas, dtype=float), (len(epochs), 3))
        rotations = (
            np.asarray(reference_frame(self._noise_epochs(epochs)), dtype=float)
            if reference_frame is not None
            else np.broadcast_to(np.eye(3), (len(epochs), 3, 3))
        )

        # Spectral density over each interval, in the propagation frame
        Q_tilde = self._continuous_time_covariances(
            epochs, reference_state, propagation_frame
        )
        # Interval lengths, cut to max_interval
        intervals = self._noise_intervals(epochs)
        discrete_time_process_covariances = []
        gamma_matrices = []
        # Nondimensional Gramians, shared by the intervals of equal length
        # and decay rates
        gramians = {}

        for k in range(len(epochs)):
            # Gamma for [r, v, a_fogm], zero at the first epoch, which has no
            # interval to accumulate noise over, and over an interval on a
            # leg without the body, which has no decay rates
            if np.all(np.isfinite(betas[k])):
                gamma_local = self._construct_gamma_matrix_dmc(
                    intervals[k], betas[k], Q_tilde[k], rotations[k], gramians
                )
            else:
                gamma_local = np.zeros((9, 9))
            gamma_matrices.append(gamma_local)

            discrete_time_process_covariances.append(gamma_local @ gamma_local.T)

        self.Q_tilde = Q_tilde
        self.discrete_time_process_covariances = discrete_time_process_covariances
        self.gamma_matrices = gamma_matrices
        self.epochs = epochs

    def _construct_gamma_matrix_dmc(
        self,
        dt: float,
        beta: np.ndarray,
        Q_u: np.ndarray,
        T: np.ndarray,
        gramians: Optional[dict] = None,
    ) -> np.ndarray:
        """
        Construct the 9x9 DMC gamma matrix for a given time step.

        In the nondimensional time :math:`\\sigma = s/\\Delta t`, the
        impulse response of each axis is
        :math:`\\mathbf{S}\\,\\tilde{\\mathbf{h}}(\\sigma)` with
        :math:`\\mathbf{S} = \\mathrm{diag}(\\Delta t^2, \\Delta t, 1)` over
        :math:`(r, v, w)`, so the discrete-time covariance in the Gauss-Markov
        frame is

        .. math::

            \\mathbf{Q}_k' = \\Delta t\\,\\mathbf{S}\\,\\tilde{\\mathbf{Q}}\\,
                \\mathbf{S}, \\qquad
            \\tilde{Q}_{(a,i),(b,j)} = Q_{u,ij}\\,
                \\tilde{G}^{ij}_{ab}(\\beta_i\\Delta t, \\beta_j\\Delta t)

        with :math:`\\mathbf{Q}_u` in the Gauss-Markov frame and
        :math:`\\tilde{\\mathbf{G}}^{ij}` from :meth:`_unit_gramian`. The
        factor of :math:`\\tilde{\\mathbf{Q}}`, whose entries are of
        comparable size, gives
        :math:`\\mathbf{\\Gamma}' = \\sqrt{\\Delta t}\\,\\mathbf{S}\\,
        \\tilde{\\mathbf{L}}`, rotated to the propagation frame as
        :math:`\\mathbf{\\Gamma} = \\mathrm{blockdiag}(\\mathbf{T},
        \\mathbf{T}, \\mathbf{I})\\,\\mathbf{\\Gamma}'`.

        Parameters
        ----------
        dt : float
            Interval the noise acts over, in the seconds of the timeline.
        beta : np.ndarray
            Decay rate of each axis of the Gauss-Markov frame over the
            interval, in the inverse seconds of the timeline.
        Q_u : np.ndarray
            Power spectral density, in the propagation frame, of the white
            noise driving the stochastic acceleration, shape ``(3, 3)``, in
            :attr:`_covariance_units`.
        T : np.ndarray
            Rotation from the Gauss-Markov frame to the propagation frame,
            shape ``(3, 3)``.
        gramians : dict, optional
            Cache of :meth:`_unit_gramian` by its arguments, filled in place.
            Defaults to ``None``, no cache.

        Returns
        -------
        np.ndarray
            Gamma matrix of shape ``(9, 9)``, with row blocks
            ``[Gamma_r; Gamma_v; Gamma_w]`` and unit-covariance input.
        """
        if gramians is None:
            gramians = {}
        x = beta * dt
        # Spectral density of the input in the Gauss-Markov frame
        Q_u = T.T @ Q_u @ T

        Q_nondim = np.zeros((9, 9))
        for i in range(3):
            for j in range(3):
                if Q_u[i, j] == 0.0:
                    continue
                key = (x[i], x[j])
                if key not in gramians:
                    gramians[key] = self._unit_gramian(x[i], x[j])
                # Rows a*3 + i, columns b*3 + j of the [r, v, w] state
                Q_nondim[i::3, j::3] = Q_u[i, j] * gramians[key]

        scale = np.repeat([dt**2, dt, 1.0], 3)
        gamma = np.sqrt(dt) * scale[:, None] * self._psd_factor(Q_nondim)
        return spln.block_diag(T, T, np.eye(3)) @ gamma

    @staticmethod
    def _unit_gramian(x_i: float, x_j: float) -> np.ndarray:
        """
        Nondimensional cross-Gramian of two Gauss-Markov axes over a unit
        interval.

        With :math:`\\tilde{\\mathbf{A}}(x) = [[0, 1, 0], [0, 0, 1],
        [0, 0, -x]]` the dynamics of :math:`(r, v, w)` in the time
        :math:`\\sigma = s/\\Delta t` and :math:`\\tilde{\\mathbf{h}}^{(i)}(\\sigma)
        = e^{\\tilde{\\mathbf{A}}(x_i)\\sigma}\\mathbf{e}_w` the impulse
        response of axis :math:`i`,

        .. math::

            \\tilde{\\mathbf{G}}^{ij} = \\int_0^1
                \\tilde{\\mathbf{h}}^{(i)}(\\sigma)\\,
                \\tilde{\\mathbf{h}}^{(j)}(\\sigma)^T d\\sigma

        :math:`\\mathbf{X}(\\sigma) = \\tilde{\\mathbf{h}}^{(i)}
        \\tilde{\\mathbf{h}}^{(j)T}` solves :math:`\\dot{\\mathbf{X}} =
        \\tilde{\\mathbf{A}}_i\\mathbf{X} + \\mathbf{X}\\tilde{\\mathbf{A}}_j^T`
        from :math:`\\mathbf{e}_w\\mathbf{e}_w^T`, so, row-major vectorized,
        the integral is the last column of the exponential of

        .. math::

            \\begin{bmatrix}
                \\tilde{\\mathbf{A}}_i \\otimes \\mathbf{I}_3 +
                \\mathbf{I}_3 \\otimes \\tilde{\\mathbf{A}}_j &
                \\mathrm{vec}(\\mathbf{e}_w\\mathbf{e}_w^T) \\\\
                \\mathbf{0} & 0
            \\end{bmatrix}

        whose eigenvalues, :math:`0`, :math:`-x_i`, :math:`-x_j` and
        :math:`-x_i - x_j`, are not positive, so the exponential is bounded
        and accurate for any :math:`x`. Integrating the dimensional state
        instead, as in Van Loan's method, mixes entries scaled by powers of
        :math:`\\Delta t` and exponentials growing as :math:`e^{\\beta\\Delta
        t}`.

        Parameters
        ----------
        x_i, x_j : float
            Decay rates of the two axes times the interval length.

        Returns
        -------
        np.ndarray
            Gramian of shape ``(3, 3)`` over :math:`(r, v, w)` of axis
            :math:`i` (rows) and :math:`j` (columns).
        """
        def dynamics(x):
            return np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -x]])

        augmented = np.zeros((10, 10))
        augmented[:9, :9] = np.kron(dynamics(x_i), np.eye(3)) + np.kron(
            np.eye(3), dynamics(x_j)
        )
        augmented[8, 9] = 1.0  # vec(e_w e_w^T)
        return spln.expm(augmented)[:9, 9].reshape(3, 3)

    # endregion Methods #
    # -------------------#
