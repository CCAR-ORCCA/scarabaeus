# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np
from scarabaeus import CovarianceMatrix, ProcessNoise, Units

# --------------------#
#  Class Definition  #
# --------------------#


class StateNoiseCompensation(ProcessNoise):
    """ State Noise Compensation (SNC) process noise model.

    Implements the SNC approach for modeling unmodeled accelerations in spacecraft
    dynamics. The unmodeled acceleration is a white noise, whose discrete-time
    covariance is integrated exactly over each timeline interval, particularly
    effective for atmospheric drag, solar radiation pressure variations, and
    other unmodeled forces.

    **Process noise model**

    The unmodeled acceleration is a zero-mean white noise,

    .. math::

        \\mathbf{a}(t) = \\mathbf{w}(t), \\qquad
        E\\left[\\mathbf{w}(t)\\,\\mathbf{w}(\\tau)^T\\right] =
            \\mathbf{Q}_c\\,\\delta(t - \\tau)

    where :math:`\\mathbf{Q}_c` (3, 3) is its power spectral density, of
    dimension length²/time³ (standard deviations of length/time^1.5):
    :math:`\\sigma^2` is the velocity variance the acceleration builds up per
    unit time along its axis.

    **Discretization**

    Over :math:`\\Delta t = t_{k+1} - t_k`, approximating the motion as
    rectilinear over the step, the white noise accumulates in the position and
    velocity a covariance

    .. math::

        \\mathbf{Q}_k = \\int_0^{\\Delta t}
            \\begin{bmatrix} s\\,\\mathbf{I}_3 \\\\ \\mathbf{I}_3 \\end{bmatrix}
            \\mathbf{Q}_c
            \\begin{bmatrix} s\\,\\mathbf{I}_3 & \\mathbf{I}_3 \\end{bmatrix} ds
        = \\begin{bmatrix}
            \\frac{\\Delta t^3}{3} & \\frac{\\Delta t^2}{2} \\\\[2pt]
            \\frac{\\Delta t^2}{2} & \\Delta t
          \\end{bmatrix} \\otimes \\mathbf{Q}_c

    which depends only on the length of the interval: an interval split in two
    by a timeline epoch accumulates the same noise, so the noise does not
    depend on how densely the measurements sample the arc. It is factored as
    :math:`\\mathbf{Q}_k = \\mathbf{\\Gamma}_k\\,\\mathbf{\\Gamma}_k^T` with

    .. math::

        \\mathbf{\\Gamma}_k = \\sqrt{\\Delta t}
            \\begin{bmatrix}
                \\frac{\\Delta t}{\\sqrt{3}} & 0 \\\\[2pt]
                \\frac{\\sqrt{3}}{2} & \\frac{1}{2}
            \\end{bmatrix} \\otimes \\mathbf{L}_c, \\qquad
        \\mathbf{L}_c\\,\\mathbf{L}_c^T = \\mathbf{Q}_c

    the (6, 6) gamma matrix of a unit-covariance input, which the SRIF adds
    in full whatever the rank of :math:`\\mathbf{Q}_c`. The row/column
    partition is :math:`(\\mathbf{r},\\, \\mathbf{v})`; every other state, such
    as a static parameter :math:`\\mathbf{p}`, receives no process noise. The
    position variance grows as :math:`\\Delta t^3`, so across long data gaps
    :math:`\\Delta t` should be capped with ``max_interval``.

    **Covariance propagation**

    At each time step the propagated covariance is augmented by the discrete
    process noise:

    .. math::

        \\bar{\\mathbf{P}}_{k+1} =
            \\mathbf{\\Phi}_{k+1,k}\\,\\mathbf{P}_k\\,\\mathbf{\\Phi}_{k+1,k}^T
            + \\mathbf{Q}_k

    where :math:`\\mathbf{\\Phi}_{k+1,k}` is the state transition matrix and
    :math:`\\mathbf{Q}_k` captures the uncertainty growth from the unmodeled
    acceleration over :math:`[t_k, t_{k+1}]`.

    Parameters
    ----------
    continuous_time_covariance : CovarianceMatrix
        Power spectral density :math:`\\mathbf{Q}_c` of the unmodeled
        acceleration, in the RTN frame or in any SPICE frame, inertial
        (e.g. ``'J2000'``) or body-fixed (e.g. ``'IAU_MARS'``), rotated to the
        propagation frame at each interval (see
        :meth:`~scarabaeus.ProcessNoise._continuous_time_covariances`). Its
        entries are
        ArrayWUnits of dimension length²/time³ (standard deviations of
        length/time^1.5, e.g. ``ArrayWUnits(sigma, km * sec**-1.5)``).
    state_definition : optional
        State vector definition. Defaults to None.
    sequence_definition : optional
        Sequence definition for multi-leg trajectories. Defaults to None.
    max_interval : ArrayWUnits, optional
        Longest interval the noise is accumulated over, a time in any units;
        a longer one, such as a data gap, receives the noise of one this long
        (see :meth:`~scarabaeus.ProcessNoise._noise_intervals`). Defaults to
        ``None``, no limit.
    body : Body or int, optional
        Body whose position and velocity the noise drives, or its SPICE ID.
        Defaults to ``None``, the owner of the first position in the state.

    See Also
    --------
    scarabaeus.DynamicalModelCompensation : Exponentially-correlated DMC variant.
    scarabaeus.ProcessNoise : Abstract base class.
    scarabaeus.ProcessNoiseSettings : Configuration object consumed by the filter.

    Notes
    -----
    The noise drives the position and velocity of ``body`` wherever they sit
    in the state; every other state, of that body or another, receives none.

    Dynamic components must be position or velocity, and must precede static
    components in the state vector.

    References
    ----------
    .. [1] Tapley, B. D., Schutz, B. E., & Born, G. H. (2004). *Statistical Orbit
       Determination*. Elsevier Academic Press. ISBN 978-0-12-683630-1.
    """

    # Units the spectral density is converted to: the filters propagate
    # positions in km and time in seconds
    _covariance_units = Units.get_units("km") ** 2 * Units.get_units("sec") ** -3
    _covariance_dimension = "length^2/time^3"
    _covariance_meaning = "the power spectral density of the unmodeled acceleration"

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        continuous_time_covariance: CovarianceMatrix,
        state_definition=None,
        sequence_definition=None,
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

    # ----------------#
    # region Methods #
    # ----------------#
    def _compute_discrete_time_covariances(
        self, epochs: list, reference_state=None, propagation_frame=None
    ) -> None:
        """
        Compute discrete-time process noise covariances using SNC model.

        Integrates the white-noise acceleration exactly over each timeline
        interval (see the class description): with :math:`\\Delta t` the
        interval length cut to ``max_interval``,

        .. math::

            \\mathbf{Q}_k = \\mathbf{\\Gamma}_k\\,\\mathbf{\\Gamma}_k^T =
                \\begin{bmatrix}
                    \\Delta t^3/3 & \\Delta t^2/2 \\\\
                    \\Delta t^2/2 & \\Delta t
                \\end{bmatrix} \\otimes \\mathbf{Q}_c

        Both are stored for the position/velocity block only; :meth:`gamma_at`
        and :meth:`covariance_at` size them for the state they are added to.

        Parameters
        ----------
        epochs : list
            Filtering timeline (measurement and sequence event epochs) the
            filters index the process noise by.
        reference_state : callable, optional
            Reference ``(positions, velocities)`` at an array of epochs, which
            an RTN spectral density is rotated along (see
            :meth:`~scarabaeus.ProcessNoise._continuous_time_covariances`).
            Defaults to ``None``.
        propagation_frame : callable, optional
            Names of the SPICE frames the reference trajectory is propagated
            in at an array of epochs, which a spectral density given in another
            SPICE frame is rotated into (see
            :meth:`~scarabaeus.ProcessNoise._continuous_time_covariances`).
            Defaults to ``None``, the frame of the spectral density.

        Returns
        -------
        None
        """
        # Spectral density over each interval, in the propagation frame
        Q_tilde = self._continuous_time_covariances(
            epochs, reference_state, propagation_frame
        )
        # Interval lengths, cut to max_interval
        intervals = self._noise_intervals(epochs)
        discrete_time_process_covariances = []
        gamma_matrices = []

        # Loop over timeline epochs; the first has no interval, so its
        # length is zero and so is its noise
        for k in range(len(epochs)):
            gamma_posvel = np.kron(
                self._construct_gamma_matrix(intervals[k]),
                self._psd_factor(Q_tilde[k]),
            )
            gamma_matrices.append(gamma_posvel)

            # Compute discrete covariance: Q_k = Γ Γ^T
            discrete_time_process_covariances.append(gamma_posvel @ gamma_posvel.T)

        # Store computed values
        self.Q_tilde = Q_tilde
        self.discrete_time_process_covariances = discrete_time_process_covariances
        self.gamma_matrices = gamma_matrices
        self.epochs = np.asarray(epochs, dtype=float)

    @staticmethod
    def _construct_gamma_matrix(dt: float) -> np.ndarray:
        """
        Lower Cholesky factor of the time part of the SNC covariance.

        The position and velocity a unit spectral density accumulates over
        ``dt`` have covariance

        .. math::

            \\begin{bmatrix}
                \\Delta t^3/3 & \\Delta t^2/2 \\\\
                \\Delta t^2/2 & \\Delta t
            \\end{bmatrix} = \\mathbf{L}\\,\\mathbf{L}^T, \\qquad
            \\mathbf{L} = \\sqrt{\\Delta t}
                \\begin{bmatrix}
                    \\Delta t/\\sqrt{3} & 0 \\\\
                    \\sqrt{3}/2 & 1/2
                \\end{bmatrix}

        which the gamma matrix is the Kronecker product of with a factor of
        the spectral density.

        Parameters
        ----------
        dt : float
            Time step, in the seconds of the timeline.

        Returns
        -------
        np.ndarray
            Factor of shape ``(2, 2)``, zero when ``dt`` is.
        """
        return np.sqrt(dt) * np.array(
            [
                [dt / np.sqrt(3.0), 0.0],  # Position row
                [np.sqrt(3.0) / 2.0, 0.5],  # Velocity row
            ]
        )
