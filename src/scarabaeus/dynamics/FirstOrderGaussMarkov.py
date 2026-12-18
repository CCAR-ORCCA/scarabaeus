# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    ArrayWUnits,
    Units,
    Body,
    EpochArray,
    StateArray,
    Spacecraft,
    Frame,
    DynamicModel,
    DynamicalUtils,
)
import scarabaeus.utils.NumpyWrapper as np


class FirstOrderGaussMarkov(DynamicModel):
    """ Models a first-order exponentially correlated Gauss-Markov acceleration process.

    An empirical acceleration state :math:`\\mathbf{a}_{gm}` is added to the
    equations of motion and evolves according to exponential decay:

    .. math::

        \\dot{\\mathbf{a}}_{gm} = -\\mathbf{B}\\,\\mathbf{a}_{gm}

    where :math:`\\mathbf{B} = \\mathrm{diag}(\\beta_x, \\beta_y, \\beta_z)`
    with :math:`\\beta_i = 1/\\tau_i` being the inverse correlation times.
    The spacecraft translational dynamics become
    :math:`\\ddot{\\mathbf{r}} = \\mathbf{a}_{\\mathrm{other}} +
    \\mathbf T\\,\\mathbf{a}_{gm}`, where :math:`\\mathbf T` rotates the
    frame the components are expressed in (``frame``) into the propagation
    frame.
    The :math:`\\beta_i` can be estimated as static parameters via
    ``("beta_fogm", spice_id)`` state entries.

    In deterministic propagation, without the process noise, this has the
    closed-form solution

    .. math::

        \\mathbf a_{gm}(t) = e^{-\\mathbf B (t - t_0)}\\,\\mathbf a_{gm}(t_0),

    which :class:`~scarabaeus.Propagator` applies to the state and to its rows
    of the state transition matrix instead of integrating them
    (:meth:`_transition`).

    The continuous-time process noise intensity consistent with the stationary
    first-order Gauss-Markov model is:

    .. math::

        q_i = 2 \\, \\beta_i \\, \\sigma_i^2

    where :math:`\\sigma_i^2` is the stationary variance of the corresponding
    acceleration component.

    Parameters
    ----------
    origin : Body
        Propagation origin. ``a_fogm`` and ``beta_fogm`` are read from the
        propagated state at evaluation time.
    spacecraft : Spacecraft
        Spacecraft object associated with the propagated body.
    base_frame : Frame
        Reference frame of the propagator.
    default_beta : ArrayWUnits, optional
        Inverse correlation times :math:`[\\beta_x, \\beta_y, \\beta_z]`, of
        dimension 1/time, one for every axis or one per axis. Used when
        ``beta_fogm`` is not found in the state array. Without it the state
        must carry ``beta_fogm``: the model has no rate of its own.
    frame : str, optional
        Frame the components of :math:`\\mathbf a_{gm}` (and of
        :math:`\\boldsymbol\\beta`) are expressed in: ``"inertial"`` (the
        propagation frame, the default), ``"RTN"`` (radial / along-track /
        cross-track, the RTN triad) or ``"body_fixed"``.
    body_fixed_frame : str or Frame, optional
        Frame the components are expressed in, for ``frame="body_fixed"``
        (for example ``'IAU_BENNU'``).
    relative_body : str or Body, optional
        Body the RTN triad is built about, when that is not the propagation
        origin. Defaults to the propagation origin.

    Raises
    ------
    BetaUnitsError
        If ``default_beta`` is not an ArrayWUnits of dimension 1/time.
    BetaSizeError
        If ``default_beta`` has neither 1 nor 3 components.
    DynamicalUtils.InvalidFrameError
        If ``frame`` is not one of the supported frames.
    DynamicalUtils.MissingBodyFixedFrameError
        If ``frame="body_fixed"`` is requested without ``body_fixed_frame``.

    See Also
    --------
    scarabaeus.StateArray : State vector used to initialize the model.
    scarabaeus.Propagator : Propagator that integrates the augmented state.
    scarabaeus.DynamicModel : Abstract base class for all force model components.
    scarabaeus.PiecewiseFirstOrderGaussMarkov : Batch-segmented variant of this model.

    Notes
    -----
    The state vector must contain entries of the form:

    - ``('a_fogm', 3, 'estimated', 'dynamic', owner, value)``

    Optionally, if the inverse correlation times are themselves estimated:

    - ``('beta_fogm', 3, 'estimated', 'static', owner, value)``

    The Gauss-Markov state lives in the chosen frame: in ``"RTN"`` its three
    components are radial, along-track and cross-track, each with its own
    correlation time, and the decay :math:`e^{-\\mathbf B (t - t_0)}` acts
    on those components. Only the applied acceleration
    :math:`\\mathbf T\\,\\mathbf a_{gm}` is rotated, so
    :math:`\\partial \\mathbf a / \\partial \\mathbf a_{gm} = \\mathbf T`.
    The RTN triad is built from the state, which adds the position and
    velocity partials :meth:`~scarabaeus.DynamicalUtils.frame_partials` returns;
    the inertial and body-fixed rotations depend on the epoch alone.

    The model is linear in :math:`\\mathbf a_{gm}` for fixed :math:`\\mathbf B`.
    If process noise is needed in a filter, this class provides the deterministic
    transition and Jacobians; the user should inject the corresponding process
    noise covariance separately.

    References
    ----------
    .. [1] Maybeck, P. S. (1979). Stochastic Models, Estimation, and Control.
    .. [2] Brown, R. G., & Hwang, P. Y. C. (2012). Introduction to Random Signals and Applied Kalman Filtering.

    Examples
    --------
    .. code-block:: python

        import scarabaeus as scb

        state = [
            ("position", 3, "estimated", "dynamic", sc, [7000, 0, 0]),
            ("velocity", 3, "estimated", "dynamic", sc, [0, 7.5, 0]),
            ("a_fogm", 3, "estimated", "dynamic", sc, [1e-9, 0.0, 0.0]),
            ("beta_fogm", 3, "estimated", "static", sc, [1/3600, 1/3600, 1/3600]),
        ]

        state_vector = scb.StateArray(
            epoch=epochs[0],
            frame="J2000",
            origin=scb.CelestialBody("Earth"),
            state=state,
        )

        gm_model = FirstOrderGaussMarkov(
            origin=state_vector.origin,
            spacecraft=sc,
            base_frame="J2000",
        )
    """

    class BetaUnitsError(ValueError):
        """Raised when the decay rates are not an ArrayWUnits of dimension
        1/time."""

    class BetaSizeError(ValueError):
        """Raised when the decay rates have neither 1 nor 3 components."""

    class MissingBetaError(ValueError):
        """Raised when the decay rates are needed and neither the state
        (``beta_fogm``) nor the model (``default_beta``) gives them."""

    def __init__(
        self,
        origin: Body,
        spacecraft: Spacecraft,
        base_frame: Frame,
        default_beta: ArrayWUnits | None = None,
        frame: str = "inertial",
        body_fixed_frame=None,
        relative_body=None,
    ):
        self._origin = origin
        self._origin_name = self._origin.name
        self._spacecraft = spacecraft
        self._ref_frame = base_frame
        self._frame, self._body_fixed_frame, self._relative_body = (
            DynamicalUtils.resolve_frame(frame, body_fixed_frame, relative_body)
        )
        # Per-epoch SPICE lookups of the frame, kept by DynamicalUtils.
        self._frame_memo = {}

        self._beta_map: dict[int, np.ndarray] = {}
        self._a0_map: dict[int, np.ndarray] = {}

        # Kept internally in inverse seconds, the propagator time axis; None
        # when the rates come from the beta_fogm state
        self._default_beta = (
            self._rates_per_axis(default_beta) if default_beta is not None else None
        )

    @staticmethod
    def _rates_per_axis(beta: ArrayWUnits) -> np.ndarray:
        """
        Read the decay rates as one per axis, in inverse seconds.

        Parameters
        ----------
        beta : ArrayWUnits
            Decay rates, of dimension 1/time, with 1 or 3 components.

        Returns
        -------
        np.ndarray
            Rates ``[beta_x, beta_y, beta_z]`` in inverse seconds.

        Raises
        ------
        BetaUnitsError
            If ``beta`` is not an ArrayWUnits of dimension 1/time.
        BetaSizeError
            If ``beta`` has neither 1 nor 3 components.
        """
        cls = FirstOrderGaussMarkov
        if not isinstance(beta, ArrayWUnits):
            raise cls.BetaUnitsError(
                "The decay rates are rates: give them with units, as an "
                f"ArrayWUnits of dimension 1/time, not {beta!r}."
            )
        try:
            rates = ArrayWUnits.values_in(
                beta, Units.get_units("sec") ** -1
            ).reshape(-1)
        except ValueError as error:
            raise cls.BetaUnitsError(
                f"The decay rates are of dimension 1/time: {error}"
            ) from error
        if rates.size == 1:
            return np.full(3, float(rates[0]))
        if rates.size == 3:
            return np.array(rates, dtype=float)
        raise cls.BetaSizeError(
            f"The decay rates take 1 or 3 components, got {rates.size}."
        )

    @property
    def origin(self) -> Body:
        """Celestial body serving as origin of the state vector."""
        return self._origin

    @property
    def origin_name(self) -> str:
        """Name of the origin body."""
        return self._origin_name

    @property
    def ref_frame(self) -> str:
        """Reference frame used by the model."""
        return self._ref_frame

    @property
    def frame(self) -> str:
        """Frame the Gauss-Markov components are expressed in."""
        return self._frame

    @property
    def body_fixed_frame(self) -> str | None:
        """Body-fixed frame the components are expressed in, if any."""
        return self._body_fixed_frame

    @property
    def relative_body(self) -> str | None:
        """Body the RTN triad is referred to, if any."""
        return self._relative_body

    @property
    def depends_on_velocity(self) -> bool:
        """
        Whether the applied acceleration is a function of velocity.

        True for the RTN frame, whose triad is built from the velocity. The
        force model reads this to decide whether a
        :math:`\\partial \\mathbf a / \\partial \\mathbf v` block is needed.
        """
        return self._frame == "RTN"

    @property
    def default_beta(self) -> ArrayWUnits | None:
        """Decay rates used when ``beta_fogm`` is not in the state, one per
        axis, or ``None`` when the state is the only source."""
        if self._default_beta is None:
            return None
        return ArrayWUnits(self._default_beta, Units.get_units("sec") ** -1)

    def _get_a_fogm(self, current_state: dict, body: Body) -> np.ndarray:
        """
        Resolve the current Gauss-Markov acceleration state for the given body.

        Priority:
        1. current_state[('a_fogm', spice_id)]
        2. cached StateArray value
        3. fallback zeros
        """
        spice_id = getattr(body, "spice_id", None)
        if spice_id is None:
            return np.zeros(3)

        key = ("a_fogm", spice_id)
        if key in current_state:
            val = current_state[key]
            return np.atleast_1d(val.values if hasattr(val, "values") else val).astype(
                float
            )[:3]

        if spice_id in self._a0_map:
            return self._a0_map[spice_id]

        return np.zeros(3)

    def _get_beta_fogm(self, current_state: dict, body: Body) -> np.ndarray:
        """
        Resolve the inverse correlation coefficients for the given body, in
        inverse seconds.

        Priority:
        1. current_state[('beta_fogm', spice_id)]
        2. cached StateArray value
        3. default_beta

        Raises
        ------
        MissingBetaError
            If none of the three gives the rates.
        """
        spice_id = getattr(body, "spice_id", None)
        key = ("beta_fogm", spice_id)
        if spice_id is not None and key in current_state:
            val = current_state[key]
            return np.atleast_1d(val.values if hasattr(val, "values") else val).astype(
                float
            )[:3]

        beta = self._beta_map.get(spice_id, self._default_beta)
        if beta is None:
            raise self.MissingBetaError(
                "The first-order Gauss-Markov acceleration has no decay rates: "
                "carry ('beta_fogm', spice_id) in the state, or give them to "
                "ForceModelTranslation as fogm_beta (an ArrayWUnits of "
                "dimension 1/time)."
            )
        return beta

    def compute_acceleration(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: Body,
    ) -> np.ndarray:
        """
        Returns the current Gauss-Markov acceleration applied to the body.

        Parameters
        ----------
        position : np.ndarray
            Spacecraft position vector, used by the RTN triad.

        current_state : dict
            Dictionary containing the propagated state.

        epoch : float
            Current epoch, used by the body-fixed rotation.

        body : Body
            Body for which the acceleration is evaluated.

        Returns
        -------
        np.ndarray
            Current acceleration :math:`\\mathbf T\\,\\mathbf a_{gm}` in the
            propagation frame, km/s^2.
        """
        a_gm = self._get_a_fogm(current_state, body)
        return DynamicalUtils.from_frame(
            self, a_gm, position, current_state, epoch, body
        )

    def _compute_partial_by_position(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: EpochArray,
        body: Body,
    ) -> np.ndarray:
        """
        Partial derivative of the applied acceleration with respect to position.

        The empirical GM acceleration is an independent augmented state, so
        only the frame it is expressed in can depend on position: the RTN
        triad does, the inertial and body-fixed frames do not.

        Returns
        -------
        np.ndarray
            3x3 matrix,

            .. math::

                \\frac{\\partial (\\mathbf T\\,\\mathbf a_{gm})}
                     {\\partial \\mathbf r}
                = \\sum_j a_{gm,j}\\,
                  \\frac{\\partial \\hat{\\mathbf e}_j}{\\partial \\mathbf r},

            which is zero outside the RTN frame.
        """
        a_gm = self._get_a_fogm(current_state, body)
        return DynamicalUtils.frame_partials(
            self, a_gm, position, current_state, epoch, body
        )[0]

    def _compute_partial_by_velocity(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: EpochArray,
        body: Body,
    ) -> np.ndarray:
        """
        Partial derivative of the applied acceleration with respect to velocity.

        Returns
        -------
        np.ndarray
            3x3 matrix,

            .. math::

                \\frac{\\partial (\\mathbf T\\,\\mathbf a_{gm})}
                     {\\partial \\mathbf v}
                = \\sum_j a_{gm,j}\\,
                  \\frac{\\partial \\hat{\\mathbf e}_j}{\\partial \\mathbf v},

            which is zero outside the RTN frame.
        """
        a_gm = self._get_a_fogm(current_state, body)
        return DynamicalUtils.frame_partials(
            self, a_gm, position, current_state, epoch, body
        )[1]

    def _compute_partial_by_acceleration_state(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: EpochArray,
        body: Body,
    ) -> np.ndarray:
        """
        Partial derivative of the applied acceleration with respect to the
        Gauss-Markov acceleration state itself.

        Since the translational acceleration is the GM state rotated out of its
        frame,

        .. math::

            \\mathbf a = \\mathbf T\\,\\mathbf a_{gm}

        therefore

        .. math::

            \\frac{\\partial \\mathbf a}{\\partial \\mathbf a_{gm}} = \\mathbf T

        Returns
        -------
        np.ndarray
            3x3 rotation, the identity in the inertial frame.
        """
        return DynamicalUtils.from_frame(
            self, np.eye(3), position, current_state, epoch, body
        )

    def _transition(
        self,
        current_state: dict,
        body: Body,
        epoch: float,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Transition of the Gauss-Markov acceleration over the last ``dt``
        seconds before ``epoch``.

        Without process noise the acceleration decays exponentially, each
        component at its own rate:

        .. math::

            \\mathbf a_{gm}(t) = e^{-\\mathbf B \\Delta t}\\,
            \\mathbf a_{gm}(t - \\Delta t),
            \\qquad
            \\frac{\\partial e^{-\\beta_i \\Delta t}}{\\partial \\beta_i}
            = -\\Delta t\\, e^{-\\beta_i \\Delta t}

        :class:`~scarabaeus.Propagator` applies it to the state and to its
        rows of the STM instead of integrating them.

        Parameters
        ----------
        current_state : dict
            Propagated state, read for ``beta_fogm``.
        body : Body
            Body the acceleration acts on.
        epoch : float
            Epoch the transition ends at, in ephemeris seconds (TDB); the
            rates do not depend on it.
        dt : float
            :math:`\\Delta t` in seconds, negative backward in time.

        Returns
        -------
        decay : np.ndarray
            Diagonal of :math:`e^{-\\mathbf B \\Delta t}`, shape (3,).
        ddecay_dbeta : np.ndarray
            Partial of each element of ``decay`` by its own rate, shape (3,).

        Raises
        ------
        MissingBetaError
            If neither the state nor the model gives the decay rates.
        """
        beta = self._get_beta_fogm(current_state, body) * np.ones(3)
        decay = np.exp(-beta * dt)
        return decay, -dt * decay

    def _decay_rates(
        self,
        current_state: dict,
        body: Body,
        epoch: float,
    ) -> np.ndarray:
        """
        Instantaneous decay rate of each component of the acceleration.

        The Gauss-Markov rows of the dynamics matrix are
        :math:`\\partial \\dot{\\mathbf a}_{gm} / \\partial \\mathbf a_{gm}
        = -\\mathbf B` and
        :math:`\\partial \\dot{\\mathbf a}_{gm} / \\partial \\boldsymbol\\beta
        = -\\mathrm{diag}(\\mathbf a_{gm})`.

        Parameters
        ----------
        current_state : dict
            Propagated state, read for ``beta_fogm``.
        body : Body
            Body the acceleration acts on.
        epoch : float
            Epoch in ephemeris seconds (TDB); the rates do not depend on it.

        Returns
        -------
        np.ndarray
            :math:`[\\beta_x, \\beta_y, \\beta_z]` in inverse seconds.
        """
        return self._get_beta_fogm(current_state, body) * np.ones(3)
