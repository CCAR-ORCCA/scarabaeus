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


class PiecewiseFirstOrderGaussMarkov(DynamicModel):
    """Piecewise first-order Gauss-Markov acceleration model using a single
    stacked acceleration state.

    The propagation arc is divided into :math:`N_b` batches of fixed length
    :math:`L`. Batch :math:`k` carries an empirical acceleration
    :math:`\\mathbf{a}^{(k)}`, and only the batch :math:`k^*` active at the
    current epoch contributes to the translational dynamics:

    .. math::

        \\dot{\\mathbf r} = \\mathbf v, \\qquad
        \\dot{\\mathbf v} = \\mathbf a_{\\mathrm{other}}
        + \\mathbf T\\,\\mathbf a^{(k^*)}

    where :math:`\\mathbf T` rotates the frame the components are expressed in
    (``frame``) into the propagation frame. The batches are stacked in one
    state,

    .. math::

        \\mathbf a_{pfogm} =
        \\begin{bmatrix}
        \\mathbf a^{(0)} \\\\
        \\mathbf a^{(1)} \\\\
        \\vdots \\\\
        \\mathbf a^{(N_b-1)}
        \\end{bmatrix}
        \\in \\mathbb{R}^{3N_b},
        \\qquad
        \\mathbf a^{(k)} =
        \\begin{bmatrix}
        a_x^{(k)} \\\\
        a_y^{(k)} \\\\
        a_z^{(k)}
        \\end{bmatrix}

    Over its own window the active batch follows the Langevin equation of a
    first-order Gauss-Markov process without its noise, and the other batches
    are held:

    .. math::

        \\dot{\\mathbf a}^{(k)} =
        \\begin{cases}
        -\\mathbf B^{(k)}\\,\\mathbf a^{(k)} & k = k^* \\\\
        \\mathbf 0 & k \\neq k^*
        \\end{cases}
        \\qquad
        \\mathbf B^{(k)} =
        \\begin{bmatrix}
        \\beta_x^{(k)} & 0 & 0 \\\\
        0 & \\beta_y^{(k)} & 0 \\\\
        0 & 0 & \\beta_z^{(k)}
        \\end{bmatrix}

    The stacked Jacobian is therefore block diagonal, with
    :math:`-\\mathbf B^{(k^*)}` at the active batch and zeros elsewhere, and
    across the window :math:`[t_k, t_k + L]` of batch :math:`k` the acceleration
    block of the state transition matrix is the identity except for
    :math:`e^{-\\mathbf B^{(k)} (t - t_k)}` at that batch.
    :class:`~scarabaeus.Propagator` applies that closed form to the stacked
    state and to its rows of the state transition matrix instead of
    integrating them (:meth:`_transition`).

    The decay rates :math:`\\beta_i^{(k)}` are given as ``default_beta``
    (``pfogm_beta`` on :class:`~scarabaeus.ForceModelTranslation`), or carried
    as a static ``("beta_pfogm", spice_id)`` state entry, which takes
    precedence and can be estimated. Each batch is an estimated parameter of
    its own, independent of the others a priori.

    Parameters
    ----------
    origin : Body
        Propagation origin. ``a_pfogm`` and ``beta_pfogm`` are read from the
        propagated state at evaluation time.
    spacecraft : Spacecraft
        Spacecraft object associated with the propagated body.
    base_frame : Frame
        Reference frame of the propagator.
    t0 : EpochArray
        Reference epoch at which batch 0 starts. It is the origin of the batch
        grid, not the start of the current propagation: in a multi-leg
        :class:`~scarabaeus.MissionSequence` every leg must be given the same
        ``t0`` so the batches tile the whole arc and a batch index means the
        same thing in every leg.
    batch_length : ArrayWUnits
        Duration :math:`L` of each batch, of dimension time.
    n_batches : int
        Number of piecewise time batches.
    default_beta : ArrayWUnits, optional
        Decay rates :math:`\\beta_i^{(k)}`, of dimension 1/time: one for every
        axis and batch, one per axis ``[beta_x, beta_y, beta_z]`` shared by the
        batches, or one per axis and batch in the stacked order of
        ``a_pfogm``. Used when ``beta_pfogm`` is not found in the state array;
        without it the state must carry ``beta_pfogm``.
    frame : str, optional
        Frame the components of every batch (and of their decay rates) are
        expressed in: ``"inertial"`` (the propagation frame, the default),
        ``"RTN"`` (radial / along-track / cross-track, the RTN triad) or
        ``"body_fixed"``.
    body_fixed_frame : str or Frame, optional
        Frame the components are expressed in, for ``frame="body_fixed"``
        (for example ``'IAU_BENNU'``).
    relative_body : str or Body, optional
        Body the RTN triad is built about, when that is not the propagation
        origin. Defaults to the propagation origin.

    Raises
    ------
    ValueError
        If ``n_batches < 1``.
    InvalidEpochError
        If ``t0`` is not an ``EpochArray``.
    BatchLengthUnitsError
        If ``batch_length`` is not one ArrayWUnits duration.
    BetaUnitsError
        If ``default_beta`` is not an ArrayWUnits of dimension 1/time.
    BetaSizeError
        If ``default_beta`` has neither 1, 3 nor 3 * n_batches components.
    NonPositiveBetaError
        If a decay rate or the batch length is not strictly positive.
    DynamicalUtils.InvalidFrameError
        If ``frame`` is not one of the supported frames.
    DynamicalUtils.MissingBodyFixedFrameError
        If ``frame="body_fixed"`` is requested without ``body_fixed_frame``.

    See Also
    --------
    scarabaeus.FirstOrderGaussMarkov : Single-arc Gauss-Markov acceleration,
        driven by process noise in the filters.
    scarabaeus.StateArray : State vector used to initialize the model.
    scarabaeus.Propagator : Propagator that integrates the augmented state.
    scarabaeus.DynamicModel : Abstract base class for all force model components.

    Notes
    -----
    The state vector must contain:

    - ``("a_pfogm", 3 * n_batches, "estimated", "dynamic", owner, value)``

    Optionally, to estimate the decay rates, in the stacked order of
    ``a_pfogm`` and of dimension 1/time:

    - ``("beta_pfogm", 3 * n_batches, "estimated", "static", owner, value)``

    Only the active batch contributes to :meth:`compute_acceleration`, through
    a selection matrix that picks it out of the stacked state.

    Every batch lives in the chosen frame: in ``"RTN"`` its components are
    radial, along-track and cross-track, and the decay acts on those
    components. Only the applied acceleration is rotated, so the selection
    matrix becomes :math:`\\mathbf T` at the active batch. The RTN triad is
    built from the state, which adds the position and velocity partials
    :meth:`~scarabaeus.DynamicalUtils.frame_partials` returns; the inertial and
    body-fixed rotations depend on the epoch alone.
    """

    class InvalidEpochError(TypeError):
        """Raised when ``t0`` is not an ``EpochArray``."""

    class BetaUnitsError(ValueError):
        """Raised when the decay rates are not an ArrayWUnits of dimension
        1/time."""

    class BatchLengthUnitsError(ValueError):
        """Raised when the batch length is not one ArrayWUnits duration."""

    class BetaSizeError(ValueError):
        """Raised when the decay rates have neither 1, 3 nor 3 * n_batches
        components."""

    class NonPositiveBetaError(ValueError):
        """Raised when a decay rate or the batch length is not strictly
        positive."""

    class MissingBetaError(ValueError):
        """Raised when the decay rates are needed and neither the state
        (``beta_pfogm``) nor the model (``default_beta``) gives them."""

    def __init__(
        self,
        origin: Body,
        spacecraft: Spacecraft,
        base_frame: Frame,
        t0: EpochArray,
        batch_length: ArrayWUnits,
        n_batches: int,
        default_beta: ArrayWUnits | None = None,
        frame: str = "inertial",
        body_fixed_frame=None,
        relative_body=None,
    ):
        if int(n_batches) < 1:
            raise ValueError("n_batches must be >= 1.")

        self._origin = origin
        self._origin_name = self._origin.name
        self._spacecraft = spacecraft
        self._ref_frame = base_frame
        self._frame, self._body_fixed_frame, self._relative_body = (
            DynamicalUtils.resolve_frame(frame, body_fixed_frame, relative_body)
        )
        # Per-epoch SPICE lookups of the frame, kept by DynamicalUtils.
        self._frame_memo = {}

        # Batch grid and decay rates, kept internally in ephemeris seconds
        # (TDB), seconds and inverse seconds; no rates when they come from the
        # beta_pfogm state
        self._n_batches = int(n_batches)
        self._t0 = self._epoch_to_et(t0)
        self._batch_length = self._duration_in_seconds(batch_length)
        self._beta_stacked = (
            self._rates_per_batch(default_beta) if default_beta is not None else None
        )

        # Cached initial values keyed by body spice_id
        self._a0_map: dict[int, np.ndarray] = {}

        # Batch pinned for the integration arc in progress; see
        # :meth:`pin_batch_window`.
        self._pinned_batch: int | None = None


    @staticmethod
    def _epoch_to_et(t0: EpochArray) -> float:
        """
        Read the batch grid origin as raw ephemeris seconds (TDB).

        Batch windows are compared against the raw ET the propagator hands the
        integrator, so the epoch is read through ``.et`` rather than
        ``.times``, which follows the array's display system.

        Parameters
        ----------
        t0 : EpochArray
            Reference epoch of batch 0.

        Returns
        -------
        float
            Epoch in ephemeris seconds past J2000 (TDB).

        Raises
        ------
        InvalidEpochError
            If ``t0`` is not an ``EpochArray``.
        """
        if not isinstance(t0, EpochArray):
            raise PiecewiseFirstOrderGaussMarkov.InvalidEpochError(
                f"t0 must be an EpochArray; received {type(t0).__name__}."
            )
        return float(np.asarray(t0.et).ravel()[0])

    @staticmethod
    def _duration_in_seconds(batch_length: ArrayWUnits) -> float:
        """
        Read the batch length in seconds.

        Parameters
        ----------
        batch_length : ArrayWUnits
            Batch length, of dimension time.

        Returns
        -------
        float
            Batch length in seconds.

        Raises
        ------
        BatchLengthUnitsError
            If ``batch_length`` is not one ArrayWUnits duration.
        NonPositiveBetaError
            If the batch length is not strictly positive.
        """
        cls = PiecewiseFirstOrderGaussMarkov
        if not isinstance(batch_length, ArrayWUnits):
            raise cls.BatchLengthUnitsError(
                "Give the batch length with units, as an ArrayWUnits of "
                f"dimension time, not {batch_length!r}."
            )
        try:
            length = ArrayWUnits.values_in(
                batch_length, Units.get_units("sec")
            ).reshape(-1)
        except ValueError as error:
            raise cls.BatchLengthUnitsError(
                f"The batch length is of dimension time: {error}"
            ) from error
        if length.size != 1:
            raise cls.BatchLengthUnitsError(
                f"The batch length is one duration, got {length.size} values."
            )
        if not length[0] > 0:
            raise cls.NonPositiveBetaError(
                "The batch length must be strictly positive."
            )
        return float(length[0])

    def _rates_per_batch(self, beta: ArrayWUnits) -> np.ndarray:
        """
        Spread the decay rates over the batches, in inverse seconds.

        Parameters
        ----------
        beta : ArrayWUnits
            Decay rates, of dimension 1/time, with 1, 3 or 3 * n_batches
            components.

        Returns
        -------
        np.ndarray
            (n_batches, 3) matrix whose k-th row holds the rates of batch k.

        Raises
        ------
        BetaUnitsError
            If ``beta`` is not an ArrayWUnits of dimension 1/time.
        BetaSizeError
            If ``beta`` has neither 1, 3 nor 3 * n_batches components.
        NonPositiveBetaError
            If a rate is not strictly positive.
        """
        cls = PiecewiseFirstOrderGaussMarkov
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

        n = self._n_batches
        if rates.size == 1:
            rates = np.full((n, 3), rates[0])
        elif rates.size == 3:
            rates = np.tile(rates, (n, 1))
        elif rates.size == 3 * n:
            rates = rates.reshape(n, 3)
        else:
            raise cls.BetaSizeError(
                "The decay rates take 1, 3 or 3 * n_batches = "
                f"{3 * n} components, got {rates.size}."
            )
        if not np.all(rates > 0):
            raise cls.NonPositiveBetaError(
                "The decay rates must be strictly positive."
            )
        return np.array(rates, dtype=float)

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
        """Frame the batch components are expressed in."""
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
    def t0(self) -> float:
        """Reference epoch of the first batch, as raw ephemeris seconds (TDB),
        the time axis the propagator integrates on."""
        return self._t0

    @property
    def batch_length(self) -> float:
        """Duration of one batch, in seconds, on the propagator time axis."""
        return self._batch_length

    @property
    def n_batches(self) -> int:
        """Number of batches."""
        return self._n_batches

    @property
    def default_beta(self) -> ArrayWUnits | None:
        """Decay rates of every batch used when ``beta_pfogm`` is not in the
        state, in the stacked order of ``a_pfogm``; None if not given."""
        if self._beta_stacked is None:
            return None
        return ArrayWUnits(
            self._beta_stacked.reshape(-1), Units.get_units("sec") ** -1
        )

    def pin_batch_window(self, t_start: float, t_end: float) -> int | None:
        """
        Pin the batch that owns an integration arc, so the dynamics stay
        continuous across it.

        Batch membership is right-continuous, so the epoch closing an arc that
        ends on a batch boundary belongs to the *next* batch. An integrator
        evaluating its final stage there sees the acceleration and Jacobian jump
        at the very point it has to land on, shrinks its step to resolve a
        discontinuity that never moves, and gives up once the step falls below
        the spacing of the epoch — which at ephemeris-second magnitudes is large
        enough to hit in practice. Pinning the batch for the arc removes the
        jump from the arc's interior and endpoint alike.

        Only arcs that lie within a single batch are pinned; the propagator
        already splits arcs at interior batch boundaries, so that is the normal
        case. Anything else clears the pin and leaves the per-epoch lookup in
        charge.

        Parameters
        ----------
        t_start, t_end : float
            Arc bounds in ephemeris seconds (TDB); order does not matter.

        Returns
        -------
        int or None
            The pinned batch index, or ``None`` if the arc was not pinned.
        """
        self._pinned_batch = None

        t_lo, t_hi = min(t_start, t_end), max(t_start, t_end)
        try:
            k = self._get_active_batch_index(0.5 * (t_lo + t_hi))
        except ValueError:
            return None

        # Only pin when the whole arc really is inside that batch.
        batch_start = self._t0 + k * self._batch_length
        batch_end = batch_start + self._batch_length
        tol = max(1e-12, 10 * np.finfo(float).eps * max(1.0, abs(batch_end)))
        if t_lo < batch_start - tol or t_hi > batch_end + tol:
            return None

        self._pinned_batch = k
        return k

    def clear_batch_window(self) -> None:
        """Drop any pinned batch, restoring the per-epoch lookup."""
        self._pinned_batch = None

    def _get_active_batch_index(self, epoch: float) -> int:
        """
        Return the index of the batch active at ``epoch``.

        Batches tile ``[t0, t0 + n_batches * batch_length]``. Interior
        boundaries belong to the batch that starts there; the closing endpoint
        belongs to the last batch, so an arc sized as
        ``n_batches = arc_length / batch_length`` integrates to its final epoch
        instead of falling off the grid on the last step.

        While an arc is pinned by :meth:`pin_batch_window`, that batch is
        returned regardless of ``epoch``.

        Parameters
        ----------
        epoch : float
            Evaluation epoch in ephemeris seconds (TDB).

        Returns
        -------
        int
            Active batch index in ``[0, n_batches - 1]``.

        Raises
        ------
        ValueError
            If ``epoch`` falls outside the batch grid.
        """
        if self._pinned_batch is not None:
            return self._pinned_batch

        t = float(epoch)
        k = int(np.floor((t - self._t0) / self._batch_length))

        # Closing endpoint: the grid is otherwise half-open, so the last epoch
        # of a grid-length arc would index one batch past the end. The tolerance
        # covers rounding only — a few ULP at the magnitude of an ephemeris
        # second, so an epoch genuinely past the grid still raises.
        t_end = self._t0 + self._n_batches * self._batch_length
        endpoint_tol = max(1e-12, 10 * np.finfo(float).eps * max(1.0, abs(t_end)))
        if k == self._n_batches and abs(t - t_end) <= endpoint_tol:
            k = self._n_batches - 1

        if k < 0 or k >= self._n_batches:
            raise ValueError(
                f"Epoch {t} is outside the batch window "
                f"[{self._t0}, {t_end}]."
                f" Got batch index {k}, valid range [0, {self._n_batches - 1}]."
            )

        return k

    def _reshape_stacked(self, x: np.ndarray) -> np.ndarray:
        """
        Reshape a stacked length-(3*n_batches) vector into shape (n_batches, 3).
        """
        x = np.atleast_1d(x).astype(float)
        expected_len = 3 * self._n_batches
        if x.size != expected_len:
            raise ValueError(
                f"Expected stacked vector of length {expected_len}, got {x.size}."
            )
        return x.reshape(self._n_batches, 3)

    def _flatten_stacked(self, x: np.ndarray) -> np.ndarray:
        """
        Flatten a (n_batches, 3) matrix into a length-(3*n_batches) vector.
        """
        x = np.asarray(x, dtype=float)
        if x.shape != (self._n_batches, 3):
            raise ValueError(f"Expected shape ({self._n_batches}, 3), got {x.shape}.")
        return x.reshape(3 * self._n_batches)

    def _get_a_pfogm(self, current_state: dict, body: Body) -> np.ndarray:
        """
        Resolve the current stacked GM acceleration state for the given body.

        Priority:
        1. current_state[('a_pfogm', spice_id)]
        2. cached StateArray value
        3. fallback zeros
        """
        spice_id = getattr(body, "spice_id", None)
        if spice_id is None:
            return np.zeros(3 * self._n_batches)

        key = ("a_pfogm", spice_id)
        if key in current_state:
            val = current_state[key]
            arr = np.atleast_1d(val.values if hasattr(val, "values") else val).astype(
                float
            )
            return self._reshape_stacked(arr).reshape(-1)

        if spice_id in self._a0_map:
            return self._a0_map[spice_id].copy()

        return np.zeros(3 * self._n_batches)

    def _get_beta_pfogm(self, current_state: dict, body: Body) -> np.ndarray:
        """
        Resolve the stacked decay rates for the given body, in inverse seconds.

        Priority:
        1. current_state[('beta_pfogm', spice_id)]
        2. default_beta

        Returns
        -------
        np.ndarray
            Stacked rates of length 3*n_batches, in the order of ``a_pfogm``.

        Raises
        ------
        MissingBetaError
            If neither the state nor the model gives the rates.
        """
        spice_id = getattr(body, "spice_id", None)
        key = ("beta_pfogm", spice_id)
        if spice_id is not None and key in current_state:
            val = current_state[key]
            arr = np.atleast_1d(val.values if hasattr(val, "values") else val).astype(
                float
            )
            return self._reshape_stacked(arr).reshape(-1)

        if self._beta_stacked is None:
            raise self.MissingBetaError(
                "The piecewise first-order Gauss-Markov acceleration has no "
                "decay rates: carry ('beta_pfogm', spice_id) in the state, or "
                "give them to ForceModelTranslation as pfogm_beta (an "
                "ArrayWUnits of dimension 1/time)."
            )
        return self._beta_stacked.reshape(-1)

    def compute_acceleration(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: Body,
    ) -> np.ndarray:
        """
        Return the active batch Gauss-Markov acceleration applied to the body.

        Parameters
        ----------
        position : np.ndarray
            Spacecraft position vector, used by the RTN triad.

        current_state : dict
            Dictionary containing the propagated state.

        epoch : float
            Current propagation epoch.

        body : Body
            Body for which the acceleration is evaluated.

        Returns
        -------
        np.ndarray
            Active batch acceleration :math:`\\mathbf T\\,\\mathbf a^{(k^*)}`
            in the propagation frame, shape (3,).
        """
        return DynamicalUtils.from_frame(
            self,
            self._active_batch(current_state, epoch, body),
            position,
            current_state,
            epoch,
            body,
        )

    def _active_batch(self, current_state: dict, epoch: float, body: Body):
        """
        Frame-local acceleration of the batch active at ``epoch``.

        Parameters
        ----------
        current_state : dict
            Dictionary containing the propagated state.
        epoch : float
            Current propagation epoch.
        body : Body
            Body for which the acceleration is evaluated.

        Returns
        -------
        np.ndarray
            :math:`\\mathbf a^{(k^*)}`, shape (3,).
        """
        k = self._get_active_batch_index(epoch)
        a_mat = self._reshape_stacked(self._get_a_pfogm(current_state, body))
        return a_mat[k]

    def _compute_partial_by_position(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: EpochArray,
        body: Body,
    ) -> np.ndarray:
        """
        Partial derivative of applied acceleration with respect to position.

        The empirical GM acceleration is an independent augmented state, so
        only the frame it is expressed in can depend on position:

        .. math::

            \\frac{\\partial \\mathbf a}{\\partial \\mathbf r}
            = \\sum_j a^{(k^*)}_j\\,
              \\frac{\\partial \\hat{\\mathbf e}_j}{\\partial \\mathbf r},

        which is zero outside the RTN frame.

        Returns
        -------
        np.ndarray
            3x3 matrix.
        """
        return DynamicalUtils.frame_partials(
            self,
            self._active_batch(current_state, epoch, body),
            position,
            current_state,
            epoch,
            body,
        )[0]

    def _compute_partial_by_velocity(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: EpochArray,
        body: Body,
    ) -> np.ndarray:
        """
        Partial derivative of applied acceleration with respect to velocity.

        .. math::

            \\frac{\\partial \\mathbf a}{\\partial \\mathbf v}
            = \\sum_j a^{(k^*)}_j\\,
              \\frac{\\partial \\hat{\\mathbf e}_j}{\\partial \\mathbf v},

        which is zero outside the RTN frame.

        Returns
        -------
        np.ndarray
            3x3 matrix.
        """
        return DynamicalUtils.frame_partials(
            self,
            self._active_batch(current_state, epoch, body),
            position,
            current_state,
            epoch,
            body,
        )[1]

    def _compute_partial_by_acceleration_state(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: Body,
        active_only: bool = False,
    ) -> np.ndarray:
        """
        Partial derivative of the translational acceleration with respect to the
        full stacked piecewise GM state.

        If batch k is active, then

        .. math::

            \\frac{\\partial \\mathbf a}{\\partial \\mathbf a_{pfogm}}
            =
            \\begin{bmatrix}
            \\mathbf 0 & \\cdots & \\mathbf T & \\cdots & \\mathbf 0
            \\end{bmatrix}

        where the frame rotation :math:`\\mathbf T` (the identity in the
        inertial frame) appears at the active batch.

        Parameters
        ----------
        active_only : bool, optional
            Return only the active batch's 3x3 block :math:`\\mathbf T`, the
            one nonzero block. The propagator integrates only the active
            batch's columns of the STM (see
            :attr:`~scarabaeus.Propagator.structured_STM`).

        Returns
        -------
        np.ndarray
            3 x (3*n_batches) selection matrix, or 3 x 3 with ``active_only``.
        """
        k = self._get_active_batch_index(epoch)
        T = DynamicalUtils.from_frame(
            self, np.eye(3), position, current_state, epoch, body
        )
        if active_only:
            return T
        H = np.zeros((3, 3 * self._n_batches))
        H[:, 3 * k : 3 * (k + 1)] = T
        return H

    def _transition(
        self,
        current_state: dict,
        body: Body,
        epoch: float,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Transition of the stacked acceleration over the last ``dt`` seconds
        before ``epoch``, all of which the batch active at ``epoch`` spends in
        its window.

        Only that batch :math:`k^*` decays, and the others are held:

        .. math::

            \\mathbf a^{(k^*)}(t) = e^{-\\mathbf B^{(k^*)} \\Delta t}\\,
            \\mathbf a^{(k^*)}(t - \\Delta t),
            \\qquad
            \\frac{\\partial e^{-\\beta_i^{(k^*)} \\Delta t}}
            {\\partial \\beta_i^{(k^*)}}
            = -\\Delta t\\, e^{-\\beta_i^{(k^*)} \\Delta t}

        :class:`~scarabaeus.Propagator` cuts its arcs at the batch boundaries
        and applies this over each one, to the state and to its rows of the
        STM, instead of integrating them.

        Parameters
        ----------
        current_state : dict
            Propagated state, read for ``beta_pfogm``.
        body : Body
            Body the batches belong to.
        epoch : float
            Epoch the transition ends at, in ephemeris seconds (TDB), which
            selects the active (or pinned) batch.
        dt : float
            :math:`\\Delta t` in seconds, negative backward in time.

        Returns
        -------
        decay : np.ndarray
            Diagonal of the transition, in the stacked order of ``a_pfogm``,
            shape (3*n_batches,).
        ddecay_dbeta : np.ndarray
            Partial of each element of ``decay`` by its own rate, in the
            stacked order of ``beta_pfogm``, shape (3*n_batches,).

        Raises
        ------
        MissingBetaError
            If neither the state nor the model gives the decay rates.
        EpochOutsideGridError
            If ``epoch`` falls outside the batch grid.
        """
        beta_mat = self._reshape_stacked(self._get_beta_pfogm(current_state, body))
        k = self._get_active_batch_index(epoch)
        active = np.exp(-beta_mat[k] * dt)
        before, after = 3 * k, 3 * (self._n_batches - k - 1)

        # Built by stacking rather than item assignment so autograd can trace it
        decay = np.concatenate([np.ones(before), active, np.ones(after)])
        ddecay = np.concatenate([np.zeros(before), -dt * active, np.zeros(after)])
        return decay, ddecay

    def _decay_rates(
        self,
        current_state: dict,
        body: Body,
        epoch: float,
    ) -> np.ndarray:
        """
        Instantaneous decay rate of each element of the stacked acceleration.

        The rows of the dynamics matrix are
        :math:`\\partial \\dot{\\mathbf a}_{pfogm} / \\partial \\mathbf a_{pfogm}
        = \\mathrm{blockdiag}(\\mathbf 0, \\dots, -\\mathbf B^{(k^*)}, \\dots,
        \\mathbf 0)` and
        :math:`\\partial \\dot{\\mathbf a}_{pfogm} / \\partial
        \\boldsymbol\\beta_{pfogm} = \\mathrm{blockdiag}(\\mathbf 0, \\dots,
        -\\mathrm{diag}(\\mathbf a^{(k^*)}), \\dots, \\mathbf 0)`, with
        :math:`k^*` the batch active at ``epoch``.

        Parameters
        ----------
        current_state : dict
            Propagated state, read for ``beta_pfogm``.
        body : Body
            Body the batches belong to.
        epoch : float
            Epoch in ephemeris seconds (TDB).

        Returns
        -------
        np.ndarray
            Rates in inverse seconds, zero outside the active batch, shape
            (3*n_batches,).

        Raises
        ------
        EpochOutsideGridError
            If ``epoch`` falls outside the batch grid.
        """
        beta_mat = self._reshape_stacked(self._get_beta_pfogm(current_state, body))
        k = self._get_active_batch_index(epoch)
        rates = np.zeros((self._n_batches, 3))
        rates[k] = beta_mat[k]
        return rates.reshape(-1)

    def get_active_batch_bounds(self, epoch: float) -> tuple[int, float, float]:
        """
        Return the active batch index and its time bounds.

        Parameters
        ----------
        epoch : float
            Current epoch.

        Returns
        -------
        tuple[int, float, float]
            Tuple ``(batch_idx, batch_start, batch_end)``.
        """
        k = self._get_active_batch_index(epoch)
        t_start = self._t0 + k * self._batch_length
        t_end = t_start + self._batch_length
        return k, t_start, t_end

    def get_all_batch_accelerations(
        self,
        current_state: dict,
        body: Body,
    ) -> np.ndarray:
        """
        Return all batch acceleration states reshaped as (n_batches, 3).

        Returns
        -------
        np.ndarray
            Matrix whose k-th row is the acceleration vector of batch k.
        """
        return self._reshape_stacked(self._get_a_pfogm(current_state, body))
