# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import copy

from scarabaeus import (
    DynamicModel,
    DynamicalUtils,
    Frame,
    StateArray,
    CelestialBody,
    SpiceManager,
    ArrayWUnits,
    Units,
)
from scarabaeus import constants
from scarabaeus.utils.Serialization import awu_to_dict, awu_from_dict
import scarabaeus.utils.NumpyWrapper as np

km, sec = Units.get_units(["km", "sec"])

_SUN_SPICE_ID = 10

# Constant 3x3 identity, built once (used in the per-RHS partials).
_I3 = np.identity(3)


# --------------------#
#  Class Definition  #
# --------------------#
class RelativisticAcceleration(DynamicModel):
    """ Post-Newtonian relativistic correction to the acceleration of a body
    orbiting the propagation origin.

    The correction is the sum of up to three terms of the parametrized
    post-Newtonian (PPN) equations of motion (IERS Conventions 2010, eq. 10.12):

    .. math::

        \\mathbf{a}_\\text{rel} =
            \\underbrace{\\frac{\\mu}{c^2 r^3}\\left\\{
                \\left[2(\\beta+\\gamma)\\frac{\\mu}{r} - \\gamma\\,
                \\dot{\\mathbf{r}}\\cdot\\dot{\\mathbf{r}}\\right]\\mathbf{r}
                + 2(1+\\gamma)(\\mathbf{r}\\cdot\\dot{\\mathbf{r}})\\,
                \\dot{\\mathbf{r}}\\right\\}}_\\text{Schwarzschild}
            + \\underbrace{(1+\\gamma)\\frac{\\mu}{c^2 r^3}\\left[
                \\frac{3}{r^2}(\\mathbf{r}\\times\\dot{\\mathbf{r}})
                (\\mathbf{r}\\cdot\\mathbf{J})
                + \\dot{\\mathbf{r}}\\times\\mathbf{J}\\right]}_\\text{Lense-Thirring}
            + \\underbrace{(1+2\\gamma)\\,\\boldsymbol{\\Omega}_\\text{dS}
                \\times\\dot{\\mathbf{r}}}_\\text{de Sitter}

    with the geodesic precession rate

    .. math::

        \\boldsymbol{\\Omega}_\\text{dS} =
            \\frac{\\mu_\\odot}{c^2 R^3}\\,\\mathbf{R}\\times\\dot{\\mathbf{R}},

    where :math:`\\mathbf{r}` and :math:`\\dot{\\mathbf{r}}` are the position
    and velocity of the body relative to the origin, :math:`\\mu` is the GM of
    the origin, :math:`\\mathbf{J}` is the angular momentum per unit mass of
    the origin, :math:`\\mathbf{R}` and :math:`\\dot{\\mathbf{R}}` are the
    position and velocity of the origin relative to the Sun, :math:`\\mu_\\odot`
    is the GM of the Sun, and :math:`c` is the speed of light. :math:`\\beta`
    and :math:`\\gamma` are the PPN parameters, both 1 in general relativity.

    Each term is switched on separately. The de Sitter term is the geodesic
    precession of the origin's frame as it orbits the Sun, so it vanishes,
    and is left out, when the origin is the Sun.

    :math:`\\gamma` and :math:`\\beta` are estimable. When the propagated state
    carries a ``gamma_rel`` or ``beta_rel`` entry its value is used in place of
    the one given here, and the force model supplies its partial. ``gamma_rel``
    is the same parameter the light-time solution of the measurements reads,
    so one estimate of :math:`\\gamma` serves both. The GM of the origin
    (``("gm", origin)``) and of the Sun (``("gm", 10)``) are read from the
    state the same way.

    The model is configured without an origin and bound to one by
    :class:`~scarabaeus.ForceModelTranslation`, through
    ``relativistic_acceleration=RelativisticAcceleration(...)``.

    Parameters
    ----------
    schwarzschild : bool, optional
        Include the Schwarzschild (point-mass) term. Defaults to ``True``.
    de_sitter : bool, optional
        Include the de Sitter (geodesic precession) term. Defaults to
        ``False``.
    lense_thirring : bool, optional
        Include the Lense-Thirring (frame-dragging) term. Defaults to
        ``False``. Requires ``angular_momentum``.
    gamma : float, optional
        PPN parameter :math:`\\gamma`, used when the state carries no
        ``gamma_rel``. Defaults to 1.
    beta : float, optional
        PPN parameter :math:`\\beta`, used when the state carries no
        ``beta_rel``. Defaults to 1.
    angular_momentum : ArrayWUnits, optional
        Angular momentum per unit mass :math:`\\mathbf{J}` of the origin,
        ``(3,)`` with dimension length^2/time, expressed in the propagation
        frame. For the Earth, :math:`|\\mathbf{J}| \\approx 9.8\\times10^{8}`
        m^2/s along its rotation axis. Only the Lense-Thirring term uses it.

    Raises
    ------
    MissingAngularMomentumError
        If ``lense_thirring`` is on and ``angular_momentum`` is not given.

    See Also
    --------
    scarabaeus.ForceModelTranslation : Aggregator that binds this model.
    scarabaeus.PointMassGravity : The Newtonian term this model corrects.
    scarabaeus.StateDefinition : Definition of the ``gamma_rel`` and
        ``beta_rel`` parameters.

    Notes
    -----
    * The terms are written in the local (origin-centred) frame of the IERS
      Conventions. They are the dominant relativistic corrections for an
      orbiter; the full barycentric n-body expansion (Moyer 2000, eq. 4-61) is
      not modelled.
    * To estimate :math:`\\gamma` or :math:`\\beta` through the dynamics the
      ``gamma_rel`` or ``beta_rel`` entry must be owned by a body with a
      ``spice_id`` (the Sun is the natural choice), as every other propagated
      parameter. A state may carry at most one entry of each, and the same
      ``gamma_rel`` entry also drives the light-time models of the
      measurements.
    * The partials by position, velocity, :math:`\\gamma`, :math:`\\beta` and
      both GMs are analytical.

    References
    ----------
    .. [1] Petit, G., & Luzum, B. (Eds.) (2010). IERS Conventions (2010). IERS
       Technical Note 36, Section 10.3.
    .. [2] Moyer, T. D. (2000). Formulation for Observed and Computed Values of
       Deep Space Network Data Types for Navigation. JPL Monograph 2.

    Examples
    --------
    .. code-block:: python

        import scarabaeus as scb

        rel = scb.RelativisticAcceleration(
            schwarzschild=True,
            de_sitter=True,
            lense_thirring=False,
            gamma=1.0,
            beta=1.0,
        )
        fm = scb.ForceModelTranslation(sc, relativistic_acceleration=rel)

        # Estimate gamma and beta: add them to the state, owned by the Sun
        state_def = (
            scb.StateDefinition()
            .position(sc, r0)
            .velocity(sc, v0)
            .param("gamma_rel", sun, scb.ArrayWFrame(1.0, None, None), dynamics="static")
            .param("beta_rel", sun, scb.ArrayWFrame(1.0, None, None), dynamics="static")
        )
    """

    # ------------------#
    # region Errors     #
    # ------------------#
    class MissingAngularMomentumError(ValueError):
        """Raised when the Lense-Thirring term is on without the angular
        momentum of the origin."""

    class DuplicateParameterError(ValueError):
        """Raised when the state carries more than one ``gamma_rel`` or
        ``beta_rel`` entry."""

    class OwnerlessParameterError(ValueError):
        """Raised when a ``gamma_rel`` or ``beta_rel`` entry has an owner
        without a ``spice_id``; the propagator places a dynamics partial by
        the owner's ``spice_id``, so the STM could not hold it."""

    class UnboundModelError(RuntimeError):
        """Raised when the model is evaluated before it is bound to an origin
        with :meth:`RelativisticAcceleration.bind`."""

    class MissingVelocityError(KeyError):
        """Raised when the state holds neither ``("velocity", spice_id)`` nor
        ``"velocity"``; every term depends on the velocity."""

    # endregion Errors #
    # ------------------#

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        schwarzschild: bool = True,
        de_sitter: bool = False,
        lense_thirring: bool = False,
        gamma: float = 1.0,
        beta: float = 1.0,
        angular_momentum: ArrayWUnits | None = None,
    ):
        # Terms to include
        self._schwarzschild = bool(schwarzschild)
        self._de_sitter = bool(de_sitter)
        self._lense_thirring = bool(lense_thirring)

        # Fallback PPN values, used only if the state has no gamma_rel/beta_rel
        self._gamma = self._scalar_from_state(gamma)
        self._beta = self._scalar_from_state(beta)

        # Lense-Thirring is meaningless without the spin of the origin
        if self._lense_thirring and angular_momentum is None:
            raise self.MissingAngularMomentumError(
                "lense_thirring=True needs angular_momentum: the angular "
                "momentum per unit mass of the origin, as an ArrayWUnits of "
                "dimension length^2/time in the propagation frame."
            )
        self._angular_momentum = angular_momentum
        # Raw J in km^2/s, converted once here and not at every RHS call
        self._J = (
            None
            if angular_momentum is None
            else np.reshape(
                ArrayWUnits.get_value_in_target_units(angular_momentum, km**2 / sec), 3
            )
        )

        # Speed of light squared [km^2/s^2]
        self._c2 = float(ArrayWUnits.get_value_in_target_units(constants.c, km / sec)) ** 2

        # Set by bind()
        self._origin_name = None
        self._origin_spice_id = None
        self._origin_mu = None
        self._ref_frame = None
        self._sun_mu = None
        self._de_sitter_active = False
        self._gamma_key = None
        self._beta_key = None

    def bind(
        self,
        origin: CelestialBody,
        base_frame: Frame,
        state_vector: StateArray | None = None,
    ) -> "RelativisticAcceleration":
        """
        Return a copy of this model bound to a propagation origin.

        The configuration is left unbound so one instance can be bound to each
        propagation leg; the copy carries the origin, its GM, the frame, and
        the state keys of ``gamma_rel`` and ``beta_rel``.

        Parameters
        ----------
        origin : CelestialBody
            Propagation origin.
        base_frame : Frame
            Propagation frame, in which accelerations are returned and the
            Sun-relative state of the origin is read for the de Sitter term.
        state_vector : StateArray, optional
            The propagated state. Its ``gamma_rel`` and ``beta_rel`` entries,
            if any, are the ones the model reads. Defaults to ``None``, which
            reads neither and uses the configured values.

        Returns
        -------
        RelativisticAcceleration
            The bound copy.

        Raises
        ------
        DuplicateParameterError
            If the state carries more than one ``gamma_rel`` or ``beta_rel``.
        OwnerlessParameterError
            If a ``gamma_rel`` or ``beta_rel`` owner has no ``spice_id``.
        """
        # Shallow copy is enough: flags, gamma, beta and J are never mutated
        bound = copy.copy(self)
        bound._origin_name = origin.name
        bound._origin_spice_id = getattr(origin, "spice_id", None)
        bound._origin_mu = float(
            ArrayWUnits.get_value_in_target_units(origin.grav_param, km**3 / sec**2)
        )
        bound._ref_frame = base_frame
        # Sun GM is only needed by de Sitter, but it is cheap to always store
        bound._sun_mu = float(
            ArrayWUnits.get_value_in_target_units(constants.SUN.GM, km**3 / sec**2)
        )
        # de Sitter is the precession of the origin's frame around the Sun, so
        # there is nothing to add when we are already heliocentric
        bound._de_sitter_active = (
            self._de_sitter and bound._origin_spice_id != _SUN_SPICE_ID
        )

        # Locate gamma_rel and beta_rel in the state (None if not estimated)
        entries = [] if state_vector is None else state_vector.state
        bound._gamma_key = self._parameter_key(entries, "gamma_rel")
        bound._beta_key = self._parameter_key(entries, "beta_rel")

        # The copy may have inherited a cached Sun geometry from a previous
        # binding (other origin/frame), so force a fresh SPICE call
        bound.__dict__.pop("_sun_epoch", None)
        return bound

    # endregion Constructor #
    # -----------------------#

    # -------------------------#
    #       Properties         #
    # -------------------------#
    @property
    def schwarzschild(self) -> bool:
        """Whether the Schwarzschild term is included."""
        return self._schwarzschild

    @property
    def de_sitter(self) -> bool:
        """Whether the de Sitter term is included (it is still left out for a
        heliocentric origin)."""
        return self._de_sitter

    @property
    def lense_thirring(self) -> bool:
        """Whether the Lense-Thirring term is included."""
        return self._lense_thirring

    @property
    def gamma(self) -> float:
        """Configured PPN :math:`\\gamma`, used when the state carries no
        ``gamma_rel``."""
        return self._gamma

    @property
    def beta(self) -> float:
        """Configured PPN :math:`\\beta`, used when the state carries no
        ``beta_rel``."""
        return self._beta

    @property
    def angular_momentum(self) -> ArrayWUnits | None:
        """Angular momentum per unit mass of the origin, as configured."""
        return self._angular_momentum

    @property
    def terms(self) -> list[str]:
        """Names of the terms switched on, in the order they are summed."""
        return [
            name
            for name, on in (
                ("schwarzschild", self._schwarzschild),
                ("lense_thirring", self._lense_thirring),
                ("de_sitter", self._de_sitter),
            )
            if on
        ]

    @property
    def depends_on_velocity(self) -> bool:
        """
        Whether the acceleration is a function of velocity.

        Always True: every term depends on :math:`\\dot{\\mathbf{r}}`. The
        force model reads this to add
        :math:`\\partial \\mathbf a / \\partial \\mathbf v` to the A matrix.
        """
        return True

    @property
    def ref_frame(self) -> Frame | None:
        """Propagation frame, once bound."""
        return self._ref_frame

    @property
    def origin_name(self) -> str | None:
        """Name of the propagation origin, once bound."""
        return self._origin_name

    @property
    def gamma_key(self) -> tuple | None:
        """State key ``("gamma_rel", spice_id)`` the model reads, or ``None``."""
        return self._gamma_key

    @property
    def beta_key(self) -> tuple | None:
        """State key ``("beta_rel", spice_id)`` the model reads, or ``None``."""
        return self._beta_key

    # ----------------#
    #     Helpers     #
    # ----------------#
    @classmethod
    def _parameter_key(cls, entries, name: str) -> tuple | None:
        """
        Find the state key of a PPN parameter.

        Parameters
        ----------
        entries : list of tuple
            ``StateArray.state`` entries,
            ``(name, size, estimation, dynamics, owner, value)``.
        name : str
            ``"gamma_rel"`` or ``"beta_rel"``.

        Returns
        -------
        tuple or None
            ``(name, owner spice_id)``, or ``None`` when the state does not
            carry the parameter.

        Raises
        ------
        DuplicateParameterError
            If the state carries the parameter more than once.
        OwnerlessParameterError
            If the owner of the parameter has no ``spice_id``.
        """
        # All entries with this name, keyed as (name, owner spice_id)
        keys = [
            (name, getattr(owner, "spice_id", None))
            for entry_name, _, _, _, owner, _ in entries
            if entry_name == name
        ]
        if len(keys) > 1:
            raise cls.DuplicateParameterError(
                f"The state carries {len(keys)} '{name}' entries {keys}. The PPN "
                "parameters are global: keep a single entry of each."
            )
        if keys and keys[0][1] is None:
            raise cls.OwnerlessParameterError(
                f"'{name}' is owned by an object without a spice_id. Give it a "
                "body owner (e.g. the Sun) so the propagator can place its "
                "dynamics partial in the STM."
            )
        return keys[0] if keys else None

    def _state_scalar(self, current_state: dict, key, default: float):
        """Value under ``key`` in the state, or ``default`` when it is absent."""
        if key is None or key not in current_state:
            return default
        return self._scalar_from_state(current_state[key])

    def _get_mu(self, current_state: dict):
        """
        GM of the origin [km^3/s^2], from the state when it carries
        ``("gm", origin)``.

        Raises
        ------
        UnboundModelError
            If the model is not bound to an origin.
        """
        if self._origin_mu is None:
            raise self.UnboundModelError(
                "RelativisticAcceleration is not bound to an origin. Pass it to "
                "ForceModelTranslation(relativistic_acceleration=...), or call "
                "bind(origin, frame) first."
            )
        return self._state_scalar(
            current_state, ("gm", self._origin_spice_id), self._origin_mu
        )

    def _get_sun_mu(self, current_state: dict):
        """GM of the Sun [km^3/s^2], from the state when it carries
        ``("gm", 10)``."""
        return self._state_scalar(current_state, ("gm", _SUN_SPICE_ID), self._sun_mu)

    def _get_gamma(self, current_state: dict):
        """PPN :math:`\\gamma`, from the state when it carries ``gamma_rel``."""
        return self._state_scalar(current_state, self._gamma_key, self._gamma)

    def _get_beta(self, current_state: dict):
        """PPN :math:`\\beta`, from the state when it carries ``beta_rel``."""
        return self._state_scalar(current_state, self._beta_key, self._beta)

    def _get_velocity(self, current_state: dict, body: CelestialBody):
        """
        Velocity of ``body`` relative to the origin [km/s], still traced when
        the state is.

        Raises
        ------
        MissingVelocityError
            If the state holds neither ``("velocity", spice_id)`` nor
            ``"velocity"``.
        """
        # Per-body key first, then the bare "velocity" of single-body states
        key = ("velocity", getattr(body, "spice_id", None))
        if key in current_state:
            v = current_state[key]
        elif "velocity" in current_state:
            v = current_state["velocity"]
        else:
            raise self.MissingVelocityError(
                f"RelativisticAcceleration needs the velocity, but the state has "
                f"no {key!r} or 'velocity' entry."
            )
        # Unwrap ArrayWFrame/ArrayWUnits, keep plain (or traced) arrays as is
        v = v.values if hasattr(v, "values") else v
        return np.reshape(v, 3)

    def _sun_geometry(self, epoch: float) -> np.ndarray:
        """
        :math:`(\\mathbf{R}\\times\\dot{\\mathbf{R}})/R^3` of the origin
        relative to the Sun [1/s], memoized per epoch.

        The acceleration and its partials need it at the same epoch within one
        RHS step, so it is cached to avoid repeated SPICE calls.

        Parameters
        ----------
        epoch : float
            TDB epoch (seconds past J2000).

        Returns
        -------
        numpy.ndarray
            ``(3,)`` vector, so that
            :math:`\\boldsymbol{\\Omega}_\\text{dS} = \\mu_\\odot/c^2` times it.
        """
        # Only go to SPICE when the epoch changes
        if self.__dict__.get("_sun_epoch") != epoch:
            # Origin wrt the Sun, in the propagation frame [km, km/s]
            state = SpiceManager.get_state(
                str(self._origin_spice_id), epoch, self._ref_frame, "SUN"
            ).values
            R, R_dot = state[:3], state[3:]
            # mu_sun/c^2 is left out on purpose: the Sun GM may come from the
            # state and change between calls, the geometry does not
            self._sun_cache = DynamicalUtils.cross(R, R_dot) / np.linalg.norm(R) ** 3
            self._sun_epoch = epoch
        return self._sun_cache

    def _kinematics(self, position, current_state: dict, body: CelestialBody):
        """
        Position and velocity of ``body`` and the scalars every term uses.

        Returns
        -------
        tuple
            ``(r_vec, v_vec, r, s, v2)``: position [km], velocity [km/s],
            :math:`r = |\\mathbf{r}|`, :math:`s = \\mathbf{r}\\cdot\\mathbf{v}`
            and :math:`v^2 = \\mathbf{v}\\cdot\\mathbf{v}`.
        """
        r_vec = np.reshape(position, 3)
        v_vec = self._get_velocity(current_state, body)
        return (
            r_vec,
            v_vec,
            np.linalg.norm(r_vec),
            np.dot(r_vec, v_vec),
            np.dot(v_vec, v_vec),
        )

    def _lense_thirring_bracket(self, r_vec, v_vec, r):
        """
        :math:`3 r^{-5}(\\mathbf{r}\\times\\mathbf{v})(\\mathbf{r}\\cdot\\mathbf{J})
        + r^{-3}\\,\\mathbf{v}\\times\\mathbf{J}`, the Lense-Thirring
        acceleration without :math:`(1+\\gamma)\\mu/c^2` [km^2/s^3 per km^3].
        """
        h = DynamicalUtils.cross(r_vec, v_vec)  # orbit angular momentum
        p = np.dot(r_vec, self._J)  # projection of r on the spin of the origin
        return 3.0 * p * h / r**5 + DynamicalUtils.cross(v_vec, self._J) / r**3

    # ----------------#
    #      Methods    #
    # ----------------#
    def compute_acceleration(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: CelestialBody,
    ) -> np.ndarray:
        """
        Compute the relativistic acceleration of ``body``.

        Parameters
        ----------
        position : np.ndarray
            Position of the body relative to the origin, in km.
        current_state : dict
            The propagated state, keyed by ``(name, spice_id)``.
        epoch : float
            TDB epoch (seconds past J2000); used by the de Sitter term.
        body : CelestialBody
            The propagated body.

        Returns
        -------
        np.ndarray
            ``(3,)`` acceleration, in km/s^2.
        """
        r_vec, v_vec, r, s, v2 = self._kinematics(position, current_state, body)
        mu = self._get_mu(current_state)
        gamma = self._get_gamma(current_state)
        # mu/c^2 [km], common factor of Schwarzschild and Lense-Thirring
        k = mu / self._c2

        acc = np.zeros(3)

        # Schwarzschild: radial part (potential + v^2) and along-track part (r.v)
        if self._schwarzschild:
            beta = self._get_beta(current_state)  # only this term needs beta
            acc = acc + k / r**3 * (
                (2.0 * (beta + gamma) * mu / r - gamma * v2) * r_vec
                + 2.0 * (1.0 + gamma) * s * v_vec
            )

        # Lense-Thirring: frame dragging by the spin of the origin
        if self._lense_thirring:
            acc = acc + (1.0 + gamma) * k * self._lense_thirring_bracket(r_vec, v_vec, r)

        # de Sitter: Coriolis-like Omega_dS x v, Omega_dS from the orbit about the Sun
        if self._de_sitter_active:
            omega = self._get_sun_mu(current_state) / self._c2 * self._sun_geometry(epoch)
            acc = acc + (1.0 + 2.0 * gamma) * DynamicalUtils.cross(omega, v_vec)
        return acc

    def _compute_partial_by_position(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: CelestialBody,
    ) -> np.ndarray:
        """
        Compute the partial of the relativistic acceleration with respect to
        position.

        With :math:`k = \\mu/c^2`, :math:`s = \\mathbf{r}\\cdot\\mathbf{v}`,
        :math:`\\mathbf{h} = \\mathbf{r}\\times\\mathbf{v}` and
        :math:`p = \\mathbf{r}\\cdot\\mathbf{J}`,

        .. math::

            \\frac{\\partial\\mathbf{a}_\\text{S}}{\\partial\\mathbf{r}} =
                k\\Big[2(\\beta+\\gamma)\\mu\\,(r^{-4}I - 4r^{-6}\\mathbf{r}\\mathbf{r}^{\\mathsf{T}})
                - \\gamma v^2 (r^{-3}I - 3r^{-5}\\mathbf{r}\\mathbf{r}^{\\mathsf{T}})
                + 2(1+\\gamma)(r^{-3}\\mathbf{v}\\mathbf{v}^{\\mathsf{T}}
                - 3s\\,r^{-5}\\mathbf{v}\\mathbf{r}^{\\mathsf{T}})\\Big]

        .. math::

            \\frac{\\partial\\mathbf{a}_\\text{LT}}{\\partial\\mathbf{r}} =
                (1+\\gamma)k\\Big[3\\big(-5r^{-7}p\\,\\mathbf{h}\\mathbf{r}^{\\mathsf{T}}
                + r^{-5}\\mathbf{h}\\mathbf{J}^{\\mathsf{T}}
                - r^{-5}p\\,[\\mathbf{v}]_\\times\\big)
                - 3r^{-5}(\\mathbf{v}\\times\\mathbf{J})\\mathbf{r}^{\\mathsf{T}}\\Big]

        The de Sitter term does not depend on position.

        Parameters
        ----------
        position : np.ndarray
            Position of the body relative to the origin, in km.
        current_state : dict
            The propagated state, keyed by ``(name, spice_id)``.
        epoch : float
            TDB epoch (seconds past J2000). Unused.
        body : CelestialBody
            The propagated body.

        Returns
        -------
        np.ndarray
            ``(3, 3)`` partial, in 1/s^2.
        """
        r_vec, v_vec, r, s, v2 = self._kinematics(position, current_state, body)
        mu = self._get_mu(current_state)
        gamma = self._get_gamma(current_state)
        k = mu / self._c2

        partial = np.zeros((3, 3))
        if self._schwarzschild:
            beta = self._get_beta(current_state)
            rrT = np.outer(r_vec, r_vec)
            partial = partial + k * (
                # d(r/r^4)/dr
                2.0 * (beta + gamma) * mu * (_I3 / r**4 - 4.0 * rrT / r**6)
                # d(r/r^3)/dr, v^2 does not depend on r
                - gamma * v2 * (_I3 / r**3 - 3.0 * rrT / r**5)
                # d(s v/r^3)/dr, with ds/dr = v^T
                + 2.0 * (1.0 + gamma) * (
                    np.outer(v_vec, v_vec) / r**3 - 3.0 * s * np.outer(v_vec, r_vec) / r**5
                )
            )
        if self._lense_thirring:
            J = self._J
            h = DynamicalUtils.cross(r_vec, v_vec)
            p = np.dot(r_vec, J)
            partial = partial + (1.0 + gamma) * k * (
                # d(3 p h/r^5)/dr: product rule on r^-5, p and h (dh/dr = -[v]x)
                3.0 * (
                    -5.0 * p * np.outer(h, r_vec) / r**7
                    + np.outer(h, J) / r**5
                    - p * DynamicalUtils.skew(v_vec) / r**5
                )
                # d((v x J)/r^3)/dr, only through r^-3
                - 3.0 * np.outer(DynamicalUtils.cross(v_vec, J), r_vec) / r**5
            )
        # de Sitter only depends on v, nothing to add here
        return partial

    def _compute_partial_by_velocity(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: CelestialBody,
    ) -> np.ndarray:
        """
        Compute the partial of the relativistic acceleration with respect to
        velocity.

        .. math::

            \\frac{\\partial\\mathbf{a}}{\\partial\\mathbf{v}} =
                k r^{-3}\\big[-2\\gamma\\,\\mathbf{r}\\mathbf{v}^{\\mathsf{T}}
                + 2(1+\\gamma)(\\mathbf{v}\\mathbf{r}^{\\mathsf{T}} + sI)\\big]
                + (1+\\gamma)k\\big[3r^{-5}p\\,[\\mathbf{r}]_\\times
                - r^{-3}[\\mathbf{J}]_\\times\\big]
                + (1+2\\gamma)[\\boldsymbol{\\Omega}_\\text{dS}]_\\times

        Parameters
        ----------
        position : np.ndarray
            Position of the body relative to the origin, in km.
        current_state : dict
            The propagated state, keyed by ``(name, spice_id)``.
        epoch : float
            TDB epoch (seconds past J2000); used by the de Sitter term.
        body : CelestialBody
            The propagated body.

        Returns
        -------
        np.ndarray
            ``(3, 3)`` partial, in 1/s.
        """
        r_vec, v_vec, r, s, v2 = self._kinematics(position, current_state, body)
        mu = self._get_mu(current_state)
        gamma = self._get_gamma(current_state)
        k = mu / self._c2

        partial = np.zeros((3, 3))
        if self._schwarzschild:
            # d(v^2)/dv = 2 v^T and d(s v)/dv = v r^T + s I
            partial = partial + k / r**3 * (
                -2.0 * gamma * np.outer(r_vec, v_vec)
                + 2.0 * (1.0 + gamma) * (np.outer(v_vec, r_vec) + s * _I3)
            )
        if self._lense_thirring:
            # dh/dv = [r]x and d(v x J)/dv = -[J]x
            p = np.dot(r_vec, self._J)
            partial = partial + (1.0 + gamma) * k * (
                3.0 * p * DynamicalUtils.skew(r_vec) / r**5
                - DynamicalUtils.skew(self._J) / r**3
            )
        if self._de_sitter_active:
            # Omega_dS x v is linear in v
            omega = self._get_sun_mu(current_state) / self._c2 * self._sun_geometry(epoch)
            partial = partial + (1.0 + 2.0 * gamma) * DynamicalUtils.skew(omega)
        return partial

    def _compute_partial_by_gamma(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: CelestialBody,
    ) -> np.ndarray:
        """
        Compute the partial of the relativistic acceleration with respect to
        the PPN parameter :math:`\\gamma`.

        .. math::

            \\frac{\\partial\\mathbf{a}}{\\partial\\gamma} =
                k r^{-3}\\big[(2\\mu/r - v^2)\\,\\mathbf{r} + 2s\\,\\mathbf{v}\\big]
                + k\\big[3r^{-5}p\\,\\mathbf{h} + r^{-3}\\mathbf{v}\\times\\mathbf{J}\\big]
                + 2\\,\\boldsymbol{\\Omega}_\\text{dS}\\times\\mathbf{v}

        Parameters
        ----------
        position : np.ndarray
            Position of the body relative to the origin, in km.
        current_state : dict
            The propagated state, keyed by ``(name, spice_id)``.
        epoch : float
            TDB epoch (seconds past J2000); used by the de Sitter term.
        body : CelestialBody
            The propagated body.

        Returns
        -------
        np.ndarray
            ``(3,)`` partial, in km/s^2.
        """
        r_vec, v_vec, r, s, v2 = self._kinematics(position, current_state, body)
        mu = self._get_mu(current_state)
        k = mu / self._c2

        partial = np.zeros(3)
        # Every term is linear in gamma, so each partial is just its coefficient
        if self._schwarzschild:
            partial = partial + k / r**3 * ((2.0 * mu / r - v2) * r_vec + 2.0 * s * v_vec)
        if self._lense_thirring:
            # from the (1 + gamma) factor
            partial = partial + k * self._lense_thirring_bracket(r_vec, v_vec, r)
        if self._de_sitter_active:
            # from the (1 + 2 gamma) factor
            omega = self._get_sun_mu(current_state) / self._c2 * self._sun_geometry(epoch)
            partial = partial + 2.0 * DynamicalUtils.cross(omega, v_vec)
        return partial

    def _compute_partial_by_beta(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: CelestialBody,
    ) -> np.ndarray:
        """
        Compute the partial of the relativistic acceleration with respect to
        the PPN parameter :math:`\\beta`.

        Only the Schwarzschild term depends on it:

        .. math::

            \\frac{\\partial\\mathbf{a}}{\\partial\\beta} = 2\\mu k\\,r^{-4}\\mathbf{r}

        Parameters
        ----------
        position : np.ndarray
            Position of the body relative to the origin, in km.
        current_state : dict
            The propagated state, keyed by ``(name, spice_id)``.
        epoch : float
            TDB epoch (seconds past J2000). Unused.
        body : CelestialBody
            The propagated body.

        Returns
        -------
        np.ndarray
            ``(3,)`` partial, in km/s^2; zeros without the Schwarzschild term.
        """
        if not self._schwarzschild:
            return np.zeros(3)
        # beta enters only through 2 beta mu^2/(c^2 r^4) r, no velocity needed
        r_vec = np.reshape(position, 3)
        r = np.linalg.norm(r_vec)
        mu = self._get_mu(current_state)
        return 2.0 * mu**2 / self._c2 * r_vec / r**4

    def _compute_partial_by_gm(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: CelestialBody,
        spice_id: int,
    ) -> np.ndarray | None:
        """
        Compute the partial of the relativistic acceleration with respect to a
        GM.

        The Schwarzschild and Lense-Thirring terms depend on the GM of the
        origin,

        .. math::

            \\frac{\\partial\\mathbf{a}}{\\partial\\mu} =
                \\frac{1}{c^2 r^3}\\big[(4(\\beta+\\gamma)\\mu/r - \\gamma v^2)\\,\\mathbf{r}
                + 2(1+\\gamma)s\\,\\mathbf{v}\\big]
                + \\frac{\\mathbf{a}_\\text{LT}}{\\mu},

        and the de Sitter term on the GM of the Sun,
        :math:`\\partial\\mathbf{a}/\\partial\\mu_\\odot = \\mathbf{a}_\\text{dS}/\\mu_\\odot`.

        Parameters
        ----------
        position : np.ndarray
            Position of the body relative to the origin, in km.
        current_state : dict
            The propagated state, keyed by ``(name, spice_id)``.
        epoch : float
            TDB epoch (seconds past J2000); used by the de Sitter term.
        body : CelestialBody
            The propagated body.
        spice_id : int
            SPICE ID of the body whose GM is the independent variable.

        Returns
        -------
        np.ndarray or None
            ``(3, 1)`` partial, in 1/km^2; ``None`` when no active term
            depends on that GM.
        """
        # Schwarzschild and Lense-Thirring see the origin GM, de Sitter the
        # Sun GM; any other body does not enter this model
        origin_terms = self._schwarzschild or self._lense_thirring
        on_origin = origin_terms and spice_id == self._origin_spice_id
        on_sun = self._de_sitter_active and spice_id == _SUN_SPICE_ID
        if not (on_origin or on_sun):
            return None

        r_vec, v_vec, r, s, v2 = self._kinematics(position, current_state, body)
        gamma = self._get_gamma(current_state)

        partial = np.zeros(3)
        if on_origin and self._schwarzschild:
            mu = self._get_mu(current_state)
            beta = self._get_beta(current_state)
            # 4 instead of 2: the potential part goes with mu^2
            partial = partial + (
                (4.0 * (beta + gamma) * mu / r - gamma * v2) * r_vec
                + 2.0 * (1.0 + gamma) * s * v_vec
            ) / (self._c2 * r**3)
        if on_origin and self._lense_thirring:
            # linear in mu
            partial = partial + (1.0 + gamma) / self._c2 * self._lense_thirring_bracket(
                r_vec, v_vec, r
            )
        if on_sun:
            # linear in mu_sun through Omega_dS
            partial = partial + (1.0 + 2.0 * gamma) / self._c2 * DynamicalUtils.cross(
                self._sun_geometry(epoch), v_vec
            )
        return np.reshape(partial, (3, 1))

    def to_dict(self) -> dict:
        """
        Serialize the configuration; the binding is not saved.

        Returns
        -------
        dict
            The constructor arguments, with ``angular_momentum`` as its
            ``{"values", "units"}`` form.
        """
        return {
            "schwarzschild": self._schwarzschild,
            "de_sitter": self._de_sitter,
            "lense_thirring": self._lense_thirring,
            "gamma": self._gamma,
            "beta": self._beta,
            "angular_momentum": awu_to_dict(self._angular_momentum),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RelativisticAcceleration":
        """
        Rebuild a model from :meth:`to_dict`.

        Parameters
        ----------
        data : dict
            Output of :meth:`to_dict`.

        Returns
        -------
        RelativisticAcceleration
            The unbound model.
        """
        return cls(
            schwarzschild=data.get("schwarzschild", True),
            de_sitter=data.get("de_sitter", False),
            lense_thirring=data.get("lense_thirring", False),
            gamma=data.get("gamma", 1.0),
            beta=data.get("beta", 1.0),
            angular_momentum=awu_from_dict(data.get("angular_momentum")),
        )
