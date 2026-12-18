# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    DynamicModel,
    Units,
    Frame,
    ArrayWUnits,
    Body,
    Spacecraft,
    StateArray,
    Maneuver,
    CelestialBody,
    DynamicalUtils,
)
from autograd.numpy.numpy_boxes import ArrayBox
import scarabaeus.utils.NumpyWrapper as np
import re
import warnings


# ------------------#
#  Generate Units  #
# ------------------#
km, sec, rad, N, m, kN, kg, unitless = Units.get_units(["km", "sec", "rad", "N", "m", "kN", "kg", "unitless"])


# --------------------#
#  Class Definition  #
# --------------------#
class FiniteBurn(DynamicModel):
    """ Models the acceleration induced by a finite-duration burn with estimable
    thrust magnitude and pointing-bias parameters.

    This model represents a continuous thrust arc in which the spacecraft
    acceleration is computed from the commanded thrust magnitude, the spacecraft
    mass, and the thrust direction. In addition to the nominal maneuver
    polynomials, the model supports three estimable parameters read from the
    propagated state ``current_state``:

    * ``k_thrust`` (unitless): multiplicative scale factor on thrust magnitude.
    * ``dRA`` (rad): additive right-ascension bias applied to the nominal thrust
      direction.
    * ``dDEC`` (rad): additive declination bias applied to the nominal thrust
      direction.

    The acceleration is computed as

    .. math::

        \\mathbf{a}(t)
        = \\frac{k_{\\mathrm{thrust}}\\,T(t)}{m(t)}\\,\\hat{\\mathbf{u}}(t)

    where :math:`T(t)` is the thrust magnitude in kN and :math:`m(t)` is
    spacecraft mass in kg; dividing kN by kg gives km/s^2 directly.
    The unit direction :math:`\\hat{\\mathbf{u}}(t)` is formed
    from biased angles

    .. math::

        \\alpha(t) = \\alpha_0(t) + d\\alpha,\\qquad
        \\delta(t) = \\delta_0(t) + d\\delta,

    with

    .. math::

        \\hat{\\mathbf{u}}(\\alpha,\\delta) =
        \\begin{bmatrix}
        \\cos\\delta\\cos\\alpha \\\\
        \\cos\\delta\\sin\\alpha \\\\
        \\sin\\delta
        \\end{bmatrix}.

    The angles and :math:`\\hat{\\mathbf{u}}` are in the thrust frame chosen
    by ``frame``. In ``"inertial"`` (the default) that is ``base_frame``
    itself. In ``"CVN"`` it is the velocity-aligned triad of
    :meth:`~scarabaeus.DynamicalUtils.cvn` (Y along the velocity, Z along the
    orbit normal, X completing the set), built from the state relative to the
    propagation origin, and the direction is rotated to ``base_frame`` by the
    CVN to inertial DCM :math:`C`:

    .. math::

        \\mathbf{a}(t)
        = \\frac{k_{\\mathrm{thrust}}\\,T(t)}{m(t)}\\,C\\,\\hat{\\mathbf{u}}(t)

    so ``dRA`` turns the thrust about the orbit normal and ``dDEC`` tilts it
    out of the orbit plane.

    The nominal angles :math:`(\\alpha_0,\\delta_0)` are obtained in one of two
    ways:

    1. If the maneuver object provides ``maneuver.ra`` and ``maneuver.dec``
       polynomials, they are evaluated directly.
    2. Otherwise, the direction is derived from the evaluated direction-component
       polynomials ``maneuver.ux``, ``maneuver.uy``, ``maneuver.uz`` by
       normalization and conversion to :math:`(\\alpha_0,\\delta_0)`.

    Parameters
    ----------
    spacecraft : Spacecraft
        Spacecraft object providing the mass model ``spacecraft.mass(epoch)``
        used in the thrust-to-acceleration conversion.
    base_frame : Frame
        Reference frame in which the burn acceleration is returned.
    maneuver : Maneuver
        Maneuver definition providing thrust magnitude and direction
        polynomials. Required fields are ``thrust`` and either the ``ra`` and
        ``dec`` polynomials, or the ``ux``, ``uy``, ``uz`` direction-component
        polynomials, in the thrust frame.
    frame : str, optional
        Thrust frame the maneuver direction and the RA/DEC biases are given
        in, one of :attr:`THRUST_FRAMES` matched without regard to case:
        ``"inertial"`` (``base_frame``, the default) or ``"CVN"``.

    Raises
    ------
    InvalidThrustFrameError
        If ``frame`` is not one of :attr:`THRUST_FRAMES`.

    See Also
    --------
    scarabaeus.CannonballSRP : Reads an estimable SRP scale factor from the state the same way.
    scarabaeus.Maneuver : Provides maneuver polynomials for thrust magnitude and direction.
    scarabaeus.Spacecraft : Provides mass model required for thrust-to-acceleration conversion.
    scarabaeus.ImpulsiveBurn : Instantaneous delta-v model.

    Notes
    -----
    The estimable parameters are read from the propagated state on every
    evaluation, keyed by ``(name, spice_id)`` of the owner. Expected state
    entries are of the form:

    .. code-block:: python

        ("k_thrust", 1, "estimated", "static", owner, ArrayWUnits(1.0, None))
        ("dRA",      1, "estimated", "static", owner, ArrayWUnits(0.0, "rad"))
        ("dDEC",     1, "estimated", "static", owner, ArrayWUnits(0.0, "rad"))

    The parameter resolution priority is (see :meth:`_get_param`):
    (1) ``current_state[(name, spice_id)]`` if present, (2) a value a caller
    pushed into :attr:`k_thrust_map`, :attr:`dra_map` or :attr:`ddec_map`,
    (3) an indexed entry such as ``("k_thrust1", spice_id)`` in
    ``current_state``, (4) a conservative fallback (``k_thrust=1``, ``dRA=0``,
    ``dDEC=0``).

    The model provides analytic partial derivatives:
    :math:`\\partial\\mathbf{a}/\\partial k_{\\mathrm{thrust}}` of shape (3, 1)
    and :math:`\\partial\\mathbf{a}/\\partial[d\\alpha,\\ d\\delta]` of shape
    (3, 2). In the inertial thrust frame the acceleration does not depend on
    the spacecraft state, so :meth:`_compute_partial_by_position` and
    :meth:`_compute_partial_by_velocity` return zeros. In CVN the frame
    follows the orbit, so both carry the rotation of the frame, and
    :attr:`depends_on_velocity` asks the propagator for the velocity block.

    The RA/DEC bias parameterization becomes ill-conditioned near the poles
    (:math:`\\cos\\delta \\to 0`). If near-polar thrusting is expected, a local
    tangent-plane perturbation may be preferable.

    Examples
    --------
    .. code-block:: python

        import scarabaeus as scb

        # Define estimable parameters in the state
        state = [
            ("position", 3, "estimated", "dynamic", sc, scb.ArrayWUnits([7000, 0, 0], "km")),
            ("velocity", 3, "estimated", "dynamic", sc, scb.ArrayWUnits([0, 7.5, 0], "km/s")),
            ("k_thrust", 1, "estimated", "static",  sc, scb.ArrayWUnits(1.0, None)),
            ("dRA",      1, "estimated", "static",  sc, scb.ArrayWUnits(0.0, "rad")),
            ("dDEC",     1, "estimated", "static",  sc, scb.ArrayWUnits(0.0, "rad")),
        ]
        state_vector = scb.StateArray(epoch=epochs[0], frame="J2000", origin=scb.CelestialBody("Earth"), state=state)

        # Create the model
        fb = FiniteBurn(spacecraft=sc, base_frame="J2000", maneuver=man)

        # During OD/filtering, override values through current_state:
        current_state = {
            ("k_thrust", sc.spice_id): 0.98,
            ("dRA",      sc.spice_id): 2e-4,
            ("dDEC",     sc.spice_id): -1e-4,
        }
        a = fb.compute_acceleration(position=r_sc, current_state=current_state, epoch=t, body=sc)
    """

    # Thrust frames the direction can be given in, canonical spelling.
    THRUST_FRAMES = ("inertial", "CVN")

    # ---------------#
    # region Errors #
    # ---------------#

    class InvalidThrustFrameError(ValueError):
        """``frame`` is not one of :attr:`FiniteBurn.THRUST_FRAMES`.

        The thrust direction is given either in the propagation frame
        (``"inertial"``) or in the velocity-aligned ``"CVN"`` triad.
        """

    # endregion Errors #
    # ------------------#

    # --------------------#
    # region Constructor #
    # --------------------#

    # Parameter name -> the name without its maneuver index (_base_param_name)
    _BASE_PARAM_NAMES: dict = {}

    def __init__(
        self,
        spacecraft: Spacecraft,
        base_frame: Frame,
        maneuver: Maneuver,
        frame: str = "inertial",
    ):
        # take in arguments
        self.maneuver = maneuver
        self._ref_frame = base_frame
        self._spacecraft = spacecraft

        frames = {name.lower(): name for name in self.THRUST_FRAMES}
        key = str(frame).strip().lower()
        if key not in frames:
            raise self.InvalidThrustFrameError(
                f"FiniteBurn frame {frame!r} is not supported; use one of "
                f"{', '.join(self.THRUST_FRAMES)}."
            )
        self._frame = frames[key]

        # Estimable burn parameters are read from the propagated state on every
        # evaluation (see _get_param). These maps stay as an override hook for
        # callers that push a value in directly.
        self._k_thrust_map: dict[int, float] = {}
        self._dra_map: dict[int, float] = {}
        self._ddec_map: dict[int, float] = {}

    # -------------------------#
    # region ====> Properties #
    # -------------------------#

    @property
    def ref_frame(self) -> Frame:
        """
        Reference frame in which the finite-burn acceleration is expressed.
        """
        return self._ref_frame

    @property
    def spacecraft(self) -> Spacecraft:
        """
        Spacecraft providing the mass model used to convert thrust to acceleration.
        """
        return self._spacecraft

    @property
    def frame(self) -> str:
        """
        Thrust frame the maneuver direction and the RA/DEC biases are given in,
        ``"inertial"`` or ``"CVN"``.
        """
        return self._frame

    @property
    def depends_on_velocity(self) -> bool:
        """
        True when the thrust frame is CVN, which follows the velocity, so the
        acceleration has a non-zero velocity partial.
        """
        return self._frame == "CVN"

    @property
    def k_thrust_map(self) -> dict[int, float]:
        """
        Caller-supplied thrust scale-factor overrides (unitless), keyed by owner
        ``spice_id``.

        Empty by default; an entry here is used only when ``current_state`` holds
        no ``("k_thrust", spice_id)`` entry (see :meth:`_get_param`).
        """
        return self._k_thrust_map

    @property
    def dra_map(self) -> dict[int, float]:
        """
        Caller-supplied right-ascension bias overrides, in rad, keyed by owner
        ``spice_id``.

        Empty by default; an entry here is used only when ``current_state`` holds
        no ``("dRA", spice_id)`` entry (see :meth:`_get_param`).
        """
        return self._dra_map

    @property
    def ddec_map(self) -> dict[int, float]:
        """
        Caller-supplied declination bias overrides, in rad, keyed by owner
        ``spice_id``.

        Empty by default; an entry here is used only when ``current_state`` holds
        no ``("dDEC", spice_id)`` entry (see :meth:`_get_param`).
        """
        return self._ddec_map

    @property
    def has_direction_angles(self) -> bool:
        """
        True if maneuver provides ra/dec polynomials directly; otherwise direction is derived from ux/uy/uz.
        """
        return hasattr(self.maneuver, "ra") and hasattr(self.maneuver, "dec")

    @property
    def estimable_parameter_names(self) -> tuple[str, ...]:
        """
        Names of estimable parameters handled by this model.

        Base names: each may carry a maneuver index (``k_thrust1``,
        ``u_vec2``, ...). ``u_vec`` and ``dRA`` / ``dDEC`` are alternative
        ways of estimating the pointing and do not go on the same leg (see
        :meth:`_pointing_u_vec`).

        Returns
        -------
        tuple of str
            ``("k_thrust", "dRA", "dDEC", "u_vec")``.
        """
        return ("k_thrust", "dRA", "dDEC", "u_vec")

    # endregion => Properties  #
    # -------------------------#

    # ----------------#
    # region Methods #
    # ----------------#

    def _base_param_name(self, name: str) -> str:
        """
        Strip a trailing maneuver index from an estimable-parameter name.

        Parameters
        ----------
        name : str
            Parameter name, possibly indexed, e.g. ``"dRA2"``.

        Returns
        -------
        str
            The name with surrounding whitespace and trailing digits removed.

        Examples
        --------
        .. code-block:: python

            fb._base_param_name("k_thrust")   # "k_thrust"
            fb._base_param_name("k_thrust1")  # "k_thrust"
            fb._base_param_name("dRA2")       # "dRA"
            fb._base_param_name("dDEC3")      # "dDEC"

        The result is remembered per name: the burn looks its parameters up in
        the state at every evaluation, and the names never change.
        """
        base = self._BASE_PARAM_NAMES.get(name)
        if base is None:
            base = re.sub(r"\d+$", "", str(name).strip())
            self._BASE_PARAM_NAMES[name] = base
        return base

    def _get_param(
        self, current_state: dict, body: Body, name: str, default: float
    ) -> float:
        """
        Resolve an estimable burn parameter for one owner.

        The lookup order is:

        1. ``current_state[(name, spice_id)]``, so an estimated burn parameter
           takes effect;
        2. a value a caller pushed into :attr:`k_thrust_map`, :attr:`dra_map` or
           :attr:`ddec_map`;
        3. the first ``current_state`` entry of the same owner whose name with its
           maneuver index stripped equals ``name``, e.g. ``("dRA2", spice_id)``;
        4. ``default``.

        Parameters
        ----------
        current_state : dict
            The propagated state, keyed by ``(name, spice_id)``.
        body : Body
            Owner of the parameter. A body without a ``spice_id`` always gets
            ``default``.
        name : str
            Base parameter name: ``"k_thrust"``, ``"dRA"`` or ``"dDEC"``.
        default : float
            Value returned when no entry is found.

        Returns
        -------
        float or ArrayBox
            The parameter value, or the traced box when autograd is tracing (see
            :meth:`~scarabaeus.DynamicModel._scalar_from_state`).
        """
        spice_id = getattr(body, "spice_id", None)

        if spice_id is not None:
            # 1) propagated state
            key = (name, spice_id)
            if key in current_state:
                val = current_state[key]
                return self._scalar_from_state(val)

            # 2) caller-supplied override
            if name == "k_thrust" and spice_id in self._k_thrust_map:
                return self._k_thrust_map[spice_id]
            if name == "dRA" and spice_id in self._dra_map:
                return self._dra_map[spice_id]
            if name == "dDEC" and spice_id in self._ddec_map:
                return self._ddec_map[spice_id]

            # also allow indexed names in current_state, e.g. k_thrust1, dRA2, dDEC3
            for (k_name, k_sid), val in current_state.items():
                if k_sid != spice_id:
                    continue
                if self._base_param_name(k_name) != name:
                    continue
                return self._scalar_from_state(val)

        # 3) fallback
        return default

    def _evaluate_polynomial(self, values, t):
        """
        Evaluates a 6th-order polynomial or returns a scalar value with units.

        Parameters
        ----------
        values : ArrayWUnits
            An object containing the polynomial coefficients or a scalar value, along with associated units.
            If `values.values` is a scalar (float or int), it is returned as is.
            If `values.values` is a sequence (list, tuple, np.ndarray, or ArrayBox) of length 7, it is interpreted as
            the coefficients of a 6th-order polynomial in descending order of degree.
        t : float or int
            The value at which to evaluate the polynomial.

        Returns
        -------
        ArrayWUnits
            The evaluated polynomial (or scalar value) with the same units as the input.

        Raises
        ------
        ValueError
            If `values.values` is a sequence but does not contain exactly 7 elements.
        """
        match values.size:
            case 1:
                # Scalar input — return directly.
                return values
            case 7:
                # Evaluate the 6th-order polynomial: y = c6*t^6 + c5*t^5 + ... + c0
                # values.values is in descending order of degree (index 0 = t^6
                # coefficient, index 6 = constant term), so values.values[i]
                # pairs directly with exponent (6 - i) -- no reversal needed.
                # Coefficients carry units [base_unit/s^i]; multiplication by t^i [s^i]
                # cancels the time dependence, so the result always carries the base unit.
                y = sum(values.values[i] * t ** (6 - i) for i in range(7))
                base_unit = (
                    values.units[-1]
                    if isinstance(values.units, (list, np.ndarray))
                    else values.units
                )
                return ArrayWUnits(y, base_unit)
            case _:
                raise ValueError(
                    f"Expected scalar or 6th order polynomial. Received size {values.size}."
                )

    def _u_hat_from_ra_dec(self, ra: float, dec: float) -> np.ndarray:
        """
        Compute the unit vector in Cartesian coordinates from right ascension and declination.

        Parameters
        ----------
        ra : float
            Right ascension angle in radians.
        dec : float
            Declination angle in radians.

        Returns
        -------
        np.ndarray
            A 3-element numpy array representing the unit vector [x, y, z] in Cartesian coordinates.
        """
        cdec = np.cos(dec)
        return np.array([cdec * np.cos(ra), cdec * np.sin(ra), np.sin(dec)])

    def _d_u_hat_d_ra(self, ra: float, dec: float) -> np.ndarray:
        """
        Compute the partial derivative of the unit vector with respect to right ascension (ra).

        Given the right ascension (ra) and declination (dec) angles, this method returns the derivative
        of the unit vector in Cartesian coordinates with respect to ra.

        Parameters
        ----------
        ra : float
            Right ascension angle in radians.
        dec : float
            Declination angle in radians.

        Returns
        -------
        np.ndarray
            A 3-element array representing the derivative of the unit vector with respect to ra.
        """
        cdec = np.cos(dec)
        return np.array([-cdec * np.sin(ra), cdec * np.cos(ra), 0.0])

    def _d_u_hat_d_dec(self, ra: float, dec: float) -> np.ndarray:
        """
        Compute the partial derivative of the unit vector with respect to declination.

        Given right ascension (ra) and declination (dec), this method returns the derivative
        of the unit vector in spherical coordinates with respect to the declination angle.

        Parameters
        ----------
        ra : float
            Right ascension angle in radians.
        dec : float
            Declination angle in radians.

        Returns
        -------
        np.ndarray
            A 3-element array representing the derivative of the unit vector with respect to declination.
        """
        sdec = np.sin(dec)
        cdec = np.cos(dec)
        return np.array([-sdec * np.cos(ra), -sdec * np.sin(ra), cdec])

    def _nominal_ra_dec(self, epoch: float) -> tuple[float, float]:
        """
        Nominal thrust RA/DEC at ``epoch``, memoized per epoch.

        :meth:`compute_acceleration` and the thrust partials all request the nominal
        pointing at the same epoch within one RHS step, so the (epoch-only)
        polynomial evaluation is computed once and reused. Delegates the actual
        computation to :meth:`_compute_nominal_ra_dec`.

        Parameters
        ----------
        epoch : float
            Epoch at which to evaluate the nominal thrust direction, in ephemeris
            time (seconds past J2000).

        Returns
        -------
        tuple of float
            ``(ra, dec)`` nominal right ascension and declination in radians.
        """
        if self.__dict__.get("_radec_epoch") != epoch:
            self._radec_cache = self._compute_nominal_ra_dec(epoch)
            self._radec_epoch = epoch
        return self._radec_cache

    def _state_u_vec(self, current_state: dict, body: Body):
        """
        The burn leg's ``u_vec`` state entry for this owner, if it carries one.

        Each burn leg carries its own direction state, ``u_vec`` or an indexed
        ``u_vec1``, ``u_vec2``, ...; a leg only ever sees its own. Whether the
        burn is pointed along it is decided by :meth:`_pointing_u_vec`.

        Parameters
        ----------
        current_state : dict
            The propagated state, keyed by ``(name, spice_id)``.
        body : Body
            Owner of the burn.

        Returns
        -------
        numpy.ndarray or ArrayBox or None
            ``(3,)`` direction in the thrust frame (not necessarily unit
            length), still traced when the state is, or ``None`` when the leg
            has no ``u_vec`` entry.
        """
        spice_id = getattr(body, "spice_id", None)
        if spice_id is None:
            return None
        value = current_state.get(("u_vec", spice_id))
        if value is None:
            for key, val in current_state.items():
                if (
                    isinstance(key, tuple)
                    and len(key) == 2
                    and key[1] == spice_id
                    and self._base_param_name(key[0]) == "u_vec"
                ):
                    value = val
                    break
        if value is None:
            return None
        return value.values if hasattr(value, "values") else value

    def _has_pointing_bias(self, current_state: dict, body: Body) -> bool:
        """
        True when the burn's pointing is corrected through ``dRA`` / ``dDEC``.

        That is, the state carries a ``dRA*`` or ``dDEC*`` entry for this owner,
        or a caller pushed one into :attr:`dra_map` / :attr:`ddec_map`.

        Parameters
        ----------
        current_state : dict
            The propagated state, keyed by ``(name, spice_id)``.
        body : Body
            Owner of the burn.

        Returns
        -------
        bool
        """
        spice_id = getattr(body, "spice_id", None)
        if spice_id is None:
            return False
        if spice_id in self._dra_map or spice_id in self._ddec_map:
            return True
        return any(
            isinstance(key, tuple)
            and len(key) == 2
            and key[1] == spice_id
            and self._base_param_name(key[0]) in ("dRA", "dDEC")
            for key in current_state
        )

    def _pointing_u_vec(self, current_state: dict, body: Body):
        """
        The ``u_vec`` state the burn is pointed along, or ``None``.

        The pointing is resolved in this order:

        1. ``dRA`` / ``dDEC`` in the state (or pushed by a caller): the
           maneuver's ra/dec plus those biases; a ``u_vec`` state is then not
           used for the pointing.
        2. otherwise the leg's ``u_vec`` state, so an estimated or optimized
           direction takes effect;
        3. otherwise the maneuver's ra/dec.

        Parameters
        ----------
        current_state : dict
            The propagated state.
        body : Body
            Owner of the burn.

        Returns
        -------
        numpy.ndarray or ArrayBox or None
            The ``(3,)`` direction for case 2, ``None`` for cases 1 and 3.
        """
        if self._has_pointing_bias(current_state, body):
            return None
        return self._state_u_vec(current_state, body)

    def _pointing_ra_dec(self, current_state: dict, body: Body, epoch: float):
        """
        Nominal thrust RA/DEC, before ``dRA`` / ``dDEC`` are added.

        From the leg's ``u_vec`` state when :meth:`_pointing_u_vec` picks it,
        otherwise from the maneuver.

        Parameters
        ----------
        current_state : dict
            The propagated state.
        body : Body
            Owner of the burn.
        epoch : float
            Epoch, in TDB seconds, used for the maneuver's pointing.

        Returns
        -------
        tuple
            ``(ra, dec)`` in radians, before ``dRA`` / ``dDEC`` are added.
        """
        u = self._pointing_u_vec(current_state, body)
        if u is None:
            return self._nominal_ra_dec(epoch)
        u_norm = np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
        if not isinstance(u_norm, np.autograd_types) and u_norm == 0:
            raise ValueError("FiniteBurn: u_vec state has zero norm; cannot derive RA/DEC.")
        return np.arctan2(u[1], u[0]), np.arcsin(u[2] / u_norm)

    def _thrust_at(self, epoch: float) -> ArrayWUnits:
        """
        Nominal thrust magnitude at ``epoch``, memoized per epoch.

        Evaluated by :meth:`compute_acceleration` and the thrust partials at the
        same epoch within one RHS step, so the thrust polynomial is evaluated once
        and reused.

        Parameters
        ----------
        epoch : float
            Epoch at which to evaluate the thrust polynomial, in ephemeris time
            (seconds past J2000).

        Returns
        -------
        ArrayWUnits
            Nominal thrust magnitude at ``epoch`` (force units, e.g. Newtons).
        """
        if self.__dict__.get("_thrust_epoch") != epoch:
            self._thrust_cache = self._evaluate_polynomial(self.maneuver.thrust, epoch)
            self._thrust_epoch = epoch
        return self._thrust_cache

    def _thrust_over_mass(self, epoch: float) -> float:
        """
        Nominal thrust over spacecraft mass at ``epoch``, km/s^2, memoized.

        The acceleration and the thrust partials all need it at the same epoch
        within one RHS step. :meth:`_thrust_at` and the spacecraft's ``mass``
        return the same objects for repeated calls at one epoch, so the quotient
        is reused while both are those objects; a new epoch or a new mass
        profile gives new objects and a new quotient.

        The mass changes at every epoch of a burn while the units of thrust
        and mass do not, so the factor taking ``thrust units / mass units`` to
        km/s^2 is found once per pair of units and the quotient itself is
        taken on the values.

        Parameters
        ----------
        epoch : float
            Epoch, in TDB seconds.

        Returns
        -------
        float
            :math:`T(t) / m(t)`, km/s^2.
        """
        T = self._thrust_at(epoch)
        m_sc = self._spacecraft.mass(epoch)
        memo = self.__dict__.get("_thrust_over_mass_memo")
        if memo is None or memo[0] is not T or memo[1] is not m_sc:
            T_units, m_units = T.units, m_sc.units
            scale = self.__dict__.get("_thrust_over_mass_scale")
            if scale is None or scale[0] is not T_units or scale[1] is not m_units:
                unit_quotient = ArrayWUnits(1.0, T_units) / ArrayWUnits(1.0, m_units)
                factor = float(unit_quotient.convert_to(km / sec**2).values)
                scale = (T_units, m_units, factor)
                self._thrust_over_mass_scale = scale
            # T * m^-1, as the units arithmetic takes the quotient
            memo = (T, m_sc, float(T.values * (1.0 / m_sc.values) * scale[2]))
            self._thrust_over_mass_memo = memo
        return memo[2]

    def _thrust_dcm(
        self, position, current_state: dict, body: Body, derivatives: bool = False
    ) -> tuple:
        """
        Thrust frame to ``base_frame`` rotation and, optionally, its derivatives.

        Parameters
        ----------
        position : numpy.ndarray or ArrayBox
            ``(3,)`` position relative to the propagation origin, km.
        current_state : dict
            The propagated state, from which the velocity is read in CVN.
        body : Body
            The spacecraft.
        derivatives : bool, optional
            Also return the derivatives. Defaults to ``False``.

        Returns
        -------
        tuple
            ``(C, D_r, D_v)`` as returned by
            :meth:`~scarabaeus.DynamicalUtils.cvn`. In the inertial frame ``C``
            is the identity and ``D_r`` and ``D_v`` are ``None``.
        """
        if self._frame != "CVN":
            return np.eye(3), None, None
        velocity = DynamicalUtils.velocity_from_state(current_state, body)
        return DynamicalUtils.cvn(position, velocity, derivatives=derivatives)

    def _thrust_acceleration_in_frame(
        self, current_state: dict, epoch: float, body: Body
    ) -> ArrayWUnits:
        """
        Burn acceleration expressed in the thrust frame, before rotation.

        Parameters
        ----------
        current_state : dict
            The propagated state, from which ``k_thrust``, ``dRA`` and ``dDEC``
            are read.
        epoch : float
            Epoch at which the thrust, mass and nominal angles are evaluated, in
            TDB seconds.
        body : Body
            Owner of the burn parameters.

        Returns
        -------
        ArrayWUnits
            ``(3,)`` acceleration in the thrust frame, km/s^2.
        """
        T_over_m = ArrayWUnits(self._thrust_over_mass(epoch), km / sec**2)
        k_thrust, dRA, dDEC = (
            DynamicalUtils._raw(self._get_param(current_state, body, name, default))
            for name, default in (("k_thrust", 1.0), ("dRA", 0.0), ("dDEC", 0.0))
        )
        ra0, dec0 = self._pointing_ra_dec(current_state, body, epoch)
        u_hat = DynamicalUtils._raw(self._u_hat_from_ra_dec(ra0 + dRA, dec0 + dDEC))
        return T_over_m * ArrayWUnits(k_thrust * u_hat, unitless)

    def _compute_nominal_ra_dec(self, epoch: float) -> tuple[float, float]:
        """
        Evaluate the nominal thrust direction as right ascension / declination.

        The nominal pointing is taken directly from the ``maneuver.ra`` / ``maneuver.dec``
        polynomials when present; otherwise it is derived by evaluating the
        ``maneuver.(ux, uy, uz)`` direction polynomials, normalizing, and converting
        the unit direction to angles.

        Parameters
        ----------
        epoch : float
            Epoch at which to evaluate the nominal thrust direction, in ephemeris
            time (seconds past J2000).

        Returns
        -------
        tuple of float
            ``(ra, dec)`` nominal right ascension and declination in radians.

        Raises
        ------
        ValueError
            If the derived direction vector ``(ux, uy, uz)`` has zero norm, so that
            RA/DEC cannot be defined.
        """
        if hasattr(self.maneuver, "ra") and hasattr(self.maneuver, "dec"):
            if self.maneuver.ra is None or self.maneuver.dec is None:
                pass
            else:
                ra_awu  = self._evaluate_polynomial(self.maneuver.ra,  epoch)
                dec_awu = self._evaluate_polynomial(self.maneuver.dec, epoch)
                ra0  = float(ra_awu.values)
                dec0 = float(dec_awu.values)
                ra_unit = str(ra_awu.units[0] if isinstance(ra_awu.units, (list, np.ndarray)) else ra_awu.units)
                if 'deg' in ra_unit:
                    ra0  = np.radians(ra0)
                    dec0 = np.radians(dec0)
                return ra0, dec0

        # fallback: derive from ux,uy,uz
        ux = float(self._evaluate_polynomial(self.maneuver.ux, epoch).values)
        uy = float(self._evaluate_polynomial(self.maneuver.uy, epoch).values)
        uz = float(self._evaluate_polynomial(self.maneuver.uz, epoch).values)
        u = np.array([ux, uy, uz])

        # Normalize to be safe (polynomials may drift slightly)
        un = np.linalg.norm(u)
        if un == 0:
            raise ValueError(
                "FiniteBurn: direction vector norm is zero; cannot derive RA/DEC."
            )
        u = u / un

        ra0 = np.arctan2(u[1], u[0])
        dec0 = np.arcsin(np.clip(u[2], -1.0, 1.0))
        return float(ra0), float(dec0)

    def compute_acceleration(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: CelestialBody,
    ) -> np.ndarray:
        """
        Compute the acceleration vector due to finite burn thrust.

        Parameters
        ----------
        position : np.ndarray
            Position vector (not directly used in calculation).
        current_state : dict
            Dictionary containing estimable parameters including thrust scaling factor
            and thrust direction offsets.
        epoch : float
            Epoch at which to evaluate thrust and spacecraft mass.
        body : CelestialBody
            Celestial body reference for parameter lookup.

        Returns
        -------
        np.ndarray
            Acceleration vector in km/s^2 due to thrust.

        Notes
        -----
        The method computes thrust acceleration using a cannonball-style model with
        estimable parameters:
        - k_thrust: thrust magnitude scaling factor (default 1.0)
        - dRA: right ascension offset (default 0.0 rad)
        - dDEC: declination offset (default 0.0 rad)

        The thrust direction is specified in RA/DEC coordinates and combined with
        the nominal thrust direction to obtain the final acceleration vector, in
        the thrust frame; a CVN direction is then rotated to ``base_frame``.
        """

        # estimable params (Cannonball-style)
        k_thrust = self._get_param(
            current_state, body, "k_thrust", default=1.0
        )  # unitless
        dRA = self._get_param(current_state, body, "dRA", default=0.0)  # rad
        dDEC = self._get_param(current_state, body, "dDEC", default=0.0)  # rad

        ra0, dec0 = self._pointing_ra_dec(current_state, body, epoch)
        ra = ra0 + dRA
        dec = dec0 + dDEC

        u_hat = self._u_hat_from_ra_dec(ra, dec)
        if self._frame == "CVN":
            dcm, _, _ = self._thrust_dcm(position, current_state, body)
            u_hat = dcm @ u_hat

        a_norm = k_thrust * self._thrust_over_mass(epoch)  # km/s^2

        return a_norm * u_hat  # km/s^2

    def _compute_partial_by_position(
        self, position, current_state, epoch, body
    ) -> np.ndarray:
        """
        Compute the partial of the burn acceleration with respect to position.

        In the inertial thrust frame the thrust does not depend on the
        spacecraft position, so this partial is zero. In CVN the orbit normal
        moves with the position, so with :math:`\\mathbf{a}_c` the acceleration
        in the thrust frame

        .. math::

            \\frac{\\partial\\mathbf{a}}{\\partial\\mathbf{r}}
            = \\sum_j a_{c,j}\\,\\frac{\\partial C_{:,j}}{\\partial\\mathbf{r}}

        Parameters
        ----------
        position : np.ndarray
            Current position vector (3,) in km, relative to the propagation
            origin.
        current_state : dict
            The propagated state, from which the velocity and the burn
            parameters are read.
        epoch : float
            Current epoch in TDB seconds.
        body : object
            Target body.

        Returns
        -------
        np.ndarray
            (3, 3) Jacobian, in 1/s^2.
        """
        if self._frame != "CVN":
            return np.zeros((3, 3))
        _, D_r, _ = self._thrust_dcm(position, current_state, body, derivatives=True)
        return DynamicalUtils.body_vector_jacobian(
            self._thrust_acceleration_in_frame(current_state, epoch, body).values, D_r
        )

    def _compute_partial_by_velocity(
        self, position, current_state, epoch, body
    ) -> np.ndarray:
        """
        Compute the partial of the burn acceleration with respect to velocity.

        Non-zero only in CVN, where the thrust frame follows the velocity:

        .. math::

            \\frac{\\partial\\mathbf{a}}{\\partial\\mathbf{v}}
            = \\sum_j a_{c,j}\\,\\frac{\\partial C_{:,j}}{\\partial\\mathbf{v}}

        Parameters
        ----------
        position : np.ndarray
            Current position vector (3,) in km, relative to the propagation
            origin.
        current_state : dict
            The propagated state, from which the velocity and the burn
            parameters are read.
        epoch : float
            Current epoch in TDB seconds.
        body : object
            Target body.

        Returns
        -------
        np.ndarray
            (3, 3) Jacobian, in 1/s.
        """
        if self._frame != "CVN":
            return np.zeros((3, 3))
        _, _, D_v = self._thrust_dcm(position, current_state, body, derivatives=True)
        return DynamicalUtils.body_vector_jacobian(
            self._thrust_acceleration_in_frame(current_state, epoch, body).values, D_v
        )

    def _compute_partial_by_k_thrust(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: Body,
    ) -> np.ndarray:
        """
        Compute the partial of the burn acceleration with respect to ``k_thrust``.

        .. math::

            \\frac{\\partial\\mathbf{a}}{\\partial k_{\\mathrm{thrust}}}
            = \\frac{T(t)}{m(t)}\\,\\hat{\\mathbf{u}}(\\alpha_0 + d\\alpha,\\,
            \\delta_0 + d\\delta)

        Parameters
        ----------
        position : np.ndarray
            Current position vector of the spacecraft. Unused.
        current_state : dict
            The propagated state, from which ``dRA`` and ``dDEC`` are read.
        epoch : float
            Epoch at which the thrust and spacecraft mass are evaluated, in TDB
            seconds.
        body : Body
            Owner of the burn parameters.

        Returns
        -------
        np.ndarray
            (3, 1) partial, in km/s^2.
        """
        T_over_m = self._thrust_over_mass(epoch)  # km/s^2

        ra0, dec0 = self._pointing_ra_dec(current_state, body, epoch)
        dRA = self._get_param(current_state, body, "dRA", default=0.0)
        dDEC = self._get_param(current_state, body, "dDEC", default=0.0)

        u_hat = self._u_hat_from_ra_dec(ra0 + dRA, dec0 + dDEC)
        dcm, _, _ = self._thrust_dcm(position, current_state, body)
        return (T_over_m * (dcm @ u_hat)).reshape(3, 1)

    def _compute_partial_by_ra_dec_bias(
        self,
        position: np.ndarray,
        current_state: dict,
        epoch: float,
        body: Body,
    ) -> np.ndarray:
        """
        Compute the partials of the burn acceleration with respect to the RA and
        DEC biases.

        .. math::

            \\frac{\\partial\\mathbf{a}}{\\partial[d\\alpha,\\ d\\delta]}
            = \\frac{k_{\\mathrm{thrust}}\\,T(t)}{m(t)}
            \\left[\\frac{\\partial\\hat{\\mathbf{u}}}{\\partial\\alpha},\\
            \\frac{\\partial\\hat{\\mathbf{u}}}{\\partial\\delta}\\right]

        evaluated at the biased angles :math:`\\alpha_0 + d\\alpha` and
        :math:`\\delta_0 + d\\delta`.

        Parameters
        ----------
        position : np.ndarray
            Current position vector of the spacecraft. Unused.
        current_state : dict
            The propagated state, from which ``k_thrust``, ``dRA`` and ``dDEC`` are
            read.
        epoch : float
            Epoch at which the thrust, mass and nominal angles are evaluated, in
            TDB seconds.
        body : Body
            Owner of the burn parameters.

        Returns
        -------
        np.ndarray
            (3, 2) Jacobian, in km/s^2/rad: the first column is the partial with
            respect to ``dRA``, the second with respect to ``dDEC``.
        """

        T_over_m = self._thrust_over_mass(epoch)  # km/s^2

        k_thrust = self._get_param(current_state, body, "k_thrust", default=1.0)
        dRA = self._get_param(current_state, body, "dRA", default=0.0)
        dDEC = self._get_param(current_state, body, "dDEC", default=0.0)

        ra0, dec0 = self._pointing_ra_dec(current_state, body, epoch)
        ra = ra0 + dRA
        dec = dec0 + dDEC

        a_scale = k_thrust * T_over_m

        du_dra = self._d_u_hat_d_ra(ra, dec)
        du_ddec = self._d_u_hat_d_dec(ra, dec)

        J = a_scale * np.column_stack([du_dra, du_ddec])  # (3,2)
        dcm, _, _ = self._thrust_dcm(position, current_state, body)
        return dcm @ J

    # Keep your existing ones if you still use them elsewhere:
    def _compute_partial_by_thrust(
        self, position, current_state, epoch, body
    ) -> np.ndarray:
        """
        Compute the partial of the burn acceleration with respect to the thrust
        magnitude :math:`T`.

        .. math::

            \\frac{\\partial\\mathbf{a}}{\\partial T}
            = \\frac{k_{\\mathrm{thrust}}}{m(t)}\\,\\hat{\\mathbf{u}}(\\alpha_0 + d\\alpha,\\,
            \\delta_0 + d\\delta)

        Parameters
        ----------
        position : np.ndarray
            Current position vector of the spacecraft. Unused.
        current_state : dict
            The propagated state, from which ``k_thrust``, ``dRA`` and ``dDEC`` are
            read.
        epoch : float
            Epoch at which the mass and nominal angles are evaluated, in TDB
            seconds.
        body : Body
            Owner of the burn parameters.

        Returns
        -------
        np.ndarray
            (3,) partial, in km/s^2 per kN (that is, 1/kg).
        """

        ra0, dec0 = self._pointing_ra_dec(current_state, body, epoch)
        dRA = self._get_param(current_state, body, "dRA", default=0.0)
        dDEC = self._get_param(current_state, body, "dDEC", default=0.0)
        u_hat = self._u_hat_from_ra_dec(ra0 + dRA, dec0 + dDEC)

        m_sc = self._spacecraft.mass(epoch)
        # acceleration from 1 kN of thrust, i.e. km/s^2 per kN
        per_kN = float((ArrayWUnits(1.0, kN) / m_sc).convert_to(km / sec**2).values)
        k_thrust = self._get_param(current_state, body, "k_thrust", default=1.0)
        dcm, _, _ = self._thrust_dcm(position, current_state, body)
        return (k_thrust * per_kN) * (dcm @ u_hat)  # km/s^2 per kN, (3,)

    def _compute_partial_by_direction(
        self, position, current_state, epoch, body
    ) -> np.ndarray:
        """
        Compute the partials of the burn acceleration with respect to the thrust
        direction components.

        Treating the three components of :math:`\\hat{\\mathbf{u}}` as independent
        gives :math:`\\partial\\mathbf{a}/\\partial\\hat{\\mathbf{u}} =
        (k_{\\mathrm{thrust}}\\,T/m)\\,C`, with :math:`C` the identity in the
        inertial thrust frame and the CVN to inertial DCM in CVN.

        Parameters
        ----------
        position : np.ndarray
            Current position vector of the spacecraft. Unused.
        current_state : dict
            The propagated state, from which ``k_thrust`` is read.
        epoch : float
            Epoch at which the thrust and mass are evaluated, in TDB seconds.
        body : Body
            Owner of the burn parameters.

        Returns
        -------
        np.ndarray
            (3, 3) matrix, in km/s^2.
        """
        T_over_m = self._thrust_over_mass(epoch)  # km/s^2
        k_thrust = self._get_param(current_state, body, "k_thrust", default=1.0)
        a_norm = k_thrust * T_over_m
        dcm, _, _ = self._thrust_dcm(position, current_state, body)
        return a_norm * dcm

    def _compute_partial_by_u_vec(
        self, position: np.ndarray, current_state: dict, epoch: float, body: Body
    ) -> np.ndarray:
        """
        Computes the partial derivative of the acceleration with respect to the control vector u = [ux, uy, uz].

        Parameters
        ----------
        position : np.ndarray
            Current position vector, in km, used only by the CVN thrust frame.
        current_state : dict
            Current state parameters, used for ``k_thrust``, ``dRA`` and ``dDEC``
            (and the velocity, in CVN).
        epoch : float
            Epoch at which to evaluate thrust, mass and direction.
        body : Body
            Body used for parameter lookup.

        Returns
        -------
        np.ndarray
            (3, 3) partial of the acceleration with respect to u, in km/s^2.

        Notes
        -----
        The thrust acts along the unit vector u_hat = u / |u|, so only the part
        of a change in u perpendicular to u_hat rotates the acceleration; a
        change along u_hat only rescales u and leaves the acceleration unchanged:

            da/du = (k_thrust * T / m) * C (I - u_hat u_hat^T) / |u|

        u is the direction the burn's nominal pointing is taken from (see
        :meth:`_pointing_u_vec`): the leg's ``u_vec`` state when the burn is
        pointed along it, otherwise the maneuver's (ux, uy, uz) at ``epoch``.
        In the second case, which includes every burn carrying ``dRA`` /
        ``dDEC``, this is the sensitivity to the maneuver's direction, which is
        what the optimizer's direction partials need; the ``u_vec`` state then
        does not move the burn, so the OD filters refuse to estimate or
        consider it (``FilterOD.UnusedBurnDirectionError``). u_hat is the
        same direction ``compute_acceleration`` uses, in the thrust frame. C
        rotates the thrust frame to ``base_frame``, as in
        ``compute_acceleration``: the identity in the inertial frame, the CVN
        to inertial DCM in CVN (see :meth:`_thrust_dcm`).

        With nonzero ``dRA`` / ``dDEC`` the burn points along u's angles plus
        the biases, so the partial is the chain rule through those angles,

            da/du = (k_thrust * T / m) * C [du_hat/dra, du_hat/ddec] [dra/du; ddec/du]

        which reduces to the projector form above when both biases are zero.
        """
        T_over_m = self._thrust_over_mass(epoch)  # km/s^2
        k_thrust = self._get_param(current_state, body, "k_thrust", default=1.0)

        ra0, dec0 = self._pointing_ra_dec(current_state, body, epoch)
        dRA = self._get_param(current_state, body, "dRA", default=0.0)
        dDEC = self._get_param(current_state, body, "dDEC", default=0.0)

        # u: the u_vec state the burn is pointed along, else the maneuver's (ux, uy, uz)
        u = self._pointing_u_vec(current_state, body)
        if u is None:
            u = [
                float(self._evaluate_polynomial(self.maneuver.ux, epoch).values),
                float(self._evaluate_polynomial(self.maneuver.uy, epoch).values),
                float(self._evaluate_polynomial(self.maneuver.uz, epoch).values),
            ]
        u = np.asarray(u, dtype=float).reshape(3)
        u_norm = float(np.linalg.norm(u))
        if u_norm == 0:
            u_norm = 1.0

        if dRA == 0 and dDEC == 0:
            # only the part of du perpendicular to u_hat turns the burn
            u_hat = self._u_hat_from_ra_dec(ra0, dec0)
            du_hat_du = (np.eye(3) - np.outer(u_hat, u_hat)) / u_norm
        else:
            # u_hat(ra(u) + dRA, dec(u) + dDEC): chain rule through the angles
            ra, dec = ra0 + dRA, dec0 + dDEC
            rho2 = u[0] ** 2 + u[1] ** 2
            dra_du = np.array([-u[1], u[0], 0.0]) / rho2
            ddec_du = (np.array([0.0, 0.0, u_norm**2]) - u[2] * u) / (u_norm**2 * np.sqrt(rho2))
            du_hat_du = np.outer(self._d_u_hat_d_ra(ra, dec), dra_du) + np.outer(
                self._d_u_hat_d_dec(ra, dec), ddec_du
            )

        # Thrust frame to base_frame, as compute_acceleration rotates u_hat
        dcm, _, _ = self._thrust_dcm(position, current_state, body)

        a_norm = k_thrust * T_over_m  # km/s^2
        return a_norm * dcm @ du_hat_du

    def _compute_acceleration_u_vec(
        self, position: np.ndarray, current_state: dict, epoch: float, body: Body
    ) -> np.ndarray:
        """
        Computes the time derivative of the control vector u = [ux, uy, uz] (u_vec_dot).

        The leg's ``u_vec`` state follows the maneuver's nominal pointing: its
        rate is the rate of the nominal unit direction, so a burn whose pointing
        changes with time keeps it when the acceleration reads ``u_vec`` from
        the state, and a constant pointing gives exactly zero. Explicit
        ``ux_dot`` / ``uy_dot`` / ``uz_dot`` polynomials on the maneuver are
        used when present.

        Parameters
        ----------
        position : np.ndarray
            Current position vector, in km. Unused.
        current_state : dict
            Current state parameters. Unused.
        epoch : float
            Epoch at which to evaluate the rate, in TDB seconds.
        body : Body
            Owner of the burn parameters. Unused.

        Returns
        -------
        np.ndarray
            (3,) rate of u, in 1/s.
        """
        if all(hasattr(self.maneuver, n) for n in ("ux_dot", "uy_dot", "uz_dot")):
            ux_dot = self._evaluate_polynomial(self.maneuver.ux_dot, epoch)
            uy_dot = self._evaluate_polynomial(self.maneuver.uy_dot, epoch)
            uz_dot = self._evaluate_polynomial(self.maneuver.uz_dot, epoch)
            return np.array(
                [ux_dot.values, uy_dot.values, uz_dot.values], dtype=float
            ).reshape(3)

        # central difference of the nominal unit direction, 1 s either side
        h = 1.0
        u_plus = self._u_hat_from_ra_dec(*self._compute_nominal_ra_dec(epoch + h))
        u_minus = self._u_hat_from_ra_dec(*self._compute_nominal_ra_dec(epoch - h))
        return (u_plus - u_minus) / (2.0 * h)
