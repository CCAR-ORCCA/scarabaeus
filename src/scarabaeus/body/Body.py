# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numbers

from scarabaeus import Units, ArrayWUnits, EpochArray, ArrayWFrame, Frame

import scarabaeus.utils.NumpyWrapper as np
from scarabaeus.utils.SCBPolynomial import SCBPolynomial

# define units
from scarabaeus.units import kg


# class definition
class Body:
    """Defines the simplest form of ephemeris object in Scarabaeus.

    From NAIF [1]_:

        "An ephemeris object is any object that may have ephemeris or trajectory data such as a planet, natural satellite, tracking station, spacecraft, barycenter (the center of mass of a group of bodies), asteroid, or comet. Each body in the solar system is associated with an integer code for use with SPICE."

    Body objects serve to hold information relevant to some ephemeris object that exists within the kernel pool.

    Parameters
    ----------
    name : str
        The unique name of the body.

    spice_id : int or str, optional
        The NAIF ID code of the object. May be given as an integer ID or as a string. Defaults to ``None``.

    mass : ArrayWUnits or SCBPolynomial, optional
        The mass of the body, supports static and time variant definitions depending
        on the received input type. Defaults to ``None``. Accepted types are:

        * :class:`~scarabaeus.ArrayWUnits` - static mass definition.
        * :class:`~scarabaeus.SCBPolynomial` - time variant mass definition, a
          function of TDB seconds past J2000, in kilograms.

    mass_poly_deg : int, optional
        The default degree of the polynomial :meth:`fit_mass_profile_from_data`
        fits, also settable later through :attr:`mass_poly_deg`. Defaults to
        ``None``, meaning :attr:`MASS_POLY_DEG`. The
        :class:`~scarabaeus.Propagator` does not use it: a finite burn's mass
        profile is fitted with one degree more than the maneuver's mass flow
        polynomial, and a coast leg holds the mass constant.

    Raises
    ------
    Body.MassTypeError
        If ``mass`` is neither an ArrayWUnits nor an SCBPolynomial.
    Body.MassPolyDegreeError
        If ``mass_poly_deg`` is not a non-negative integer.

    See Also
    --------
    scarabaeus.SpiceManager : Provides many useful methods related to SPICE objects.

    Notes
    -----
    Every Body instance corresponds to a NAIF ephemeris object identified by an integer
    NAIF ID code.  When a ``name`` is supplied without a ``spice_id``, Scarabaeus queries the
    loaded kernel pool via :meth:`~scarabaeus.SpiceManager.name_to_ID`. If found, the ID is
    assigned automatically.  For new bodies not yet registered in any kernel, a ``spice_id``
    must be supplied explicitly and the body is added to the pool via :meth:`~scarabaeus.SpiceManager.def_new_body`.

    The mass is held in three parts:

    * the mass the body was built with, or last given to :meth:`set_mass`;
    * the mass history, one polynomial per propagated leg together with the
      start and end epochs of that leg (:attr:`mass_history`), recorded by
      :meth:`set_mass_profile` and :meth:`fit_mass_profile_from_data`;
    * the current mass (:attr:`mass_profile`), the latest profile recorded, or
      the built-with mass while the history is empty.

    :meth:`mass` evaluates the current mass, and the history at an epoch the
    current profile does not cover. A profile whose coefficients past the first
    are all zero, which is what a coast leg records, is returned without being
    evaluated, and the last epoch evaluated is remembered, so the force models
    that all ask for the mass at the same epoch within one step of the
    integrator evaluate the polynomial once.

    References
    ----------
    .. [1] https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/naif_ids.html#Introduction
    """

    MASS_POLY_DEG = 1
    """Default degree of the polynomial :meth:`fit_mass_profile_from_data` fits."""

    # region Constructor
    def __init__(
        self,
        name: str,
        spice_id: int | str = None,
        mass: ArrayWUnits | SCBPolynomial = None,
        mass_poly_deg: int = None,
    ):
        # define properties
        self._name = name
        self.spice_id = spice_id
        self.mass_poly_deg = mass_poly_deg  # input validation in setter

        # Mass the body was built with (or last given to set_mass()), restored
        # by reset_mass_history() so a re-propagated mission starts from it
        # rather than from the mass a previous propagation left at its final
        # epoch.
        self._initial_mass_profile = mass
        self._initial_mass_units = None if mass is None else self._mass_units_of(mass)

        # Mass history: one profile per propagated leg and the (start, end)
        # epochs of that leg. Two parallel lists, so that force-model copies of
        # this body can share them by reference (share_mass_history).
        self._mass_profiles = []
        self._mass_spans = []

        self._set_current_mass(mass, self._initial_mass_units)

    # region Errors
    class MassTypeError(TypeError):
        """The body has no mass, or a mass, units or epoch of an unsupported type."""

    class MassEpochError(ValueError):
        """A time-varying mass cannot be evaluated at the epoch given."""

    class MassPolyDegreeError(ValueError):
        """The degree of a mass polynomial is not a non-negative integer."""

    class MassFitError(ValueError):
        """The mass samples cannot be fitted with a polynomial of the degree asked for."""

    class MassHistoryError(ValueError):
        """The mass history cannot be truncated to the number of profiles asked for."""

    # region Properties
    @property
    def name(self) -> str:
        """
        The name of the Body object.
        """
        return self._name

    @property
    def spice_id(self) -> int | str:
        """The SPICE ID of the Body object."""
        return self._spice_id

    @spice_id.setter
    def spice_id(self, input_val):
        """Set the SPICE ID, resolving it against the loaded kernel pool.

        Four cases are handled:

        1. No ID given and name not in pool: ``ValueError`` (ID must be supplied).
        2. No ID given but name found in pool: ID looked up automatically.
        3. ID given, name not in pool: ID used directly and body registered via
           ``SpiceManager.def_new_body``.
        4. ID given and matches pool entry: pool value used.

        Parameters
        ----------
        input_val : int, str, or None
            The NAIF ID to assign, or ``None`` to resolve from the kernel pool.

        Raises
        ------
        ValueError
            If no ID is provided and the body name is not found in the pool,
            or if the provided ID conflicts with the pool entry for this name.
        """
        # Check if a SPICE ID corresponding to this name exists in the loaded
        # kernels. If not, the user should provide an ID as an input.
        from scarabaeus import SpiceManager

        spice_id_pool = SpiceManager.name_to_ID(self.name)

        if (input_val == None) and (spice_id_pool == None):
            # no SPICE ID given and not found in SPICE pool based off given name
            err_msg = f"Body {self.name} not found in the kernel pool. A SPICE ID must be provided as an input for new bodies."
            raise ValueError(err_msg)

        elif (input_val == None) and (spice_id_pool != None):
            # no SPICE ID given but a name was given and it exists in the SPICE pool -> get ID from the pool and assign
            self._spice_id = spice_id_pool

        elif (input_val != None) and (spice_id_pool == None):
            # SPICE ID given, not found in SPICE pool based off given name -> assign using given SPICE ID
            self._spice_id = input_val

            # and add to the SPICE pool
            SpiceManager.def_new_body(self.name, input_val)

        elif input_val == spice_id_pool:
            # SPICE ID given, matches ID found in SPICE pool -> assign using the pool
            self._spice_id = spice_id_pool

        else:
            # SPICE ID given, but doesn't match the ID defined in the SPICE pool based off the given name
            err_msg = (
                f"Input SPICE ID {input_val} does not match the SPICE ID {spice_id_pool} "
                f"found in the kernel pool for the body {self.name}."
            )
            raise ValueError(err_msg)

    def mass(self, t: EpochArray | float | np.ndarray = None) -> ArrayWUnits:
        """
        Returns the mass of the body. If the mass is time-varying, evaluates it at time t.
        If the mass is constant, returns the same value regardless of t.

        A time-varying mass is evaluated with the current profile
        (:attr:`mass_profile`) when its domain covers ``t``, and otherwise with
        the first profile of :attr:`mass_history` whose span covers it. The
        value at the last single epoch is remembered until the next one or
        until the current profile changes.

        Parameters
        ----------
        t : EpochArray, float, or np.ndarray, optional
            Time(s) in ephemeris seconds (TDB) at which to evaluate the mass. Or None for constant mass.

        Returns
        -------
        ArrayWUnits
            Mass at time t or constant mass.

        Raises
        ------
        Body.MassTypeError
            If the body has no mass, or ``t`` is not a number, a numpy array or
            an EpochArray.
        Body.MassEpochError
            If the mass is time-varying and ``t`` is ``None``, an EpochArray
            not in TDB, or an epoch that no profile covers.
        """
        profile = self._mass_profile
        if isinstance(profile, ArrayWUnits):
            return profile

        # The integrator's epoch, checked first: this runs at every step
        if type(t) is float and profile is not None:
            return self._mass_at(t)

        if profile is None:
            raise self.MassTypeError(
                f"Body {self.name} has no mass: give one when building it or "
                "call set_mass()."
            )

        # If mass is time-varying, should evaluate at t
        if t is None:
            raise self.MassEpochError(
                f"The mass of body {self.name} varies with time: give the epoch "
                "'t' (EpochArray or TDB seconds) to evaluate it at."
            )

        # If EpochArray, ensure TDB then extract raw epoch(s)
        if isinstance(t, EpochArray):
            if t.system != "TDB":
                raise self.MassEpochError(
                    f"EpochArray must use the 'TDB' time system, got '{t.system}'."
                )
            t = t.times.values

        # A single epoch, as every force model asks within an integrator step
        if isinstance(t, numbers.Real) or (isinstance(t, np.ndarray) and t.ndim == 0):
            return self._mass_at(float(t))

        if isinstance(t, np.ndarray):
            try:
                return ArrayWUnits(profile(t), self._mass_units)
            except ValueError:
                # outside the current profile: an earlier leg's profile or none
                return self.get_mass(t)

        raise self.MassTypeError(
            f"t must be a float, numpy.ndarray or EpochArray; got {type(t).__name__}."
        )

    @property
    def mass_profile(self) -> ArrayWUnits | SCBPolynomial:
        """
        The current mass: the latest profile recorded in :attr:`mass_history`,
        or the mass the body was built with (or last given to :meth:`set_mass`)
        while the history is empty. ``None`` for a body without mass.
        """
        return self._mass_profile

    @property
    def mass_units(self) -> Units:
        """
        Units of the current mass, and of every profile in
        :attr:`mass_history`. ``None`` for a body without mass.
        """
        return self._mass_units

    @property
    def mass_poly_deg(self) -> int:
        """
        Default degree of the polynomial :meth:`fit_mass_profile_from_data`
        fits when it is given no ``deg``.

        Setting ``None`` restores :attr:`MASS_POLY_DEG`.

        Raises
        ------
        Body.MassPolyDegreeError
            If set to anything other than a non-negative integer or ``None``.
        """
        return self._mass_poly_deg

    @mass_poly_deg.setter
    def mass_poly_deg(self, deg: int | None):
        self._mass_poly_deg = (
            self.MASS_POLY_DEG if deg is None else self._validated_poly_deg(deg)
        )

    @property
    def mass_history(self) -> list:
        """
        The recorded mass profiles, oldest first, each paired with the start
        and end epochs (TDB seconds) of the leg it was recorded for:
        ``[((t_start, t_end), profile), ...]``. The end epoch precedes the
        start for a leg propagated backward in time.

        A new list on every access: change the history through
        :meth:`set_mass_profile`, :meth:`fit_mass_profile_from_data`,
        :meth:`truncate_mass_history` and :meth:`reset_mass_history`.
        """
        return list(zip(self._mass_spans, self._mass_profiles))

    # endregion Properties

    # region Methods
    def get_state(
        self,
        epoch_0,
        reference_frame: "str | Frame" = "J2000",
        origin: "str | Body" = "EARTH",
    ) -> ArrayWFrame:
        """
        Retrieves the state of the body relative to a given origin in a specified reference frame.

        Parameters
        ----------
        epoch_0 : EpochArray
            The epoch times for which the state is to be computed.

        reference_frame : str or Frame
            The reference frame in which the state is desired, by name or as
            a :class:`~scarabaeus.Frame` (whose axes are used; its origin is
            not). Defaults to ``'J2000'``.

        origin : str or Body
            The origin body relative to which the state is computed, by name
            or as a :class:`~scarabaeus.Body`. Defaults to ``'EARTH'``.

        Returns
        -------
        state_vector : ArrayWFrame
            The state vector of the body relative to the origin.
        """
        if not isinstance(epoch_0, EpochArray):
            raise TypeError("epoch_0 must be an instance of EpochArray.")

        if isinstance(reference_frame, Frame):
            reference_frame = reference_frame.name
        if isinstance(origin, Body):
            origin = str(origin.spice_id)
        if not isinstance(reference_frame, str):
            raise TypeError("reference_frame must be a frame name or a Frame.")
        if not isinstance(origin, str):
            raise TypeError("origin must be a body name or a Body.")

        # Convert self.spice_id to string if it is an integer
        target = str(self.spice_id) if isinstance(self.spice_id, int) else self.spice_id

        try:
            # Retrieve state from SpiceManager
            from scarabaeus import SpiceManager

            state_vector = SpiceManager.get_state(
                trgt_bdy=target,
                epoch_time=epoch_0.et,
                reference_frame=reference_frame,
                obsvr_bdy=origin,
            )
        except Exception as e:
            raise RuntimeError(f"Error retrieving state for target {target}: {e}")

        return ArrayWFrame(state_vector, Frame(reference_frame))

    def set_mass_profile(
        self, poly: SCBPolynomial, units: Units = None, span: tuple = None
    ) -> None:
        """
        Record a mass profile in the mass history and make it the current mass.

        :meth:`reset_mass_history` discards it. To replace the mass the history
        is reset to, use :meth:`set_mass`.

        Parameters
        ----------
        poly : SCBPolynomial
            A polynomial object representing the mass profile.
        units : Units, optional
            The units associated with the mass profile. Defaults to the units
            of the current mass, or kilograms for a body without mass.
        span : tuple of float, optional
            Start and end epochs (TDB seconds) of the leg the profile is
            recorded for: :meth:`get_mass` uses it for epochs in that range.
            Defaults to the polynomial's domain, or to every epoch when it has
            none.

        Returns
        -------
        None

        Raises
        ------
        Body.MassTypeError
            If ``poly`` is not an SCBPolynomial or ``units`` not a Units.
        """
        if not isinstance(poly, SCBPolynomial):
            raise self.MassTypeError(
                f"A mass profile must be an SCBPolynomial, got {type(poly).__name__}."
            )
        if units is None:
            units = self._mass_units if self._mass_units is not None else kg
        elif not isinstance(units, Units):
            raise self.MassTypeError(
                f"Mass units must be a Units object, got {type(units).__name__}."
            )

        if span is None:
            span = poly.domain if poly.domain is not None else (-np.inf, np.inf)
        span = (float(span[0]), float(span[-1]))

        self._mass_profiles.append(poly)
        self._mass_spans.append(span)
        self._set_current_mass(poly, units)

    def reset_mass_history(self) -> None:
        """
        Restore the mass the body was built with, or last given to
        :meth:`set_mass`, and forget fitted profiles.

        Every propagated leg appends the profile it fitted, and the next leg
        starts from the last one. Propagating the same mission again (a filter
        re-linearizing its reference, say) would otherwise start the first leg
        from the mass the previous run ended with, and :meth:`get_mass` would
        return profiles from earlier runs that cover the same epochs.

        The profile lists are cleared in place: force-model copies of this body
        share them by reference.

        Returns
        -------
        None
        """
        self._mass_profiles.clear()
        self._mass_spans.clear()
        self._set_current_mass(self._initial_mass_profile, self._initial_mass_units)

    def truncate_mass_history(self, n_profiles: int) -> None:
        """
        Keep the first ``n_profiles`` profiles of the mass history and forget
        the rest, as when the legs from some point of a mission onward are to
        be propagated again.

        The last profile kept becomes the current mass, or the mass the body
        was built with (or last given to :meth:`set_mass`) when none is kept.
        A count at or past the length of the history keeps it whole.

        The profile lists are truncated in place: force-model copies of this
        body share them by reference.

        Parameters
        ----------
        n_profiles : int
            Number of profiles to keep, oldest first.

        Returns
        -------
        None

        Raises
        ------
        Body.MassTypeError
            If ``n_profiles`` is not an integer.
        Body.MassHistoryError
            If ``n_profiles`` is negative.
        """
        if isinstance(n_profiles, bool) or not isinstance(n_profiles, numbers.Integral):
            raise self.MassTypeError(
                f"n_profiles must be an integer, got {type(n_profiles).__name__}."
            )
        if n_profiles < 0:
            raise self.MassHistoryError(
                f"n_profiles must be zero or more, got {n_profiles}."
            )

        del self._mass_profiles[n_profiles:]
        del self._mass_spans[n_profiles:]
        if self._mass_profiles:
            self._set_current_mass(self._mass_profiles[-1], self._mass_units)
        else:
            self._set_current_mass(
                self._initial_mass_profile, self._initial_mass_units
            )

    def share_mass_history(self, source: "Body") -> None:
        """
        Make this body use the mass history and current mass of ``source``.

        The profile lists are shared, not copied, so every profile ``source``
        records later is visible here too: a force model holding a copy of a
        spacecraft and the propagator fitting the mass onto the original see
        one mass history.

        Parameters
        ----------
        source : Body
            The body whose mass history to share.

        Returns
        -------
        None

        Raises
        ------
        Body.MassTypeError
            If ``source`` is not a Body.
        """
        if not isinstance(source, Body):
            raise self.MassTypeError(
                f"source must be a Body, got {type(source).__name__}."
            )

        self._mass_profiles = source._mass_profiles
        self._mass_spans = source._mass_spans
        self._set_current_mass(source._mass_profile, source._mass_units)

    def get_mass(self, t: float | np.ndarray) -> ArrayWUnits:
        """
        Evaluates the time-varying mass profile at specified epochs.

        Each epoch is evaluated with the first stored profile whose span covers
        it, so an array of epochs may straddle several propagated legs.

        Parameters
        ----------
        t : float or numpy.ndarray
            Time(s) in ephemeris seconds (TDB).

        Returns
        -------
        mass : ArrayWUnits
            Evaluated mass at each input epoch; scalar for a scalar ``t``.

        Raises
        ------
        Body.MassEpochError
            If any epoch lies outside every stored profile span.
        """
        t_arr = np.atleast_1d(np.asarray(t, dtype=float))
        m_vals = np.empty_like(t_arr)
        uncovered = np.ones(t_arr.shape, dtype=bool)
        for span, poly in zip(self._mass_spans, self._mass_profiles):
            t_lo, t_hi = min(span), max(span)
            # Epochs already taken by an earlier profile keep its value, so a
            # node shared by two legs resolves to the first, as one at a time.
            in_span = uncovered & (t_arr >= t_lo) & (t_arr <= t_hi)
            if in_span.any():
                m_vals[in_span] = poly(t_arr[in_span])
                uncovered &= ~in_span

        if uncovered.any():
            raise self.MassEpochError(
                f"No stored mass profile covers epoch t={t_arr[uncovered][0]}. "
                f"{len(self._mass_profiles)} profile(s) on record."
            )

        return ArrayWUnits(
            m_vals.item() if np.ndim(t) == 0 else m_vals, self._mass_units
        )

    def set_mass(self, mass: ArrayWUnits | SCBPolynomial) -> None:
        """
        Replace the mass the body was built with.

        The new mass becomes both the current mass and the one
        :meth:`reset_mass_history` restores, so every later propagation of a
        mission starts from it. Profiles fitted by earlier propagations are
        forgotten. To record a fitted profile as the current mass instead, use
        :meth:`set_mass_profile`.

        Parameters
        ----------
        mass : ArrayWUnits or SCBPolynomial
            The new mass of the body. Accepted types are:

            * :class:`~scarabaeus.ArrayWUnits` - static mass definition.
            * :class:`~scarabaeus.SCBPolynomial` - time variant mass definition,
              a function of TDB seconds past J2000, in kilograms.

        Returns
        -------
        None

        Raises
        ------
        Body.MassTypeError
            If ``mass`` is neither an ArrayWUnits nor an SCBPolynomial.
        """
        units = self._mass_units_of(mass)
        self._initial_mass_profile = mass
        self._initial_mass_units = units
        self.reset_mass_history()

    def fit_mass_profile_from_data(
        self,
        t_array: np.ndarray,
        m_array: np.ndarray,
        domain: tuple = None,
        units: Units = None,
        deg: int = None,
    ) -> None:
        """
        Fits a polynomial to a mass time history and records it as the current
        mass, as :meth:`set_mass_profile` does, with the first and last sample
        epochs as its span.

        Parameters
        ----------
        t_array : numpy.ndarray
            Time values in seconds (ephemeris time).

        m_array : numpy.ndarray
            Corresponding mass values.

        domain : tuple, optional
            Domain ``(t0, tf)`` the polynomial may be evaluated on. Defaults to
            the first and last sample epochs.

        units : Units, optional
            Units of ``m_array``. Defaults to the units of the current mass, or
            kilograms for a body without mass.

        deg : int, optional
            Degree of the polynomial. Defaults to :attr:`mass_poly_deg`.
        units : Units
            Units to assign to the mass profile. If None, uses existing mass profile units.

        Returns
        -------
        None

        Raises
        ------
        Body.MassPolyDegreeError
            If ``deg`` is not a non-negative integer.
        Body.MassFitError
            If the sample arrays differ in length, or hold no more samples than
            the degree.
        """
        t_array = np.asarray(t_array, dtype=float).ravel()
        m_array = np.asarray(m_array, dtype=float).ravel()
        deg = self._mass_poly_deg if deg is None else self._validated_poly_deg(deg)

        if t_array.size != m_array.size:
            raise self.MassFitError(
                f"{t_array.size} epochs but {m_array.size} mass samples: one "
                "mass per epoch is needed."
            )
        if t_array.size <= deg:
            raise self.MassFitError(
                f"A degree {deg} polynomial needs at least {deg + 1} samples, "
                f"got {t_array.size}."
            )

        span = (float(t_array[0]), float(t_array[-1]))
        poly = SCBPolynomial.fit(t_array, m_array, deg=deg).convert(
            domain=span if domain is None else domain
        )
        self.set_mass_profile(poly, units=units, span=span)

    # endregion Methods

    # region Helpers
    @classmethod
    def _validated_poly_deg(cls, deg) -> int:
        """Return ``deg`` as an int, or raise MassPolyDegreeError."""
        if isinstance(deg, bool) or not isinstance(deg, numbers.Integral) or deg < 0:
            raise cls.MassPolyDegreeError(
                f"A mass polynomial degree must be a non-negative integer, got {deg!r}."
            )
        return int(deg)

    @classmethod
    def _mass_units_of(cls, mass) -> Units:
        """Units of a mass given to the body: its own, or kilograms for a polynomial."""
        if isinstance(mass, ArrayWUnits):
            return mass.units
        if isinstance(mass, SCBPolynomial):
            return kg
        raise cls.MassTypeError(
            "mass must be an instance of ArrayWUnits or SCBPolynomial, "
            f"got {type(mass).__name__}."
        )

    def _set_current_mass(self, profile, units) -> None:
        """Make ``profile`` the current mass and forget what was cached for the old one."""
        self._mass_profile = profile
        self._mass_units = units
        self._mass_cache = None
        self._mass_memo = None

    def _current_mass_cache(self) -> tuple:
        """
        ``(profile, units, t_lo, t_hi, constant)`` for the current polynomial
        mass, rebuilt whenever the profile or its units change. ``constant`` is
        the mass as an ArrayWUnits when every coefficient past the first is
        zero, else ``None``.
        """
        cache = self._mass_cache
        profile, units = self._mass_profile, self._mass_units
        if cache is None or cache[0] is not profile or cache[1] is not units:
            if profile.domain is None:
                t_lo, t_hi = -np.inf, np.inf
            else:
                t_lo, t_hi = float(min(profile.domain)), float(max(profile.domain))
            coeffs = np.atleast_1d(np.asarray(profile.coefficients)).ravel()
            constant = (
                ArrayWUnits(float(coeffs[0]), units)
                if not np.any(coeffs[1:])
                else None
            )
            cache = (profile, units, t_lo, t_hi, constant)
            self._mass_cache = cache
        return cache

    def _mass_at(self, t: float) -> ArrayWUnits:
        """Polynomial mass at one epoch, remembered until the next epoch or profile."""
        cache = self._current_mass_cache()
        memo = self._mass_memo
        if memo is not None and memo[1] is cache and memo[0] == t:
            return memo[2]

        profile, units, t_lo, t_hi, constant = cache
        if not (t_lo <= t <= t_hi):
            # Outside the current profile: an earlier leg's profile, or none.
            # Not remembered, since force-model copies share the history lists
            # but not this memo.
            return self.get_mass(t)

        value = constant if constant is not None else ArrayWUnits(profile(t), units)
        self._mass_memo = (t, cache, value)
        return value

    # endregion Helpers
