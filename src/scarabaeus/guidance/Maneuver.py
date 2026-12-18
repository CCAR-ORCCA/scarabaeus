# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import Units, ArrayWUnits, EpochArray

# import numpy as np
import scarabaeus.utils.NumpyWrapper as np

# ------------------#
#  Generate Units  #
# ------------------#
kg, km, sec, N, kN, deg = Units.get_units(["kg", "km", "sec", "N", "kN", "deg"])


# --------------------#
#  Class Definition  #
# --------------------#
class Maneuver:
    """ Defines a finite-burn maneuver as a collection of time-polynomial parameters.

    Each scalar parameter — thrust magnitude :math:`F(t)`, mass-flow rate
    :math:`\\dot{m}(t)`, and thrust-direction components
    :math:`u_x(t),\\,u_y(t),\\,u_z(t)` — is represented as a 6th-order
    polynomial in ephemeris time:

    .. math::

        p(t) = \\sum_{k=0}^{6} c_k\\, t^k

    where :math:`t` is the absolute epoch in TDB seconds past J2000, not the
    time since the burn started. Constant profiles set only :math:`c_0`; the
    remaining coefficients default to zero.

    The thrust-induced acceleration at time :math:`t` is:

    .. math::

        \\mathbf{a}(t) = \\frac{F(t)}{m(t)}\\,\\hat{u}(t)

    where :math:`m(t)` is the spacecraft mass and
    :math:`\\hat{u}(t) = [u_x,\\,u_y,\\,u_z]^T` is the unit thrust-direction
    vector.  Thrust is stored internally in **kN** so that dividing by mass
    in kg directly yields acceleration in km/s².

    Parameters
    ----------
    thrust : ArrayWUnits, optional
        Thrust magnitude polynomial (any force unit; stored internally in kN).
    mass_flow : ArrayWUnits, optional
        Propellant mass-flow rate polynomial (kg/s).
    start_time : EpochArray, optional
        Burn start epoch. Must be strictly less than ``end_time``.
    end_time : EpochArray, optional
        Burn end epoch. Must be strictly greater than ``start_time``.
    ux : ArrayWUnits, optional
        X-component of the unit thrust-direction vector (unitless polynomial).
    uy : ArrayWUnits, optional
        Y-component of the unit thrust-direction vector (unitless polynomial).
    uz : ArrayWUnits, optional
        Z-component of the unit thrust-direction vector (unitless polynomial).

    See Also
    --------
    scarabaeus.FiniteBurn : Force model that evaluates Maneuver polynomials during propagation.
    scarabaeus.ManeuverParser : Utility for loading Maneuver objects from a file.

    Notes
    -----
    Polynomials are given in **ascending** degree order, constant term first:
    ``[c_0, c_1, ..., c_k]`` with ``k <= 6``, e.g.
    ``ArrayWUnits([2.0, 0.5], [N, N / sec])`` is :math:`2 + 0.5\\,t` newtons.
    The setters zero-pad the array to length 7 and store it **reversed**, in
    descending degree order: index 0 holds :math:`c_6` and index 6 (the last
    entry) holds the constant term :math:`c_0`. Read a constant value from
    the last entry, and never assign a stored array back through a setter --
    it would be padded and reversed a second time.
    """

    def __init__(
        self,
        thrust=None,
        mass_flow=None,
        start_time=None,
        end_time=None,
        ux=None,
        uy=None,
        uz=None,
    ):
        
        self._ra = None
        self._dec = None
        
        self.thrust = thrust
        self.mass_flow = mass_flow
        self.start_time = start_time
        self.end_time = end_time
        self.ux = ux
        self.uy = uy
        self.uz = uz

        self._allowed_decision_var = {
            "ra": "OFF",
            "dec": "OFF",
            "ux": "OFF",
            "uy": "OFF",
            "uz": "OFF",
            "start_time": "OFF",
            "end_time": "OFF"
}


    @property
    def thrust(self) -> ArrayWUnits | None:
        """
        Thrust-magnitude polynomial stored in kN.

        The coefficient array is in **descending** degree order: index 0 holds
        the highest-order (:math:`t^6`) coefficient and index 6 holds the constant term.

        Returns
        -------
        ArrayWUnits or None
            7-element polynomial with units ``[kN/s^6, kN/s^5, ..., kN]``
            (highest to lowest degree), or ``None`` if not set.
        """
        return self._thrust

    @thrust.setter
    def thrust(self, value):
        """
        Set the thrust-magnitude polynomial, converting to kN.

        The input is unit-converted to **kN** so that dividing by spacecraft
        mass (kg) directly yields acceleration in km/s^2.  The coefficient
        array is zero-padded at the high-order end to a length of 7 (6th-order
        polynomial) and reversed so that index 0 holds the highest-order term.

        Parameters
        ----------
        value : ArrayWUnits or None
            Thrust polynomial in any force unit (N, kN, …).  ``None`` clears
            the attribute.
        """
        if value is None:
            self._thrust = value
            return
        else:
            # Convert to kN so that thrust / mass_sc gives km/s² directly (kN/kg = km/s²).
            # For a polynomial input (multiple units), scale all coefficients by the force
            # unit → kN factor derived from the first (or only) unit in the array.
            raw_units = value.units
            base_unit = (
                raw_units[0] if isinstance(raw_units, (list, np.ndarray)) else raw_units
            )
            n_to_kn = float(
                ArrayWUnits(np.array([1.0]), base_unit).convert_to(kN).values
            )
            values = np.atleast_1d(np.array(value.values, dtype=float)) * n_to_kn
            pad_length = 7 - len(values)
            if pad_length > 0:
                padded_values = np.pad(
                    values, (0, pad_length), mode="constant", constant_values=0
                )
                reversed_values = padded_values[::-1]
                degree = len(reversed_values) - 1
                reversed_units = [
                    kN / (sec ** (degree - i)) for i in range(degree + 1)
                ]
                self._thrust = ArrayWUnits(reversed_values, reversed_units)
            else:
                reversed_values = values[::-1]
                degree = len(reversed_values) - 1
                reversed_units = [
                    kN / (sec ** (degree - i)) for i in range(degree + 1)
                ]
                self._thrust = ArrayWUnits(reversed_values, reversed_units)

    @property
    def mass_flow(self) -> ArrayWUnits | None:
        """
        Propellant mass-flow rate polynomial (kg/s).

        The coefficient array is in **descending** degree order: index 0 holds
        the highest-order (:math:`t^6`) coefficient and index 6 holds the constant term.

        Returns
        -------
        ArrayWUnits or None
            7-element polynomial with units ``[kg/s^7, kg/s^6, ..., kg/s]``
            (highest to lowest degree), or ``None`` if not set.
        """
        return self._mass_flow

    @mass_flow.setter
    def mass_flow(self, value):
        """
        Set the propellant mass-flow rate polynomial (kg/s).

        Zero-pads the coefficient array to length 7, then reverses it so that
        index 0 is the highest-order coefficient, in kg/s^7.  Units are fixed to
        ``kg/s^(n+1)`` for each polynomial degree ``n``.

        Parameters
        ----------
        value : ArrayWUnits or None
            Mass-flow polynomial in ``kg/s`` (or compatible unit).  ``None``
            clears the attribute.
        """
        if value is None:
            self._mass_flow = value
            return

        values = np.atleast_1d(np.array(value.values, dtype=float))
        original_units = (
            list(value.units)
            if isinstance(value.units, (list, np.ndarray))
            else [value.units]
        )
        pad_length = 7 - len(values)

        if pad_length > 0:
            padded_values = np.pad(
                values, (0, pad_length), mode="constant", constant_values=0
            )
            reversed_values = padded_values[::-1]
            degree = len(reversed_values) - 1
            reversed_units = [
                kg / (sec ** (i + 1)) for i in reversed(range(degree + 1))
            ]
            self._mass_flow = ArrayWUnits(reversed_values, reversed_units)
        else:
            reversed_values = values[::-1]
            degree = len(reversed_values) - 1
            reversed_units = [
                kg / (sec ** (i + 1)) for i in reversed(range(degree + 1))
            ]
            self._mass_flow = ArrayWUnits(reversed_values, reversed_units)

    @property
    def start_time(self) -> EpochArray | None:
        """
        Burn start epoch in seconds (TDB).

        Returns
        -------
        EpochArray or None
        """
        return self._start_time

    @start_time.setter
    def start_time(self, value):
        """
        Set the burn start epoch.

        Parameters
        ----------
        value : EpochArray or None
            Burn start epoch in TDB seconds.  Must be non-negative and strictly
            less than the current ``end_time`` (if one has already been set).
            ``None`` clears the attribute.

        Raises
        ------
        TypeError
            If *value* is not an ``EpochArray``.
        ValueError
            If *value* is negative, or greater than or equal to ``end_time``.
        """
        if value is not None and not isinstance(value, EpochArray):
            raise TypeError("Start time must be EpochArray")
        if value is not None and value.times.values < 0:
            raise ValueError("Start time cannot be negative.")
        end = getattr(self, "_end_time", None)
        if (
            value is not None
            and end is not None
            and value.times.values >= end.times.values
        ):
            raise ValueError("Start time cannot be greater than or equal to end time.")
        self._start_time = value

    @property
    def end_time(self) -> EpochArray | None:
        """
        Burn end epoch in seconds (TDB).

        Returns
        -------
        EpochArray or None
        """
        return self._end_time

    @end_time.setter
    def end_time(self, value):
        """
        Set the burn end epoch.

        Parameters
        ----------
        value : EpochArray or None
            Burn end epoch in TDB seconds.  Must be non-negative and strictly
            greater than the current ``start_time`` (if one has already been set).
            ``None`` clears the attribute.

        Raises
        ------
        TypeError
            If *value* is not an ``EpochArray``.
        ValueError
            If *value* is negative, or less than or equal to ``start_time``.
        """
        if value is not None and not isinstance(value, EpochArray):
            raise TypeError("End time must be EpochArray")
        if value is not None and value.times.values < 0:
            raise ValueError("End time cannot be negative.")
        start = getattr(self, "_start_time", None)
        if (
            value is not None
            and start is not None
            and value.times.values <= start.times.values
        ):
            raise ValueError("End time cannot be less than or equal to start time.")
        self._end_time = value

    @property
    def ux(self) -> ArrayWUnits | None:
        """
        X-component of the unit thrust-direction vector (unitless polynomial).

        Returns
        -------
        ArrayWUnits or None
        """
        return self._ux

    @ux.setter
    def ux(self, value):
        """
        Set the X thrust-direction polynomial (unitless).

        Zero-pads to length 7 and reverses coefficient order (index 0 =
        highest degree).  Units from *value* are preserved; padded leading
        coefficients receive ``None`` as their unit.

        Parameters
        ----------
        value : ArrayWUnits or None
            X-component direction polynomial.  ``None`` clears the attribute.
        """
        if value is None:
            self._ux = value
            return

        values = np.atleast_1d(np.array(value.values, dtype=float))
        original_units = (
            list(value.units)
            if isinstance(value.units, (list, np.ndarray))
            else [value.units]
        )
        pad_length = 7 - len(values)

        if pad_length > 0:
            padded_values = np.pad(
                values, (0, pad_length), mode="constant", constant_values=0
            )
            reversed_values = padded_values[::-1]
            padded_units = original_units + [None] * pad_length
            reversed_units = padded_units[::-1]

            self._ux = ArrayWUnits(reversed_values, reversed_units)
        else:
            reversed_values = values[::-1]
            reversed_units = original_units[::-1]
            self._ux = ArrayWUnits(reversed_values, reversed_units)

        self._update_angles_from_cartesian()

    @property
    def uy(self) -> ArrayWUnits | None:
        """
        Y-component of the unit thrust-direction vector (unitless polynomial).

        Returns
        -------
        ArrayWUnits or None
        """
        return self._uy

    @uy.setter
    def uy(self, value):
        """
        Set the Y thrust-direction polynomial (unitless).

        Zero-pads to length 7 and reverses coefficient order (index 0 =
        highest degree).  Units from *value* are preserved; padded leading
        coefficients receive ``None`` as their unit.

        Parameters
        ----------
        value : ArrayWUnits or None
            Y-component direction polynomial.  ``None`` clears the attribute.
        """
        if value is None:
            self._uy = value
            return

        values = np.atleast_1d(np.array(value.values, dtype=float))
        original_units = (
            list(value.units)
            if isinstance(value.units, (list, np.ndarray))
            else [value.units]
        )
        pad_length = 7 - len(values)

        if pad_length > 0:
            padded_values = np.pad(
                values, (0, pad_length), mode="constant", constant_values=0
            )
            reversed_values = padded_values[::-1]
            padded_units = original_units + [None] * pad_length
            reversed_units = padded_units[::-1]

            self._uy = ArrayWUnits(reversed_values, reversed_units)
        else:
            reversed_values = values[::-1]
            reversed_units = original_units[::-1]
            self._uy = ArrayWUnits(reversed_values, reversed_units)

        self._update_angles_from_cartesian()

    @property
    def uz(self) -> ArrayWUnits | None:
        """
        Z-component of the unit thrust-direction vector (unitless polynomial).

        Returns
        -------
        ArrayWUnits or None
        """
        return self._uz

    @uz.setter
    def uz(self, value):
        """
        Set the Z thrust-direction polynomial (unitless).

        Zero-pads to length 7 and reverses coefficient order (index 0 =
        highest degree).  Units from *value* are preserved; padded leading
        coefficients receive ``None`` as their unit.

        Parameters
        ----------
        value : ArrayWUnits or None
            Z-component direction polynomial.  ``None`` clears the attribute.
        """
        if value is None:
            self._uz = value
            return

        values = np.atleast_1d(np.array(value.values, dtype=float))
        original_units = (
            list(value.units)
            if isinstance(value.units, (list, np.ndarray))
            else [value.units]
        )
        pad_length = 7 - len(values)

        if pad_length > 0:
            padded_values = np.pad(
                values, (0, pad_length), mode="constant", constant_values=0
            )
            reversed_values = padded_values[::-1]
            padded_units = original_units + [None] * pad_length
            reversed_units = padded_units[::-1]

            self._uz = ArrayWUnits(reversed_values, reversed_units)
        else:
            reversed_values = values[::-1]
            reversed_units = original_units[::-1]
            self._uz = ArrayWUnits(reversed_values, reversed_units)

        self._update_angles_from_cartesian()

    @property
    def allowed_decision_var(self) -> dict:
        """
        Switches for which burn parameters the optimizer may vary.

        Returns
        -------
        dict
            Maps each of ``ra``, ``dec``, ``ux``, ``uy``, ``uz``,
            ``start_time`` and ``end_time`` to ``"ON"`` or ``"OFF"``. All are
            ``"OFF"`` by default.
        """
        return self._allowed_decision_var

    @allowed_decision_var.setter
    def allowed_decision_var(self, new_values):
        """
        Switch decision variables on or off.

        Only the keys given are updated; the others keep their current value.

        Parameters
        ----------
        new_values : dict
            Maps decision-variable names to ``"ON"`` or ``"OFF"``.

        Raises
        ------
        TypeError
            If ``new_values`` is not a dict.
        KeyError
            If a key is not one of the allowed decision variables.
        ValueError
            If a value is not ``"ON"`` or ``"OFF"``.
        """
        if not isinstance(new_values, dict):
            raise TypeError("Inputs must be a dictionary")
        for key, value in new_values.items():
            if key not in self._allowed_decision_var:
                raise KeyError(f"{key} is not a valid decision variable")
            if value not in ["ON", "OFF"]:
                raise ValueError("Values must be 'ON' or 'OFF'")
            self._allowed_decision_var[key] = value

    @property
    def is_active(self) -> bool:
        """
        Whether the optimizer may vary this burn.

        Returns
        -------
        bool
            ``True`` if at least one entry of :attr:`allowed_decision_var` is
            ``"ON"``.
        """
        return any(man == "ON" for man in self._allowed_decision_var.values())

    @property
    def ra(self) -> ArrayWUnits | None:
        """
        Right ascension of the thrust direction.

        Kept in sync with ``ux``/``uy``/``uz``. It is ``None`` when the
        direction is time-varying, since a single angle cannot describe it.

        Returns
        -------
        ArrayWUnits or None
            Right ascension in degrees, or ``None`` if not defined.
        """
        return self._ra

    @ra.setter
    def ra(self, value):
        """
        Set the right ascension of the thrust direction.

        Once :attr:`dec` is also set, ``ux``/``uy``/``uz`` are recomputed from
        the two angles.

        Parameters
        ----------
        value : ArrayWUnits or None
            Right ascension, in degrees or radians.
        """
        self._ra = value
        if getattr(self, "_dec", None) is not None:
            self._update_cartesian_from_angles()

    @property
    def dec(self) -> ArrayWUnits | None:
        """
        Declination of the thrust direction.

        Kept in sync with ``ux``/``uy``/``uz``. It is ``None`` when the
        direction is time-varying, since a single angle cannot describe it.

        Returns
        -------
        ArrayWUnits or None
            Declination in degrees, or ``None`` if not defined.
        """
        return self._dec

    @dec.setter
    def dec(self, value):
        """
        Set the declination of the thrust direction.

        Once :attr:`ra` is also set, ``ux``/``uy``/``uz`` are recomputed from
        the two angles.

        Parameters
        ----------
        value : ArrayWUnits or None
            Declination, in degrees or radians.
        """
        self._dec = value
        if getattr(self, "_ra", None) is not None:
            self._update_cartesian_from_angles()

    def cartesian_to_spherical(self, ux=None, uy=None, uz=None):
        """
        Convert direction cosines to right ascension / declination in degrees.

        Stored ``ux``/``uy``/``uz`` polynomials are in descending degree order,
        so the constant term is the last entry (``values[-1]``). When all three
        components are given the vector is normalized before taking ``arcsin``.

        Parameters
        ----------
        ux, uy, uz : ArrayWUnits or float, optional
            Direction components. A stored polynomial contributes its constant
            term.

        Returns
        -------
        tuple of ArrayWUnits or ArrayWUnits
            ``(ra, dec)`` when all three components are given, ``ra`` alone
            when only ``ux`` and ``uy`` are given, and ``dec`` alone when only
            ``uz`` is given. Angles are in degrees, ``ra`` in [0, 360).

        Raises
        ------
        ValueError
            If the three components have zero norm, or if neither
            ``(ux, uy)`` nor ``uz`` is given.
        """
        if hasattr(ux, "values"):
            ux = ux.values[-1] if isinstance(ux.values, (list, np.ndarray)) and np.ndim(ux.values) > 0 else ux.values
        if hasattr(uy, "values"):
            uy = uy.values[-1] if isinstance(uy.values, (list, np.ndarray)) and np.ndim(uy.values) > 0 else uy.values
        if hasattr(uz, "values"):
            uz = uz.values[-1] if isinstance(uz.values, (list, np.ndarray)) and np.ndim(uz.values) > 0 else uz.values
        if ux is not None and uy is not None and uz is not None:
            norm = np.sqrt(ux**2 + uy**2 + uz**2)
            if norm == 0:
                raise ValueError("Thrust direction (ux, uy, uz) has zero norm; cannot derive ra/dec.")
            ra  = np.degrees(np.arctan2(uy, ux)) % 360
            dec = np.degrees(np.arcsin(np.clip(uz / norm, -1.0, 1.0)))
            return ArrayWUnits(ra, deg), ArrayWUnits(dec, deg)
        elif ux is not None and uy is not None:
            ra  = np.degrees(np.arctan2(uy, ux)) % 360
            return ArrayWUnits(ra, deg)
        elif uz is not None:
            dec = np.degrees(np.arcsin(np.clip(uz, -1.0, 1.0)))
            return ArrayWUnits(dec, deg)
        else:
            raise ValueError("At least one of (ux, uy) or uz must be provided.")

    def spherical_to_cartesian(self, ra=None, dec=None):
        """
        Convert right ascension / declination to direction cosines.

        Angles in degrees are converted to radians; angles with any other
        unit, or plain floats, are taken as radians.

        Parameters
        ----------
        ra, dec : ArrayWUnits or float, optional
            Right ascension and declination. An array contributes its first
            entry.

        Returns
        -------
        tuple of ArrayWUnits or ArrayWUnits
            ``(ux, uy, uz)`` when both angles are given, ``uz`` alone when only
            ``dec`` is given, and ``(cos ra, sin ra)`` when only ``ra`` is
            given. All are unitless.

        Raises
        ------
        ValueError
            If neither angle is given.
        """
        ra_val = ra.values[0]  if hasattr(ra,  "values") and isinstance(ra.values, (list, np.ndarray)) else (ra.values  if hasattr(ra,  "values") else ra)
        dec_val = dec.values[0] if hasattr(dec, "values") and isinstance(dec.values, (list, np.ndarray)) else (dec.values if hasattr(dec, "values") else dec)
        ra_unit  = getattr(ra,  "units", None)
        dec_unit = getattr(dec, "units", None)
        if ra_val is not None and ra_unit == deg:
            ra_val = np.radians(ra_val)
        if dec_val is not None and dec_unit == deg:
            dec_val = np.radians(dec_val)
        if ra_val is not None and dec_val is not None:
            ux = np.cos(dec_val) * np.cos(ra_val)
            uy = np.cos(dec_val) * np.sin(ra_val)
            uz = np.sin(dec_val)
            return ArrayWUnits(ux, None), ArrayWUnits(uy, None), ArrayWUnits(uz, None)
        elif dec_val is not None:
            return ArrayWUnits(np.sin(dec_val), None)
        elif ra_val is not None:
            return ArrayWUnits(np.cos(ra_val), None), ArrayWUnits(np.sin(ra_val), None)
        else:
            raise ValueError("At least one of ra or dec must be provided.")
        
    @staticmethod
    def _is_constant_polynomial(poly) -> bool:
        """True if every coefficient except the constant term (last entry) is zero."""
        values = np.asarray(poly.values, dtype=float).reshape(-1)
        return bool(np.all(values[:-1] == 0.0))

    def _update_angles_from_cartesian(self):
        """
        Refresh ``ra``/``dec`` from the ``ux``/``uy``/``uz`` polynomials.

        Notes
        -----
        ``ra``/``dec`` are a scalar view of the thrust direction, so they are
        only defined when all three direction polynomials are constant. For a
        time-varying direction they are cleared to ``None``, which makes
        ``FiniteBurn`` evaluate the ``ux``/``uy``/``uz`` polynomials at every
        epoch instead of pointing along a single frozen direction.
        """
        if getattr(self, '_updating', False):
            return
        ux = getattr(self, "_ux", None)
        uy = getattr(self, "_uy", None)
        uz = getattr(self, "_uz", None)
        if ux is None or uy is None or uz is None:
            return
        if not all(self._is_constant_polynomial(u) for u in (ux, uy, uz)):
            self._ra = None
            self._dec = None
            return
        self._ra, self._dec = self.cartesian_to_spherical(ux=ux, uy=uy, uz=uz)

    def _update_cartesian_from_angles(self):
        """
        Refresh ``ux``/``uy``/``uz`` from ``ra``/``dec``.

        Notes
        -----
        Does nothing until both angles are set. The ``_updating`` flag stops
        the ``ux``/``uy``/``uz`` setters from calling
        :meth:`_update_angles_from_cartesian` back while this runs.
        """
        if getattr(self, '_updating', False):
            return
        ra  = getattr(self, "_ra",  None)
        dec = getattr(self, "_dec", None)
        if ra is not None and dec is not None:
            self._updating = True
            ux_val, uy_val, uz_val = self.spherical_to_cartesian(ra, dec)
            self.ux = ux_val
            self.uy = uy_val
            self.uz = uz_val
            self._updating = False

    def evaluate_polynomial(self, values, t: float) -> ArrayWUnits:
        """
        Evaluate a stored polynomial at an epoch.

        Parameters
        ----------
        values : ArrayWUnits
            A stored 7-coefficient polynomial in descending degree order, or a
            scalar, which is returned unchanged.
        t : float
            Epoch in TDB seconds past J2000.

        Returns
        -------
        ArrayWUnits
            The polynomial's value at ``t``.

        Raises
        ------
        ValueError
            If ``values`` is neither a scalar nor an array.
        """
        if isinstance(values.values, (float, int)):
            return values
        elif isinstance(values.values, (list, tuple, np.ndarray)):
            if len(values.values) == 7:
                # values.values is stored in descending order of degree
                # (index 0 = t^6 coefficient, index 6 = constant term; see the
                # thrust/mass_flow/ux/uy/uz setters above), so values.values[i]
                # pairs directly with exponent (6 - i) -- no reversal needed.
                # Matches FiniteBurn._evaluate_polynomial, which evaluates the
                # same stored polynomials.
                y = sum(values.values[i] * t ** (6 - i) for i in range(7))
                return ArrayWUnits(y, values.units)
        else:
            raise ValueError("6th-order polynomial is expected")

    def get_u_vec(self, t: float) -> ArrayWUnits:
        """
        Thrust-direction vector at an epoch.

        Parameters
        ----------
        t : float
            Epoch in TDB seconds past J2000.

        Returns
        -------
        ArrayWUnits
            ``[ux, uy, uz]`` evaluated at ``t``. It is not normalized.

        Raises
        ------
        ValueError
            If any of ``ux``/``uy``/``uz`` is not set.
        """
        if self.ux is None or self.uy is None or self.uz is None:
            raise ValueError("Thrust direction components are not fully defined.")
        ux_t = self.evaluate_polynomial(self.ux, t)
        uy_t = self.evaluate_polynomial(self.uy, t)
        uz_t = self.evaluate_polynomial(self.uz, t)
        return ArrayWUnits(
            [ux_t.values, uy_t.values, uz_t.values],
            [ux_t.units, uy_t.units, uz_t.units],
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    @staticmethod
    def _poly_to_dict(awu):
        """
        Serialize a stored polynomial (``thrust``/``mass_flow``/``ux``/``uy``/``uz``)
        to a plain dict.

        These are stored with one ``Units`` per coefficient (e.g. kN/s^6 .. kN),
        not a single shared unit, so ``ArrayWUnits.units`` returns an array here
        rather than a scalar ``Units`` -- handle both.
        """
        if awu is None:
            return None
        units = awu.units
        units_data = (
            [u.to_dict() for u in units] if isinstance(units, np.ndarray)
            else units.to_dict()
        )
        return {"values": np.asarray(awu.values).tolist(), "units": units_data}

    @staticmethod
    def _poly_from_dict(d):
        """Inverse of :meth:`_poly_to_dict`."""
        if d is None:
            return None
        from scarabaeus.units.Units import Units

        units_data = d["units"]
        units = (
            np.array([Units.from_dict(u) for u in units_data])
            if isinstance(units_data, list)
            else Units.from_dict(units_data)
        )
        return ArrayWUnits(np.array(d["values"]), units)

    def to_dict(self) -> dict:
        """
        Serialize this Maneuver's stored polynomial/epoch data to a plain dict.

        Captures the already-processed internal representation (padded to 7
        terms, descending degree order, per-coefficient units) directly --
        see :meth:`from_dict` for why that distinction matters on reload.
        """
        return {
            "thrust": self._poly_to_dict(self._thrust),
            "mass_flow": self._poly_to_dict(self._mass_flow),
            "start_time": (
                self._start_time.to_dict() if self._start_time is not None else None
            ),
            "end_time": (
                self._end_time.to_dict() if self._end_time is not None else None
            ),
            "ux": self._poly_to_dict(self._ux),
            "uy": self._poly_to_dict(self._uy),
            "uz": self._poly_to_dict(self._uz),
            "allowed_decision_var": dict(self._allowed_decision_var),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Maneuver":
        """
        Reconstruct a Maneuver from a dict produced by :meth:`to_dict`.

        Sets the already-processed internal fields directly rather than
        through the public thrust/mass_flow/ux/uy/uz setters: those expect
        raw (unpadded, ascending-order) input and re-pad/re-reverse it, so
        feeding them the already-stored representation back would silently
        reverse the coefficient order a second time.
        """
        maneuver = cls()
        maneuver._thrust = cls._poly_from_dict(data.get("thrust"))
        maneuver._mass_flow = cls._poly_from_dict(data.get("mass_flow"))
        maneuver._start_time = (
            EpochArray.from_dict(data["start_time"])
            if data.get("start_time") is not None else None
        )
        maneuver._end_time = (
            EpochArray.from_dict(data["end_time"])
            if data.get("end_time") is not None else None
        )
        maneuver._ux = cls._poly_from_dict(data.get("ux"))
        maneuver._uy = cls._poly_from_dict(data.get("uy"))
        maneuver._uz = cls._poly_from_dict(data.get("uz"))
        maneuver._update_angles_from_cartesian()
        if data.get("allowed_decision_var"):
            maneuver.allowed_decision_var = data["allowed_decision_var"]
        return maneuver