# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np
from scarabaeus import (
    ArrayWUnits,
    Units,
)

# ------------------#
#  Generate Units  #
# ------------------#
deg, sec = Units.get_units(["deg", "sec"])

# -----------------------#
#    Class Definition   #
# -----------------------#


class DecisionVariable:
    """ Object that holds one decision variable's information.

    One instance per optimizable quantity on one maneuver. Holds the bounds,
    the scale factor, and the conversion between physical and scaled values.

    Bounds and scale factor are two views of the same thing and either can be
    supplied. Given bounds, the scale factor follows as half the range. Given
    a scale factor, the bounds follow as the current value plus and minus it.

    Parameters
    ----------
    maneuver : FiniteBurn
        The maneuver this variable belongs to.
    variable_name : str
        Which quantity to optimize: ``"ra"``, ``"dec"``, ``"ux"``, ``"uy"``,
        ``"uz"``, ``"start_time"`` or ``"end_time"``.
    physical_value : ArrayWUnits or EpochArray
        Current value, taken from the maneuver by the caller.
    lb, ub : float, optional
        Bounds. For the time variables these are offsets in seconds
        relative to the maneuver's current time, not absolute epochs.
        ``None`` takes the side from ``default_bounds[variable_name]`` for
        an angle, set once at construction; a time variable has no default
        and needs a bound on each side, or a scale factor to derive the
        missing side from. Change a bound later through the ``lb``/``ub``
        setters; setting ``None`` restores an angle's default. Default
        ``None``.
    sf : float, optional
        Scale factor. Supply this or bounds; see ``scale_factor`` for what
        happens when neither is given. Defaults to ``None``.
    maneuver_idx : int
        Index of the maneuver in the mission's maneuver list.
    min_burn_s : float, optional
        Shortest burn an ``end_time`` may shrink to, in seconds, as resolved
        by the caller. ``None`` uses ``default_min_burn_duration``
        (60 s). Defaults to ``None``.
    min_coast_s : float, optional
        Coast kept between an ``end_time`` and the next maneuver's start, in
        seconds, as resolved by the caller. ``None`` uses
        ``default_min_coast`` (1 s). Defaults to ``None``.
    next_maneuver : FiniteBurn, optional
        The following maneuver, used to clamp an ``end_time`` upper bound.
        Defaults to ``None``.

    Raises
    ------
    ValueError
        If ``variable_name`` is ``"ra"`` or ``"dec"`` and ``physical_value``
        is ``None``: the maneuver's ux/uy/uz direction polynomials vary with
        time, so it has no scalar pointing to optimize.

    Attributes
    ----------
    _maneuver : FiniteBurn
        The maneuver this variable belongs to. Replaced each iteration during
        a solve, via the ``maneuver`` setter.
    _variable_name : str
        Which quantity; an angle has an entry in ``default_bounds``.
    _physical_value : float
        Last unscaled physical value. Written by ``unscale``, not by the solver.
    _lb, _ub : float or None
        Bounds before any epoch offset or clamping: the caller's, or
        ``default_bounds`` for an angle. ``None`` only for a side still to be
        derived from the scale factor.
    _sf : float
        Scale factor. Half the bound range under the usual construction.
    maneuver_idx : int
        Index of the maneuver within the mission's maneuver list.
    _next_maneuver : FiniteBurn or None
        The following maneuver, used to stop an ``end_time`` running into it.
    _abs_lb, _abs_ub : float
        Absolute bounds in physical units, after epoch offsets and clamping.
        Cached at construction and used in every scaling calculation.
    _scaled_value : float
        The initial guess for this variable, in scaled units.

    See Also
    --------
    scarabaeus.guidance.DecisionVector.DecisionVector : Builds and holds the full set of decision variables.
    """

    # ------------------------------------------------------------------
    # Default bounds
    # ------------------------------------------------------------------

    # Shortest burn an end_time may shrink to, when the spec gives none.
    default_min_burn_duration = ArrayWUnits(60.0, sec)

    # Coast kept before the next maneuver, when none is given.
    default_min_coast = ArrayWUnits(1.0, sec)

    # (lower, upper) per variable, used for a side that is not supplied. The
    # angles carry units; the ux/uy/uz direction cosines have none. A time
    # variable has no default, because how far a burn may move is the caller's
    # decision. Read through _default_bounds(), which gives plain degrees.
    default_bounds = {
        "ux":  (-1.0, 1.0),
        "uy":  (-1.0, 1.0),
        "uz":  (-1.0, 1.0),
        "ra":  (ArrayWUnits(0.0, deg),   ArrayWUnits(360.0, deg)),
        "dec": (ArrayWUnits(-90.0, deg), ArrayWUnits(90.0, deg)),
    }

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def maneuver(self):
        """The maneuver this variable belongs to.

        Set every iteration, once the solution has been unpacked into fresh
        deep-copied maneuvers. The setter deliberately does NOT re-cache
        ``_abs_lb`` and ``_abs_ub``: the new maneuver has different times, so
        recomputing would shift the scaling mid-solve and move the problem
        under IPOPT. The bounds stay pinned to the initial guess for the
        whole run."""
        return self._maneuver

    @maneuver.setter
    def maneuver(self, value):
        self._maneuver = value
        self.update_maneuver_object()

    @property
    def variable_name(self) -> str:
        """Which quantity this variable optimizes.

        Unlike the ``maneuver`` setter, the setter here does re-cache the
        absolute bounds, because a different quantity has different bounds
        entirely."""
        return self._variable_name

    @variable_name.setter
    def variable_name(self, value):
        self._variable_name = value
        self._abs_lb, self._abs_ub = self.bounds()
        self.update_maneuver_object()
        self.scale_factor()

    @property
    def lb(self) -> float | None:
        """User-supplied lower bound, before offsets and clamping."""
        return self._lb

    @lb.setter
    def lb(self, value):
        if value is None and self._variable_name in self.default_bounds:
            value = self._default_bounds(self._variable_name)[0]
        self._lb = value
        self._abs_lb, self._abs_ub = self.bounds()
        self.scale_factor()

    @property
    def ub(self) -> float | None:
        """User-supplied upper bound, before offsets and clamping."""
        return self._ub

    @ub.setter
    def ub(self, value):
        if value is None and self._variable_name in self.default_bounds:
            value = self._default_bounds(self._variable_name)[1]
        self._ub = value
        self._abs_lb, self._abs_ub = self.bounds()
        self.scale_factor()

    @property
    def sf(self) -> float:
        """Scale factor. Half the bound range unless set explicitly.

        A derived scale factor follows the bounds: changing ``lb`` or ``ub``
        through their setters recomputes it, so the scaled bounds stay at
        [-1, +1]. An explicit one is kept as set; setting ``None`` goes back
        to the derived value. The setter does not recompute ``_lb`` and
        ``_ub`` from the new scale factor, so setting ``sf`` here is not the
        same as passing it to the constructor, which does derive missing
        bounds from it."""
        return self._sf

    @sf.setter
    def sf(self, value):
        self._sf_given = value is not None
        self._sf = value
        self._abs_lb, self._abs_ub = self.bounds()
        self.scale_factor()

    @property
    def physical_value(self) -> float:
        """Last physical value written by ``unscale``.

        This is not live: it holds whatever ``unscale`` last computed, and is
        not refreshed when the maneuver object changes."""
        return self._physical_value

    @physical_value.setter
    def physical_value(self, value):
        self._physical_value = value

    @property
    def scaled_lb(self) -> float:
        """Lower bound in scaled units. Exactly -1 when sf is half the range."""
        offset = 0.5 * (self._abs_lb + self._abs_ub)
        return (self._abs_lb - offset) / self._sf

    @property
    def scaled_ub(self) -> float:
        """Upper bound in scaled units. Exactly +1 when sf is half the range."""
        offset = 0.5 * (self._abs_lb + self._abs_ub)
        return (self._abs_ub - offset) / self._sf

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(
        self,
        maneuver=None,
        variable_name=None,
        physical_value=None,
        lb=None,
        ub=None,
        sf=None,
        maneuver_idx=None,
        next_maneuver=None,
        min_burn_s=None,
        min_coast_s=None,
    ):
        # Reject ra/dec variables on a maneuver whose pointing is time varying.
        if variable_name in ("ra", "dec") and physical_value is None:
            raise ValueError(
                f"Maneuver {maneuver_idx} has no scalar '{variable_name}': its ux/uy/uz "
                "direction polynomials vary with time, so ra/dec cannot be decision variables."
            )

        self._maneuver = maneuver
        self._variable_name = variable_name
        self._physical_value = physical_value
        # A side not supplied takes default_bounds, unless sf is given, in which
        # case scale_factor() derives it from sf (as it always does for a time
        # variable, which has no default). sf None derives it from the bounds.
        default_lb, default_ub = (self._default_bounds(variable_name)
                                  if variable_name in self.default_bounds else (None, None))
        self._lb = lb if lb is not None or sf is not None else default_lb
        self._ub = ub if ub is not None or sf is not None else default_ub
        self._sf = sf
        self._sf_given = sf is not None
        self.maneuver_idx = maneuver_idx
        self._next_maneuver = next_maneuver
        self._min_burn_s = (min_burn_s if min_burn_s is not None
                            else float(self.default_min_burn_duration.convert_to(sec).values))
        self._min_coast_s = (min_coast_s if min_coast_s is not None
                             else float(self.default_min_coast.convert_to(sec).values))

        # Cache absolute bounds once, at construction.
        self._abs_lb, self._abs_ub = self.bounds()

        self.update_maneuver_object()

        # Fill in whichever of bounds and scale factor was not supplied.
        self.scale_factor()

        # Initial guess in scaled units.
        self._scaled_value = self.scaled_value()

    # ------------------------------------------------------------------
    # Bounds and scaling
    # ------------------------------------------------------------------

    @classmethod
    def _default_bounds(cls, variable_name):
        """
        A variable's default ``(lower, upper)`` as plain numbers.

        Parameters
        ----------
        variable_name : str
            A key of ``default_bounds``.

        Returns
        -------
        tuple of float
            Degrees for an angle, unitless for a direction cosine.
        """
        return tuple(float(side.convert_to(deg).values) if hasattr(side, "convert_to") else float(side)
                     for side in cls.default_bounds[variable_name])

    def _get_val(self, value):
        """
        Extract a scalar float from an EpochArray, ArrayWUnits, or bare number.

        Parameters
        ----------
        value : EpochArray, ArrayWUnits, or scalar

        Returns
        -------
        float
        """
        # EpochArray shape (nested .times.values).
        if hasattr(value, "times"):
            return float(np.asarray(value.times.values).reshape(-1)[0])

        # ArrayWUnits shape (flat .values).
        if hasattr(value, "values"):
            return float(value.values)

        return float(value)

    def scale_factor(self):
        """
        Compute scale factor from bounds or bounds from scale factor.

        Bounds and scale factor are two views of the same range, so the
        caller supplies one and this derives the other. Supplying both leaves
        each as given.

        Notes
        -----
        The scale factor is derived from ``_abs_lb`` and ``_abs_ub`` rather
        than the raw user bounds, so it works whether the bounds came from
        the caller or, for an angle, from ``default_bounds``.

        Bounds derived from a scale factor are written in the same form
        ``bounds()`` reads them: offsets ``-sf`` / ``+sf`` for the time
        variables, which ``bounds()`` then adds to the maneuver's current
        time, and absolute ``value - sf`` / ``value + sf`` for the angles.
        Only a missing side is filled in, so a bound the caller did supply
        is kept as given.
        """
        # No scale factor supplied -> half the bound range, so scaled values map
        # to [-1, +1]; recomputed whenever the bounds change.
        if not self._sf_given:
            self._sf = (self._abs_ub - self._abs_lb) / 2.0

        # Scale factor supplied but a bound is not -> fill the missing side from sf.
        elif self._lb is None or self._ub is None:
            # Time bounds are offsets from the current time (see bounds()), so
            # they center on zero; angle bounds are absolute and center on the
            # current value.
            if self._variable_name in ("start_time", "end_time"):
                center = 0.0
            else:
                center = self._get_val(getattr(self._maneuver, self._variable_name))

            if self._lb is None:
                self._lb = center - self._sf
            if self._ub is None:
                self._ub = center + self._sf

            # Refresh the cached absolute bounds since _lb/_ub just changed.
            self._abs_lb, self._abs_ub = self.bounds()

    def bounds(self):
        """
        Absolute bounds in physical units.

        For the angle variables this is just the user bounds, or the defaults.
        For the time variables the bounds are treated as offsets and added to
        the maneuver's current time, then an ``end_time`` gets two extra
        clamps: it cannot land before its own start plus a minimum duration,
        and it cannot run into the following maneuver.

        Returns
        -------
        (float, float)
            Lower and upper bound.

        Raises
        ------
        ValueError
            If a time variable is missing a bound and has no scale factor to
            derive it from.
        """
        if self._variable_name in ("start_time", "end_time"):

            # A time variable has no default: a missing side comes from the
            # scale factor, or the caller has not said how far it may move.
            if (self._lb is None or self._ub is None) and self._sf is None:
                raise ValueError(
                    f"Maneuver {self.maneuver_idx}: '{self._variable_name}' has no "
                    f"bound and no scale factor. A time variable needs a stated "
                    f"(lower, upper) in seconds relative to its current epoch.")
            lb = self._lb if self._lb is not None else -self._sf
            ub = self._ub if self._ub is not None else self._sf

        else:

            # A side is still None only while scale_factor() has yet to derive
            # it from sf; the default stands in until then.
            default_lb, default_ub = self._default_bounds(self._variable_name)
            lb = self._lb if self._lb is not None else default_lb
            ub = self._ub if self._ub is not None else default_ub

        if self._variable_name in ("start_time", "end_time"):
            # Time bounds are offsets relative to the variable's current value.
            if self._variable_name == "start_time":
                t_ref = self._get_val(self._maneuver.start_time)
            else:
                t_ref = self._get_val(self._maneuver.end_time)

            lb = t_ref + lb
            ub = t_ref + ub

            # End times: floor at start + the shortest burn, ceiling at the
            # next maneuver's start minus min_coast. A burn already shorter
            # than the minimum is floored at its own end, so the solve starts
            # inside its box rather than having IPOPT lengthen it; likewise a
            # burn already closer than min_coast is capped at its own end.
            if self._variable_name == "end_time":
                lb = max(lb, min(self._get_val(self._maneuver.start_time) + self._min_burn_s,
                                 t_ref))
                if self._next_maneuver is not None:
                    ub = min(ub, max(self._get_val(self._next_maneuver.start_time) - self._min_coast_s,
                                     t_ref))

        return lb, ub

    def scaled_value(self):
        """
        Current physical value of this variable, in scaled units.

        Reads the value off the maneuver object rather than from
        ``_physical_value``.

        Returns
        -------
        float
            Roughly in [-1, 1] if the value sits inside its bounds.
        """
        # Midpoint of the bounds maps to zero.
        offset = (self._abs_lb + self._abs_ub) / 2
        value = getattr(self._maneuver, self._variable_name)
        x_scaled = (self._get_val(value) - offset) / self._sf
        return x_scaled

    def unscale(self, x_scaled):
        """
        Convert a scaled value back to physical units.

        Parameters
        ----------
        x_scaled : float
            Scaled value, normally in [-1, 1].

        Returns
        -------
        float
            Physical value.

        Notes
        -----
        Side effect: writes the result to ``self._physical_value``.
        """
        # Midpoint of the bounds maps to zero.
        offset = 0.5 * (self._abs_lb + self._abs_ub)

        self._physical_value = offset + self._sf * x_scaled

        return self._physical_value

    # ------------------------------------------------------------------
    # Maneuver flags
    # ------------------------------------------------------------------

    def update_maneuver_object(self):
        """
        Mark this variable as active on the maneuver.

        Notes
        -----
        The assignment ``self._maneuver.allowed_decision_var={...}`` looks
        like a replacement, but ``allowed_decision_var`` is a property on
        ``Maneuver`` whose setter merges key by key into the underlying dict.
        Several variables on the same maneuver therefore accumulate rather
        than overwrite each other.
        """
        for variable_name in self._maneuver.allowed_decision_var:
            if self._variable_name == variable_name:
                self._maneuver.allowed_decision_var = {self._variable_name: "ON"}
