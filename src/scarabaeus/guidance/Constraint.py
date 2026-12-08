# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np
from scarabaeus import (
    ArrayWUnits,
    Bplane,
    Units,
)

# ------------------#
#  Generate Units  #
# ------------------#
km, sec = Units.get_units(["km", "sec"])

# -----------------------#
#    Class Definition   #
# -----------------------#


class Constraint:
    """ A single scalar constraint on one state component at one epoch.

    The residual is the signed difference between the propagated state and the
    target:

    .. math::

        r = s(t) - s_{target}

    where :math:`s` is the component named by ``state_component``, read from
    the state object at epoch :math:`t`. IPOPT works with the scaled residual
    :math:`r / sf`.

    Parameters
    ----------
    state : StateOptObject
        The state this constraint reads from. Owns the epoch and performs the
        interpolation into the propagated trajectory. Shared between every
        constraint that targets the same epoch.
    state_component : str
        Name of the state component to constrain: one of ``x``, ``y``, ``z``,
        ``vx``, ``vy``, ``vz``, the B-plane components ``bdott`` and
        ``bdotr``, or the close-approach component ``rdotv``.
    target : ArrayWUnits
        Desired value of that component, with units matching it: a length
        for position and the B-plane components (e.g. ``ArrayWUnits(14000,
        km)``), a speed for velocity, an area per time for ``rdotv`` (e.g.
        ``ArrayWUnits(0, km**2 / sec)``). A bare number raises. Stored in
        the component's unit (see ``component_units``).
    constraint_type : str, optional
        One of ``"equal"``, ``"greater or equal"``, or ``"less or equal"``.
        Determines the bounds handed to IPOPT. Defaults to
        ``default_constraint_type`` (``"equal"``).
    acceptable_error : ArrayWUnits, optional
        How far off is tolerable, with units matching the component: a length
        for position and the B-plane components (e.g. ``ArrayWUnits(10, m)``),
        a speed for velocity (e.g. ``ArrayWUnits(1, mm / sec)``), an area per
        time for ``rdotv``. A bare number raises. Feeds the default scale
        factor. Defaults to ``default_acceptable_error[state_component]``.
    tolerance : float, optional
        Convergence tolerance on the scaled residual. Feeds the default scale
        factor. Defaults to ``default_tolerance`` (``1e-7``).
    sf : float, optional
        Scale factor. Overrides the computed default when given, which is how
        a user rebalances one constraint row against the others. Defaults to
        ``None``, meaning ``acceptable_error / tolerance``.
    gm : ArrayWUnits, optional
        Gravitational parameter of the target body, with units, such as
        ``constants.VENUS.GM``; a bare number raises. Required when
        ``state_component`` is ``"bdott"`` or ``"bdotr"``; unused otherwise.
        Defaults to ``None``.

    Notes
    -----
    The epoch is not stored here. It belongs to the state object, and
    ``constraint.epoch`` reads through to it, so every constraint sharing a
    state also shares its epoch by construction.

    ``"bdott"`` and ``"bdotr"`` are B-plane targeting parameters computed
    from the state's full six-component Cartesian state and ``gm``, via
    :meth:`~scarabaeus.Bplane.cart_to_bplane`, rather than
    read directly off the state object like the six Cartesian components
    are.

    ``"rdotv"`` is the position vector dotted with the velocity vector,
    computed from the state's full six-component Cartesian state alone (no
    ``gm`` needed). Targeting it to zero constrains the state to a closest
    approach (or farthest departure) point, where the radial velocity
    vanishes.

    **Defaults.** Every setting not given at construction is filled in once,
    from the ``default_acceptable_error`` table (by component),
    ``default_tolerance`` and ``default_constraint_type``, so each instance
    holds concrete values. Change one afterwards through its setter, e.g.
    ``constraint.acceptable_error = ArrayWUnits(1, m)``; setting it to ``None`` restores
    the default. ``sf`` is the exception: it stays ``acceptable_error /
    tolerance`` unless set explicitly, so it follows later changes to either.

    See Also
    --------
    scarabaeus.guidance.ConstraintVector.ConstraintVector : Builds and evaluates the full set of constraints.
    scarabaeus.guidance.StateOptObject.StateOptObject : Supplies the interpolated state.
    scarabaeus.Bplane : Supplies the B-plane value and partials.
    """

    # ------------------------------------------------------------------
    # Component kinds
    # ------------------------------------------------------------------

    # State components computed from the full Cartesian state plus a
    # gravitational parameter, rather than read directly off a StateOptObject.
    # See ``gm`` and ``build_constraints``'s ``gm`` config key.
    bplane_components = ("bdott", "bdotr")

    # State components computed from the full Cartesian state alone, no
    # gravitational parameter needed.
    close_approach_components = ("rdotv",)

    # ------------------------------------------------------------------
    # Defaults
    # ------------------------------------------------------------------

    # Acceptable error per state component, used when none is given. Its keys
    # are also the components a constraint can target.
    #
    # The position-like rows are balanced to the same ~10 m miss, so no row
    # dominates the scaled constraint vector by default:
    #   x, y, z, bdott, bdotr   10 m
    #   rdotv                   0.07 km^2/s. Near closest approach
    #                           d(r.v) ~ v * dr_along-track, so at a ~7 km/s
    #                           flyby this is ~10 m along-track (~1.5 ms of
    #                           arrival time). Faster or slower flybys shift
    #                           it in proportion: set acceptable_error for
    #                           rdotv as v_flyby * the miss you accept.
    default_acceptable_error = {
        "x":     ArrayWUnits(0.01, km),
        "y":     ArrayWUnits(0.01, km),
        "z":     ArrayWUnits(0.01, km),
        "vx":    ArrayWUnits(1e-6, km / sec),
        "vy":    ArrayWUnits(1e-6, km / sec),
        "vz":    ArrayWUnits(1e-6, km / sec),
        "bdott": ArrayWUnits(0.01, km),
        "bdotr": ArrayWUnits(0.01, km),
        "rdotv": ArrayWUnits(0.07, km**2 / sec),
    }

    # The unit each component is evaluated in: km for position and the
    # B-plane components, km/s for velocity, km^2/s for rdotv. An acceptable
    # error is converted to it once, when set.
    component_units = {
        "x": km, "y": km, "z": km,
        "vx": km / sec, "vy": km / sec, "vz": km / sec,
        "bdott": km, "bdotr": km,
        "rdotv": km**2 / sec,
    }

    # Convergence tolerance on the scaled residual.
    default_tolerance = 1e-7

    # Constraint types, and the one used when none is given.
    constraint_types        = ("equal", "greater or equal", "less or equal")
    default_constraint_type = "equal"

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def epoch(self) -> float:
        """Epoch this constraint is evaluated at. Owned by the state object."""
        return self.state.epoch

    @property
    def state_component(self) -> str:
        """Name of the state component being constrained."""
        return self._state_component

    @state_component.setter
    def state_component(self, value):
        if value not in self.default_acceptable_error:
            raise ValueError(
                f"Unknown state component {value!r}. Known components: "
                f"{list(self.default_acceptable_error)}.")
        self._state_component = value

    @property
    def is_bplane(self) -> bool:
        """True if the component is a B-plane parameter, computed from the full
        Cartesian state and ``gm``."""
        return self.state_component in self.bplane_components

    @property
    def is_close_approach(self) -> bool:
        """True if the component is r.v, computed from the full Cartesian state
        without ``gm``."""
        return self.state_component in self.close_approach_components

    @property
    def target(self) -> float:
        """Desired value of the constrained component, in the component's unit
        (see ``component_units``). Set it with units, e.g. ``ArrayWUnits(1.5e8, km)``."""
        return self._target

    @target.setter
    def target(self, value):
        unit = self.component_units[self.state_component]
        if not hasattr(value, "convert_to"):
            raise ValueError(
                f"target for {self.state_component!r} needs units - got the bare "
                f"number {value!r}. Write it with its unit, e.g. "
                f"ArrayWUnits({value!r}, {unit}).")
        try:
            self._target = float(np.ravel(value.convert_to(unit).values)[0])
        except ValueError:
            raise ValueError(
                f"target for {self.state_component!r} must be in units of {unit} - "
                f"got {value!r}.") from None

    @property
    def constraint_type(self) -> str:
        """``"equal"``, ``"greater or equal"`` or ``"less or equal"``."""
        return self._constraint_type

    @constraint_type.setter
    def constraint_type(self, value):
        value = value if value is not None else self.default_constraint_type
        if value not in self.constraint_types:
            raise ValueError(
                f"Unknown constraint type {value!r}. Use one of "
                f"{list(self.constraint_types)}.")
        self._constraint_type = value

    @property
    def tolerance(self) -> float:
        """Convergence tolerance on the scaled residual."""
        return self._tolerance

    @tolerance.setter
    def tolerance(self, value):
        value = value if value is not None else self.default_tolerance
        if not value > 0:
            raise ValueError(f"tolerance must be positive - got {value!r}.")
        self._tolerance = value

    @property
    def acceptable_error(self) -> float:
        """How far off is tolerable, in the component's unit (see
        ``component_units``). Set it with units, e.g. ``ArrayWUnits(10, m)``."""
        return self._acceptable_error

    @acceptable_error.setter
    def acceptable_error(self, value):
        value = value if value is not None else self.default_acceptable_error[self.state_component]
        unit = self.component_units[self.state_component]
        if not hasattr(value, "convert_to"):
            raise ValueError(
                f"acceptable_error for {self.state_component!r} needs units - got the "
                f"bare number {value!r}. Write it with its unit, e.g. "
                f"ArrayWUnits({value!r}, {unit}).")
        try:
            value_si = float(np.ravel(value.convert_to(unit).values)[0])
        except ValueError:
            raise ValueError(
                f"acceptable_error for {self.state_component!r} must be in units of "
                f"{unit} - got {value!r}.") from None
        if not value_si > 0:
            raise ValueError(f"acceptable_error must be positive - got {value!r}.")
        self._acceptable_error = value_si

    @property
    def gm(self) -> float:
        """Gravitational parameter of the B-plane body, in km^3/s^2, or
        ``None``. Set it with units, e.g. ``constants.VENUS.GM``."""
        return self._gm

    @gm.setter
    def gm(self, value):
        if value is None:
            self._gm = None
            return
        if not hasattr(value, "convert_to"):
            raise ValueError(
                f"gm needs units - got the bare number {value!r}. Pass the body's "
                f"GM with its units, e.g. constants.VENUS.GM, or "
                f"ArrayWUnits({value!r}, km**3 / sec**2).")
        try:
            value_si = float(np.ravel(value.convert_to(km**3 / sec**2).values)[0])
        except ValueError:
            raise ValueError(f"gm must be in units of km^3/s^2 - got {value!r}.") from None
        if not value_si > 0:
            raise ValueError(f"gm must be positive - got {value!r}.")
        self._gm = value_si

    @property
    def sf(self) -> float:
        """Scale factor applied to the residual before IPOPT sees it.

        ``acceptable_error / tolerance`` unless set explicitly, so a scaled
        residual of 1.0 means the constraint is off by exactly the acceptable
        error. Setting it to ``None`` goes back to that derived value."""
        return self._sf if self._sf is not None else self.acceptable_error / self.tolerance

    @sf.setter
    def sf(self, value):
        if value is not None and not value > 0:
            raise ValueError(f"sf must be positive - got {value!r}.")
        self._sf = value

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(
        self,
        state,
        state_component,
        target,
        constraint_type=None,
        acceptable_error=None,
        tolerance=None,
        sf=None,
        gm=None,
    ):
        self.state = state
        self.state_component = state_component
        self.target = target
        self.acceptable_error = acceptable_error
        self.tolerance = tolerance
        self.constraint_type = constraint_type
        self.sf = sf
        self.gm = gm

        # Row position in the constraint vector, and the maneuvers at or
        # before this constraint's epoch; both set by ConstraintVector.
        self.row_idx = None
        self.dependent_maneuvers = []

        # Cached last-evaluation values.
        self.physical_value = None
        self.scaled_value = None

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_unscaled(self, trajectory):
        """
        Evaluate the unscaled residual against a propagated trajectory.

        Parameters
        ----------
        trajectory : Trajectory
            The propagated trajectory to read the state from.

        Returns
        -------
        physical_value : float
            Signed residual in physical units, ``actual - target``.

        Notes
        -----
        Refreshes the state object from the trajectory first, so calling this
        on one constraint updates every constraint sharing that state.

        For ``"bdott"``/``"bdotr"``, ``actual`` is computed from the state's
        full six-component Cartesian state and ``self.gm`` rather than read
        directly off the state object. For ``"rdotv"``, ``actual`` is the
        position vector dotted with the velocity vector, computed the same
        way but without needing ``self.gm``.
        """
        self.state.update_state_from_trajectory(trajectory)

        if self.is_bplane:
            cartesian_state = np.array([
                self.state.x, self.state.y, self.state.z,
                self.state.vx, self.state.vy, self.state.vz,
            ])

            # Compute both B-plane parameters and pick out the one this constraint targets.
            bdott, bdotr = Bplane.cart_to_bplane(cartesian_state, self.gm)
            actual = bdott if self.state_component == "bdott" else bdotr

        elif self.is_close_approach:
            # Position vector dotted with velocity vector: zero at closest approach.
            actual = (self.state.x * self.state.vx
                      + self.state.y * self.state.vy
                      + self.state.z * self.state.vz)

        else:
            actual = getattr(self.state, self.state_component)

        self.physical_value = actual - self.target

        return self.physical_value

    def evaluate_scaled(self, trajectory):
        """
        Evaluate the residual scaled for IPOPT.

        Parameters
        ----------
        trajectory : Trajectory
            The propagated trajectory to read the state from.

        Returns
        -------
        scaled_value : float
            The residual divided by ``sf``.
        """
        unscaled = self.evaluate_unscaled(trajectory)
        self.scaled_value = self.scale(unscaled)

        return self.scaled_value

    # ------------------------------------------------------------------
    # Bounds and scaling
    # ------------------------------------------------------------------

    def get_bounds(self):
        """
        Return the IPOPT bounds implied by this constraint's type.

        Returns
        -------
        (lower, upper) : tuple[float, float]
            ``(0, 0)`` for equality, ``(0, 1e20)`` for greater or equal, and
            ``(-1e20, 0)`` for less or equal.

        Raises
        ------
        ValueError
            If ``constraint_type`` is not one of the three recognized strings.
        """
        if self.constraint_type == "equal":
            return (0, 0)
        elif self.constraint_type == "greater or equal":
            return (0, 1e20)
        elif self.constraint_type == "less or equal":
            return (-1e20, 0)
        else:
            raise ValueError(f"Unknown constraint type: {self.constraint_type}")

    def scale(self, value):
        """
        Convert a physical residual to the scaled units IPOPT works in.
        """
        return value / self.sf

    def unscale(self, value):
        """
        Convert a scaled residual back to physical units.
        """
        return value * self.sf
