# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np
from scarabaeus import Units
from scarabaeus.guidance.StateOptObject import StateOptObject
from scarabaeus.guidance.Constraint import Constraint

# ------------------#
#  Generate Units  #
# ------------------#
sec = Units.get_units(["sec"])

# -----------------------#
#    Class Definition   #
# -----------------------#


class ConstraintVector:
    """ The full set of constraints, built from a user configuration.

    Parameters
    ----------
    constraint_config : list[dict]
        One entry per epoch. See :meth:`build_constraints` for the keys.
    maneuvers : list[Maneuver]
        The maneuvers in the mission, used to work out which ones each
        constraint depends on.
    trajectory : Trajectory
        The propagated trajectory the state objects read from.

    Notes
    -----
    Constraints are stored flat, one per targeted component, each carrying a
    ``row_idx`` giving its row in the vector IPOPT receives. State objects are
    cached per epoch and shared, so two constraints at the same epoch trigger
    only one interpolation.

    See Also
    --------
    scarabaeus.guidance.Constraint.Constraint : A single constraint row.
    """

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(self, constraint_config, maneuvers, trajectory):
        self.constraints, self.states_by_epoch = self.build_constraints(
            constraint_config, maneuvers, trajectory)

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def build_constraints(self, constraint_config, maneuvers, trajectory):
        """
        Expand a configuration dictionary into constraint objects.

        Each config entry describes one epoch and the components targeted
        there. Recognized keys:

        ====================  ==========================================
        ``epoch``             Required. An ``EpochArray``, carrying its own
                              time system; a bare number or string raises.
        ``targets``           Required. ``{state_component: target_value}``,
                              each value with units, e.g.
                              ``{"x": ArrayWUnits(1.5e8, km)}``.
        ``epoch_tol``         Exact-match tolerance for the state lookup, a
                              time with units, e.g. ``ArrayWUnits(1e-6, sec)``.
        ``acceptable_error``  With units, as one value or a per-component
                              dictionary, e.g. ``{"x": ArrayWUnits(10, m),
                              "vx": ArrayWUnits(1, mm / sec)}``. One value
                              applies to every component, so it must suit
                              them all (position and velocity need a dict).
        ``tolerance``         Scalar, or per-component dictionary.
        ``type``              Scalar, or per-component dictionary.
        ``sf``                Scalar, or per-component dictionary.
        ``gm``                Gravitational parameter with units, e.g.
                              ``constants.VENUS.GM``. Required if
                              ``targets`` includes ``"bdott"`` or ``"bdotr"``.
                              Not needed for ``"rdotv"``.
        ====================  ==========================================

        The four optional value keys each accept either a single value applied
        to every component at that epoch, or a dictionary keyed by component
        name for per-component control.

        ``epoch_tol`` decides between two ways of answering. If the requested
        epoch falls within ``epoch_tol`` of a stored sample, that sample is
        returned as-is. Otherwise the state is interpolated.

        Parameters
        ----------
        constraint_config : list[dict]
            The user's configuration, one entry per epoch.
        maneuvers : list[Maneuver]
            Maneuvers in the mission, in time order.
        trajectory : Trajectory
            The propagated trajectory the state objects read from.

        Returns
        -------
        constraints : list[Constraint]
            Flat list, one per targeted component, indexed in build order.
        states_by_epoch : dict[float, StateOptObject]
            State objects keyed by epoch, one per distinct epoch in the config.

        Raises
        ------
        ValueError
            If an epoch targets a B-plane component but its config entry
            gives no ``gm``, or a targeted component, constraint type or
            value is not one :class:`Constraint` accepts.

        Notes
        -----
        A setting the config leaves out, for a whole epoch or for one
        component, is filled from :class:`Constraint`'s defaults:
        ``default_acceptable_error`` (by component), ``default_tolerance`` and
        ``default_constraint_type``. Set a value for a run in the config
        itself, e.g. ``"acceptable_error": {"x": ArrayWUnits(1, m)}``.
        """
        constraints = []

        # One state object per distinct epoch.
        states_by_epoch = {}

        row_idx = 0

        for entry_idx, epoch_entry in enumerate(constraint_config):
            # Resolved to ET, which the state lookup and the grouping by epoch use.
            epoch = self._epoch_to_et(epoch_entry["epoch"],
                                      f"constraint_config entry {entry_idx} epoch")
            targets = epoch_entry["targets"]
            # A time with units, handed to the state lookup in seconds.
            epoch_tol = epoch_entry.get("epoch_tol", None)
            if epoch_tol is not None:
                epoch_tol = self._duration_to_secs(
                    epoch_tol, f"constraint_config entry {entry_idx} epoch_tol")
            # Each optional setting is a single value for every component, or a
            # per-component dict; a missing one is left for Constraint to default.
            acceptable_error_input = self._per_component(epoch_entry.get("acceptable_error"), targets)
            tolerance_input        = self._per_component(epoch_entry.get("tolerance"),        targets)
            constraint_type_input  = self._per_component(epoch_entry.get("type"),             targets)
            sf_input               = self._per_component(epoch_entry.get("sf"),               targets)
            gm = epoch_entry.get("gm", None)

            # A per-component dict naming a component this epoch does not
            # target is almost always a typo, such as "vX" for "vx", which
            # would otherwise leave the real component on its default.
            for setting in ("acceptable_error", "tolerance", "type", "sf"):
                if isinstance(epoch_entry.get(setting), dict):
                    unknown = sorted(set(epoch_entry[setting]) - set(targets))
                    if unknown:
                        raise ValueError(
                            f"constraint_config entry {entry_idx} {setting!r} names "
                            f"{unknown}, which this epoch does not target. Its "
                            f"targets are {list(targets)}.")

            # Require gm whenever this epoch targets a B-plane component.
            # No Constraint exists yet here, so read the class attribute directly.
            if gm is None and any(component in Constraint.bplane_components for component in targets):
                raise ValueError(
                    f"Epoch {epoch} targets a B-plane component "
                    f"({sorted(c for c in targets if c in Constraint.bplane_components)}) "
                    f"but no 'gm' was given in the constraint config entry.")

            if epoch not in states_by_epoch:
                states_by_epoch[epoch] = StateOptObject(
                    trajectory=trajectory, epoch=epoch, tol=epoch_tol)

            state = states_by_epoch[epoch]

            for state_component, target_value in targets.items():
                # Whatever the config gives for this component, else None, which
                # Constraint fills from its defaults.
                constraint_obj = Constraint(
                    state=state,
                    state_component=state_component,
                    target=target_value,
                    acceptable_error=acceptable_error_input.get(state_component),
                    tolerance=tolerance_input.get(state_component),
                    constraint_type=constraint_type_input.get(state_component),
                    sf=sf_input.get(state_component),
                    gm=gm,
                )

                constraint_obj.row_idx = row_idx
                constraint_obj.dependent_maneuvers = self.find_dependent_maneuvers(
                    epoch, maneuvers)

                constraints.append(constraint_obj)
                row_idx += 1

        return constraints, states_by_epoch

    def find_dependent_maneuvers(self, epoch, maneuvers):
        """
        Return the maneuvers that can influence a constraint at ``epoch``.

        A maneuver influences a constraint only if it starts at or before the
        constraint's epoch. Later maneuvers cannot change a state that has
        already been reached, so their Jacobian columns are zero for that row.

        Parameters
        ----------
        epoch : float
            Constraint epoch, ET seconds past J2000.
        maneuvers : list[Maneuver]
            Maneuvers in the mission.

        Returns
        -------
        dependent : list[Maneuver]
            Those starting at or before ``epoch``, in the order given.

        Notes
        -----
        ``start_time`` is an ``EpochArray`` on parsed maneuvers and a bare
        ``ArrayWUnits`` on some hand-built ones. Both shapes are handled.
        """
        dependent = []

        for maneuver in maneuvers:
            if hasattr(maneuver.start_time, "times"):
                start_time_et = float(np.asarray(maneuver.start_time.times.values).reshape(-1)[0])
            else:
                start_time_et = float(maneuver.start_time.values)

            if start_time_et <= epoch:
                dependent.append(maneuver)

        return dependent

    @staticmethod
    def _per_component(value, targets):
        """
        Express one optional config setting as a per-component dict.

        Parameters
        ----------
        value : object | dict | None
            ``None`` (not given), one value for every component, or a dict
            keyed by component name.
        targets : dict
            The epoch's targets; their keys are the components.

        Returns
        -------
        dict
            ``{component: value}``. Empty when ``value`` is ``None``, so
            ``.get(component)`` returns ``None`` and :class:`Constraint` uses
            its default.
        """
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        return {component: value for component in targets}

    @staticmethod
    def _epoch_to_et(epoch, name):
        """
        Convert a config epoch, which must be an ``EpochArray``, to SPICE ET.

        Parameters
        ----------
        epoch : EpochArray
            The epoch, carrying its own time system, such as
            ``EpochArray("2030 MAR 30 00:00:00", sys="TDB")``.
        name : str
            Which setting this is, used in the error message.

        Returns
        -------
        float
            Epoch in SPICE ET, seconds past J2000, TDB.

        Raises
        ------
        ValueError
            If ``epoch`` is not an ``EpochArray``.

        Notes
        -----
        A bare number or a bare string is refused rather than guessed at. A
        number could be an ET or a Julian Date, and a string carries no time
        system, so SPICE would read it as UTC while ``EpochArray`` reads the
        same string as TDB, about a minute apart.
        """
        if not hasattr(epoch, "times"):
            raise ValueError(
                f"{name} must be an EpochArray, which carries its own time system - "
                f"got {epoch!r}. Write it as e.g. EpochArray(\"2030 MAR 30 00:00:00\", "
                f"sys=\"TDB\"), EpochArray(\"2026-06-22T00:00:00\", sys=\"UTC\") or "
                f"EpochArray(et_seconds, sys=\"TDB\"). A bare number could be an ET "
                f"or a Julian Date, and a bare string has no time system."
            )
        # A CAL-rep EpochArray's raw .times is the calendar string it was built
        # from, so it is normalized to NUM rep before reading the ET.
        return float(np.atleast_1d(epoch.to(rep="NUM").times).flat[0])

    @staticmethod
    def _duration_to_secs(duration, name):
        """
        Convert a config duration that carries its units to seconds.

        Parameters
        ----------
        duration : ArrayWUnits
            A time with units, such as ``ArrayWUnits(1e-6, sec)``.
        name : str
            Which setting this is, used in the error message.

        Returns
        -------
        float
            Duration in seconds.

        Raises
        ------
        ValueError
            If ``duration`` is a bare number, its units are not a time, or it
            is negative.
        """
        if not hasattr(duration, "convert_to"):
            raise ValueError(
                f"{name} needs units - got the bare number {duration!r}. Write it "
                f"as e.g. ArrayWUnits({duration!r}, sec).")
        try:
            seconds = float(np.ravel(duration.convert_to(sec).values)[0])
        except ValueError:
            raise ValueError(
                f"{name} must be a time, e.g. ArrayWUnits(1, sec) - got {duration!r}.") from None
        if seconds < 0:
            raise ValueError(f"{name} must not be negative - got {seconds:g} s.")
        return seconds

    # ------------------------------------------------------------------
    # IPOPT arrays
    # ------------------------------------------------------------------

    def get_n_constraints(self):
        """
        Return the number of constraint rows.
        """
        return len(self.constraints)

    def get_bounds(self):
        """
        Return the lower and upper bound arrays IPOPT expects.

        Returns
        -------
        cl, cu : numpy.ndarray
            Lower and upper bounds, ordered by each constraint's ``row_idx``.
        """
        n_constraints = len(self.constraints)
        cl = np.zeros(n_constraints)
        cu = np.zeros(n_constraints)

        for constraint_obj in self.constraints:
            lower, upper = constraint_obj.get_bounds()
            cl[constraint_obj.row_idx] = lower
            cu[constraint_obj.row_idx] = upper

        return cl, cu

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_scaled(self, trajectory):
        """
        Evaluate every constraint, scaled, in row order.

        Parameters
        ----------
        trajectory : Trajectory
            The propagated trajectory to read states from.

        Returns
        -------
        constraint_values : numpy.ndarray
            Scaled residuals, one per constraint row.
        """
        constraint_values = np.zeros(len(self.constraints))

        for constraint_obj in self.constraints:
            constraint_values[constraint_obj.row_idx] = constraint_obj.evaluate_scaled(trajectory)

        return constraint_values

    def evaluate_unscaled(self, trajectory):
        """
        Evaluate every constraint in physical units, in row order.

        Parameters
        ----------
        trajectory : Trajectory
            The propagated trajectory to read states from.

        Returns
        -------
        constraint_values : numpy.ndarray
            Physical residuals, one per constraint row.
        """
        constraint_values = np.zeros(len(self.constraints))

        for constraint_obj in self.constraints:
            constraint_values[constraint_obj.row_idx] = constraint_obj.evaluate_unscaled(trajectory)

        return constraint_values

    def unscale(self, constraint_values):
        """
        Convert an array of scaled residuals to physical units.

        Parameters
        ----------
        constraint_values : array_like
            Scaled residuals, one per constraint row, as returned by
            :meth:`evaluate_scaled`, by the problem's ``constraints`` method, or by
            IPOPT in its solve info.

        Returns
        -------
        numpy.ndarray
            The same residuals in each constraint's own physical units,
            km for position and km/s for velocity.

        Notes
        -----
        Converts numbers already in hand, without touching the trajectory.
        Use :meth:`evaluate_unscaled` instead when you want fresh residuals
        computed from a propagated trajectory.

        Applied per constraint rather than as a single multiply, so it stays
        correct when rows carry different scale factors.
        """
        constraint_values = np.asarray(constraint_values, dtype=float)
        unscaled_values = np.zeros_like(constraint_values)

        # Each row through its own constraint's unscale, so differing scale factors stay correct.
        for constraint_obj in self.constraints:
            unscaled_values[constraint_obj.row_idx] = constraint_obj.unscale(constraint_values[constraint_obj.row_idx])

        return unscaled_values
