# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import copy
import numpy as np
from scarabaeus import (
    Units,
    EpochArray,
    ArrayWUnits,
)
from scarabaeus.guidance.DecisionVariable import DecisionVariable

# ------------------#
#  Generate Units  #
# ------------------#
deg = Units.get_units("deg")

# -----------------------#
#    Class Definition   #
# -----------------------#


class DecisionVector:
    """ Utilities to convert the decision variables into IPOPT format.

    Owns the full list of ``DecisionVariable`` objects and provides the two
    directions IPOPT needs: flatten the variables into arrays going in, and
    turn a solution vector back into maneuvers and a trajectory coming out.

    Parameters
    ----------
    optimization_variables : list of dict
        Configuration. Each entry names a maneuver index, the variables
        to optimize on it, and optionally bounds and scale factors.
    maneuvers : list of FiniteBurn
        The mission's maneuvers, indexed by the ``"maneuver"`` key above.

    Attributes
    ----------
    decision_variables : list of DecisionVariable
        Every variable, in decision vector order.
    new_trajectory : Trajectory or None
        Trajectory rebuilt by the last ``apply_and_propagate`` call.
    new_maneuvers : list of FiniteBurn or None
        Full maneuver list rebuilt by the last ``apply_and_propagate`` call.

    Notes
    -----
    The order of ``self.decision_variables`` is the column order of the
    Jacobian and the element order of ``x``. Once built it must not be
    reshuffled.

    See Also
    --------
    scarabaeus.guidance.DecisionVariable.DecisionVariable : A single decision variable.
    """

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def x(self) -> np.ndarray:
        """The current scaled decision vector.

        Setting it re-evaluates immediately. Only usable after
        ``apply_and_propagate`` has run once, since the internal
        ``_apply_and_propagate`` needs the arguments that
        ``apply_and_propagate`` stored."""
        return self._x

    @x.setter
    def x(self, value):
        self._x = value
        self._apply_and_propagate()

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(self, optimization_variables, maneuvers):
        self.decision_variables = self.build_decision_variables(optimization_variables, maneuvers)

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def build_decision_variables(self, optimization_variables, maneuvers):
        """
        Build the list of DecisionVariable objects from the configuration.

        Parameters
        ----------
        optimization_variables : list of dict
            Each entry needs ``"maneuver"`` (an index into ``maneuvers``) and
            ``"vars"`` (a list of variable names). Optionally ``"bounds"``, a
            dict keyed by variable name, and ``"sf"``, either a scalar
            applied to every variable or a dict keyed by variable name.
        maneuvers : list of FiniteBurn

        Returns
        -------
        list of DecisionVariable

        Notes
        -----
        The resulting order is maneuver-major: all variables for the first
        configured maneuver, then all for the second, and so on. That order
        becomes the Jacobian column order.

        Every maneuver's ``allowed_decision_var`` flags are reset to ``"OFF"``
        before this problem sets the ones it uses, because the property's
        setter merges rather than replaces. Without the reset, a maneuver
        reused from an earlier problem would still carry that problem's
        flags "ON", and ``JacobianBuilder.maneuver_column_map`` reads those flags to
        allocate columns, so a second problem built from the same maneuver
        list would claim more columns than its own decision vector holds.
        """
        decision_variables = []

        # Reset every maneuver's flags to "OFF" first (see Notes). Keys are read
        # off the maneuver itself, so the reset stays correct if Maneuver's
        # variable set changes.
        for maneuver in maneuvers:
            maneuver.allowed_decision_var = {
                key: "OFF" for key in maneuver.allowed_decision_var}

        for dv_config in optimization_variables:
            maneuver = maneuvers[dv_config["maneuver"]]
            maneuver_idx = dv_config["maneuver"]
            sf_input = dv_config.get("sf", None)

            # Next maneuver in the full list, not the next optimized one.
            next_maneuver_idx = dv_config["maneuver"] + 1
            next_maneuver = maneuvers[next_maneuver_idx] if next_maneuver_idx < len(maneuvers) else None

            for variable_name in dv_config["vars"]:
                # User-supplied bounds, or None to defer to the defaults in bounds().
                if "bounds" in dv_config and variable_name in dv_config["bounds"]:
                    lb, ub = dv_config["bounds"][variable_name]
                else:
                    lb, ub = None, None

                # A scalar sf applies to every variable; a dict is per-variable.
                if isinstance(sf_input, dict):
                    sf = sf_input.get(variable_name, None)
                else:
                    sf = sf_input

                dv = DecisionVariable(
                    maneuver=maneuver,
                    variable_name=variable_name,
                    physical_value=getattr(maneuver, variable_name),
                    lb=lb,
                    ub=ub,
                    sf=sf,
                    maneuver_idx=maneuver_idx,
                    next_maneuver=next_maneuver,
                    min_burn_s=dv_config.get("min_burn_duration_s"),
                    min_coast_s=dv_config.get("min_coast_s"),
                )

                decision_variables.append(dv)

        return decision_variables

    def wrap_with_units(self, variable_name: str, value):
        """
        Wrap a bare number back into the typed object the maneuver expects.

        The solver works in plain floats, but the maneuver attributes hold
        typed objects, so a solution value has to be re-wrapped before it can
        be assigned back.

        Parameters
        ----------
        variable_name : str
            Which variable, which determines the type and unit.
        value : float
            Physical value.

        Returns
        -------
        EpochArray or ArrayWUnits

        Raises
        ------
        ValueError
            If the name is not a recognized variable.

        Notes
        -----
        The ``ux``/``uy``/``uz`` branch is defensive: the current pipeline
        does not send these through the solver, but the branch is kept in
        case they are enabled later.
        """
        # Times are TDB EpochArrays, unit vector components are dimensionless,
        # angles carry degrees.
        if variable_name in ["start_time", "end_time"]:
            return EpochArray(value, "TDB")
        elif variable_name in ["ux", "uy", "uz"]:
            units = None
        elif variable_name in ["ra", "dec"]:
            units = deg
        else:
            raise ValueError(f"unknown parameter name {variable_name}")
        return ArrayWUnits(value, units)

    # ------------------------------------------------------------------
    # IPOPT arrays
    # ------------------------------------------------------------------

    def get_initial_guess(self):
        """
        Return the initial guess x0 handed to IPOPT.

        The scaled value each variable computed at construction, assembled in
        decision vector order.

        Returns
        -------
        np.ndarray
        """
        x0 = np.zeros(len(self.decision_variables))

        for idx, dv in enumerate(self.decision_variables):
            x0[idx] = dv._scaled_value

        return x0

    def get_bounds(self):
        """
        Return the scaled bounds handed to IPOPT.

        Normally -1 and +1 for every entry.

        Returns
        -------
        (np.ndarray, np.ndarray)
        """
        lb = np.zeros(len(self.decision_variables))
        ub = np.zeros(len(self.decision_variables))

        for idx, dv in enumerate(self.decision_variables):
            lb[idx] = dv.scaled_lb
            ub[idx] = dv.scaled_ub

        return lb, ub

    def get_n_vars(self):
        """
        Return the number of decision variables.
        """
        return len(self.decision_variables)

    # ------------------------------------------------------------------
    # Applying a solution
    # ------------------------------------------------------------------

    def unpack_solution(self, x):
        """
        Turn a scaled decision vector into fresh maneuver objects with the
        solution values written onto them.

        Parameters
        ----------
        x : np.ndarray
            Scaled decision vector, in decision vector order.

        Returns
        -------
        list of FiniteBurn
            One new maneuver per distinct maneuver referenced, in first-seen
            order.

        Notes
        -----
        Several variables usually share one maneuver, so the maneuvers are
        deep-copied once each and cached by object identity. Without that,
        each variable would copy the maneuver again and only the last write
        would survive.

        The originals are never mutated, so the baseline stays intact for
        the next iteration.
        """
        new_maneuvers = []

        # Original maneuver id() -> its deep-copied replacement.
        maneuver_copies = {}

        for dv, scaled_value in zip(self.decision_variables, x):
            # Also writes dv._physical_value.
            physical_value = dv.unscale(scaled_value)

            original_maneuver = dv.maneuver

            # Reuse an existing copy or make, cache and record a new one.
            if id(original_maneuver) in maneuver_copies:
                new_maneuver = maneuver_copies[id(original_maneuver)]
            else:
                new_maneuver = copy.deepcopy(original_maneuver)
                maneuver_copies[id(original_maneuver)] = new_maneuver
                new_maneuvers.append(new_maneuver)

            typed_value = self.wrap_with_units(dv.variable_name, physical_value)
            setattr(new_maneuver, dv.variable_name, typed_value)

        return new_maneuvers

    def update_decision_variables(self, new_maneuvers, optimized_maneuver_idxs, maneuvers):
        """
        Splice the new maneuvers into the full list and re-point the
        variables at them.

        Parameters
        ----------
        new_maneuvers : list of FiniteBurn
            Output of ``unpack_solution``, in first-seen order.
        optimized_maneuver_idxs : list of int
            Positions in ``maneuvers`` that were optimized. Must be in the
            same order as ``new_maneuvers``.
        maneuvers : list of FiniteBurn
            The full maneuver list.

        Returns
        -------
        list of FiniteBurn
            Full-length list, optimized entries replaced.

        Notes
        -----
        ``unpack_solution`` only produces maneuvers for the ones being
        optimized. This puts them back into a full-length list, keeping the
        untouched maneuvers as they were, then updates every decision
        variable to point at its new object so the next evaluation reads
        current values.

        The re-point goes through the ``maneuver`` setter, which leaves the
        cached bounds alone on purpose.
        """
        updated_maneuvers = []

        # Counter into new_maneuvers, advanced only at optimized positions.
        new_maneuver_idx = 0

        for idx, maneuver in enumerate(maneuvers):
            if idx in optimized_maneuver_idxs:
                updated_maneuvers.append(new_maneuvers[new_maneuver_idx])
                new_maneuver_idx += 1
            else:
                updated_maneuvers.append(maneuver)

        # Re-point through the setter, which leaves cached bounds alone.
        for dv in self.decision_variables:
            new_maneuver = updated_maneuvers[dv.maneuver_idx]
            dv.maneuver = new_maneuver

        return updated_maneuvers

    @staticmethod
    def modified_trajectory(mission, maneuver_idxs, new_maneuvers, Orbiter):
        """
        Swap maneuvers into a mission and re-propagate from the earliest change.

        Parameters
        ----------
        mission : MissionSequence
            Mission to modify. Modified in place and also returned.
        maneuver_idxs : sequence of int
            Sequence indices of the maneuvers being replaced. Propagation
            restarts from the earliest change: the lowest index, or the coast
            before it when that burn's start moved (the coast must then end at
            the new start).
        new_maneuvers : list of Maneuver
            Replacement maneuvers, ordered to match ``maneuver_idxs``.
        Orbiter : Spacecraft
            Spacecraft whose mass profiles are truncated by the maneuver swap.

        Returns
        -------
        MissionSequence
            The same object passed in, propagated.

        Notes
        -----
        ``mission`` is modified in place and also returned. Callers may hold on
        to the returned reference for chaining, but should be aware the input
        object is mutated regardless.
        """
        # Re-propagate from the earliest change, as modify_maneuver reports it.
        start_from = mission.modify_maneuver(maneuver_idxs, new_maneuvers, Orbiter)
        mission.propagate(verbose=False, start_from=start_from)

        return mission

    def apply_and_propagate(self, x, optimized_maneuver_idxs, baseline_trajectory,
                          mission_maneuver_idxs, Orbiter, maneuvers):
        """
        Apply a decision vector and rebuild the trajectory.

        Called by the IPOPT interface on every new x. Stores the inputs, then
        runs the evaluation. Afterwards ``new_trajectory`` and
        ``new_maneuvers`` hold the result.

        Parameters
        ----------
        x : np.ndarray
            Scaled decision vector.
        optimized_maneuver_idxs : list of int
            Positions in ``maneuvers`` being optimized.
        baseline_trajectory : Trajectory
            Baseline trajectory the solution is applied relative to, not the
            previous iterate.
        mission_maneuver_idxs : list of int
            Positions of the maneuvers within the mission sequence.
        Orbiter : Spacecraft
            Spacecraft model, needed for the re-propagation.
        maneuvers : list of FiniteBurn
            Full maneuver list.
        """
        self._optimized_maneuver_idxs = optimized_maneuver_idxs
        self._baseline_trajectory = baseline_trajectory
        self._mission_maneuver_idxs = mission_maneuver_idxs
        self._Orbiter = Orbiter

        # Clear results so a caller reading after a failed evaluation gets None.
        self.new_trajectory = None
        self.new_maneuvers = None

        # Assign directly rather than through the x property, which would trigger a second _apply_and_propagate.
        self._x = x

        self._maneuvers = maneuvers

        self._apply_and_propagate()

    def _apply_and_propagate(self):
        """
        Run the three-step apply: unpack, splice, re-propagate.
        """
        # Step 1: unpack the scaled decision vector into fresh maneuvers.
        unpacked_maneuvers = self.unpack_solution(self._x)

        # Step 2: splice into the full list and re-point DVs at the new maneuvers.
        self.new_maneuvers = self.update_decision_variables(unpacked_maneuvers, self._optimized_maneuver_idxs, self._maneuvers)

        # Step 3: re-propagate the baseline with the new maneuvers.
        self.new_trajectory = self.modified_trajectory(self._baseline_trajectory, self._mission_maneuver_idxs, self.new_maneuvers, self._Orbiter)
