# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np

# -----------------------#
#    Class Definition   #
# -----------------------#


class ObjectiveFunction:
    """ Minimize total burn duration across the maneuver list.

    Owns the scaling and the evaluation surface IPOPT sees. The cost is the
    plain sum of end minus start over every maneuver, so the gradient is
    constant: +1 for an ``end_time`` variable, -1 for a ``start_time``
    variable, 0 for everything else. Pointing direction does not enter the
    objective at all, which is why ``ra`` and ``dec`` get zeros.

    Parameters
    ----------
    maneuvers : list
        Maneuver objects. Held by reference and re-pointed by the caller
        each iteration.
    min_objective_improvement : float, optional
        Smallest physical improvement worth resolving. Only used if ``sf``
        is not given directly. Defaults to ``None``.
    tol : float, optional
        Optimizer tolerance the above should correspond to. Only used if
        ``sf`` is not given directly. Defaults to ``None``.
    sf : float, optional
        Objective scale factor. Overrides the derivation from
        ``min_objective_improvement`` and ``tol``. Defaults to ``None``.

    Attributes
    ----------
    objective_name : str
        Label for the objective. Not used in the solve, only for reporting.
    maneuvers : list
        The maneuver list the objective is evaluated over.
    min_objective_improvement : float or None
        The smallest change in the physical objective worth resolving. Paired
        with ``tol`` to derive a scale factor.
    tol : float or None
        The optimizer tolerance that ``min_objective_improvement`` should map
        to.
    default_sf : float
        Total burn duration of the initial guess. The scale factor used when
        neither ``sf`` nor both of ``min_objective_improvement`` and ``tol``
        are given.
    sf : float
        Objective scale factor. The physical cost is divided by this.
    physical_value : float or None
        Physical objective at the last ``evaluate_scaled`` call. ``None`` until
        then.
    scaled_value : float or None
        Scaled objective at the last ``evaluate_scaled`` call. ``None`` until
        then.

    Notes
    -----
    ``maneuvers`` is a live reference, not a copy. The IPOPT interface
    re-points it at the rebuilt maneuver list on every iteration, so
    ``evaluate_unscaled`` always reads the current trajectory. The scale
    factor does not follow, by design: it is fixed at construction from the
    initial guess so the objective landscape does not shift under IPOPT.

    The constructor sets ``self.maneuvers`` and ``self.default_sf`` before
    the scale factor, since ``get_sf`` reads ``default_sf`` and
    ``evaluate_unscaled`` reads ``maneuvers``. It assumes the initial guess
    is close to optimal, so the starting total-duration value is order one
    and stays that way.

    See Also
    --------
    scarabaeus.guidance.TrajectoryOptProblem.TrajectoryOptProblem : Builds this objective and re-points ``maneuvers`` each iteration.
    """

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(self, maneuvers, min_objective_improvement=None, tol=None, sf=None):
        self.objective_name = "min_burn_duration"
        # Both must be set before get_sf, which reads them.
        self.maneuvers = maneuvers
        # The initial total burn duration is the default scale factor.
        self.default_sf = self.evaluate_unscaled()

        self.min_objective_improvement = min_objective_improvement
        self.tol = tol

        # An explicit sf wins; otherwise derive via get_sf, which falls back
        # to default_sf.
        self.sf = sf if sf is not None else self.get_sf()

        # Cache slots for the last evaluation, filled by evaluate_scaled.
        self.physical_value = None
        self.scaled_value = None

    # ------------------------------------------------------------------
    # Scaling
    # ------------------------------------------------------------------

    def get_sf(self):
        """
        Derive the objective scale factor.

        The intent of ``min_objective_improvement`` over ``tol``: if a
        physical improvement of ``min_objective_improvement`` is the smallest
        one worth noticing, and IPOPT resolves down to ``tol`` in scaled
        units, then dividing by their ratio puts that improvement right at
        the optimizer's resolution. Anything finer is below the noise floor
        and the solve will not chase it.

        Falls back to ``default_sf`` when either input is missing.

        Returns
        -------
        float
            The scale factor.
        """
        if self.min_objective_improvement is not None and self.tol is not None:
            return self.min_objective_improvement / self.tol

        return self.default_sf

    def scale(self, value):
        """
        Convert a physical objective value to scaled units.

        Parameters
        ----------
        value : float
            Physical objective.

        Returns
        -------
        float
            Scaled objective.
        """
        return value / self.sf

    def unscale(self, scaled_value):
        """
        Convert a scaled objective value back to physical units.

        Parameters
        ----------
        scaled_value : float
            Scaled objective.

        Returns
        -------
        float
            Physical objective.
        """
        return scaled_value * self.sf

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_unscaled(self):
        """
        Total burn duration across the maneuver list, in seconds.

        Returns
        -------
        float

        Notes
        -----
        ``start_time`` and ``end_time`` may be either ``EpochArray`` (with
        nested ``.times.values``) or bare ``ArrayWUnits`` (with flat
        ``.values``). Both shapes are handled.
        """
        total = 0
        for maneuver in self.maneuvers:
            # Unwrap start and end times as ET floats from either shape.
            start_time_et = float(np.asarray(maneuver.start_time.times.values).reshape(-1)[0]) if hasattr(maneuver.start_time, "times") else float(maneuver.start_time.values)
            end_time_et = float(np.asarray(maneuver.end_time.times.values).reshape(-1)[0]) if hasattr(maneuver.end_time, "times") else float(maneuver.end_time.values)
            total += end_time_et - start_time_et
        return total

    def evaluate_scaled(self):
        """
        Evaluate the objective in scaled units, caching both forms.

        This is what the IPOPT objective callback returns. The physical value
        is kept alongside so a caller can report the physical cost without a
        second evaluation.

        Returns
        -------
        float
            Scaled objective.
        """
        self.physical_value = self.evaluate_unscaled()
        self.scaled_value = self.scale(self.physical_value)

        return self.scaled_value

    def evaluate_gradient_unscaled(self, decision_variables):
        """
        Gradient of total burn duration with respect to the physical decision
        variables.

        Constant, because the objective is a sum of differences. Moving an
        ``end_time`` later adds one second of burn, moving a ``start_time``
        later removes one, and pointing angles change nothing.

        Parameters
        ----------
        decision_variables : list
            Decision variable objects, in decision vector order.

        Returns
        -------
        np.ndarray
            Length ``len(decision_variables)``, entries in {-1, 0, +1}.
        """
        n_vars = len(decision_variables)
        gradient = np.zeros(n_vars)

        for i, dv in enumerate(decision_variables):
            variable_name = dv.variable_name

            # A later start means a shorter burn; a later end means a longer
            # one; ra and dec do not appear in the objective.
            if variable_name == "start_time":
                gradient[i] = -1
            elif variable_name == "end_time":
                gradient[i] = +1
            else:
                gradient[i] = 0

        return gradient

    def evaluate_gradient_scaled(self, decision_variables):
        """
        Gradient of the scaled objective with respect to the scaled decision
        vector.

        This is where the two scalings meet. ``evaluate_gradient_unscaled``
        returns d(objective)/d(physical variable). Multiplying by ``dv.sf``
        converts the denominator to the scaled variable, and dividing by
        ``self.sf`` converts the numerator to the scaled objective.

        Parameters
        ----------
        decision_variables : list
            Decision variable objects, in the same order as the decision
            vector IPOPT holds. Order matters: entry i of the returned
            gradient is paired with ``decision_variables[i]``.

        Returns
        -------
        np.ndarray
            Length ``len(decision_variables)``.
        """
        unscaled_gradient = self.evaluate_gradient_unscaled(decision_variables)

        scaled_gradient = np.zeros(len(decision_variables))

        # Numerator by dv.sf, denominator by self.sf.
        for i, dv in enumerate(decision_variables):
            scaled_gradient[i] = unscaled_gradient[i] * dv.sf / self.sf

        return scaled_gradient
