# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scarabaeus import Plotting
from scarabaeus.utils.Verbosity import Verbosity
from scarabaeus.guidance.JacobianBuilder import JacobianBuilder
from scarabaeus.guidance.ObjectiveFunction import ObjectiveFunction
from scarabaeus.guidance.StateOptObject import StateOptObject

# -----------------------#
#    Class Definition   #
# -----------------------#


class TrajectoryOptProblem:
    """ The problem object handed to cyipopt.

    Holds every piece of the finite-burn problem the callbacks need, keeps a
    cached evaluation of the current decision vector, and exposes the callback
    surface IPOPT expects.

    Parameters
    ----------
    decision_vector : DecisionVector
        Applies a scaled x to the baseline trajectory and hands back a
        rebuilt trajectory and maneuver list. Owns all scaling.
    trajectory : Trajectory
        Baseline trajectory. Doubles as the initial guess and as the
        reference every perturbation is applied on top of.
    mission_maneuver_idxs : list[int]
        Positions of the optimized maneuvers within the mission sequence.
    Orbiter : Spacecraft
        Spacecraft model, needed for mass profiles and thrust during the
        rebuild and for the partials.
    constraint_vector : ConstraintVector
        Evaluates the full constraint residual, scaled or unscaled.
    maneuvers : list[FiniteBurn]
        Baseline maneuver objects, in sequence order.
    constraints : list[Constraint]
        The individual constraints, in the row order IPOPT will see.
    decision_variables : list[DecisionVariable]
        The individual decision variables, in the column order IPOPT will
        see.
    states : list[StateOptObject]
        The states the constraints are evaluated at. Re-interpolated onto
        the new trajectory on every rebuild.
    optimized_maneuver_idxs : list[int]
        Index map from decision variables back into ``maneuvers``.
    finite_burn_names : list[str]
        Human-readable maneuver labels, used only for printing.

    Notes
    -----
    This class is the hub of the finite-burn optimization: every other
    optimization class either feeds into it or reads from it. In pipeline
    order:

    * :class:`~scarabaeus.guidance.DecisionVariable.DecisionVariable`: one
      optimizable quantity on one burn (for example its ``ra`` or
      ``end_time``), with its bounds and scaling.
    * :class:`~scarabaeus.guidance.DecisionVector.DecisionVector`: builds
      every decision variable from the user's config, gives IPOPT ``x0`` and
      the variable bounds, and turns each new ``x`` back into maneuvers and a
      re-propagated trajectory.
    * :class:`~scarabaeus.guidance.StateOptObject.StateOptObject`: the Cartesian
      state at one epoch, interpolated from the trajectory.
    * :class:`~scarabaeus.guidance.Constraint.Constraint`: one target on one
      state component at one epoch, with its residual and scaling.
    * :class:`~scarabaeus.guidance.ConstraintVector.ConstraintVector`:
      builds every constraint from the user's config and gives IPOPT the
      residuals and the constraint bounds.
    * :class:`~scarabaeus.guidance.ObjectiveFunction.ObjectiveFunction`:
      total burn duration and its gradient.
    * :class:`~scarabaeus.guidance.JacobianBuilder.JacobianBuilder`: the
      constraint partials with respect to the decision variables, from the
      propagated STMs.
    * :class:`~scarabaeus.guidance.TrajectoryOptProblem.TrajectoryOptProblem`:
      this class, the callback surface IPOPT drives.
    * :class:`~scarabaeus.guidance.SolutionMV.SolutionMV`: reads the result
      back out (best iterate, report tables, solved maneuvers).

    The PositionTargeting tutorial assembles them by hand.

    The object is stateful by design. ``self._trajectory`` and
    ``self._maneuvers`` are rebuilt on each new ``x`` and then read by all
    four callbacks, so they must be treated as the current evaluation rather
    than as fixed inputs. The two baseline members (``_baseline_trajectory``
    and ``_baseline_maneuvers``) are the fixed reference the decision vector
    is applied relative to, and are only rebased deliberately in
    ``derivative_check``.

    The constraint and decision-variable orderings are what the Jacobian
    rows and columns are keyed on. Reshuffling either after construction
    scatters the partials into the wrong slots.

    The IPOPT callback methods (``objective``, ``gradient``, ``constraints``,
    ``jacobian``, ``jacobianstructure``, ``intermediate``) keep snake_case
    naming because cyipopt looks them up by exact string.

    See Also
    --------
    scarabaeus.guidance.DecisionVector.DecisionVector : Builds the decision variables and the Jacobian column order.
    scarabaeus.guidance.ConstraintVector.ConstraintVector : Builds the constraints and the Jacobian row order.
    scarabaeus.guidance.JacobianBuilder.JacobianBuilder : Computes the constraint Jacobian each iteration.
    scarabaeus.guidance.SolutionMV.SolutionMV : Reads and reports the solution.
    """

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(
        self,
        decision_vector,
        trajectory,
        mission_maneuver_idxs,
        Orbiter,
        constraint_vector,
        maneuvers,
        constraints,
        decision_variables,
        states,
        optimized_maneuver_idxs,
        finite_burn_names,
    ):
        self._decision_vector = decision_vector
        self._baseline_trajectory = trajectory
        self._mission_maneuver_idxs = mission_maneuver_idxs
        self._Orbiter = Orbiter
        self._constraint_vector = constraint_vector
        self._baseline_maneuvers = maneuvers
        self._constraints = constraints
        self._decision_variables = decision_variables
        self._states = states
        self._optimized_maneuver_idxs = optimized_maneuver_idxs
        # Cache marker: None forces the first evaluate_x call to do real work.
        self._current_x = None
        # Working copies, overwritten on every rebuild.
        self._trajectory = trajectory
        self._maneuvers = maneuvers
        self._finite_burn_names = finite_burn_names

        # Improving iterates, one dict per record; see intermediate().
        self._solution_records = []
        # Seed at infinity so the first iterate always counts as an improvement.
        self._best_inf_pr = np.inf
        # Lowest objective among the feasible iterates recorded so far.
        self._best_feasible_obj = np.inf
        # Largest constraint violation (scaled, as constraint_violation()) that
        # counts as feasible when recording: once an iterate is this close, an
        # iterate is also recorded when it lowers the objective. None: record on
        # the violation alone. Set it to the run's IPOPT tol before solving.
        self.record_feasibility_tol = None
        # Called with each new record (a dict, see intermediate()), e.g. to write
        # it to disk as the solve goes. Errors in it are warned about, never raised.
        self.on_record = None

        self._objective = ObjectiveFunction(self._maneuvers)
        self.partials = JacobianBuilder(self._Orbiter, self._constraints, self._decision_variables, self._states)

    # ------------------------------------------------------------------
    # Evaluation cache
    # ------------------------------------------------------------------

    def evaluate_x(self, x):
        """
        Rebuild the trajectory for a decision vector, unless it is already
        the one in hand.

        Every callback calls this first. IPOPT hands the same x to objective,
        gradient, constraints and jacobian in turn, so without the cache the
        trajectory would be propagated four times for one iteration.

        Parameters
        ----------
        x : np.ndarray
            Scaled decision vector.

        Returns
        -------
        Trajectory
            The current trajectory, rebuilt or cached.

        Notes
        -----
        Side effects, which the callbacks rely on:

        - ``self._trajectory`` replaced with the rebuilt trajectory.
        - ``self._maneuvers`` replaced with the rebuilt maneuver list.
        - ``self._states`` each state re-interpolated onto the new trajectory.
        - ``self._current_x`` updated to the x just evaluated.

        Exact equality is the right cache test. IPOPT passes the identical
        array object or an exact copy between callbacks within an iteration,
        so a tolerance would risk skipping a genuinely new, nearby iterate.

        The constraint states hold cached position and velocity from the
        previous trajectory. They must be re-interpolated onto the new one,
        or the constraints evaluate against a stale trajectory and the solve
        quietly targets the wrong thing.
        """
        if self._current_x is None or not np.array_equal(x, self._current_x):
            self._decision_vector.apply_and_propagate(x, self._optimized_maneuver_idxs, self._baseline_trajectory, self._mission_maneuver_idxs, self._Orbiter, self._maneuvers)
            self._trajectory = self._decision_vector.new_trajectory
            self._maneuvers = self._decision_vector.new_maneuvers

            # Copy to guard against in-place edits to the input array.
            self._current_x = x.copy()

            for state in self._states:
                sx, sy, sz, svx, svy, svz = StateOptObject.interpolate_at_epoch(self._trajectory, state.epoch)
                state.x = sx
                state.y = sy
                state.z = sz
                state.vx = svx
                state.vy = svy
                state.vz = svz

        return self._trajectory

    # ------------------------------------------------------------------
    # IPOPT callbacks
    # ------------------------------------------------------------------

    def objective(self, x):
        """
        Scaled objective value. IPOPT callback.

        Parameters
        ----------
        x : np.ndarray
            Scaled decision vector.

        Returns
        -------
        float
            Scaled objective.
        """
        self.evaluate_x(x)

        # Re-point the objective at the freshly rebuilt maneuver list.
        self._objective.maneuvers = self._maneuvers

        return self._objective.evaluate_scaled()

    def gradient(self, x):
        """
        Gradient of the scaled objective with respect to the scaled decision
        vector. IPOPT callback.

        Parameters
        ----------
        x : np.ndarray
            Scaled decision vector.

        Returns
        -------
        np.ndarray
            Length n_dv, ordered to match ``self._decision_variables``.
        """
        self.evaluate_x(x)

        # Re-point the objective at the freshly rebuilt maneuver list.
        self._objective.maneuvers = self._maneuvers

        return self._objective.evaluate_gradient_scaled(self._decision_variables)

    def constraints(self, x):
        """
        Scaled constraint residual vector. IPOPT callback.

        Parameters
        ----------
        x : np.ndarray
            Scaled decision vector.

        Returns
        -------
        np.ndarray
            Length n_con, flat, in the order of ``self._constraints``.
        """
        self.evaluate_x(x)

        c = self._constraint_vector.evaluate_scaled(self._trajectory)

        return np.asarray(c, dtype=float).flatten()

    def jacobian(self, x):
        """
        Non-zero entries of the constraint Jacobian. IPOPT callback.

        Returns values only. The row and column positions come separately from
        ``jacobianstructure()``, and the two orderings must agree entry for
        entry or IPOPT will scatter the partials into the wrong slots. Both
        come out of the same partials builder, which is what keeps them
        consistent.

        Parameters
        ----------
        x : np.ndarray
            Scaled decision vector.

        Returns
        -------
        np.ndarray
            Flat array of non-zero partials, same length and order as the
            (row, col) pairs from ``jacobianstructure()``.
        """
        self.evaluate_x(x)

        derivatives, jacobian_values = self.partials.build_all_derivatives(self._constraints, self._constraint_vector, self._decision_variables, self._trajectory, self._maneuvers, self._finite_burn_names)

        return np.array(jacobian_values, dtype=float)

    def jacobianstructure(self):
        """
        Sparsity pattern of the constraint Jacobian. IPOPT callback.

        Called once at setup, before any ``jacobian()`` call, and the pattern
        is then fixed for the whole solve. The structure is fixed because
        which maneuvers can influence which constraints is set by the mission
        sequence, not by the current iterate.

        Returns
        -------
        (np.ndarray, np.ndarray)
            Row indices and column indices of the non-zero entries.
        """
        self.partials.build_jacobian_sparsity(self._constraints, self._maneuvers, self._constraint_vector)

        return self.partials.jac_rows, self.partials.jac_cols

    def intermediate(self, alg_mod, iter_count, obj_value, inf_pr, inf_du,
                     mu, d_norm, regularization_size, alpha_du, alpha_pr, ls_trials):
        """
        Per-iteration hook. IPOPT callback.

        Two jobs, neither of which changes the solve: report when a decision
        variable is pinned against its bound, and record every iterate that
        improves on the best so far -- a lower constraint violation, or, once
        feasible (``record_feasibility_tol``), a lower objective. Each record
        prints one line at the library verbosity ``1`` and above, the pinned
        variables a line each at ``2`` (:class:`~scarabaeus.Verbosity`).

        The signature is fixed by cyipopt. Most arguments are unused here
        but must be accepted in order.

        Parameters
        ----------
        alg_mod : int
            0 for a regular iteration, 1 for restoration phase.
        iter_count : int
            Iteration number.
        obj_value : float
            Objective at this iterate, as IPOPT has it.
        inf_pr, inf_du : float
            Primal and dual infeasibility of IPOPT's internal problem: after
            IPOPT's own gradient-based scaling, so ``inf_pr`` can be smaller
            than the real violation by that row's scaling (the iteration
            table prints the real one). Recorded for cross-reference only;
            the records are ranked by ``violation``, worked out here.
        mu : float
            Current barrier parameter.
        d_norm : float
            Norm of the primal step.
        regularization_size : float
            Hessian regularization applied this iteration.
        alpha_du, alpha_pr : float
            Dual and primal step sizes accepted by the line search.
        ls_trials : int
            Line search trials taken.

        Returns
        -------
        bool
            Always True. Returning False would abort the solve, which this
            hook never does on purpose.

        Notes
        -----
        The residuals are read in physical units directly from the
        constraint vector, so no scale factor arithmetic is involved. A
        problem that mixes position, velocity and ``rdotv`` constraints
        reports each one separately, as ``miss_m``, ``miss_ms`` and
        ``miss_rdotv``.

        Reading the residuals refreshes the constraint state objects from
        the current trajectory, the same refresh the constraint callback
        performs.

        IPOPT returns whatever point it stopped at, which is not always the
        point that best satisfied the constraints. An iterate is appended to
        ``self._solution_records`` when

        - its ``violation`` is the lowest so far ("violation"), or
        - it is feasible (``violation <= record_feasibility_tol``) and its
          ``objective`` is the lowest of the feasible iterates so far
          ("objective"): once the targets are met, a later iterate that uses
          less propellant is worth keeping too.

        The caller picks from the list afterwards (SolutionMV.best_record)
        rather than trusting the final return. ``violation`` and
        ``objective`` are worked out here, from the same x the record keeps,
        exactly as ``constraint_violation`` / ``objective`` give them --
        not IPOPT's internally scaled ``inf_pr``. Each record is a dict with
        the keys:

        - ``"x"`` : np.ndarray. The scaled decision vector at this iterate.
          Copied, not referenced, so later iterations cannot mutate it.
        - ``"iter_count"`` : int. IPOPT iteration number, for
          cross-referencing against the solver log.
        - ``"violation"`` : float. The largest scaled constraint residual
          at ``x`` (the problem's own scaling, ``sf``), what the records are
          ranked by.
        - ``"objective"`` : float. The scaled objective at ``x``.
        - ``"saved_for"`` : str. ``"violation"`` or ``"objective"``.
        - ``"inf_pr"`` : float. IPOPT's primal infeasibility (its internal
          scaling, see above), for cross-reference.
        - ``"inf_du"`` : float. Dual infeasibility, i.e. how far from optimal
          the point is. Recorded for context; a tiny violation with a large
          inf_du means the constraints are met but the objective has not
          settled.
        - ``"obj_value"`` : float. IPOPT's objective at this iterate.
        - ``"miss_m"`` : float or None. The largest position residual (x, y,
          z, bdott, bdotr), in m. ``None`` when the problem constrains none.
        - ``"miss_ms"`` : float or None. The largest velocity residual, in
          m/s. ``None`` when the problem constrains no velocity components.
        - ``"miss_rdotv"`` : float or None. The ``rdotv`` residual, in
          km^2/s (not a length, so kept out of ``miss_m``). ``None`` when
          ``rdotv`` is not constrained.
        """
        # intermediate() can fire before any callback has evaluated an x.
        if self._current_x is None:
            return True

        level = Verbosity.resolve()

        # Diagnostics only; never end a long solve because of a print.
        try:
            # Distance from +/-1 that counts as "at the bound".
            bound_proximity_tol = 0.01
            for i, dv in enumerate(self._decision_variables):
                if level < Verbosity.FULL:
                    break
                x_scaled = self._current_x[i]
                physical_value = dv.unscale(x_scaled)
                maneuver_label = self._finite_burn_names[dv.maneuver_idx]
                if x_scaled > (1.0 - bound_proximity_tol):
                    print(f"  [iteration {iter_count}] {maneuver_label}.{dv.variable_name} "
                          f"at its upper bound, physical {physical_value:.4f}, ub {dv._ub:.4f}")
                elif x_scaled < -(1.0 - bound_proximity_tol):
                    print(f"  [iteration {iter_count}] {maneuver_label}.{dv.variable_name} "
                          f"at its lower bound, physical {physical_value:.4f}, lb {dv._lb:.4f}")
        except Exception as e:
            warnings.warn(
                f"TrajectoryOptProblem: bounds check failed at iteration {iter_count}: {e}",
                RuntimeWarning,
            )

        # The violation and objective at the x the record keeps, worked out
        # here (no propagation: the trajectory in hand is _current_x's).
        violation = float(np.max(np.abs(self._constraint_vector.evaluate_scaled(self._trajectory))))
        objective = float(self.objective(self._current_x))
        feasible = (self.record_feasibility_tol is not None
                    and violation <= self.record_feasibility_tol)

        saved_for = None
        if violation < self._best_inf_pr:
            saved_for = "violation"
        elif feasible and objective < self._best_feasible_obj:
            saved_for = "objective"

        if saved_for:
            self._best_inf_pr = min(self._best_inf_pr, violation)
            if feasible:
                self._best_feasible_obj = min(self._best_feasible_obj, objective)

            residuals = self._constraint_vector.evaluate_unscaled(self._trajectory)

            # Rows by unit: km (x, y, z, bdott, bdotr), km/s (vx, vy, vz) and
            # km^2/s (rdotv). rdotv is kept apart: it is not a length.
            def rows_for(components):
                return [constraint.row_idx for constraint in self._constraints
                        if constraint.state_component in components]
            position_rows = rows_for(("x", "y", "z", "bdott", "bdotr"))
            velocity_rows = rows_for(("vx", "vy", "vz"))
            rdotv_rows = rows_for(("rdotv",))

            # Largest residuals in m, m/s and km^2/s, or None when unconstrained.
            miss_m = (max(abs(residuals[row]) for row in position_rows) * 1000.0
                      if position_rows else None)
            miss_ms = (max(abs(residuals[row]) for row in velocity_rows) * 1000.0
                       if velocity_rows else None)
            miss_rdotv = (max(abs(residuals[row]) for row in rdotv_rows)
                          if rdotv_rows else None)

            record = {
                "x":          self._current_x.copy(),
                "iter_count": iter_count,
                "violation":  violation,
                "objective":  objective,
                "saved_for":  saved_for,
                "inf_pr":     inf_pr,
                "inf_du":     inf_du,
                "obj_value":  obj_value,
                "miss_m":     miss_m,
                "miss_ms":    miss_ms,
                "miss_rdotv": miss_rdotv,
            }
            self._solution_records.append(record)

            # Name only the misses this problem actually constrains.
            parts = []
            if miss_m is not None:
                parts.append(f"{miss_m:.2f} m")
            if miss_ms is not None:
                parts.append(f"{miss_ms:.4f} m/s")
            if miss_rdotv is not None:
                parts.append(f"rdotv {miss_rdotv:.3e} km^2/s")

            if level >= Verbosity.SUMMARY:
                reason = ("" if saved_for == "violation"
                          else f", feasible, lower objective {objective:.7e}")
                misses = f" ({', '.join(parts)})" if parts else ""
                print(f"TrajectoryOptProblem: record {len(self._solution_records)} "
                      f"saved, iteration {iter_count}, violation {violation:.3e}"
                      f"{misses}, IPOPT inf_pr {inf_pr:.3e}{reason}")

            # Hand the record on (e.g. to disk); never end the solve over it.
            if self.on_record is not None:
                try:
                    self.on_record(record)
                except Exception as e:
                    warnings.warn(
                        f"TrajectoryOptProblem: on_record failed for record "
                        f"{len(self._solution_records)}: {e}",
                        RuntimeWarning,
                    )
        return True

    # ------------------------------------------------------------------
    # Derivative check
    # ------------------------------------------------------------------

    def finite_difference_check(self, x, h):
        """
        Central finite difference of every constraint with respect to every
        decision variable, at one step size.

        Used to verify the analytical Jacobian. Costs 2 * n_dv trajectory
        rebuilds, so it is a verification tool and not something to run inside
        a solve.

        Parameters
        ----------
        x : np.ndarray
            Scaled decision vector to differentiate around.
        h : float
            Step size in scaled space.

        Returns
        -------
        list[np.ndarray]
            One entry per decision variable, each of length n_con. This is a
            list of Jacobian columns, so ``np.column_stack`` gives the matrix.

        Notes
        -----
        The step ``h`` is applied in scaled space, so the physical
        perturbation is ``h`` times the variable's scale factor.
        ``show_results`` prints that product as "phys h", which is the number
        to look at when deciding whether a step is too small to move the
        trajectory.

        Leaves the cached evaluation sitting at the last backward
        perturbation rather than at ``x``. Any caller that needs the
        trajectory at ``x`` afterwards must call ``evaluate_x(x)`` again.
        """
        fd_columns = []

        for i, dv in enumerate(self._decision_variables):
            backward_residuals = []
            forward_residuals = []

            # Fresh copy each variable so perturbations do not compound.
            x_pert = x.copy()
            x_pert[i] += h

            mission = self.evaluate_x(x_pert)

            # Evaluate scaled to match the analytical Jacobian's units.
            for constraint_obj in self._constraints:
                residual_fwd = constraint_obj.evaluate_scaled(mission)
                forward_residuals.append(residual_fwd)

            # Step 2h back so the total offset is -h from x.
            x_pert[i] -= 2 * h

            mission = self.evaluate_x(x_pert)

            for constraint_obj in self._constraints:
                residual_bwd = constraint_obj.evaluate_scaled(mission)
                backward_residuals.append(residual_bwd)

            column_values = (np.array(forward_residuals) - np.array(backward_residuals)) / (2 * h)
            fd_columns.append(column_values)

        return fd_columns

    def show_results(self, h_values, fd_matrices, anal_matrix, graph=True):
        """
        Print the per-h derivative-check table and (optionally) plot it.

        Parameters
        ----------
        h_values : iterable of float or float
            Step sizes the finite differences were taken at. A bare float is
            accepted and wrapped.
        fd_matrices : list[np.ndarray] or np.ndarray
            One (n_con, n_dv) matrix per step size, in the same order as
            ``h_values``. A bare matrix is accepted and wrapped.
        anal_matrix : np.ndarray
            Dense (n_con, n_dv) analytical Jacobian to compare against.
        graph : bool
            If False, print the table and return without plotting.

        Notes
        -----
        The figures are built by :meth:`~scarabaeus.Plotting.plot_derivative_check`:
        one per constraint family (position and velocity), with one panel per
        decision variable type, which is what makes a single misbehaving
        variable obvious rather than lost among the others.

        Reading it:

        A curve that rises steadily along the burn sequence usually means
        the partials are shrinking, not that the Jacobian is degrading. The
        absolute error stays flat while the denominator falls. Check the
        printed table's abs error column before treating a rise as real.

        Lines that lie on top of each other across every step size mean the
        disagreement does not depend on h, which makes it a real
        disagreement rather than a truncation or cancellation artifact.

        A line pinned at exactly 1.0 means one side of the comparison is
        identically zero.

        Side effects: writes ``jacobian_derivative_verification_<family>.png``
        per family into the working directory, and calls ``plt.show()``.
        """



        # Accept a bare matrix or a single h as well as lists.
        if isinstance(fd_matrices, np.ndarray):
            fd_matrices = [fd_matrices]
        if not isinstance(h_values, (list, tuple, np.ndarray)):
            h_values = [h_values]

        anal_matrix = np.asarray(anal_matrix)
        n_con, n_dv = anal_matrix.shape

        constraint_labels = [
            f"{c.state_component} @ {c.epoch:.4e} (tgt={c.target:.4e})"
            for c in self._constraints
        ]
        dv_labels = [dv.variable_name for dv in self._decision_variables]
        dv_scale_factors = [dv.sf for dv in self._decision_variables]

        abs_errors, rel_errors = [], []

        Verbosity.banner("TrajectoryOptProblem: derivative check")

        for h, fd_matrix in zip(h_values, fd_matrices):
            fd_matrix = np.asarray(fd_matrix)
            abs_error = np.abs(fd_matrix - anal_matrix)
            # Relative error uses the FD value as the denominator.
            rel_error = np.abs(fd_matrix - anal_matrix) / np.abs(fd_matrix)
            ratio = anal_matrix / fd_matrix
            sign_flip = np.sign(fd_matrix) != np.sign(anal_matrix)
            within_1 = rel_error <= 0.01
            within_2 = rel_error <= 0.02

            abs_errors.append(abs_error)
            rel_errors.append(rel_error)

            Verbosity.heading(f"TrajectoryOptProblem: h = {h:.6e}")
            for i in range(n_con):
                print(f"  row {i}: {constraint_labels[i]}")
                print(
                    f"    {'col':<6}{'DV':<16}{'sf':<16}{'phys h (h*sf)':<18}"
                    f"{'FD':<18}{'analytical':<18}{'abs error':<18}"
                    f"{'rel error':<18}{'ratio (A/FD)':<18}"
                    f"{'sign flip':<12}{'1%':<8}{'2%':<8}"
                )
                for j in range(n_dv):
                    phys_h = h * dv_scale_factors[j]
                    print(
                        f"    {j:<6}{dv_labels[j]:<16}{dv_scale_factors[j]:<16.4e}"
                        f"{phys_h:<18.6e}{fd_matrix[i, j]:<18.6e}"
                        f"{anal_matrix[i, j]:<18.6e}{abs_error[i, j]:<18.6e}"
                        f"{rel_error[i, j]:<18.6e}{ratio[i, j]:<18.6e}"
                        f"{str(sign_flip[i, j]):<12}{str(within_1[i, j]):<8}"
                        f"{str(within_2[i, j]):<8}"
                    )

        if not graph:
            return

        # Each DV's maneuver index is the x-axis coordinate.
        dv_maneuver_idxs = [getattr(dv, "maneuver_idx", None)
                            for dv in self._decision_variables]

        if any(m is None for m in dv_maneuver_idxs):
            warnings.warn(
                "TrajectoryOptProblem: some decision variables carry no "
                "maneuver_idx, so the plot cannot be keyed on maneuver index; "
                "figures skipped",
                stacklevel=2,
            )
            return

        figures = Plotting.plot_derivative_check(
            h_values              = list(h_values),
            rel_errors            = rel_errors,
            dv_labels             = dv_labels,
            dv_maneuver_idxs      = dv_maneuver_idxs,
            constraint_components = [c.state_component for c in self._constraints],
        )

        for fam_name, fig in figures.items():
            fig.savefig(
                f"jacobian_derivative_verification_{fam_name.lower()}.png",
                dpi=300,
                bbox_inches="tight",
                facecolor="white",
            )

        plt.show()

    def h_limits(self, x, verbose=True):
        """
        Largest finite difference step each decision variable can take.

        A central difference steps both ways, so the usable step is set by
        whichever direction has less room. Two different limits matter, and
        they are not the same number.

        The bound limit is the room to the variable's own declared bounds. A
        step past this evaluates the derivative at a point the optimizer is
        not allowed to visit, so the number it produces is not a derivative
        of the problem IPOPT is solving.

        The run limit is the room before the trajectory becomes impossible to
        propagate. An ``end_time`` that passes the next maneuver's start
        makes the merged epoch array non-monotonic, and ``solve_ivp`` rejects
        it with "Values in t_eval are not properly sorted". This limit is
        looser than the bound limit, because ``bounds()`` already holds an
        ``end_time`` 0.1 s clear of the next maneuver.

        A step between the two limits will run and produce numbers, but they
        are taken outside the feasible region.

        Parameters
        ----------
        x : np.ndarray
            Scaled decision vector to check around.
        verbose : int or bool
            Print the binding variables and the recommended step sizes: a
            report, printed at ``1`` or ``2`` (``True``, the default) whatever
            the library default (:class:`~scarabaeus.Verbosity`), not at ``0``
            (``False``).

        Returns
        -------
        dict
            ``h_bound`` : largest h keeping every variable inside its bounds.
            ``h_run``   : largest h that will still propagate.
            ``per_dv``  : list of dicts, one per variable.
            ``binding`` : index of the variable setting ``h_bound``.
        """
        x = np.asarray(x, dtype=float)

        per_dv = []

        for i, dv in enumerate(self._decision_variables):
            scaled_lb = dv.scaled_lb
            scaled_ub = dv.scaled_ub

            room_up = scaled_ub - x[i]
            room_down = x[i] - scaled_lb

            # Bound limit is the smaller side; run limit starts equal to it.
            h_bound_i = min(room_up, room_down)
            h_run_i = h_bound_i

            # end_time can collide with the next maneuver; compute the physical room.
            if dv.variable_name == "end_time" and dv._next_maneuver is not None:
                physical_value = dv.unscale(x[i])
                next_start_time_et = dv._get_val(dv._next_maneuver.start_time)
                room_physical = next_start_time_et - physical_value
                h_run_up = room_physical / dv._sf if dv._sf else 0.0
                h_run_i = min(h_run_up, room_down)

            per_dv.append({
                "idx":          i,
                "variable_name": dv.variable_name,
                "maneuver_idx": dv.maneuver_idx,
                "x":            float(x[i]),
                "room_up":      float(room_up),
                "room_down":    float(room_down),
                "h_bound":      float(h_bound_i),
                "h_run":        float(h_run_i),
                "sf":           float(dv._sf),
            })

        h_bound = min(d["h_bound"] for d in per_dv) if per_dv else 0.0
        h_run = min(d["h_run"] for d in per_dv) if per_dv else 0.0

        binding = (min(range(len(per_dv)), key=lambda k: per_dv[k]["h_bound"])
                   if per_dv else None)

        if Verbosity.resolve(verbose) >= Verbosity.SUMMARY:
            self._print_h_limits(per_dv, h_bound, h_run, binding)

        return {"h_bound": h_bound, "h_run": h_run,
                "per_dv": per_dv, "binding": binding}

    def _print_h_limits(self, per_dv, h_bound, h_run, binding, n_show=6):
        """
        Report the step size limits and which variables set them.

        Only the tightest few variables are listed. On a long problem the
        rest are not the constraint, and printing them buries the ones that
        are.
        """
        Verbosity.banner("TrajectoryOptProblem: finite-difference step limits")

        # Variables pinned against a bound have no room to step.
        pinned = [d for d in per_dv if d["h_bound"] <= 0.0]

        Verbosity.fields([
            ("h_bound", f"{h_bound:.3e}, steps at or below it stay inside every "
                        "variable's bounds"),
            ("h_run", f"{h_run:.3e}, steps at or below it propagate without crashing"),
        ])
        if pinned:
            print(f"  {len(pinned)} of {len(per_dv)} variables sit on a bound "
                  "with no room to step")
        if h_run > h_bound:
            print(f"  steps between {h_bound:.3e} and {h_run:.3e} run, but evaluate "
                  "the derivative outside the feasible region")

        decades = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
        usable = [h for h in decades if h <= h_bound]

        # Suggest the usable step sizes, or fall back to runnable ones.
        if usable:
            print(f"  suggested: h_values={tuple(usable[:5])}")
        else:
            runnable = [h for h in decades if h <= h_run]
            if runnable:
                print("  no step keeps every variable inside its bounds; these run "
                      f"but step outside them: h_values={tuple(runnable[:4])}")
            else:
                print("  no usable step size: every variable is jammed against a bound")
            if pinned:
                print("  the variables are pinned because the maneuvers fill their "
                      "windows; shortening burn_duration gives them room, and "
                      "gives IPOPT room too")

        order = sorted(per_dv, key=lambda d: d["h_bound"])[:n_show]
        Verbosity.heading(f"TrajectoryOptProblem: the {len(order)} tightest variables")
        print(f"  {'idx':>4}  {'var':<11}{'man':>5}  {'x':>10}  "
              f"{'room up':>11}  {'room dn':>11}  {'h bound':>11}  {'h run':>11}")
        print("  " + "-" * 84)
        for dv_info in order:
            mark = "  <-- binding" if dv_info["idx"] == binding else ""
            print(f"  {dv_info['idx']:>4}  {dv_info['variable_name']:<11}{dv_info['maneuver_idx']:>5}  "
                  f"{dv_info['x']:>+10.6f}  {dv_info['room_up']:>11.3e}  "
                  f"{dv_info['room_down']:>11.3e}  {dv_info['h_bound']:>11.3e}  "
                  f"{dv_info['h_run']:>11.3e}{mark}")

    def derivative_check(self, x, h_values=None, graph=True):
        """
        Validate the analytical Jacobian against central finite differences
        across a sweep of step sizes, then print and plot the comparison.

        Parameters
        ----------
        x : np.ndarray
            Decision vector (scaled) to check around.
        h_values : iterable of float, optional
            Step sizes to sweep. Omit to have them chosen automatically.
            Any supplied value too large to propagate is dropped, with a
            warning saying so.
        graph : bool
            If True, ``show_results`` also plots relative error per family.

        Returns
        -------
        dict
            ``anal_matrix`` : dense (n_con, n_dv) analytical Jacobian.
            ``fd_matrices`` : list of (n_con, n_dv), one per step size.
            ``rel_errors``  : list of (n_con, n_dv), one per step size.
            ``h_values``    : the step sizes actually used.

        Raises
        ------
        ValueError
            If no step size is usable.

        Notes
        -----
        Sweeping ``h`` rather than picking one is the point. A single step
        size cannot distinguish a real disagreement from a numerical
        artifact, because large ``h`` is truncation-dominant and small ``h``
        is cancellation-dominant. Relative error against ``h`` should form a
        U. A column that stays flat and high across the whole sweep is a
        genuine disagreement in the analytical chain.

        Step sizes are checked before anything is propagated. Steps too
        large to propagate are dropped outright, since they would crash in
        ``solve_ivp`` after minutes of rebuilds. Steps that propagate but
        push a variable past its declared bounds are kept and warned about.

        Cost is 2 * n_dv trajectory rebuilds per step size, so a full sweep
        on a large problem is slow. Trim ``h_values`` when iterating on one
        column.

        Leaves the cached evaluation sitting at the last perturbed point, so
        call ``evaluate_x(x)`` before using the object again.
        """
        # Clear the cache so the next evaluate_x rebuilds against x.
        self._current_x = None
        self.evaluate_x(x)
        # Rebase the baseline trajectory onto x so perturbations are measured about x.
        self._baseline_trajectory = self._trajectory

        limits = self.h_limits(x, verbose=False)
        h_run = limits["h_run"]
        h_bound = limits["h_bound"]

        decades = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)

        if h_values is None:
            # Take up to the five largest decades that will propagate.
            h_values = tuple(h for h in decades if h <= h_run)[:5]

            if not h_values:
                raise ValueError(
                    f"No step size will propagate: h_run = {h_run:.3e}. "
                    f"Call h_limits(x) to see which variables are binding. "
                    f"The maneuvers need room before any derivative check "
                    f"is possible."
                )

        else:
            # Keep only the user-supplied step sizes that will propagate.
            requested = tuple(h_values)
            h_values = tuple(h for h in requested if h <= h_run)
            dropped = [h for h in requested if h > h_run]

            if not h_values:
                raise ValueError(
                    f"Every requested step size exceeds h_run = "
                    f"{h_run:.3e}. Requested "
                    f"{tuple(f'{h:.0e}' for h in requested)}. Call "
                    f"h_limits(x) to see which variables are binding."
                )

            # Say which requested step sizes were skipped, rather than dropping them silently.
            if dropped:
                warnings.warn(
                    f"TrajectoryOptProblem: h = {', '.join(f'{h:.0e}' for h in dropped)} "
                    f"skipped, larger than h_run = {h_run:.3e}, would not propagate",
                    stacklevel=2,
                )

        used_step_sizes = ", ".join(f"{h:.0e}" for h in h_values)
        outside = (", steps outside the variable bounds, see h_limits"
                   if any(h > h_bound for h in h_values) else "")
        print(f"TrajectoryOptProblem: derivative check with h = {used_step_sizes}{outside}")

        n_con = len(self._constraints)
        n_dv = len(self._decision_variables)

        # Scatter the sparse analytical Jacobian into a dense matrix.
        rows, cols = self.jacobianstructure()
        anal_flat = self.jacobian(x)
        anal_matrix = np.zeros((n_con, n_dv))
        for row_idx, col_idx, value in zip(rows, cols, anal_flat):
            anal_matrix[row_idx, col_idx] = value

        fd_matrices, rel_errors = [], []
        for h in h_values:
            fd_columns = self.finite_difference_check(x, h)
            fd_matrix = np.column_stack(fd_columns)
            # Relative error with a tiny floor to avoid divide-by-zero.
            rel_err = np.abs(fd_matrix - anal_matrix) / (np.abs(fd_matrix) + 1e-30)

            fd_matrices.append(fd_matrix)
            rel_errors.append(rel_err)

        self.show_results(list(h_values), fd_matrices, anal_matrix, graph=graph)

        return {
            "anal_matrix": anal_matrix,
            "fd_matrices": fd_matrices,
            "rel_errors":  rel_errors,
            "h_values":    list(h_values),
        }
