# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np
import scarabaeus as scb
from scarabaeus import Bplane
from scarabaeus.guidance.StateOptObject import StateOptObject

# -------------------#
#  Generate Frames  #
# -------------------#
(J2000, ITRF93, ECLIPJ2000, IAUEARTH) = scb.Frame.generate_common_frames()

# -----------------------#
#    Class Definition   #
# -----------------------#


class JacobianBuilder:
    """ Assembles the analytical Jacobian for a finite burn targeting problem.

    Parameters
    ----------
    Orbiter : Spacecraft
        Spacecraft model the partials are computed for.
    constraints : list of Constraint
        Constraint objects, as built by ``ConstraintVector``. Replaced on
        every call to ``build_all_derivatives``, so the value passed here is
        only used if a lower level method is called directly.
    decision_variables : list of DecisionVariable
        Decision variables, in the column order IPOPT expects.
    states_by_epoch : dict of {float: StateOptObject}
        State objects keyed by epoch. Stored for callers that want it; the
        methods here reach states through ``constraint.state`` instead.

    Notes
    -----
    The usual entry point is ``build_all_derivatives``. The individual
    ``compute_*`` methods are ordered by dependency and are not safe to call
    out of order, since each reads what the previous ones wrote into
    ``derivatives``.

    ``self.state_components`` is positional: it fixes the row order of the
    6x6 Cartesian block returned by the partials routine. Reordering it
    silently changes which state component each partial gets stored under.

    See Also
    --------
    scarabaeus.Spacecraft : The spacecraft object passed as ``Orbiter``.
    scarabaeus.guidance.TrajectoryOptProblem.TrajectoryOptProblem : Holds a builder and calls it once per iteration.
    scarabaeus.guidance.ConstraintVector.ConstraintVector : Supplies the constraint objects and the Jacobian row order.
    scarabaeus.guidance.DecisionVector.DecisionVector : Supplies the decision variables and the Jacobian column order.
    """

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(self, Orbiter, constraints, decision_variables, states_by_epoch):
        self.Orbiter = Orbiter
        # Initial constraint list; replaced on each build_all_derivatives call.
        self.constraints = constraints
        self.decision_variables = decision_variables
        self.states_by_epoch = states_by_epoch

        # Cartesian state components in the row order used by the partials routine.
        self.state_components = ["x", "y", "z", "vx", "vy", "vz"]

        # Sparsity attributes populated by build_jacobian_sparsity.
        self.jac_rows = None
        self.jac_cols = None
        self.jac_maneuvers = None
        self.jacobian_sparsity = None
        self.maneuver_columns = None

    # ------------------------------------------------------------------
    # Sparsity pattern
    # ------------------------------------------------------------------

    def maneuver_column_map(self, maneuvers):
        """
        Map each maneuver to the Jacobian column indices it owns.

        Columns are allocated in maneuver order, and within a maneuver in the
        iteration order of ``allowed_decision_var``, counting only entries
        switched ``"ON"``. This has to match the order ``decision_variables``
        was built in, or the sparsity pattern will point at the wrong columns.

        Parameters
        ----------
        maneuvers : list[Maneuver]
            Maneuvers in the mission, in time order.

        Returns
        -------
        column_map : dict[Maneuver, list[int]]
            Column indices owned by each maneuver.
        """
        column_map = {}
        next_column = 0

        for maneuver in maneuvers:
            columns = []
            for state in maneuver.allowed_decision_var.values():
                if state == "ON":
                    columns.append(next_column)
                    next_column += 1
            column_map[maneuver] = columns

        return column_map

    def build_jacobian_sparsity(self, constraints, maneuvers, constraint_vector):
        """
        Work out which Jacobian entries can be nonzero.

        A constraint can only be influenced by maneuvers that start at or
        before its epoch, so the pattern is block lower triangular in time.
        Entries outside the pattern are never evaluated and never handed to
        IPOPT.

        Sets ``self.jac_rows``, ``self.jac_cols`` and ``self.jac_maneuvers``
        as parallel lists, one element per nonzero entry, and
        ``self.jacobian_sparsity`` as a dense 0/1 matrix of the same pattern
        for inspection.

        Parameters
        ----------
        constraints : list[Constraint]
            Constraint objects, one per row.
        maneuvers : list[Maneuver]
            Maneuvers in the mission, in time order.
        constraint_vector : ConstraintVector
            Supplies ``find_dependent_maneuvers``.

        Returns
        -------
        tuple
            ``(self.jac_rows, self.jac_cols)``.

        Notes
        -----
        ``dependent_maneuvers`` is recomputed here even though
        ``build_constraints`` already set it. Harmless, and it keeps this
        method usable on constraints built elsewhere.
        """
        self.jac_rows = []
        self.jac_cols = []
        self.jac_maneuvers = []
        self.jacobian_sparsity = None

        self.maneuver_columns = self.maneuver_column_map(maneuvers)

        for constraint in constraints:
            constraint.dependent_maneuvers = constraint_vector.find_dependent_maneuvers(constraint.epoch, maneuvers)

        n_rows = len(constraints)
        n_cols = sum(len(cols) for cols in self.maneuver_columns.values())
        self.jacobian_sparsity = np.zeros((n_rows, n_cols))

        # One nonzero entry per (constraint, dependent maneuver, owned column).
        for row_idx, constraint in enumerate(constraints):
            for maneuver in constraint.dependent_maneuvers:
                for col_idx in self.maneuver_columns.get(maneuver, []):
                    self.jac_rows.append(row_idx)
                    self.jac_cols.append(col_idx)
                    self.jac_maneuvers.append(maneuver)
                    self.jacobian_sparsity[row_idx, col_idx] = 1

        return self.jac_rows, self.jac_cols

    # ------------------------------------------------------------------
    # State partials
    # ------------------------------------------------------------------

    def _compute_state_partials(self, mission, maneuvers, finite_burn_names, segment_level=False, partial_burn=False):
        """
        Ask the framework for state partials with respect to burn parameters.

        Walks the mission sequence, picks out the finite burn segments, takes
        the ``FiniteBurn`` force model off each segment's own propagator, and
        hands the set to ``FiniteBurnUtils.compute_finite_burn_partials``.

        Parameters
        ----------
        mission : MissionSequence
            The propagated mission.
        maneuvers : list[Maneuver]
            Maneuvers in the mission, in time order. Unused now that each
            maneuver is read off its own propagator; retained for signature
            compatibility.
        finite_burn_names : list[str]
            Segment names to treat as finite burns. Segments not in this list
            are skipped even if they carry a control state.
        segment_level : bool, optional
            Passed through to the partials routine.
        partial_burn : bool, optional
            Passed through to the partials routine.

        Returns
        -------
        state_partials : dict
            Keyed by ``(eval_segment, owner_segment, partial_name)``, where
            ``partial_name`` is one of the control keys, ``"t_start"`` or
            ``"t_end"``. Direction partials are 6x3, state component against
            direction component. Time partials are flat 6-vectors.
        finite_burn_models : dict[str, FiniteBurn]
            The force models taken from the propagators, keyed by segment name.
        control_state_names : list[str]
            Control state names discovered on the burn segments.

        Notes
        -----
        Each finite burn model has its ``_state_vector`` attribute assigned
        here as a stopgap after the develop merge dropped ``state_vector``
        from ``FiniteBurn.__init__``. ``_get_index_rep`` reads this off the
        force model to find the leg's StateArray index map and raises if it
        comes back empty.
        """
        finite_burn_models = {}
        # Burn boundary epochs, keyed by "<segment>.t_start" / "<segment>.t_end".
        burn_boundary_epochs = {}
        control_state_names = []

        for model_idx in range(len(mission.mission_sequence.models)):
            # Skip start nodes and anything else without a state definition.
            if not hasattr(mission.mission_sequence.models[model_idx], "state"):
                continue

            # Skip if state[2] is missing (coast segment, not a burn).
            # e.g ('u_vec', 3, 'estimated', 'dynamic', -60000 Orbiter, [-0.3479078699239  0.9245602046375 -0.1553980117174]
            if not (len(mission.mission_sequence.models[model_idx].state) > 2 and mission.mission_sequence.models[model_idx].state[2] is not None):
                continue

            segment_name = mission.mission_sequence.names[model_idx]

            if segment_name not in finite_burn_names:
                continue

            propagator = mission.mission_sequence.props[model_idx]

            # First force model container on the propagator holding a FiniteBurn.
            finite_burn_model = next((fm.force_models["FiniteBurn"]
                       for fm in propagator._force_models
                       if hasattr(fm, "force_models") and "FiniteBurn" in fm.force_models), None)

            if finite_burn_model is None:
                continue

            finite_burn_models[segment_name] = finite_burn_model
            maneuver = finite_burn_model.maneuver

            # The control state entry is index 2 of the state tuple; its name is the first field.
            control_state_entry = mission.mission_sequence.models[model_idx].state[2]
            control_state_names.append(control_state_entry[0])

            finite_burn_models[segment_name]._state_vector = mission.mission_sequence.models[model_idx]

            # Unwrap EpochArray to plain floats.
            burn_boundary_epochs[f"{segment_name}.t_start"] = float(np.asarray(maneuver.start_time.times.values).reshape(-1)[0])
            burn_boundary_epochs[f"{segment_name}.t_end"] = float(np.asarray(maneuver.end_time.times.values).reshape(-1)[0])

        # Framework routine that chains the STMs into state partials.
        state_partials = scb.FiniteBurnUtils.compute_finite_burn_partials(
            mission            = mission,
            control_keys       = control_state_names,
            time_keys          = ("t_start", "t_end"),
            finite_burn_models = finite_burn_models,
            epoch_dict         = burn_boundary_epochs,
            segment_level      = segment_level,
            partial_burn       = partial_burn,
        )

        return state_partials, finite_burn_models, control_state_names

    def _build_variable_map(self, finite_burn_models, state_partials, mission, decision_variables):
        """
        Filter the partials down to those an active decision variable owns.

        Parameters
        ----------
        finite_burn_models : dict of {str: :class:`~scarabaeus.FiniteBurn`}
            As returned by ``_compute_state_partials``.
        state_partials : dict
            As returned by ``_compute_state_partials``.
        mission : :class:`~scarabaeus.MissionSequence`
            The propagated mission. Unused; retained for signature
            compatibility.
        decision_variables : list of DecisionVariable
            The decision variables in this problem.

        Returns
        -------
        partial_ownership : dict
            Keyed by ``(eval_segment, owner_segment, partial_name)``, valued by
            the maneuver that partial belongs to.

        Notes
        -----
        The partials routine returns everything it can compute. Only the
        entries whose maneuver and variable correspond to a decision variable
        in this problem should reach the Jacobian, so this builds the allowed
        set.

        Matching is by object identity, ``finite_burn_model.maneuver is dv.maneuver``,
        not by name or index. This is why ``_build_burn_segment`` must be
        called with ``copy_force_models=False``: a copied maneuver breaks
        identity and the map comes back empty, which yields an all-zero
        Jacobian with no error raised.

        Direction variables are admitted for any maneuver that owns a decision
        variable, but time variables are admitted only for the exact
        ``(segment, t_start | t_end)`` pair that a decision variable targets.
        That is what keeps an ``end_time`` column off maneuvers that do not
        have one.
        """
        # Decision variable names in the partials routine's naming.
        dv_to_partial_name = {"end_time": "t_end", "start_time": "t_start", "ra": "ra", "dec": "dec"}

        # Segments that host at least one decision variable, and the
        # (segment, time-key) pairs where a time variable is active.
        active_segments = set()
        active_time_variables = set()

        for dv in decision_variables:
            for segment_name, finite_burn_model in finite_burn_models.items():
                # Match by object identity between the model's maneuver and the DV's maneuver.
                if finite_burn_model.maneuver is dv.maneuver:
                    active_segments.add(segment_name)

                    partial_name = dv_to_partial_name.get(dv.variable_name, dv.variable_name)
                    if partial_name in ("t_start", "t_end"):
                        active_time_variables.add((segment_name, partial_name))

        partial_ownership = {}

        for (eval_segment, owner_segment, partial_name) in state_partials.keys():
            if owner_segment not in finite_burn_models:
                continue

            if owner_segment not in active_segments:
                continue

            # For time partials, require the exact (segment, time-key) pair to be active.
            if partial_name in ("t_start", "t_end"):
                if (owner_segment, partial_name) not in active_time_variables:
                    continue

            partial_ownership[(eval_segment, owner_segment, partial_name)] = finite_burn_models[owner_segment].maneuver

        return partial_ownership

    def _compute_state_control_derivatives(self, derivatives, state_partials, partial_ownership, mission):
        """
        Sample the STM partials at each constraint epoch.

        Parameters
        ----------
        derivatives : dict
            Accumulator, modified in place.
        state_partials : dict
            As returned by ``_compute_state_partials``.
        partial_ownership : dict
            As returned by ``_build_variable_map``. Entries absent from it are
            skipped.
        mission : :class:`~scarabaeus.MissionSequence`
            The propagated mission.

        Returns
        -------
        None

        Notes
        -----
        For every constraint, finds the segment its epoch falls in with
        :meth:`~scarabaeus.guidance.StateOptObject.StateOptObject.find_covering_segment`,
        the same resolver ``StateOptObject.interpolate_at_epoch`` uses to
        pick the segment behind the constraint's value, so the value and its
        derivative always describe the same point on the trajectory. Every
        partial evaluated on that segment is then pulled and read at the
        constraint epoch. Writes ``dxf/du`` and ``dxf/dt`` into
        ``derivatives`` keyed by state object.

        A constraint epoch with no covering segment now raises out of
        ``find_covering_segment`` instead of being skipped: skipping used to
        leave that constraint's Jacobian row silently all-zero.

        The partial is sampled with the constraint's own ``state.tol`` as
        the exact-match tolerance, matching the tolerance
        ``StateOptObject.interpolate_at_epoch`` already used to build that
        same state's Cartesian components. Otherwise the state and its
        partial could disagree on whether the constraint epoch counts as an
        exact sample hit.
        """
        for constraint in self.constraints:
            state = constraint.state
            state_derivatives = derivatives.setdefault(state, {})

            covering_segment = StateOptObject.find_covering_segment(mission, state.epoch)

            for (eval_segment, owner_segment, partial_name), partial_samples in state_partials.items():
                if eval_segment != covering_segment:
                    continue

                if (eval_segment, owner_segment, partial_name) not in partial_ownership:
                    continue

                owner_maneuver = partial_ownership[(eval_segment, owner_segment, partial_name)]

                # Sample at the state's own tolerance.
                partial_at_epoch = StateOptObject.get_partial_at_epoch(
                    mission.segment_epochsTDB[covering_segment], partial_samples, state.epoch, atol=state.tol)

                if partial_name in ("t_start", "t_end"):
                    self._process_time_partials(state_derivatives, partial_at_epoch, owner_maneuver, partial_name)
                else:
                    self._process_control_direction_partials(state_derivatives, partial_at_epoch, owner_maneuver)

        return

    def _process_control_direction_partials(self, state_derivatives, partial_at_epoch, owner_maneuver):
        """
        Store one 6x3 direction partial block into the derivatives tree.

        Parameters
        ----------
        state_derivatives : dict
            The ``derivatives[StateOptObject]`` sub-dictionary, modified in
            place.
        partial_at_epoch : ndarray
            6x3 array, state component against direction component, already
            sampled at the constraint epoch.
        owner_maneuver : Maneuver
            The maneuver these partials belong to.

        Notes
        -----
        Column order is ``ux``, ``uy``, ``uz`` and row order follows
        ``state_components``. Both are positional, so neither can be reordered
        without changing what gets stored.
        """
        for comp_idx, component in enumerate(self.state_components):
            component_derivatives = state_derivatives.setdefault(component, {})
            maneuver_derivatives = component_derivatives.setdefault(owner_maneuver, {})

            maneuver_derivatives["ux"] = partial_at_epoch[comp_idx, 0]
            maneuver_derivatives["uy"] = partial_at_epoch[comp_idx, 1]
            maneuver_derivatives["uz"] = partial_at_epoch[comp_idx, 2]

        return

    def _process_time_partials(self, state_derivatives, partial_at_epoch, owner_maneuver, partial_time_key):
        """
        Store one timing partial vector into the derivatives tree.

        Parameters
        ----------
        state_derivatives : dict
            The ``derivatives[StateOptObject]`` sub-dictionary, modified in
            place.
        partial_at_epoch : ndarray
            Flat 6-vector, one entry per state component, already sampled at
            the constraint epoch.
        owner_maneuver : Maneuver
            The maneuver these partials belong to.
        partial_time_key : str
            ``"t_start"`` or ``"t_end"``, translated to the decision variable
            mapping before storage.

        Notes
        -----
        Stored under ``start_time`` and ``end_time`` rather than the
        ``t_start`` and ``t_end`` names the partials routine uses, so that the
        chain rule can look them up by ``dv.variable_name`` directly.
        """
        dv_time_name = "start_time" if partial_time_key == "t_start" else "end_time"

        for comp_idx, value in enumerate(partial_at_epoch):
            component = self.state_components[comp_idx]
            component_derivatives = state_derivatives.setdefault(component, {})
            maneuver_derivatives = component_derivatives.setdefault(owner_maneuver, {})
            maneuver_derivatives[dv_time_name] = value

    # ------------------------------------------------------------------
    # Chain-rule links
    # ------------------------------------------------------------------

    def _compute_constraint_state_derivatives(self, derivatives):
        """
        Derivative of each scaled constraint with respect to the state.

        A constraint targeting one of the six raw Cartesian components reads
        that component and subtracts a constant target, so the physical
        derivative is one for its own component and zero for the rest. A
        B-plane constraint (``"bdott"``/``"bdotr"``) is a nonlinear function
        of the full six-component state, so its row is instead the analytic
        B-plane Jacobian from
        :meth:`~scarabaeus.Bplane.bplane_partials`. A
        close-approach constraint (``"rdotv"``) is likewise a function of the
        full state, but its gradient is the simple closed form
        ``[vx, vy, vz, x, y, z]`` (the product rule on a dot product), needing
        no external helper. Either way, dividing by the constraint's scale
        factor gives the derivative of the value IPOPT actually sees.

        Parameters
        ----------
        derivatives : dict
            Accumulator, modified in place. Written under
            ``derivatives[constraint][StateOptObject][component]``.
        """
        for constraint in self.constraints:
            state = constraint.state
            constraint_derivatives = derivatives.setdefault(constraint, {})
            state_derivatives = constraint_derivatives.setdefault(state, {})

            if constraint.is_bplane:
                cartesian_state = np.array([state.x, state.y, state.z, state.vx, state.vy, state.vz])

                d_bdott, d_bdotr = Bplane.bplane_partials(cartesian_state, constraint.gm)
                d_target_d_state = d_bdott if constraint.state_component == "bdott" else d_bdotr

                for comp_idx, component in enumerate(self.state_components):
                    state_derivatives[component] = d_target_d_state[comp_idx] / constraint.sf

            elif constraint.is_close_approach:
                # Gradient of r.v with respect to [x, y, z, vx, vy, vz]: [vx, vy, vz, x, y, z].
                d_target_d_state = np.array([state.vx, state.vy, state.vz, state.x, state.y, state.z])

                for comp_idx, component in enumerate(self.state_components):
                    state_derivatives[component] = d_target_d_state[comp_idx] / constraint.sf

            else:
                # 1/sf for the matching component and 0 for the rest.
                for component in self.state_components:
                    state_derivatives[component] = (1.0 / constraint.sf) if component == constraint.state_component else 0

        return

    def _compute_spherical_derivatives(self, derivatives):
        """
        Derivatives of the direction cosines with respect to the burn angles.

        Only maneuvers carrying a ``ra`` or ``dec`` decision variable are
        visited. Time variables have no spherical link and are skipped.

        Parameters
        ----------
        derivatives : dict
            Accumulator, modified in place.
        """
        for dv in self.decision_variables:
            if dv.variable_name not in ("ra", "dec"):
                continue

            maneuver = dv.maneuver
            maneuver_derivatives = derivatives.setdefault(maneuver, {})

            if dv.variable_name == "dec":
                self._compute_declination_derivatives(maneuver_derivatives, maneuver)
            else:
                self._compute_right_ascension_derivatives(maneuver_derivatives, maneuver)

        return

    def _compute_declination_derivatives(self, maneuver_derivatives, maneuver):
        """
        Partials of the unit direction vector with respect to declination.

        For the usual spherical parameterization

        .. math::

            u = (\\cos\\delta\\cos\\alpha,\\; \\cos\\delta\\sin\\alpha,\\;
                 \\sin\\delta)

        the declination derivative is
        ``(-sin d cos a, -sin d sin a, cos d)``, times a degrees to radians
        factor because the decision variable is held in degrees.

        Parameters
        ----------
        maneuver_derivatives : dict
            The ``derivatives[maneuver]`` sub-dictionary, modified in place.
        maneuver : Maneuver
            Supplies the current ``ra`` and ``dec``, both in degrees.
        """
        # The decision variable is in degrees, the trig is in radians.
        deg_to_rad = np.pi / 180.0

        dec = np.deg2rad(maneuver.dec.values)
        ra = np.deg2rad(maneuver.ra.values)

        cos_dec = np.cos(dec)
        sin_dec = np.sin(dec)
        cos_ra = np.cos(ra)
        sin_ra = np.sin(ra)

        d_u_d_dec = {"ux": -sin_dec * cos_ra * deg_to_rad, "uy": -sin_dec * sin_ra * deg_to_rad, "uz": cos_dec * deg_to_rad}

        for component, value in d_u_d_dec.items():
            component_derivatives = maneuver_derivatives.setdefault(component, {})
            inner_derivatives = component_derivatives.setdefault(maneuver, {})
            inner_derivatives["dec"] = value

    def _compute_right_ascension_derivatives(self, maneuver_derivatives, maneuver):
        """
        Partials of the unit direction vector with respect to right ascension.

        Differentiating the same parameterization with respect to
        :math:`\\alpha` gives ``(-cos d sin a, cos d cos a, 0)``, times the
        degrees to radians factor. The ``uz`` entry is identically zero
        because right ascension is a rotation about the z axis.

        Parameters
        ----------
        maneuver_derivatives : dict
            The ``derivatives[maneuver]`` sub-dictionary, modified in place.
        maneuver : Maneuver
            Supplies the current ``ra`` and ``dec``, both in degrees.
        """
        # The decision variable is in degrees, the trig is in radians.
        deg_to_rad = np.pi / 180.0

        dec = np.deg2rad(maneuver.dec.values)
        ra = np.deg2rad(maneuver.ra.values)

        cos_dec = np.cos(dec)
        sin_ra = np.sin(ra)
        cos_ra = np.cos(ra)

        d_u_d_ra = {"ux": -cos_dec * sin_ra * deg_to_rad, "uy": cos_dec * cos_ra * deg_to_rad, "uz": 0}

        for component, value in d_u_d_ra.items():
            component_derivatives = maneuver_derivatives.setdefault(component, {})
            inner_derivatives = component_derivatives.setdefault(maneuver, {})
            inner_derivatives["ra"] = value

    def _compute_scale_factor_derivatives(self, derivatives):
        """
        Derivative of each physical variable with respect to its scaled form.

        IPOPT works with scaled decision variables. Converting a derivative
        taken in physical units back to the optimizer's units is a multiply by
        the variable's scale factor, which is what this records.

        Applies to every decision variable, direction and timing alike.

        Parameters
        ----------
        derivatives : dict
            Accumulator, modified in place. Written under
            ``derivatives[maneuver][dv.variable_name][dv]``.

        Notes
        -----
        The inner dict is keyed by the decision variable object as well as
        the variable name, since one maneuver can hold several variables of
        the same type.
        """
        for dv in self.decision_variables:
            maneuver = dv.maneuver
            maneuver_derivatives = derivatives.setdefault(maneuver, {})
            variable_derivatives = maneuver_derivatives.setdefault(dv.variable_name, {})
            variable_derivatives[dv] = dv.sf

    def _compute_constraint_dv_derivatives(self, derivatives):
        """
        Multiply the chain together, one entry per constraint and variable.

        This is where the four links meet. Every entry is written, including
        the zeros, so the lookup in ``build_all_derivatives`` never misses.

        Parameters
        ----------
        derivatives : dict
            The accumulator, already populated by the four ``compute_*``
            methods above. Modified in place and returned.

        Returns
        -------
        dict
            The same dictionary, with ``derivatives[constraint][dv]`` filled in.

        Notes
        -----
        Link 4 is one-hot for a raw Cartesian-component constraint and dense
        across all six components for a B-plane constraint, so this method
        always sums the product of Link 4 and Link 3 over every state
        component rather than reading a single named one. For a one-hot row
        this reduces to exactly the old single-component lookup, since every
        other component contributes zero.

        Within that sum, a component is skipped, rather than contributing a
        computed value, in three situations: the constrained component has no
        partials recorded; the maneuver has no partials recorded for that
        component; or, for timing variables, the specific time variable is
        missing from the recorded partials. Each means something upstream
        declined to produce a partial, most often because
        ``_build_variable_map`` filtered it out, and is equivalent to that
        component contributing zero.

        A whole entry is set to zero outright, without summing anything, when
        the maneuver starts after the constraint epoch: a later maneuver
        cannot influence a state that has already been reached, regardless of
        what Link 4 looks like.

        Direction variables chain through all three direction cosines, since
        moving one angle moves all of ``ux``, ``uy`` and ``uz``. Timing
        variables multiply a single partial, since they act on the state
        directly.
        """
        for constraint in self.constraints:
            state = constraint.state
            epoch = state.epoch
            constraint_derivatives = derivatives.setdefault(constraint, {})

            for dv in self.decision_variables:
                maneuver = dv.maneuver

                # A maneuver that starts after the constraint epoch cannot influence it.
                if float(np.asarray(maneuver.start_time.times.values).reshape(-1)[0]) > epoch:
                    constraint_derivatives[dv] = 0
                    continue

                # Link 1: decision variable scale factor.
                d_physical_d_scaled = derivatives[maneuver][dv.variable_name][dv]

                # Sum over all six state components.
                total = 0

                if dv.variable_name in ("ra", "dec"):
                    for component in self.state_components:
                        # Link 4: constraint-to-state derivative for this component.
                        d_con_d_state = derivatives[constraint][state][component]

                        # Skip components Link 3 recorded nothing for.
                        if component not in derivatives[state] or maneuver not in derivatives[state][component]:
                            continue

                        # Link 3: state sensitivity to each direction cosine.
                        d_state_d_ux = derivatives[state][component][maneuver]["ux"]
                        d_state_d_uy = derivatives[state][component][maneuver]["uy"]
                        d_state_d_uz = derivatives[state][component][maneuver]["uz"]

                        # Link 2: direction cosine sensitivity to this angle.
                        d_ux_d_angle = derivatives[maneuver]["ux"][maneuver][dv.variable_name]
                        d_uy_d_angle = derivatives[maneuver]["uy"][maneuver][dv.variable_name]
                        d_uz_d_angle = derivatives[maneuver]["uz"][maneuver][dv.variable_name]

                        total += d_con_d_state * (d_state_d_ux * d_ux_d_angle + d_state_d_uy * d_uy_d_angle + d_state_d_uz * d_uz_d_angle)

                    constraint_derivatives[dv] = d_physical_d_scaled * total

                elif dv.variable_name in ("start_time", "end_time"):
                    for component in self.state_components:
                        # Link 4: constraint-to-state derivative for this component.
                        d_con_d_state = derivatives[constraint][state][component]

                        # Skip components Link 3 recorded nothing for.
                        if component not in derivatives[state] or maneuver not in derivatives[state][component]:
                            continue

                        # Skip if the specific time variable has no partial recorded.
                        if dv.variable_name not in derivatives[state][component][maneuver]:
                            continue

                        # Link 3: state sensitivity to the burn boundary time.
                        d_state_d_time = derivatives[state][component][maneuver][dv.variable_name]

                        total += d_con_d_state * d_state_d_time

                    # No spherical link for time variables.
                    constraint_derivatives[dv] = d_physical_d_scaled * total

                else:
                    # Unrecognized variable kind: write zero so the lookup does not miss.
                    constraint_derivatives[dv] = 0

        return derivatives

    # ------------------------------------------------------------------
    # Jacobian assembly
    # ------------------------------------------------------------------

    def build_all_derivatives(self, constraints, constraint_vector, decision_variables, mission, maneuvers, finite_burn_names):
        """
        Build the full Jacobian, flattened to the sparsity pattern.

        Runs the whole chain in dependency order and returns the values IPOPT
        expects, one per nonzero entry, in the same order as ``self.jac_rows``
        and ``self.jac_cols``.

        Parameters
        ----------
        constraints : list[Constraint]
            Constraints, one per row. Replaces ``self.constraints``.
        constraint_vector : ConstraintVector
            Supplies ``find_dependent_maneuvers`` for the sparsity pattern.
        decision_variables : list[DecisionVariable]
            Decision variables, in column order.
        mission : MissionSequence
            The propagated mission.
        maneuvers : list[Maneuver]
            Maneuvers in the mission, in time order.
        finite_burn_names : list[str]
            Segment names to treat as finite burns.

        Returns
        -------
        derivatives : dict
            The full accumulator, kept for inspection and debugging.
        jacobian_values : list[float]
            Jacobian values, one per nonzero, ordered to match ``self.jac_rows``
            and ``self.jac_cols``.

        Notes
        -----
        The sparsity pattern is built once and reused. It depends on which
        maneuvers precede each constraint epoch, which does not change during
        a solve, so recomputing it every iteration would be wasted work.
        """
        self.constraints = constraints
        derivatives = {}

        # Build the sparsity pattern once, on the first call, then reuse.
        if self.jac_rows is None or not self.jac_rows:
            self.build_jacobian_sparsity(constraints, maneuvers, constraint_vector)

        state_partials, finite_burn_models, control_state_names = self._compute_state_partials(
            mission, maneuvers, finite_burn_names, segment_level=True, partial_burn=True)

        partial_ownership = self._build_variable_map(finite_burn_models, state_partials, mission, decision_variables)

        # Link 3: sample state partials at each constraint epoch.
        self._compute_state_control_derivatives(derivatives, state_partials, partial_ownership, mission)

        # Link 4: constraint-to-state derivative (1 / sf on the matching component).
        self._compute_constraint_state_derivatives(derivatives)

        # Link 2: direction cosine partials with respect to ra and dec.
        self._compute_spherical_derivatives(derivatives)

        # Link 1: decision variable scale factors.
        self._compute_scale_factor_derivatives(derivatives)

        # Multiply the four links together, entry by entry, into derivatives[constraint][dv].
        self._compute_constraint_dv_derivatives(derivatives)

        # Flatten to a list ordered by the sparsity pattern.
        jacobian_values = []
        for row_idx, col_idx in zip(self.jac_rows, self.jac_cols):
            constraint = constraints[row_idx]
            dv = decision_variables[col_idx]
            jacobian_values.append(derivatives[constraint][dv])

        return derivatives, jacobian_values
