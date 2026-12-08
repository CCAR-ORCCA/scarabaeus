.. SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
.. SPDX-License-Identifier: ISC

.. meta::
    :description lang=en:
        How Scarabaeus retargets finite burns with IPOPT: decision variables, constraints, the STM-based Jacobian and reading the solution.
    :keywords:
        Scarabaeus, trajectory optimization, finite burn, targeting, IPOPT, B-plane, nonlinear programming

.. _trajectory-optimization:

.. create a gold color role
.. raw:: html

    <style> .gold {color:rgb(207 184 124)} </style>

.. role:: gold

===============================
:gold:`Trajectory Optimization`
===============================
Last revised by G. Fereoli on 2026 NOV 03

Scarabaeus retargets finite burns by solving a nonlinear program with
`IPOPT <https://coin-or.github.io/Ipopt/>`__. The decision variables :math:`p` are the
pointing and timing of the burns. The constraints :math:`c(p)` are state or B-plane
targets at given epochs. The cost is the total burn time:

.. math::

    \min_{p} \; \sum_j \left(t_{e,j} - t_{s,j}\right)
    \qquad \text{subject to} \qquad
    c_L \le c(p) \le c_U , \qquad p_L \le p \le p_U .

Every evaluation re-propagates the :class:`~scarabaeus.MissionSequence` with the new
burns. The constraint Jacobian comes from the STMs of that propagation, so the solve
takes no finite differences. The classes live in ``scarabaeus.guidance`` and are also
reachable as ``scb.<Name>``. The solver needs the optional ``ipopt`` extra, see
:doc:`Installation <install>`.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Class
     - Role
   * - :class:`~scarabaeus.Maneuver`
     - One finite burn: thrust, mass flow, pointing (``ra``, ``dec``) and its start
       and end epochs
   * - :class:`~scarabaeus.DecisionVector`
     - Builds the decision variables from a config. Gives IPOPT ``x0`` and the
       bounds, and turns each new ``x`` back into maneuvers
   * - :class:`~scarabaeus.ConstraintVector`
     - Builds the constraints from a config. Gives IPOPT the residuals and their bounds
   * - :class:`~scarabaeus.TrajectoryOptProblem`
     - The object handed to cyipopt. Builds the objective and the Jacobian, and
       re-propagates the mission for each new ``x``
   * - :class:`~scarabaeus.SolutionMV`
     - Reads the result: best iterate, report tables, solved maneuvers, spec file

Setting up the mission
----------------------
Each burn is its own leg, with a :class:`~scarabaeus.ForceModelTranslation` built with
``finite_burn=True`` and the burn's :class:`~scarabaeus.Maneuver`. After position and
velocity, the leg's state carries the thrust direction ``u_vec`` (dynamic) and one
``k_thrust*`` scale (static). Their STM columns give the pointing partials and the
mass term of the timing partials, and every burn leg must carry a ``k_thrust*``. Only
the first leg needs a real initial state. Later legs take NaN states that are filled
from the leg before.

.. code-block:: python

    tcm = scb.Maneuver()
    tcm.ra, tcm.dec = scb.ArrayWUnits(200.0, deg), scb.ArrayWUnits(-35.0, deg)
    tcm.thrust      = scb.ArrayWUnits(1.0, N)
    tcm.mass_flow   = scb.ArrayWUnits(3.0e-4, kg / sec)
    tcm.start_time  = scb.EpochArray(t_start, "TDB")
    tcm.end_time    = scb.EpochArray(t_end, "TDB")

    nan3 = np.full(3, np.nan)                                 # filled from the previous leg
    u0 = scb.ArrayWFrame(tcm.get_u_vec(t_start), ECLIPJ2000)
    k0 = scb.ArrayWFrame(scb.ArrayWUnits(1, None), None)
    x_tcm = scb.StateArray(
        epoch=scb.EpochArray(np.full(1, np.nan), sys="TDB"), origin=sun,
        state=scb.StateDefinition.from_components([
            ("position",  3, "estimated", "dynamic", sc, scb.ArrayWFrame(nan3, km, ECLIPJ2000)),
            ("velocity",  3, "estimated", "dynamic", sc, scb.ArrayWFrame(nan3, km / sec, ECLIPJ2000)),
            ("u_vec",     3, "estimated", "dynamic", sc, u0),
            ("k_thrust1", 1, "estimated", "static",  sc, k0),
        ]))
    fm_tcm = scb.ForceModelTranslation(primary_body=sc, finite_burn=True, maneuver=tcm)
    prop_tcm = scb.Propagator(primary_body=sc, state_vector=x_tcm, tspan=tcm_epochs,
                              force_models=fm_tcm, base_frame=ECLIPJ2000)

    MS = scb.MissionSequence("venus_tcm")
    MS.addLeg("coast_0", prop=prop_coast)
    MS.addFiniteBurn("FiniteBurn_TCM", prop=prop_tcm)
    MS.addLeg("venus_approach", prop=prop_approach)              # origin=venus
    mission = scb.ScenarioSetup(MS)
    mission.propagate(verbose=False)

The problem takes the burn legs by name and by position in the sequence, in the order
of the maneuver list. A shared prefix such as ``FiniteBurn`` turns both into one filter
(see below). ``addFiniteBurn`` also inserts a ``"<name> Start Node"`` node before the
burn, which the filter must skip. A leg with a different ``origin`` switches the central
body, for example to the flyby planet before a B-plane target.

Decision variables
------------------
Each config entry names a maneuver (an index into the maneuver list), the variables to
free on it, and optionally their bounds:

.. code-block:: python

    dv = scb.DecisionVector([
        {"maneuver": 0, "vars": ["ra", "dec", "end_time"],
         "bounds": {"end_time": [-1799.0, 3600.0]}},              # s, relative
    ], [tcm])
    x0 = dv.get_initial_guess()
    lb, ub = dv.get_bounds()

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Variable
     - Bounds
   * - ``ra``, ``dec``
     - Absolute, in degrees. Default to the full sphere, :math:`[0, 360]` and
       :math:`[-90, 90]`. They need a constant pointing: a maneuver whose
       ``ux``/``uy``/``uz`` polynomials vary in time has no single angle, and raises
   * - ``start_time``, ``end_time``
     - Offsets in seconds from the current epoch, with no default. ``end_time`` is
       also clamped to at least ``min_burn_duration_s`` (60 s) after its start, and to
       at least ``min_coast_s`` (1 s) before the next burn starts

Each variable is scaled as :math:`x = (p - p_{mid})/s_f` with :math:`s_f` half the bound
range, so IPOPT sees every variable on :math:`[-1, 1]`. An ``"sf"`` key, a scalar or a
dict by variable, sets the scale instead. The variables are ordered maneuver by
maneuver, and this order is the Jacobian column order. The automatic clamp knows only
about the next burn, so bound ``end_time`` yourself when a fixed leg follows, such as
an origin switch.

Constraints
-----------
Each config entry is one epoch and the components targeted there:

.. code-block:: python

    cv = scb.ConstraintVector([
        {"epoch":   scb.EpochArray(flyby_et, sys="TDB"),
         "targets": {"bdott": scb.ArrayWUnits(15200.0, km),
                     "bdotr": scb.ArrayWUnits(4300.0, km),
                     "rdotv": scb.ArrayWUnits(0.0, km**2 / sec)},
         "type":    "equal",
         "gm":      scb.constants.VENUS.GM},
    ], [tcm], mission)
    cl, cu = cv.get_bounds()

- **Targets**: ``x``, ``y``, ``z`` (km) and ``vx``, ``vy``, ``vz`` (km/s) in the leg's
  frame; ``bdott`` and ``bdotr`` (km, need ``gm``); ``rdotv`` (km²/s). Targeting
  :math:`r \cdot v = 0` puts the epoch at closest approach.
- **Type**: ``"equal"``, ``"greater or equal"`` or ``"less or equal"``. The residual
  is :math:`r = s(t) - s_{target}`, bounded by :math:`[0, 0]`, :math:`[0, \infty)` or
  :math:`(-\infty, 0]`.
- **Scaling**: IPOPT sees :math:`r/s_f` with :math:`s_f` = ``acceptable_error`` /
  ``tolerance``. The defaults are 10 m, 1 mm/s and 1 mm (B-plane), with a tolerance of
  1e-7. A single ``acceptable_error`` applies to every component of its entry, so
  position and velocity targets at one epoch need a per-component dict or separate
  entries.
- **State lookup**: the state is interpolated from the trajectory, unless a stored
  sample lies within ``epoch_tol`` of the epoch.

Solving with IPOPT
------------------
.. code-block:: python

    names = mission.mission_sequence.names
    burn_names = [n for n in names if n.startswith("FiniteBurn") and "Start Node" not in n]
    burn_legs = [names.index(n) for n in burn_names]

    problem = scb.TrajectoryOptProblem(
        dv, mission, burn_legs, sc, cv, [tcm],
        cv.constraints, dv.decision_variables, list(cv.states_by_epoch.values()),
        [0],                                       # maneuvers with decision variables
        burn_names)
    nlp = cyipopt.Problem(n=dv.get_n_vars(), m=cv.get_n_constraints(),
                          problem_obj=problem, lb=lb, ub=ub, cl=cl, cu=cu)
    nlp.add_option("tol", 1e-4)
    nlp.add_option("bound_relax_factor", 0.0)
    nlp.add_option("mu_strategy", "adaptive")
    x_opt, info = nlp.solve(x0)

For each new ``x``, the problem unscales it, writes the values onto copies of the
maneuvers, re-propagates the mission and re-interpolates the constraint states. The
result is cached, so the objective, gradient, constraint and Jacobian callbacks of one
iterate share a single propagation. The objective is scaled by its initial value and
has a constant gradient: +1 for ``end_time``, -1 for ``start_time``, 0 for the angles.
No Hessian is supplied, so cyipopt runs IPOPT with its limited-memory approximation.
``bound_relax_factor = 0`` keeps IPOPT inside the variable bounds, so no iterate breaks
the burn-duration and burn-order clamps.

The Jacobian
------------
For a constraint epoch :math:`t_c` after a burn on :math:`[t_s, t_e]`:

.. math::

    \frac{\partial X(t_c)}{\partial \alpha} =
        \Phi(t_c, t_e)\,\Phi_{Xu}(t_e, t_s)\,\frac{\partial \hat{u}}{\partial \alpha} ,
    \qquad
    \frac{\partial X(t_c)}{\partial t_e} =
        \Phi(t_c, t_e) \begin{bmatrix} 0 \\ a_T(t_e) \end{bmatrix} ,
    \qquad
    \frac{\partial X(t_c)}{\partial t_s} =
        -\Phi(t_c, t_s) \begin{bmatrix} 0 \\ a_T(t_s) \end{bmatrix} ,

and likewise for :math:`\delta`. :math:`\Phi_{Xu}` is the ``u_vec`` block of the burn
leg's STM, :math:`a_T` the thrust acceleration, and :math:`\Phi(t_c, \cdot)` the chain
of the downstream legs' Cartesian STM blocks. Gravity cancels in the timing partials:
lengthening a burn swaps coast for thrust at the same point. A timing change also
moves the propellant left for the rest of the burn and every later one, and that term
is added through their
``k_thrust`` columns. B-plane rows are chained through the :class:`~scarabaeus.Bplane`
partials. A constraint depends only on burns that start at or before its epoch, so only
those entries are passed to IPOPT.

To check the partials, ``problem.derivative_check(x0)`` compares them against central
finite differences over a sweep of step sizes. The relative error against ``h`` should
form a U. A column that stays flat and high points to an error in the analytical chain.
Leave plenty of coast between the last burn and the constraint epoch when testing: with
little coast the true sensitivity is close to zero and the relative error means nothing.

Reading the result
------------------
IPOPT returns the point where it stopped, which is not always the most feasible one.
The ``intermediate`` callback records every iterate that lowers the constraint
violation, and warns when a variable sits on a bound.

.. code-block:: python

    best = scb.SolutionMV.best_record(problem)       # lowest constraint violation
    scb.SolutionMV.print_dvs(problem, best["x"])
    scb.SolutionMV.print_constraints(problem)

    traj = problem.evaluate_x(best["x"])             # re-propagated mission
    solved = dv.unpack_solution(best["x"])           # new Maneuver objects

``SolutionMV.write_maneuver_spec`` writes the solved burns in EMTG's
``mission_maneuver_spec`` format.

When there are more variables than constraints, many burn plans meet the targets, and
the objective picks the one with the shortest total burn. With as many variables as
constraints, the solution is the exact root.

See also
--------
- :ref:`Dynamics <dynamics-concepts>`: the finite-burn force model, mission sequences
  and the STMs used here.
- :ref:`Solution Mapping and Analysis <solution-mapping-analysis>`: B-plane parameters
  and targeting with impulsive corrections.
- The *Mission Sequence and Finite Burn* tutorial in :ref:`Examples <examples>`, and the
  ``advanced_FiniteBurn_Targeting`` notebook in ``tutorials/``: full-state targeting with
  three burns, and Venus B-plane targeting with one TCM.
