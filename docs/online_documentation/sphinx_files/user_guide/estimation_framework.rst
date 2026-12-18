.. SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
.. SPDX-License-Identifier: ISC

.. meta::
    :description lang=en:
        The Scarabaeus estimation framework: filters, iteration and convergence, process noise, consider parameters, editing and multi-arc OD.
    :keywords:
        Scarabaeus, orbit determination, Kalman filter, SRIF, batch least squares, process noise, multi-arc

.. _estimation-framework:

.. create a gold color role
.. raw:: html

    <style> .gold {color:rgb(207 184 124)} </style>

.. role:: gold

============================
:gold:`Estimation Framework`
============================
Last revised by G. Fereoli on 2026 DEC 07

Every Scarabaeus filter solves the same linearised problem. The reference trajectory
:math:`X^*(t)` is propagated with its STM, and the filter estimates the deviation
:math:`x = X - X^*` from the residuals :math:`y = O - C`:

.. math::

    y_k = \tilde{H}_k\,\Phi(t_k, t_0)\,x_0 + \epsilon_k ,
    \qquad
    J = \sum_k \epsilon_k^T R_k^{-1} \epsilon_k
        + (x_0 - \bar{x}_0)^T \bar{P}_0^{-1} (x_0 - \bar{x}_0) .

``fit`` adds the estimated deviation to the reference, propagates the new reference,
and repeats until the deviation or the cost stops changing. The
:ref:`Dynamics <dynamics-concepts>` page covers the reference and its STM, and the
:ref:`Measurement Framework <measurements-framework>` page covers :math:`O - C` and
:math:`\tilde{H}`.

Filters
-------
All filters derive from :class:`~scarabaeus.FilterOD` and share the same constructor,
``fit`` method and :class:`~scarabaeus.SolutionOD` output.

.. list-table::
   :header-rows: 1
   :widths: 14 30 56

   * - Filter
     - Form
     - Use it for
   * - :class:`~scarabaeus.LKF`
     - Sequential, covariance
     - Process noise; RTS smoothing. A consider analysis uses the Schmidt gain
       with a Joseph update.
   * - :class:`~scarabaeus.SRIF`
     - Sequential, square-root information
     - Same capabilities as the LKF, with better numerical conditioning. Prefer it
       for long arcs or poorly conditioned problems.
   * - :class:`~scarabaeus.LSB`
     - Batch, normal equations
     - Short arcs with deterministic dynamics. No process noise and no smoother.
   * - :class:`~scarabaeus.SRIFB`
     - Batch, square-root information
     - The batch problem solved through QR factorisation.
   * - :class:`~scarabaeus.CustomFilter`
     - User-supplied
     - Your own estimator (UKF, particle, mixture, ...) running on the Scarabaeus
       reference, residuals, partials and STMs.

Setting up a run
----------------
.. code-block:: python

    P0 = scb.CovarianceMatrix([scb.ArrayWUnits(3.0, km)] * 3
                              + [scb.ArrayWUnits(3e-3, km / sec)] * 3,
                              t0, from_list=True)                 # sigmas
    # SNC: spectral density of the unmodelled acceleration, of dimension
    # length²/time³ (sigmas of length/time^1.5)
    Q = scb.CovarianceMatrix([scb.ArrayWUnits(1e-9, km * sec**-1.5)] * 3,
                             t0, frame="RTN", from_list=True)
    settings = scb.FilterSettings(
        initial_covariance=P0,
        process_noise=scb.ProcessNoiseSettings(type="SNC", Q_cont=Q),
        output=scb.OutputSettings(metadata={"filter": "SRIF-SNC"}),
    )
    meas = scb.MeasurementSpec.many(
        scb.MeasurementSpec(model=range_gs1, observed_meas=obs_range, dataset_name="GS1 Range"),
        scb.MeasurementSpec(model=doppler_gs1, observed_meas=obs_dop, dataset_name="GS1 Doppler"),
    )
    srif = scb.SRIF(propagator=prop, settings=settings, measurements=meas,
                    traj_name="ref.bsp", traj_dir="kernels")
    solution, n_iters, converged = srif.fit(max_iterations=10, if_sequential_smooth=True)

``propagator`` can also be a :class:`~scarabaeus.MissionSequence`. In that case the
filter estimates every leg and carries the covariance across burns and nodes.

Convergence and iteration control
---------------------------------
``fit`` applies two tests: the RMS of the state deviation against
``convergence_threshold``, and the relative change of the normalised cost :math:`J/n`
against ``convergence_threshold_cost``. ``convergence_criterion`` combines them:

- ``"any"`` (default): either test passes.
- ``"deviation"``: the deviation test only.
- ``"cost"``: the cost test only. Use it for weakly observable problems, where the
  deviation keeps wandering along unobservable directions.
- ``"both"``: both tests pass.

``callback(filter, iteration, solution)`` runs after each iteration. Use it to
reweight or edit the data, for example with
``filt.set_measurement_sigmas({"GS1 Range": scb.ArrayWUnits(5.0, m)})``.

Process noise
-------------
Process noise is accepted by the sequential filters only. Pass one
:class:`~scarabaeus.ProcessNoiseSettings`, or a list with one entry per propagated body
(``body=``).

- ``"SNC"``: a white unmodelled acceleration. ``Q_cont`` is its power spectral density
  :math:`Q_c`, of dimension length²/time³ (sigmas of length/time\ :sup:`1.5`). Over an
  interval :math:`\Delta t` the position and velocity receive

  .. math::

      Q_k = \begin{bmatrix} \Delta t^3/3 & \Delta t^2/2 \\
                             \Delta t^2/2 & \Delta t \end{bmatrix} \otimes Q_c .

- ``"DMC"``: a first-order Gauss–Markov acceleration ``a_fogm`` in the state,
  :math:`\dot{\mathbf{w}} = -\mathbf{B}\,\mathbf{w} + \mathbf{u}`. ``Q_cont`` is the
  power spectral density :math:`Q_u` of the white noise :math:`\mathbf{u}` driving it,
  of dimension length²/time⁵ (sigmas of length/time\ :sup:`2.5`). It reaches the
  acceleration, velocity and position through the Gauss–Markov dynamics, integrated
  exactly over each interval; on the acceleration alone it adds
  :math:`Q_{u,ij}\,(1 - e^{-(\beta_i + \beta_j)\Delta t})/(\beta_i + \beta_j)`.
  The decay rates :math:`\mathbf{B} = \mathrm{diag}(\beta)` come from the dynamics:
  the ``beta_fogm`` state, or ``fogm_beta`` of the force model, an ArrayWUnits of
  dimension 1/time. One of the two is required, as the model has no default rate. A
  ``beta=`` given in the settings has the same form and must match them.

Both are integrated exactly over each interval of the filter timeline, so the noise
does not depend on how often the data come. Every input is an ArrayWUnits, in any units
of the right dimension; a wrong dimension raises
:class:`~scarabaeus.ProcessNoise.CovarianceUnitsError`.

``Q_cont`` may be given in a frame other than the one the trajectory is integrated
in. Its ``frame`` is ``"RTN"``, or any SPICE frame, inertial (``"J2000"``, the
default, or ``"ECLIPJ2000"``) or body-fixed (``"IAU_MARS"``). At the middle of each
interval the filter rotates it into the propagation frame, :math:`R\,Q\,R^T`; on a
:class:`~scarabaeus.MissionSequence`, into the frame of the leg the interval lies on.
RTN is not a SPICE frame: its axes come from the reference position and velocity, so
they are rebuilt at every iteration. A body-fixed frame needs its PCK loaded. For DMC
the density is then taken into the frame of the Gauss–Markov acceleration
(``fogm_frame``), which may differ from that of the noise.
``max_interval``, a time as an ArrayWUnits, caps how much noise accumulates across a
data gap.

A ``piecewise_first_order_gauss_markov`` acceleration is not driven by process noise.
Each batch :math:`\mathbf{a}_k` is an estimated parameter that decays over its own
window, :math:`\dot{\mathbf{a}}_k = -\beta_k\,\mathbf{a}_k`; outside its window a
batch neither acts nor decays. The decay rates are read from the static state entry
``beta_pfogm`` (one per axis and batch, stacked as ``a_pfogm``), which can be
estimated, or else from ``pfogm_beta`` of the force model (an ArrayWUnits of
dimension 1/time). The batches are independent a priori: give each its own variance
in a diagonal a-priori covariance.

Consider parameters and covariance analysis
-------------------------------------------
A component declared with ``estimation="considered"`` is not corrected. Its a-priori
uncertainty is still mapped into the estimated states through the sensitivity matrix,
in every filter. With ``covariance_analysis=True`` in :class:`~scarabaeus.FilterSettings`,
the filter makes one pass with no state update. It returns the formal covariance
that a given tracking schedule would deliver, so the observations only need to supply
epochs.

Data handling
-------------
- **Editing** (``editing_method``): ``"chi2"``, ``"lasso"`` and ``"kurtosis"`` act per
  dataset, and their ``*_all`` variants act on all data together. ``"date_range"`` and
  ``"interactive_date_range"`` remove time windows. ``editing_datasets`` and
  ``editing_kwargs`` restrict and tune the editing.
- **Weights**: ``measurement_sigmas`` in the settings, or ``set_measurement_sigmas``
  between iterations.
- **Outputs**: :class:`~scarabaeus.OutputSettings` selects which histories are kept
  (pre- and post-fit residuals, covariance, consider covariance, gains, NIS) and where
  the solution and data files are written.
- **Observability**: ``filter.observability_test()`` returns the information matrix
  :math:`\Lambda = \sum_k (H_k\Phi_{k,0})^T R_k^{-1} (H_k\Phi_{k,0})` and the stacked
  observability matrix, before any data is fitted.

.. _multi-arc-estimation:

Multi-arc estimation
--------------------
:class:`~scarabaeus.MultiFilterOD` estimates several arcs together. Each arc is its own
filter, of any type, with its own propagator, data and local states (its initial state,
biases, empirical accelerations), and the arcs share global parameters (a GM, a gravity
field, an SRP coefficient). The problem solved is the one a single batch filter over
every arc would solve:

.. code-block:: python

    multi = scb.MultiFilterOD([srif_arc1, srif_arc2, lsb_arc3],
                              global_param_names=["gm"],
                              global_apriori_cov=P_global)
    solutions = multi.fit(max_outer_iters=5, max_inner_iters=10)
    x_G = solutions[0].multi_arc_global["x_G"]

Each arc follows its own spacecraft body (its own SPICE ID), since the arcs'
trajectories are written to SPICE side by side.

**Normal equations of one arc.** Arc :math:`i` is linearized about its reference, with
local states :math:`\mathbf{a}_i` and global parameters :math:`\mathbf{g}`. Its data give
the normal equations

.. math::

    N_i \, \delta\mathbf{x}_i = \mathbf{b}_i, \qquad
    \delta\mathbf{x}_i = \begin{bmatrix} \delta\mathbf{a}_i \\ \delta\mathbf{g}_i \end{bmatrix},

at the arc's initial epoch :math:`t_0`. The arc filter does not return them: it
returns its posterior, which also holds its prior. With :math:`\bar{P}_i` the a priori
covariance and :math:`\delta\bar{\mathbf{x}}_i` the a priori state minus the reference,

.. math::

    P_{0,i}^{-1} = N_i + \bar{P}_i^{-1}, \qquad
    P_{0,i}^{-1}\,\delta\mathbf{x}_{0,i} = \mathbf{b}_i + \bar{P}_i^{-1}\,\delta\bar{\mathbf{x}}_i .

The posterior is read from the row the arc correction uses: the first smoothed epoch,
or the last filtered epoch :math:`t_r` mapped back with
:math:`M = \Phi(t_0)\,\Phi(t_r)^{-1}`. An arc with process noise needs the smoothed row
(``if_sequential_smooth=True``) for this to be exact.

Every arc carries a prior on the global parameters, and it is the same information
each time: summed over the arcs it would count once per arc. With
``subtract_arc_priors=True`` (the default) its marginal, the information
:math:`J_{g,i} = (\bar{P}_{i,gg})^{-1}` on the global block, is removed from both sides,

.. math::

    N_i = P_{0,i}^{-1} - J_{g,i}, \qquad
    \mathbf{b}_i = P_{0,i}^{-1}\,\delta\mathbf{x}_{0,i} - J_{g,i}\,\delta\bar{\mathbf{g}}_i ,

which leaves the arc's data and its prior on the local states given the global ones.
Both sides matter: removing the prior's information but not its right-hand side would
leave the prior's pull in every arc's estimate. The prior on the global parameters then
enters once, with covariance ``global_apriori_cov`` and mean ``global_apriori_state``;
both default to the arcs' own, which must then be the same in every arc.

**Joint solution.** The arcs' references may hold different values
:math:`\mathbf{g}_i^*` of the global parameters, so the global unknown is taken about a
common reference :math:`\bar{\mathbf{g}}`: :math:`\mathbf{y} = \mathbf{g} - \bar{\mathbf{g}}`
and :math:`\delta\mathbf{g}_i = \mathbf{y} + \bar{\mathbf{g}} - \mathbf{g}_i^*`. With the
prior :math:`(\mathbf{g}_0, P_g)` the joint normal equations in
:math:`\mathbf{u} = [\delta\mathbf{a}_1, \dots, \delta\mathbf{a}_n, \mathbf{y}]` are
block-arrow,

.. math::

    \begin{bmatrix}
        N_{a,1}    &        &            & N_{ag,1} \\
                   & \ddots &            & \vdots   \\
                   &        & N_{a,n}    & N_{ag,n} \\
        N_{ag,1}^T & \cdots & N_{ag,n}^T & P_g^{-1} + \sum_i N_{g,i}
    \end{bmatrix}
    \mathbf{u}
    =
    \begin{bmatrix}
        \mathbf{b}_{a,1} + N_{ag,1}\,(\mathbf{g}_1^* - \bar{\mathbf{g}}) \\
        \vdots \\
        \mathbf{b}_{a,n} + N_{ag,n}\,(\mathbf{g}_n^* - \bar{\mathbf{g}}) \\
        P_g^{-1}(\mathbf{g}_0 - \bar{\mathbf{g}})
        + \sum_i \big( \mathbf{b}_{g,i} + N_{g,i}\,(\mathbf{g}_i^* - \bar{\mathbf{g}}) \big)
    \end{bmatrix} .

Eliminating the local blocks arc by arc (Schur complement, as in French et al. and
NAPEOS) reduces them to the global parameters,

.. math::

    \Big( P_g^{-1} + \sum_i \tilde{N}_{g,i} \Big)\,\mathbf{y}
    = P_g^{-1}(\mathbf{g}_0 - \bar{\mathbf{g}})
      + \sum_i \Big( \tilde{\mathbf{b}}_{g,i}
                     + \tilde{N}_{g,i}\,(\mathbf{g}_i^* - \bar{\mathbf{g}}) \Big),

    \tilde{N}_{g,i} = N_{g,i} - N_{ag,i}^T N_{a,i}^{-1} N_{ag,i}, \qquad
    \tilde{\mathbf{b}}_{g,i} = \mathbf{b}_{g,i} - N_{ag,i}^T N_{a,i}^{-1} \mathbf{b}_{a,i},

and each arc's local correction and covariance follow by back-substitution:

.. math::

    \delta\mathbf{a}_i = N_{a,i}^{-1}\big(\mathbf{b}_{a,i} - N_{ag,i}\,\delta\mathbf{g}_i\big),
    \qquad
    P_{a,i} = N_{a,i}^{-1} + N_{a,i}^{-1} N_{ag,i}\, P_G\, N_{ag,i}^T\, N_{a,i}^{-1} .

The shift of each arc is about its reference :math:`\mathbf{g}_i^*`, not about its own
estimate, which already holds :math:`\delta\mathbf{g}_i`. ``MultiFilterOD`` solves the
joint normal equations directly. That gives the same solution, and it also holds the
continuity constraints below, which couple the local blocks of consecutive arcs.

**Constrained multi-arc.** Consecutive arcs can be tied by the continuity of the
spacecraft state (Alessi et al., 2012). The position and velocity of arc :math:`i`,
propagated to an epoch :math:`t_c`, must match those of arc :math:`j = i + 1` within a
given uncertainty:

.. math::

    X_i(t_c) - X_j(t_c) = \boldsymbol{\epsilon}, \qquad
    \boldsymbol{\epsilon} \sim N(0, \Sigma_c), \qquad
    \delta X_i(t_c) = \Phi_i(t_c)\,\Phi_i(t_0)^{-1}\,\delta\mathbf{x}_i .

Each pair adds one pseudo-observation, with weight :math:`\Sigma_c^{-1}`, to the joint
normal equations. Small sigmas make the arcs one trajectory: in the limit, a single arc
over the whole span. Large sigmas leave them independent. The sigmas also absorb what
the arcs do not model between them, and a pair across a maneuver that neither arc
models is left free (``None``). The epoch defaults to the later arc's initial epoch,
which the earlier arc's ``tspan`` must then reach (its data may stop earlier). Both
arcs must propagate in the same frame, about the same origin.

.. code-block:: python

    # Arc 1 propagated to arc 2's initial epoch, arc 2 to arc 3's
    multi = scb.MultiFilterOD(
        [srif_arc1, srif_arc2, srif_arc3], global_param_names=["gm"],
        continuity_sigma=(scb.ArrayWUnits(0.01, km), scb.ArrayWUnits(1e-6, km / sec)),
    )

**Outer iterations.** The arcs are nonlinear, so the joint solution is iterated. The
first outer iteration fits every arc to convergence on its own (``max_inner_iters``),
which brings it near its own solution. The joint solution then moves every arc's
reference, local states and global parameters both, and each later outer iteration runs
one pass of every arc at that reference: more passes would take the arc back to its own
solution. This is a Gauss-Newton iteration of the joint problem. Each arc's a priori
state stays where it was while its reference moves, as between the iterations of a
single filter. The loop stops when the joint correction (local states, and global
parameters relative to their size) falls below ``convergence_threshold``, or when the
arcs' pre-fit cost stops changing.

Each returned :class:`~scarabaeus.SolutionOD` is its arc's last pass, on the joint
reference. ``multi_arc_global`` holds the joint estimate and covariance of the global
parameters (``x_G``, ``P_G``), each arc's joint local covariance, and, per constrained
pair, the epoch and the position and velocity mismatch the solution leaves.

The *Multi-Arc Orbit Determination* tutorial in :ref:`Examples <examples>` runs two arcs
sharing a GM, free and constrained, checks the tight-constraint limit against a single
filter over both arcs, and sweeps the continuity sigma between the two.

See also
--------
- :ref:`Solution Mapping and Analysis <solution-mapping-analysis>`: what to do with the
  returned :class:`~scarabaeus.SolutionOD`.
- The *Ideal MSR Sequential OD*, *Ideal MSR Batch OD* and *Real MSR* tutorials in
  :ref:`Examples <examples>`.
