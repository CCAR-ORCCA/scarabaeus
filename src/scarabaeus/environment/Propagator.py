# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    constants,
    Units,
    Frame,
    EpochArray,
    Body,
    ForceModel,
    Spacecraft,
    ArrayWUnits,
    StateArray,
    SpiceManager,
    ArrayWFrame,
    StateDefinition,
    Maneuver,
    GroundStation,
    IAS15,
    ForceModelRotation,
    ForceModelTranslation,
    Maneuver,
)
from typing import Optional, Union, Sequence, Literal, Tuple, Iterable
import copy
import time
import scarabaeus.utils.NumpyWrapper as np
import numpy
import os
from scipy.integrate import solve_ivp

from tqdm import tqdm

from scarabaeus.utils.SCBPolynomial import SCBPolynomial
from scarabaeus.dynamics.DynamicalUtils import DynamicalUtils
from scarabaeus.utils.Verbosity import Verbosity
from scarabaeus.utils.Serialization import (
    owner_to_dict,
    owner_from_dict,
    dump as _dump_serialized,
    load as _load_serialized,
)

# ----------------------------#
#  Generate Units and Frames  #
# ----------------------------#

kg, km, sec, unitless = Units.get_units(["kg", "km", "sec", "unitless"])


J2000, ITRF93, ECLIPJ2000, IAUEARTH = Frame.generate_common_frames()


# -----------------------#
#    Class Definition   #
# -----------------------#
class Propagator:
    """ Scarabaeus interface to numerical propagation.

    This class integrates the equations of motion for a given state
    :math:`\\mathbf{x}` over a specified timespan:

    .. math::

        \\dot{\\mathbf{x}} = \\mathbf{f}(\\mathbf{x}, t),
        \\qquad
        \\mathbf{x} =
        \\begin{bmatrix}
            \\mathbf{r} \\\\ \\dot{\\mathbf{r}} \\\\ \\mathbf{p}
        \\end{bmatrix}

    where :math:`\\mathbf{r}` is position, :math:`\\dot{\\mathbf{r}}` is
    velocity, and :math:`\\mathbf{p}` are dynamic/static parameters.
    When ``propagate_STM=True`` the State Transition Matrix
    :math:`\\boldsymbol{\\Phi}` is propagated alongside the state via the
    variational equation:

    .. math::

        \\dot{\\boldsymbol{\\Phi}}(t, t_0) =
            \\mathbf{A}(t)\\,\\boldsymbol{\\Phi}(t, t_0),
        \\qquad
        \\boldsymbol{\\Phi}(t_0, t_0) = \\mathbf{I}

    where :math:`\\mathbf{A}(t) = \\partial\\mathbf{f}/\\partial\\mathbf{x}`
    is the Jacobian of the dynamics.

    With batch-grid parameters in the state (``a_pfogm``, ``beta_pfogm``,
    ``a_ppoly``), only the columns of the batch active on each arc are
    propagated next to the rest of the state, and of their rows only those of
    the dynamic states are integrated: the batch's own rows have a closed
    form. Static parameters are not integrated either: their rows stay those
    of the identity, and so do the columns of the ones no force reads
    (measurement biases, station coordinates), which are not stored at all.
    With either kind of parameter the STM history is kept in that factored
    form (:attr:`structured_STM`), whose memory and cost do not grow with the
    number of batches or of parameters outside the dynamics, and the full
    matrices are rebuilt on demand.

    Parameters
    ----------
    primary_body : Spacecraft
        Nominal "primary" object associated with the propagated state. Used for
        convenience and compatibility; individual force models may internally
        act on different objects or subsets of the state.
    state_vector : StateArray
        Initial state (position/velocity + parameters) at ``epoch = state_vector.epoch``.
    tspan : EpochArray or tuple of two EpochArrays
        Times at which the solution is requested. If given an EpochArray, solution
        will be computed at each time step. If given a tuple of two EpochArrays,
        solution will computed at time steps determined by the selected integrator.
    force_models : ForceModel or list[ForceModel]
        One or more pre-configured force model instances. Each will be
        initialized with the given ``state_vector`` and ``base_frame``.
        This argument is required in the current interface.
    base_frame : Frame, optional
        Frame in which dynamics are evaluated. Defaults to J2000 if ``None``.
    atol, rtol : float, optional
        Absolute/relative tolerances for the numerical integrator.
    max_step : float, optional
        Longest step, in seconds, that ``"DOP853"`` may take. Defaults to
        ``None``: no limit, so the integrator picks its steps from the
        tolerances alone.

        Output epochs are interpolated from the dense output of the steps that
        cover them, and those steps depend on where the propagation ends. So
        the same initial state can give slightly different states at the same
        epoch for different spans (e.g. a fraction of a mm to ~1 cm over a
        week of interplanetary cruise at the default tolerances). Capping the
        step at about the output spacing keeps those differences at the
        integrator's local error, at the cost of more steps. Not supported
        with ``integrator="IAS15"``.
    integrator : str, optional
        Integration scheme identifier (e.g. ``"DOP853"``).
    n_densifier : int, optional
        Number of sub-intervals each integration step is resampled into, using
        the integrator's dense output. Defaults to ``10``; pass ``1`` to get the
        solver's own steps without extra epochs.

        It applies only when ``tspan`` is a ``(t0, tf)`` tuple, because that is
        the case in which the output sits on the integrator's adaptive steps.
        Those steps grow long where the dynamics are quiet, and an SPK written
        on them leaves SPICE interpolating across wide gaps. The default puts
        nine extra epochs inside every step, so the output stays fine where the
        steps are short and coarse where they are long, without imposing one
        fixed interval over the whole arc. Note that it therefore returns about
        ten times as many epochs as the bare steps, which costs memory in the
        propagated states and STMs and size in any SPK written from them.

        The extra epochs come from the solver's interpolant, not from fresh
        integration: DOP853 carries a dedicated 7th-order dense output, so they
        cost no additional function evaluations beyond the ones ``dense_output``
        already requires. The densified grid is a superset of the undensified
        one. With any value, the solver's start-up steps and the clipped last
        step of every arc are first spread evenly over the step next to them:
        they can be microseconds long, and an SPK interpolating velocity across
        nodes that close turns position round-off into m/s errors. The arcs
        between batch boundaries of a piecewise model are joined the same way,
        with no extra epoch just before a boundary.

        An ``EpochArray`` tspan already names every output epoch, and
        ``integrator="IAS15"`` builds no interpolant, so neither can be
        densified. Leaving ``n_densifier`` at its default in those cases simply
        does nothing; asking for a value explicitly raises
        :class:`Propagator.DensifierGridError` or
        :class:`Propagator.DensifierIntegratorError`, rather than silently
        ignoring what was asked for.
    propagate_STM : bool, optional
        If True, propagate the state transition matrix. Not yet supported with
        ``integrator="IAS15"``, which integrates the state alone: that
        combination makes :meth:`propagate` raise
        :class:`Propagator.IAS15STMError`, so pass ``propagate_STM=False``.
    STM0 : np.ndarray, optional
        Initial STM. If None, identity is used.
    look_event : str, optional
        Placeholder for event handling (WIP).
    convert_to_original_frame : bool, optional
        If True, map results back to the original state frame after propagation.
    mass_is_variable : bool, optional
        If True, treat mass as a dynamic state (used with thrust models).
    display_progress : int, bool or None, optional
        Verbosity of propagate(), as in :class:`~scarabaeus.Verbosity`: 0
        prints nothing, 1 one line, 2 the banners and the progress bar
        (``False`` is 0, ``True`` 2). Defaults to ``None``, the library
        default (``scb.set_verbosity``).
    copy_force_models : bool, optional
        If True, creates deep copies of the provided force models to avoid side effects.
    backward : bool, optional
        If True, integrate backward in time. Defaults to ``False``.
    integration_centers : dict, optional
        Bodies to integrate relative to another propagated body, as
        ``{body: center}``; bodies or SPICE IDs are accepted on both sides.
        Both must have their position and velocity propagated, in the same
        units, and a center may itself be integrated relative to a third body.
        Defaults to ``None``: every body is integrated relative to the
        propagation origin.

        The state, its history and the STM stay referred to the propagation
        origin; only the coordinates handed to the integrator change. An
        orbiter a thousand km from a body a few AU from the origin carries a
        heliocentric position whose last bit is a few cm, about
        :math:`10^{-10}` of the orbit, and the forces of the nearby body inherit
        that rounding as noise. At tight tolerances the step-size control then
        chases the noise instead of the dynamics. Integrated relative to the
        nearby body, the orbit keeps its full precision: the relative position
        is carried as the integration variable, and the force models get the
        digits the heliocentric position cannot hold through a position
        residual in their state (see
        :meth:`~scarabaeus.DynamicModel._relative_position`).

        The STM is integrated in the same coordinates, rows and columns, and
        :attr:`integrated_STM` returns it as integrated. Its coupling block,
        the relative orbit's sensitivity to the center's initial state, is
        then a variable of the integration, driven by the tidal gradient of
        the distant bodies across the relative orbit, which the dynamics
        matrix evaluates without summing the center's attraction against its
        negative. Referred to the origin, as :attr:`STM` returns it, that block
        is the difference of two sensitivities that agree to a part in
        :math:`10^{12}`, so only :attr:`integrated_STM` keeps its digits.
        Likewise :attr:`integrated_state` returns the states as integrated,
        and an arc continuing another in the same coordinates starts from
        that arc's last state and STM through :attr:`integrated_state0` and
        :attr:`integrated_STM0`, without the round trip through the origin.

    See Also
    --------
    scarabaeus.StateArray : State vector consumed and produced by the propagator.
    scarabaeus.ForceModelTranslation : Translational force model aggregator.
    scarabaeus.ScenarioSetup : Multi-leg propagation driver that wraps Propagator.
    scarabaeus.MissionSequence : Ordered container of legs passed to ScenarioSetup.

    Notes
    -----
    **Typical usage sequence:**

    1. Construct a :class:`~scarabaeus.StateArray` (via :class:`~scarabaeus.StateDefinition`).
    2. Construct one or more :class:`~scarabaeus.ForceModel` instances
       (e.g. :class:`~scarabaeus.ForceModelTranslation`) configured for the relevant objects.
    3. Pass the model(s) to :class:`~scarabaeus.Propagator`, which will bind them to the
       provided state and frame via ``initialize_force_models``.

    - ``force_models`` may be a single instance or a list, enabling multi-object
      or multi-model configurations.
    - Each provided force model must implement:

      - ``initialize_force_models(state_vector, base_frame, t0)``
      - ``dynamics_mode_list`` (property)
      - the appropriate acceleration/partial APIs used by the propagator.
    - A Gauss-Markov acceleration (``a_fogm``, ``a_pfogm``) is not
      integrated: it decays in closed form, and so do its STM rows, including
      their partial by estimated decay rates (see :meth:`_fill_analytic`).
    """

    #: Sub-intervals each integration step is resampled into when the caller
    #: does not ask for a particular number. Chosen so that an SPK written from
    #: a (t0, tf) propagation has enough nodes for SPICE to interpolate between
    #: without the caller having to think about it.
    _DENSIFIER_DEFAULT = 10

    #: A solve's leading and trailing steps shorter than this fraction of
    #: their neighbour are spread over it before the output is densified (see
    #: :meth:`_even_out_end_steps`).
    _END_STEP_RATIO = 0.5

    #: Integrate and store the STM in factored form when the state has
    #: batch-grid or static parameters (see :attr:`structured_STM`). The dense
    #: form is the same matrices at the same epochs, n*n numbers each; it is
    #: kept for checking the factored one.
    _STRUCTURED_STM = True

    class StructuredSTMError(ValueError):
        """Raised when a state cannot be split as a :attr:`structured_STM`
        needs, e.g. a body integrated relative to a center outside its core."""

    class DensifierValueError(ValueError):
        """Raised when ``n_densifier`` is not a whole number of at least 1."""

    class DensifierIntegratorError(ValueError):
        """Raised when ``n_densifier`` > 1 is asked of an integrator that
        builds no dense output to resample from."""

    class DensifierGridError(ValueError):
        """Raised when ``n_densifier`` > 1 is combined with a tspan that
        already names every output epoch."""

    class IAS15STMError(NotImplementedError):
        """Raised when ``propagate_STM=True`` is combined with
        ``integrator="IAS15"``, which integrates the state alone."""

    class MissingScaleFactorModelError(ValueError):
        """Raised when the state holds a force-model scale factor
        (``eta_srp``, ``eta_thermal``, ``eta_antenna``, numbered or not) but
        no force model applies it, so it would be estimated with a zero
        partial."""

    class IntegrationCenterError(ValueError):
        """Raised when ``integration_centers`` names a body, or a center,
        whose position and velocity are not both propagated, or closes a
        cycle."""

    class DuplicateNumberedParameterError(ValueError):
        """Raised when the state holds two active numbered versions of one
        force-model parameter for the same owner (``eta_srp1`` and
        ``eta_srp2``): the force model reads a single one."""

    class MissingEvolutionModelError(ValueError):
        """Raised when a dynamic Gauss-Markov acceleration is in the state but
        its owner's force model does not enable the model that evolves it."""

    class ParameterUnitsError(ValueError):
        """Raised when a state component is given in units that cannot be
        converted to the ones the force models read it in
        (:meth:`~scarabaeus.StateDefinition.model_units`)."""

    class MissingForceModelError(ValueError):
        """Raised when a dynamic state component belongs to a body no force
        model propagates, such as a ground station's bias declared dynamic:
        nothing gives it a rate."""

    #: Scale factors in the state and the force-model modes that apply them.
    _SCALE_FACTOR_MODELS = {
        "eta_srp": ("CannonballSRP", "nPlateSRP"),
        "eta_thermal": ("ThermalRadiation",),
        "eta_antenna": ("AntennaRadiationPressure",),
    }

    #: Dynamic parameters evolved in closed form instead of integrated, by
    #: base name: the force-model mode whose ``_transition`` gives their
    #: decay, and the decay rates it reads.
    _ANALYTIC_MODELS = {
        "a_fogm": ("FirstOrderGaussMarkov", "beta_fogm"),
        "a_pfogm": ("PiecewiseFirstOrderGaussMarkov", "beta_pfogm"),
    }

    def __init__(
        self,
        primary_body: Spacecraft,
        state_vector: StateArray,
        tspan: EpochArray | Tuple[EpochArray, EpochArray],
        force_models: Union[ForceModel, Sequence[ForceModel]],
        base_frame: Optional[Frame] = None,
        atol: float = 2.220446049250313e-14,
        rtol: float = 2.220446049250313e-14,
        integrator: Literal["DOP853", "IAS15"] = "DOP853",
        n_densifier: int | None = None,
        propagate_STM: bool = True,
        STM0=None,
        look_event: Optional[str] = None,
        convert_to_original_frame: bool = False,
        mass_is_variable: bool = False,
        display_progress: int | bool | None = None,
        copy_force_models: bool = True,
        backward: bool = False,
        integration_centers: Optional[dict] = None,
        max_step: Optional[float] = None,
    ):
        # store base objects / copies
        self._primary_body = primary_body
        self._integration_centers = self._normalize_integration_centers(
            integration_centers
        )
        self._prop_origin = state_vector.origin

        self._full_state_vector_original_frames = copy.deepcopy(state_vector)
        self._full_state_vector = copy.deepcopy(state_vector)

        self._propagated_state_array_original_frame = []
        self._propagated_state_array = []

        self._t0 = state_vector.epoch
        self._tspan_original_frame = copy.deepcopy(tspan)

        self._look_event = look_event
        self._convert_to_original_frame = convert_to_original_frame
        self._mass_is_variable = mass_is_variable
        self._display_progress = Verbosity.normalize(display_progress)
        self._backward = backward

        # Base frame
        self._base_frame = base_frame if base_frame is not None else J2000

        # Normalize tspan to TDB for consistency with ephemerides / forces
        # self._tspan = (
        #     copy.deepcopy(tspan).convert_to("TDB")
        #     if tspan.system != "TDB"
        #     else copy.deepcopy(tspan)
        # )
        self._tspan = copy.deepcopy(tspan)
        match self._tspan:
            case EpochArray():
                # given time vector to solve along
                if self._tspan.system != "TDB":
                    # convert to TDB if not already
                    self._tspan = self.tspan.to(sys="TDB")

                # get t0 and tf for force models (raw ET, rep-independent)
                fm_t0 = float(self._tspan.et[0])
                fm_tf = float(self._tspan.et[-1])
            case tuple():
                # given (t0, tf) tuple -> convert both to TDB if not already
                # (.to() returns a new object, so rebuild the tuple)
                self._tspan = tuple(
                    t.to(sys="TDB") if t.system != "TDB" else t
                    for t in self._tspan
                )

                # get t0 and tf for force models (raw ET, rep-independent)
                fm_t0 = float(self._tspan[0].et)
                fm_tf = float(self._tspan[1].et)
            case _:
                # not the correct type -> raise error
                raise ValueError(
                    "Time span must be either an EpochArray or tuple of two EpochArrays. ",
                    f"Received {type(self._tspan)}",
                )

        # Numerics
        self._atol = atol
        self._rtol = rtol
        self._max_step = self._validate_max_step(max_step)
        self._integrator = integrator
        # Whether the caller named a value, as opposed to taking the default.
        # An impossible combination is an error when it was asked for and a
        # no-op when it was merely inherited from the default.
        self._n_densifier_explicit = n_densifier is not None
        self._n_densifier = self._validate_densifier(
            self._DENSIFIER_DEFAULT if n_densifier is None else n_densifier
        )
        self._propagate_STM = propagate_STM

        # Only filled in by propagate() when propagate_STM is on; the STM
        # property is documented as returning None otherwise, so it has to
        # exist either way.
        self._STM = None
        self._integrated_STM = None
        # The factored STM history of a propagation with batch-grid
        # parameters (see structured_STM), the arc being integrated and its
        # clock (see propagate)
        self._STM_structure = None
        self._arc_stm = None
        self._arc_clock = None
        self._integrated_state = None
        # (W0, T) from the integrated_STM0 setter: the initial STM in the
        # integrated coordinates and the transform T those were.
        self._integrated_STM0 = None
        # (z0, T) from the integrated_state0 setter, likewise for the state.
        self._integrated_state0 = None

        # (name, spice_id) of state components carried through this arc, as
        # given to reinitialize(dormant_parameters=...), and those of them that
        # do not act on it (see _dormant_among).
        self._carried_parameters = frozenset()
        self._dormant_parameters = frozenset()

        # Force models: normalize to list and initialize all
        if force_models is None:
            raise ValueError(
                "Propagator requires at least one ForceModel instance. "
                "Got force_model=None."
            )

        if isinstance(force_models, ForceModel):
            self._force_models: list[ForceModel] = (
                [copy.deepcopy(force_models)] if copy_force_models else [force_models]
            )
        else:
            # Accept any non-empty iterable / sequence of ForceModel
            fm_list = list(force_models)
            if not fm_list:
                raise ValueError("force_models list is empty.")
            if not all(isinstance(fm, ForceModel) for fm in fm_list):
                raise TypeError(
                    "All entries in force_models must be instances of ForceModel."
                )
            self._force_models = (
                [copy.deepcopy(fm) for fm in fm_list] if copy_force_models else fm_list
            )

        # Bind each ForceModel to the working state and frame
        for fm in self._force_models:
            fm.initialize_force_models(state_vector = self._full_state_vector,
                                       base_frame   = self.base_frame,
                                       t0           = fm_t0,
                                       tf           = fm_tf)

        # Combined dynamics mode list (union over all models)
        self._dynamics_mode_list = sorted(
            {
                mode
                for fm in self._force_models
                for mode in getattr(fm, "dynamics_mode_list", [])
            }
        )

        # frame conversion & validation hooks (your existing implementations)
        self._convert_to_base_frame()
        self._validate_configuration()

        # build reduced state & STM
        self._y_full0 = self.full_state_vector.values0.values.copy().reshape(-1)
        self._create_reduced_state_vector()

        n_state = state_vector.size
        if STM0 is None:
            self._STM0 = np.identity(n_state).reshape(n_state**2)
        else:
            self._STM0 = STM0.reshape(n_state**2)

        # Only the initial condition: propagate() sets the history, and an
        # STM per requested epoch allocated here would cost n*n numbers each
        # before anything is integrated.
        self._ys = np.zeros((1, self._reduced_state_vector.size + self._STM0.size))
        self._As = np.zeros((0, n_state, n_state))
        self._times = np.zeros((1, 1))

        # initial condition (state + STM)
        self._ys[0] = np.concatenate(
            (self._reduced_state_vector.values0.values, self._STM0)
        )

        # units / frames bookkeeping
        self._state_units, self._state_frames = (
            self._accumulate_and_save_units_and_frames()
        )
        self._fm_aliases = self._numbered_aliases()
        self._STM_units = self._accumulate_and_save_stm_units()
        self._STM_frame = self._accumulate_and_save_frame_ratios()

        # optional mass history
        self._mass_profile = None

        # precompute ODE cache (must be last — needs all state/index structures ready)
        self._precompute_ode_cache()

    def _reset_integration_state(self) -> None:
        """
        Restore the ODE row layout ``[reduced state | STM]`` for a fresh run.

        :meth:`propagate` leaves ``_ys`` holding the *full* state alongside the
        STM, which is what callers want to read afterwards, while :meth:`ode`
        slices the *reduced* state — only the dynamic entries are integrated.
        The two layouts coincide whenever every state entry is dynamic, so
        propagating twice works for a plain position/velocity state and fails
        the moment a static solve-for parameter is added, with the STM slice
        coming out one row too long.

        Rebuilding the initial row here makes :meth:`propagate` repeatable.
        Continuing from a new initial condition is
        :meth:`reinitialize`'s job, not a second call to propagate.
        """
        self._ys = np.zeros((1, self._reduced_state_vector.size + self._STM0.size))
        self._ys[0] = np.concatenate(
            (self._reduced_state_vector.values0.values, self._STM0)
        )
        self._STM_structure = None

    def _analytic_model(self, name: str):
        """
        The :attr:`_ANALYTIC_MODELS` entry of a dynamic component, or ``None``
        when it is integrated.

        Parameters
        ----------
        name : str
            Component name, numbered or not (``a_pfogm2`` is an ``a_pfogm``).

        Returns
        -------
        tuple or None
            ``(force-model mode, decay-rate name)``.
        """
        base = StateDefinition.numbered_base_name(name) or name
        return self._ANALYTIC_MODELS.get(base)

    def _create_reduced_state_vector(self):
        """
        Split the full state into what is integrated and what is not.

        The reduced state holds the integrated dynamic components. Static
        components keep their initial values, and the dynamic ones of
        :attr:`_ANALYTIC_MODELS` (the Gauss-Markov accelerations) follow their
        closed-form transition; neither is integrated.
        """
        self._dynamic_indices = []
        self._static_indices = []
        self._static_values = []
        self._analytic_indices = []

        for i, param in enumerate(self.full_state_vector.state_definition):
            if param[3] == "static":
                self._static_indices.append(i)
                self._static_values.append(
                    self.full_state_vector.state[i][-1].quantity.values
                )
            elif self._analytic_model(param[0]) is not None:
                # Gauss-Markov: closed form, not integrated
                self._analytic_indices.append(i)
            else:
                self._dynamic_indices.append(i)

        # Extract only dynamic parameters for the reduced state
        reduced_state = [self.full_state_vector.state[i] for i in self._dynamic_indices]

        # Create a new StateArray without modifying the existing one
        self._reduced_state_vector = StateArray(
            epoch=self.full_state_vector.epoch,
            origin=self.full_state_vector.origin,
            state=StateDefinition.from_components(reduced_state),
        )

    def _validate_configuration(self):
        """
        Check the propagator configuration for consistency.

        Raises
        ------
        MissingScaleFactorModelError
            If a non-dormant scale factor is in the state but no force model
            applies it: ``eta_srp`` needs ``"CannonballSRP"`` or ``"nPlateSRP"``,
            ``eta_thermal`` needs ``"ThermalRadiation"`` and ``eta_antenna`` needs
            ``"AntennaRadiationPressure"``.
        ValueError
            If a force model enables ``"ThreeBodyGravity"`` with the propagation
            origin among its third bodies.
        TypeError
            If mass is modeled as dynamic but ``primary_body`` is not a
            :class:`~scarabaeus.Spacecraft`.

        Notes
        -----
        The third-body check compares names case-insensitively. The initial epoch
        of ``tspan`` is read but not compared with the state epoch.
        """

        # Scale factor present -> require the model that applies it
        try:
            components = self._full_state_vector.state_definition
        except AttributeError:
            components = getattr(self._full_state_vector, "state", [])

        active_modes = {
            mode
            for fm in self._force_models
            for mode in getattr(fm, "dynamics_mode_list", [])
        }
        for param, modes in self._SCALE_FACTOR_MODELS.items():
            in_state = [
                entry[0]
                for entry in components
                if StateDefinition.numbered_base_name(entry[0]) == param
                and (entry[0], getattr(entry[-1], "spice_id", None))
                not in self._dormant_parameters
            ]
            if in_state and not active_modes.intersection(modes):
                raise self.MissingScaleFactorModelError(
                    f"Invalid configuration: '{in_state[0]}' is present in the "
                    f"state vector, but no model applying it is enabled "
                    f"(expected {' or '.join(repr(m) for m in modes)})."
                )

        # Time span: tspan[0] must match state epoch
        # Use EpochArray semantics if available
        t0 = self._t0.times

        match self._tspan:
            case EpochArray():
                # NOTE: why are we testing for hasattr? what does use EpochArray semantics mean?
                tspan0 = (
                    self._tspan.times[0]
                    if hasattr(self._tspan, "__getitem__")
                    else None
                )
            case tuple():
                tspan0 = self._tspan[0].times

        # if tspan0 is not None:
        # If EpochArray supports direct comparison, this is enough.
        # if tspan0 != t0:
        # Optionally guard NaN-like epochs if your EpochArray allows them.
        # try:
        # if not np.isnan(float(t0)):
        # raise ValueError(
        #    "Invalid configuration: the initial time of `tspan` "
        #    "must be equal to the epoch of the initial state."
        # )
        # except AttributeError:
        # Fallback if `.times` is not present; treat as strict mismatch.
        # raise ValueError(
        #    "Invalid configuration: the initial time of `tspan` "
        #    "must be equal to the epoch of the initial state."
        # )

        # Third-body: exclude origin. The third_bodies list may be empty: the
        # model is also enabled for the celestial bodies integrated in the
        # state, which attract without being listed.
        origin_name = getattr(self._prop_origin, "name", None)
        origin_name_low = origin_name.lower() if origin_name else None

        for fm in self._force_models:
            modes = getattr(fm, "dynamics_mode_list", [])
            if "ThreeBodyGravity" in modes:
                third_bodies = getattr(fm, "third_bodies", []) or []

                if origin_name_low is not None:
                    pm_names_low = []
                    for pm in third_bodies:
                        if hasattr(pm, "name"):
                            pm_names_low.append(pm.name.lower())
                        else:
                            pm_names_low.append(str(pm).lower())

                    if origin_name_low in pm_names_low:
                        raise ValueError(
                            f"Invalid third-body configuration: the origin body '{origin_name}' "
                            f"cannot be included in the 'third_bodies' list."
                        )

        # Dynamic mass: must be a Spacecraft
        if self._mass_is_variable and not isinstance(self._primary_body, Spacecraft):
            raise TypeError(
                "Invalid configuration: dynamic mass modeling requires "
                "'primary_body' to be a Spacecraft, "
                f"but got type '{type(self._primary_body).__name__}'."
            )

    def _convert_to_base_frame(self):
        """
        Converts the position and velocity components of the state vector to the
        base frame before propagation, each body's pair together
        (:meth:`~scarabaeus.StateArray.convert_components_frames`), and every
        component the force models read to the units they read it in
        (:meth:`_model_units`): km and km/s for position and velocity.
        The dynamics work on the raw values, so a state given in other units
        (m and m/s, a GM in m^3/s^2, a pole angle in degrees) is converted here
        rather than misread. Stores every component's original frame and units
        for restoring later.
        """
        components = list(self._full_state_vector.state)

        # Store the original frames and units, for restoring later
        self._original_frames = {i: c[5].frame for i, c in enumerate(components)}
        self._original_units = {i: c[5].quantity.units for i, c in enumerate(components)}

        # Position and velocity go to the base frame together, so a state given in
        # a rotating frame keeps the frame-rotation term in its velocity
        converted_state = StateArray.convert_components_frames(
            components,
            [self._base_frame] * len(components),
            self._t0,
            self._full_state_vector.origin,
        )
        converted_state = Propagator._components_in_units(
            converted_state, lambda i, name: self._model_units(name)
        )

        # Reinitialize the state vector with the converted components
        self._full_state_vector = StateArray(
            epoch=self._full_state_vector.epoch,
            origin=self._full_state_vector.origin,
            state=StateDefinition.from_components(converted_state),
        )

    def _original_units_of(self, i, name):
        """The units component ``i`` was given in, or ``None`` if not recorded."""
        return getattr(self, "_original_units", {}).get(i)

    def _model_units(self, name):
        """
        Units a state component is read in, and integrated in.

        Parameters
        ----------
        name : str
            Component name.

        Returns
        -------
        Units or None
            The first units a force model gives
            (:meth:`~scarabaeus.ForceModel._parameter_units`), or ``None``
            when every force model reads the component as given.
        """
        for fm in self._force_models:
            units = fm._parameter_units(name)
            if units is not None:
                return units
        return None

    def _accumulate_and_save_units_and_frames(self):
        """
        Accumulate the units and frames of each state vector component.

        Returns
        -------
        tuple
            A 2-tuple ``(units, frames)`` where each is a list with one entry
            per scalar element of the state vector.
        """
        # Initialize lists to store units and frames
        units = []
        frames = []

        # Iterate through the state vector components
        for param in self.full_state_vector.state:
            # Extract the name, size, frame, and unit of the component
            _, size, _, _, _, value_template = param

            # Repeat the unit and frame for each component in the parameter
            for _ in range(size):
                units.append(
                    value_template.quantity.units
                )  # Store unit for each component
                frames.append(value_template.frame)  # Store frame for each component

        return units, frames

    def _accumulate_and_save_stm_units(self):
        """
        Build the units matrix for the State Transition Matrix (STM).

        Entry :math:`(i, j)` of the STM is the derivative of state element
        :math:`i` by element :math:`j` at the start, both in the units the
        propagator integrates them in (see :meth:`_convert_to_base_frame`),
        so its units are theirs divided, :math:`[x_i] / [x_j]`: no partial is
        evaluated for them. Where that ratio is a pure number other than one,
        as km by m between a position and a range bias, which a
        :class:`~scarabaeus.Units` object cannot hold, the entry is labelled
        unitless; its values stay in :math:`[x_i]` per :math:`[x_j]`.

        Returns
        -------
        np.ndarray
            Matrix of STM entry units with shape
            (full_state_vector.size, full_state_vector.size).
        """
        n_full = self._full_state_vector.size
        STM_units = numpy.empty((n_full, n_full), dtype=object)

        # (start, end, units) per component
        spans = []
        start = 0
        for _, size, _, _, _, template in self._full_state_vector.state:
            spans.append((start, start + size, template.quantity.units))
            start += size

        # One division per pair of components
        for r0, r1, row_units in spans:
            for c0, c1, col_units in spans:
                try:
                    STM_units[r0:r1, c0:c1] = row_units / col_units
                except Units.UnitlessFactorError:
                    # A pure number other than one has no Units
                    STM_units[r0:r1, c0:c1] = unitless

        return STM_units

    def _analytic_beta_slice(self, name: str, sid, indices_map: dict):
        """
        Full-state indices of the decay rates a Gauss-Markov acceleration's
        transition reads.

        Parameters
        ----------
        name : str
            Name of the acceleration, numbered or not.
        sid : int
            SPICE ID of its owner.
        indices_map : dict
            ``(name, spice_id) -> (start, end)`` in the full state.

        Returns
        -------
        tuple or None
            ``(start, end)`` of the active rates its model reads for that
            owner (``beta_fogm`` or ``beta_pfogm``, numbered or not); ``None``
            when the state does not carry them.
        """
        beta_name = self._analytic_model(name)[1]
        for key, span in indices_map.items():
            # Dormant rates are not the ones read
            if key in self._dormant_parameters:
                continue
            # The model's rates for this owner, numbered or not
            if self._fm_aliases.get(key, key) == (beta_name, sid):
                return span
        return None

    def _accumulate_and_save_frame_ratios(self):
        """
        Compute and store frame-ratio entries for the STM frames matrix.

        Returns
        -------
        np.ndarray
            STM frames matrix of shape ``(n, n)`` where each element is a
            frame-ratio object relating component *i* to component *j*.
        """
        # Initialize STM frames matrix with None
        STM_frames = numpy.full(
            (self.full_state_vector.size, self.full_state_vector.size), None
        )

        # Precompute indices for state components
        _, _, indices_map, _, _ = self._precompute_indices()

        # Loop through the state vector to retrieve frames for each state component
        for i, (name_i, size_i, _, _, body_i, value_template_i) in enumerate(
            self.full_state_vector.state
        ):
            frame_i = (
                value_template_i.frame
            )  # Get the frame for component i (position or velocity)

            # Track the start and end indices for component i
            start_index_i, end_index_i = indices_map.get(
                (name_i, body_i.spice_id), (None, None)
            )

            # Handle missing indices for component i
            if start_index_i is None or end_index_i is None:
                raise ValueError(
                    f"Indices not found for component {name_i} and body {body_i}."
                )

            for j, (name_j, size_j, _, _, body_j, value_template_j) in enumerate(
                self.full_state_vector.state
            ):
                frame_j = value_template_j.frame  # Get the frame for component j

                # Track the start and end indices for component j
                start_index_j, end_index_j = indices_map.get(
                    (name_j, body_j.spice_id), (None, None)
                )

                # Handle missing indices for component j
                if start_index_j is None or end_index_j is None:
                    raise ValueError(
                        f"Indices not found for component {name_j} and body {body_j}."
                    )

                # Check if either frame is None and build the frame ratio accordingly
                if frame_i is None and frame_j is None:
                    frame_ratio = "None/None"
                elif frame_i is None:
                    frame_ratio = f"None/{frame_j.name}"
                elif frame_j is None:
                    frame_ratio = f"{frame_i.name}/None"
                else:
                    # If both frames are valid, calculate the ratio
                    frame_ratio = f"{frame_i.name}/{frame_j.name}"

                # Ratio frame_i/frame_j over the block of components i and j
                STM_frames[start_index_i:end_index_i, start_index_j:end_index_j] = (
                    frame_ratio
                )

        return STM_frames

    # ----------------------#
    # region    Properties #
    # ----------------------#
    # --- Core Attributes ---
    @property
    def primary_body(self) -> Spacecraft:
        """
        The primary celestial body for the propagator.

        :base: Propagator
        :type: scb.Body
        """
        return self._primary_body

    @primary_body.setter
    def primary_body(self, value: Spacecraft) -> None:
        """Shorthand for ``reinitialize(primary_body=value)``."""
        self.reinitialize(primary_body=value)

    @property
    def state_vector(self) -> StateArray:
        """
        The initial state as it was given, in its original frames.

        Setting it is shorthand for ``reinitialize(state_vector=value)``: the
        force models are re-bound and the next :meth:`propagate` starts from
        the new state. The tspan is left alone, so a state at another epoch
        needs a matching tspan as well (``reinitialize(state_vector=...,
        tspan=...)`` does both in one rebuild).

        :base: Propagator
        :type: scb.StateArray
        """
        return self._full_state_vector_original_frames

    @state_vector.setter
    def state_vector(self, value: StateArray) -> None:
        self.reinitialize(state_vector=value)

    @property
    def full_state_vector(self) -> StateArray:
        """
        The state vector associated with the propagation.

        Setting it is the same as setting :attr:`state_vector`.

        :base: Propagator
        :type: scb.StateArray
        """
        return self._full_state_vector

    @full_state_vector.setter
    def full_state_vector(self, value: StateArray) -> None:
        self.reinitialize(state_vector=value)

    @property
    def full_state_vector_original_frames(self) -> StateArray:
        """
        The state vector not associated with the propagation, but with
        the original frames.

        :base: Propagator
        :type: scb.StateArray
        """
        return self._full_state_vector_original_frames

    @property
    def propagated_state_array_original_frame(self) -> StateArray | list:
        """
        The state vector not associated propagated, but with
        the original frames.

        :base: Propagator
        :type: scb.StateArray
        """
        return self._propagated_state_array_original_frame

    @property
    def prop_origin(self) -> Body:
        """
        The origin body in the reference frame.

        :base: Propagator
        :type: scb.Body
        """
        return self._prop_origin

    @property
    def base_frame(self) -> Frame:
        """
        The base reference frame for propagation.

        :base: Propagator
        :type: str
        """
        return self._base_frame

    @base_frame.setter
    def base_frame(self, input_val):
        """
        Change the propagation frame and rebuild. ``None`` means J2000.

        The state is converted afresh from its original frames, so switching
        frames back and forth never compounds conversions.
        """
        if input_val is None:
            input_val = J2000

        self.reinitialize(
            state_vector=self._full_state_vector_original_frames,
            base_frame=input_val,
        )

    @property
    def t0(self) -> EpochArray:
        """
        The initial epoch for propagation.

        :base: Propagator
        :type: scb.EpochArray
        """
        return self._t0

    @property
    def tspan_original_frame(self) -> EpochArray:
        """
        The time span over which propagation occurs in the original frame.

        :base: Propagator
        :type: scb.EpochArray
        """
        return self._tspan_original_frame

    @property
    def tspan(self) -> EpochArray | tuple:
        """
        The time span over which propagation occurs.

        :base: Propagator
        :type: EpochArray | Tuple[EpochArray, EpochArray]
        """
        return self._tspan

    @tspan.setter
    def tspan(self, value: EpochArray | Tuple[EpochArray, EpochArray] | list) -> None:
        """
        Replace the time span, e.g. to run a loaded propagator for longer.

        Shorthand for ``reinitialize(tspan=value)``: the force models are
        re-bound to the new span and the next :meth:`propagate` integrates it
        from the same initial state. A two-element list is taken as a
        ``(t0, tf)`` tuple. The first epoch must stay the state epoch; to start
        from a different state, call :meth:`reinitialize` with ``state_vector``
        as well.
        """
        if isinstance(value, list) and len(value) == 2:
            value = tuple(value)
        self.reinitialize(tspan=value)

    @property
    def backward(self) -> bool:
        """
        Whether the propagation runs backward in time.

        :base: Propagator
        :type: bool
        """
        return self._backward

    @backward.setter
    def backward(self, value: bool) -> None:
        """Shorthand for ``reinitialize(backward=value)``."""
        self.reinitialize(backward=bool(value))

    @property
    def look_event(self) -> str | None:
        """
        The event type for the propagator. Settable; ``None`` turns it off.

        :base: Propagator
        :type: str
        """
        return self._look_event

    @look_event.setter
    def look_event(self, value: str | None) -> None:
        # Only read when propagate() builds its event function, so nothing
        # needs rebuilding (and reinitialize() cannot clear it to None).
        self._look_event = value

    @property
    def convert_to_original_frame(self) -> bool:
        """
        Whether propagate() maps the results back to the original frames.
        Settable.

        :base: Propagator
        :type: bool
        """
        return self._convert_to_original_frame

    @convert_to_original_frame.setter
    def convert_to_original_frame(self, value: bool) -> None:
        self._convert_to_original_frame = bool(value)

    @property
    def mass_is_variable(self) -> bool:
        """
        Whether the spacecraft mass is modelled as varying. Settable; turning
        it on requires :attr:`primary_body` to be a Spacecraft.

        :base: Propagator
        :type: bool
        """
        return self._mass_is_variable

    @mass_is_variable.setter
    def mass_is_variable(self, value: bool) -> None:
        previous = self._mass_is_variable
        self._mass_is_variable = bool(value)
        try:
            self._validate_configuration()
        except TypeError:
            self._mass_is_variable = previous
            raise

    @property
    def display_progress(self) -> int | None:
        """
        Verbosity of propagate(), 0, 1 or 2, or ``None`` for the library
        default (see :class:`~scarabaeus.Verbosity`). Settable; ``False`` is
        0 and ``True`` 2.

        :base: Propagator
        :type: int or None
        """
        return self._display_progress

    @display_progress.setter
    def display_progress(self, value: int | bool | None) -> None:
        self._display_progress = Verbosity.normalize(value)

    # --- Propagation Settings ---
    @property
    def atol(self) -> float:
        """
        Absolute tolerance for numerical integration. Settable.

        :base: Propagator
        :type: float
        """
        return self._atol

    @atol.setter
    def atol(self, value: float) -> None:
        # Tolerances are only read by the integrator call; no rebuild needed.
        self._atol = float(value)

    @property
    def rtol(self) -> float:
        """
        Relative tolerance for numerical integration. Settable.

        :base: Propagator
        :type: float
        """
        return self._rtol

    @rtol.setter
    def rtol(self, value: float) -> None:
        self._rtol = float(value)

    @property
    def max_step(self) -> float | None:
        """
        Longest integration step in seconds, or ``None`` for no limit. Settable.

        :base: Propagator
        :type: float or None
        """
        return self._max_step

    @max_step.setter
    def max_step(self, value: float | None) -> None:
        # Like the tolerances, only read by the integrator call.
        self._max_step = self._validate_max_step(value)

    @staticmethod
    def _validate_max_step(value) -> float | None:
        if value is None:
            return None
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise TypeError(
                f"max_step must be a number of seconds or None, got {value!r}"
            ) from None
        if not value > 0:
            raise ValueError(f"max_step must be positive, got {value}")
        return value

    @property
    def _solve_ivp_max_step(self) -> float:
        # solve_ivp's own default is no limit
        return numpy.inf if self._max_step is None else self._max_step

    @classmethod
    def _validate_densifier(cls, n_densifier) -> int:
        """Check ``n_densifier`` is a whole number of at least 1 and return it."""
        # bool is a subclass of int, and True would silently read as 1.
        if isinstance(n_densifier, bool) or not isinstance(
            n_densifier, (int, numpy.integer)
        ):
            raise cls.DensifierValueError(
                f"n_densifier must be an integer, not {type(n_densifier).__name__}. "
                "Use 1 to keep the integrator's own steps, or a larger whole "
                "number to resample each step into that many sub-intervals."
            )
        if n_densifier < 1:
            raise cls.DensifierValueError(
                f"n_densifier is {n_densifier}, but a step cannot be split into "
                "fewer than one sub-interval. Use 1 to keep the integrator's own "
                "steps, or a larger whole number to subdivide them."
            )
        return int(n_densifier)

    @staticmethod
    def _settled_step(ode_sol, h_prev):
        """The step a finished solve settled on, to start the next one with.

        The longer of its last two steps, since the last one is clipped to the
        end of the span; a solve of a single step can only have been clipped,
        so the step carried in is kept if longer.
        """
        steps = numpy.abs(numpy.diff(ode_sol.sol.ts))
        if steps.size == 0:
            return h_prev
        # The last step is clipped: the longer of the last two
        h = float(steps[-2:].max())
        # A lone step was clipped too: keep the carried one if longer
        if steps.size == 1 and h_prev is not None:
            h = max(h, h_prev)
        return h

    def _even_out_end_steps(self, step_epochs):
        """Spread the short steps at either end of a solve over their neighbours.

        DOP853 starts a solve from a cautious first step and grows it up to
        tenfold per step, and it clips its last step to land on the end of the
        span however little of the span is left. Both put output epochs far
        closer together than the steps around them, down to microseconds. An
        SPK interpolates velocity from the positions at neighbouring nodes, so
        position round-off divided by such a gap becomes a velocity error, m/s
        at microsecond spacing.

        The leading steps each shorter than ``_END_STEP_RATIO`` times the next
        one, together with the first step that is not, are replaced by equal
        steps no longer than that step; the trailing ones likewise. Interior
        steps and the two ends of the span are kept exactly. The states at the
        new epochs come from the solver's dense output, so this changes where
        the solution is sampled, not the solution; and no new step is longer
        than one the solver took, so a ``max_step`` cap still holds.
        """
        t = numpy.asarray(step_epochs, dtype=float)
        h = numpy.abs(numpy.diff(t))
        if h.size < 2:
            return t
        ratio = self._END_STEP_RATIO

        # The first step not much shorter than the one after it, and the last
        # step not much shorter than the one before it
        a = 0
        while a + 1 < h.size and h[a] < ratio * h[a + 1]:
            a += 1
        b = h.size - 1
        while b > 0 and h[b] < ratio * h[b - 1]:
            b -= 1

        # Equal steps from t_a to t_b, none longer than h_ref
        def even(t_a, t_b, h_ref):
            n = max(1, int(numpy.ceil(abs(t_b - t_a) / h_ref)))
            return numpy.linspace(t_a, t_b, n + 1)

        if a >= b:
            # The two ends meet: one even grid over the lot
            return even(t[0], t[-1], h.max())
        # Even out both ends, keep the interior steps
        head = even(t[0], t[a + 1], h[a])
        tail = even(t[b], t[-1], h[b])
        # Shared end nodes taken once
        return numpy.concatenate([head[:-1], t[a + 1 : b], tail])

    def _densify_epochs(self, step_epochs):
        """Place ``n_densifier - 1`` extra epochs inside every integration step.

        The step endpoints are reproduced exactly, so the returned grid is a
        superset of ``step_epochs``: densifying adds samples, it never moves the
        ones the integrator already produced. Works in either time direction,
        since the sub-intervals inherit the sign of the steps they subdivide.
        """
        n_sub = self._n_densifier
        return numpy.concatenate(
            [
                numpy.linspace(t_a, t_b, n_sub + 1)[:-1]
                for t_a, t_b in zip(step_epochs[:-1], step_epochs[1:])
            ]
            + [step_epochs[-1:]]
        )

    @property
    def n_densifier(self) -> int:
        """
        Number of sub-intervals each integration step is resampled into.

        Defaults to ``10``; ``1`` returns the integrator's own steps, with the
        start-up and clipped closing steps of each arc spread evenly over their
        neighbours.
        Only a ``(t0, tf)`` tuple tspan under ``"DOP853"`` is densified -- an
        :class:`EpochArray` tspan and ``"IAS15"`` have no solver-chosen grid or
        no interpolant to refine, and the default is a no-op there.
        """
        return self._n_densifier

    @n_densifier.setter
    def n_densifier(self, value: int) -> None:
        """Shorthand for ``reinitialize(n_densifier=value)``."""
        self.reinitialize(n_densifier=value)

    @property
    def integrator(self) -> str:
        """
        The numerical integrator used for propagation.

        :base: Propagator
        :type: str
        """
        return self._integrator

    @integrator.setter
    def integrator(self, value: str) -> None:
        """Shorthand for ``reinitialize(integrator=value)``."""
        self.reinitialize(integrator=value)

    @property
    def propagate_STM(self) -> bool:
        """
        Indicates whether the State Transition Matrix (STM) is propagated.

        :base: Propagator
        :type: bool
        """
        return self._propagate_STM

    @propagate_STM.setter
    def propagate_STM(self, value: bool) -> None:
        """Shorthand for ``reinitialize(propagate_STM=value)``."""
        self.reinitialize(propagate_STM=bool(value))

    @property
    def integrationYs(self) -> numpy.ndarray | None:
        """Raw numerical integration output (states + flattened STM rows)."""
        return self._integrationYs

    @property
    def integrationEts(self) -> numpy.ndarray | None:
        """Epoch array (TDB seconds) corresponding to each integrator output step."""
        return self._integrationEts

    @property
    def STM0(self) -> numpy.ndarray:
        """
        The initial State Transition Matrix (STM).

        :base: Propagator
        :type: np.ndarray
        """
        return self._STM0

    @STM0.setter
    def STM0(self, value: numpy.ndarray) -> None:
        """
        Shorthand for ``reinitialize(STM0=value)``; flattened or square.
        ``None`` resets it to the identity.
        """
        if value is None:
            value = np.identity(self._full_state_vector.size)
        self.reinitialize(STM0=value)

    @property
    def STM_units(self) -> numpy.ndarray | None:
        """The units of the State Transition Matrix (STM).

        :base: Propagator
        :type: np.ndarray
        """
        return self._STM_units

    @property
    def STM_frame(self) -> numpy.ndarray | None:
        """The frame ratios of the State Transition Matrix (STM).

        :base: Propagator
        :type: np.ndarray
        """
        return self._STM_frame

    @property
    def state_units(self) -> numpy.ndarray | None:
        """The units of the State .

        :base: Propagator
        :type: np.ndarray
        """
        return self._state_units

    @property
    def state_frames(self) -> numpy.ndarray | None:
        """The frames of the State.

        :base: Propagator
        :type: np.ndarray
        """
        return self._state_frames

    # --- Output Data ---
    @property
    def ys(self) -> numpy.ndarray:
        """
        Numerical solution of the propagated state: one row per output epoch,
        the full state followed, when :attr:`propagate_STM` is on, by the
        flattened STM.

        With a :attr:`structured_STM`, the STM part is rebuilt from it on
        every access, n*n numbers per epoch.

        :base: Propagator
        :type: np.ndarray
        """
        if self._STM_structure is not None:
            # Imported here: Trajectory is loaded after this module
            from scarabaeus.environment.Trajectory import Trajectory

            return numpy.concatenate(
                (
                    numpy.asarray(self._ys, dtype=float),
                    Trajectory.structured_stm_history(self._STM_structure),
                ),
                axis=1,
            )
        return self._ys

    @property
    def As(self) -> numpy.ndarray:
        """
        Dynamics matrices :math:`A(t_k) = \\partial \\dot{x} / \\partial x` of the
        full state, one per output epoch, shape ``(n_epochs, n, n)``.

        Evaluated on first access from the propagated trajectory, so the
        propagation itself stores no matrices. Empty unless the STM was
        propagated.

        :base: Propagator
        :type: np.ndarray
        """
        if self._As is None:
            self._As = self._dynamics_matrices()
        return self._As

    @property
    def times(self) -> numpy.ndarray:
        """
        Time array corresponding to the propagated solution.

        :base: Propagator
        :type: np.ndarray
        """
        return self._times

    @property
    def state(self) -> numpy.ndarray | None:
        """
        State array corresponding to the propagated solution.

        :base: Propagator
        :type: np.ndarray
        """
        return self._state

    @property
    def STM(self) -> ArrayWFrame | None:
        """
        State Transition Matrix array corresponding to the propagated solution.

        With a :attr:`structured_STM`, rebuilt from it on every access: one
        n*n matrix per output epoch, which is what the factored form saves.
        Pass :attr:`structured_STM` on instead where it is accepted
        (:meth:`~scarabaeus.Trajectory.add_STMs`).

        :base: Propagator
        :type: np.ndarray
        """
        if self._STM_structure is not None:
            # Imported here: Trajectory is loaded after this module
            from scarabaeus.environment.Trajectory import Trajectory

            return ArrayWFrame(
                ArrayWUnits(
                    Trajectory.structured_stm_history(self._STM_structure),
                    self._STM_units,
                ),
                self.base_frame,
            )
        return self._STM

    @property
    def structured_STM(self) -> dict | None:
        """
        The STM history in factored form, or ``None`` when it is stored as one
        matrix per epoch: a state of dynamic states only.

        With batch-grid parameters in the state (``a_pfogm``, ``beta_pfogm``,
        ``a_ppoly``), the state splits into a core and one group of columns
        per batch (per node for a first-order polynomial).
        A group's columns are zero in the core rows before its window,
        integrated during it, and :math:`\\Phi_{CC}(t, t_0)\\,G_g` after it,
        with :math:`G_g = \\Phi_{CC}(\\tau_g, t_0)^{-1}\\Phi_{Cg}(\\tau_g)`
        fixed at the window's end :math:`\\tau_g`; the group's own rows are
        constant from then on. Each arc between batch boundaries therefore
        holds only the block of the core and the columns of its active batch,
        and stores that block at its output epochs. Of the block, only the
        rows without a closed form are integrated: the rows of a state
        without dynamics (a static parameter, a polynomial coefficient) keep
        their values, and the rows of the Gauss-Markov accelerations, the
        active batch's included, follow their closed-form decay (see
        :meth:`_fill_analytic`), which leaves the rows of the dynamic core
        states to the integrator. A static parameter that no force reads
        (a measurement bias, a station coordinate, a dormant parameter) is in
        neither the core nor a group: its row and column are those of the
        identity throughout, so they are neither integrated nor stored, and
        the same split is made without batch-grid parameters, as one arc.
        Memory and cost follow the core size, not the number of batches or
        of parameters outside the dynamics. This is exact: rebuilt at an
        output epoch, the matrix is the one the dense integration gives, to
        the integrator's tolerance (the integrated vector, and with it the
        integrator's error control, holds only the integrated rows).

        :meth:`~scarabaeus.Trajectory.add_STMs` keeps it factored, and the
        trajectory's lookups (:meth:`~scarabaeus.Trajectory.get_STM`,
        :meth:`~scarabaeus.Trajectory.get_STM_sequence`,
        :meth:`~scarabaeus.Trajectory.get_stored_STM`) rebuild the full matrix
        at the epoch asked for; :meth:`~scarabaeus.Trajectory.stm_at` (by
        index) and :meth:`~scarabaeus.Trajectory.structured_stm_at_epoch` (by
        epoch) do the same on the record itself.

        :base: Propagator
        :type: dict
        """
        return self._STM_structure

    @property
    def integrated_STM(self) -> ArrayWFrame | None:
        """
        State Transition Matrix in the coordinates it was integrated in.

        With ``integration_centers`` the integrator carries
        :math:`W = T \\Phi T^{-1}`, the STM of the state with each body in
        ``integration_centers`` referred to its center, rows and columns (see
        the ``integration_centers`` argument). Its coupling block, a relative
        orbit's sensitivity to its center's initial state, holds digits that
        :attr:`STM`, the same matrix referred to the origin, cannot: there it
        is the difference of two sensitivities that agree to a part in
        :math:`10^{12}`. Without ``integration_centers`` this is :attr:`STM`.
        Its first row is :attr:`integrated_STM0`. With a
        :attr:`structured_STM`, rebuilt from it on every access.

        :base: Propagator
        :type: np.ndarray
        """
        if self._STM_structure is not None:
            # Imported here: Trajectory is loaded after this module
            from scarabaeus.environment.Trajectory import Trajectory

            return ArrayWFrame(
                ArrayWUnits(
                    Trajectory.structured_stm_history(
                        self._STM_structure, integrated=True
                    ),
                    self._STM_units,
                ),
                self.base_frame,
            )
        return self._integrated_STM

    @property
    def integrated_state(self) -> ArrayWFrame | None:
        """
        State array in the coordinates it was integrated in, laid out as
        :attr:`state`.

        With ``integration_centers`` the integrator carries :math:`z = T y`,
        each body in ``integration_centers`` referred to its center (see
        :meth:`integration_transform`). A relative orbit keeps digits there
        that :attr:`state`, the same states referred to the origin, rounds
        away: referred to the origin, an orbiter's position is its offset
        from the center plus the center's distance from the origin, held to
        the precision of that distance. Static entries are those of
        :attr:`state`. Without ``integration_centers`` this is :attr:`state`.
        Its first row is :attr:`integrated_state0`.

        :base: Propagator
        :type: np.ndarray
        """
        return self._integrated_state

    @property
    def integrated_STM0(self) -> numpy.ndarray:
        """
        The initial STM in the integrated coordinates, flattened like
        :attr:`STM0`.

        With ``integration_centers`` this is :math:`W_0 = T \\Phi_0 T^{-1}`
        (see :meth:`integration_transform`); without, it is :attr:`STM0`.
        Setting it starts the integration from :math:`W_0` as given and sets
        :attr:`STM0` to :math:`T^{-1} W_0 T`. Formed from :attr:`STM0`
        instead, :math:`W_0` would lack the digits :attr:`STM0` cannot hold
        (see :attr:`integrated_STM`), so an arc that continues another in the
        same coordinates starts from that arc's last :attr:`integrated_STM`
        through this setter. The value set holds until :attr:`STM0` is set
        again (:meth:`reinitialize` or its setter) or the integrated
        coordinates change; :attr:`STM0` then rules. ``None`` sets the
        identity.

        :base: Propagator
        :type: np.ndarray
        """
        W0 = self._integrated_STM0_seed()
        if W0 is not None:
            return W0.reshape(-1).copy()
        n = self._full_state_vector.size
        W0 = self._STM0.reshape(n, n).copy()
        return self._center_columns(self._center_rows(W0, True)).reshape(-1)

    @integrated_STM0.setter
    def integrated_STM0(self, value: numpy.ndarray | None) -> None:
        """Flattened or square; ``None`` sets the identity."""
        n = self._full_state_vector.size
        if value is None:
            W0 = np.identity(n)
        else:
            W0 = np.array(value, dtype=float).reshape(n, n)
        self._integrated_STM0 = (W0, self.integration_transform())
        Phi0 = self._uncenter_columns(self._uncenter_rows(W0.copy(), True))
        self._STM0 = Phi0.reshape(n**2)
        self._reset_integration_state()

    @property
    def integrated_state0(self) -> numpy.ndarray:
        """
        The initial state in the integrated coordinates, laid out as the full
        state.

        With ``integration_centers`` this is :math:`z_0 = T y_0`, from the
        initial state :math:`y_0` of :attr:`full_state_vector` (see
        :meth:`integration_transform`); without, it is :math:`y_0`. Setting
        it starts the integration from :math:`z_0` as given. Formed from
        :math:`y_0` instead, :math:`z_0` would lack the digits :math:`y_0`
        cannot hold (see :attr:`integrated_state`), so an arc that continues
        another in the same coordinates starts from that arc's last
        :attr:`integrated_state` through this setter. :attr:`full_state_vector`
        is left as it is, holding the same state referred to the origin to
        the precision that allows; the first row of :attr:`state` is then
        :math:`T^{-1} z_0`. Only the dynamic entries are integrated: static
        ones keep the values of :attr:`full_state_vector`. The value set
        holds until a new initial state is given (:meth:`reinitialize` with
        ``state_vector``) or the integrated coordinates change; ``None``
        clears it.

        :base: Propagator
        :type: np.ndarray
        """
        z0 = self._integrated_state0_seed()
        if z0 is not None:
            return z0.copy()
        y0 = numpy.array(self._full_state_vector.values0.values, dtype=float)
        return self._center_rows(y0.reshape(-1), True)

    @integrated_state0.setter
    def integrated_state0(self, value: numpy.ndarray | None) -> None:
        """Laid out as the full state; ``None`` clears it."""
        if value is None:
            self._integrated_state0 = None
            return
        z0 = numpy.array(value, dtype=float).reshape(-1)
        if z0.size != self._full_state_vector.size:
            raise ValueError(
                f"integrated_state0 has {z0.size} entries; the full state has "
                f"{self._full_state_vector.size}."
            )
        self._integrated_state0 = (z0, self.integration_transform())

    def integration_transform(self, inverse: bool = False) -> numpy.ndarray:
        """
        The matrix :math:`T` taking the full state referred to the origin to
        the integrated coordinates, :math:`z = T y`.

        Its entries are 0 and :math:`\\pm 1`: each body in
        ``integration_centers`` has its center's position and velocity
        subtracted. Without ``integration_centers`` it is the identity.

        Parameters
        ----------
        inverse : bool, optional
            Return :math:`T^{-1}` instead. Default False.

        Returns
        -------
        numpy.ndarray
            ``(n, n)``, with ``n`` the full state size; a new array.
        """
        eye = np.identity(self._full_state_vector.size)
        if inverse:
            return self._uncenter_rows(eye, True)
        return self._center_rows(eye, True)

    def _integrated_STM0_seed(self) -> numpy.ndarray | None:
        """
        The ``(n, n)`` matrix last given to :attr:`integrated_STM0`, while
        the integrated coordinates are still the ones it was given in;
        otherwise None.
        """
        if self._integrated_STM0 is None:
            return None
        W0, T = self._integrated_STM0
        if not np.array_equal(T, self.integration_transform()):
            return None
        return W0

    def _integrated_state0_seed(self) -> numpy.ndarray | None:
        """
        The full-layout vector last given to :attr:`integrated_state0`, while
        the integrated coordinates are still the ones it was given in;
        otherwise None.
        """
        if self._integrated_state0 is None:
            return None
        z0, T = self._integrated_state0
        if not np.array_equal(T, self.integration_transform()):
            return None
        return z0

    @property
    def integration_centers(self) -> dict:
        """
        Bodies integrated relative to another propagated body.

        ``{spice_id: center_spice_id}``, a copy, empty when every body is
        integrated relative to the propagation origin. It is accepted back by
        the ``integration_centers`` argument, so a propagator rebuilt from this
        one's settings integrates in the same coordinates.

        :base: Propagator
        :type: dict
        """
        return dict(self._integration_centers)

    @integration_centers.setter
    def integration_centers(self, value: dict | None) -> None:
        """Shorthand for ``reinitialize(integration_centers=value)``; ``None``
        clears the centers, as at construction."""
        self.reinitialize(integration_centers={} if value is None else value)

    @property
    def propagated_state_array(self) -> StateArray:
        """
        State array corresponding to the propagated solution.

        :base: Propagator
        :type: np.ndarray
        """
        return self._propagated_state_array

    @property
    def mass_profile(self) -> object | None:
        """
        Mass profile of the spacecraft.

        :base: Propagator
        :type: SCBPolynomial
        """
        return self._mass_profile

    # --- Configuration ---
    @property
    def dynamics_mode_list(self) -> list[str]:
        """
        List of active dynamics modes during propagation.

        :base: Propagator
        :type: list[str]
        """
        return self._dynamics_mode_list

    @property
    def force_models(self) -> list[ForceModel]:
        """
        Force model used for propagation.

        :base: Propagator
        :type: scb.ForceModel
        """
        return self._force_models

    @force_models.setter
    def force_models(self, value: Union[ForceModel, Sequence[ForceModel]]) -> None:
        """
        Shorthand for ``reinitialize(force_models=value)``. The models are
        used as given (not copied) and re-bound to the current state.
        """
        self.reinitialize(force_models=value)

    # ----------------------#
    # endregion Properties #
    # ----------------------#

    # ----------------#
    # region Methods #
    # ----------------#

    def _convert_to_original_frames(self, propagated_state):
        """
        Converts the position and velocity components of the propagated state back
        to their original frames, each body's pair together, and every
        component back to its original units.

        Parameters
        ----------
        propagated_state : StateArray
            The state array after propagation in the base frame.

        Returns
        -------
        StateArray
            A new state array with components converted back to their original frames.
        """
        components = list(propagated_state.state)
        restored_state = StateArray.convert_components_frames(
            components,
            [self._original_frames.get(i, self._base_frame) for i in range(len(components))],
            propagated_state.epoch,
            self._prop_origin,
        )
        restored_state = Propagator._components_in_units(restored_state, self._original_units_of)

        # Reinitialize a new state vector with restored components
        return StateArray(
            epoch=propagated_state.epoch,
            origin=self._prop_origin,
            state=StateDefinition.from_components(restored_state),
        )

    def _precompute_indices(self):
        """
        Precompute and return indices for position, reduced state, and full state vectors. In addition,
        precompute which rows of the State Transition Matrix (STM) correspond to dynamic derivatives.

        :returns: A tuple of dictionaries containing precomputed indices.
        """
        reduced_indices_map = {
            (param[0], param[-1].spice_id): self._reduced_state_vector.find_indices(
                param[0], param[-1], flag_dot=False
            )
            for param in self._reduced_state_vector.state_definition
        }

        reduced_indices_dot_map = {
            (param[0], param[-1].spice_id): self._reduced_state_vector.find_indices(
                param[0], param[-1], flag_dot=True
            )
            for param in self._reduced_state_vector.state_dot_definition
        }

        indices_map = {
            (param[0], param[-1].spice_id): self.full_state_vector.find_indices(
                param[0], param[-1], flag_dot=False
            )
            for param in self.full_state_vector.state_definition
        }

        indices_dot_map = {
            (param[0], param[-1].spice_id): self.full_state_vector.find_indices(
                param[0], param[-1], flag_dot=True
            )
            for param in self.full_state_vector.state_dot_definition
        }

        # Precompute which STM rows correspond to dynamic derivatives
        stm_dyn_rows = []
        for param_dot in self.full_state_vector.state_dot_definition:
            name, _, _, dynamics_type, body = param_dot
            if dynamics_type != "dynamic":
                continue
            row_start, row_end = indices_dot_map.get(
                (name, body.spice_id), (None, None)
            )
            if None in (row_start, row_end):
                raise ValueError(
                    f"STM row indices not found for dynamic derivative '{name}' and body {body}."
                )
            stm_dyn_rows.extend(range(row_start, row_end))

        stm_dynamic_rows = np.array(stm_dyn_rows, dtype=int)

        return (
            reduced_indices_map,
            reduced_indices_dot_map,
            indices_map,
            indices_dot_map,
            stm_dynamic_rows,
        )

    def _precompute_ode_cache(self) -> None:
        """
        Build per-integration caches used inside ode() on every step.

        Called once from __init__ and reinitialize() so that ode() itself
        only does work that changes with the state (force evaluations, matmuls).
        """
        (
            reduced_indices_map,
            reduced_indices_dot_map,
            indices_map,
            indices_dot_map,
            _,
        ) = self._precompute_indices()

        # Template that ode() copies each step and overwrites with the
        # integrated (dynamic) slices. Its STATIC entries are the only source
        # of static parameter values seen by the force models, so it has to be
        # rebuilt here rather than only in __init__: reinitialize() is how the
        # OD filter feeds an updated estimate back in between iterations, and a
        # stale template silently pins every estimated static parameter at its
        # a priori value. The filter then re-derives the same correction every
        # iteration and never converges.
        self._y_full0 = self.full_state_vector.values0.values.copy().reshape(-1)

        self._n_full = self._full_state_vector.size
        self._n_red = self._reduced_state_vector.size
        self._full_indices_map = indices_map
        self._arc_stm = None
        primary_sid = getattr(self._primary_body, "spice_id", None)

        # Force model per body spice_id (avoids linear scan every ODE call)
        self._fm_cache = {}
        all_dots = list(self._full_state_vector.state_dot_definition) + list(
            self._reduced_state_vector.state_dot_definition
        )
        for p in all_dots:
            body = p[-1]
            sid = getattr(body, "spice_id", None)
            if sid not in self._fm_cache:
                try:
                    self._fm_cache[sid] = self._get_force_model_for_body(body)
                except (ValueError, TypeError):
                    self._fm_cache[sid] = None

        # Red → full index mapping as a flat list (avoids dict.get per ODE call)
        self._red_to_full_slices = []
        for key, (i0r, i1r) in reduced_indices_map.items():
            i0f, i1f = indices_map.get(key, (None, None))
            if None not in (i0f, i1f):
                self._red_to_full_slices.append((i0r, i1r, i0f, i1f))

        # Dynamics plan — one entry per reduced state_dot that is "dynamic".
        # Tuple layout:
        #   velocity    : ("velocity",    s, e, vel_s, vel_e)
        #   acceleration: ("acceleration",s, e, pos_s, pos_e, fm, body)
        #   other param : ("param",       s, e, pos_s, pos_e, fm, body, name)
        self._dyn_plan = []
        for param_dot in self._reduced_state_vector.state_dot_definition:
            name, _, _, dynamics_type, body = param_dot
            if dynamics_type != "dynamic":
                continue
            sid = getattr(body, "spice_id", None)
            pos_s, pos_e = reduced_indices_map.get(("position", sid), (None, None))
            s, e = reduced_indices_dot_map.get((name, sid), (None, None))
            fm = self._fm_cache.get(sid)
            if name != "velocity" and fm is None:
                owner = getattr(body, "name", sid)
                if name == "acceleration":
                    what = f"The position and velocity of {owner} are"
                else:
                    what = f"'{name.removesuffix('_dot')}' of {owner} is"
                raise self.MissingForceModelError(
                    f"{what} declared dynamic, but no force model propagates "
                    f"{owner}, so nothing gives a rate. Add a force model for "
                    "it, or declare the component static."
                )
            if name == "velocity":
                vel_s, vel_e = reduced_indices_map.get(("velocity", sid), (None, None))
                self._dyn_plan.append(("velocity", s, e, vel_s, vel_e))
            elif name == "acceleration":
                self._dyn_plan.append(
                    ("acceleration", s, e, pos_s, pos_e, fm, body)
                )
            else:
                self._dyn_plan.append(
                    (
                        "param",
                        s,
                        e,
                        pos_s,
                        pos_e,
                        fm,
                        body,
                        self._force_model_name(name, sid),
                    )
                )

        # Analytic plan: (row_s, row_e, model, body, rate slice or None) per
        # Gauss-Markov acceleration; the rates are read from the initial state
        self._gm_state = self._force_model_state(self._y_full0)
        self._analytic_plan = []
        for i in self._analytic_indices:
            name, _, _, _, body, _ = self._full_state_vector.state[i]
            sid = getattr(body, "spice_id", None)
            mode = self._analytic_model(name)[0]
            model = getattr(self._fm_cache.get(sid), "force_models", {}).get(mode)
            if model is None:
                raise self.MissingEvolutionModelError(
                    f"'{name}' is declared dynamic, but '{mode}', which evolves "
                    f"it, is not enabled in the force model of body {sid}. "
                    "Enable it, or declare the acceleration static."
                )
            row_s, row_e = indices_map[(name, sid)]
            self._analytic_plan.append(
                (row_s, row_e, model, body, self._analytic_beta_slice(name, sid, indices_map))
            )
        analytic_rows = {(entry[0], entry[1]) for entry in self._analytic_plan}
        # Values at the arc's start, and the rows of the dense STM
        self._analytic_start = [
            self._y_full0[entry[0] : entry[1]].copy() for entry in self._analytic_plan
        ]
        self._analytic_fill = self._analytic_fill_entries(numpy.arange(self._n_full))

        # STM plan — one row-block entry per integrated state_dot.
        # col_entries: list of (partial_name_str, col_s, col_e) — strings prebuilt here.
        self._stm_plan = []
        for param_dot in self._full_state_vector.state_dot_definition:
            dot_name, _, _, dynamics_type, dot_body = param_dot
            if dynamics_type != "dynamic":
                continue
            dot_sid = getattr(dot_body, "spice_id", None)
            row_s, row_e = indices_dot_map.get((dot_name, dot_sid), (None, None))
            # Closed-form rows are filled, not integrated
            if (row_s, row_e) in analytic_rows:
                continue
            pos_s, pos_e = reduced_indices_map.get(("position", dot_sid), (None, None))
            if None in (pos_s, pos_e):
                pos_s, pos_e = reduced_indices_map.get(
                    ("position", primary_sid), (None, None)
                )
            fm = self._fm_cache.get(dot_sid)
            col_entries = []
            for param in self._full_state_vector.state_definition:
                var_name = param[0]
                var_body = param[-1]
                var_sid = getattr(var_body, "spice_id", None)
                # A dormant parameter has no partials: its columns stay zero,
                # so its STM block remains the identity.
                if (var_name, var_sid) in self._dormant_parameters:
                    continue
                col_s, col_e = indices_map.get((var_name, var_sid), (None, None))
                if None not in (col_s, col_e):
                    pname = (
                        f"{self._force_model_name(dot_name, dot_sid)}@{dot_sid}_by_"
                        f"{self._force_model_name(var_name, var_sid)}@{var_sid}"
                    )
                    col_entries.append((pname, col_s, col_e))
            self._stm_plan.append(
                (row_s, row_e, pos_s, pos_e, fm, dot_body, col_entries)
            )

        # First ode() call prunes structurally-None partial entries from the plan.
        self._stm_plan_pruned = False

        # Cache env-var flag so ode() doesn't hit os.environ every step
        self._check_partials = os.environ.get("check_force_model_partials") == "TRUE"

        # Partials-check plan — each force model is checked at the position of
        # the body it propagates: (fm, pos_s, pos_e, body).
        self._check_plan = [
            (entry[5], entry[3], entry[4], entry[6])
            for entry in self._dyn_plan
            if entry[0] == "acceleration" and entry[5] is not None
        ]

        # Bodies integrated relative to another propagated body
        self._center_plan = self._build_center_plan(reduced_indices_map, indices_map)
        self._translation_plan = self._build_translation_plan(
            reduced_indices_map, indices_map, indices_dot_map
        )

    def _dormant_among(self, carried: frozenset) -> frozenset:
        """
        The carried parameters that do not act on this arc.

        A carried parameter is dormant, with one exception. A force that acts
        on this arc is scaled by its scale factor whether or not the arc
        declares it, so a carried ``eta_srp``, ``eta_thermal`` or
        ``eta_antenna`` whose model is enabled for its spacecraft is not
        dormant: holding it constant while the force ran at another value
        would propagate an arc inconsistent with the estimate on either side.

        The scale factor stays dormant when the arc declares one of its own
        for the same spacecraft (``eta_srp2`` on an arc ``eta_srp1`` is carried
        through), or when several carried ones share the base name, since the
        model reads a single value.

        Parameters
        ----------
        carried : frozenset
            ``(name, spice_id)`` of the components carried through this arc.

        Returns
        -------
        frozenset
            The ``(name, spice_id)`` of the dormant ones.
        """
        if not carried:
            return frozenset()

        modes_of = {}
        for fm in self._force_models:
            primary = getattr(fm, "primary_body", None) or getattr(
                fm, "main_spacecraft", None
            )
            modes_of.setdefault(getattr(primary, "spice_id", None), set()).update(
                getattr(fm, "dynamics_mode_list", [])
            )

        # Scale factors in the state, per (base name, owner): those the arc
        # declares and those carried through it.
        declared = set()
        candidates = {}
        for entry in self._full_state_vector.state_definition:
            name = entry[0]
            sid = getattr(entry[-1], "spice_id", None)
            base = StateDefinition.numbered_base_name(name)
            if base not in self._SCALE_FACTOR_MODELS:
                continue
            if (name, sid) in carried:
                candidates.setdefault((base, sid), []).append((name, sid))
            else:
                declared.add((base, sid))

        acting = {
            keys[0]
            for (base, sid), keys in candidates.items()
            if len(keys) == 1
            and (base, sid) not in declared
            and modes_of.get(sid, set()).intersection(self._SCALE_FACTOR_MODELS[base])
        }
        return frozenset(carried) - acting

    @classmethod
    def _normalize_integration_centers(cls, integration_centers) -> dict:
        """
        ``integration_centers`` keyed and valued by SPICE ID.

        Parameters
        ----------
        integration_centers : dict or None
            ``{body: center}``, bodies or SPICE IDs on either side.

        Returns
        -------
        dict
            ``{spice_id: center_spice_id}``; empty for ``None``.
        """
        if integration_centers is None:
            return {}
        if not isinstance(integration_centers, dict):
            raise cls.IntegrationCenterError(
                "integration_centers must be a dict {body: center}, got "
                f"{type(integration_centers).__name__}."
            )
        return {
            getattr(body, "spice_id", body): getattr(center, "spice_id", center)
            for body, center in integration_centers.items()
        }

    def _build_center_plan(self, reduced_indices_map, indices_map) -> list:
        """
        Rows to difference for the bodies integrated relative to a center.

        The integrator works on :math:`z = T y`, where :math:`y` is the state
        referred to the propagation origin and :math:`T` replaces the position
        and velocity of each body in ``integration_centers`` by their values
        relative to its center. :math:`T` is unit lower triangular once the
        bodies are ordered by their depth in the chain of centers, so both it
        and its inverse are applied exactly as row differences and sums.

        Parameters
        ----------
        reduced_indices_map, indices_map : dict
            ``(name, spice_id) -> (start, end)`` in the reduced and the full
            state.

        Returns
        -------
        list of tuple
            ``(spice_id, center_spice_id, reduced_pairs, full_pairs)``, centers
            before the bodies integrated relative to them. Each ``pairs`` is
            ``((position_body, position_center), (velocity_body,
            velocity_center))`` as slices.
        """
        centers = self._integration_centers
        if not centers:
            return []

        plan = []
        for sid, center_sid in centers.items():
            # Depth in the chain of centers, which has to end at a body
            # integrated relative to the propagation origin.
            chain = [sid]
            while chain[-1] in centers:
                if centers[chain[-1]] in chain:
                    raise self.IntegrationCenterError(
                        f"integration_centers closes a cycle through {chain}: a "
                        "body cannot be integrated relative to itself or to a "
                        "body integrated relative to it."
                    )
                chain.append(centers[chain[-1]])

            reduced_pairs, full_pairs = [], []
            for name in ("position", "velocity"):
                for key in ((name, sid), (name, center_sid)):
                    if key not in reduced_indices_map or key not in indices_map:
                        raise self.IntegrationCenterError(
                            f"integration_centers pairs {sid} with {center_sid}, "
                            f"but the {name} of {key[1]} is not propagated."
                        )
                reduced_pairs.append(tuple(
                    slice(*reduced_indices_map[(name, s_id)]) for s_id in (sid, center_sid)
                ))
                full_pairs.append(tuple(
                    slice(*indices_map[(name, s_id)]) for s_id in (sid, center_sid)
                ))
            plan.append((len(chain), sid, center_sid, tuple(reduced_pairs), tuple(full_pairs)))

        plan.sort(key=lambda entry: entry[0])
        return [entry[1:] for entry in plan]

    def _build_translation_plan(
        self, reduced_indices_map, indices_map, indices_dot_map
    ) -> list:
        """
        Blocks of :math:`A T^{-1}` that :meth:`ode` evaluates in one piece.

        A column of :math:`A T^{-1}` belonging to the position of a center
        :math:`k` is the sum of the columns of :math:`A` belonging to the
        positions of :math:`k` and of every body integrated relative to it,
        directly or down a chain of centers: the sensitivity to a common
        translation of the lot. In the acceleration rows of those same bodies
        the sum cancels the attraction of every body that moves along, so it
        is evaluated as the translation partial of the force model
        (:meth:`~scarabaeus.ForceModelTranslation._compute_total_acceleration_partial_by_translation`),
        in which those terms are left out, instead of being summed. Summed,
        the center's gradient at a close orbiter would cancel against its
        negative and leave only a few correct digits of the distant bodies'
        tidal gradient, which drives the coupling block of :math:`W`.

        Parameters
        ----------
        reduced_indices_map, indices_map, indices_dot_map : dict
            ``(name, spice_id) -> (start, end)`` in the reduced state, the
            full state and the full state derivative.

        Returns
        -------
        list of tuple
            ``(acceleration_rows, center_position_columns, position, fm, body,
            translated)`` per center and per body translated with it whose
            acceleration is integrated: the block's slices in the full state
            derivative and the full state, the body's position slice in the
            reduced state, its force model and the body, and the SPICE IDs of
            the bodies translated together.
        """
        centers = self._integration_centers
        if not centers:
            return []

        def passes_through(sid, center_sid):
            while sid in centers:
                sid = centers[sid]
                if sid == center_sid:
                    return True
            return False

        accelerated = {
            getattr(body, "spice_id", None): body
            for name, _, _, dynamics_type, body
            in self._full_state_vector.state_dot_definition
            if name == "acceleration" and dynamics_type == "dynamic"
        }

        plan = []
        for center_sid in sorted(set(centers.values())):
            translated = frozenset(
                [center_sid] + [sid for sid in centers if passes_through(sid, center_sid)]
            )
            for sid in sorted(translated):
                fm = self._fm_cache.get(sid)
                if sid not in accelerated or fm is None:
                    continue
                plan.append((
                    slice(*indices_dot_map[("acceleration", sid)]),
                    slice(*indices_map[("position", center_sid)]),
                    slice(*reduced_indices_map[("position", sid)]),
                    fm,
                    accelerated[sid],
                    translated,
                ))
        return plan

    def _center_rows(self, X, full: bool, plan=None):
        """
        :math:`T X` in place, on the leading axis of ``X``.

        Parameters
        ----------
        X : numpy.ndarray
            Rows laid out as the reduced state (``full=False``) or the full
            state (``full=True``).
        full : bool
            Which layout ``X`` has.
        plan : list, optional
            The center plan to apply, laid out as ``_center_plan``; default
            that one. An arc of a :attr:`structured_STM` passes its own, on
            its local columns.

        Returns
        -------
        numpy.ndarray
            ``X``, modified.
        """
        k = 3 if full else 2
        # Deepest first, so each center row still holds its own coordinates
        for entry in reversed(self._center_plan if plan is None else plan):
            for rows, center_rows in entry[k]:
                X[rows] -= X[center_rows]
        return X

    def _uncenter_rows(self, X, full: bool, plan=None):
        """
        :math:`T^{-1} X` in place, on the leading axis of ``X``; the inverse
        of :meth:`_center_rows`.
        """
        k = 3 if full else 2
        # Centers first, so each center row is already back in its own coordinates
        for entry in self._center_plan if plan is None else plan:
            for rows, center_rows in entry[k]:
                X[rows] += X[center_rows]
        return X

    def _center_columns(self, X, plan=None):
        """
        :math:`X T^{-1}` in place, on the second axis of ``X``, laid out as
        the full state: the columns of an STM taken from derivatives with
        respect to the initial state referred to the origin to derivatives
        with respect to the initial integrated coordinates.

        Parameters
        ----------
        X : numpy.ndarray
            ``(n_full, n_full, ...)`` array.

        Returns
        -------
        numpy.ndarray
            ``X``, modified.
        """
        # T^-1 is the product of the row sums of _uncenter_rows; applied from
        # the right, they act on the center columns, deepest pair first.
        for entry in reversed(self._center_plan if plan is None else plan):
            for cols, center_cols in entry[3]:
                X[:, center_cols] += X[:, cols]
        return X

    def _uncenter_columns(self, X, plan=None):
        """
        :math:`X T` in place, on the second axis of ``X``; the inverse of
        :meth:`_center_columns`.
        """
        for entry in self._center_plan if plan is None else plan:
            for cols, center_cols in entry[3]:
                X[:, center_cols] -= X[:, cols]
        return X

    def _uncenter_state(self, z):
        """
        Reduced state from the integrated one, with the position residuals.

        The position of a body integrated relative to a center is the rounded
        sum of the two; the rounding error of that sum is recovered exactly by
        the TwoSum algorithm (Knuth, TAOCP vol. 2, 4.2.2) and handed to the
        force models as the body's position residual, so that
        ``position + residual`` is the exact sum.

        Parameters
        ----------
        z : numpy.ndarray
            ``(n_red,)`` integrated reduced state.

        Returns
        -------
        y : numpy.ndarray
            ``(n_red,)`` reduced state referred to the propagation origin.
        residuals : dict
            ``("position_residual", spice_id) -> (3,)`` residual, in the
            position's units, for each body in ``integration_centers``.
        """
        y = numpy.array(z, dtype=float)
        residual = {}
        for sid, center_sid, ((pos, pos_c), (vel, vel_c)), _ in self._center_plan:
            a, b = y[pos_c], y[pos]
            total = a + b
            b_virtual = total - a
            error = (a - (total - b_virtual)) + (b - b_virtual)
            center_residual = residual.get(center_sid)
            residual[sid] = (
                error if center_residual is None else error + center_residual
            )
            y[pos] = total
            y[vel] += y[vel_c]
        return y, {
            ("position_residual", sid): value for sid, value in residual.items()
        }

    def _force_model_state(self, y_full: np.ndarray) -> dict:
        """
        Direct representation of the full state, as the force models see it.

        Dormant parameters are left out. Force models resolve numbered burn
        parameters by their base name (``k_thrust1`` answers a lookup of
        ``k_thrust``), so a thrust group merely carried through another burn arc
        would otherwise drive that arc's thrust. The other numbered parameters
        go in under their base name (``eta_srp2`` as ``eta_srp``), the only
        one their models read.

        Parameters
        ----------
        y_full : np.ndarray
            Flat full state vector.

        Returns
        -------
        dict
            Mapping ``(name, spice_id)`` to the component values.
        """
        state = self._full_state_vector._make_direct_representation(y_full)
        for key in self._dormant_parameters:
            state.pop(key, None)
        for key, base_key in self._fm_aliases.items():
            state[base_key] = state.pop(key)
        return state

    def _numbered_aliases(self) -> dict:
        """
        Base-name keys of the numbered force-model parameters.

        A numbered parameter (``eta_srp2``, ``a_pfogm2``, ...) is a parameter
        of its own, with its own a priori, but its model still reads the base
        name (:attr:`StateDefinition.NUMBERED_PARAMETER_PATTERN`).

        Returns
        -------
        dict
            Mapping ``(name, spice_id)`` to ``(base_name, spice_id)`` for each
            numbered, non-dormant component of the full state.

        Raises
        ------
        DuplicateNumberedParameterError
            If two active components of the state share a base name and owner.
        """
        aliases = {}
        seen = {}
        for entry in self._full_state_vector.state_definition:
            name = entry[0]
            base = StateDefinition.numbered_base_name(name)
            sid = getattr(entry[-1], "spice_id", None)
            if base is None or (name, sid) in self._dormant_parameters:
                continue
            if (base, sid) in seen:
                raise self.DuplicateNumberedParameterError(
                    f"The state holds both '{seen[(base, sid)]}' and '{name}' "
                    f"for body {sid}, but the force model reads only one "
                    f"'{base}'. Declare one of them per segment."
                )
            seen[(base, sid)] = name
            if name != base:
                aliases[(name, sid)] = (base, sid)
        return aliases

    def _force_model_name(self, name: str, spice_id) -> str:
        """
        Name a state or state-derivative component goes by in the force models.

        Parameters
        ----------
        name : str
            Component name, e.g. ``"eta_srp2"`` or ``"u_vec2_dot"``.
        spice_id : int or None
            SPICE ID of the component's owner.

        Returns
        -------
        str
            The base name for a numbered force-model parameter
            (``"u_vec_dot"`` for ``"u_vec2_dot"``), otherwise ``name``.
        """
        stem = name[: -len("_dot")] if name.endswith("_dot") else name
        alias = self._fm_aliases.get((stem, spice_id))
        return name if alias is None else alias[0] + name[len(stem) :]

    def list_forces(self) -> dict:
        """
        The forces acting on each integrated object, as readable labels.

        Returns
        -------
        dict
            Maps the name of every object whose position is integrated — the
            spacecraft and any celestial body propagated alongside it — to
            the labels of the forces its force model applies, in that model's
            :attr:`~scarabaeus.ForceModelTranslation.dynamics_mode_list` order.
            Entries follow state order.

        See Also
        --------
        scarabaeus.ForceModelTranslation.list_forces : The labels of one force model.
        scarabaeus.MissionSequence.list_forces : The same listing, leg by leg.

        Notes
        -----
        The labels are those of
        :meth:`~scarabaeus.ForceModelTranslation.list_forces` on the bound
        force models, so they reflect what acts during propagation rather
        than what was configured: the origin's point-mass term reinstated
        next to a non-central harmonics field, the integrated bodies added to
        the third-body term, a harmonics truncation clamped by its file.

        Examples
        --------
        >>> prop.list_forces()
        {'ORCCA': ['ThreeBodyGravity(SUN, MOON)', 'CannonballSRP', 'PointMassGravity(EARTH)'],
         'Moon': ['ThreeBodyGravity(SUN)', 'PointMassGravity(EARTH)']}
        """
        forces, seen = {}, set()
        for name, _, _, dynamics, owner, _ in self._full_state_vector.state:
            sid = getattr(owner, "spice_id", None)
            if name != "position" or dynamics != "dynamic" or sid in seen:
                continue
            seen.add(sid)
            fm = self._fm_cache.get(sid)
            forces[owner.name] = fm.list_forces() if fm is not None else []
        return forces

    def _get_force_model_for_body(self, body) -> ForceModel:
        """
        Select the ForceModel instance responsible for the given body.

        Priority:
        1. A model whose `primary_body` or `main_spacecraft` has the same spice_id.

        Raises
        ------
        ValueError
            If no suitable ForceModel is found for the given body,
            except when `body` is a GroundStation (force model not applicable).
        """
        if body is None:
            raise ValueError("Cannot select ForceModel for body=None.")

        # Skip GroundStations silently — no force model is expected
        if isinstance(body, GroundStation):
            return None

        body_spice_id = getattr(body, "spice_id", None)

        for fm in self._force_models:
            primary = getattr(fm, "primary_body", None) or getattr(
                fm, "main_spacecraft", None
            )
            if primary is not None:
                if getattr(primary, "spice_id", None) == body_spice_id:
                    return fm

        raise ValueError(
            f"No ForceModel configured for body {getattr(body, 'name', body)} "
            f"(spice_id={body_spice_id}). "
            "Make sure you created a ForceModel for this object and added it to Propagator(force_models=...)."
        )

    def _ode_state(self, y_red, epoch=None):
        """
        The reduced state referred to the origin, and the full state as the
        force models see it, from the integrated reduced state.

        The Gauss-Markov accelerations, which are not in the reduced state,
        take their values at ``epoch`` (see :meth:`_analytic_values`).

        Parameters
        ----------
        y_red : numpy.ndarray
            ``(n_red,)`` reduced state in the integrated coordinates.
        epoch : float, optional
            TDB seconds past J2000; needed while an arc is integrated.

        Returns
        -------
        y_state : numpy.ndarray
            ``(n_red,)`` reduced state referred to the propagation origin.
        full_state : dict
            See :meth:`_force_model_state`, with the position residuals of
            the bodies in ``integration_centers``.
        """
        if self._center_plan:
            y_state, position_residuals = self._uncenter_state(y_red)
        else:
            y_state = y_red

        # Expand reduced → full state using precomputed slice list
        y_full = self._y_full0.copy()
        for i0r, i1r, i0f, i1f in self._red_to_full_slices:
            y_full[i0f:i1f] = y_state[i0r:i1r]
        for entry, value in zip(self._analytic_plan, self._analytic_values(epoch)):
            y_full[entry[0] : entry[1]] = value
        full_state = self._force_model_state(y_full)
        if self._center_plan:
            full_state.update(position_residuals)
        return y_state, full_state

    def _analytic_values(self, epoch=None, tau=None) -> list:
        """
        The Gauss-Markov accelerations, one array per entry of the analytic
        plan, ``tau`` seconds after the start of the arc being integrated.

        They are their values at the arc's start moved on by their model's
        transition (:meth:`~scarabaeus.FirstOrderGaussMarkov._transition`).
        ``tau`` is the arc's clock, integrated with the state, not ``epoch``
        minus the arc's start: an ephemeris epoch is rounded at about 1e-7 s,
        which the decay would turn into noise in the STM rows that the
        integrator's error control resolves with ever smaller steps.

        Parameters
        ----------
        epoch : float, optional
            TDB seconds past J2000, which selects a piecewise model's batch.
        tau : float, optional
            Seconds since the arc's start, negative backward; the clock being
            integrated by default. Outside an arc, with no clock, the values at
            the start are returned as they are.

        Returns
        -------
        list of numpy.ndarray
        """
        if tau is None:
            tau = self._arc_clock
        # Outside an arc: the values at its start
        if tau is None:
            return self._analytic_start
        # Decay since the arc's start times the start value
        return [
            model._transition(self._gm_state, body, epoch, tau)[0] * start
            for (_, _, model, body, _), start in zip(
                self._analytic_plan, self._analytic_start
            )
        ]

    def _analytic_fill_entries(self, loc) -> list:
        """
        Where the rows :meth:`_fill_analytic` fills sit in an STM or a block
        of one.

        Parameters
        ----------
        loc : numpy.ndarray
            ``(n_full,)``: the row of each full-state index in the matrix, or
            -1 for one it does not hold.

        Returns
        -------
        list of tuple
            ``(plan index, model, body, elements, rows, rate rows or None)``
            per Gauss-Markov acceleration with rows in the matrix: which of
            its elements those are, their rows, and the row of the decay rate
            each one reads.

        Raises
        ------
        StructuredSTMError
            If the matrix holds an acceleration's row without the row of its
            decay rate.
        """
        entries = []
        for j, (row_s, row_e, model, body, beta) in enumerate(self._analytic_plan):
            # Rows of this acceleration in the matrix, -1 where not held
            r = loc[row_s:row_e]
            elements = numpy.flatnonzero(r >= 0)
            if elements.size == 0:
                continue
            beta_rows = None
            if beta is not None:
                # One rate per element, or one for every axis
                if beta[1] - beta[0] == row_e - row_s:
                    beta_full = beta[0] + elements
                else:
                    beta_full = numpy.full(elements.size, beta[0])
                beta_rows = loc[beta_full]
                if numpy.any(beta_rows < 0):
                    raise self.StructuredSTMError(
                        f"State entries {row_s}..{row_e} decay at rates the "
                        "block of the structured STM does not hold."
                    )
            entries.append((j, model, body, elements, r[elements], beta_rows))
        return entries

    def _fill_analytic(self, W, entries, epoch, tau) -> numpy.ndarray:
        """
        The STM rows of the Gauss-Markov accelerations, ``tau`` seconds after
        the start of the arc being integrated.

        An acceleration follows its model's transition
        :math:`a(t) = D(\\tau)\\, a(t_s)` from the arc's start :math:`t_s`, a
        diagonal decay that depends on the decay rates :math:`\\beta` only.
        Its STM rows are not integrated: the integrator holds them, and those
        of :math:`\\beta`, which is static, at their values at :math:`t_s`.
        Differentiating the transition by the initial state gives

        .. math::

            \\Phi_a(t) = D(\\tau)\\, \\Phi_a(t_s)
                + \\mathrm{diag}\\left(\\frac{\\partial D(\\tau)}{\\partial \\beta}
                \\, a(t_s)\\right) \\Phi_\\beta(t_s),

        the second term only when :math:`\\beta` is in the state. Both terms
        are linear in the rows of the STM, so this holds for the integrated
        STM :math:`T \\Phi T^{-1}` with ``integration_centers`` too, whose
        translation :math:`T` leaves those rows alone, and for the block of a
        :attr:`structured_STM`, whose rows of the accelerations' batches and
        rates it holds together.

        Parameters
        ----------
        W : numpy.ndarray
            STM, or block of one, with the rows held at the arc's start;
            overwritten.
        entries : list
            From :meth:`_analytic_fill_entries` for ``W``.
        epoch : float
            TDB seconds past J2000, which selects a piecewise model's batch.
        tau : float
            Seconds since the arc's start, from the arc's clock.

        Returns
        -------
        numpy.ndarray
            ``W``, with the Gauss-Markov rows at ``tau``.
        """
        for j, model, body, elements, rows, beta_rows in entries:
            decay, ddecay_dbeta = model._transition(self._gm_state, body, epoch, tau)
            # Only the elements that decay change (a piecewise model's active batch)
            moving = (decay[elements] != 1.0) | (ddecay_dbeta[elements] != 0.0)
            if not moving.any():
                continue
            elements, rows = elements[moving], rows[moving]
            # D(tau) Phi_a(t_s)
            filled = decay[elements, None] * W[rows]
            if beta_rows is not None:
                # Plus diag(dD/dbeta a(t_s)) Phi_beta(t_s)
                weight = ddecay_dbeta[elements] * self._analytic_start[j][elements]
                filled += weight[:, None] * W[beta_rows[moving]]
            W[rows] = filled
        return W

    def _analytic_outputs(self, arc_t, arc_y, dense) -> numpy.ndarray:
        """
        The Gauss-Markov accelerations at an arc's outputs, and, in a dense
        STM, their rows of each output's STM, filled in place.

        Parameters
        ----------
        arc_t : numpy.ndarray
            ``(N,)`` output epochs, TDB seconds past J2000.
        arc_y : numpy.ndarray
            ``(n_y, N)`` integrated vectors at them, the arc's clock last.
        dense : bool
            Whether ``arc_y`` holds the full STM, whose Gauss-Markov rows the
            integrator held at the arc's start.

        Returns
        -------
        numpy.ndarray
            ``(n_analytic, N)``: the accelerations stacked in the order of the
            analytic plan.
        """
        n_red, n_full = self._n_red, self._n_full
        # Dense STM: its Gauss-Markov rows are filled here
        fill = dense and self._propagate_STM and self._analytic_fill
        values = numpy.empty(
            (sum(e[1] - e[0] for e in self._analytic_plan), numpy.size(arc_t))
        )
        for j, epoch in enumerate(numpy.atleast_1d(arc_t)):
            # The arc's clock, last in the vector
            tau = float(arc_y[-1, j])
            values[:, j] = numpy.concatenate(self._analytic_values(epoch, tau))
            if fill:
                # STM part, between the states and the clock
                W = numpy.array(arc_y[n_red:-1, j], dtype=float).reshape(n_full, n_full)
                arc_y[n_red:-1, j] = self._fill_analytic(
                    W, self._analytic_fill, epoch, tau
                ).ravel()
        return values

    def _close_analytic_arc(self, epoch, y_close, dense) -> None:
        """
        Move the Gauss-Markov accelerations to the end of the arc just
        integrated, where the next one starts, and, in a dense STM, their rows
        of the closing STM, in place.

        Parameters
        ----------
        epoch : float
            The arc's closing epoch, TDB seconds past J2000.
        y_close : numpy.ndarray
            ``(n_y,)`` integrated vector there, the arc's clock last.
        dense : bool
            Whether ``y_close`` holds the full STM.
        """
        if not self._analytic_plan:
            return
        n_red, n_full = self._n_red, self._n_full
        # The arc's clock at its end
        tau = float(y_close[-1])
        if dense and self._propagate_STM and self._analytic_fill:
            W = numpy.array(y_close[n_red:-1], dtype=float).reshape(n_full, n_full)
            y_close[n_red:-1] = self._fill_analytic(
                W, self._analytic_fill, epoch, tau
            ).ravel()
        # The next arc starts from these values
        self._analytic_start = [
            numpy.asarray(value, dtype=float)
            for value in self._analytic_values(epoch, tau)
        ]

    def _prune_stm_plan(self, epoch, y_state, full_state) -> None:
        """
        Drop the STM plan's partials that are structurally ``None``.

        Column entries whose partial is ``None`` (e.g. d(velocity)/d(position))
        and rows that contribute nothing are dropped, and the block shapes of
        the rest are validated once. None-ness depends only on the state
        definition and the active force models, not on the epoch or the state,
        so the pruned plan serves every later step. Does nothing once pruned.

        Parameters
        ----------
        epoch : float
            Epoch to evaluate the partials at.
        y_state : numpy.ndarray
            Reduced state referred to the origin.
        full_state : dict
            Full state as the force models see it.

        Raises
        ------
        ValueError
            If a partial's block has the wrong shape.
        """
        if self._stm_plan_pruned:
            return
        pruned_plan = []
        for (
            row_s, row_e, pos_s, pos_e, fm, dot_body, col_entries
        ) in self._stm_plan:
            if fm is None:
                continue
            # Evaluate each partial once to see which exist
            position = y_state[pos_s:pos_e]
            kept_cols = []
            for pname, col_s, col_e in col_entries:
                partial = fm._collect_partials(
                    name=pname,
                    position=position,
                    current_state=full_state,
                    epoch=epoch,
                    body=dot_body,
                )
                # Structurally zero: dropped
                if partial is None:
                    continue
                block = np.atleast_2d(np.asarray(partial, dtype=float))
                if block.shape != (row_e - row_s, col_e - col_s):
                    raise ValueError(
                        f"Partial '{pname}' returned shape {block.shape}, "
                        f"expected ({row_e - row_s}, {col_e - col_s})."
                    )
                kept_cols.append((pname, col_s, col_e))
            # Rows with no partial left are dropped
            if kept_cols:
                pruned_plan.append(
                    (row_s, row_e, pos_s, pos_e, fm, dot_body, kept_cols)
                )
        self._stm_plan = pruned_plan
        self._stm_plan_pruned = True

    def ode(
        self,
        epoch: float,
        Y: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the time derivative of the state and STM for numerical integration.

        Y layout: [y_reduced, vec(Phi_full)].
        All static loop structure is precomputed in _precompute_ode_cache().

        The Gauss-Markov accelerations are not in ``y_reduced``: their values
        follow their model's closed-form transition from the start of the arc,
        and their STM rows, which the integrator holds, are filled before
        :math:`A \\Phi` is formed (:meth:`_fill_analytic`). Their derivative
        rows are zero.

        With ``integration_centers``, ``Y`` holds the integrated coordinates
        :math:`z = T y` and :math:`W = T \\Phi T^{-1}` (see
        :meth:`_build_center_plan`) and so does the returned derivative,
        :math:`\\dot{W} = T A T^{-1} W` with :math:`T A T^{-1}` assembled as
        in :meth:`_build_translation_plan`; the force models still see the
        state referred to the propagation origin.
        """
        Y = np.asarray(Y)
        Y_dot = np.zeros_like(Y)

        n_full = self._n_full
        n_red = self._n_red

        y_state, full_state = self._ode_state(Y[:n_red], epoch)
        stm_flat = Y[n_red:]

        # ============================================================
        # 1) Dynamics of reduced state  (plan built once in __init__)
        # ============================================================
        for entry in self._dyn_plan:
            kind = entry[0]
            s, e = entry[1], entry[2]
            if kind == "velocity":
                Y_dot[s:e] = y_state[entry[3] : entry[4]]
            else:
                pos_s, pos_e, fm, body = entry[3], entry[4], entry[5], entry[6]
                position = y_state[pos_s:pos_e]
                if kind == "acceleration":
                    Y_dot[s:e] = fm._compute_total_acceleration(
                        position=position,
                        current_state=full_state,
                        epoch=epoch,
                        body=body,
                    )
                else:  # "param"
                    Y_dot[s:e] = fm._collect_parameter_dynamics(
                        name=entry[7],
                        position=position,
                        current_state=full_state,
                        epoch=epoch,
                        body=body,
                    )

        # ============================================================
        # 2) STM propagation  (plan built once in __init__)
        # ============================================================
        if self._propagate_STM and self._arc_stm is not None:
            # Only the core and the active batch's columns (structured_STM)
            Y_dot[n_red:] = self._arc_stm_derivative(
                epoch, y_state, full_state, stm_flat
            )
        elif self._propagate_STM:
            STM_current = stm_flat.reshape((n_full, n_full))
            # Gauss-Markov rows held at the arc's start: move them here
            if self._analytic_fill and self._arc_clock is not None:
                STM_current = self._fill_analytic(
                    numpy.array(STM_current, dtype=float),
                    self._analytic_fill,
                    epoch,
                    self._arc_clock,
                )
            STM_dot = np.zeros((n_full, n_full))

            if self._stm_plan_pruned:
                # Fast path: the plan has already been reduced to fm-present rows
                # with only non-None partials and validated block shapes, so the
                # per-step None/shape guards are unnecessary.
                for (
                    row_s, row_e, pos_s, pos_e, fm, dot_body, col_entries
                ) in self._stm_plan:
                    position = y_state[pos_s:pos_e]
                    for pname, col_s, col_e in col_entries:
                        STM_dot[row_s:row_e, col_s:col_e] = np.atleast_2d(
                            fm._collect_partials(
                                name=pname,
                                position=position,
                                current_state=full_state,
                                epoch=epoch,
                                body=dot_body,
                            )
                        )
            else:
                # First evaluation: prune the plan (see _prune_stm_plan), then
                # fill the blocks that are left.
                self._prune_stm_plan(epoch, y_state, full_state)
                for (
                    row_s, row_e, pos_s, pos_e, fm, dot_body, col_entries
                ) in self._stm_plan:
                    position = y_state[pos_s:pos_e]
                    for pname, col_s, col_e in col_entries:
                        STM_dot[row_s:row_e, col_s:col_e] = np.atleast_2d(
                            fm._collect_partials(
                                name=pname,
                                position=position,
                                current_state=full_state,
                                epoch=epoch,
                                body=dot_body,
                            )
                        )

            # dPhi/dt = A Phi, and dW/dt = B W with B = T A T^-1. The blocks
            # of A T^-1 that sum a center's gradient with its negative are
            # replaced by translation partials (see _build_translation_plan).
            if self._center_plan:
                B = self._center_columns(STM_dot)
                for rows, cols, pos, fm, body, translated in self._translation_plan:
                    B[rows, cols] = fm._compute_total_acceleration_partial_by_translation(
                        y_state[pos], full_state, epoch, body, translated
                    )
                self._center_rows(B, True)
                STM_dot = B
            Y_dot[n_red:] = (STM_dot @ STM_current).ravel()

        # Optional partial-derivative checking (flag cached; no env lookup per step)
        if self._check_partials:
            for fm, pos_s, pos_e, body in self._check_plan:
                fm._check_all_partials(y_state[pos_s:pos_e], full_state, epoch, body)

        if self._center_plan:
            self._center_rows(Y_dot[:n_red], False)
            # The relative position moves with the integrated relative
            # velocity, exactly rather than through the difference of the two
            # velocities referred to the origin.
            for _, _, ((pos, _), (vel, _)), _ in self._center_plan:
                Y_dot[pos] = Y[vel]

        return Y_dot

    def _dynamics_matrices(self) -> numpy.ndarray:
        """
        Evaluate the dynamics matrix along the propagated trajectory.

        At each output epoch, :meth:`ode` is called on the propagated state
        with an identity STM, so its STM derivative
        :math:`\\dot{\\Phi} = A \\Phi` is :math:`A` itself, assembled by the
        same force-model calls as during the integration. With
        ``integration_centers`` it is :math:`T A T^{-1}` instead (see
        :meth:`ode`), taken back to :math:`A`.

        The Gauss-Markov rows are not integrated, so :meth:`ode` gives them
        none; they are the rows of the model's decay,
        :math:`\\dot{a} = -B a` with :math:`B` the diagonal of the rates active
        at that epoch, by :math:`a` and, when they are in the state, by the
        rates.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_epochs, n, n)``, with ``n`` the full state
            size; empty when the STM was not propagated.
        """
        n_full, n_red = self._n_full, self._n_red
        if not self._propagate_STM:
            return numpy.zeros((0, n_full, n_full))

        # ode() takes and returns the integrated coordinates; with
        # integration_centers, W = I makes its STM derivative T A T^-1.
        # Outside an arc: Gauss-Markov values as set below, rows untouched
        identity = numpy.identity(n_full).ravel()
        y_red = numpy.empty(n_red)
        As = numpy.empty((self._times.size, n_full, n_full))
        start = self._analytic_start
        try:
            for k, (epoch, y_full) in enumerate(
                zip(self._times.et, self._ys[:, :n_full])
            ):
                for i0r, i1r, i0f, i1f in self._red_to_full_slices:
                    y_red[i0r:i1r] = y_full[i0f:i1f]
                self._center_rows(y_red, False)
                # Gauss-Markov values at this epoch, for ode
                self._analytic_start = [
                    numpy.asarray(y_full[entry[0] : entry[1]], dtype=float)
                    for entry in self._analytic_plan
                ]
                Y_dot = self.ode(epoch, numpy.concatenate((y_red, identity)))
                As[k] = self._uncenter_columns(
                    self._uncenter_rows(Y_dot[n_red:].reshape(n_full, n_full), True)
                )
                for (row_s, row_e, model, body, beta), a in zip(
                    self._analytic_plan, self._analytic_start
                ):
                    rates = model._decay_rates(self._gm_state, body, epoch)
                    # Decay rows: d(a_dot)/da = -diag(beta)
                    As[k, row_s:row_e, row_s:row_e] = -numpy.diag(rates)
                    if beta is not None:
                        # Only the decaying elements depend on their rates
                        column = -numpy.where(rates != 0.0, a, 0.0)
                        # One rate per element, or one for every axis
                        if beta[1] - beta[0] == row_e - row_s:
                            As[k, row_s:row_e, beta[0] : beta[1]] = numpy.diag(column)
                        else:
                            As[k, row_s:row_e, beta[0]] = column
        finally:
            # Back to the arc-start values
            self._analytic_start = start
        return As

    def propagate(self, display_progress: int | bool | None = None) -> None:
        """
        Propagates the state of the system using numerical integration.

        This method integrates the ordinary differential equations (ODEs) that describe the system's dynamics
        using the specified integration method. The integration is performed over the time span defined by
        the initial and final times of the system's time vector.

        Parameters
        ----------
        display_progress : int, bool or None, optional
            Sets :attr:`display_progress` before the run (and keeps it):
            0 prints nothing, 1 one line, 2 the banners and the progress bar.
            ``None`` (the default) keeps the current setting.

        Returns
        -------
            None
        """
        # notify beginning propagation at full verbosity
        if display_progress is not None:
            self._display_progress = Verbosity.normalize(display_progress)
        level = Verbosity.resolve(self._display_progress)
        started = time.perf_counter()
        if level >= Verbosity.FULL:
            Verbosity.banner(
                f"Propagator: propagating {self._body_name()} with {self.integrator}"
            )

        # Restore the [reduced state | STM] row the integrator expects; a
        # previous run leaves the full state there instead.
        self._reset_integration_state()

        # Handle dynamic mass initialization
        self._initialize_mass_profile()

        fun_ode = lambda t, y: self.ode(epoch=t, Y=y)

        # condition time span for selected integrator (raw ET, rep-independent)
        match self.tspan:
            case EpochArray():
                dt = float(self.tspan.et[1] - self.tspan.et[0])
                tspan_to_integrator = self.tspan.et  # array of floats
            case tuple():
                dt = float(self.tspan[1].et - self.tspan[0].et)
                # convert to tuple of floats
                tspan_to_integrator = (
                    float(self.tspan[0].et),
                    float(self.tspan[1].et),
                )

        # The state and STM as integrated, when they differ from the ones
        # referred to the origin; see integrated_state and integrated_STM
        integrated_red = None
        integrated_stm = None
        # The Gauss-Markov accelerations at the outputs (see _analytic_outputs)
        analytic_out = None

        # Integrate the ODE
        match self.integrator:
            case "IAS15":
                # Checked here rather than in __init__ because reinitialize()
                # can change the integrator after construction. Only an asked-for
                # value is an error; the default just does not apply here.
                if self._n_densifier > 1 and self._n_densifier_explicit:
                    raise self.DensifierIntegratorError(
                        f"n_densifier is {self._n_densifier}, but IAS15 returns "
                        "only its own step endpoints and builds no interpolant to "
                        "resample between them. Set n_densifier=1, or integrate "
                        'with integrator="DOP853", whose dense output the extra '
                        "epochs are drawn from."
                    )

                if self._max_step is not None:
                    raise ValueError(
                        f"max_step is {self._max_step}, but IAS15 chooses its "
                        "own steps and takes no step limit. Set max_step=None, "
                        'or integrate with integrator="DOP853".'
                    )

                # IAS15 is handed the state alone (no flattened STM appended),
                # so the STM block of the ODE would find nothing to reshape.
                if self._propagate_STM:
                    raise self.IAS15STMError(
                        'integrator="IAS15" cannot propagate the STM yet: it '
                        "integrates the state alone, without the STM appended. "
                        "Set propagate_STM=False to integrate the trajectory "
                        'with IAS15, or use integrator="DOP853" if the STM is '
                        "needed."
                    )

                # input handling
                if self.full_state_vector.size != self._reduced_state_vector.size:
                    raise ValueError(
                        "IAS15 integration is currently only supported "
                        "for full state vector propagation."
                    )

                correct_identity = np.identity(self.full_state_vector.size).reshape(
                    self.full_state_vector.size**2
                )
                if not np.array_equal(
                    self._STM0,
                    correct_identity,
                ):
                    raise ValueError(
                        "IAS15 integration is not currently supported "
                        "unless the initial STM is an identity matrix."
                    )

                # initialize and integrate
                ias15 = IAS15(dt, 0, fun_ode, self.full_state_vector.size)
                ts, ys = ias15.integrate(tspan_to_integrator, self.ys[0][0:6])

                # Store the solution
                dynamic_dims = [
                    self.full_state_vector.state[i][1] for i in self._dynamic_indices
                ]
                total_dynamic_dim = sum(dynamic_dims)

                # Extract propagated dynamic state and STM
                propagated_dynamic_state = np.array(ys)[:, :total_dynamic_dim]
                propagated_stm = np.array(ys)[:, total_dynamic_dim:]

            case "DOP853":
                # condition tspan for scipy integrator
                match self.tspan:
                    case EpochArray():
                        # An EpochArray already names every output epoch, so
                        # there is no solver-chosen grid left to densify. Only an
                        # asked-for value is an error; the default just does not
                        # apply here, and the requested grid is returned as-is.
                        if self._n_densifier > 1 and self._n_densifier_explicit:
                            raise self.DensifierGridError(
                                f"n_densifier is {self._n_densifier}, but tspan is "
                                "an EpochArray, which already fixes every output "
                                "epoch. Densifying refines the grid the integrator "
                                "picks for itself, so pass tspan as a (t0, tf) "
                                "tuple of EpochArrays, or set n_densifier=1 and "
                                "request the epochs you want directly."
                            )

                        t_start = float(self.tspan.et[0])
                        t_end = float(self.tspan.et[-1])

                        t_eval = self.tspan.et
                    case tuple():
                        # (t0, tf) bounds only: t_eval=None hands the choice of
                        # output times to DOP853's own step-size control, which
                        # is what the tuple asks for.
                        t_start = float(self.tspan[0].et)
                        t_end = float(self.tspan[-1].et)

                        t_eval = None

                total_time = abs(t_end - t_start)

                with tqdm(
                    total=total_time,
                    desc="Integrating",
                    unit="s",
                    ncols=100,
                    disable=level < Verbosity.FULL,
                    bar_format="{l_bar}{bar}| {n:.2f}/{total:.2f} {unit} [{elapsed}<{remaining}]",
                ) as pbar:

                    def progress_monitor(t, y):
                        if level >= Verbosity.FULL:
                            delta_t = abs(float(t - t_start))
                            pbar.set_postfix({"∆t": f"{delta_t:.2f} s"}, refresh=False)
                            # update() redraws at most every mininterval;
                            # refresh() would redraw at every step
                            pbar.update(delta_t - pbar.n)
                        return 0

                    # Get batch boundaries of every batch-grid model in play
                    # (piecewise GM, piecewise polynomial). Each grid is read
                    # off the built sub-model, whose t0 is the batch origin in
                    # raw ET: the force model's own t0 is rebound to this leg's
                    # start, which would slide the boundaries with every leg of
                    # a sequence.
                    batch_breakpoints = []
                    batch_models = self._batch_grid_models()
                    t_lo, t_hi = min(t_start, t_end), max(t_start, t_end)
                    for batch_model in batch_models:
                        batch_model.clear_batch_window()
                        for k in range(1, batch_model.n_batches):
                            bp = batch_model.t0 + k * batch_model.batch_length
                            if t_lo < bp < t_hi:
                                batch_breakpoints.append(bp)

                    # Smoothed impulsive burns: pulses narrower than the steps
                    # around them, so an arc ends and the next starts on each
                    # (see _smoothed_burn_epochs)
                    burn_breakpoints = [
                        t for t in self._smoothed_burn_epochs() if t_lo < t < t_hi
                    ]

                    # Build arc boundaries: [t_start, breakpoint_1, ..., t_end]
                    arc_boundaries = sorted(
                        set([t_start] + batch_breakpoints + burn_breakpoints + [t_end]),
                        reverse=self._backward,
                    )

                    # Integrate arc by arc, in the integrated coordinates
                    # (z = T y, W = T Phi T^-1 with integration_centers).
                    # Without the STM the states alone: STM0 carried along
                    # with a zero derivative would cost n*n numbers at every
                    # stage and every output, and its zero error estimates
                    # would weigh down the error norm of the states, so the
                    # step size would follow the number of parameters.
                    if self._propagate_STM:
                        y_current = self.ys[0].copy()
                    else:
                        y_current = self.ys[0][: self._n_red].copy()
                    z0 = self._integrated_state0_seed()
                    if z0 is None:
                        self._center_rows(y_current[: self._n_red], False)
                    else:
                        # Given in these coordinates: start from it, not
                        # from the initial state centered again
                        for i0r, i1r, i0f, i1f in self._red_to_full_slices:
                            y_current[i0r:i1r] = z0[i0f:i1f]
                    if self._propagate_STM:
                        W = y_current[self._n_red :].reshape(self._n_full, self._n_full)
                        W0 = self._integrated_STM0_seed()
                        if W0 is None:
                            self._center_columns(self._center_rows(W, True))
                        else:
                            # Given in these coordinates: start from it, not
                            # from STM0 centered again
                            W[...] = W0

                    # With batch-grid or static parameters the STM is
                    # integrated arc by arc on the core and the active batch
                    # only, from the identity, the static parameters outside
                    # the dynamics left at it; the initial matrix multiplies
                    # it on the right when it is rebuilt (see structured_STM).
                    if self._propagate_STM:
                        # Prune the whole plan once: the layout reads it, and
                        # the arcs restrict it
                        self._prune_stm_plan(
                            t_start, *self._ode_state(y_current[: self._n_red])
                        )
                    layout = self._structured_stm_layout()
                    if layout is not None:
                        layout = self._pin_arc_groups(layout, batch_models, arc_boundaries)
                    if layout is not None:
                        n_red, n_full = self._n_red, self._n_full
                        # Initial STM, applied on the right when rebuilt
                        W_right = numpy.array(W, dtype=float)
                        # Identity: nothing to apply
                        if numpy.array_equal(W_right, numpy.identity(n_full)):
                            W_right = None
                        # States only: each arc appends its own block
                        y_current = numpy.array(y_current[:n_red], dtype=float)
                        structured_arcs, exits = [], []
                        prev = None  # (active groups, cols, closing block)
                    all_t = []
                    all_y = []
                    # Gauss-Markov accelerations at the outputs (not integrated)
                    all_analytic = []
                    analytic_initial = self._analytic_start
                    # Last step the solver settled on, to restart the next arc
                    # with instead of growing the step again from scratch
                    h_prev = None

                    # A first-order polynomial's weight, the Gauss-Markov
                    # transitions and the rotation of a body-fixed empirical
                    # acceleration are read off the arc's clock: the time since
                    # the arc's start, integrated with the rest (tau-dot = 1)
                    # at the end of the vector. Its stages are exact to the
                    # size of the arc, where the integrator's epochs carry the
                    # rounding of an ephemeris second (about 1e-7 s), noise in
                    # the STM that its error control cannot step below (see
                    # PiecewisePolynomialAcceleration.pin_arc_clock and
                    # DynamicalUtils.body_fixed_rotation).
                    clock_models = [
                        model
                        for model in batch_models
                        if self._propagate_STM
                        and hasattr(model, "pin_arc_clock")
                        and model.order == 1
                    ]
                    body_fixed_models = (
                        self._body_fixed_models() if self._propagate_STM else []
                    )
                    self._arc_clock = None

                    def fun_clocked(t, y):
                        # The clock is the last entry
                        self._arc_clock = y[-1]
                        for model in clock_models:
                            model.pin_arc_clock(t, y[-1])
                        # The stage's exact time, the arc's start plus the
                        # clock, less the epoch it is evaluated at: the
                        # difference of the two epochs is exact
                        for model in body_fixed_models:
                            DynamicalUtils.pin_stage_epoch(
                                model, t, (t_arc_start - t) + y[-1]
                            )
                        # Clock rate tau-dot = 1
                        return numpy.append(self.ode(epoch=t, Y=y[:-1]), 1.0)

                    # Small time offset to avoid integrating exactly onto an internal discontinuity
                    eps_time = max(
                        1e-12,
                        10 * np.finfo(float).eps * max(1.0, abs(t_start), abs(t_end)),
                    )

                    for i in range(len(arc_boundaries) - 1):
                        t_arc_start = arc_boundaries[i]
                        t_arc_end = arc_boundaries[i + 1]
                        is_last_arc = i == len(arc_boundaries) - 2

                        # Arcs are cut at batch boundaries (and at smoothed
                        # burns, inside a batch), so each one lives in a single
                        # batch. Pinning it keeps the dynamics
                        # continuous right up to the arc's closing epoch, which
                        # would otherwise already belong to the next batch.
                        for batch_model in batch_models:
                            batch_model.pin_batch_window(t_arc_start, t_arc_end)

                        # Avoid duplicate evaluation at internal boundaries
                        if t_eval is None:
                            # Solver-chosen output times: nothing to slice, only
                            # the arc end is pulled off an internal boundary.
                            t_arc_eval = None
                            if is_last_arc:
                                t_span_end = t_arc_end
                            elif self._backward:
                                t_span_end = t_arc_end + eps_time
                            else:
                                t_span_end = t_arc_end - eps_time
                        elif self._backward:
                            if not is_last_arc:
                                t_arc_eval = t_eval[
                                    (t_eval <= t_arc_start) & (t_eval > t_arc_end)
                                ]
                                t_span_end = t_arc_end + eps_time
                            else:
                                t_arc_eval = t_eval[
                                    (t_eval <= t_arc_start) & (t_eval >= t_arc_end)
                                ]
                                t_span_end = t_arc_end
                        else:
                            if not is_last_arc:
                                t_arc_eval = t_eval[
                                    (t_eval >= t_arc_start) & (t_eval < t_arc_end)
                                ]
                                t_span_end = t_arc_end - eps_time
                            else:
                                t_arc_eval = t_eval[
                                    (t_eval >= t_arc_start) & (t_eval <= t_arc_end)
                                ]
                                t_span_end = t_arc_end

                        # Skip degenerate arcs
                        if (self._backward and t_span_end >= t_arc_start) or (
                            not self._backward and t_span_end <= t_arc_start
                        ):
                            continue

                        if layout is not None:
                            # The block this arc integrates: the core and its
                            # active groups. Windows that closed at its start
                            # leave their gains and frozen rows behind.
                            active = layout["arc_groups"][i]
                            ctx = self._arc_stm_context(layout, active)
                            # The first arc starts from the identity
                            if prev is None:
                                W_start = numpy.identity(ctx["m"])
                            else:
                                self._close_windows(
                                    layout, prev, active, exits
                                )
                                W_start = self._carry_arc_block(
                                    prev[2], prev[1], ctx["cols"], n_full
                                )
                            # Only the rows without a closed form are
                            # integrated (see _arc_stm_context)
                            ctx["W_start"] = W_start
                            y_current = numpy.concatenate(
                                (y_current[:n_red], W_start[ctx["rows"]].ravel())
                            )
                            self._arc_stm = ctx
                        # A clock when anything reads the arc's time
                        clock = (
                            bool(clock_models)
                            or bool(self._analytic_plan)
                            or bool(body_fixed_models)
                        )
                        # The clock starts at zero on each arc
                        y0 = numpy.append(y_current, 0.0) if clock else y_current
                        fun = fun_clocked if clock else fun_ode

                        # The dynamics are as smooth after a batch boundary as
                        # before it, so the next arc starts from the step the
                        # last one ended on. Left to itself the solver would
                        # start from a cautious guess and grow it again, taking
                        # a cascade of tiny steps at every boundary. On a
                        # smoothed burn the first stage sits on the pulse's
                        # peak, and the error control shortens the step there.
                        restart_kw = {}
                        if h_prev is not None:
                            restart_kw["first_step"] = min(
                                h_prev, abs(t_span_end - t_arc_start)
                            )

                        # If there are no requested output times in this arc, still advance the state
                        if t_arc_eval is not None and len(t_arc_eval) == 0:
                            self._ode_sol = solve_ivp(
                                fun=fun,
                                t_span=(t_arc_start, t_span_end),
                                y0=y0,
                                method=self.integrator,
                                rtol=self.rtol,
                                atol=self.atol,
                                max_step=self._solve_ivp_max_step,
                                dense_output=True,
                                events=progress_monitor,
                                **restart_kw,
                            )

                            if not self._ode_sol.success:
                                raise RuntimeError(
                                    f"ODE integration failed at arc [{t_arc_start}, {t_arc_end}]: "
                                    f"{self._ode_sol.message}"
                                )

                            # Restart exactly at the next boundary for the next arc
                            restart_time = (
                                t_arc_end if not is_last_arc else self._ode_sol.t[-1]
                            )
                            y_close = self._ode_sol.sol(restart_time)
                            # Without the clock
                            y_current = y_close[:-1] if clock else y_close
                            h_prev = self._settled_step(self._ode_sol, h_prev)
                            if layout is not None:
                                prev = self._record_arc(
                                    structured_arcs, exits, ctx, active,
                                    t_arc_start, W_start, numpy.empty(0),
                                    numpy.empty((y_close.size, 0)),
                                    restart_time, y_close, clock,
                                )
                            # Gauss-Markov values on to the next arc
                            self._close_analytic_arc(
                                restart_time, y_close, layout is None
                            )
                            continue

                        self._ode_sol = solve_ivp(
                            fun=fun,
                            t_span=(t_arc_start, t_span_end),
                            y0=y0,
                            method=self.integrator,
                            t_eval=t_arc_eval,
                            rtol=self.rtol,
                            atol=self.atol,
                            max_step=self._solve_ivp_max_step,
                            dense_output=True,
                            events=progress_monitor,
                            **restart_kw,
                        )

                        if not self._ode_sol.success:
                            raise RuntimeError(
                                f"ODE integration failed at arc [{t_arc_start}, {t_arc_end}]: "
                                f"{self._ode_sol.message}"
                            )

                        # Restart exactly at the next boundary for the next arc
                        restart_time = (
                            t_arc_end if not is_last_arc else self._ode_sol.t[-1]
                        )
                        y_close = self._ode_sol.sol(restart_time)
                        # Without the clock
                        y_current = y_close[:-1] if clock else y_close
                        h_prev = self._settled_step(self._ode_sol, h_prev)

                        # With no t_eval the output sits on the solver's own
                        # adaptive steps, which an SPK then has to interpolate
                        # across. The start-up and clipped closing steps are
                        # first spread over their neighbours, then each step is
                        # resampled from the dense output, which keeps the grid
                        # fine where the steps are short and coarse where they
                        # are long instead of imposing one fixed interval over
                        # the whole arc. The arc's two ends survive unchanged,
                        # including the terminal event time, which the event
                        # handler below still finds at the end of the arc.
                        # t_arc_eval is None exactly when the solver chose the
                        # grid; a requested grid is returned untouched.
                        if t_arc_eval is None and self._ode_sol.t.size > 1:
                            arc_t = self._even_out_end_steps(self._ode_sol.t)
                            if self._n_densifier > 1:
                                arc_t = self._densify_epochs(arc_t)
                            arc_y = self._ode_sol.sol(arc_t)
                            # The arc stopped eps_time short of the boundary the
                            # next arc starts on: that sample would sit
                            # microseconds from the next arc's first one
                            if not is_last_arc:
                                arc_t, arc_y = arc_t[:-1], arc_y[:, :-1]
                        else:
                            arc_t = self._ode_sol.t
                            arc_y = self._ode_sol.y

                        # Gauss-Markov values at the outputs
                        if self._analytic_plan:
                            all_analytic.append(
                                self._analytic_outputs(arc_t, arc_y, layout is None)
                            )
                        if layout is not None:
                            prev = self._record_arc(
                                structured_arcs, exits, ctx, active,
                                t_arc_start, W_start, arc_t, arc_y,
                                restart_time, y_close, clock,
                            )
                            # The states go on; the blocks stay in the arc
                            arc_y = arc_y[:n_red]
                        elif clock:
                            # Without the clock
                            arc_y = arc_y[:-1]
                        # Gauss-Markov values on to the next arc
                        self._close_analytic_arc(restart_time, y_close, layout is None)

                        all_t.append(arc_t)
                        all_y.append(arc_y)

                    # The pin and the arc's block belong to the arc loop only;
                    # anything evaluating the model afterwards resolves its own
                    # batch again.
                    for batch_model in batch_models:
                        batch_model.clear_batch_window()
                    for model in body_fixed_models:
                        DynamicalUtils.pin_stage_epoch(model, None, 0.0)
                    self._arc_stm = None
                    self._arc_clock = None
                    self._analytic_start = analytic_initial

                    # Stitch arcs back together so the rest of propagate() works unchanged
                    self._ode_sol.t = numpy.concatenate(all_t)
                    self._ode_sol.y = numpy.concatenate(all_y, axis=1)
                    if all_analytic:
                        analytic_out = numpy.concatenate(all_analytic, axis=1)
                    if layout is not None:
                        self._STM_structure = self._assemble_structured_stm(
                            layout, structured_arcs, exits, W_right
                        )

                    if level >= Verbosity.FULL:
                        pbar.n = total_time
                        pbar.set_postfix({"∆t": f"{total_time:.2f} s"})
                        pbar.refresh()

                # Post-check
                if not self._ode_sol.success:
                    raise RuntimeError(
                        f"ODE integration failed: {self._ode_sol.message}"
                    )

                # Check for event and handle it
                if self._ode_sol.status == 1 and self._ode_sol.t_events:
                    t_event = self._ode_sol.t_events[0][0]
                    y_event = self._ode_sol.y[:, self._ode_sol.t == t_event].flatten()
                    # With solver-chosen output times there is no grid to
                    # resume onto, so the remainder is stepped the same way.
                    resume_eval = (
                        None
                        if t_eval is None
                        else self.tspan.time[self.tspan.time > t_event]
                    )
                    sol_event = solve_ivp(
                        fun=self.ode2,
                        t_span=(t_event, t_end),
                        y0=y_event,
                        method=self.integrator,
                        t_eval=resume_eval,
                        rtol=self.rtol,
                        atol=self.atol,
                        max_step=self._solve_ivp_max_step,
                        # Only built when something is going to resample it.
                        dense_output=resume_eval is None and self._n_densifier > 1,
                    )
                    if sol_event:
                        # The stretch past the event is stepped like any other,
                        # so it is densified like any other.
                        if (
                            resume_eval is None
                            and self._n_densifier > 1
                            and sol_event.t.size > 1
                        ):
                            resume_t = self._densify_epochs(sol_event.t)
                            resume_y = sol_event.sol(resume_t)
                        else:
                            resume_t = sol_event.t
                            resume_y = sol_event.y

                        # Combine the initial and resumed solutions; [1:] drops
                        # the repeat of the event epoch, which densifying keeps
                        # exactly where it was.
                        self._ode_sol.t = np.concatenate(
                            (self._ode_sol.t, resume_t[1:])
                        )
                        self._ode_sol.y = np.concatenate(
                            (self._ode_sol.y, resume_y[:, 1:]), axis=1
                        )

                # Flip to ascending time order for backward propagation so that
                # Trajectory.get_STM (which assumes ascending epochs) works correctly.
                if self._backward:
                    self._ode_sol.t = self._ode_sol.t[::-1]
                    self._ode_sol.y = self._ode_sol.y[:, ::-1]
                    # Backward: reversed like the states
                    if analytic_out is not None:
                        analytic_out = analytic_out[:, ::-1]

                # Back from the integrated coordinates to the origin
                if self._center_plan:
                    n_red, n_full = self._n_red, self._n_full
                    self._ode_sol.y = numpy.array(self._ode_sol.y)
                    integrated_red = self._ode_sol.y[:n_red].T.copy()
                    # A structured STM is taken to the origin when rebuilt
                    dense_stm = self._propagate_STM and self._STM_structure is None
                    if dense_stm:
                        integrated_stm = self._ode_sol.y[n_red:].T.copy()
                    self._uncenter_rows(self._ode_sol.y[:n_red], False)
                    if dense_stm:
                        W = self._ode_sol.y[n_red:].reshape(n_full, n_full, -1)
                        self._uncenter_columns(self._uncenter_rows(W, True))

                # Extract propagated dynamic state and STM
                dynamic_dims = [
                    self.full_state_vector.state[i][1] for i in self._dynamic_indices
                ]
                total_dynamic_dim = sum(dynamic_dims)

                # Extract propagated dynamic state and STM
                propagated_dynamic_state = self._ode_sol.y.T[:, :total_dynamic_dim]
                propagated_stm = self._ode_sol.y.T[:, total_dynamic_dim:]

            case _:
                raise ValueError(
                    f"Selected integrator {self.integrator} is not recognized. "
                    "Expected IAS15 or DOP853."
                )

        # Raw integration output (states + flattened STM rows) and the epoch
        # array (TDB seconds) each row corresponds to, exposed via the
        # integrationYs/integrationEts properties.
        if self.integrator == "IAS15":
            self._integrationYs = numpy.array(ys)
            self._integrationEts = numpy.array(ts)
        else:
            self._integrationYs = self._ode_sol.y.T
            self._integrationEts = self._ode_sol.t

        # Dynamics matrices are evaluated on demand by the As property
        self._As = None

        # Allocate the full state array
        full_state = np.zeros(
            (propagated_dynamic_state.shape[0], self.full_state_vector.size)
        )

        # Initialize pointers
        start_idx = 0  # Tracks the position in the propagated dynamic state
        cumulative_offset = 0  # Tracks the position in the full state vector

        # Iterate through all parameters in their natural order
        for i in range(len(self.full_state_vector.state)):
            dim = self.full_state_vector.state[i][1]
            if i in self._dynamic_indices:
                # Assign dynamic state values
                full_state = np.set(
                    full_state,
                    (slice(None), slice(cumulative_offset, cumulative_offset + dim)),
                    (propagated_dynamic_state[:, start_idx : start_idx + dim]),
                )

                # Update the propagated dynamic state pointer
                start_idx += dim
            elif i in self._static_indices:
                # Assign static values
                full_state = np.set(
                    full_state,
                    (slice(None), slice(cumulative_offset, cumulative_offset + dim)),
                    (self._static_values[self._static_indices.index(i)]),
                )

            # Update the cumulative offset to account for this parameter
            cumulative_offset += dim

        # Gauss-Markov accelerations, from their closed-form transition
        if analytic_out is not None:
            row = 0
            for row_s, row_e, *_ in self._analytic_plan:
                full_state = np.set(
                    full_state,
                    (slice(None), slice(row_s, row_e)),
                    analytic_out[row : row + row_e - row_s].T,
                )
                row += row_e - row_s

        # Update the class attributes with the full propagated state
        self._ys = np.concatenate((full_state, propagated_stm), axis=1)
        try:
            self._times = EpochArray(
                self._ode_sol.t, "TDB"
            )  # Try accessing self._ode_sol_t
        except AttributeError:
            self._times = EpochArray(
                ts, "TDB"
            )  # If AttributeError occurs, fallback to ts
        self._state = ArrayWFrame(
            ArrayWUnits(full_state, self._state_units), self.base_frame
        )
        if integrated_red is None:
            self._integrated_state = self._state
        else:
            integrated_full = numpy.array(full_state, dtype=float)
            for i0r, i1r, i0f, i1f in self._red_to_full_slices:
                integrated_full[:, i0f:i1f] = integrated_red[:, i0r:i1r]
            self._integrated_state = ArrayWFrame(
                ArrayWUnits(integrated_full, self._state_units), self.base_frame
            )
        if self.propagate_STM and self._STM_structure is not None:
            # Kept factored; the STM properties rebuild it on demand
            self._STM = None
            self._integrated_STM = None
        elif self.propagate_STM:
            self._STM = ArrayWFrame(
                ArrayWUnits(propagated_stm, self._STM_units), self.base_frame
            )
            self._integrated_STM = (
                self._STM
                if integrated_stm is None
                else ArrayWFrame(
                    ArrayWUnits(integrated_stm, self._STM_units), self.base_frame
                )
            )

        # Create the propagated state array
        state_components = []
        col_offset = 0  # Tracks column index in full_state

        for (
            name,
            size,
            est_type,
            dyn_type,
            body,
            value_template,
        ) in self.full_state_vector.state:
            data = (
                full_state[:, col_offset : col_offset + size][0]
                if dyn_type == "static"
                else full_state[:, col_offset : col_offset + size]
            )

            component = (
                name,
                size,
                est_type,
                dyn_type,
                body,
                ArrayWFrame(
                    ArrayWUnits(data, value_template.quantity.units),
                    value_template.frame,
                ),
            )
            state_components.append(component)
            col_offset += size

        propagated_state_array = StateArray(
            epoch=self._times,
            origin=self._prop_origin,
            state=StateDefinition.from_components(state_components),
        )

        # Store the propagated state array as an attribute
        self._propagated_state_array = propagated_state_array

        # Convert the propagated state back to the original frames
        if self._convert_to_original_frame:
            # A (t0, tf) tuple declares no grid, so the epochs the integrator
            # produced are the ones to convert on.
            output_epochs = (
                self._times if isinstance(self.tspan, tuple) else self.tspan
            )

            # Preallocate list
            propagated_states_original = [None] * output_epochs.size

            # Convert full_state to a NumPy array for efficient indexing
            full_state_array = np.array(full_state)
            state_definitions = self.full_state_vector.state  # Extract once
            original_frames = self._original_frames  # Avoid repeated attribute lookups

            # Create epoch array for frame transformations
            epochs_array = (
                self._times
                if isinstance(self._tspan_original_frame, tuple)
                else self.tspan_original_frame
            )

            # Extract state components for all time steps in one pass
            for i, epoch in enumerate(output_epochs):
                # print(i)
                current_state_values = full_state_array[i]  # Extract state at time `i`
                state_components = []

                start_index = 0
                for idx, (
                    name,
                    size,
                    est_type,
                    dyn_type,
                    body,
                    value_template,
                ) in enumerate(state_definitions):
                    component_values = current_state_values[
                        start_index : start_index + size
                    ]
                    start_index += size

                    original_frame = original_frames[idx]

                    # Position and velocity are in the base frame until converted
                    # back below; nothing else changed frame, so it keeps its own
                    # (the base frame when it had none, as before)
                    if name in ("position", "velocity") or original_frame is None:
                        component_frame = self.base_frame
                    else:
                        component_frame = original_frame
                    component_AWF = ArrayWFrame(
                        component_values,
                        value_template.quantity.units,
                        component_frame,
                    )

                    state_components.append(
                        (name, size, est_type, dyn_type, body, component_AWF)
                    )

                # Back to the original frames, position and velocity together, and units
                state_components = StateArray.convert_components_frames(
                    state_components,
                    [original_frames[idx] for idx in range(len(state_components))],
                    epochs_array[i],
                    self._prop_origin,
                )
                state_components = Propagator._components_in_units(state_components, self._original_units_of)

                # Create final StateArray with converted components
                propagated_states_original[i] = StateArray(
                    epoch=epoch,
                    origin=self._prop_origin,
                    state=StateDefinition.from_components(state_components),
                )

            # Store in class
            self._propagated_state_array_original_frame = propagated_states_original

            if propagated_stm is True:
                raise NotImplementedError(
                    "STM conversion to original frames not yet implemented."
                )

        # notify completion of propagation
        if level >= Verbosity.SUMMARY:
            print(self._propagation_summary(time.perf_counter() - started))

    def _body_name(self) -> str:
        """The name of the primary body, for the printout."""
        return getattr(self.primary_body, "name", None) or "state"

    def _propagation_summary(self, elapsed: float) -> str:
        """
        The line propagate() prints when done, at summary verbosity and above.

        Parameters
        ----------
        elapsed : float
            Wall-clock time of the run, in seconds.

        Returns
        -------
        str
            The body, the span in days, the integrator and the run time.
        """
        match self.tspan:
            case EpochArray():
                span = abs(float(self.tspan.et[-1] - self.tspan.et[0]))
            case tuple():
                span = abs(float(self.tspan[1].et - self.tspan[0].et))
            case _:
                span = float("nan")
        return (
            f"Propagator: {self._body_name()} propagated over {span / 86400.0:.3g} "
            f"days with {self.integrator}, {elapsed:.1f} s"
        )

    def _get_event_function(self):
        """
        Returns the appropriate event function based on the specified event_type.

        Returns:
            function: Event function to be passed to the integrator.
        """
        if self._look_event == "EARTH_SOI":

            def soi_event(t, Y):
                """
                Detects entry into the Earth's Sphere of Influence (SOI).
                """
                # full_state_vector is a deep copy of the constructor's state
                # vector, so its body objects are never identity-equal to
                # primary_body; resolve the matching clone by spice_id first
                # (the same convention used elsewhere in this class), then
                # look up its position indices.
                primary_sid = getattr(self.primary_body, "spice_id", None)
                primary_body_in_state = next(
                    (
                        body
                        for name, _, _, _, body, _ in self.full_state_vector.state
                        if name == "position"
                        and getattr(body, "spice_id", None) == primary_sid
                    ),
                    None,
                )
                position_indices = (
                    self.full_state_vector.find_indices(
                        "position", primary_body_in_state, flag_dot=False
                    )
                    if primary_body_in_state is not None
                    else None
                )
                if position_indices is None:
                    raise ValueError(
                        "Position indices not found in the state vector for SOI calculation."
                    )

                # Extract position using the indices
                pos_start, pos_end = position_indices
                position = Y[
                    pos_start:pos_end
                ]  # Position of the object with respect to the origin

                # Compute the distance from the origin to the object
                distance_from_origin = np.linalg.norm(position)

                # Calculate the distance from Earth:
                # Earth distance = distance_from_origin + distance of the origin from Earth
                if self.prop_origin.name.upper() == "EARTH":
                    origin_to_earth = 0  # Distance is zero if origin is Earth
                else:
                    # Get the state vector of the origin with respect to Earth
                    state = SpiceManager.get_state(
                        self.prop_origin.name,  # Target body
                        t,  # Current epoch in ephemeris time
                        self.base_frame.name,  # Reference frame
                        "EARTH",  # Observer is Earth
                    )
                    origin_to_earth = np.linalg.norm(
                        state.values[:3]
                    )  # Use only the position components
                total_distance_to_earth = distance_from_origin + origin_to_earth

                # Get SOI parameters for Earth
                sun_mass = constants.SUN.mass.values
                earth_mass = constants.EARTH.mass.values
                # earth_sun_distance = Constants.SUN["average_distances"]["Earth"].values  # Average Earth-Sun distance
                # NOTE: this constant doesn't exist? setting to 1 AU for now
                AU = Units.get_units("AU")
                earth_sun_distance = ArrayWUnits(1, AU).convert_to(km).values

                # Calculate Sphere of Influence (SOI) radius
                soi_radius = earth_sun_distance * (earth_mass / sun_mass) ** (2 / 5)

                # Event condition: difference to SOI radius
                return total_distance_to_earth - soi_radius

            soi_event.terminal = True
            soi_event.direction = (
                -1
            )  # Detect when entering the SOI (decreasing distance)
            return soi_event

        elif self._look_event is None:
            return None
        else:
            raise ValueError(f"Unsupported event type: {self._look_event}")

    def reinitialize(
        self,
        primary_body: Body | None = None,
        state_vector: StateArray | None = None,
        tspan: EpochArray | None = None,
        atol: float | None = None,
        rtol: float | None = None,
        integrator: str | None = None,
        n_densifier: int | None = None,
        propagate_STM: bool | None = None,
        STM0: np.ndarray | None = None,
        look_event: str | None = None,
        base_frame: Frame | None = None,
        convert_to_original_frame: bool | None = None,
        maneuver: Maneuver = None,
        force_models: Optional[Union[ForceModel, Sequence[ForceModel]]] = None,
        backward: bool | None = None,
        dormant_parameters: Iterable[tuple[str, int]] | None = None,
        integration_centers: dict | None = None,
        max_step: float | None = None,
        clear_max_step: bool = False,
    ) -> "Propagator":
        """
        Reconfigure the propagator with updated inputs and rebuild its internal state.

        Any argument left as ``None`` is left unchanged.

        Parameters
        ----------
        primary_body : Body, optional
            Updated primary propagated object.
        state_vector : StateArray, optional
            Updated initial state. If provided, internal copies and t0 are updated.
            Replaces any :attr:`integrated_state0` set before.
        tspan : EpochArray, optional
            Updated propagation timespan. Converted to TDB internally if needed.
        atol, rtol : float, optional
            Updated absolute / relative tolerances.
        integrator : str, optional
            Updated integrator identifier.
        n_densifier : int, optional
            Updated number of sub-intervals per integration step.
        propagate_STM : bool, optional
            Whether to propagate the STM. Not yet supported with
            ``integrator="IAS15"`` (see :class:`Propagator.IAS15STMError`).
        STM0 : np.ndarray, optional
            Updated initial STM (flattened or matrix); reshaped internally.
            Replaces any :attr:`integrated_STM0` set before.
        look_event : str, optional
            Updated event specification (WIP hook).
        base_frame : Frame, optional
            Updated base frame for propagation.
        convert_to_original_frame : bool, optional
            Updated flag to map results back to original frame after propagation.
        maneuver : Maneuver, optional
            Updated maneuver model; propagated into compatible force models.
        force_model : ForceModel or sequence of ForceModel, optional
            Replace the current force model set with the provided one(s).
            Each will be re-initialized against the (possibly updated) state.
        backward : bool, optional
            Whether to integrate backward in time.
        dormant_parameters : iterable of (str, int), optional
            ``(name, spice_id)`` of static state components carried through
            this arc without being declared on it. They keep their value and
            an identity STM block, and the force models never see them. Used
            by :class:`~scarabaeus.ScenarioSetup` to keep one parameter across
            the arcs that do not model it (e.g. a thrust group resumed after a
            coast). The exception is a scale factor (``eta_srp``,
            ``eta_thermal``, ``eta_antenna``) whose force acts on this arc: the
            force is scaled by the carried value and the parameter gets its
            partials, as if it had been declared here (see
            :meth:`_dormant_among`). An empty iterable clears the set.
        integration_centers : dict, optional
            Updated ``{body: center}`` pairs integrated relative to each other
            (see :class:`Propagator`). An empty dict integrates every body
            relative to the propagation origin.
        max_step : float, optional
            Updated longest integration step in seconds.
        clear_max_step : bool, optional
            If True, remove the step limit (``None`` already means "leave
            unchanged" here). Cannot be combined with ``max_step``.

        Returns
        -------
        Propagator
            The updated propagator instance (for chaining).
        """

        # Update primary spacecraft
        if primary_body is not None:
            self._primary_body = primary_body

        # Update state vector
        if state_vector is not None:
            self._full_state_vector_original_frames = copy.deepcopy(state_vector)
            self._full_state_vector = copy.deepcopy(state_vector)
            self._prop_origin = state_vector.origin
            self._t0 = state_vector.epoch
            # A new initial state replaces any integrated_state0 set before
            self._integrated_state0 = None

        # Update tspan. Track the force-model rebind times (fm_t0/fm_tf); they are
        # left as None when tspan is not updated this call so that they fall back
        # to the existing tspan below -- the force models are re-bound on EVERY
        # reinitialize (e.g. the OD filter calls reinitialize(state_vector=...)
        # with no tspan between iterations) and always need valid t0/tf.
        fm_t0 = None
        fm_tf = None
        if tspan is not None:
            self._tspan_original_frame = copy.deepcopy(tspan)
            self._tspan = copy.deepcopy(tspan)

            # normalize to TDB and find new force model times (raw ET)
            match self._tspan:
                case EpochArray():
                    if self._tspan.system != "TDB":
                        self._tspan = self._tspan.to(sys="TDB")
                    fm_t0 = float(self._tspan.et[0])
                    fm_tf = float(self._tspan.et[-1])
                case tuple():
                    self._tspan = tuple(
                        t.to(sys="TDB") if t.system != "TDB" else t
                        for t in self._tspan
                    )
                    fm_t0 = float(self._tspan[0].et)
                    fm_tf = float(self._tspan[1].et)

        # If t0 not set yet (e.g. only tspan passed), try to infer from tspan
        if getattr(self, "_t0", None) is None and hasattr(self, "_tspan"):
            try:
                self._t0 = self._tspan[0]
            except Exception:
                pass

        # When tspan was not updated this call, derive the force-model rebind
        # times from the existing tspan so fm_t0/fm_tf are always defined.
        if fm_t0 is None or fm_tf is None:
            existing_tspan = getattr(self, "_tspan", None)
            match existing_tspan:
                case EpochArray():
                    ts = (
                        existing_tspan
                        if existing_tspan.system == "TDB"
                        else existing_tspan.to(sys="TDB")
                    )
                    fm_t0 = float(ts.et[0])
                    fm_tf = float(ts.et[-1])
                case tuple() if len(existing_tspan) >= 2:
                    t0e, tfe = existing_tspan[0], existing_tspan[-1]
                    fm_t0 = float((t0e.to(sys="TDB") if t0e.system != "TDB" else t0e).et)
                    fm_tf = float((tfe.to(sys="TDB") if tfe.system != "TDB" else tfe).et)
                case _:
                    raise RuntimeError(
                        "Propagator.reinitialize: cannot determine force-model "
                        "times; no valid tspan is set on the propagator."
                    )

        # Update backward flag
        if backward is not None:
            self._backward = backward

        # Update maneuver (propagate into force models later)
        if maneuver is not None:
            self._maneuver = maneuver

        # Update numerics / options
        if atol is not None:
            self._atol = atol
        if rtol is not None:
            self._rtol = rtol
        if max_step is not None and clear_max_step:
            raise ValueError("Pass either max_step or clear_max_step, not both.")
        if max_step is not None:
            self._max_step = self._validate_max_step(max_step)
        elif clear_max_step:
            self._max_step = None
        if integrator is not None:
            self._integrator = integrator
        if n_densifier is not None:
            self._n_densifier = self._validate_densifier(n_densifier)
            self._n_densifier_explicit = True
        if propagate_STM is not None:
            self._propagate_STM = propagate_STM
        if look_event is not None:
            self._look_event = look_event
        if base_frame is not None:
            self._base_frame = base_frame
        if convert_to_original_frame is not None:
            self._convert_to_original_frame = convert_to_original_frame
        if dormant_parameters is not None:
            self._carried_parameters = frozenset(dormant_parameters)
        previous_centers = self._integration_centers
        if integration_centers is not None:
            self._integration_centers = self._normalize_integration_centers(
                integration_centers
            )

        # Update STM0; it replaces any integrated_STM0 set before
        if STM0 is not None:
            STM0 = np.array(STM0)
            n_state = self._full_state_vector.size
            self._STM0 = STM0.reshape(n_state**2)
            self._integrated_STM0 = None

        # Replace force models if requested
        if force_models is not None:
            if isinstance(force_models, ForceModel):
                self._force_models = [force_models]
            else:
                fm_list = list(force_models)
                if not fm_list:
                    raise ValueError(
                        "force_model list provided to reinitialize is empty."
                    )
                if not all(isinstance(fm, ForceModel) for fm in fm_list):
                    raise TypeError(
                        "All entries in force_model must be instances of ForceModel."
                    )
                self._force_models = fm_list

        # Ensure we have force models
        if not getattr(self, "_force_models", None):
            raise RuntimeError(
                "No ForceModel instances available in Propagator. "
                "Provide at least one via constructor or reinitialize()."
            )

        # Push maneuver into relevant force models (if any)
        if getattr(self, "_maneuver", None) is not None:
            for fm in self._force_models:
                if hasattr(fm, "maneuver"):
                    fm.maneuver = self._maneuver

        # Re-bind all force models to the (possibly updated) state & frame
        for fm in self._force_models:
            fm.initialize_force_models(state_vector = self._full_state_vector,
                                       base_frame   = self.base_frame,
                                       t0           = fm_t0,
                                       tf           = fm_tf)

        # The carried parameters that stay dormant depend on the forces of
        # this arc, so they are settled once the force models are in place.
        self._dormant_parameters = self._dormant_among(self._carried_parameters)

        # Internal frame work & consistency checks
        self._convert_to_base_frame()
        self._validate_configuration()

        # Rebuild reduced state & integration arrays    
        self._create_reduced_state_vector()

        n_state = self._full_state_vector.size
        if not hasattr(self, "_STM0"):
            # If STM0 not set yet, default to identity
            self._STM0 = np.identity(n_state).reshape(n_state**2)

        # Reset integration storage to the initial condition alone, as in the
        # constructor; propagate() sets the history.
        self._ys = np.zeros((1, self._reduced_state_vector.size + self._STM0.size))
        self._As = np.zeros((0, n_state, n_state))
        self._times = np.zeros((1, 1))
        self._STM_structure = None

        # Initial condition: reduced state at t0 + STM0
        self._ys[0] = np.concatenate(
            (self._reduced_state_vector.values0.values, self._STM0)
        )

        # Refresh units / frames metadata
        self._state_units, self._state_frames = (
            self._accumulate_and_save_units_and_frames()
        )
        self._fm_aliases = self._numbered_aliases()
        self._STM_units = self._accumulate_and_save_stm_units()
        self._STM_frame = self._accumulate_and_save_frame_ratios()

        try:
            self._precompute_ode_cache()
        except self.IntegrationCenterError:
            # Pairs are checked against the state only here. Rejected, they
            # must not stay set: the caches would describe the previous ones.
            if self._integration_centers is previous_centers:
                raise
            self._integration_centers = previous_centers
            self._precompute_ode_cache()
            raise

        return self

    def to_dict(self) -> dict:
        """
        Serialize the Propagator configuration to a dictionary.

        Notes
        -----
        - The state and tspan are stored in their original frames as provided
          at construction time.
        - All attached force models are serialized via their own ``to_dict``
          method if available; otherwise only their class name is stored.
        """
        force_models_data = []
        for fm in getattr(self, "_force_models", []):
            # The body each model acts on: from_dict needs it to rebuild the
            # model of a propagated body other than the primary one.
            body = getattr(fm, "primary_body", None)
            force_models_data.append(
                {
                    "class": fm.__class__.__name__,
                    "config": fm.to_dict() if hasattr(fm, "to_dict") else None,
                    "primary_body": (
                        owner_to_dict(body) if body is not None else None
                    ),
                }
            )

        return {
            "primary_body": (
                owner_to_dict(self._primary_body)
                if getattr(self, "_primary_body", None) is not None
                else None
            ),
            "base_frame": self.base_frame.name if hasattr(self, "base_frame") else None,
            "convert_to_original_frame": self._convert_to_original_frame,
            "state_vector": self._full_state_vector_original_frames.to_dict(),
            "tspan": self._tspan_to_dict(),
            "atol": self._atol,
            "rtol": self._rtol,
            "max_step": self._max_step,
            "integrator": self._integrator,
            # None when left at the default, so from_dict does not turn the
            # default into an explicit request (that one is checked against
            # EpochArray grids and IAS15).
            "n_densifier": self._n_densifier if self._n_densifier_explicit else None,
            "propagate_STM": self._propagate_STM,
            "STM0": (
                self._STM0.tolist()
                if getattr(self, "_STM0", None) is not None
                else None
            ),
            "look_event": self._look_event,
            "mass_is_variable": self._mass_is_variable,
            "display_progress": self._display_progress,
            "backward": getattr(self, "_backward", False),
            "integration_centers": [
                [sid, center_sid]
                for sid, center_sid in self._integration_centers.items()
            ],
            "force_models": force_models_data,
        }

    def _tspan_to_dict(self) -> dict:
        """Serialize ``tspan`` (an EpochArray or a (t0, tf) tuple of EpochArrays)."""
        tspan = self._tspan_original_frame
        if isinstance(tspan, tuple):
            return {"kind": "tuple", "data": [t.to_dict() for t in tspan]}
        return {"kind": "epoch_array", "data": tspan.to_dict()}

    @staticmethod
    def _tspan_from_dict(d) -> "EpochArray | tuple":
        """Inverse of :meth:`_tspan_to_dict`."""
        if isinstance(d, dict) and d.get("kind") == "tuple":
            return tuple(EpochArray.from_dict(x) for x in d["data"])
        payload = d["data"] if isinstance(d, dict) and "kind" in d else d
        return EpochArray.from_dict(payload)

    @classmethod
    def from_dict(cls, data: dict) -> "Propagator":
        """
        Reconstruct a Propagator from a dict produced by :meth:`to_dict`.

        The reconstructed Propagator reproduces the original setup: rebuilding
        it and calling :meth:`propagate` yields the same propagated states. The
        single ``primary_body`` instance is reused as the owner of the matching
        state components so the spacecraft is not duplicated.

        Parameters
        ----------
        data : dict
            Serialized propagator configuration.
        """
        # --- Core objects ---
        primary_body = (
            owner_from_dict(data["primary_body"])
            if data.get("primary_body") is not None
            else None
        )

        base_frame_name = data.get("base_frame")
        base_frame = Frame(base_frame_name) if base_frame_name is not None else J2000

        owner_overrides = (
            {primary_body.spice_id: primary_body} if primary_body is not None else {}
        )
        state_vector = StateArray.from_dict(
            data["state_vector"], owner_overrides=owner_overrides
        )
        tspan = cls._tspan_from_dict(data["tspan"])

        # Owners of the rebuilt state, so that each force model acts on the
        # same instance its state components belong to.
        state_owners = {
            getattr(owner, "spice_id", None): owner
            for *_, owner, _ in state_vector.state
        }

        # --- Rebuild force models (primary_body / t0 re-supplied here) ---
        force_models = []
        for fm_info in data.get("force_models", []):
            cls_name = fm_info.get("class")
            cfg = fm_info.get("config", None)

            # Files written before the body was recorded hold the primary
            # body's models only.
            body_info = fm_info.get("primary_body")
            if body_info is None:
                fm_body = primary_body
            else:
                fm_body = state_owners.get(body_info.get("spice_id"))
                if fm_body is None:
                    fm_body = owner_from_dict(body_info)

            if cls_name == "ForceModelTranslation":
                if cfg is None:
                    raise ValueError(
                        "ForceModelTranslation config missing in serialized data."
                    )
                fm = ForceModelTranslation.from_dict(cfg, primary_body=fm_body)
            elif cls_name == "ForceModelRotation":
                fm = ForceModelRotation()
            else:
                raise ValueError(
                    f"Unknown or unsupported ForceModel subclass '{cls_name}' "
                    "in Propagator.from_dict."
                )
            force_models.append(fm)

        if not force_models:
            raise ValueError(
                "No force models found in serialized data. "
                "At least one ForceModel is required."
            )

        # --- STM0 reconstruction ---
        stm0_arr = data.get("STM0")
        STM0 = np.array(stm0_arr) if stm0_arr is not None else None

        # --- Instantiate Propagator ---
        return cls(
            primary_body=primary_body,
            state_vector=state_vector,
            tspan=tspan,
            force_models=force_models,
            base_frame=base_frame,
            atol=data.get("atol", 2.220446049250313e-14),
            rtol=data.get("rtol", 2.220446049250313e-14),
            integrator=data.get("integrator", "DOP853"),
            max_step=data.get("max_step"),
            n_densifier=data.get("n_densifier"),
            propagate_STM=data.get("propagate_STM", True),
            STM0=STM0,
            look_event=data.get("look_event"),
            convert_to_original_frame=data.get("convert_to_original_frame", False),
            mass_is_variable=data.get("mass_is_variable", False),
            display_progress=data.get("display_progress"),
            backward=data.get("backward", False),
            integration_centers=dict(
                map(tuple, data.get("integration_centers") or [])
            ),
        )

    def save(self, filepath, fmt: str = None) -> "Path":
        """
        Save this Propagator's reproducible configuration to a JSON or pickle file.

        The file can be reloaded with :meth:`load` to reconstruct an equivalent
        Propagator. The on-disk format follows ``fmt`` (``"json"`` or
        ``"pickle"``); when ``fmt`` is ``None`` it is inferred from the file
        extension (``.pkl`` or ``.pickle`` gives pickle, otherwise JSON). Returns the
        resolved path.
        """
        return _dump_serialized(self.to_dict(), filepath, fmt=fmt)

    @classmethod
    def load(cls, filepath, fmt: str = None) -> "Propagator":
        """Reconstruct a Propagator from a file written by :meth:`save`.

        Reads JSON or pickle; the format follows ``fmt`` or is inferred from the
        file extension.
        """
        return cls.from_dict(_load_serialized(filepath, fmt=fmt))

    def _batch_grid_models(self) -> list:
        """
        Return the sub-models in play that live on a batch grid.

        These are the piecewise Gauss-Markov and piecewise polynomial models:
        their dynamics jump (or kink) at batch boundaries, so the integrator
        must stop there. The sub-model is what owns the batch grid in raw ET;
        the force model wrapping it also answers to ``t0``, but that one is
        rebound to whichever leg is being propagated.

        Returns
        -------
        list of PiecewiseFirstOrderGaussMarkov or PiecewisePolynomialAcceleration
        """
        batch_models = []
        for fm in self._force_models:
            inner_models = getattr(fm, "force_models", None)
            if isinstance(inner_models, dict):
                for key in (
                    "PiecewiseFirstOrderGaussMarkov",
                    "PiecewisePolynomialAcceleration",
                ):
                    model = inner_models.get(key)
                    if model is not None:
                        batch_models.append(model)
        return batch_models

    def _body_fixed_models(self) -> list:
        """
        Return the sub-models in play whose components are body-fixed.

        Their rotation into the propagation frame follows the attitude, which
        can turn through tens of degrees a minute in a slew, and the STM reads
        it directly. They are given each stage's exact time off the arc's
        clock (see :meth:`DynamicalUtils.body_fixed_rotation`).

        Returns
        -------
        list of DynamicModel
            The empirical accelerations (Gauss-Markov, piecewise Gauss-Markov,
            piecewise polynomial, Fourier) with ``frame == "body_fixed"``.
        """
        models = []
        for fm in self._force_models:
            inner_models = getattr(fm, "force_models", None)
            if isinstance(inner_models, dict):
                models += [
                    model
                    for model in inner_models.values()
                    if getattr(model, "frame", None) == "body_fixed"
                ]
        return models

    def _smoothed_burn_epochs(self) -> list:
        """
        Epochs of the smoothed impulsive burns in play, where the integration
        is split into arcs as at a batch boundary.

        A smoothed burn is a pulse about ``1/a`` seconds wide, often a small
        fraction of the steps the integrator takes in the coast around it. A
        step that straddles the pulse with no stage inside it sees no thrust:
        its error estimate stays small, the step is accepted and the maneuver
        is lost. Ending one arc and starting the next on the pulse's peak puts
        a stage there on both sides, so the error control sees the pulse and
        resolves it.

        Each epoch is the maneuver's ``t_burn + dt_dv``, with ``dt_dv`` as the
        state holds it at the start: it has no dynamics, so it holds it all
        along the arc (see
        :meth:`~scarabaeus.SmoothedImpulsiveBurn.maneuver_epochs`).

        Returns
        -------
        list of float
            TDB seconds past J2000, one per maneuver.
        """
        epochs = []
        full_state = None
        for fm in self._force_models:
            inner_models = getattr(fm, "force_models", None)
            if not isinstance(inner_models, dict):
                continue
            model = inner_models.get("SmoothedImpulsiveBurn")
            if model is None:
                continue
            if full_state is None:
                full_state = self._force_model_state(self._y_full0)
            epochs.extend(float(t) for t in model.maneuver_epochs(full_state))
        return epochs

    #: State parameters of each batch-grid model, by the base name its force
    #: model reads: their columns split into one group per batch (per node of
    #: a first-order polynomial) in a structured_STM.
    _BATCH_GRID_PARAMETERS = {
        "PiecewiseFirstOrderGaussMarkov": ("a_pfogm", "beta_pfogm"),
        "PiecewisePolynomialAcceleration": ("a_ppoly",),
    }

    def _structured_stm_layout(self) -> dict | None:
        """
        How the STM splits into a core, batch groups and states it leaves at
        the identity (see :attr:`structured_STM`), or ``None`` when the split
        saves nothing: no batch group and no static parameter.

        Every batch-grid model whose parameters the state carries contributes
        one group per batch, the parameters' three components of that batch
        (``a_pfogm`` and ``beta_pfogm`` together), or one per node of a
        first-order polynomial. A static parameter that no partial of the
        dynamics reads (a measurement bias, a station coordinate, a dormant
        parameter) is neither: nothing acts on it and it acts on nothing, so
        its rows and columns stay those of the identity, which is neither
        integrated nor stored. The core is everything else; of it, the rows
        of the static parameters are not integrated either (see
        :meth:`_arc_stm_context`). Reads the pruned STM plan
        (:meth:`_prune_stm_plan`).

        Returns
        -------
        dict or None
            ``"core"`` (indices), ``"groups"`` (list of index arrays) and
            ``"models"``: ``(model, first group, first-order)`` per model.
        """
        if not (self._propagate_STM and self._STRUCTURED_STM):
            return None
        indices_map = self._full_indices_map
        definition = list(self._full_state_vector.state_definition)

        groups, models = [], []
        for fm in self._force_models:
            inner = getattr(fm, "force_models", None)
            if not isinstance(inner, dict):
                continue
            # The body this force model acts on
            owner = getattr(fm, "primary_body", None) or getattr(
                fm, "main_spacecraft", None
            )
            sid = getattr(owner, "spice_id", None)
            for kind, names in self._BATCH_GRID_PARAMETERS.items():
                model = inner.get(kind)
                if model is None:
                    continue
                # One group per batch, per node at first order
                first_order = getattr(model, "order", 0) == 1
                n_groups = model.n_batches + (1 if first_order else 0)
                # Where this owner's parameters of the model start
                starts = []
                for entry in definition:
                    name, size, p_sid = entry[0], int(entry[1]), getattr(entry[-1], "spice_id", None)
                    if p_sid != sid or (name, p_sid) in self._dormant_parameters:
                        continue
                    base = self._force_model_name(name, p_sid)
                    # Three components per group
                    if base in names and size == 3 * n_groups:
                        starts.append(indices_map[(name, p_sid)][0])
                if not starts:
                    continue
                models.append((model, len(groups), first_order))
                # Group j: components 3j..3j+2 of every parameter
                for j in range(n_groups):
                    groups.append(
                        numpy.concatenate(
                            [numpy.arange(s0 + 3 * j, s0 + 3 * j + 3) for s0 in starts]
                        )
                    )

        # Static parameters, and the states the dynamics read
        n = self._n_full
        static = numpy.zeros(n, dtype=bool)
        for entry in definition:
            if entry[3] == "static":
                s0, s1 = indices_map[(entry[0], getattr(entry[-1], "spice_id", None))]
                static[s0:s1] = True
        # Nothing to save without either
        if not groups and not static.any():
            return None
        read = numpy.zeros(n, dtype=bool)
        # Columns of the partials
        for *_, col_entries in self._stm_plan:
            for _, c0, c1 in col_entries:
                read[c0:c1] = True
        # Rows and decay rates of the Gauss-Markov fill
        for row_s, row_e, _, _, beta in self._analytic_plan:
            read[row_s:row_e] = True
            if beta is not None:
                read[beta[0] : beta[1]] = True
        # Bodies integrated relative to a center, and their centers
        for *_, full_pairs in self._center_plan:
            for a, b in full_pairs:
                read[a] = True
                read[b] = True
        for _, center_cols, *_ in self._translation_plan:
            read[center_cols] = True

        # Core: neither a group nor at the identity. A dormant static
        # parameter is at the identity: its partials are not in the plan.
        excluded = static & ~read
        for g in groups:
            excluded[g] = True
        return {
            "core": numpy.flatnonzero(~excluded),
            "groups": groups,
            "models": models,
        }

    @staticmethod
    def _as_slice(idx):
        """A contiguous ascending index array as a slice; otherwise as is."""
        if idx.size and numpy.array_equal(idx, numpy.arange(idx[0], idx[0] + idx.size)):
            return slice(int(idx[0]), int(idx[0]) + idx.size)
        return idx

    def _arc_stm_context(self, layout: dict, active: list) -> dict:
        """
        The arc's block is the square block of the STM on the core and the
        groups ``active`` on it, core first. Only its rows without a closed
        form are integrated: the rows of a state without dynamics (a static
        parameter, the coefficients of a piecewise polynomial) keep the
        values they start the arc with, and the Gauss-Markov accelerations'
        rows (the core's ``a_fogm``, the active batch's ``a_pfogm``) are their
        model's transition applied to their values at the arc's start (see
        :meth:`_fill_analytic`). What is left, the core's dynamic rows, goes
        to the integrator. The STM plan is restricted to those rows and to the
        block's columns, asking the force models for the active batch's block
        alone (``active_only``) wherever a block is cut, and the center and
        translation plans are moved onto the local columns.

        Parameters
        ----------
        layout : dict
            From :meth:`_structured_stm_layout`.
        active : list of int
            The groups active on the arc, ascending.

        Returns
        -------
        dict
            ``"cols"`` (full-state indices of the block), ``"m"``, ``"rows"``
            (local rows integrated, ascending), ``"fill"`` (the Gauss-Markov
            rows of the block, from :meth:`_analytic_fill_entries`),
            ``"plan"``, ``"center_plan"`` and ``"translation_plan"``.
            :meth:`propagate` adds the arc's starting block, ``"W_start"``.
        """
        # Block columns: the core, then the active groups
        cols = numpy.concatenate([layout["core"]] + [layout["groups"][g] for g in active])
        # Local index of each full-state index, -1 outside
        loc = numpy.full(self._n_full, -1, dtype=int)
        loc[cols] = numpy.arange(cols.size)

        def local(sl):
            idx = loc[sl]
            if numpy.any(idx < 0):
                raise self.StructuredSTMError(
                    f"State entries {sl} are integrated relative to a center but "
                    "lie outside the core of the structured STM."
                )
            return self._as_slice(idx)

        # Closed-form rows: the Gauss-Markov accelerations in the block
        fill = self._analytic_fill_entries(loc)
        analytic = numpy.zeros(cols.size, dtype=bool)
        for entry in fill:
            analytic[entry[4]] = True

        # Rows with dynamics: those the STM plan fills on the block. The
        # others have a zero row of A, so they keep their starting values.
        dynamic = numpy.zeros(cols.size, dtype=bool)
        for row_s, row_e, *_, col_entries in self._stm_plan:
            r = loc[row_s:row_e]
            if any(numpy.any(loc[c0:c1] >= 0) for _, c0, c1 in col_entries):
                dynamic[r[r >= 0]] = True
        # Centering mixes a body's rows with its center's
        for _, _, _, full_pairs in self._center_plan:
            for a, b in full_pairs:
                dynamic[loc[a]] = True
                dynamic[loc[b]] = True
        # Integrated: dynamic and not closed form
        integrated = dynamic & ~analytic

        plan = []
        for row_s, row_e, pos_s, pos_e, fm, dot_body, col_entries in self._stm_plan:
            r = loc[row_s:row_e]
            # This entry's integrated rows in the block
            rsel = numpy.flatnonzero(r >= 0)
            rsel = rsel[integrated[r[rsel]]]
            if rsel.size == 0:
                continue
            rows = self._as_slice(r[rsel])
            entries = []
            for pname, col_s, col_e in col_entries:
                c = loc[col_s:col_e]
                csel = numpy.flatnonzero(c >= 0)
                if csel.size == 0:
                    continue
                cols_local = self._as_slice(c[csel])
                # Cut: the block holds only part of the partial
                cut = rsel.size < row_e - row_s or csel.size < col_e - col_s
                # Slices when contiguous, else a fancy index
                target = (
                    (rows, cols_local)
                    if isinstance(rows, slice) and isinstance(cols_local, slice)
                    else numpy.ix_(numpy.atleast_1d(r[rsel]), numpy.atleast_1d(c[csel]))
                )
                entries.append(
                    (pname, cut, (rsel.size, csel.size), numpy.ix_(rsel, csel), target)
                )
            if entries:
                plan.append((pos_s, pos_e, fm, dot_body, entries))

        # Center and translation plans on the local columns
        center_plan = [
            (sid, center_sid, reduced_pairs, tuple((local(a), local(b)) for a, b in full_pairs))
            for sid, center_sid, reduced_pairs, full_pairs in self._center_plan
        ]
        translation_plan = [
            (local(rows), local(cols_), pos, fm, body, translated)
            for rows, cols_, pos, fm, body, translated in self._translation_plan
        ]
        return {
            "cols": cols,
            "m": int(cols.size),
            "rows": numpy.flatnonzero(integrated),
            "fill": fill,
            "plan": plan,
            "center_plan": center_plan,
            "translation_plan": translation_plan,
        }

    def _arc_block(self, epoch, w_flat, tau=None) -> numpy.ndarray:
        """
        The block ``W`` of the arc being integrated at ``epoch``, from its
        integrated rows (see :meth:`_arc_stm_context`): the other rows are
        those it started the arc with, and the Gauss-Markov rows are moved on
        by their transition over the time since the arc's start
        (:meth:`_fill_analytic`).

        That time is the arc's clock (see :meth:`propagate`), not ``epoch``
        minus the arc's start: the integrator's epochs are rounded at the size
        of an ephemeris second (about 1e-7 s), which the decay would turn into
        noise in the derivatives that its error control resolves with ever
        smaller steps.

        Parameters
        ----------
        epoch : float
            TDB seconds past J2000.
        w_flat : numpy.ndarray
            ``(rows * m,)``: the integrated rows, flattened.
        tau : float, optional
            The arc's clock at ``epoch``; needed when the block has
            Gauss-Markov rows.

        Returns
        -------
        numpy.ndarray
            ``(m, m)``.
        """
        ctx = self._arc_stm
        m, rows = ctx["m"], ctx["rows"]
        # Rows not integrated keep their arc-start values
        W = ctx["W_start"].copy()
        W[rows] = numpy.asarray(w_flat, dtype=float).reshape(rows.size, m)
        # Gauss-Markov rows from their decay
        if ctx["fill"]:
            self._fill_analytic(W, ctx["fill"], epoch, float(tau))
        return W

    def _arc_stm_derivative(self, epoch, y_state, full_state, w_flat) -> numpy.ndarray:
        """
        :math:`\\dot W = A W` on the integrated rows of the block of the arc
        being integrated (see :meth:`_arc_stm_context`), flattened; the
        counterpart of the dense STM derivative in :meth:`ode`.
        """
        ctx = self._arc_stm
        m = ctx["m"]
        # A on the block's columns
        A = numpy.zeros((m, m))
        for pos_s, pos_e, fm, dot_body, entries in ctx["plan"]:
            position = y_state[pos_s:pos_e]
            for pname, cut, shape, select, target in entries:
                # A cut block asks for the active batch only
                block = numpy.atleast_2d(
                    fm._collect_partials(
                        name=pname,
                        position=position,
                        current_state=full_state,
                        epoch=epoch,
                        body=dot_body,
                        active_only=cut,
                    )
                )
                # A partial without an active-batch form comes at full width
                if block.shape != shape:
                    block = block[select]
                A[target] = block

        # Integrated coordinates, as in ode
        if self._center_plan:
            B = self._center_columns(A, ctx["center_plan"])
            for rows, cols, pos, fm, body, translated in ctx["translation_plan"]:
                B[rows, cols] = fm._compute_total_acceleration_partial_by_translation(
                    y_state[pos], full_state, epoch, body, translated
                )
            A = self._center_rows(B, True, ctx["center_plan"])
        # Whole block, then A W on the integrated rows
        W = self._arc_block(epoch, w_flat, self._arc_clock)
        return (A[ctx["rows"]] @ W).ravel()

    def _pin_arc_groups(self, layout, batch_models, arc_boundaries) -> dict | None:
        """
        ``layout`` with the groups active on each arc (``"arc_groups"``), or
        ``None`` when some arc cannot be pinned to a single batch of every
        model, which the factored form needs.
        """
        arc_groups = []
        try:
            for t_a, t_b in zip(arc_boundaries[:-1], arc_boundaries[1:]):
                groups = []
                for model, first, first_order in layout["models"]:
                    # The model's batch over this arc
                    k = model.pin_batch_window(t_a, t_b)
                    # The arc straddles a batch boundary
                    if k is None:
                        return None
                    groups.append(first + k)
                    # First order: both nodes of the batch
                    if first_order:
                        groups.append(first + k + 1)
                arc_groups.append(sorted(groups))
        finally:
            for model in batch_models:
                model.clear_batch_window()
        return {**layout, "arc_groups": arc_groups}

    @staticmethod
    def _group_positions(layout, active, n_core) -> dict:
        """Local positions of each active group in an arc's block."""
        positions, cursor = {}, n_core
        for g in active:
            size = layout["groups"][g].size
            positions[g] = numpy.arange(cursor, cursor + size)
            cursor += size
        return positions

    def _close_windows(self, layout, prev, active, exits) -> None:
        """
        Close the windows of the groups the last arc integrated and this one
        does not: from the last arc's closing block, their gains
        :math:`G = W_{CC}^{-1} W_{Cg}` and frozen blocks
        :math:`F = W_{gg}`, appended to ``exits`` as ``(columns, G, F)``.
        """
        prev_active, _, W_close = prev
        # Active on the last arc, not on this one
        closing = [g for g in prev_active if g not in active]
        if not closing:
            return
        nc = layout["core"].size
        positions = self._group_positions(layout, prev_active, nc)
        local = numpy.concatenate([positions[g] for g in closing])
        # Gains G = W_CC^-1 W_Cg
        G = numpy.linalg.solve(W_close[:nc, :nc], W_close[:nc, local])
        cursor = 0
        for g in closing:
            size = layout["groups"][g].size
            pos = positions[g]
            # Columns, gains and frozen block F = W_gg
            exits.append(
                (
                    layout["groups"][g],
                    G[:, cursor : cursor + size],
                    W_close[numpy.ix_(pos, pos)].copy(),
                )
            )
            cursor += size

    def _record_arc(
        self, arcs, exits, ctx, active, t_start, W_start, arc_t, arc_y, t_close, y_close, clock
    ) -> tuple:
        """
        Keep one integrated arc's blocks for the :attr:`structured_STM`: at
        its start, its output epochs and its closing epoch, each completed
        from its integrated rows (:meth:`_arc_block`). With ``clock`` the
        integrated vectors end with the arc's clock.

        Returns
        -------
        tuple
            ``(active groups, columns, closing block)``, what the next arc
            starts from.
        """
        n_red, m = self._n_red, ctx["m"]
        out_t = numpy.array(arc_t, dtype=float)
        arc_y = numpy.asarray(arc_y, dtype=float)

        # The clock last, when there is one
        def block(t, y):
            if clock:
                return self._arc_block(t, y[n_red:-1], y[-1])
            return self._arc_block(t, y[n_red:])

        # Blocks at the outputs, then at the close
        out_W = numpy.empty((out_t.size, m, m))
        for j, t in enumerate(out_t):
            out_W[j] = block(t, arc_y[:, j])
        W_close = block(t_close, numpy.asarray(y_close, dtype=float))
        arcs.append(
            {
                "t_start": float(t_start),
                "W_start": W_start,
                "out_t": out_t,
                "out_W": out_W,
                "t_close": float(t_close),
                "W_close": W_close,
                "cols": ctx["cols"],
                "exits_before": len(exits),
            }
        )
        return active, ctx["cols"], W_close

    def _assemble_structured_stm(self, layout, arcs, exits, W_right) -> dict:
        """
        The :attr:`structured_STM` record from the arcs and closed windows of
        one propagation, in ascending time (see ``Trajectory`` for the layout).
        """
        n = self._n_full
        nc = layout["core"].size
        # Running totals of exit data, by windows closed
        g_count, f_count, rows_count = [0], [0], [0]
        for cols, G, F in exits:
            g_count.append(g_count[-1] + cols.size)
            f_count.append(f_count[-1] + cols.size * cols.size)
            rows_count.append(rows_count[-1] + cols.size)

        records = []
        for arc in arcs:
            times = [arc["t_start"], *arc["out_t"].tolist(), arc["t_close"]]
            W = [arc["W_start"][None], arc["out_W"], arc["W_close"][None]]
            n_out = arc["out_t"].size
            # Start and close nodes, unless an output sits there
            keep_start = n_out == 0 or arc["out_t"][0] != arc["t_start"]
            keep_close = n_out == 0 or arc["out_t"][-1] != arc["t_close"]
            first = 0 if keep_start else 1
            last = len(times) if keep_close else len(times) - 1
            times = numpy.asarray(times[first:last], dtype=float)
            W = numpy.concatenate(W, axis=0)[first:last]
            # Node of each output
            out_nodes = numpy.arange(n_out) + (1 if keep_start else 0)
            # Backward: nodes ascending in time
            if self._backward:
                times, W = times[::-1].copy(), W[::-1].copy()
                out_nodes = (times.size - 1 - out_nodes)[::-1].copy()
            e = arc["exits_before"]
            records.append(
                {
                    "times": times,
                    "W": W,
                    "cols": arc["cols"],
                    "G_done": g_count[e],
                    "F_done": f_count[e],
                    "n_identity": n - arc["cols"].size - rows_count[e],
                    "n_out": n_out,
                    "out_nodes": out_nodes,
                }
            )
        # Arcs ascending in time too
        if self._backward:
            records.reverse()
        # Output-index range of each arc
        cursor = 0
        for record in records:
            record["out"] = (cursor, cursor + record.pop("n_out"))
            cursor = record["out"][1]

        epochs = numpy.concatenate(
            [record["times"][record["out_nodes"]] for record in records]
        ) if records else numpy.empty(0)
        # Exit data in the order the windows closed
        if exits:
            G = numpy.concatenate([G for _, G, _ in exits], axis=1)
            G_cols = numpy.concatenate([cols for cols, _, _ in exits])
            # Frozen blocks as (row, column, value) entries
            F_rows = numpy.concatenate([numpy.repeat(cols, cols.size) for cols, _, _ in exits])
            F_cols = numpy.concatenate([numpy.tile(cols, cols.size) for cols, _, _ in exits])
            F_vals = numpy.concatenate([F.ravel() for _, _, F in exits])
        else:
            G = numpy.zeros((nc, 0))
            G_cols = F_rows = F_cols = numpy.zeros(0, dtype=int)
            F_vals = numpy.zeros(0)
        # Body and center rows, for the rebuild
        centers = [
            ((rows.start, rows.stop), (center.start, center.stop))
            for entry in self._center_plan
            for rows, center in entry[3]
        ]
        # Imported here: Trajectory is loaded after this module
        from scarabaeus.environment.Trajectory import Trajectory

        return {
            "structured_stm": Trajectory.STRUCTURED_STM_VERSION,
            "n": n,
            "epochs": epochs,
            "core": layout["core"],
            "groups": [numpy.asarray(g, dtype=int) for g in layout["groups"]],
            "G": G,
            "G_cols": G_cols,
            "F_rows": F_rows,
            "F_cols": F_cols,
            "F_vals": F_vals,
            "arcs": records,
            "W0": W_right,
            "centers": centers,
            "units": self._STM_units,
            "frame": self.base_frame,
        }

    @staticmethod
    def _carry_arc_block(W_prev, cols_prev, cols_next, n_full) -> numpy.ndarray:
        """
        The block the next arc starts from: the entries of the last arc's
        closing block on the columns both arcs integrate, and the identity on
        the groups whose window opens here (zero in the core rows before it).
        """
        m = cols_next.size
        W = numpy.zeros((m, m))
        # Position of each state in the last arc's block
        pos_prev = numpy.full(n_full, -1, dtype=int)
        pos_prev[cols_prev] = numpy.arange(cols_prev.size)
        p = pos_prev[cols_next]
        # Columns both arcs integrate carry on
        kept = numpy.flatnonzero(p >= 0)
        W[numpy.ix_(kept, kept)] = W_prev[numpy.ix_(p[kept], p[kept])]
        # Groups opening here: identity
        new = numpy.flatnonzero(p < 0)
        W[new, new] = 1.0
        return W

    def _sync_fm_spacecraft_mass_profile(self) -> None:
        """
        Share the primary body's mass history with every sub-model holding a
        copy of that spacecraft.

        Force models are deep-copied when the propagator is built, so each
        sub-model that scales with mass (SRP, thrust) carries its own copy of
        the spacecraft, frozen at construction. The mass profile is fitted onto
        the propagator's own body, so without this the copies keep whatever
        history existed when they were cloned: harmless while the mass is still
        a constant, but wrong the moment a previous propagation has turned it
        into a polynomial, since the copy's profiles then cover the wrong span.

        The profile lists are shared rather than copied
        (:meth:`~scarabaeus.Body.share_mass_history`), so later legs appending
        to the primary body stay visible to the sub-models: one spacecraft, one
        mass history.
        """
        primary = self._primary_body
        primary_id = getattr(primary, "spice_id", None)

        for fm in self._force_models:
            inner_models = getattr(fm, "force_models", None)
            models = (
                list(inner_models.values()) if isinstance(inner_models, dict) else []
            )
            models.append(fm)

            for model in models:
                spacecraft = getattr(model, "_spacecraft", None)
                if spacecraft is None or spacecraft is primary:
                    continue
                if getattr(spacecraft, "spice_id", None) != primary_id:
                    continue

                spacecraft.share_mass_history(primary)

    def _initialize_mass_profile(self):
        """
        Initialize or update the mass profile of the primary spacecraft.

        If the associated force model defines a maneuver (finite burn with
        prescribed mass flow), integrate m(t) over the propagation timespan and
        fit the samples with a polynomial one degree higher than the mass flow
        polynomial (a constant rate gives a linear mass profile, a cubic rate a
        quartic one), so the fitted profile reproduces the integral exactly.
        Otherwise, record the mass as a constant over [t0, tf]: a degree-0
        profile that :meth:`~scarabaeus.Body.mass` returns without evaluating
        it, at every step of the integrator.

        The constant is the mass the spacecraft has when this leg starts: the
        stored mass history is sampled at ``t0`` as a burn leg samples it, so a
        coast leg following a burn carries the burn's propellant consumption
        forward instead of resetting to the pre-burn mass, and a leg
        re-propagated from an earlier epoch starts from the mass held then. When
        ``t0`` lies outside every stored span, the mass at the nearest stored
        epoch is held.

        A primary body without mass gets no profile: no force model on it can
        need one.
        """
        if self._primary_body.mass_profile is None:
            return

        # Short-hands for times (raw ET, rep-independent)
        match self._tspan:
            case EpochArray():
                # EpochArray configuration
                t0 = float(self._tspan.et[0])
                tf = float(self._tspan.et[-1])
            case tuple():
                # tuple of t0, tf EpochArrays configuration
                t0 = float(self._tspan[0].et)
                tf = float(self._tspan[1].et)

        # Select the relevant force model for the primary spacecraft
        # Prefer a model explicitly tied to this spacecraft/body if available.
        primary_fm = None
        for fm in self._force_models:
            if getattr(fm, "primary_body", None) is self._primary_body:
                primary_fm = fm
                break

        # Fallback: use the first model if none explicitly matches
        if primary_fm is None:
            primary_fm = self._force_models[0]

        maneuver = getattr(primary_fm, "maneuver", None)

        # Case 1: maneuver present -> integrate mass depletion over t
        if maneuver is not None:
            # # Very temporary guard, as in your original code
            # if len(self._tspan.times.values) < 100:
            #     raise ValueError(
            #         "Insufficient temporal sampling for a smooth 6th order "
            #         "polynomial-based mass flow fit."
            #     )

            # Initial total mass at t0
            m0 = self._primary_body.mass(t0)

            # Maneuver stores mass_flow coefficients highest degree first (the
            # constant rate is the last entry), the same ordering FiniteBurn
            # evaluates thrust with and np.polyval expects, so they are used
            # as stored. Reversing them would turn a constant rate into the t^6
            # coefficient of an absolute-ET polynomial.
            mass_flow_coeffs = np.asarray(maneuver.mass_flow.values, dtype=float)

            def mass_dynamics(t, m):
                return -np.polyval(mass_flow_coeffs, t)

            # epochs to sample the mass profile at (raw ET, rep-independent);
            # a (t0, tf) tuple has no inner grid -> let the solver choose
            t_eval_mass = (
                self._tspan.et if isinstance(self._tspan, EpochArray) else None
            )

            sol = solve_ivp(
                mass_dynamics,
                t_span=(t0, tf),
                y0=[m0.values],
                t_eval=t_eval_mass,
                method=self._integrator,
                rtol=self._rtol,
                atol=self._atol,
                max_step=self._solve_ivp_max_step,
                dense_output=False,
            )

            if not sol.success:
                raise RuntimeError(
                    f"Mass integration failed during maneuver-driven profile: {sol.message}"
                )

            # The mass is the integral of the mass flow, so it is one degree
            # higher: a constant rate gives a linear mass, a cubic rate a
            # quartic one. Capped by the number of samples available.
            flow = np.atleast_1d(mass_flow_coeffs)
            nonzero = np.flatnonzero(flow)
            mass_flow_deg = (flow.size - 1 - nonzero[0]) if nonzero.size else 0
            mass_deg = min(mass_flow_deg + 1, len(sol.t) - 1)

            # Fit/update spacecraft mass profile from integrated samples
            self._primary_body.fit_mass_profile_from_data(
                t_array=sol.t,
                m_array=sol.y[0],
                domain=(t0, tf),
                units=m0.units,
                deg=mass_deg,
            )
            self._mass_profile = self._primary_body.mass_profile
            self._sync_fm_spacecraft_mass_profile()

        # Case 2: no maneuver -> constant mass profile over [t0, tf]
        else:
            # Get mass directly from stored profile to avoid range check
            mass_profile = self._primary_body.mass_profile
            m_units = self._primary_body.mass_units
            if isinstance(mass_profile, ArrayWUnits):
                # constant mass stored directly
                m_val = float(np.asarray(mass_profile.values).ravel()[0])
            else:
                # polynomial — sample the stored history at THIS leg's start,
                # as a burn leg does. Reading the last profile's first sample
                # instead would rewind the mass to what it was when the previous
                # leg began, throwing away the propellant a preceding burn
                # consumed; reading the last profile when an earlier one covers
                # t0 would start a re-propagated leg from a later mass.
                try:
                    m_val = float(
                        np.asarray(self._primary_body.mass(t0).values).ravel()[0]
                    )
                except ValueError:
                    # t0 lies outside every stored span (a gap between legs, or
                    # before or after the whole history): hold the mass at the
                    # stored epoch nearest to t0
                    stored_ends = [
                        (abs(t0 - t_end), poly, t_end)
                        for span, poly in self._primary_body.mass_history
                        for t_end in span
                        if np.isfinite(t_end)
                    ]
                    if not stored_ends:
                        # nothing on record to hold: the current profile
                        # simply does not cover t0
                        raise
                    _, poly, t_near = min(stored_ends, key=lambda end: end[0])
                    m_val = float(poly(t_near))

            # An exact constant rather than a polynomial fitted to constant
            # samples: a fit in absolute TDB seconds leaves a slope of rounding
            # error, which forces a polynomial evaluation at every step.
            self._primary_body.set_mass_profile(
                SCBPolynomial([m_val], domain=(t0, tf)),
                units=m_units,
                span=(t0, tf),
            )
            self._mass_profile = self._primary_body.mass_profile
            self._sync_fm_spacecraft_mass_profile()

    # region Helpers
    @staticmethod
    def _components_in_units(components, units):
        """
        State components expressed in new units.

        Parameters
        ----------
        components : list of tuple
            ``(name, dim, estimation, dynamics, owner, value)`` with
            :class:`~scarabaeus.ArrayWFrame` values.
        units : callable
            ``units(i, name)``: the units to express component ``i`` in, or
            ``None`` to leave it as it is.

        Returns
        -------
        list of tuple
            The components, those in other units converted; the others are
            the same objects.

        Raises
        ------
        ParameterUnitsError
            If a component's units cannot be converted to the ones asked.
        """
        out = list(components)
        for i, (name, dim, est, dyn, owner, awf) in enumerate(components):
            target = units(i, name)
            if target is None or awf.quantity.units == target:
                continue
            try:
                values = numpy.asarray(
                    awf.quantity.convert_to(target).values, dtype=float
                )
            except ValueError as exc:
                raise Propagator.ParameterUnitsError(
                    f"'{name}' is given in {awf.quantity.units}, which cannot be "
                    f"converted to {target}, the units it is read in."
                ) from exc
            out[i] = (name, dim, est, dyn, owner,
                      ArrayWFrame(ArrayWUnits(values, target), awf.frame, origin=awf.origin))
        return out
    # endregion Helpers
