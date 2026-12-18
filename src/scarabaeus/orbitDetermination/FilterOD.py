# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    StateArray,
    CovarianceMatrix,
    Trajectory,
    FilterDataManager,
    Propagator,
    FilterSettings,
    ProcessNoiseSettings,
    StateNoiseCompensation,
    DynamicalModelCompensation,
    StateDefinition,
    ArrayWFrame,
    ArrayWUnits,
    ScenarioSetup,
    MissionSequence,
    MeasurementSpec,
    SpiceManager,
    Units,
    DynamicalUtils,
    EpochArray,
)
import scarabaeus.utils.NumpyWrapper as np
import copy
import functools
import os
import time
import scipy.linalg as spln
from typing import Callable, List, Dict, Tuple, Optional, Union
import warnings
from scarabaeus.utils.Utils import Utils
from scarabaeus.utils.Verbosity import Verbosity
from scarabaeus.orbitDetermination.UtilsOD import UtilsOD


# -----------------------#
#    Class Definition   #
# -----------------------#
class FilterOD:
    """Parent class for orbit determination filters used for spacecraft state and
    parameter estimation from tracking measurements.

    The framework supports single- and multi-object estimation problems through
    flexible dynamical and measurement model definitions. The class propagates a
    reference solution, constructs the linearized measurement sensitivity matrix,
    and estimates corrections to the reference trajectory, dynamical states, and
    model parameters.

    Supported estimation problems include spacecraft translational dynamics,
    stochastic and deterministic parameters, multi-arc or mission-sequence
    configurations, and coupled dynamical systems.

    **Maximum-a-posteriori estimate**

    Every filter in this framework estimates the *deviation* :math:`\\Delta x_0`
    from the reference trajectory :math:`x^*(t)` that minimises the weighted
    least-squares cost:

    .. math::

        J(\\Delta x_0) = \\Delta x_0^T P_0^{-1} \\Delta x_0
        + \\sum_k \\Bigl[y_k - H_k \\Phi_{k,0}\\,\\Delta x_0\\Bigr]^T
          R_k^{-1}
          \\Bigl[y_k - H_k \\Phi_{k,0}\\,\\Delta x_0\\Bigr]

    where :math:`y_k = z_k - h(x^*(t_k))` is the prefit residual and
    :math:`P_0^{-1}` is the a-priori information matrix.  Under Gaussian
    assumptions the minimiser is the **maximum-a-posteriori (MAP)** estimate
    :math:`\\hat{x}_0 = x^*(t_0) + \\widehat{\\Delta x}_0`.

    **Iteration**

    Because the measurement model is linearised around :math:`x^*`, the
    single-pass estimate is only first-order accurate.  The
    :meth:`fit` method re-runs the filter iteratively: after each pass the
    reference is re-propagated from :math:`x^*(t_0) + \\widehat{\\Delta x}_0`
    and the filter is re-applied on the updated reference.  At convergence the
    accumulated deviation satisfies :math:`\\widehat{\\Delta x}_0 \\approx 0`,
    meaning the current reference **is** the MAP estimate and the covariance is
    the true posterior covariance linearised around the solution.

    **Schmidt consider parameters**

    Parameters that affect measurements but are poorly constrained and should
    not be estimated can be declared as *consider parameters*
    (:class:`~scarabaeus.FilterSettings`).  Their uncertainty is propagated through the
    filter and inflates the covariance of the estimated state (Schmidt, 1966),
    but their values are never updated by measurements.  This prevents
    over-confidence when unmodelled force parameters are present.

    Parameters
    ----------
    propagator : Propagator or MissionSequence
        Propagator or mission sequence object that defines the reference trajectory
        and state transition matrices (STMs) for orbit determination. The
        filter works on a copy, so the object passed in is never modified and
        can be reused, e.g. to run several filters from the same a priori state.
    measurements : MeasurementSpec
        Measurement specification object.
    settings : FilterSettings
        Filter configuration settings. Its ``measurement_sigmas``, keyed by
        dataset name, are set once, at construction and before the first
        editing pass, on the model behind each dataset they name (see
        :meth:`set_measurement_sigmas`). They therefore win over the sigma the
        model was built with, ``model.sigma`` reports them, and the datasets of
        every later iteration are built with them. The model is the only
        source: a sigma set on it afterwards (through
        :meth:`set_measurement_sigmas`, ``MeasurementSpec.edit`` or
        ``model.sigma = ...``, e.g. from a :meth:`fit` callback) takes over
        from the next iteration on. An ``ArrayWUnits`` value is converted to
        the dataset's units; a bare float is taken to be in them already.
    traj_name : str, optional
        Name for the trajectory BSP file. :meth:`fit` names the trajectories of
        later iterations after it.
    traj_dir : str, optional
        Directory to write trajectory, for this and every later iteration.
        Defaults to ``./data/kernels/scenario/`` under the current directory.
    overwrite_traj : bool
        If True, overwrite existing trajectory file.
    verbose : int, bool or None, optional
        Verbosity of the construction, as in :class:`~scarabaeus.Verbosity`:
        0 prints nothing, 1 one line, 2 the banners and progress bars of the
        propagation and of every dataset. Defaults to ``None``, the library
        default.

    See Also
    --------
    scarabaeus.LKF : Linearized Kalman Filter (sequential, covariance form).
    scarabaeus.SRIF : Square Root Information Filter (sequential, square-root form).
    scarabaeus.LSB : Batch Least-Squares estimator.
    scarabaeus.SRIFB : Batch Square Root Information Filter.
    scarabaeus.SolutionOD : Container for the estimated state history and covariance.

    Notes
    -----
    This class is not instantiated directly; use a concrete subclass
    (:class:`~scarabaeus.LKF`, :class:`~scarabaeus.SRIF`,
    :class:`~scarabaeus.LSB`, or :class:`~scarabaeus.SRIFB`).
    Call :meth:`fit` to run the filter and retrieve results via
    :class:`~scarabaeus.SolutionOD`.

    References
    ----------
    .. [1] Tapley, B. D., Schutz, B. E., & Born, G. H. (2004). *Statistical Orbit
       Determination*. Elsevier Academic Press. ISBN 978-0-12-683630-1.
    """

    # ------------------#
    # region   Errors  #
    # ------------------#
    class ConvergenceCriterionError(ValueError):
        """Raised when an unknown convergence criterion is requested."""

    class MissingAprioriSigmaError(ValueError):
        """Raised when a newly augmented state has no ``extra_apriori_sigmas`` entry."""

    class AprioriSigmaUnitsError(ValueError):
        """Raised when an ``extra_apriori_sigmas`` entry cannot be expressed in the
        units of the state element it initialises."""

    class AprioriSigmaSizeError(ValueError):
        """Raised when an ``extra_apriori_sigmas`` entry has more than one but fewer
        sigmas than the block it initialises has scalars."""

    class InitialCovarianceSizeError(ValueError):
        """Raised when the initial covariance does not match the size of the
        initial state (the first leg's on a sequence)."""

    class MissingGaussMarkovModelError(ValueError):
        """Raised when DMC process noise is used on a leg whose dynamics do not
        integrate the first-order Gauss-Markov acceleration it drives."""

    class ProcessNoiseBetaMismatchError(ValueError):
        """Raised when the DMC ``beta`` given in the settings differs from the
        decay rates of the Gauss-Markov acceleration in the dynamics."""

    class DuplicateProcessNoiseBodyError(ValueError):
        """Raised when two process noise settings drive the same body."""

    class NoiseReferenceUnavailableError(ValueError):
        """Raised when an RTN process noise drives a body whose reference
        trajectory is not in the trajectory SPK: on a sequence, any body other
        than the primary body of each leg."""

    class StochasticPartialsError(ValueError):
        """Raised when a measurement has a partial on a batch of a batched
        acceleration that is not in the filter state at its epoch: a
        stochastic batch acts on the measurements only through the
        trajectory, and a direct partial would be lost (see
        :attr:`FilterSettings.stochastic_batches`)."""

    class StochasticTransitionError(ValueError):
        """Raised when the STM step of a sequential filter moves a state that
        is not in the filter state over the step (see
        :attr:`FilterSettings.stochastic_batches`)."""

    class UnknownSigmaDatasetError(ValueError):
        """Raised when a measurement sigma names a dataset the filter does not
        have."""

    class MeasurementSigmaUnitsError(ValueError):
        """Raised when a measurement sigma cannot be expressed in the units of
        the dataset it is given for."""

    class SharedSigmaModelError(ValueError):
        """Raised when measurement sigmas would give one model two sigmas: the
        datasets one model builds (its components, or the entries that reuse
        it) share its sigma, so a sigma given for one of them must hold for
        all of them."""

    class UnusedBurnDirectionError(ValueError):
        """Raised when a finite burn leg carries a ``u_vec`` state together
        with ``dRA`` / ``dDEC`` for the same spacecraft. The burn is then
        pointed along the maneuver's ra/dec plus those biases, so ``u_vec``
        does not move it, yet its partials are not zero: estimating or
        considering it would fit a parameter the trajectory does not depend
        on."""

    class SequenceStateDroppedWarning(UserWarning):
        """Issued when a sequence leg drops a state the previous leg carried.

        Dropping is supported (the state is marginalised at the node and
        recovered when mapping back), so this is informational; silence it with
        ``warnings.filterwarnings("ignore", category=FilterOD.SequenceStateDroppedWarning)``.
        """

    class UnnoisedBodyWarning(UserWarning):
        """Issued when process noise is configured but an estimated, propagated
        body has none.

        Leaving a body noise-free is legitimate, so this is informational;
        silence it with
        ``warnings.filterwarnings("ignore", category=FilterOD.UnnoisedBodyWarning)``.
        """

    class CovarianceNotPSDWarning(RuntimeWarning):
        """Issued when a covariance mapped back across a sequence is not
        positive semi-definite beyond round-off."""

    # endregion Errors #
    # ------------------#

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def propagator(self):
        """The filter's own copy of the propagator (or ScenarioSetup) used to
        build the reference trajectory, re-linearised by :meth:`fit`. Replaced by a :class:`~scarabaeus.ScenarioSetup` when a :class:`~scarabaeus.MissionSequence` is provided.
        """
        return self._propagator

    @propagator.setter
    def propagator(self, value):
        self._propagator = value

    @property
    def measurements(self):
        """Measurement specification object passed at construction time."""
        return self._measurements

    @measurements.setter
    def measurements(self, value):
        self._measurements = value

    @property
    def settings(self):
        """Filter configuration (covariance, process noise, output options)."""
        return self._settings

    @settings.setter
    def settings(self, value):
        self._settings = value

    @property
    def trajectory(self):
        """Propagated reference trajectory stored in a SPICE BSP kernel with a
        companion JSON file for STMs and estimated parameters."""
        return self._trajectory

    @trajectory.setter
    def trajectory(self, value):
        self._trajectory = value

    @property
    def measurement_data(self):
        """Container for all measurement datasets, residuals, and editing flags."""
        return self._measurement_data

    @measurement_data.setter
    def measurement_data(self, value):
        self._measurement_data = value

    @property
    def n(self) -> int:
        """Dimension of the estimated state vector."""
        return self._n

    @n.setter
    def n(self, value: int):
        self._n = value

    @property
    def has_consider(self) -> bool:
        """``True`` if consider parameters are present in the state vector."""
        return self._has_consider

    @has_consider.setter
    def has_consider(self, value: bool):
        self._has_consider = value

    @property
    def flag_sequence(self) -> bool:
        """``True`` for multi-leg (mission-sequence) trajectories."""
        return self._flag_sequence

    @flag_sequence.setter
    def flag_sequence(self, value: bool):
        self._flag_sequence = value

    @property
    def SNC_flag(self) -> bool:
        """``True`` when State Noise Compensation (SNC) process noise is active."""
        return self._SNC_flag

    @SNC_flag.setter
    def SNC_flag(self, value: bool):
        self._SNC_flag = value

    @property
    def DMC_flag(self) -> bool:
        """``True`` when Dynamic Model Compensation (DMC) process noise is active."""
        return self._DMC_flag

    @DMC_flag.setter
    def DMC_flag(self, value: bool):
        self._DMC_flag = value

    @property
    def covariance_analysis(self) -> bool:
        """``True`` when running in covariance-analysis mode (no measurement updates)."""
        return self._covariance_analysis

    @covariance_analysis.setter
    def covariance_analysis(self, value: bool):
        self._covariance_analysis = value

    # ------------------------------------------------------------------
    # Solution-history attributes shared by every filter (LKF / LSB /
    # SRIF / SRIFB). They are populated during :meth:`_compute` and read
    # back by :class:`~scarabaeus.SolutionOD`. Defined once here so the
    # subclasses don't each repeat identical getter/setter plumbing.
    # ------------------------------------------------------------------
    @property
    def covariance_history(self) -> list:
        """Posterior covariance at each measurement epoch. Populated after
        calling :meth:`fit`."""
        return self._covariance_history

    @covariance_history.setter
    def covariance_history(self, value):
        self._covariance_history = value

    @property
    def covariance_consider_history(self) -> list:
        """Consider-augmented covariance at each measurement epoch (when consider
        parameters are active). Populated after calling :meth:`fit`."""
        return self._covariance_consider_history

    @covariance_consider_history.setter
    def covariance_consider_history(self, value):
        self._covariance_consider_history = value

    @property
    def state_deviation_history(self) -> list:
        """State deviation at each measurement epoch. Populated after calling
        :meth:`fit`."""
        return self._state_deviation_history

    @state_deviation_history.setter
    def state_deviation_history(self, value):
        self._state_deviation_history = value

    @property
    def prefit_residuals(self) -> dict:
        """Pre-update measurement residuals, keyed by epoch. Populated after
        calling :meth:`fit`."""
        return self._prefit_residuals

    @prefit_residuals.setter
    def prefit_residuals(self, value):
        self._prefit_residuals = value

    @property
    def postfit_residuals(self) -> dict:
        """Post-update measurement residuals, keyed by epoch. Populated after
        calling :meth:`fit`."""
        return self._postfit_residuals

    @postfit_residuals.setter
    def postfit_residuals(self, value):
        self._postfit_residuals = value

    @property
    def cost_history(self) -> list:
        """Weighted least-squares cost :math:`J = \\sum_i (r_i/\\sigma_i)^2` of the
        post-fit residuals of every iteration performed by :meth:`fit`, as
        ``[(J, n_residuals), ...]``."""
        return self._cost_hist

    # Whether this filter supports sequential process noise (SNC/DMC).
    # Batch estimators (LSB, SRIFB) override this to False.
    _supports_process_noise = True

    # Whether ``_compute`` already maps the last leg's solution back through the
    # sequence nodes, so that every leg of the deviation history holds the
    # solution of the whole data arc. Batch estimators (LSB, SRIFB) override
    # this to True; sequential filters hold per-leg solutions instead.
    _maps_back_sequence = False

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        propagator: Propagator | MissionSequence,
        measurements: MeasurementSpec,
        settings: FilterSettings,
        traj_name: Optional[str] = None,
        traj_dir: Optional[str] = None,
        overwrite_traj: bool = True,
        verbose: int | bool | None = None,
    ):
        # Store inputs. The filter keeps its own copy of the propagator: fit()
        # re-linearises it on every iteration, and doing that on the caller's
        # object would leave it starting from the estimate instead of the a
        # priori state, e.g. when reusing one propagator to compare filters.
        propagator = copy.deepcopy(propagator)
        self.propagator = propagator
        # The frame and units each component is given in. Propagating takes
        # the state to the base frame and model units, and a sequence's legs
        # do not keep the ones they were given in
        self._given_frames_units_by_leg = self._frames_units_as_given(propagator)
        self.measurements = measurements
        self.settings = settings
        self.initial_covariance = settings.initial_covariance

        # Before the propagation, which is the expensive part of the setup
        self._check_burn_u_vec_estimation(propagator)

        self._setup_started = time.perf_counter()
        level = Verbosity.resolve(verbose)
        if level >= Verbosity.FULL:
            Verbosity.banner(f"{type(self).__name__}: setting up")

        # Build trajectory and measurements, stages of the setup
        self._traj_dir = traj_dir
        with Verbosity.scope(Verbosity.inner(level)):
            self.trajectory, self.measurement_data = self._initialize(
                propagator,
                measurements,
                traj_name,
                traj_dir,
                overwrite_traj,
                verbose=level,
            )
        # fit() names later iterations after this one, so re-linearising does
        # not leave a new timestamped SPK behind on every pass
        self._traj_name = os.path.basename(self.trajectory.spk_path)

        self.first_iteration_measurement_data = self.measurement_data

        # Initialize flags
        self.SNC_flag = False
        self.DMC_flag = False
        self.covariance_analysis = False
        self.update_flag = True
        self.flag_desat = False
        # Always defined so the filter loops can test them directly (rather than
        # via hasattr); the sequence/non-sequence initializers refine them below.
        self.flag_node = False
        self.flag_MTM = False
        self.flag_sequence = self.trajectory.sequence_definition is not None
        # Stochastic batches of the last pass (see _stochastic_init), and the
        # epoch state a batch filter takes them out with (_epoch_state_leg)
        self._stochastic = None
        self._epoch_state = None
        self.covariance_states = None
        self.covariance_fill = None
        self.smoothed_covariance_fill = None
        # Per leg, the full covariance a batch filter's (LSB, SRIFB) history
        # rows are mapped from
        self.covariance_epoch = None
        self.covariance_consider_epoch = None

        # Setup based on trajectory type
        if self.flag_sequence:
            self._initialize_sequence_attributes()
        else:
            self._initialize_nonsequence_attributes()

        # Generate consider parameter partition (if applicable)
        self._init_consider_partition()

        # The filters index P0 with the initial state's partition
        n_initial = self.legs_n[0] if self.flag_sequence else self.n
        P0_shape = np.shape(self.initial_covariance.matrix_without_units())
        if P0_shape != (n_initial, n_initial):
            raise self.InitialCovarianceSizeError(
                f"The initial covariance is {P0_shape[0]}x{P0_shape[-1]}, but "
                f"the initial state has {n_initial} elements."
                + (
                    " On a sequence it covers the first leg only: states "
                    "added by later legs take their a-priori sigma from "
                    "extra_apriori_sigmas."
                    if self.flag_sequence
                    else ""
                )
            )
        self.initial_covariance = self._initial_covariance_in_state_frame_and_units()

        # Validate and apply settings
        self._apply_settings()

        # Track cumulative correction w.r.t. iteration-1 reference
        # frozen "initial" state definition
        self._ref0_state_def = self.trajectory.state_definition
        # cumulative correction applied to the reference, in ref0 coordinates
        self._delta0_total = np.zeros((self.n, 1), dtype=float)
        # optional history of the total after each pass
        self._delta0_hist = []
        # per-epoch deviation [n_epochs x n_states] applied to the reference so far,
        # and the filter epochs its rows belong to
        self._cumulative_deviation = None
        self._cumulative_epochs = None
        # solution history
        self._solution_history = []
        self._solution_history_smooth = []
        # Solutions formed on the current reference; _reinitialize has them
        # keep it (SolutionOD._pin_reference) before replacing it
        self._open_solutions = []
        # weighted least-squares cost per iteration, as (J, n_residuals)
        self._cost_hist = []
        # convergence test of every iteration, parallel to _delta0_hist
        self._convergence_hist = []
        # summary of the last convergence test performed by fit()
        self.convergence_info = None

        # Shared output containers (populated during _compute, read by
        # SolutionOD). Subclasses add only their own extra containers.
        self._covariance_history = []
        self._covariance_consider_history = []
        self._state_deviation_history = []
        self._prefit_residuals = {}
        self._postfit_residuals = {}

        # Process-noise model: configured here when provided and supported,
        # otherwise rejected for batch estimators that cannot use it.
        self.process_noise = None
        if self.settings.process_noise is not None:
            if self._supports_process_noise:
                self._initialize_process_noise_from_settings()
            else:
                raise NotImplementedError(
                    f"Process noise is not supported by {type(self).__name__}."
                )

    # endregion Constructor #
    # -----------------------#

    # -----------------------------------
    #             Methods
    # -----------------------------------

    def _initialize_nonsequence_attributes(self) -> None:
        """
        Initialize filter attributes for a single-arc (non-sequence) trajectory.

        Notes
        -----
        Sets the following attributes:

        ``n`` : int
            Dimension of the state vector, from the size of the first stored STM.
        ``state_vector`` : list
            State definition of :attr:`trajectory`.
        ``flag_MTM`` : bool
            ``True`` when the first stored STM is a Maneuver Transition Matrix
            (MTM): the state carries a ``dv_man`` block (``dv_man1``,
            ``dv_man2``), wherever it sits, and the first STM maps it into its
            velocity with the identity (:meth:`_is_maneuver_matrix`), the
            signature of an impulsive delta-v carried in the state vector.
        """
        self.n = self.trajectory.get_stored_STM(0).shape[0]
        self.state_vector = self.trajectory.state_definition

        # Check if dV is introduced analytically via MTM
        # If the first STM is an MTM, dV is already in the state vector
        self.flag_MTM = False
        if not self.flag_sequence:
            MTM_candidate = self.trajectory.get_stored_STM(0)
            if len(MTM_candidate) > 6:
                self.flag_MTM = self._is_maneuver_matrix(MTM_candidate, self.state_vector)

    @staticmethod
    def _is_maneuver_matrix(STM, state_definition) -> bool:
        """
        Whether ``STM`` maps a delta-v of the state into its velocity.

        Each ``dv_man`` block (``dv_man1``, ``dv_man2``) pairs with the
        velocity of its own body, else with the first velocity of the state,
        as :meth:`~scarabaeus.ScenarioSetup._dv_injections` places the burn;
        the blocks are found by name, so they may sit anywhere in the state.

        Parameters
        ----------
        STM : numpy.ndarray
            ``(n, n)`` transition matrix in the order of ``state_definition``.
        state_definition : list of tuple
            ``(name, dim, est_flag, dyn_flag, owner, value)`` entries.

        Returns
        -------
        bool
            ``True`` when the velocity rows of some ``dv_man`` block's columns
            form the identity.
        """
        blocks, cursor = {}, 0
        for name, size, _est, _dyn, body, _value in state_definition:
            blocks.setdefault((name, getattr(body, "spice_id", None)), (cursor, int(size)))
            cursor += int(size)
        velocities = [key for key in blocks if key[0] == "velocity"]
        if not velocities:
            return False
        STM = np.asarray(STM, dtype=float)
        for key, (d0, d_size) in blocks.items():
            if key[0] not in ("dv_man", "dv_man1", "dv_man2"):
                continue
            v0, v_size = blocks[("velocity", key[1])] if ("velocity", key[1]) in blocks \
                else blocks[velocities[0]]
            if v_size == d_size and np.array_equal(
                STM[v0 : v0 + v_size, d0 : d0 + d_size], np.eye(d_size)
            ):
                return True
        return False

    def _initialize_sequence_attributes(self) -> None:
        """
        Initialize filter attributes for a multi-leg (sequence) trajectory.

        Single-epoch entries of the sequence definition are events (maneuver
        nodes) and multi-epoch entries are propagation legs; keeping them apart
        lets the filter map the covariance across the trajectory's
        discontinuities.

        Notes
        -----
        Sets the following attributes:

        ``sequence_epochs`` : list of np.ndarray
            Epoch array of every sequence entry, events included.
        ``n`` : int
            Full state dimension, from the propagator. The filters reassign it
            to the current leg's width while they run.
        ``n_global`` : int
            Full state dimension (the union of all legs), kept fixed while
            ``n`` changes.
        ``events_epochs`` : list of float
            Epoch of each event.
        ``legs_n`` : list of int
            State dimension of each propagation leg.
        ``legs_epochs`` : list of np.ndarray
            Epoch arrays of the propagation legs only.
        ``legs_model`` : list of StateArray
            State model of each propagation leg.
        ``new_sigmas`` : list of ArrayWUnits
            The ``initial_covariance.extra_apriori_sigmas`` values, units intact,
            kept for inspection. The a-priori covariance of the states a leg
            adds is built in :meth:`_apriori_new_states`, which converts each
            sigma to the units of the state element it initialises and rotates
            a position or velocity to the base frame.
        ``flag_node`` : bool
            ``False``; the filter sets it when it reaches an event epoch.
        """

        # TDB seconds past J2000 (``et``), whatever time system each entry
        # is defined in: ``times`` would give TT, TAI or GPS seconds for one
        # defined in those
        self.sequence_epochs = [
            np.atleast_1d(np.asarray(epoch.et, dtype=float))
            for epoch in self.trajectory.sequence_definition.epochs_vec
        ]
        self.n = self.propagator.full_state_vector.size
        # _compute moves self.n to each leg's width in turn. Not n_full:
        # _init_consider_partition sets that to the current leg's width
        self.n_global = self.n
        self.events_epochs = [
            sublist[0] for sublist in self.sequence_epochs if len(sublist) == 1
        ]

        self.legs_n = [
            num
            for num in self.trajectory._sequence_definition.states_n
            if isinstance(num, (int, np.integer))
        ]
        self.legs_epochs = [lst for lst in self.sequence_epochs if len(lst) > 1]
        self.legs_model = [
            model
            for model in self.trajectory._sequence_definition.models
            if isinstance(model, StateArray)
        ]
        # Kept as ArrayWUnits: a bare number here invites the same units trap
        # the covariance seeding had, since these sigmas are only meaningful
        # against the units of the state element they initialise.
        self.new_sigmas = list(
            self.initial_covariance.extra_apriori_sigmas.values()
        )
        self.flag_node = False

    def _apply_settings(self) -> None:
        """
        Apply :class:`~scarabaeus.FilterSettings` to the filter after trajectory initialisation.

        Processes optional settings fields in order:

        1. ``initial_deviation`` — if provided, calls :meth:`_set_initial_deviation`.
        2. ``process_noise``     — if provided, calls :meth:`_configure_process_noise`
           which sets ``SNC_flag`` and/or ``DMC_flag`` and stores noise parameters.
        3. ``covariance_analysis`` — copies the boolean flag onto ``self``.

        ``measurement_sigmas`` is not among them: :meth:`_initialize` sets it on
        the models once, at construction, and every later iteration builds its
        datasets from the models (see :meth:`set_measurement_sigmas`).

        Returns
        -------
        None
        """
        # Initial deviation
        if self.settings.initial_deviation is not None:
            self._set_initial_deviation(self.settings.initial_deviation)

        # Process noise
        if self.settings.process_noise is not None:
            self._configure_process_noise(self.settings.process_noise)

        # Flags
        self.covariance_analysis = self.settings.covariance_analysis

    def _set_initial_deviation(self, x0) -> None:
        """
        Set the a priori state deviation :math:`\\bar x_0`.

        Parameters
        ----------
        x0 : array_like or list of ArrayWUnits and ArrayWFrame
            The deviation of the a priori state from the reference it is
            given with. Numbers are in the base frame and the units the state
            is integrated in. One quantity per state component may be in any
            units and, for a position or velocity, any frame: each goes to the
            integrated units of its component, and each body's position and
            velocity to the base frame together (see
            :meth:`_deviation_in_integration_frame_and_units`).

        Raises
        ------
        ValueError
            If the deviation does not have the size of the state.
        """
        if isinstance(x0, (list, tuple)) and any(
                isinstance(value, (ArrayWUnits, ArrayWFrame)) for value in x0):
            x0 = self._deviation_in_integration_frame_and_units(x0)
        x0 = np.asarray(x0, dtype=float)
        if x0.ndim == 1:
            x0 = x0.reshape(-1, 1)

        expected_size = self.n if hasattr(self, "n") else None
        if expected_size and x0.shape[0] != expected_size:
            raise ValueError(
                f"Initial deviation size ({x0.shape[0]}) != state dim ({expected_size})."
            )
        self.initial_deviation = x0

    def _integrated_initial_state(self) -> StateArray:
        """The initial state as integrated: base frame and model units (on a
        sequence, that of the first leg)."""
        if isinstance(self.propagator, ScenarioSetup):
            return next(model for model in self.propagator.mission_sequence.models
                        if isinstance(model, StateArray))
        return self.propagator.full_state_vector

    def _deviation_in_integration_frame_and_units(self, deviation: list) -> np.ndarray:
        """
        A state deviation given per component, in the frame and units the
        state is integrated in.

        Parameters
        ----------
        deviation : list of ArrayWUnits, ArrayWFrame or array_like
            One entry per component of the initial state, in its order. A
            quantity goes to the units its component is integrated in; one
            without units, or a bare number, is taken in them already. Each
            body's position and velocity in a frame go to the base frame
            together, through the Jacobian of the state transformation at the
            initial epoch (:meth:`~scarabaeus.StateArray.frame_change_jacobian`),
            so a rotating frame gives the velocity its rotation term.

        Returns
        -------
        numpy.ndarray
            ``(n,)`` deviation.

        Raises
        ------
        ValueError
            If the deviation does not have one entry of the right size per
            component, or a quantity has units of another dimension.
        """
        state = self._integrated_initial_state()
        entries = list(state.state)
        if len(deviation) != len(entries):
            raise ValueError(
                f"The initial deviation has {len(deviation)} entries, but the "
                f"initial state has {len(entries)} components."
            )
        unitless = Units.get_units("unitless")
        components, frames = [], []
        for (name, size, estimation, dynamics, owner, value), given in zip(entries, deviation):
            quantity = getattr(given, "quantity", given)
            units = value.quantity.units
            given_units = getattr(quantity, "units", None)
            # Units refuse comparison with None: test for it first
            if (isinstance(quantity, ArrayWUnits) and given_units is not None
                    and units is not None and given_units != unitless and given_units != units):
                values = ArrayWUnits.values_in(quantity, units)
            else:
                values = getattr(quantity, "values", quantity)
            values = np.asarray(values, dtype=float).ravel()
            if values.size != int(size):
                raise ValueError(
                    f"The initial deviation of '{name}' has {values.size} elements, "
                    f"not {int(size)}."
                )
            # Held in the frame it is given in, to go to the integration frame
            given_frame = getattr(given, "frame", None)
            components.append((name, size, estimation, dynamics, owner,
                               ArrayWFrame(ArrayWUnits(values, units),
                                           value.frame if given_frame is None else given_frame)))
            frames.append(value.frame)
        dx = np.concatenate([np.ravel(c[5].quantity.values) for c in components])
        et = float(np.asarray(state.epoch.et, dtype=float).ravel()[0])
        return StateArray.frame_change_jacobian(components, frames, et, state.origin) @ dx

    def _configure_process_noise(
        self, pn: Union[ProcessNoiseSettings, List[ProcessNoiseSettings]]
    ) -> None:
        """
        Configure process noise model, or one per noised body for a list.

        Parameters
        ----------
        pn : ProcessNoiseSettings or list of ProcessNoiseSettings
            Process noise settings, one per noised body for a list.

        Returns
        -------
        None
            Sets ``process_noise_type``, ``process_noise_Q_cont``,
            ``process_noise_beta`` (single values for a single settings
            object, lists otherwise) and ``SNC_flag``/``DMC_flag``.
        """
        settings = pn if isinstance(pn, list) else [pn]
        # Single values for a single model, as before; lists otherwise
        single = len(settings) == 1
        types = [s.type for s in settings]
        self.process_noise_type = types[0] if single else types
        self.process_noise_Q_cont = (
            settings[0].Q_cont if single else [s.Q_cont for s in settings]
        )

        if "DMC" in types:
            self.process_noise_beta = (
                settings[0].beta if single else [s.beta for s in settings]
            )
            self.DMC_flag = True

        if "SNC" in types:
            self.SNC_flag = True

    def set_measurement_sigmas(
        self, sigmas: Dict[str, Union[ArrayWUnits, float]]
    ) -> None:
        """
        Set the measurement sigma of datasets by name, through their models.

        Each sigma is set on the model that built the dataset, so
        ``model.sigma`` reports it and the datasets of every later iteration
        are built with it, and is written to the dataset's current ``sigma``
        column as well. The construction applies ``settings.measurement_sigmas``
        this way; call it between iterations, from a :meth:`fit` callback, to
        reweight the data.

        Parameters
        ----------
        sigmas : dict
            ``{dataset_name: sigma}``. An ``ArrayWUnits`` sigma is converted to
            the dataset's units; a bare float is taken to be in them already.
            One model has one sigma, so the datasets it builds -- the
            components of a two-component measurement, or the entries of a
            spec that reuse it -- share it. A component left out keeps its
            current sigma; any other dataset of that model must be given the
            same sigma.

        Raises
        ------
        UnknownSigmaDatasetError
            If a name is not one of the filter's datasets.
        MeasurementSigmaUnitsError
            If a sigma cannot be converted to its dataset's units.
        SharedSigmaModelError
            If the datasets of one model would be given different sigmas.

        Examples
        --------
        >>> def reweight(filt, iteration, solution):
        ...     if iteration == 1:
        ...         filt.set_measurement_sigmas({"GS1 Range": ArrayWUnits(5.0, m)})
        >>> solution, n_iters, converged = lkf.fit(callback=reweight)
        """
        self._set_model_sigmas(sigmas, self.measurement_data.datasets)
        self.measurement_data._build_indices()

    def _set_model_sigmas(
        self, sigmas: Dict[str, Union[ArrayWUnits, float]], datasets: list
    ) -> None:
        """
        Set measurement sigmas on the models that built ``datasets``, and on the
        datasets' ``sigma`` columns.

        Everything is checked before anything is set, so a refused call leaves
        the models and the datasets as they were.

        Parameters
        ----------
        sigmas : dict
            ``{dataset_name: sigma}``, as for :meth:`set_measurement_sigmas`.
        datasets : list of MeasurementDataSet
            The datasets the models built, matched to them through
            ``_sigma_sources``, which :meth:`_initialize` records.

        Raises
        ------
        UnknownSigmaDatasetError, MeasurementSigmaUnitsError, SharedSigmaModelError
            As for :meth:`set_measurement_sigmas`.
        """
        by_name = {}
        for ds in datasets:
            by_name.setdefault(ds.set_name, []).append(ds)
        unknown = set(sigmas) - set(by_name)
        if unknown:
            raise self.UnknownSigmaDatasetError(
                f"measurement_sigmas names unknown dataset(s) {sorted(unknown)}. "
                f"Available datasets: {sorted(by_name)}."
            )

        values = {}
        for name, sigma in sigmas.items():
            units = by_name[name][0].units
            # The sigma column is in the dataset's units, so a sigma in other
            # units (km for a range dataset in m, say) is converted into them,
            # and one in incompatible units is refused.
            if getattr(sigma, "units", None) is not None and units is not None:
                try:
                    sigma = sigma.convert_to(units)
                except ValueError as err:
                    raise self.MeasurementSigmaUnitsError(
                        f"measurement_sigmas['{name}'] is in {sigma.units}, which "
                        f"cannot be converted to the dataset's units ({units}): {err}"
                    ) from err
            values[name] = float(getattr(sigma, "values", sigma))

        # One sigma per model, one value per dataset it builds in a call. Every
        # entry of a model that any of these sigmas reaches is checked, since
        # setting the model changes the datasets of all of them.
        reached = [m for m, built in self._sigma_sources if set(built) & set(values)]
        new_sigma = {}
        for model, built in self._sigma_sources:
            if not any(model is m for m in reached):
                continue
            # A dataset not named keeps the sigma it was built with
            vector = [
                values[n]
                if n in values
                else float(np.asarray(by_name[n][0].data["sigma"], dtype=float).ravel()[0])
                for n in built
            ]
            units = by_name[built[0]][0].units
            if any(by_name[n][0].units != units for n in built):
                units = None
            if id(model) in new_sigma and new_sigma[id(model)][1] != vector:
                raise self.SharedSigmaModelError(
                    f"'{model.name}' builds the datasets "
                    f"{new_sigma[id(model)][2]} and {built}, which would be given "
                    f"the sigmas {new_sigma[id(model)][1]} and {vector}. One model "
                    "has one sigma: give its datasets the same one, or give "
                    "each its own model."
                )
            new_sigma[id(model)] = (model, vector, built, units)

        for model, vector, _, units in new_sigma.values():
            value = vector[0] if len(vector) == 1 else np.array(vector)
            model.sigma = ArrayWUnits(value, units) if units is not None else value
        for name, value in values.items():
            for ds in by_name[name]:
                ds.data["sigma"] = np.full_like(
                    np.asarray(ds.data["sigma"], dtype=float), value
                )

    def _process_noise_settings(self) -> List[ProcessNoiseSettings]:
        """
        The process noise settings, one per noised body.

        Returns
        -------
        list of ProcessNoiseSettings
            ``settings.process_noise`` as a list, empty without process noise.
        """
        pn = self.settings.process_noise
        if pn is None:
            return []
        return list(pn) if isinstance(pn, list) else [pn]

    def _process_noise_models(self) -> list:
        """
        The process noise models, one per noised body.

        Returns
        -------
        list of ProcessNoise
            :attr:`process_noise` as a list, empty without process noise.
        """
        if self.process_noise is None:
            return []
        if isinstance(self.process_noise, list):
            return self.process_noise
        return [self.process_noise]

    def _process_noise_description(self) -> str:
        """
        Process noise types for the filter printout.

        Returns
        -------
        str
            The model type (e.g. ``'SNC'``) for a single model, otherwise each
            type with the body it drives, e.g. ``'DMC (sc), SNC (ast)'``.
        """
        settings = self._process_noise_settings()
        if len(settings) == 1:
            return settings[0].type
        return ", ".join(
            f"{s.type} ({getattr(model.body, 'name', model.body)})"
            for s, model in zip(settings, self._process_noise_models())
        )

    @staticmethod
    def _print_epoch(epoch: float, progress: float, quantities: dict) -> None:
        """
        Print a filter's line for one epoch, at full verbosity.

        Parameters
        ----------
        epoch : float
            Epoch, in TDB seconds past J2000.
        progress : float
            Percentage of the measurement span covered.
        quantities : dict
            Label and value of each quantity, in the order printed.
        """
        values = "   ".join(f"{label} = {value:.4e}" for label, value in quantities.items())
        print(f"  [{epoch:.2f} TDB | {progress:5.1f}%] {values}")

    @staticmethod
    def _print_event(epoch: float) -> None:
        """
        Print that a filter reached a sequence event, at full verbosity.

        Parameters
        ----------
        epoch : float
            Epoch of the event, in TDB seconds past J2000.
        """
        print(f"  [{epoch:.2f} TDB] event: re-initializing the filter")

    def _setup_summary(self, *details: str) -> str:
        """
        The line a filter prints once built, at summary verbosity and above.

        Parameters
        ----------
        *details : str
            Filter-specific items to append, e.g. the estimator of a
            :class:`~scarabaeus.CustomFilter`.

        Returns
        -------
        str
            The filter, its datasets and measurements, the details, the
            process noise, if any, and the time since construction began.
        """
        datasets = getattr(self.measurement_data, "datasets", None) or []
        n_meas = sum(len(np.atleast_1d(d.data.get("outlier_flag", []))) for d in datasets)
        items = [f"{len(datasets)} datasets", f"{n_meas} measurements", *details]
        if self.process_noise is not None:
            items.append(f"process noise {self._process_noise_description()}")
        items.append(f"{time.perf_counter() - self._setup_started:.1f} s")
        return f"{type(self).__name__}: set up, " + ", ".join(items)

    def _initialize_process_noise_from_settings(self) -> None:
        """
        Initialize the process noise models from settings.

        Creates one process noise object (SNC or DMC) per
        :class:`~scarabaeus.ProcessNoiseSettings`, driving the states of its
        ``body`` (the primary body of the trajectory when not given), and
        computes their discrete-time covariances. A single model is kept as
        is, several as a list, which the filters stack (see
        :meth:`~scarabaeus.ProcessNoise.combined_gamma_at`).

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If process noise type is not recognized.
        DuplicateProcessNoiseBodyError
            If two settings drive the same body.
        NoiseReferenceUnavailableError
            If an RTN noise drives a body whose reference trajectory is not
            available (see :meth:`_reference_position_velocity`).
        ProcessNoiseBetaMismatchError
            If a DMC ``beta`` is given and differs from the decay rates of the
            Gauss-Markov acceleration in the dynamics.

        Warns
        -----
        UnnoisedBodyWarning
            If an estimated, propagated body has no process noise.
        """
        all_settings = self._process_noise_settings()

        # Get state and sequence definitions
        state_def = self.trajectory.state_definition
        seq_def = self.trajectory.sequence_definition
        primary = (
            self.trajectory._legs[0]["body"]
            if self.flag_sequence
            else self.trajectory.body
        )

        models = []
        for pn_settings in all_settings:
            body = pn_settings.body if pn_settings.body is not None else primary

            # Create appropriate process noise object
            if pn_settings.type == "SNC":
                model = StateNoiseCompensation(
                    continuous_time_covariance=pn_settings.Q_cont,
                    state_definition=state_def,
                    sequence_definition=seq_def,
                    max_interval=pn_settings.max_interval,
                    body=body,
                )

            elif pn_settings.type == "DMC":
                model = DynamicalModelCompensation(
                    continuous_time_covariance=pn_settings.Q_cont,
                    state_definition=state_def,
                    sequence_definition=seq_def,
                    beta=pn_settings.beta,
                    max_interval=pn_settings.max_interval,
                    body=body,
                )

            else:
                raise ValueError(
                    f"Unknown process noise type: {pn_settings.type}. "
                    "Must be 'SNC' or 'DMC'."
                )

            # The models add up, so a second one on a body would double its noise
            body_id = getattr(model.body, "spice_id", model.body)
            if any(getattr(m.body, "spice_id", m.body) == body_id for m in models):
                raise self.DuplicateProcessNoiseBodyError(
                    "Two ProcessNoiseSettings drive "
                    f"{getattr(model.body, 'name', model.body)}: give each body "
                    "a single one."
                )
            models.append(model)

        self.process_noise = models[0] if len(models) == 1 else models
        self._warn_unnoised_bodies()

        # Compute discrete-time covariances over the filtering timeline
        self._build_timeline()

        # DMC decays at the rates the dynamics integrate the Gauss-Markov
        # acceleration with, so a beta given in the settings is only checked
        for pn_settings, model in zip(all_settings, models):
            if pn_settings.type != "DMC" or pn_settings.beta is None:
                continue
            reference = self._reference_fogm_beta(
                model._noise_epochs(self.timeline_times), model.body
            )
            # A leg without the body has no rate (and no noise)
            reference = reference[np.all(np.isfinite(reference), axis=1)]
            if not np.allclose(reference, model.beta, rtol=1e-6, atol=0.0):
                raise self.ProcessNoiseBetaMismatchError(
                    f"The DMC beta in ProcessNoiseSettings ({model.beta}) "
                    "differs from the decay rates of the Gauss-Markov acceleration "
                    f"in the dynamics ({np.unique(reference, axis=0)}). DMC takes "
                    "them from the dynamics: omit beta from ProcessNoiseSettings."
                )

        # Set flag
        types = {pn_settings.type for pn_settings in all_settings}
        self.SNC_flag = "SNC" in types
        self.DMC_flag = "DMC" in types

    def _warn_unnoised_bodies(self) -> None:
        """
        Warn about every estimated, propagated body the process noise does
        not drive.

        Returns
        -------
        None

        Warns
        -----
        UnnoisedBodyWarning
            Once per body with an estimated, dynamic ``position`` and no
            process noise.
        """
        if self.flag_sequence:
            definitions = [model.state for model in self.legs_model]
        else:
            definitions = [self.trajectory.state_definition]
        noised = {
            getattr(model.body, "spice_id", model.body)
            for model in self._process_noise_models()
        }

        unnoised = {}
        for definition in definitions:
            for name, _, est_flag, dyn_flag, owner, _ in definition:
                owner_id = getattr(owner, "spice_id", owner)
                if (
                    name == "position"
                    and est_flag == "estimated"
                    and dyn_flag == "dynamic"
                    and owner_id not in noised
                ):
                    unnoised.setdefault(owner_id, owner)

        for owner in unnoised.values():
            warnings.warn(
                f"{getattr(owner, 'name', owner)} is estimated and propagated "
                "but has no process noise. Add a ProcessNoiseSettings with its "
                "body, unless it is meant to be noise-free.",
                self.UnnoisedBodyWarning,
                stacklevel=3,
            )

    def _initialize(
        self,
        propagator: Propagator | MissionSequence,
        measurements: MeasurementSpec,
        traj_name: Optional[str] = None,
        traj_dir: Optional[str] = None,
        overwrite_traj: bool = True,
        verbose: int | bool | None = None,
    ) -> Tuple[Trajectory, FilterDataManager]:
        """
        Initialize the reference trajectory and measurement data used by the filter.

        This method propagates the supplied dynamical model, writes the propagated
        reference trajectory to an SPICE BSP file, attaches the associated STMs, and
        constructs the measurement datasets required by the orbit determination
        filter.  If a :class:`~scarabaeus.MissionSequence` is supplied, it is first
        propagated into a :class:`~scarabaeus.ScenarioSetup`, which is then used as
        the downstream propagator representation.

        Measurement descriptors are converted into concrete measurement datasets by
        updating each measurement model with the current reference state and calling
        its dataset-generation routine.  The resulting datasets are collected into a
        :class:`~scarabaeus.FilterDataManager`, which also applies the configured
        measurement editing rules.  Outlier flags are preserved across repeated
        filter iterations by accumulating edited measurements with a logical OR.

        Parameters
        ----------
        propagator : Propagator or MissionSequence
            Dynamical model used to generate the reference trajectory.  A standard
            propagator is propagated directly.  A mission sequence is first converted
            into a propagated :class:`~scarabaeus.ScenarioSetup`.
        measurements : MeasurementSpec
            Iterable measurement specification.  Each entry must contain a
            ``"model"`` field and may optionally contain ``"observed_meas"``,
            ``"dataset_name"``, ``"epochs"`` and ``"target"`` fields.  The
            measurements are taken of ``"target"`` when given, else of
            ``propagator.primary_body``.
        traj_name : str, optional
            Name of the trajectory BSP file.  If not provided, a unique name is
            generated from the target body name and the current time.
        traj_dir : str, optional
            Directory where the trajectory BSP file is written.  Defaults to the
            directory the filter was built with, else ``./data/kernels/scenario/``
            relative to the current working directory.
        overwrite_traj : bool, optional
            If ``True``, remove an existing BSP file with the same name before
            writing the new trajectory.
        verbose : int, bool or None, optional
            Verbosity of the setup (see :class:`~scarabaeus.Verbosity`). The
            propagation and the datasets are its stages: they print in full at
            2 and nothing below, and are given that level. Defaults to
            ``None``, the library default.

        Returns
        -------
        trajectory : Trajectory
            Propagated reference trajectory with STMs attached.
        fdm : FilterDataManager
            Measurement data manager containing the generated datasets, editing
            metadata, and accumulated outlier flags.

        Raises
        ------
        ValueError
            If the propagated model does not contain an STM.
        ValueError
            If the target body cannot be inferred from
            ``propagator.primary_body``.
        ValueError
            If a measurement descriptor does not contain the required ``"model"``
            field.

        Notes
        -----
        This method is called during filter construction and again during iterative
        re-linearization.  For this reason, measurement editing flags are not reset
        after the first call: once a measurement has been marked as an outlier, it
        remains excluded in subsequent iterations.
        """
        # The propagation and the datasets are stages of the setup: their own
        # output is the detail of full verbosity
        verbose = Verbosity.inner(Verbosity.resolve(verbose))

        # Directories
        traj_dir = traj_dir or self._traj_dir or (os.getcwd() + "/data/kernels/scenario/")
        os.makedirs(traj_dir, exist_ok=True)

        # Propagate trajectory
        if isinstance(propagator, MissionSequence):
            scenario = propagator.propagate(verbose=verbose)
            self.propagator = scenario  # swap to ScenarioSetup for downstream use
            propagator = scenario
        elif isinstance(propagator, ScenarioSetup):
            propagator.propagate(verbose=verbose)
        else:
            # display_progress would outlive the call: the scope does not
            with Verbosity.scope(verbose):
                propagator.propagate()

        # Trajectory filename
        body_obj = getattr(propagator, "primary_body", None)
        body_str = (
            body_obj.name if (body_obj and hasattr(body_obj, "name")) else "target"
        )
        if traj_name is None:
            traj_name = f"{body_str}_traj_{int(time.time())}.bsp"
            if verbose >= Verbosity.FULL:
                print(f"  reference trajectory: {traj_name} (generated name)")
        traj_path = os.path.join(traj_dir, traj_name)
        if overwrite_traj and os.path.isfile(traj_path):
            os.remove(traj_path)

        # Build trajectory
        if isinstance(propagator, ScenarioSetup):
            trajectory = Trajectory(leg_array=propagator)
            trajectory.write_to_spk(traj_path, **self._trajectory_write_formats())

        else:
            # The reference trajectory is the primary body's, when the state
            # propagates it; any other body the state propagates is read from
            # it with get_states(body=...)
            states = propagator.propagated_state_array
            trajectory = Trajectory(
                state_array=states, body=Trajectory._propagated_body(states, body_obj)
            )
            trajectory.write_to_spk(traj_path, **self._trajectory_write_formats())
        # A propagated state array carries one STM per output epoch; a
        # structured history is kept factored, not rebuilt
        stms = getattr(propagator, "structured_STM", None)
        if stms is None:
            stms = getattr(propagator, "STM", None)
        if stms is not None:
            trajectory.add_STMs(
                stms,
                None if isinstance(propagator, ScenarioSetup) else trajectory.epoch,
            )
        else:
            raise ValueError("Propagator must have STM for OD.")

        # Build measurement datasets
        if body_obj is None:
            raise ValueError(
                "Cannot infer target spacecraft from propagator.primary_body."
            )

        datasets = []
        sigma_sources = []
        for i, meas in enumerate(measurements):
            if "model" not in meas:
                raise ValueError(
                    f"Measurement descriptor {i} missing required keys 'model'."
                )

            model = meas["model"]
            observed_meas = meas.get("observed_meas", None)
            dataset_name = meas.get("dataset_name", None)
            epochs = meas.get("epochs", None)

            # Datasets are always regenerated here, even when the spec already
            # carries one from MeasurementSpec.compute(). Those are computed
            # against whatever reference the caller chose for inspecting
            # residuals, typically the true trajectory, whereas the filter needs
            # them against its own reference, which is perturbed and changes on
            # every iterate() pass. Reusing them would quietly feed the filter
            # residuals taken about the wrong trajectory.
            #
            # Outlier flags do carry over, because they live on the observations
            # (ObsData.meas_outliers) and are reseeded into each regenerated
            # dataset.
            model.update_reference_state(self.propagator.full_state_vector)
            # The analytical light-time partials map a deviation between the
            # endpoints of an observable through the reference STMs, in the
            # frame the reference is integrated in. Models that do not read it
            # ignore it.
            model.set_trajectory(trajectory, frame=self._integration_frame(propagator))
            # A camera on the spacecraft imaging another estimated body names
            # that body; everything else observes the primary.
            target = meas.get("target")
            ds = model.generate_measurement_dataset(
                dataset_name,
                target=body_obj if target is None else target,
                observed_meas=observed_meas,
                epochs=epochs,
                verbose=verbose,
            )
            datasets.append(ds)
            # A two-component model (ra/dec, sample/line) builds one dataset per
            # component, all of them carrying its one sigma
            built = ds if isinstance(ds, (list, tuple)) else [ds]
            sigma_sources.append((model, [d.set_name for d in built]))
            # The filters pair the partials with deviations and STMs in the
            # frame the reference is integrated in
            self._partials_in_integration_frame(
                model,
                built,
                observed_meas[0] if observed_meas is not None else epochs,
                self._integration_frame(propagator),
            )
        self._sigma_sources = sigma_sources

        # First call: settings.measurement_sigmas go on the models, once, and
        # before the editing below, which therefore weights the residuals by
        # them, as every later iteration does
        first_call = not hasattr(self, "_edited_outlier_flags")
        if first_call and self.settings.measurement_sigmas is not None:
            flat = [
                d for ds in datasets
                for d in (ds if isinstance(ds, (list, tuple)) else [ds])
            ]
            self._set_model_sigmas(self.settings.measurement_sigmas, flat)

        # The constructor's build is iteration 1, about the a priori
        # trajectory; every re-linearisation is the next one. Editing starts
        # at settings.editing_start_iteration
        self._build_iteration = 1 if first_call else self._build_iteration + 1
        editing_method = self.settings.editing_method
        if self._build_iteration < self.settings.editing_start_iteration:
            editing_method = None

        # The flags each dataset arrives with (from its observations), to
        # tell what this pass's editing adds
        arriving_flags = {
            d.set_name: np.array(d.data["outlier_flag"], dtype=bool).copy()
            for ds in datasets
            for d in (ds if isinstance(ds, (list, tuple)) else [ds])
        }

        # Build FilterDataManager
        fdm = FilterDataManager(
            datasets,
            editing_method=editing_method,
            editing_datasets=self.settings.editing_datasets,
            editing_kwargs=self.settings.editing_kwargs,
            save_path=self.settings.output.fdm_output_path,
            save_name=self.settings.output.fdm_output_name,
            save_format=getattr(self.settings.output, "fdm_output_format", "json"),
        )

        if editing_method is not None and self._build_iteration == 1:
            self._warn_a_priori_editing(fdm, arriving_flags)

        # Accumulating, a point flagged in one iteration stays flagged in
        # every later one (OR). Otherwise each iteration's editing stands on
        # its own, so a point flagged about an earlier, worse reference comes
        # back once the reference fits it. Flags on the observations are
        # reseeded into every regenerated dataset either way.
        if not first_call and self.settings.editing_accumulate:
            for ds in fdm.datasets:
                if ds.set_name in self._edited_outlier_flags:
                    new_flags = np.array(ds.data["outlier_flag"], dtype=bool)
                    self._edited_outlier_flags[ds.set_name] |= new_flags
                    ds.data["outlier_flag"] = self._edited_outlier_flags[
                        ds.set_name
                    ].copy()
            fdm._build_indices()
        else:
            self._edited_outlier_flags = {
                ds.set_name: np.array(ds.data["outlier_flag"], dtype=bool).copy()
                for ds in fdm.datasets
            }

        return trajectory, fdm

    @staticmethod
    def _frames_units_of(state) -> dict:
        """
        Frame and units of each component of a state.

        Parameters
        ----------
        state : StateArray

        Returns
        -------
        dict
            ``{(name, owner_key): (frame, units)}``, ``owner_key`` as
            :meth:`~scarabaeus.StateArray._owner_key` gives it.
        """
        return {
            (name, StateArray._owner_key(owner)): (value.frame, value.quantity.units)
            for name, _, _, _, owner, value in state.state
        }

    @classmethod
    def _frames_units_as_given(cls, propagator) -> list:
        """
        Frame and units each state component is given in, before any
        propagation, one mapping per leg (one for a single arc).

        Parameters
        ----------
        propagator : Propagator, MissionSequence or ScenarioSetup
            The reference, not yet propagated by the filter. A
            :class:`~scarabaeus.ScenarioSetup` has already put its legs in its
            base frame and model units, so those are the ones it gives.

        Returns
        -------
        list of dict
            :meth:`_frames_units_of` of each leg's state, in the order of
            ``legs_model``.
        """
        if isinstance(propagator, ScenarioSetup):
            propagator = propagator.mission_sequence
        if isinstance(propagator, MissionSequence):
            return [
                cls._frames_units_of(model)
                for model in propagator.models if isinstance(model, StateArray)
            ]
        state = getattr(propagator, "state_vector", None)
        return [cls._frames_units_of(state)] if state is not None else [{}]

    def _given_frames_units(self, leg: Optional[int] = None) -> dict:
        """
        Frame and units each state component was given in.

        The filters work in the base frame and the units the state is
        integrated in (km and km/s, :attr:`~scarabaeus.StateDefinition.MODEL_UNITS`);
        these are the ones to give results back in, as
        :attr:`Propagator.state_vector` gives its state back.

        Parameters
        ----------
        leg : int, optional
            Index into ``legs_model`` on a sequence. Ignored on a single arc.

        Returns
        -------
        dict
            ``{(name, owner_key): (frame, units)}`` (see
            :meth:`_frames_units_of`). A single arc reads them from the
            propagator's ``state_vector``, which :meth:`_reinitialize` keeps in
            them; a sequence from the legs as given to the filter.
        """
        if not self.flag_sequence:
            state = getattr(self.propagator, "state_vector", None)
            if state is not None:
                return self._frames_units_of(state)
        given = getattr(self, "_given_frames_units_by_leg", None) or [{}]
        return given[min(leg or 0, len(given) - 1)]

    # Frame the measurement models take their partials in when a dataset
    # records none: the default ``frame`` of
    # Measurement.generate_measurement_dataset
    _PARTIALS_FRAME = "J2000"

    @staticmethod
    def _integration_frame(propagator) -> str:
        """
        Name of the frame the reference trajectory is integrated in.

        Parameters
        ----------
        propagator : Propagator or ScenarioSetup
            The propagated reference.

        Returns
        -------
        str
            The propagator's base frame; for a sequence, the base frame every
            leg integrates in (:class:`~scarabaeus.ScenarioSetup` refuses legs
            with different ones).
        """
        if isinstance(propagator, ScenarioSetup):
            sequence = propagator.mission_sequence
            propagator = next(
                prop for model, prop in zip(sequence.models, sequence.props)
                if isinstance(model, StateArray)
            )
        return DynamicalUtils.frame_name(propagator.base_frame)

    def _partials_in_integration_frame(
        self, model, datasets: list, epoch_array, frame: str
    ) -> None:
        """
        Express the position and velocity columns of the partials in the
        frame the reference trajectory is integrated in.

        The measurement models take their partials with respect to positions
        and velocities in the frame of the dataset (``MeasurementDataSet.frame``,
        :attr:`_PARTIALS_FRAME`, J2000, when it records none), whereas the
        filters pair each row with deviations and STMs in the base frame of
        the propagation. With :math:`\\mathbf{x}` a body's position and
        velocity, the columns of every body the row holds are mapped through
        the Jacobian of the state transformation at the row's epoch
        :math:`t_2`,

        .. math::

            H_{base} = H_{data}\\,
                \\frac{\\partial \\mathbf{x}_{data}}{\\partial \\mathbf{x}_{base}},

        the 6x6 SPICE state transformation (its 3x3 rotation block for a
        position without velocity). Columns of other components are left as
        they are: those that depend on a frame (a station location, a
        landmark, a camera mounting) carry their own. The datasets are changed
        in place.

        Parameters
        ----------
        model : Measurement
            The model that built ``datasets``. Its state layout at each epoch
            (on a sequence, that of the leg the epoch falls in, as it picks
            it to take the partials) locates the columns.
        datasets : list of MeasurementDataSet
            The datasets ``model`` built, one per component.
        epoch_array : EpochArray
            Epochs the model took the partials at, one per row.
        frame : str
            Frame the reference is integrated in (:meth:`_integration_frame`).
            Nothing is done to a dataset whose partials are in it.
        """
        partials_frames = [
            DynamicalUtils.frame_name(ds.frame) if getattr(ds, "frame", None) is not None
            else self._PARTIALS_FRAME
            for ds in datasets
        ]
        if all(name == frame for name in partials_frames):
            return
        epochs = epoch_array.atleast_1d()
        sequence = getattr(model, "_sequence_definition", None) is not None

        # Per row, the (position, velocity) column starts of each body, the
        # velocity None when the row holds the position alone
        layouts = []
        cached = {}
        for epoch in epochs:
            if sequence:
                model._use_leg_state_definition(epoch)
            definition = getattr(model, "_state_definition", None)
            key = id(definition)
            if key not in cached:
                cached[key] = self._kinematic_columns(definition)
            layouts.append(cached[key])

        for ds, partials_frame in zip(datasets, partials_frames):
            if partials_frame == frame:
                continue
            partials = ds.data["partials"]
            rows = np.atleast_2d(np.asarray(
                [np.asarray(p, dtype=float).ravel() for p in partials], dtype=float
            ))
            t2 = np.asarray(ds.data["t2"], dtype=float).ravel()
            # Jacobian of x_data by x_base at each distinct epoch: the image
            # of the identity, one state per row
            ets, which = np.unique(t2, return_inverse=True)
            images = SpiceManager.transform_states(
                np.repeat(ets, 6), np.tile(np.eye(6), (ets.size, 1)),
                0, frame, 0, partials_frame,
            )
            jacobians = np.asarray(images, dtype=float).reshape(-1, 6, 6).transpose(0, 2, 1)
            for k, row in enumerate(rows):
                M = jacobians[which[k]]
                for position, velocity in layouts[k]:
                    if velocity is None:
                        cols = np.arange(position, position + 3)
                        row[cols] = row[cols] @ M[:3, :3]
                    else:
                        cols = np.r_[position:position + 3, velocity:velocity + 3]
                        row[cols] = row[cols] @ M
            # Kept in the container the model gave them in
            if isinstance(partials, np.ndarray) and partials.dtype != object:
                ds.data["partials"] = rows.reshape(np.shape(partials))
            else:
                ds.data["partials"] = [row.copy() for row in rows]

    @staticmethod
    def _kinematic_columns(definition) -> list:
        """
        Column starts of each body's position and velocity in a partial row.

        Parameters
        ----------
        definition : list of tuple or None
            ``(name, size, estimation, dynamics, owner, ...)`` per component,
            in column order; ``None`` for a model without a state definition,
            whose rows hold its target's position and velocity.

        Returns
        -------
        list of tuple
            ``(position_start, velocity_start)`` per body, ``velocity_start``
            ``None`` for a body with a position and no velocity.
        """
        if definition is None:
            return [(0, 3)]
        starts = {}
        cursor = 0
        for entry in definition:
            name, size, owner = entry[0], int(entry[1]), entry[4]
            if name in ("position", "velocity"):
                starts.setdefault(StateArray._owner_key(owner), {})[name] = cursor
            cursor += size
        return [
            (body["position"], body.get("velocity"))
            for body in starts.values() if "position" in body
        ]

    # Share of a dataset's points that editing about the a priori trajectory
    # may flag before the filter warns
    _A_PRIORI_EDITING_WARN_FRACTION = 0.5

    def _warn_a_priori_editing(self, fdm, arriving_flags: dict) -> None:
        """
        Warn when editing about the a priori trajectory flags most of a
        dataset.

        A threshold on residuals about a poor a priori takes most points for
        outliers, and with :attr:`FilterSettings.editing_accumulate` they stay
        out for the whole fit.

        Parameters
        ----------
        fdm : FilterDataManager
            The edited data of the a priori pass.
        arriving_flags : dict
            Each dataset's flags before editing, keyed by dataset name.
        """
        for ds in fdm.datasets:
            flags = np.array(ds.data["outlier_flag"], dtype=bool)
            before = arriving_flags.get(ds.set_name)
            if before is None or before.shape != flags.shape or flags.size == 0:
                continue
            added = int(np.count_nonzero(flags & ~before))
            if added > self._A_PRIORI_EDITING_WARN_FRACTION * flags.size:
                warnings.warn(
                    f"Editing about the a priori trajectory flagged {added} of "
                    f"the {flags.size} points of '{ds.set_name}'. If the a priori "
                    "is far from the solution, FilterSettings("
                    "editing_start_iteration=2, editing_accumulate=False) edits "
                    "about the re-linearised reference instead.",
                    RuntimeWarning,
                    stacklevel=4,
                )

    def fit(
        self,
        traj_name: Optional[str] = None,
        traj_dir: Optional[str] = None,
        overwrite_traj: bool = True,
        max_iterations: int = 10,
        convergence_threshold: float = 1e-6,
        convergence_threshold_cost: float = 1e-3,
        convergence_criterion: str = "any",
        verbose: int | bool | None = None,
        if_sequential_smooth: bool = False,
        callback: Optional[Callable] = None,
    ):
        """
        Perform iterative orbit determination with automatic convergence checking.

        Runs the filter iteratively, applying state corrections from each solution
        to the next iteration until convergence or maximum iterations is reached.

        Two convergence tests are evaluated at every iteration:

        * **State deviation** — RMS of the estimated deviation mapped back to the
          epoch, compared against ``convergence_threshold``.  This is the strict
          test: it declares convergence only when the reference trajectory stops
          moving.
        * **Cost function** — relative change of the normalised weighted
          least-squares cost :math:`J/n = \\sum_i (r_i/\\sigma_i)^2 / n` between
          consecutive iterations, compared against ``convergence_threshold_cost``.
          When the problem is weakly observable the deviation keeps wandering
          along the unobservable directions while the measurement fit no longer
          improves; the run has converged as far as the data can tell, and only
          this test detects it.

        ``convergence_criterion`` selects how the two are combined.  The cost is
        normalised by the number of residuals so that measurement editing (which
        changes that number between iterations) is not mistaken for a cost change.

        Parameters
        ----------
        traj_name : str, optional
            Base name for trajectory files. Iteration number will be appended.
            If None, the name the filter was built with is the base.
            Defaults to None.
        traj_dir : str, optional
            Directory for trajectory files. If None, the directory the filter
            was built with. Defaults to None.
        overwrite_traj : bool, optional
            Whether to overwrite existing trajectories. Defaults to True.
        max_iterations : int, optional
            Maximum number of iterations. Defaults to 10.
        convergence_threshold : float, optional
            RMS deviation threshold for convergence. Defaults to 1e-6.
        convergence_threshold_cost : float, optional
            Threshold on the *relative* change of the normalised weighted cost
            :math:`|\\Delta (J/n)| / (J/n)` between consecutive iterations.
            Defaults to 1e-3.
        convergence_criterion : str, optional
            How the two tests are combined:

            * ``'any'`` — converged as soon as either test passes (default).
            * ``'deviation'`` — RMS deviation only (pre-cost-test behaviour).
            * ``'cost'`` — cost-function stagnation only; the criterion of
              choice for weakly observable problems.
            * ``'both'`` — both tests must pass.
        verbose : int, bool or None, optional
            Verbosity, as in :class:`~scarabaeus.Verbosity`: 0 prints nothing,
            1 one line per iteration and the outcome, 2 the banners, the
            per-epoch lines of the filter and the propagation and datasets of
            every re-linearization. ``False`` is 0 and ``True`` 2. Defaults to
            ``None``, the library default.
        if_sequential_smooth : bool, optional
            If True, applies sequential smoothing after filtering. In a
            covariance analysis only the covariances are smoothed. Defaults to
            False. A sequential filter carrying stochastic batches
            (:attr:`FilterSettings.stochastic_batches`) smooths every
            iteration whatever this says: the batches that left the filter
            state get their estimate from all the data only from the
            smoother, and the reference is moved by the smoothed solution.
        callback : callable, optional
            Called as ``callback(filter, iteration, solution)`` after every
            iteration, once its convergence test is done (its outcome is the
            last entry of ``_convergence_hist``) and before the filter is
            reinitialized for the next one. Its return value is ignored. It is
            the place to reweight or edit the data between iterations: a sigma
            set on a model (:meth:`set_measurement_sigmas`, or
            ``model.sigma = ...``) or an outlier flagged through
            ``MeasurementSpec.flag`` takes effect when the datasets are rebuilt
            for the next iteration, so one made after the last iteration does
            nothing within this call. Other settings are not guaranteed to be
            picked up mid-run. Defaults to None.

        Returns
        -------
        solution : SolutionOD
            Final filter solution from the last iteration.
        iteration_count : int
            Number of iterations performed.
        converged : bool
            Whether convergence was achieved.

        Raises
        ------
        ConvergenceCriterionError
            If ``convergence_criterion`` is not one of the accepted values.
        NotImplementedError
            If ``if_sequential_smooth=True`` on a batch filter (LSB, SRIFB).

        Notes
        -----
        The cost is always evaluated on the *filter* post-fit residuals, also
        when ``if_sequential_smooth=True``, so the iterations are compared on a
        like-for-like basis.  Its per-iteration history is available as
        :attr:`cost_history`, and the outcome of the last convergence test as
        ``convergence_info``. Every iteration's test is kept in
        ``_convergence_hist``, which :meth:`SolutionOD.save` writes to each
        ``iter_<k>`` block.

        Reweighting the data from ``callback`` changes the scale of the cost, so
        the cost test of the next iteration compares two differently weighted
        costs; prefer ``convergence_criterion='deviation'`` across a change of
        sigmas.

        Examples
        --------
        >>> # Automatic iteration with convergence checking
        >>> lkf = LKF(propagator, covariance, measurements)
        >>> solution, n_iters, converged = lkf.fit(
        ...     max_iterations=5,
        ...     convergence_threshold=1e-6
        ... )
        >>> print(f"Converged in {n_iters} iterations: {converged}")

        >>> # Weakly observable problem: stop when the fit stops improving
        >>> solution, n_iters, converged = lkf.fit(
        ...     max_iterations=10,
        ...     convergence_threshold_cost=1e-3,
        ...     convergence_criterion="cost",
        ... )

        >>> # Loosen the range sigma after the first iteration
        >>> def reweight(filt, iteration, solution):
        ...     if iteration == 1:
        ...         filt.set_measurement_sigmas({"GS1 Range": ArrayWUnits(5.0, m)})
        >>> solution, n_iters, converged = lkf.fit(callback=reweight)
        """

        criterion = str(convergence_criterion).lower()
        if criterion not in ("any", "deviation", "cost", "both"):
            raise self.ConvergenceCriterionError(
                f"Unknown convergence_criterion '{convergence_criterion}'. "
                "Choose 'any', 'deviation', 'cost', or 'both'."
            )

        if if_sequential_smooth and type(self).__name__ in ("LSB", "SRIFB"):
            raise NotImplementedError(
                f"Sequential smoothing (if_sequential_smooth=True) is not supported "
                f"for batch filters ({type(self).__name__}). Smoothing requires "
                f"epoch-by-epoch time updates, which batch filters do not perform. "
                f"Use SRIF or LKF instead."
            )

        if self.covariance_analysis:
            max_iterations = 1  # Force single pass semantics

        level = Verbosity.resolve(verbose)
        full = level >= Verbosity.FULL
        name = type(self).__name__

        if full:
            Verbosity.banner(f"{name}: fit")
            if self.covariance_analysis:
                print("  covariance analysis: one pass")
            else:
                print(f"  max iterations: {max_iterations}")
                print(
                    f"  convergence: {criterion} of RMS deviation < "
                    f"{convergence_threshold:.1e}, relative cost change < "
                    f"{convergence_threshold_cost:.1e}"
                )

        if traj_name is None:
            traj_name = self._traj_name

        converged = False
        solution = None
        rms_deviation = 0.0
        cost = float("nan")
        cost_normalized = float("nan")
        cost_normalized_prev = float("nan")
        cost_change = float("inf")
        n_residuals = 0
        converged_deviation = False
        converged_cost = False

        # An iteration's time includes the re-linearization before it
        started = time.perf_counter()
        for iteration in range(1, max_iterations + 1):
            # The later iterations open before their re-linearization
            if full and iteration == 1:
                Verbosity.heading(f"{name}: iteration {iteration}")

            # Compute filter solution
            solution = self._compute(printOutput=full)
            self._solution_history.append(solution)

            # Cost of this pass, from the filter post-fit residuals (i.e. before
            # any smoothing, so that all iterations are comparable)
            if not self.covariance_analysis:
                cost, n_residuals = self._cost_function()
                self._cost_hist.append((cost, n_residuals))

            # Apply sequential smoothing if requested (covariances only in a
            # covariance analysis), and always with stochastic batches in a
            # sequential filter (a batch filter solves for them with every
            # datum already)
            stochastic = (
                getattr(self, "_stochastic", None) is not None
                and self._supports_process_noise
            )
            if if_sequential_smooth or stochastic:
                solution = self._smoother(printOutput=full)
                if self.settings.output.save_smoothed_solution:
                    self._solution_history_smooth.append(solution)

            if self.covariance_analysis:
                # No deviation / no convergence test / no reinit
                converged = True
                if level >= Verbosity.SUMMARY:
                    print(
                        f"{name}: covariance analysis, one pass, "
                        f"{time.perf_counter() - started:.1f} s"
                    )
                if callback is not None:
                    callback(self, iteration, solution)
                break

            # Get state deviation from solution
            if self.flag_sequence:
                # NOTE: A state shared by several legs is taken from the first leg
                # carrying it. That is consistent only if every leg holds the same
                # solution. Batch filters map the last leg's solution back through
                # the nodes themselves; for sequential filters, whose legs hold the
                # solution of the data up to that leg only, the final estimate is
                # mapped back here. Per-leg solutions would mix e.g. the initial
                # state of the first arc with burn parameters fitted together with
                # a different, discarded state. Smoothed legs already hold the
                # solution of all the data and are taken as they are.
                smoothed = (solution.deviation_smooth is not None
                            and len(solution.deviation_smooth) > 0)
                deviation = solution.map_state_deviation_to_epoch(
                    map_back_sequence=not (self._maps_back_sequence or smoothed)
                )
                deviation = self.propagator._deviation_history_to_global_dx(deviation)
            else:
                deviation = solution.map_state_deviation_to_epoch()

            # Total deviation w.r.t. first reference after this pass. Filters return
            # either (n,) or (n, 1); a flat one would broadcast the total to (n, n).
            deviation = np.asarray(deviation, dtype=float).reshape(-1, 1)
            self._delta0_hist.append(self._delta0_total + deviation)

            # Check convergence
            rms_deviation = np.sqrt(np.mean(deviation**2))

            # Relative change of the normalized cost. Normalizing by the number
            # of residuals keeps the test meaningful when measurement editing
            # changes how many measurements are processed between iterations.
            cost_normalized = cost / n_residuals if n_residuals > 0 else float("nan")
            cost_change = float("inf")
            if np.isfinite(cost_normalized) and np.isfinite(cost_normalized_prev):
                cost_change = abs(cost_normalized - cost_normalized_prev) / max(
                    abs(cost_normalized_prev), 1e-300
                )

            converged_deviation = bool(rms_deviation < convergence_threshold)
            converged_cost = bool(cost_change < convergence_threshold_cost)

            if criterion == "deviation":
                converged = converged_deviation
            elif criterion == "cost":
                converged = converged_cost
            elif criterion == "both":
                converged = converged_deviation and converged_cost
            else:  # "any"
                converged = converged_deviation or converged_cost

            self._convergence_hist.append(
                {
                    "iteration": iteration,
                    "rms_deviation": float(rms_deviation),
                    "cost": float(cost),
                    "n_residuals": int(n_residuals),
                    "cost_normalized": float(cost_normalized),
                    # no previous cost on the first pass: null, not Infinity
                    "cost_relative_change": (
                        float(cost_change) if np.isfinite(cost_change) else None
                    ),
                    "converged_deviation": converged_deviation,
                    "converged_cost": converged_cost,
                    "converged": bool(converged),
                }
            )

            if level >= Verbosity.SUMMARY:
                triggers = [
                    label for label, met in (
                        ("RMS deviation", converged_deviation),
                        ("cost", converged_cost),
                    ) if converged and met
                ]
                print(self._iteration_summary(
                    iteration, rms_deviation, cost_normalized, cost_change,
                    n_residuals, triggers, time.perf_counter() - started,
                ))
            started = time.perf_counter()

            if callback is not None:
                callback(self, iteration, solution)

            if converged:
                break

            cost_normalized_prev = cost_normalized

            # Reinitialize for next iteration (if not last iteration)
            if iteration < max_iterations:
                # Generate trajectory name for next iteration
                if traj_name is not None:
                    # Strip .bsp extension if present
                    base_name = traj_name.replace(".bsp", "")
                    next_traj_name = f"{base_name}_it{iteration+1}.bsp"
                else:
                    next_traj_name = None

                if full:
                    Verbosity.heading(f"{name}: iteration {iteration + 1}")
                with Verbosity.scope(Verbosity.inner(level)):
                    self._reinitialize(
                        state_deviation=deviation,
                        traj_name=next_traj_name,
                        traj_dir=traj_dir,
                        overwrite_traj=overwrite_traj,
                        verbose=level,
                    )

                # Only a correction applied to the reference is accumulated: the
                # a priori of later passes, and the cumulative deviation their
                # solutions report on top of their own, are relative to it. The
                # last pass's correction is never applied, so a later fit() call
                # resumes from the same reference without counting it twice.
                self._delta0_total = self._delta0_total + deviation
                if solution.deviation_est is not None:
                    self._cumulative_deviation = solution.deviation_cumulative.copy()
                    self._cumulative_epochs = np.asarray(
                        getattr(self, "timeline_times", []), dtype=float
                    )

        if not self.covariance_analysis:
            self.convergence_info = {
                "criterion": criterion,
                "iterations": iteration,
                "converged": converged,
                "rms_deviation": rms_deviation,
                "rms_deviation_threshold": convergence_threshold,
                "converged_deviation": converged_deviation,
                "cost": cost,
                "cost_normalized": cost_normalized,
                "cost_relative_change": cost_change,
                "cost_relative_change_threshold": convergence_threshold_cost,
                "converged_cost": converged_cost,
                "n_residuals": n_residuals,
            }

        if (
            not self.covariance_analysis
            and not converged
            and level >= Verbosity.SUMMARY
        ):
            print(f"{name}: did not converge in {max_iterations} iterations")

        # Automatically save final solution if requested through OutputSettings
        if solution is not None and getattr(self.settings, "output", None) is not None:
            out = self.settings.output
            if getattr(out, "solution_output_path", None) is not None:
                solution.save()

        return solution, iteration, converged

    def _iteration_summary(
        self,
        iteration: int,
        rms_deviation: float,
        cost_normalized: float,
        cost_change: float,
        n_residuals: int,
        triggers: list,
        elapsed: float,
    ) -> str:
        """
        The line fit() prints per iteration, at summary verbosity and above.

        Parameters
        ----------
        iteration : int
            Iteration number, from 1.
        rms_deviation : float
            RMS of the state deviation of the pass.
        cost_normalized : float
            Cost per residual, J/n.
        cost_change : float
            Relative change of J/n from the previous pass; ``inf`` on the first.
        n_residuals : int
            Number of weighted residuals; 0 when the cost is unavailable.
        triggers : list of str
            The tests the pass converged on; empty if it did not converge.
        elapsed : float
            Wall-clock time of the pass, in seconds.

        Returns
        -------
        str
            The line.
        """
        line = f"{type(self).__name__}: iteration {iteration}, RMS deviation {rms_deviation:.3e}"
        if n_residuals > 0:
            line += f", J/n {cost_normalized:.3e} (n = {n_residuals})"
            if np.isfinite(cost_change):
                line += f", relative cost change {cost_change:.1e}"
        else:
            line += ", no weighted residuals (cost test inactive)"
        line += f", {elapsed:.1f} s"
        if triggers:
            line += f", converged ({' and '.join(triggers)})"
        return line

    @staticmethod
    def _accumulate_deviation(
        cumulative: Optional[np.ndarray],
        cumulative_epochs: Optional[np.ndarray],
        deviation: np.ndarray,
        epochs: np.ndarray,
        max_epoch_shift: float = 1.0,
    ) -> np.ndarray:
        """
        Add one iteration's per-epoch deviation to the running total, row by epoch.

        The filter epochs are not fixed across iterations: they are spacecraft
        times ``t2``, which move with the reference trajectory, and the set of
        epochs can change (data edited in one iteration but not the next,
        measurements that share an epoch in one iteration and not the next). Rows
        are therefore paired by epoch rather than by position. A row of
        ``deviation`` is paired with the row of ``cumulative`` whose epoch is its
        nearest neighbour, when that pairing is mutual and the epochs are within
        ``max_epoch_shift`` seconds. A row with no partner has no cumulative
        value: it is set to NaN and a warning names how many rows that affects.

        Parameters
        ----------
        cumulative : np.ndarray or None
            Running total from the previous iterations [n_prev x n_states], or
            None on the first iteration.
        cumulative_epochs : np.ndarray or None
            Epochs of the rows of ``cumulative``.
        deviation : np.ndarray
            This iteration's deviation [n x n_states].
        epochs : np.ndarray
            Epochs of the rows of ``deviation``.
        max_epoch_shift : float, optional
            Largest epoch difference [s] accepted when pairing rows.

        Returns
        -------
        np.ndarray
            Running total over this iteration's epochs [n x n_states].
        """
        deviation = np.asarray(deviation, dtype=float)
        if cumulative is None:
            return deviation.copy()
        cumulative = np.asarray(cumulative, dtype=float)

        n_new = deviation.shape[0]
        have_epochs = (
            cumulative_epochs is not None
            and len(cumulative_epochs) == cumulative.shape[0]
            and len(epochs) == n_new
            and n_new > 0
            and cumulative.shape[0] > 0
        )
        if not have_epochs or cumulative.shape[1:] != deviation.shape[1:]:
            if cumulative.shape == deviation.shape:
                return cumulative + deviation
            warnings.warn(
                f"Cumulative deviation dropped: the previous iteration's "
                f"{cumulative.shape} cannot be matched to this iteration's "
                f"{deviation.shape}. deviation_cumulative is NaN.",
                RuntimeWarning,
                stacklevel=3,
            )
            return np.full_like(deviation, np.nan)

        prev = np.asarray(cumulative_epochs, dtype=float)
        new = np.asarray(epochs, dtype=float)

        def nearest(src, ref):
            """Index into sorted ``ref`` of the nearest neighbour of each ``src``."""
            if len(ref) == 1:
                return np.zeros(len(src), dtype=int)
            j = np.clip(np.searchsorted(ref, src), 1, len(ref) - 1)
            left = j - 1
            return np.where(np.abs(src - ref[left]) <= np.abs(src - ref[j]), left, j)

        j = nearest(new, prev)  # new row -> previous row
        back = nearest(prev, new)  # previous row -> new row
        paired = (back[j] == np.arange(n_new)) & (np.abs(new - prev[j]) <= max_epoch_shift)

        out = np.full_like(deviation, np.nan)
        out[paired] = cumulative[j[paired]] + deviation[paired]
        n_unpaired = int(n_new - paired.sum())
        if n_unpaired:
            warnings.warn(
                f"{n_unpaired} of {n_new} filter epochs have no counterpart in the "
                f"previous iteration; their deviation_cumulative rows are NaN.",
                RuntimeWarning,
                stacklevel=3,
            )
        return out

    def _reinitialize(
        self,
        state_deviation: Optional[np.ndarray] = None,
        state_vector: Optional[StateArray] = None,
        traj_name: Optional[str] = None,
        traj_dir: Optional[str] = None,
        overwrite_traj: bool = True,
        verbose: int | bool | None = None,
    ) -> None:
        """
        Reinitialize the filter for iterative estimation.

        Updates the state vector by applying deviations from a previous filter iteration,
        re-propagates the trajectory, and rebuilds measurement datasets. This method
        enables iterative orbit determination where each iteration refines the reference
        trajectory using corrections from the previous filter solution.

        Parameters
        ----------
        state_deviation : np.ndarray, optional
            State deviation vector from previous filter iteration (e.g., from
            solution.map_state_deviation_to_epoch()), in the base frame and the
            units the state is integrated in, as every deviation of the
            filters. If provided, this deviation is added to the state as
            integrated, which then goes back to the frames and units it was
            given in, so ``propagator.state_vector`` keeps them across
            iterations. Shape should be (n,) or (n, 1). Defaults to None.
        state_vector : StateArray, optional
            New state vector to use, in any frames and units. If None, uses the
            current propagator's state vector. If state_deviation is provided,
            it will be applied to this state vector, once the propagator has
            put it in the frame and units it integrates in. Defaults to None.
        traj_name : str, optional
            Name for the new trajectory BSP file. If None, auto-generates a name.
            Defaults to None.
        traj_dir : str, optional
            Directory to write the new trajectory. If None, the directory the
            filter was built with. Defaults to None.
        overwrite_traj : bool, optional
            If True, overwrites existing trajectory file with the same name.
            Defaults to True.
        verbose : int, bool or None, optional
            Verbosity of the re-linearization, as for :meth:`_initialize`.
            Defaults to ``None``, the library default.

        Returns
        -------
        None
            Updates self.trajectory and self.measurement_data in place.

        Raises
        ------
        ValueError
            If state_deviation is provided but state_vector cannot be determined.

        See Also
        --------
        fit : Automatic iterative estimation with convergence checking.
        _apply_state_deviation : Applies deviation to state vector components.
        _initialize : Builds trajectory and measurement datasets.

        Notes
        -----
        The solutions formed on the current reference first keep it
        (:meth:`SolutionOD._pin_reference`): the trajectory, initial state and
        leg models they were formed on, and the reference values at their own
        epochs, which the new SPK would shadow in the SPICE pool.

        This method modifies the FilterOD object in place by:
        1. Applying state deviation to the state vector (if provided)
        2. Re-propagating the trajectory with the updated state
        3. Rebuilding measurement datasets
        4. Re-initializing filter attributes (sequence, ground stations, etc.)

        The body objects are NOT modified - the same spacecraft body is used across
        iterations for simplicity. Each iteration operates on the same SPICE ID.

        Examples
        --------
        Work between iterations goes in a :meth:`fit` callback, which runs
        before this method rebuilds the data, rather than in calls to this
        method and ``_compute``:

        >>> lkf = LKF(propagator, covariance, measurements)
        >>> def between_iterations(filt, iteration, solution):
        ...     if iteration == 1:
        ...         filt.set_measurement_sigmas({"GS1 Range": ArrayWUnits(5.0, m)})
        >>> solution, n_iters, converged = lkf.fit(
        ...     max_iterations=3, callback=between_iterations
        ... )
        """
        # The solutions formed on the reference about to be replaced keep it:
        # the new SPK answers for the same bodies, so read theirs now
        for solution in getattr(self, "_open_solutions", None) or ():
            solution._pin_reference()
        self._open_solutions = []

        if self.flag_sequence:
            # Reinitialize the propagator with updated state
            self.propagator._reinitialize_from_deviation_global(state_deviation)
        elif state_vector is not None and state_deviation is None:
            # A new state, in frames and units of its own, which the propagator
            # records as it does a state it is built with
            self.propagator.reinitialize(state_vector=state_vector)
        else:
            if state_vector is not None:
                # The deviation is in the frame and units the state is
                # integrated in: the propagator takes the state to them first
                self.propagator.reinitialize(state_vector=state_vector)
            if (
                not hasattr(self.propagator, "full_state_vector")
                or self.propagator.full_state_vector is None
            ):
                raise ValueError(
                    "Cannot determine state vector. Either provide state_vector parameter "
                    "or ensure propagator has a valid state_vector attribute."
                )
            # The state as integrated: base frame and model units, those of
            # the deviation
            state_vector = self.propagator.full_state_vector

            # Apply state deviation if provided
            if state_deviation is not None:
                state_vector = self._apply_state_deviation(
                    state_vector, state_deviation
                )

            # Back to the frames and units the state was given in, so the
            # propagator keeps them for its state_vector and its
            # original-frame outputs, iteration after iteration, as it would
            # for a state it was built with
            self.propagator.reinitialize(
                state_vector=self.propagator._convert_to_original_frames(state_vector)
            )

        # Rebuild trajectory and measurement data
        self.trajectory, self.measurement_data = self._initialize(
            propagator=self.propagator,
            measurements=self.measurements,
            traj_name=traj_name,
            traj_dir=traj_dir,
            overwrite_traj=overwrite_traj,
            verbose=verbose,
        )

        # Re-check sequence definition (may have changed)
        self.flag_sequence = self.trajectory.sequence_definition is not None

        # Re-initialize sequence or non-sequence attributes
        if self.flag_sequence:
            self._initialize_sequence_attributes()
        else:
            self._initialize_nonsequence_attributes()

        # Re-generate consider parameter partition (if applicable)
        self._init_consider_partition()
        self._apply_settings()

    def _trajectory_write_formats(self) -> dict:
        """
        On-disk formats for the sidecars written beside a trajectory SPK.

        The STM history is the largest artifact an OD run produces — one matrix
        per output epoch, growing with the square of the state size — so a
        finely sampled arc or an extra solve-for parameter can push it into
        hundreds of megabytes of JSON. ``OutputSettings.trajectory_output_format``
        selects the compact binary form instead; note that
        ``fdm_output_format`` is a different setting covering the measurement
        records, not these.

        Returns
        -------
        dict
            Keyword arguments for :meth:`~scarabaeus.Trajectory.write_to_spk`.
        """
        output = getattr(self, "settings", None) and self.settings.output
        fmt = getattr(output, "trajectory_output_format", "json")
        return {
            "stm_format": fmt,
            "sidecar_format": fmt,
            # The filter serves its own STM lookups from the in-memory history,
            # so the sidecar it writes here is for whoever reads the trajectory
            # back later. A run that never does can skip the largest artifact
            # an OD produces.
            "write_stms": bool(getattr(output, "save_trajectory_stms", True)),
        }

    def _apply_state_deviation(
        self,
        state_vector: StateArray,
        state_deviation: np.ndarray,
    ) -> StateArray:
        """
        Apply state deviation to state vector components.

        Adds deviation from filter solution to each component of the state vector,
        properly handling position, velocity, and other parameter types while
        preserving units and frames. Each slice of the deviation is read in the
        units and frame of its component, so ``state_vector`` must be the state
        as integrated (``propagator.full_state_vector``: base frame and model
        units), the frame and units of the filters' deviations.

        Parameters
        ----------
        state_vector : StateArray
            State vector to update, in the frame and units of the deviation.
        state_deviation : np.ndarray
            Deviation vector to apply, shape (n,) or (n, 1).

        Returns
        -------
        StateArray
            New state vector with deviation applied.

        Raises
        ------
        ValueError
            If deviation size doesn't match state vector size.
        """
        # Flatten deviation
        deviation = np.atleast_1d(state_deviation.flatten())

        # Check size consistency
        expected_size = sum(entry[1] for entry in state_vector.state)
        if len(deviation) != expected_size:
            raise ValueError(
                f"State deviation size ({len(deviation)}) does not match "
                f"state vector size ({expected_size})."
            )

        # Build new state with deviation applied
        new_state = []
        dev_idx = 0

        for state_entry in state_vector.state:
            state_type, size, estimate_flag, component_type, body, value = state_entry

            # Extract deviation for this component
            component_deviation = deviation[dev_idx : dev_idx + size]
            dev_idx += size

            # Apply deviation based on state type
            new_value = ArrayWFrame(
                value.quantity + ArrayWUnits(component_deviation, value.quantity.units),
                value.frame,
            )

            # Keep same body (no body updates across iterations)
            new_state.append(
                (state_type, size, estimate_flag, component_type, body, new_value)
            )

        # Create new StateArray with updated state
        return StateArray(
            epoch=state_vector.epoch,
            origin=state_vector.origin,
            state=StateDefinition.from_components(new_state),
        )

    def _unwrap_residuals(
        self, postfit_residuals: list, dataset_names: list[str], epoch_attr: str = None
    ) -> dict:
        """
        Organizes postfit residuals into a dictionary categorized by dataset.

        Parameters
        ----------
        postfit_residuals : list
            List of residuals and associated metadata.
        dataset_names : list
            List of dataset names corresponding to different measurements.
        epoch_attr : str, optional
            When given, the matching spacecraft epoch (``t2``, TDB seconds; not
            the reception epoch ``t3``) of every residual entry is collected
            into a parallel ``{dataset: [t2, ...]}`` dict and stored on
            ``self`` under this attribute name (e.g.
            ``"prefit_epochs"``). The residual entries themselves are left as
            ``[residual, sigma]`` so existing consumers are unaffected.

        Returns
        -------
        dict
            Dictionary mapping dataset names to corresponding residuals and sigmas.
        """
        # Initialize dictionary with empty lists for each dataset
        unwrapped = {name: [] for name in dataset_names}
        epochs = {name: [] for name in dataset_names}

        # Loop through epochs
        for epoch_residuals in postfit_residuals:
            residuals, sigmas, _, _, sets, t2_all = epoch_residuals

            # ``t2_all`` is per-measurement, aligned with ``sets``/``sigmas``.
            t2_arr = np.atleast_1d(np.asarray(t2_all, dtype=float)).ravel()

            # Assign residuals to their corresponding dataset
            for i, (res, sigma, dataset) in enumerate(
                zip(residuals.flatten(), sigmas, sets)
            ):
                if dataset in unwrapped:
                    unwrapped[dataset].append([res, sigma])
                    epochs[dataset].append(
                        float(t2_arr[i]) if i < t2_arr.size else float(t2_arr[-1])
                    )

        if epoch_attr is not None:
            setattr(self, epoch_attr, epochs)

        return unwrapped

    def _cost_function(self, residuals: Optional[dict] = None) -> Tuple[float, int]:
        """
        Weighted least-squares cost of the measurement residuals.

        Evaluates the measurement part of the cost minimised by every filter of
        this framework (see the class docstring),

        .. math::

            J = \\sum_i \\left(\\frac{r_i}{\\sigma_i}\\right)^2 ,

        summed over every residual of the current pass.  The a-priori term
        :math:`\\Delta x_0^T P_0^{-1} \\Delta x_0` is deliberately excluded: it is
        the measurement fit that keeps changing (or stops changing) between
        iterations, and the prior term is not comparable across the legs of a
        mission sequence, where the state definition changes.

        Residuals with a non-positive or non-finite sigma are skipped, so that
        edited/unusable measurements do not contaminate the cost.

        Parameters
        ----------
        residuals : dict, optional
            ``{dataset: [[residual, sigma], ...]}`` mapping, as produced by
            :meth:`_unwrap_residuals`. Defaults to :attr:`postfit_residuals`.

        Returns
        -------
        cost : float
            Weighted sum of squares. ``nan`` when no usable residual is found
            (e.g. covariance analysis, or a custom filter that records none).
        n_residuals : int
            Number of residuals contributing to ``cost``.
        """
        if residuals is None:
            residuals = self.postfit_residuals

        if not isinstance(residuals, dict) or len(residuals) == 0:
            return float("nan"), 0

        cost = 0.0
        n_residuals = 0
        for entries in residuals.values():
            if len(entries) == 0:
                continue
            arr = np.atleast_2d(np.asarray(entries, dtype=float))
            res, sigma = arr[:, 0], arr[:, 1]
            valid = np.isfinite(res) & np.isfinite(sigma) & (sigma > 0.0)
            cost += float(np.sum((res[valid] / sigma[valid]) ** 2))
            n_residuals += int(np.count_nonzero(valid))

        if n_residuals == 0:
            return float("nan"), 0

        return cost, n_residuals

    def _map_covariance_definition_node(
        self, counter_events: int, old_covariance: np.ndarray, flag_forward: bool = True
    ) -> np.ndarray:
        """
        Adjust the covariance to a new leg's state definition via the reorder
        operator ``Q`` (``P' = Q P Q^T``). Newly augmented states receive their
        a-priori covariance (:meth:`_apriori_new_states`), uncorrelated with
        the states carried over (``P_yz = 0``).

        Parameters
        ----------
        counter_events : int
            Index of the current sequence event.
        old_covariance : numpy.ndarray
            Covariance in the previous state definition.
        flag_forward : bool, optional
            ``True`` maps previous -> new (augmentation); ``False`` reduces.
            Defaults to ``True``.

        Returns
        -------
        numpy.ndarray
            Covariance in the new state definition.
        """
        old_model, new_model = self._node_state_models(counter_events, flag_forward)
        Q, _new_n, new_blocks = Utils.build_reorder_operator(
            old_model.state_definition, new_model.state_definition
        )

        idx, sigmas, P_new = self._apriori_new_states(counter_events, new_model, new_blocks)
        covariance = Utils.reorder_covariance(Q, old_covariance)
        if P_new is None:
            covariance[idx, idx] = sigmas**2
        else:
            covariance[np.ix_(idx, idx)] = P_new
        return covariance

    def _apriori_new_states(self, counter_events: int, new_model, new_blocks: list):
        """
        The a priori sigmas and covariance of the states a leg adds at a node.

        Each block's sigma comes from ``extra_apriori_sigmas``, in the units
        the leg integrates it in (:meth:`_apriori_sigma_values`). A position
        or velocity sigma is taken in the frame of the initial covariance,
        as the initial covariance itself is, and its variances are rotated to
        the base frame the leg integrates in, at the node
        (:meth:`~scarabaeus.CovarianceMatrix.in_frame_of`): that couples the
        axes, so those states are no longer uncorrelated.

        Parameters
        ----------
        counter_events : int
            Index of the leg after the node.
        new_model : StateArray
            State model of the leg the states are added to.
        new_blocks : list of (str, int, int)
            ``(name, start, size)`` of each added block, as
            :meth:`~scarabaeus.Utils.build_reorder_operator` gives them.

        Returns
        -------
        idx : numpy.ndarray
            Offsets of the added states in ``new_model``'s state.
        sigmas : numpy.ndarray
            Their a priori sigmas, in the units the leg integrates them in.
        P : numpy.ndarray or None
            Their a priori covariance where a position or velocity had to be
            rotated; ``None`` when it is ``diag(sigmas**2)``.

        Raises
        ------
        CovarianceMatrix.CovarianceFrameError
            If the initial covariance's frame is neither ``'RTN'`` nor a
            SPICE frame, or is ``'RTN'`` for a body without both position and
            velocity values in ``new_model``.
        """
        block_units = self._state_block_units(new_model)
        idx, sigmas = [], []
        for name, start, size in new_blocks:
            sigmas.append(self._apriori_sigma_values(name, size, block_units.get(start)))
            idx.extend(range(start, start + size))
        idx = np.asarray(idx, dtype=int)
        sigmas = np.concatenate(sigmas) if sigmas else np.zeros(0)

        # Position and velocity of the leg's state, by offset
        components, offsets, cursor = [], [], 0
        for entry in new_model.state:
            size = int(entry[1])
            if entry[0] in ("position", "velocity"):
                components.append(entry)
                offsets.extend(range(cursor, cursor + size))
            cursor += size
        row = {offset: k for k, offset in enumerate(idx.tolist())}
        added = [a for a, offset in enumerate(offsets) if offset in row]
        if not added:
            return idx, sigmas, None

        # Their variances, zero for the states carried over: those rows of
        # the rotated block stay zero, the transformation not mixing a body's
        # velocity into its position
        m = len(offsets)
        variances = np.zeros((m, m))
        rows = [row[offsets[a]] for a in added]
        variances[added, added] = sigmas[rows] ** 2
        covariance = CovarianceMatrix(
            [[ArrayWUnits(variances[i, j], None) for j in range(m)] for i in range(m)],
            self.initial_covariance.epoch,
            frame=self.initial_covariance.frame,
        )
        node = float(np.asarray(self.legs_epochs[counter_events], dtype=float).ravel()[0])
        state = StateArray(
            epoch=EpochArray(node, sys="TDB"),
            origin=new_model.origin,
            state=StateDefinition.from_components(components),
        )
        rotated = covariance.in_frame_of(state)
        if rotated is covariance:
            return idx, sigmas, None
        P = np.diag(sigmas**2)
        P[np.ix_(rows, rows)] = rotated.to_array()[np.ix_(added, added)]
        return idx, sigmas, P

    def _apriori_sigma_values(self, name: str, size: int, target_units):
        """
        Return the a-priori sigma of a newly augmented state block, expressed in
        the units of the state element it initialises.

        The values supplied through ``extra_apriori_sigmas`` carry their own
        units, which need not match the ones the state element was declared
        with (e.g. a pointing bias declared in radians given a sigma in
        degrees). The covariance is built in the state's own units, so the
        supplied sigma is converted before it is squared onto the diagonal.

        A numbered parameter (``eta_srp2``, ``a_pfogm2``, ...) takes its own
        entry when there is one, otherwise the base name's (``eta_srp``).
        A single sigma applies to every scalar of the block.

        Parameters
        ----------
        name : str
            Name of the newly augmented state element.
        size : int
            Number of scalars in the block.
        target_units : Units or None
            Units of the state element. ``None`` when the element's units could
            not be resolved, in which case the supplied values are used as-is.

        Returns
        -------
        numpy.ndarray
            ``size`` sigma values in ``target_units``: a single sigma repeated,
            otherwise the first ``size`` entries.

        Raises
        ------
        MissingAprioriSigmaError
            If no ``extra_apriori_sigmas`` entry exists for ``name``.
        AprioriSigmaUnitsError
            If the supplied sigma cannot be converted to ``target_units``.
        AprioriSigmaSizeError
            If the entry has more than one but fewer than ``size`` sigmas.
        """
        sigmas = self.initial_covariance.extra_apriori_sigmas
        key = name
        if key not in sigmas:
            key = StateDefinition.numbered_base_name(name)
        if key not in sigmas:
            raise self.MissingAprioriSigmaError(
                f"No sigma provided for new state element '{name}'."
            )

        sigma = sigmas[key]
        if isinstance(target_units, Units):
            try:
                sigma = sigma.convert_to(target_units)
            except (ValueError, TypeError) as exc:
                raise self.AprioriSigmaUnitsError(
                    f"A-priori sigma for '{name}' is given in "
                    f"'{sigma.units}', which cannot be converted to the units "
                    f"the state element is defined in ('{target_units}')."
                ) from exc

        values = np.asarray(sigma.values, dtype=float).ravel()
        if values.size == 1:
            return np.full(size, values[0])
        if values.size < size:
            raise self.AprioriSigmaSizeError(
                f"State '{name}' has {size} entries but its a-priori sigma "
                f"('{key}') has {values.size}."
            )
        return values[:size]

    def _initial_covariance_in_state_frame_and_units(self):
        """
        The initial covariance in the frame and units the initial state is
        integrated in.

        The filters read P0 as numbers, next to deviations and STMs in the
        base frame and the units the propagator integrates the state in: km
        and km/s, the :attr:`~scarabaeus.StateDefinition.MODEL_UNITS` of the
        parameters the force models read, and the given units of the others.
        Each variance in other units of the same dimension is converted to
        them (:meth:`~scarabaeus.CovarianceMatrix.in_units`), a dimensionless
        one being taken as already in them. Then each body's position and
        velocity go from the covariance's frame to the base frame
        (:meth:`~scarabaeus.CovarianceMatrix.in_frame_of`).

        Returns
        -------
        CovarianceMatrix
            ``initial_covariance``, converted where it needs it.

        Raises
        ------
        CovarianceMatrix.CovarianceUnitsError
            If a variance cannot be converted to the square of the units of
            its state element.
        CovarianceMatrix.CovarianceFrameError
            If the covariance's frame is neither ``'RTN'`` nor a SPICE frame.
        """
        # A sequence's covariance covers its first leg
        initial_state = (
            self.legs_model[0] if self.flag_sequence
            else self.propagator.full_state_vector
        )
        covariance = self.initial_covariance.in_units([
            entry[5].quantity.units
            for entry in initial_state.state
            for _ in range(int(entry[1]))
        ])
        # After the units: a rotating frame's rate block takes km and km/s
        return covariance.in_frame_of(initial_state)

    @staticmethod
    def _state_block_units(state_model) -> dict:
        """
        Map each state block's scalar offset to the units of its values.

        The offsets match the ones produced by
        :meth:`~scarabaeus.Utils.build_reorder_operator`, so a block reported as
        newly augmented can be paired with the units it is defined in.
        ``state_definition`` drops the values (and with them the units), which
        is why the full ``state`` entries are walked here.

        Parameters
        ----------
        state_model : StateArray
            Leg state model to inspect.

        Returns
        -------
        dict
            ``{start_offset: Units or None}``; ``None`` for blocks whose units
            are not a single homogeneous ``Units`` object.
        """
        units_by_start = {}
        cursor = 0
        for entry in state_model.state:
            size = int(entry[1])
            quantity = getattr(entry[5], "quantity", None) if len(entry) > 5 else None
            units = getattr(quantity, "units", None)
            units_by_start[cursor] = units if isinstance(units, Units) else None
            cursor += size
        return units_by_start

    def _map_deviation_definition_node(
        self, counter_events: int, old_deviation: np.ndarray, flag_forward: bool = True
    ) -> np.ndarray:
        """
        Adjust the state deviation to a new leg's definition via ``X' = Q X``.
        Newly augmented states start at their a-priori mean, see
        :meth:`_apriori_deviation`.

        Parameters
        ----------
        counter_events : int
            Index of the current sequence event.
        old_deviation : numpy.ndarray
            Deviation in the previous state definition.
        flag_forward : bool, optional
            ``True`` maps previous -> new (augmentation); ``False`` reduces.
            Reducing while new states appear is unexpected and raises.

        Returns
        -------
        numpy.ndarray
            Deviation in the new state definition (1-D).
        """
        old_list, new_list = self._node_state_lists(counter_events, flag_forward)
        Q, _new_n, new_blocks = Utils.build_reorder_operator(old_list, new_list)
        if new_blocks and not flag_forward:
            raise ValueError(
                "Deviation mapping has exhibited unexpected behavior, with "
                "deviation elements missing during reduction."
            )
        deviation = Utils.reorder_vector(Q, old_deviation).ravel()
        if new_blocks:
            x_bar = self._apriori_deviation(counter_events).ravel()
            for _name, start, size in new_blocks:
                deviation[start : start + size] = x_bar[start : start + size]
        return deviation

    def _map_information_definition_node(
        self, counter_events: int, R: np.ndarray, z: np.ndarray
    ):
        """
        Carry a square-root information array across a sequence node.

        ``[R | z]`` describes the solution at the node epoch in the definition of
        leg ``counter_events - 1`` (``R`` need not be triangular). It is moved to
        the definition of leg ``counter_events`` without passing through the
        covariance, which after a long, dense arc is too ill-conditioned to be
        inverted back into information reliably:

        - states the new leg drops are marginalised: with their columns first, a
          QR factorisation isolates their rows, and the remaining rows hold the
          information on the kept states alone;
        - the kept columns move to their positions in the new definition;
        - newly augmented states contribute a-priori rows
          ``L^-1 dx = L^-1 x_bar``, with ``L L^T`` their a priori covariance
          (:meth:`_apriori_new_states`; ``diag(1/sigma)`` when it is
          diagonal), centred on :meth:`_apriori_deviation`;
        - a last QR factorisation restores the upper-triangular form.

        Parameters
        ----------
        counter_events : int
            Index of the sequence event (node) being crossed forward.
        R : numpy.ndarray
            ``(n_prev, n_prev)`` square-root information matrix at the node.
        z : numpy.ndarray
            Information vector (``n_prev`` elements).

        Returns
        -------
        R_new : numpy.ndarray
            ``(n_new, n_new)`` upper-triangular square-root information matrix.
        z_new : numpy.ndarray
            ``(n_new, 1)`` information vector.
        """
        old_model, new_model = self._node_state_models(counter_events, True)
        Q, new_n, new_blocks = Utils.build_reorder_operator(
            old_model.state_definition, new_model.state_definition
        )
        R = np.asarray(R, dtype=float)
        z = np.asarray(z, dtype=float).reshape(-1, 1)
        kept = np.flatnonzero(Q.any(axis=0))
        dropped = np.flatnonzero(~Q.any(axis=0))

        # Marginalise the dropped states
        if dropped.size:
            n_d = dropped.size
            _, T = np.linalg.qr(np.hstack((R[:, dropped], R[:, kept], z)))
            R_kept = T[n_d:, n_d:-1]
            z_kept = T[n_d:, -1:]
        else:
            R_kept, z_kept = R, z

        # Kept information in the new definition, then the a-priori rows
        R_rows = [np.zeros((R_kept.shape[0], new_n))]
        R_rows[0][:, Q[:, kept].argmax(axis=0)] = R_kept
        z_rows = [z_kept]
        if new_blocks:
            x_bar = self._apriori_deviation(counter_events).ravel()
            idx, sigmas, P_new = self._apriori_new_states(counter_events, new_model, new_blocks)
            # Square-root information of the prior: L^-1, with P = L L^T
            R_prior = (
                np.diag(1.0 / sigmas) if P_new is None
                else np.linalg.inv(np.linalg.cholesky(P_new))
            )
            prior = np.zeros((idx.size, new_n))
            prior[:, idx] = R_prior
            R_rows.append(prior)
            z_rows.append((R_prior @ x_bar[idx]).reshape(-1, 1))

        _, T = np.linalg.qr(np.hstack((np.vstack(R_rows), np.vstack(z_rows))))
        m = min(T.shape[0], new_n)
        R_new = np.zeros((new_n, new_n))
        z_new = np.zeros((new_n, 1))
        R_new[:m] = T[:m, :new_n]
        z_new[:m] = T[:m, new_n:]
        return R_new, z_new

    def _map_back_across_node(
        self,
        counter_events: int,
        smoothed_deviation,
        smoothed_covariance: np.ndarray,
        node_deviation,
        node_covariance: np.ndarray,
        node_information: Optional[np.ndarray] = None,
        hold_considered: bool = True,
    ):
        """
        Carry a solution backward across a sequence node.

        Batch filters use it on the solution of the last leg; for sequential
        filters :meth:`SolutionOD.map_state_deviation_to_epoch` uses it on the
        final estimate, with the forward solution stored at each node.

        The solution of the leg after the node is reduced to the previous leg's
        definition at the node epoch. States augmented at the node are simply
        discarded. States the previous leg *drops* at the node (e.g. the
        parameters of a burn arc followed by a coast) have no counterpart after
        it, so they are recovered by conditioning the previous leg's forward
        solution at the node on the smoothed values of the kept states
        (a Rauch-Tung-Striebel step without process noise).

        The conditioning is done in square-root information form. With the
        dropped columns first, a QR factorisation of the forward square-root
        information ``R`` at the node isolates the rows
        ``[R_dd  R_dk]`` that carry the dropped states, and

        .. math::

            G = -R_{dd}^{-1} R_{dk}, \\qquad
            \\delta x_d^s = \\delta x_d + G (\\delta x_k^s - \\delta x_k),

            P_{dk}^s = G P_{kk}^s, \\qquad
            P_{dd}^s = R_{dd}^{-1} R_{dd}^{-T} + G P_{kk}^s G^T.

        This is the covariance-form step
        :math:`G = P_{dk} P_{kk}^{-1}`,
        :math:`P_{dd}^s = P_{dd} + G (P_{kk}^s - P_{kk}) G^T` written without
        inverting :math:`P_{kk}` or differencing two nearly equal covariances,
        which after a dense arc loses positive definiteness and lets the
        recovered sigmas exceed their a priori. Here :math:`P^s` is
        :math:`[I; G] P_{kk}^s [I; G]^T` plus the conditional covariance of the
        dropped states, so it is positive semi-definite by construction.

        It is exact: the data after the node depend on the dropped states only
        through the kept ones. Considered states carry no deviation, so they
        stay at zero. Never updated, a dropped considered state also keeps its
        forward covariance (``hold_considered``); its cross terms
        :math:`G P_{kk}^s` hold as they are, being
        :math:`P_{kk}^s P_{kk}^{-1} P_{kc}` either way.

        Parameters
        ----------
        counter_events : int
            Index of the sequence event (node) being crossed backward.
        smoothed_deviation : numpy.ndarray or None
            Deviation at the node in the definition of leg ``counter_events``.
            ``None`` maps the covariance only.
        smoothed_covariance : numpy.ndarray or None
            Covariance at the node in the definition of leg ``counter_events``.
            ``None`` maps the deviation only.
        node_deviation : numpy.ndarray or None
            Forward deviation of leg ``counter_events - 1`` propagated to the
            node, in that leg's definition. Unused when ``smoothed_deviation``
            is ``None``.
        node_covariance : numpy.ndarray
            Forward covariance of leg ``counter_events - 1`` propagated to the
            node, in that leg's definition. Read when ``node_information`` is
            ``None``, to build the square-root information from it, and for the
            covariance of the dropped considered states.
        node_information : numpy.ndarray, optional
            Forward square-root information of leg ``counter_events - 1`` at the
            node, in that leg's definition (``R`` with ``R^T R = P^{-1}``; it
            need not be triangular). Supplied by the square-root information
            filters (SRIFB, SRIF), which carry it across the node anyway and so
            avoid re-factoring ``node_covariance``; on a leg with considered
            states it is the joint array of the estimated and considered
            states.
        hold_considered : bool, optional
            Give the dropped considered states their forward covariance.
            Defaults to ``True``. With ``False`` they keep the conditioned
            covariance :math:`P_{dd}^s` above, the one of the joint density
            whose split :math:`S = P_{xc} P_{cc}^{-1}`,
            :math:`P' = P_{xx} - S P_{xc}^T` gives the smoothed conditional
            covariance and sensitivity (:meth:`_smoother_node_back`): with the
            forward covariance in place the split mixes two densities.

        Returns
        -------
        deviation : numpy.ndarray or None
            Column deviation at the node in the definition of leg
            ``counter_events - 1``; ``None`` when ``smoothed_deviation`` is.
        covariance : numpy.ndarray or None
            Covariance at the node in the same definition; ``None`` when
            ``smoothed_covariance`` is.
        """
        prev_list, next_list = self._node_state_lists(counter_events, True)
        Q, _new_n, _new_blocks = Utils.build_reorder_operator(prev_list, next_list)
        kept = np.flatnonzero(Q.any(axis=0))
        dropped = np.flatnonzero(~Q.any(axis=0))

        covariance = None
        if smoothed_covariance is not None:
            covariance = Q.T @ np.asarray(smoothed_covariance, dtype=float) @ Q
        deviation = None
        if smoothed_deviation is not None:
            deviation = Utils.reorder_vector(Q.T, smoothed_deviation)

        if dropped.size == 0:
            return deviation, covariance

        # Rows of the forward information that carry the dropped states
        if node_information is None:
            R_f = self._sqrt_info_matrix(node_covariance)
        else:
            R_f = np.asarray(node_information, dtype=float)
        n_d = dropped.size
        _, T = np.linalg.qr(np.hstack((R_f[:, dropped], R_f[:, kept])))
        R_dd = T[:n_d, :n_d]
        G = -spln.solve_triangular(R_dd, T[:n_d, n_d:], lower=False)
        _idx_est, idx_con, _n = self._partition_indices(
            self._leg_state_definition(counter_events - 1)
        )

        if covariance is not None:
            S_dd = spln.solve_triangular(R_dd, np.eye(n_d), lower=False)
            P_kk_s = covariance[np.ix_(kept, kept)]
            covariance[np.ix_(dropped, kept)] = G @ P_kk_s
            covariance[np.ix_(kept, dropped)] = (G @ P_kk_s).T
            covariance[np.ix_(dropped, dropped)] = S_dd @ S_dd.T + G @ P_kk_s @ G.T
            # considered states are never updated: hold their forward covariance
            con = np.intersect1d(dropped, np.asarray(idx_con, dtype=int))
            if hold_considered and con.size:
                covariance[np.ix_(con, con)] = np.asarray(
                    node_covariance, dtype=float
                )[np.ix_(con, con)]
            covariance = 0.5 * (covariance + covariance.T)

        if deviation is not None:
            dx_f = np.asarray(node_deviation, dtype=float).reshape(-1, 1)
            deviation[dropped] = dx_f[dropped] + G @ (deviation[kept] - dx_f[kept])
            deviation[idx_con] = 0.0

        return deviation, covariance

    def _smoother_node_back(
        self,
        step: dict,
        deviation,
        covariance: np.ndarray,
        sensitivity: Optional[np.ndarray],
        node_information: Optional[np.ndarray] = None,
    ):
        """
        Carry a smoothed Schmidt solution backward across a sequence node.

        Used by the LKF backward smoother (the SRIF one stays in square-root
        information form, see :meth:`SRIF._smoother_information_node_back`).
        ``step`` is the smoother record of the node epoch, the first epoch of
        leg ``e = step["leg"]``, and the solution there is the smoothed one,
        after the leg's impulsive burn, in leg ``e``'s partition. With
        considered states its error is
        :math:`\\epsilon_x = \\epsilon' + S \\epsilon_c`, with :math:`\\epsilon'`
        independent of :math:`\\epsilon_c`, so the joint covariance is

        .. math::

            J = \\begin{bmatrix} P' + S P_{cc} S^T & S P_{cc} \\\\
                                 P_{cc} S^T & P_{cc} \\end{bmatrix}.

        The solution is taken back across the burn
        (:meth:`_map_node_to_leg_epoch`) and the node
        (:meth:`_map_back_across_node`, which recovers the states the new leg
        dropped from the forward solution at the node and discards those it
        augmented). The joint covariance is then split again in the previous
        leg's partition, :math:`S = J_{xc} J_{cc}^{-1}` and
        :math:`P' = J_{xx} - S J_{xc}^T`. For that split the dropped
        considered states keep their conditioned covariance
        (``hold_considered=False``): it is the joint density of the recovered
        solution, of which :math:`P'` and :math:`S` are the conditional.

        Parameters
        ----------
        step : dict
            Smoother record of the node epoch. Reads ``leg``, ``STM`` (the new
            leg's first STM, i.e. its burn) and, with considered states,
            ``Pcc``.
        deviation : numpy.ndarray or None
            Smoothed deviation of the estimated states of leg ``e``. ``None``
            (covariance analysis) maps the covariance only.
        covariance : numpy.ndarray
            Smoothed covariance of the estimated states of leg ``e``,
            conditional on the considered states when there are any.
        sensitivity : numpy.ndarray or None
            Smoothed sensitivity :math:`S` of the estimated states to the
            considered ones, ``None`` when leg ``e`` has none.
        node_information : numpy.ndarray, optional
            Forward square-root information at the node, forwarded to
            :meth:`_map_back_across_node`.

        Returns
        -------
        deviation : numpy.ndarray or None
            Column deviation of the estimated states of leg ``e - 1`` at the
            node; ``None`` when ``deviation`` is.
        covariance : numpy.ndarray
            Their covariance, conditional on the considered states of leg
            ``e - 1`` when there are any.
        sensitivity : numpy.ndarray or None
            Their sensitivity to those considered states, ``None`` when leg
            ``e - 1`` has none.
        """
        leg = step["leg"]
        idx_est, idx_con, n_full = self._partition_indices(
            self._leg_state_definition(leg)
        )
        if sensitivity is None:
            joint = np.asarray(covariance, dtype=float)
        else:
            Pcc = np.asarray(step["Pcc"], dtype=float)
            SPcc = sensitivity @ Pcc
            joint = np.zeros((n_full, n_full))
            joint[np.ix_(idx_est, idx_est)] = covariance + SPcc @ sensitivity.T
            joint[np.ix_(idx_est, idx_con)] = SPcc
            joint[np.ix_(idx_con, idx_est)] = SPcc.T
            joint[np.ix_(idx_con, idx_con)] = Pcc

        full = None
        node_deviation = None
        if deviation is not None:
            full = self._full_leg_deviation(leg, deviation)
            node_deviation = self._node_deviations[leg - 1]
        full, joint = self._map_node_to_leg_epoch(
            step["STM"], full, joint, label="smoothed covariance"
        )
        full, joint = self._map_back_across_node(
            leg,
            full,
            joint,
            node_deviation,
            self._node_covariances[leg - 1],
            node_information,
            hold_considered=False,
        )

        idx_est, idx_con, _n = self._partition_indices(
            self._leg_state_definition(leg - 1)
        )
        if full is not None:
            full = np.asarray(full, dtype=float).reshape(-1, 1)
        if idx_con.size == 0:
            return full, joint, None
        P_xc = joint[np.ix_(idx_est, idx_con)]
        S = np.linalg.solve(joint[np.ix_(idx_con, idx_con)], P_xc.T).T
        P = joint[np.ix_(idx_est, idx_est)] - S @ P_xc.T
        return (None if full is None else full[idx_est]), 0.5 * (P + P.T), S

    def _map_information_back_across_node(
        self,
        counter_events: int,
        R: np.ndarray,
        z: np.ndarray,
        node_deviation,
        node_information: np.ndarray,
    ):
        """
        Carry a smoothed square-root information array backward across a node.

        Square-root information counterpart of :meth:`_map_back_across_node`,
        used by the SRIF smoother so that the smoothed solution never passes
        through a covariance. ``[R | z]`` describes it at the node epoch in the
        definition of leg ``counter_events`` (``R`` need not be triangular);
        on a leg with considered states it is the joint array of the estimated
        and considered states (:meth:`SRIF._joint_information`), whose
        columns are those of the full definition:

        - states augmented at the node are marginalised: with their columns
          first, a QR factorisation isolates their rows, and the remaining
          rows hold the information on the kept states alone;
        - the kept columns move to their positions in the previous definition;
        - states the new leg dropped get the rows ``[R_dd  R_dk | z_d]`` of the
          forward information at the node, isolated by a QR factorisation with
          the dropped columns first. They are the conditional density of the
          dropped states given the kept ones, which the data after the node do
          not change, since these depend on the dropped states only through
          the kept ones;
        - a last QR factorisation restores the upper-triangular form.

        Parameters
        ----------
        counter_events : int
            Index of the sequence event (node) being crossed backward.
        R : numpy.ndarray
            ``(n_new, n_new)`` smoothed square-root information at the node.
        z : numpy.ndarray or None
            Smoothed information vector (``n_new`` elements). ``None``
            (covariance analysis) maps the information matrix only.
        node_deviation : numpy.ndarray or None
            Forward deviation of leg ``counter_events - 1`` propagated to the
            node, in that leg's definition. Unused when ``z`` is ``None``.
        node_information : numpy.ndarray
            Forward square-root information of leg ``counter_events - 1`` at
            the node, in that leg's definition (it need not be triangular),
            the joint one when that leg has considered states.

        Returns
        -------
        R_prev : numpy.ndarray
            ``(n_prev, n_prev)`` upper-triangular square-root information in
            the definition of leg ``counter_events - 1``.
        z_prev : numpy.ndarray or None
            ``(n_prev, 1)`` information vector; ``None`` when ``z`` is.
        """
        prev_list, next_list = self._node_state_lists(counter_events, True)
        Q, _new_n, _new_blocks = Utils.build_reorder_operator(prev_list, next_list)
        n_prev = Q.shape[1]
        R = np.asarray(R, dtype=float)
        # The information vector rides as a last column, absent in a
        # covariance analysis
        z_col = [] if z is None else [np.asarray(z, dtype=float).reshape(-1, 1)]
        kept = np.flatnonzero(Q.any(axis=0))
        dropped = np.flatnonzero(~Q.any(axis=0))
        kept_next = np.flatnonzero(Q.any(axis=1))
        augmented = np.flatnonzero(~Q.any(axis=1))

        # Marginalise the augmented states
        if augmented.size:
            n_a, n_k = augmented.size, kept_next.size
            _, T = np.linalg.qr(np.hstack([R[:, augmented], R[:, kept_next]] + z_col))
            R_kept = T[n_a:, n_a : n_a + n_k]
            z_kept = [T[n_a:, n_a + n_k :]] if z_col else []
        else:
            R_kept, z_kept = R[:, kept_next], z_col

        # Kept information in the previous definition
        rows = [np.hstack([R_kept @ Q[kept_next, :]] + z_kept)]

        # Forward conditional information of the dropped states
        if dropped.size:
            n_d = dropped.size
            R_f = np.asarray(node_information, dtype=float)
            z_f = []
            if z_col:
                z_f = [R_f @ np.asarray(node_deviation, dtype=float).reshape(-1, 1)]
            _, T = np.linalg.qr(np.hstack([R_f[:, dropped], R_f[:, kept]] + z_f))
            rows_d = np.zeros((n_d, n_prev + len(z_f)))
            rows_d[:, dropped] = T[:n_d, :n_d]
            rows_d[:, kept] = T[:n_d, n_d:n_prev]
            rows_d[:, n_prev:] = T[:n_d, n_prev:]
            rows.append(rows_d)

        _, T = np.linalg.qr(np.vstack(rows))
        return T[:n_prev, :n_prev], (T[:n_prev, n_prev:] if z_col else None)

    def _store_smoothed_history(self, steps: list, smoothed: list, printOutput: bool):
        """
        Store a sequential smoother's output in the forward filter's layout.

        Fills ``smoothed_state_deviation``, ``smoothed_covariance``,
        ``smoothed_covariance_consider`` and ``postfit_residuals_smooth``, one
        row per timeline step as the forward histories have. On a leg with
        considered states the deviation is full-sized with zeros at the
        considered states, the covariance is ``[[P', 0], [0, Pcc]]``
        (:meth:`_no_consider_covariance`) and the consider covariance
        ``[[P' + S Pcc S^T, S Pcc], [Pcc S^T, Pcc]]``, as in
        ``covariance_history`` and ``covariance_consider_history``. A smoothed
        postfit residual is formed at every step with a measurement update.
        A covariance analysis has no deviation: ``smoothed_state_deviation``
        is left empty and no residual is formed.

        Parameters
        ----------
        steps : list of dict
            Smoother records of the forward pass. Reads ``time``, ``leg``,
            ``update``, ``Pcc`` and ``dx_hat``.
        smoothed : list of tuple
            ``(deviation, covariance, sensitivity)`` per step, in the step's
            leg partition; ``deviation`` is ``None`` in a covariance analysis
            and ``sensitivity`` without considered states.
        printOutput : bool
            Print the prefit, filter postfit and smoothed postfit residual
            norms (not in a covariance analysis) and the trace of the smoothed
            covariance at every update.
        """
        deviations, covariances, covariances_consider, postfits = [], [], [], []
        fills = []
        span = steps[-1]["time"] - steps[0]["time"]
        for k, (step, (x, P, S)) in enumerate(zip(steps, smoothed)):
            idx_est, idx_con, n_full = self._partition_indices(
                self._leg_state_definition(step["leg"])
            )
            if step.get("live") is not None:
                # Stochastic batches: the states the filter carried at this
                # epoch, the others at their smoothed value before their
                # window (not entered yet) or after it (left), or their
                # forward shadow when the smoother did not reach them
                shadow_dx, shadow_var = self._smoothed_shadow(k, step, idx_est)
                dev, cov, joint, _, fill = self._history_entry(
                    step["leg"],
                    x,
                    P,
                    S,
                    step["Pcc"] if S is not None else None,
                    live=step["live"],
                    shadow_dx=shadow_dx,
                    shadow_var=shadow_var,
                )
                if not self.covariance_analysis:
                    deviations.append(dev)
                covariances.append(cov)
                covariances_consider.append(joint)
                fills.append(fill)
                trace = np.trace(cov if joint is None else joint)
                # The residuals below with the full deviation (zero at the
                # considered states), as the forward pass stores it
                x, S = dev, None
                dx_forward = (
                    None if self.covariance_analysis else self.state_deviation_history[k]
                )
            elif S is None:
                if not self.covariance_analysis:
                    deviations.append(x)
                covariances.append(P)
                covariances_consider.append(None)
                trace = np.trace(P)
            else:
                Pcc = step["Pcc"]
                SPcc = S @ Pcc
                if not self.covariance_analysis:
                    dev = np.zeros((n_full, 1))
                    dev[idx_est] = x
                    deviations.append(dev)
                # no-consider: P' and Pcc, uncorrelated; consider: the joint
                # covariance with Pc and Pxc
                covariances.append(
                    self._no_consider_covariance(idx_est, idx_con, P, Pcc, n_full)
                )
                full = np.zeros((n_full, n_full))
                full[np.ix_(idx_est, idx_est)] = P + SPcc @ S.T
                full[np.ix_(idx_est, idx_con)] = SPcc
                full[np.ix_(idx_con, idx_est)] = SPcc.T
                full[np.ix_(idx_con, idx_con)] = Pcc
                covariances_consider.append(full)
                trace = np.trace(covariances_consider[-1])

            if not step["update"]:
                continue
            epoch = step["time"]
            prog = (epoch - steps[0]["time"]) / span * 100 if span > 0 else 100.0
            if self.covariance_analysis:
                if printOutput:
                    self._print_epoch(epoch, prog, {"tr(P_s)": trace})
                continue
            block = self._epoch_measurement_block(epoch)
            partials = block["partials"][:, :n_full]
            Hx = partials if S is None else partials[:, idx_est]
            residuals = block["residuals"]
            postfit = residuals - Hx @ x
            postfits.append(
                [
                    postfit,
                    block["sigma"],
                    block["instruments"],
                    block["measurement_types"],
                    block["dataset_names"],
                    block["t2"],
                ]
            )
            if printOutput:
                postfilt = residuals - Hx @ (
                    dx_forward if step.get("live") is not None else step["dx_hat"]
                )
                self._print_epoch(epoch, prog, {
                    "‖prefit‖": np.linalg.norm(residuals),
                    "‖postfit‖": np.linalg.norm(postfilt),
                    "‖postfit_s‖": np.linalg.norm(postfit),
                    "tr(P_s)": trace,
                })

        self.smoothed_state_deviation = deviations
        self.smoothed_covariance = covariances
        self.smoothed_covariance_consider = covariances_consider
        self.smoothed_covariance_fill = fills if fills else None
        if not self.covariance_analysis:
            self.postfit_residuals_smooth = self._unwrap_residuals(
                postfits,
                self.measurement_data.dataset_names,
                epoch_attr="postfit_epochs_smooth",
            )

    def _considered_identities(self, leg: int) -> frozenset:
        """Identities of the considered states of leg ``leg``."""
        ident = self._state_identities(leg)
        _, idx_con, _ = self._partition_indices(self._leg_state_definition(leg))
        return frozenset(ident[i] for i in idx_con)

    def _stochastic_smoothed_value(self, i: int, x, P, S, Pcc, leg: int) -> tuple:
        """
        Smoothed deviation and variances of state ``i`` of a smoother's
        solution ``(x, P, S)`` on leg ``leg``: the variance conditional on the
        leg's considered states and the total one, with their identities, so
        that an epoch of another partition reads the right one.
        """
        var = float(P[i, i])
        # Total = conditional + S Pcc S^T
        total = var if S is None else var + float(S[i] @ np.asarray(Pcc, dtype=float) @ S[i])
        # Deviation, conditional var, total var, considered set it holds for
        return (
            None if x is None else float(x[i, 0]),
            var,
            total,
            self._considered_identities(0 if leg is None else leg),
        )

    def _smoothed_shadow(self, k: int, step: dict, idx_est):
        """
        Smoothed deviation and variance, over the estimated states of the
        leg of step ``k``, of the stochastic batches the filter did not carry
        there: the smoothed value before a batch's window when it had not
        entered yet, after it when it had left. The smoother leaves the
        forward shadow where it has neither (a batch that never entered).
        """
        st = self._stochastic
        # Start from the forward shadow stored at this epoch
        fill = self.covariance_fill[k]
        shadow_var = np.asarray(fill, dtype=float)[idx_est].copy()
        shadow_dx = np.zeros(idx_est.size)
        if not self.covariance_analysis:
            shadow_dx = np.asarray(self.state_deviation_history[k], dtype=float).ravel()[idx_est].copy()
        ident = self._state_identities(step["leg"])
        considered = self._considered_identities(step["leg"])
        carried = np.zeros(idx_est.size, dtype=bool)
        carried[step["live"]] = True
        # Overwrite the states not carried with their smoothed value
        for i in np.flatnonzero(~carried):
            key = ident[idx_est[i]]
            left = st["drop_k"].get(key)
            if left is not None and left <= k and key in st["smooth_end"]:
                # Already left: smoothed value at its window's end
                value = st["smooth_end"][key]
            elif key in st["smooth_start"] and st["enter_k"].get(key, np.inf) > k:
                # Not entered yet: smoothed value before its window
                value = st["smooth_start"][key]
            else:
                # Never entered: keep the forward shadow (a priori)
                continue
            if value[0] is not None:
                shadow_dx[i] = value[0]
            # Conditional on the considered states of this epoch's leg when
            # they are the ones it was smoothed with, total otherwise
            shadow_var[i] = value[1] if value[3] == considered else value[2]
        return shadow_dx, shadow_var

    def _map_node_to_leg_epoch(
        self, STM: np.ndarray, deviation, covariance, label: str = "covariance"
    ):
        """
        Carry a node solution back to its leg's reference epoch.

        Applies :math:`\\Phi^{-1}` to the deviation and
        :math:`\\Phi^{-1} P \\Phi^{-T}` to the covariance through linear solves
        rather than an explicit inverse, symmetrises the result and warns with
        :class:`CovarianceNotPSDWarning` if it is not positive semi-definite.

        Parameters
        ----------
        STM : numpy.ndarray
            ``(n, n)`` STM of the leg from its reference epoch to the node.
        deviation : numpy.ndarray or None
            Deviation at the node; ``None`` maps the covariance only.
        covariance : numpy.ndarray or None
            Covariance at the node; ``None`` maps the deviation only.
        label : str, optional
            Name of the covariance used in the warning. Defaults to
            ``"covariance"``.

        Returns
        -------
        deviation, covariance : numpy.ndarray or None
            The deviation and covariance at the leg's reference epoch.
        """
        STM = np.asarray(STM, dtype=float)
        try:
            if deviation is not None:
                deviation = np.linalg.solve(STM, deviation)
            if covariance is not None:
                covariance = np.linalg.solve(STM, np.linalg.solve(STM, covariance).T)
        except np.linalg.LinAlgError:
            STM_inv = self._safe_inv(STM)
            if deviation is not None:
                deviation = STM_inv @ deviation
            if covariance is not None:
                covariance = STM_inv @ covariance @ STM_inv.T

        if covariance is not None:
            covariance = 0.5 * (covariance + covariance.T)
            self._check_covariance_psd(covariance, label)
        return deviation, covariance

    def _split_consider_covariance(self, idx_leg: int, covariance: np.ndarray):
        """
        Split a leg's joint error covariance into the pair the filters store.

        On a leg with considered states, ``covariance_history`` holds the
        "no-consider" covariance, whose estimated block is conditional on the
        considered states, and ``covariance_consider_history`` the joint one.
        A solution mapped back from a later leg arrives joint; the conditional
        block is

        .. math::

            P_{xx} = P_c - P_{xc} P_{cc}^{-1} P_{xc}^T,

        which on the leg it was computed in is the filter's own :math:`P_{xx}`,
        since there :math:`P_{xc} = S_{xc} P_{cc}`.

        The no-consider covariance is :math:`[[P_{xx}, 0], [0, P_{cc}]]`
        (:meth:`_no_consider_covariance`). Pairing :math:`P_{xx}` with the
        joint :math:`P_{xc}` instead is not a covariance: it is not positive
        definite as soon as :math:`P_{xc} P_{cc}^{-1} P_{xc}^T` is not smaller
        than :math:`P_{xx}`, e.g. with a large considered sigma.

        Parameters
        ----------
        idx_leg : int
            Leg whose definition ``covariance`` is in.
        covariance : numpy.ndarray
            Joint error covariance in that definition.

        Returns
        -------
        covariance, covariance_consider : numpy.ndarray, numpy.ndarray or None
            The conditional and the joint covariance, or ``covariance`` and
            ``None`` when the leg has no considered states.
        """
        idx_est, idx_con, _n = self._partition_indices(
            self._leg_state_definition(idx_leg)
        )
        if idx_con.size == 0:
            return covariance, None
        P_xc = covariance[np.ix_(idx_est, idx_con)]
        P_xx = covariance[np.ix_(idx_est, idx_est)] - P_xc @ np.linalg.solve(
            covariance[np.ix_(idx_con, idx_con)], P_xc.T
        )
        conditional = self._no_consider_covariance(
            idx_est, idx_con, P_xx, covariance[np.ix_(idx_con, idx_con)],
            covariance.shape[0],
        )
        return conditional, covariance

    @staticmethod
    def _no_consider_covariance(idx_est, idx_con, Pxx, Pcc, n_full=None):
        """
        The "no-consider" joint covariance ``[[Pxx, 0], [0, Pcc]]``.

        Stored in ``covariance_history`` on legs with considered states. The
        error of the estimated states is :math:`n + S_{xc}\\,\\delta c`: the
        part :math:`n` due to the measurement noise, of covariance
        :math:`P_{xx}` (the covariance with the considered states known), and
        the part due to the error :math:`\\delta c` of the considered states,
        of covariance :math:`P_{cc}`. The two are independent, and this is
        the covariance of :math:`(n, \\delta c)`. The joint covariance of the
        errors, with :math:`P_{xc} = S_{xc} P_{cc}`, is
        ``covariance_consider_history``.

        The full STM couples the estimated and considered states: mapped with
        it, this matrix gains :math:`\\Psi P_{cc} \\Psi^T` in its estimated
        block. Splitting the mapped matrix (:meth:`_split_consider_covariance`)
        removes that term. It is the joint covariance for :math:`S_{xc} = 0`,
        and the conditional block of a mapped joint covariance does not depend
        on :math:`S_{xc}` within a leg: :math:`n` maps with the estimated
        block of the STM alone, as in the filters' time update.

        Parameters
        ----------
        idx_est, idx_con : numpy.ndarray
            Indices of the estimated and considered states in the full vector.
        Pxx : numpy.ndarray
            Conditional covariance of the estimated states.
        Pcc : numpy.ndarray
            Covariance of the considered states.
        n_full : int, optional
            Size of the full vector; defaults to ``len(idx_est) + len(idx_con)``.

        Returns
        -------
        numpy.ndarray
            ``(n_full, n_full)`` block-diagonal covariance.
        """
        idx_est = np.asarray(idx_est, dtype=int)
        idx_con = np.asarray(idx_con, dtype=int)
        if n_full is None:
            n_full = idx_est.size + idx_con.size
        Pxx = np.asarray(Pxx, dtype=float)
        full = np.zeros((n_full, n_full))
        full[np.ix_(idx_est, idx_est)] = 0.5 * (Pxx + Pxx.T)
        full[np.ix_(idx_con, idx_con)] = np.asarray(Pcc, dtype=float)
        return full

    @staticmethod
    def _joint_covariance(idx_est, idx_con, Pc, Pxc, Pcc, n_full=None):
        """
        The joint covariance ``[[Pc, Pxc], [Pxc^T, Pcc]]`` of the estimated and
        considered states, laid out in the order of the full state definition.

        The filters work on the estimated and the considered partitions; the
        two may interleave in the state (:class:`~scarabaeus.StateDefinition`
        lets them come in any order), so the blocks are placed by index, as
        :meth:`_no_consider_covariance` places its own. Stored in
        ``covariance_consider_history``.

        Parameters
        ----------
        idx_est, idx_con : numpy.ndarray
            Indices of the estimated and considered states in the full vector.
        Pc : numpy.ndarray
            Consider covariance of the estimated states.
        Pxc : numpy.ndarray
            Their covariance with the considered states.
        Pcc : numpy.ndarray
            Covariance of the considered states.
        n_full : int, optional
            Size of the full vector; defaults to ``len(idx_est) + len(idx_con)``.

        Returns
        -------
        numpy.ndarray
            ``(n_full, n_full)`` joint covariance.
        """
        idx_est = np.asarray(idx_est, dtype=int)
        idx_con = np.asarray(idx_con, dtype=int)
        if n_full is None:
            n_full = idx_est.size + idx_con.size
        Pxc = np.asarray(Pxc, dtype=float)
        full = np.zeros((n_full, n_full))
        full[np.ix_(idx_est, idx_est)] = np.asarray(Pc, dtype=float)
        full[np.ix_(idx_est, idx_con)] = Pxc
        full[np.ix_(idx_con, idx_est)] = Pxc.T
        full[np.ix_(idx_con, idx_con)] = np.asarray(Pcc, dtype=float)
        return full

    def _sqrt_info_partition(self, P, idx_est, idx_con):
        """
        The rows of the estimated states, ``Rxx`` and ``Rxc``, of the
        square-root information of a full covariance.

        The upper-triangular factor :math:`R`, :math:`R^T R = P^{-1}`, is
        taken with the estimated states first, :math:`[[R_{xx}, R_{xc}], [0,
        R_{cc}]]`: its first rows are then the information on the estimated
        states conditional on the considered ones, which the Schmidt filters
        carry. Factoring ``P`` in the state order and picking the blocks by
        index would give that only when the estimated states come first.

        Parameters
        ----------
        P : numpy.ndarray
            Full covariance, in the order of the state definition.
        idx_est, idx_con : numpy.ndarray
            Indices of the estimated and considered states in it.

        Returns
        -------
        Rxx, Rxc : numpy.ndarray
            ``(n_est, n_est)`` upper triangular and ``(n_est, n_con)``.
        """
        idx_est = np.asarray(idx_est, dtype=int)
        order = np.concatenate((idx_est, np.asarray(idx_con, dtype=int)))
        R = self._sqrt_info_matrix(np.asarray(P, dtype=float)[np.ix_(order, order)])
        nx = idx_est.size
        return R[:nx, :nx], R[:nx, nx:]

    def _check_covariance_psd(self, P: np.ndarray, label: str, tol: float = 1e-9):
        """
        Warn if ``P`` is not positive semi-definite beyond round-off.

        The test runs on the correlation matrix, so the units spread across the
        state do not set the threshold.

        Parameters
        ----------
        P : numpy.ndarray
            Symmetric covariance matrix.
        label : str
            Name of the covariance used in the warning.
        tol : float, optional
            Most negative correlation-matrix eigenvalue accepted, as a
            magnitude. Default is ``1e-9``.

        Warns
        -----
        CovarianceNotPSDWarning
            If the smallest correlation-matrix eigenvalue is below ``-tol`` or
            a variance is negative.
        """
        d = np.sqrt(np.abs(np.diag(P)))
        d[d == 0.0] = 1.0
        min_eig = np.linalg.eigh(P / np.outer(d, d))[0].min()
        negative = np.flatnonzero(np.diag(P) < 0.0)
        if min_eig < -tol or negative.size:
            warnings.warn(
                f"{label} is not positive semi-definite (smallest correlation "
                f"eigenvalue {min_eig:.3e}, negative variances at {negative.tolist()}).",
                self.CovarianceNotPSDWarning,
            )

    def _map_stm_definition_node(
        self, counter_events: int, old_STM: np.ndarray, flag_forward: bool = True
    ) -> np.ndarray:
        """
        Adjust the STM to a new leg's definition via ``Phi' = Q Phi Q^T``.

        STM mapping does not support newly augmented states (they have no source
        partials); encountering one raises.

        Parameters
        ----------
        counter_events : int
            Index of the current sequence event.
        old_STM : numpy.ndarray
            STM in the previous state definition.
        flag_forward : bool, optional
            ``True`` maps previous -> new; ``False`` reduces. Defaults to ``True``.

        Returns
        -------
        numpy.ndarray
            STM in the new state definition.
        """
        old_list, new_list = self._node_state_lists(counter_events, flag_forward)
        Q, _new_n, new_blocks = Utils.build_reorder_operator(old_list, new_list)
        if new_blocks:
            raise ValueError(
                "STM mapping is not supported for new state elements. "
                "Missing STM elements."
            )
        return Utils.reorder_stm(Q, old_STM, new_blocks)

    def _node_state_lists(self, counter_events: int, flag_forward: bool):
        """
        Return the ``(old_list, new_list)`` state definitions for a node mapping.

        Parameters
        ----------
        counter_events : int
            Index of the current sequence event (node).
        flag_forward : bool
            If ``True`` the new leg is ``counter_events`` and the old leg is the
            previous one (augmentation); the roles reverse when reducing.

        Returns
        -------
        old_list, new_list : list
            The previous and target leg state definitions.
        """
        old_model, new_model = self._node_state_models(counter_events, flag_forward)
        return old_model.state_definition, new_model.state_definition

    def _node_state_models(self, counter_events: int, flag_forward: bool):
        """
        Return the ``(old_model, new_model)`` leg state models for a node mapping.

        Same selection as :meth:`_node_state_lists`, but keeping the
        :class:`~scarabaeus.StateArray` objects so callers can also read the
        units of each state element, which ``state_definition`` drops.

        Parameters
        ----------
        counter_events : int
            Index of the current sequence event (node).
        flag_forward : bool
            If ``True`` the new model is ``counter_events`` and the old one is
            the previous leg (augmentation); the roles reverse when reducing.

        Returns
        -------
        old_model, new_model : StateArray
            The previous and target leg state models.
        """
        if flag_forward:
            return (
                self.legs_model[counter_events - 1],
                self.legs_model[counter_events],
            )
        return (
            self.legs_model[counter_events],
            self.legs_model[counter_events - 1],
        )

    def _check_burn_u_vec_estimation(
        self, propagator: Propagator | MissionSequence | ScenarioSetup
    ) -> None:
        """
        Refuse a burn leg whose ``u_vec`` state does not point the burn.

        A finite burn whose leg carries ``dRA`` / ``dDEC`` for the spacecraft is
        pointed along the maneuver's ra/dec plus those biases, and its ``u_vec``
        state is not used for the pointing (see
        :meth:`~scarabaeus.FiniteBurn._pointing_u_vec`). The partials with
        respect to ``u_vec`` are then the sensitivity to the maneuver's
        direction, which the guidance needs, so they are not zero even though
        the trajectory does not depend on the state. Every state component is
        estimated or considered, so a filter would fit that state against
        partials that do not belong to it.

        Dormant components (static parameters carried through a segment that
        does not declare them, see
        :meth:`~scarabaeus.MissionSequence.carry_static_parameters`) are hidden
        from the force models, so a ``dRA`` / ``dDEC`` carried dormant through
        a burn leg does not count.

        Parameters
        ----------
        propagator : Propagator, MissionSequence or ScenarioSetup
            The dynamical model the filter was given, before propagation.

        Raises
        ------
        UnusedBurnDirectionError
            If a finite burn leg (or a single-arc propagator) carries a
            ``u_vec`` or ``u_vec<N>`` state and a ``dRA*`` or ``dDEC*`` state for
            the same spacecraft.
        """
        sequence = (
            propagator.mission_sequence
            if isinstance(propagator, ScenarioSetup)
            else propagator
        )
        if isinstance(sequence, MissionSequence):
            dormant = sequence.carry_static_parameters()
            legs = [
                (name, model.state, dormant[i])
                for i, (name, seg_type, model) in enumerate(
                    zip(sequence.names, sequence.types, sequence.models)
                )
                if seg_type == "Finite Burn" and isinstance(model, StateArray)
            ]
        else:
            legs = [("propagated arc", propagator.full_state_vector.state, frozenset())]

        def base_name(name):
            return str(name).rstrip("0123456789")

        for leg_name, state, dormant_keys in legs:
            biases = {}
            for name, _size, _est, _dyn, body, _value in state:
                sid = getattr(body, "spice_id", None)
                if base_name(name) in ("dRA", "dDEC") and (name, sid) not in dormant_keys:
                    biases.setdefault(sid, []).append(name)
            for name, _size, est, _dyn, body, _value in state:
                sid = getattr(body, "spice_id", None)
                if base_name(name) != "u_vec" or sid not in biases:
                    continue
                raise self.UnusedBurnDirectionError(
                    f"The {leg_name!r} finite burn carries the {est} state {name!r} "
                    f"and {biases[sid]} for body {getattr(body, 'name', sid)}. The "
                    f"burn is pointed along the maneuver's ra/dec plus "
                    f"{'/'.join(biases[sid])}, so {name!r} does not move it, but its "
                    f"partials (the sensitivity to the maneuver's direction) are "
                    f"not zero. Drop {name!r} from the leg's state to estimate the "
                    f"pointing through {'/'.join(biases[sid])}, or drop those to "
                    f"estimate {name!r} (with a finite a-priori sigma)."
                )

    def _validate_sequence_batch(self):
        """
        Reports state elements dropped between consecutive sequence legs.

        Dropping is supported by the batch filters (the element is marginalised
        at the node and recovered when mapping back), so each leg that drops
        elements issues one :class:`SequenceStateDroppedWarning` naming them.

        Returns
        -------
        None

        Warns
        -----
        SequenceStateDroppedWarning
            Once per leg that drops elements of the previous leg.
        """
        # Initialize list of state vectors
        list_state_vectors = [
            obj.state for obj in self.legs_model if isinstance(obj, StateArray)
        ]

        # Take consecutive pairs of state_vectors
        for i in range(1, len(list_state_vectors)):
            prev_ids = [prev_tuple[0] for prev_tuple in list_state_vectors[i - 1]]
            curr_ids = [curr_tuple[0] for curr_tuple in list_state_vectors[i]]

            dropped = [prev_id for prev_id in prev_ids if prev_id not in curr_ids]
            if dropped:
                warnings.warn(
                    f"State vector leg {i} does not contain element(s) {dropped} "
                    f"of leg {i - 1}; they are recovered when mapping back.",
                    self.SequenceStateDroppedWarning,
                    stacklevel=2,
                )

    def observability_test(self, print_obs=False, threshold=None, meas_corr=None):
        """
        Compute the observability and information matrices for the current filter setup.

        The **observability matrix** :math:`\\mathcal{O}` is formed by stacking the
        measurement sensitivity matrices mapped back to the reference epoch :math:`t_0`
        via the State Transition Matrix (STM):

        .. math::

            \\mathcal{O} = \\begin{bmatrix}
                H_1\\,\\Phi_{1,0} \\\\
                H_2\\,\\Phi_{2,0} \\\\
                \\vdots \\\\
                H_k\\,\\Phi_{k,0}
            \\end{bmatrix}

        where :math:`H_k` is the measurement Jacobian at epoch :math:`t_k` and
        :math:`\\Phi_{k,0}` is the STM from :math:`t_0` to :math:`t_k`.  The system
        is **observable** if and only if :math:`\\mathcal{O}` has full column rank
        :math:`n` (the state dimension).

        The **information matrix** (Fisher information / weighted normal matrix)
        :math:`\\Lambda` accumulates the measurement information across all epochs:

        .. math::

            \\Lambda = \\sum_{k} H_{k0}^T\\, R_k^{-1}\\, H_{k0}

        where :math:`H_{k0} = H_k\\,\\Phi_{k,0}` and :math:`R_k` is the measurement
        noise covariance at epoch :math:`k`.  The system is observable if and only if
        :math:`\\Lambda` is positive definite. Rank and definiteness are
        assessed on :math:`S \\Lambda S`, :math:`S = \\operatorname{diag}(\\Lambda)^{-1/2}`,
        which has the same rank and inertia as :math:`\\Lambda` and no units
        (see :meth:`_information_properties`).

        Parameters
        ----------
        print_obs : bool, optional
            If True, prints one line with the state dimension, the rank of
            :math:`\\Lambda` (that of :math:`\\mathcal{O}`), whether
            :math:`\\Lambda` is strictly positive definite, and the smallest
            eigenvalue of :math:`S \\Lambda S`, whatever the library default
            (:class:`~scarabaeus.Verbosity`).
        threshold : float, optional
            A bound on the smallest eigenvalue of :math:`S \\Lambda S`, which
            is unit-free and lies in :math:`[0, 1]`: near zero, the
            measurements barely tell some combination of the states apart. The
            line printed says whether the eigenvalue is above it. Defaults to
            ``None``, no bound. Positive definiteness itself is exact: full
            numerical rank, with no eigenvalue negative.
        meas_corr : list, optional
            Off-diagonal correlation coefficients for the per-epoch measurement
            noise covariance :math:`R_k`.  Must be a flat list of
            :math:`n_m (n_m - 1) / 2` values covering the upper triangular part
            of the correlation matrix in row-major order, where :math:`n_m` is
            the number of simultaneous measurements at each epoch.  When ``None``,
            :math:`R_k` is diagonal (measurements assumed uncorrelated).

        Returns
        -------
        info_matrix, obs_matrix : tuple[numpy.ndarray, numpy.ndarray]
            A tuple with the following values corresponding to
            their respective indices:

            * ``[0]`` = info_matrix : numpy.ndarray of shape ``(n, n)``
                The information matrix :math:`\\Lambda`.
            * ``[1]`` = obs_matrix : numpy.ndarray of shape ``(m, n)``
                The observability matrix :math:`\\mathcal{O}`, where ``m`` is the
                total number of measurements across all epochs.
        """
        # Check is not sequence
        if self.flag_sequence is True:
            raise ValueError(
                "The observability test is not available for the sequence mode."
            )

        # Initialize
        spacecraft_times = self.measurement_data.get_spacecraft_times()

        # Construct H observability matrix
        for k in range(len(spacecraft_times)):
            #### Extract Measurement Data for Epoch t2 ####
            block = self.measurement_data.get_combined_for_t2(
                spacecraft_times[k]
            )  # returns dict keyed by t2_val
            block = block[spacecraft_times[k]]
            sigmas = block["sigma"]
            partials = block["partials"][:, : self.n]

            # STM from t0 to tk
            STM_k0 = self.trajectory.get_STM(epoch=spacecraft_times[k], idx=k)

            # Measurement covariance
            measurement_covariance = np.array(
                CovarianceMatrix(
                    sigmas,
                    spacecraft_times[k],
                    from_list=True,
                    corr_factors=meas_corr,
                ).matrix
            )

            # Compute H and Lambda matrices
            # NOTE: each row i-th is Htilde_i * STM(t_0, t_i)
            H_k0 = partials @ STM_k0
            if k == 0:
                observability_matrix = H_k0
                information_matrix = (
                    H_k0.T @ self._safe_inv(measurement_covariance) @ H_k0
                )
            else:
                observability_matrix = np.vstack((observability_matrix, H_k0))
                information_matrix += (
                    H_k0.T @ self._safe_inv(measurement_covariance) @ H_k0
                )

        # Print observability properties
        if print_obs is True:
            rank, min_eigenvalue, definite = self._information_properties(
                information_matrix
            )
            bound = (
                "" if threshold is None
                else f", {'above' if min_eigenvalue > threshold else 'not above'} "
                     f"the threshold {threshold:g}"
            )
            print(
                f"{type(self).__name__}: observability, {self.n} states, rank "
                f"{rank} ({'full' if rank >= self.n else 'deficient'}), information "
                f"matrix {'' if definite else 'not '}strictly positive definite, "
                f"smallest scaled eigenvalue {min_eigenvalue:.1e}{bound}"
            )

        return information_matrix, observability_matrix

    @staticmethod
    def _information_properties(information_matrix):
        """
        Rank and definiteness of an information matrix, whatever the units of
        the states.

        :math:`\\Lambda = \\mathcal{O}^T W \\mathcal{O}` with :math:`W`
        positive definite, so its rank is that of :math:`\\mathcal{O}`. The
        numerical rank counts the singular values above a tolerance relative to
        the largest, and the entries of :math:`\\Lambda` scale with the
        inverse squares of the state units: in km and km/s, the position and
        velocity blocks differ by many orders of magnitude, and the tolerance
        set by the largest discards real information in the smallest. Its
        eigenvalues carry the same units, so no fixed bound on them means the
        same thing for every state. Both are therefore taken on

        .. math::

            S \\Lambda S, \\qquad S = \\operatorname{diag}(\\Lambda)^{-1/2},

        whose diagonal is one: a nonsingular congruence, which leaves the rank
        and the signs of the eigenvalues unchanged (Sylvester's law of inertia)
        and removes the units. Its eigenvalues lie in :math:`[0, n]` and sum to
        the number of states with information; the smallest is near zero when
        the measurements barely tell some combination of the states apart. A
        state with no information has a zero diagonal; its scale is one, so its
        zero row and column still count against the rank.

        Parameters
        ----------
        information_matrix : numpy.ndarray of shape ``(n, n)``
            The information matrix :math:`\\Lambda`, symmetric positive
            semi-definite.

        Returns
        -------
        rank : int
            The numerical rank of :math:`S \\Lambda S`.
        min_eigenvalue : float
            The smallest eigenvalue of :math:`S \\Lambda S`.
        definite : bool
            Whether :math:`\\Lambda` is strictly positive definite in floating
            point: of full numerical rank, with no eigenvalue negative.
        """
        information_matrix = np.asarray(information_matrix, dtype=float)
        diagonal = np.diag(information_matrix)
        scale = np.where(diagonal > 0.0, 1.0 / np.sqrt(np.where(diagonal > 0.0, diagonal, 1.0)), 1.0)
        scaled = scale[:, None] * information_matrix * scale[None, :]
        # Symmetric in exact arithmetic; rounding in the sum of H^T R^-1 H is not
        scaled = 0.5 * (scaled + scaled.T)
        rank = int(np.linalg.matrix_rank(scaled, hermitian=True))
        min_eigenvalue = float(np.linalg.eigvalsh(scaled)[0])
        # Full rank alone would pass an eigenvalue negative beyond rounding
        definite = rank == scaled.shape[0] and min_eigenvalue > 0.0
        return rank, min_eigenvalue, definite

    def _init_consider_partition(self, idx_leg=0) -> None:
        """
        Split the state into estimated and considered parameters.

        Entries flagged ``"considered"`` go to the consider partition and every
        other entry to the estimated one; see :meth:`_partition_indices`.

        Parameters
        ----------
        idx_leg : int, optional
            Leg whose state definition is used in sequence mode. Defaults to ``0``.

        Notes
        -----
        Sets the following attributes:

        ``idx_est`` : np.ndarray
            Indices of the estimated state elements.
        ``idx_con`` : np.ndarray
            Indices of the considered state elements.
        ``n_full`` : int
            Dimension of the full state vector.
        ``n_est`` : int
            Number of estimated state elements.
        ``n_con`` : int
            Number of considered state elements.
        ``has_consider`` : bool
            ``True`` when ``n_con > 0``.
        """
        if self.flag_sequence:
            state_def = self.legs_model[idx_leg].state
        else:
            state_def = (
                self.trajectory.state_definition
            )  # list of tuples (name, dim, est, dyn, owner, value)

        idx_est, idx_con, cursor = self._partition_indices(state_def)

        self.idx_est = idx_est
        self.idx_con = idx_con

        self.n_full = cursor
        self.n_est = int(self.idx_est.size)
        self.n_con = int(self.idx_con.size)

        self.has_consider = self.n_con > 0

    @staticmethod
    def _partition_indices(state_def):
        """
        Split a state definition into estimated and considered index arrays.

        Pure counterpart of :meth:`_init_consider_partition`, so a partition
        can be computed for any leg without disturbing the filter's current
        one.

        Parameters
        ----------
        state_def : list of tuple
            ``(name, dim, est_flag, dyn_flag, owner, value)`` entries.

        Returns
        -------
        tuple
            ``(idx_est, idx_con, n_full)``.
        """
        idx_est = []
        idx_con = []

        cursor = 0
        for entry in state_def:
            name, dim, est_flag, dyn_flag, owner, value = entry
            if est_flag == "considered":
                idx_con.extend(range(cursor, cursor + dim))
            else:
                idx_est.extend(range(cursor, cursor + dim))
            cursor += dim

        return (
            np.asarray(idx_est, dtype=int),
            np.asarray(idx_con, dtype=int),
            cursor,
        )

    def _leg_state_definition(self, idx_leg: int):
        """State definition of leg ``idx_leg``, or the trajectory's when flat."""
        if self.flag_sequence:
            return self.legs_model[idx_leg].state
        return self.trajectory.state_definition

    def _map_deviation_at_node(
        self, counter_events: int, dx_est_prev: np.ndarray
    ) -> np.ndarray:
        """
        Carry the running deviation across a sequence node.

        The operator built by :meth:`_map_deviation_definition_node` is sized
        from the legs' **full** state definitions, but the filter's running
        deviation is the **estimated partition only** — it multiplies ``Hx``,
        which has ``n_est`` columns. Handing that partition straight to the
        mapping mismatches whenever a leg carries consider parameters. It only
        appears to work while the previous leg's full size happens to equal its
        estimated size, which holds for a plain position/velocity leg and stops
        holding the moment a leg adds burn parameters.

        This embeds the partition back into the previous leg's full definition,
        maps it, and returns the new leg's estimated partition. Consider
        parameters carry no tracked deviation — only covariance — so they enter
        the full vector as zeros.

        Parameters
        ----------
        counter_events : int
            Index of the sequence event (node) being crossed.
        dx_est_prev : numpy.ndarray
            Deviation in the previous leg's estimated partition.

        Returns
        -------
        numpy.ndarray
            Column vector of the deviation in the new leg's estimated
            partition.
        """
        idx_est_new, _, _ = self._partition_indices(
            self._leg_state_definition(counter_events)
        )
        dx_prev_full = self._full_leg_deviation(counter_events - 1, dx_est_prev)

        dx_full = np.asarray(
            self._map_deviation_definition_node(counter_events, dx_prev_full)
        ).reshape(-1, 1)

        return dx_full[idx_est_new, 0].reshape(-1, 1)

    def _full_leg_deviation(self, idx_leg: int, dx_est: np.ndarray) -> np.ndarray:
        """
        Embed a deviation of a leg's estimated partition into its full definition.

        Consider parameters carry no tracked deviation, so they enter as zeros.
        A deviation that is already full-sized (no consider parameters on the
        leg) passes through untouched.

        Parameters
        ----------
        idx_leg : int
            Index of the sequence leg the deviation belongs to.
        dx_est : numpy.ndarray
            Deviation in the leg's estimated partition (or full definition).

        Returns
        -------
        numpy.ndarray
            Column vector of the deviation in the leg's full definition.
        """
        idx_est, _, n_full = self._partition_indices(
            self._leg_state_definition(idx_leg)
        )
        dx = np.asarray(dx_est, dtype=float).reshape(-1, 1)

        if dx.size == n_full:
            return dx
        if dx.size == idx_est.size:
            dx_full = np.zeros((n_full, 1))
            dx_full[idx_est, 0] = dx.ravel()
            return dx_full
        raise ValueError(
            f"Deviation of size {dx.size} matches neither the full "
            f"({n_full}) nor the estimated ({idx_est.size}) dimension "
            f"of leg {idx_leg}."
        )

    def _apriori_deviation(self, idx_leg: int = 0) -> np.ndarray:
        """
        A-priori state deviation of a leg with respect to the current reference.

        The a-priori state is the reference the first iteration started from.
        Once :meth:`fit` has moved the reference by ``_delta0_total``, the
        a-priori state sits at ``-_delta0_total`` from it, and that is the
        mean the prior information must carry. Starting every iteration from
        a zero a-priori deviation instead re-centres the prior on the latest
        estimate: the prior then constrains nothing, and directions the data
        observe weakly (e.g. burn parameters of an arc with no tracking)
        drift further at every iteration.

        Parameters
        ----------
        idx_leg : int, optional
            Index of the sequence leg. Ignored for single-arc trajectories.
            Defaults to 0.

        Returns
        -------
        numpy.ndarray
            Column vector in the leg's full state definition. Considered
            states are never corrected, so their entries are zero. The
            ``initial_deviation`` of the settings, when given, is the a priori
            state's deviation from the reference it was given with, and adds
            to the first leg's.
        """
        delta = getattr(self, "_delta0_total", None)
        x0 = getattr(self, "initial_deviation", None)
        if not self.flag_sequence:
            x_bar = (np.zeros((self.n, 1)) if delta is None
                     else -np.asarray(delta, dtype=float).reshape(-1, 1))
            return x_bar if x0 is None else x_bar + np.asarray(x0, dtype=float).reshape(-1, 1)

        x_bar = np.zeros((self.legs_n[idx_leg], 1))
        if idx_leg == 0 and x0 is not None:
            x0 = np.asarray(x0, dtype=float).ravel()
            x_bar[:x0.size, 0] += x0
        if delta is None or not np.any(delta):
            return x_bar

        sequence = self.trajectory._sequence_definition
        leg_names = [
            name
            for name, seg_type in zip(sequence.names, sequence.types)
            if seg_type in ("Leg", "Finite Burn")
        ]
        delta = np.asarray(delta, dtype=float).ravel()
        for ls, le, gs, ge in self.propagator._leg_to_global_maps[leg_names[idx_leg]]:
            x_bar[ls:le, 0] -= delta[gs:ge]
        return x_bar

    @property
    def apriori_covariance_est(self) -> "np.ndarray":
        """
        Apriori covariance restricted to the estimated parameter subspace.

        Returns the ``(n_est x n_est)`` block of the full initial covariance
        matrix corresponding to estimated (non-considered) state variables.
        When no consider parameters are present the full matrix is returned.

        Returns
        -------
        np.ndarray
            Square apriori covariance of shape ``(n_est, n_est)``.
        """
        P0 = self.initial_covariance.matrix_without_units()
        if self.has_consider:
            return P0[np.ix_(self.idx_est, self.idx_est)]
        return P0

    def _build_timeline(self):
        """
        Build the filtering timeline shared by every filter's ``_compute`` loop.

        Returns
        -------
        (measurement_times, event_times, timeline_times) : tuple of np.ndarray
            ``measurement_times`` are the spacecraft measurement epochs;
            ``event_times`` are the sequence event epochs (empty for single-arc
            trajectories); ``timeline_times`` is their sorted union — the array
            the per-epoch loop iterates over.
        """
        measurement_times = np.asarray(
            self.measurement_data.get_spacecraft_times(), dtype=float
        )
        if self.flag_sequence:
            event_times = np.asarray(self.events_epochs, dtype=float)
            timeline_times = np.unique(
                np.concatenate((measurement_times, event_times))
            )
        else:
            event_times = np.array([])
            timeline_times = measurement_times
        # Cache the timeline so downstream consumers (e.g. SolutionOD) can attach
        # an epoch to every state-deviation / covariance row. These histories are
        # built over ``timeline_times`` (measurements ∪ events), which is longer
        # than the measurement-only ``timestamps`` whenever a sequence has event
        # epochs that do not coincide with a measurement epoch.
        self.timeline_times = timeline_times
        # The filters index the process noise by position in this timeline, so
        # it is discretized over the same epochs: an event epoch splits the
        # interval it falls in. Redone whenever the timeline changes (e.g. the
        # measurements are rebuilt between iterations).
        # An RTN noise is redone every time: it is rotated along the reference
        # trajectory, which is rebuilt between iterations. A noise in a SPICE
        # frame is rotated to the propagation frame of each leg, which
        # depends on the epoch alone. A DMC noise is redone every time: it
        # decays at the reference Gauss-Markov rates (estimated or not) and,
        # for an RTN or body-fixed Gauss-Markov acceleration, is rotated
        # into its frame along the reference trajectory.
        # Each model reads the reference of the body it drives.
        for model in self._process_noise_models():
            reference_state = functools.partial(
                self._reference_position_velocity, body=model.body
            )
            if isinstance(model, DynamicalModelCompensation):
                model._compute_discrete_time_covariances(
                    timeline_times,
                    reference_state,
                    functools.partial(self._reference_fogm_beta, owner=model.body),
                    functools.partial(self._reference_fogm_frame, owner=model.body),
                    self._reference_propagation_frame,
                )
            elif model.frame == "RTN" or not np.array_equal(
                model.epochs, timeline_times
            ):
                model._compute_discrete_time_covariances(
                    timeline_times, reference_state, self._reference_propagation_frame
                )
        return measurement_times, event_times, timeline_times

    def _reference_leg_of(self, times) -> np.ndarray:
        """
        Index into ``trajectory._legs`` of the leg each time falls in: the
        first leg ending at or after it, the last one past the end. Zero on a
        single arc.

        Parameters
        ----------
        times : array_like
            TDB seconds past J2000.

        Returns
        -------
        np.ndarray
            Integer array of shape ``(len(times),)``.
        """
        times = np.asarray(times, dtype=float)
        if not self.flag_sequence:
            return np.zeros(times.shape, dtype=int)
        leg_ends = np.array([np.max(leg["epoch_leg"].et) for leg in self.trajectory._legs])
        return np.minimum(np.searchsorted(leg_ends, times), len(leg_ends) - 1)

    def _reference_propagation_frame(self, times) -> list:
        """
        Name of the SPICE frame the reference trajectory is propagated in at
        ``times``: on a sequence, that of the leg each time falls in.

        Parameters
        ----------
        times : array_like
            TDB seconds past J2000.

        Returns
        -------
        list of str
            One frame name per time.
        """
        if self.flag_sequence:
            frames = [leg["frame"] for leg in self.trajectory._legs]
        else:
            frames = [self.trajectory.ref_frame]
        return [
            DynamicalUtils.frame_name(frames[leg])
            for leg in self._reference_leg_of(times)
        ]

    def _reference_position_velocity(self, times, body=None):
        """
        Position and velocity of the reference trajectory at ``times``.

        Read from the trajectory SPK, which is loaded once written. On a
        sequence each time is taken relative to the origin, and in the frame,
        of the leg it falls in. The legs meet at their nodes, where SPICE
        returns only one of the two states, so the times should lie inside a
        leg.

        Parameters
        ----------
        times : array_like
            TDB seconds past J2000.
        body : Body, optional
            Body whose reference to read. A single arc writes every
            propagated body to the SPK, a sequence only the primary body of
            each leg. Defaults to ``None``, the primary body.

        Returns
        -------
        (positions, velocities) : tuple of np.ndarray
            Arrays of shape ``(len(times), 3)``, in km and km/s.

        Raises
        ------
        NoiseReferenceUnavailableError
            If, on a sequence, ``body`` is not the primary body of every leg.
        """
        times = np.asarray(times, dtype=float)
        if self.flag_sequence:
            legs = [
                (leg["body"], leg["origin"], leg["frame"])
                for leg in self.trajectory._legs
            ]
            if body is not None:
                body_id = getattr(body, "spice_id", body)
                other = next(
                    (leg_body for leg_body, _, _ in legs if leg_body.spice_id != body_id),
                    None,
                )
                if other is not None:
                    raise self.NoiseReferenceUnavailableError(
                        f"The reference trajectory of {getattr(body, 'name', body)} "
                        "is not available: a sequence writes only the primary "
                        f"body of each leg ({other.name}) to the trajectory SPK. "
                        "Give its process noise in a SPICE frame (inertial or "
                        "body-fixed) rather than RTN."
                    )
        else:
            legs = [
                (
                    self.trajectory.body if body is None else body,
                    self.trajectory.origin,
                    self.trajectory.ref_frame,
                )
            ]

        states = np.array([
            SpiceManager.get_state(body, t, frame, origin).values
            for t, (body, origin, frame) in zip(
                times, (legs[i] for i in self._reference_leg_of(times))
            )
        ]).reshape(-1, 6)
        return states[:, :3], states[:, 3:]

    def _reference_fogm_models(self, owner=None) -> list:
        """
        The first-order Gauss-Markov model each leg integrates, with the leg's
        reference initial state and the body that owns its ``a_fogm``.

        Parameters
        ----------
        owner : Body, optional
            Body whose Gauss-Markov acceleration to read. Defaults to
            ``None``, the owner of the first ``a_fogm`` of each leg.

        Returns
        -------
        list of tuple
            One ``(state, leg_owner, gauss_markov)`` per leg, in leg order;
            ``leg_owner`` and ``gauss_markov`` are ``None`` on a leg whose
            state carries no ``a_fogm`` of ``owner``.

        Raises
        ------
        MissingGaussMarkovModelError
            If a leg's dynamics do not integrate the Gauss-Markov acceleration
            of the body that owns ``a_fogm``.
        """
        if self.flag_sequence:
            sequence = self.trajectory._sequence_definition
            props = [sequence.props[leg["seq_idx"]] for leg in self.trajectory._legs]
        else:
            props = [self.propagator]

        owner_id = getattr(owner, "spice_id", owner)
        legs = []
        for prop in props:
            state = prop.full_state_vector
            leg_owner = next(
                (
                    entry[4]
                    for entry in state.state
                    if entry[0] == "a_fogm"
                    and (
                        owner is None
                        or getattr(entry[4], "spice_id", None) == owner_id
                    )
                ),
                None,
            )
            if leg_owner is None:
                # Nothing to decay on this leg, nor noise to drive
                legs.append((state, None, None))
                continue
            gauss_markov = next(
                (
                    force_model.force_models["FirstOrderGaussMarkov"]
                    for force_model in prop.force_models
                    if "FirstOrderGaussMarkov"
                    in getattr(force_model, "dynamics_mode_list", ())
                    and getattr(force_model.primary_body, "spice_id", None)
                    == leg_owner.spice_id
                ),
                None,
            )
            if gauss_markov is None:
                raise self.MissingGaussMarkovModelError(
                    f"DMC drives the a_fogm of {leg_owner.name}, but no force model on "
                    "its leg integrates it: enable first_order_gauss_markov in the "
                    "ForceModelTranslation of that body."
                )
            legs.append((state, leg_owner, gauss_markov))
        return legs

    def _reference_fogm_beta(self, times, owner=None):
        """
        Decay rates of the first-order Gauss-Markov acceleration at ``times``,
        as the dynamics integrate it on the leg each time falls in.

        They are the ``beta_fogm`` state value when the state carries one
        (which the filter may estimate), otherwise the force model's own
        (``fogm_beta``), from the leg's reference initial state.

        Parameters
        ----------
        times : array_like
            TDB seconds past J2000.
        owner : Body, optional
            Body whose Gauss-Markov acceleration to read. Defaults to
            ``None``, the owner of the first ``a_fogm`` of each leg.

        Returns
        -------
        np.ndarray
            Array of shape ``(len(times), 3)``, in 1/s. NaN on a leg whose
            state carries no ``a_fogm`` of ``owner``.

        Raises
        ------
        MissingGaussMarkovModelError
            If a leg's dynamics do not integrate the Gauss-Markov acceleration
            of the body that owns ``a_fogm``.
        """
        betas = []
        for state, leg_owner, gauss_markov in self._reference_fogm_models(owner):
            if gauss_markov is None:
                betas.append(np.full(3, np.nan))
                continue
            beta = gauss_markov._get_beta_fogm(
                state._make_direct_representation(), leg_owner
            )
            betas.append(
                np.broadcast_to(np.asarray(beta, dtype=float).reshape(-1), (3,))
            )
        return np.array(betas)[self._reference_leg_of(times)]

    def _reference_fogm_frame(self, times, owner=None):
        """
        Rotation from the frame the first-order Gauss-Markov acceleration is
        expressed in to the propagation frame, at ``times``, along the
        reference trajectory.

        The identity for an inertial Gauss-Markov acceleration and on a leg
        that carries none. A body-fixed rotation depends on the epoch alone,
        so the reference trajectory is read only when some leg's acceleration
        is RTN.

        Parameters
        ----------
        times : array_like
            TDB seconds past J2000.
        owner : Body, optional
            Body whose Gauss-Markov acceleration to read. Defaults to
            ``None``, the owner of the first ``a_fogm`` of each leg.

        Returns
        -------
        np.ndarray
            Array of shape ``(len(times), 3, 3)``.

        Raises
        ------
        MissingGaussMarkovModelError
            If a leg's dynamics do not integrate the Gauss-Markov acceleration
            of the body that owns ``a_fogm``.
        """
        times = np.asarray(times, dtype=float)
        rotations = np.tile(np.eye(3), (len(times), 1, 1))
        legs = self._reference_fogm_models(owner)
        frames = {gm.frame for _, _, gm in legs if gm is not None}
        if frames <= {"inertial"}:
            return rotations

        if "RTN" in frames:
            positions, velocities = self._reference_position_velocity(times, owner)
        else:
            positions = velocities = np.full((len(times), 3), np.nan)
        for i, leg in enumerate(self._reference_leg_of(times)):
            _, leg_owner, gauss_markov = legs[leg]
            if gauss_markov is None or gauss_markov.frame == "inertial":
                continue
            rotations[i] = DynamicalUtils.frame_matrix(
                gauss_markov,
                positions[i],
                {("velocity", leg_owner.spice_id): velocities[i]},
                times[i],
                leg_owner,
            )
        return rotations

    def _epoch_measurement_block(self, epoch):
        """
        Return the combined measurement block for a single ``t2`` epoch.

        Thin wrapper over :meth:`FilterDataManager.get_combined_for_t2` that
        drops the redundant ``{epoch: block}`` indirection repeated at every
        call site.

        Parameters
        ----------
        epoch : float
            Reception (``t2``) epoch, TDB seconds past J2000.

        Returns
        -------
        dict
            The measurement block for ``epoch`` (keys such as ``sigma``,
            ``partials``, ``residuals``, ``instruments``, ``t2``).
        """
        return self.measurement_data.get_combined_for_t2(epoch)[epoch]

    def _measurement_covariance(
        self, sigmas, epoch, meas_corr=None, underweighting_factor=1.0
    ):
        """
        Build the measurement-noise covariance ``R`` for one epoch.

        Equivalent to ``underweighting_factor * CovarianceMatrix(sigmas, epoch,
        from_list=True, corr_factors=meas_corr).matrix`` as a numpy array.

        Parameters
        ----------
        sigmas : array_like
            Per-measurement standard deviations for this epoch.
        epoch : float
            Measurement epoch, TDB seconds past J2000.
        meas_corr : list, optional
            Off-diagonal correlation factors forwarded to
            :class:`~scarabaeus.CovarianceMatrix`. Defaults to ``None``.
        underweighting_factor : float, optional
            Multiplicative scale applied to ``R`` (``>1`` de-weights
            measurements). Batch filters use the default ``1.0``.

        Returns
        -------
        numpy.ndarray
            The measurement-noise covariance matrix ``R``.
        """
        return underweighting_factor * np.array(
            CovarianceMatrix(
                sigmas, epoch, from_list=True, corr_factors=meas_corr
            ).matrix
        )

    def _time_step(self, k: int, epoch: float, epoch_prev, counter_events: int, STM_prev):
        """
        STM step of a sequential filter's time update,
        :math:`\\Phi_k \\Phi_{k-1}^{-1}` from the previous timeline epoch to
        ``epoch``, and the cumulative STM the next step needs.

        A structured STM history (:attr:`scarabaeus.Propagator.structured_STM`)
        forms the step on the block it changes
        (:meth:`scarabaeus.Trajectory.get_STM_step`); any other history from
        the cumulative STMs, as the filters always did. At an event epoch of a
        sequence (``self.flag_node``) the step runs to the end of the previous
        leg, and the STM returned is the new leg's first one, its impulsive
        burn.

        Parameters
        ----------
        k : int
            Timeline index of ``epoch`` (the fallback index of a single
            history without timestamps).
        epoch : float
            TDB seconds past J2000.
        epoch_prev : float or None
            The previous timeline epoch; ``None`` at the first one.
        counter_events : int
            Leg of ``epoch`` in a sequence.
        STM_prev : numpy.ndarray or None
            Cumulative STM at ``epoch_prev``, as this method last returned it
            (the identity at the first epoch); read only when the step is
            formed from cumulative STMs.

        Returns
        -------
        tuple
            ``(STM_kk1, STM_k)``: the step, and the cumulative STM at
            ``epoch`` (``None`` when the step came from a structured history).
        """
        leg = counter_events if self.flag_sequence else None
        if self.flag_node:
            # To the end of the previous leg, then the new leg's burn
            step = None
            if epoch_prev is not None:
                # Structured history: step to the leg's end (None if dense)
                step = self.trajectory.get_STM_step(epoch_prev, None, idx_leg=leg - 1)
            if step is None:
                # Dense: last STM of the leg times the inverse of the previous
                step = self.trajectory.get_stored_STM(-1, idx_leg=leg - 1) @ self._safe_inv(
                    STM_prev
                )
            return step, self.trajectory.get_STM_sequence(epoch=float(epoch), idx_leg=leg)

        # Structured history: the step directly, no inverse
        if epoch_prev is not None:
            step = self.trajectory.get_STM_step(epoch_prev, epoch, idx_leg=leg)
            if step is not None:
                return step, None
        # Dense history: Phi_k Phi_{k-1}^-1 from the cumulative STMs
        if self.flag_sequence:
            STM_k = self.trajectory.get_STM_sequence(epoch=float(epoch), idx_leg=leg)
        else:
            STM_k = self.trajectory.get_STM(epoch=epoch, idx=k)
        return STM_k @ self._safe_inv(STM_prev), STM_k

    # ------------------------------------------------------------------
    # Stochastic batches
    # ------------------------------------------------------------------
    # With FilterSettings.stochastic_batches the sequential filters (LKF,
    # SRIF) treat the batches of a batched acceleration as stochastic
    # parameters (Bierman 1977, ch. VII; MONTE's stochastic filter
    # parameters). A batch is stochastic when a structured STM history
    # integrates it on some arc, it is estimated, and it is a priori
    # uncorrelated with every state outside the batches sharing its window.
    # The filter state then holds only the stochastic batches active at the
    # current epoch: a batch enters before the first step reaching into its
    # window, at its a priori, and leaves after the time update of the step
    # that reaches its end, its forward solution kept for the smoother. The
    # states a filter does not carry keep a "shadow" deviation and variance:
    # the a priori before the batch enters, the forward solution when it
    # left after. A state is identified across the legs of a sequence by its
    # state-definition block and its offset in the block, as at the nodes.

    def _state_identities(self, leg: int) -> list:
        """``(block key, offset)`` of each scalar of leg ``leg``'s state."""
        layout, n = Utils._state_layout(self._leg_state_definition(leg))
        ident = [None] * n
        for key, start, size in layout:
            for j in range(size):
                ident[start + j] = (key, j)
        return ident

    def _stochastic_init(self, P0, dx0) -> None:
        """
        Set up the stochastic batches of a sequential pass (see above).

        Leaves ``self._stochastic`` ``None``, and the filter carrying its
        whole state, when the setting is off or no batch qualifies.

        Parameters
        ----------
        P0 : numpy.ndarray
            A priori covariance of the first leg's full state.
        dx0 : numpy.ndarray
            ``(n_est, 1)`` a priori deviation of its estimated states.
        """
        self._stochastic = None
        self.covariance_states = None
        self.covariance_fill = None
        self.smoothed_covariance_fill = None
        if getattr(self.settings, "stochastic_batches", True) is not True:
            return
        # Collect, over every leg, each batch's window [t0, t1] (by identity),
        # the considered states and every batch of a batched acceleration
        legs = list(range(len(self.legs_n))) if self.flag_sequence else [None]
        windows, considered, groups = {}, set(), set()
        for leg in legs:
            ident = self._state_identities(0 if leg is None else leg)
            _, idx_con, _ = self._partition_indices(
                self._leg_state_definition(0 if leg is None else leg)
            )
            considered.update(ident[i] for i in idx_con)
            for group in self.trajectory.batch_groups(leg) or ():
                groups.update(ident[int(i)] for i in group)
            for t0, t1, cols in self.trajectory.batch_windows(leg) or ():
                for i in cols:
                    key = ident[int(i)]
                    w = windows.get(key)
                    # A batch spanning legs: the union of its windows
                    windows[key] = (t0, t1) if w is None else (min(w[0], t0), max(w[1], t1))
        # A batch no propagation reaches never enters: it keeps its a priori
        for key in groups - set(windows):
            windows[key] = (np.inf, np.inf)
        # Considered batches stay in the filter for the whole arc
        for key in considered:
            windows.pop(key, None)
        # The a priori of the first leg: a batch enters the state at its a
        # priori variances, uncorrelated (the shadow), so it must start
        # uncorrelated with every other state, its own components included
        ident0 = self._state_identities(0)
        P0 = np.asarray(P0, dtype=float)
        win0 = [windows.get(key) for key in ident0]
        # Any nonzero off-diagonal a priori term: stays permanent
        correlated = [
            ident0[i]
            for i, w in enumerate(win0)
            if w is not None and np.any(np.delete(P0[i], i) != 0.0)
        ]
        for key in correlated:
            windows.pop(key, None)
        if not windows:
            return
        # Bookkeeping by identity: status future -> live -> closed, the
        # timeline index it entered/left at, its smoothed value at the
        # window's start/end (filled by the smoother)
        self._stochastic = dict(
            windows=windows,
            status={key: "future" for key in windows},
            enter_k={},
            drop_k={},
            smooth_start={},
            smooth_end={},
        )
        self.covariance_states = []
        self.covariance_fill = []
        # Shadow of the first leg = the a priori
        Pxx0 = P0[np.ix_(self.idx_est, self.idx_est)]
        self._stochastic_leg(
            0, np.asarray(dx0, dtype=float).ravel(), np.diag(Pxx0).copy()
        )

    def _stochastic_leg(self, leg: int, shadow_dx, shadow_var) -> None:
        """
        Lay the stochastic batches out on leg ``leg``'s estimated states,
        with the shadow deviation and variance of the states the filter does
        not carry (``(n_est,)`` each, read only there).
        """
        st = self._stochastic
        ident = self._state_identities(leg)
        ident_est = [ident[i] for i in self.idx_est]
        windows = st["windows"]
        # Per estimated-state position on this leg: stochastic or not, its
        # window (permanent states: always open), carried now or not
        stoch = np.array([key in windows for key in ident_est], dtype=bool)
        st["ident_est"] = ident_est
        st["stoch"] = stoch
        st["t_enter"] = np.array(
            [windows[key][0] if key in windows else -np.inf for key in ident_est]
        )
        st["t_exit"] = np.array(
            [windows[key][1] if key in windows else np.inf for key in ident_est]
        )
        st["live"] = np.array(
            [key not in windows or st["status"][key] == "live" for key in ident_est],
            dtype=bool,
        )
        st["shadow_dx"] = np.asarray(shadow_dx, dtype=float).ravel().copy()
        st["shadow_var"] = np.asarray(shadow_var, dtype=float).ravel().copy()

    def _stochastic_live(self) -> np.ndarray:
        """Estimated-state positions the filter carries now, ascending."""
        return np.flatnonzero(self._stochastic["live"])

    def _stochastic_step(self, epoch: float) -> tuple:
        """
        Batches entering before, and leaving after, the time update of the
        step that ends at ``epoch``, on the leg the step runs on.

        Returns
        -------
        tuple
            ``(enter, drop)`` estimated-state positions, ascending.
        """
        st = self._stochastic
        status = st["status"]
        future = np.array(
            [st["stoch"][i] and status[key] == "future" for i, key in enumerate(st["ident_est"])],
            dtype=bool,
        )
        # Entering: window starts before the step's end
        enter = future & (st["t_enter"] < epoch)
        # Leaving: window ends by the step's end (may enter and leave on one step)
        drop = st["stoch"] & (st["live"] | enter) & (st["t_exit"] <= epoch)
        return np.flatnonzero(enter), np.flatnonzero(drop)

    def _stochastic_commit(self, k: int, enter, drop, drop_dx, drop_var) -> None:
        """
        Record the step ``k`` that ``enter`` and ``drop`` (positions) came
        in and left on, with the forward deviation and variance of the
        leaving states at the step's epoch, before they left.
        """
        st = self._stochastic
        # Entering: future -> live
        for i in enter:
            key = st["ident_est"][i]
            st["status"][key] = "live"
            st["enter_k"][key] = k
            st["live"][i] = True
        # Leaving: live -> closed, its forward solution becomes the shadow
        for j, i in enumerate(drop):
            key = st["ident_est"][i]
            st["status"][key] = "closed"
            st["drop_k"][key] = k
            st["live"][i] = False
            st["shadow_dx"][i] = float(np.ravel(drop_dx)[j]) if drop_dx is not None else st["shadow_dx"][i]
            st["shadow_var"][i] = float(np.ravel(drop_var)[j])

    @staticmethod
    def _stochastic_expand(A, positions, size: int, kind: str, shadow=None):
        """
        ``A``, over the states at ``positions``, laid over ``size`` states:
        ``kind`` ``"cov"`` (a covariance) with the ``(size,)`` ``shadow``
        variances on the diagonal elsewhere, ``"vec"`` (a deviation column)
        with the ``shadow`` deviations elsewhere, ``"sens"`` (a sensitivity
        to the considered states) with zero rows elsewhere.
        """
        A = np.asarray(A, dtype=float)
        if kind == "cov":
            # Shadow variances on the diagonal, no correlation
            out = np.diag(np.asarray(shadow, dtype=float).copy())
            out[np.ix_(positions, positions)] = A
            return out
        # Vector: shadow deviations elsewhere; sensitivity: zero rows elsewhere
        out = np.zeros((size,) + A.shape[1:])
        if kind == "vec":
            out[:] = np.asarray(shadow, dtype=float).reshape((size,) + (1,) * (A.ndim - 1))
        out[positions] = A
        return out

    def _stochastic_partials(self, Hx):
        """
        The columns of the estimated-state partials ``Hx`` on the states the
        filter carries.

        Raises
        ------
        StochasticPartialsError
            If a measurement has a partial on a batch it does not carry.
        """
        live = self._stochastic["live"]
        # A direct partial on a batch not carried would be silently lost
        if np.any(np.asarray(Hx)[:, ~live] != 0.0):
            raise self.StochasticPartialsError(
                "A measurement has a partial on a batch the filter does not carry "
                "at its epoch; set FilterSettings.stochastic_batches=False to carry "
                "every batch."
            )
        return np.asarray(Hx)[:, live]

    @staticmethod
    def _transition_on(Phi, positions) -> np.ndarray:
        """
        The STM step ``Phi`` of the estimated states on ``positions``
        (ascending), the states the filter carries over the step.

        Raises
        ------
        StochasticTransitionError
            If the step couples those states with the others.
        """
        positions = np.asarray(positions, dtype=int)
        outside = np.setdiff1d(np.arange(Phi.shape[0]), positions)
        # Exact zeros expected: the states outside must not move or be moved
        if outside.size and (
            np.any(Phi[np.ix_(positions, outside)] != 0.0)
            or np.any(Phi[np.ix_(outside, positions)] != 0.0)
        ):
            raise FilterOD.StochasticTransitionError(
                "The STM step couples states the filter carries with states "
                f"it does not (positions {outside.tolist()})."
            )
        return Phi[np.ix_(positions, positions)]

    def _history_entry(self, leg: int, x, P, S, Pcc, live, shadow_dx, shadow_var):
        """
        One row of the per-epoch histories of a filter carrying stochastic
        batches, from the solution of its state, as the forward pass and the
        smoother store it.

        Parameters
        ----------
        leg : int
            Leg of the epoch (0 on a single arc).
        x : numpy.ndarray or None
            Deviation of the estimated states the filter carries (``None`` in
            a covariance analysis).
        P : numpy.ndarray
            Their covariance, conditional on the considered states.
        S : numpy.ndarray or None
            Their sensitivity to the considered states, ``None`` without them.
        Pcc : numpy.ndarray or None
            Covariance of the considered states.
        live : numpy.ndarray
            Estimated-state positions the filter carries.
        shadow_dx, shadow_var : numpy.ndarray
            ``(n_est,)`` deviation and variance of the estimated states it
            does not carry.

        Returns
        -------
        tuple
            ``(deviation, covariance, consider_covariance, states, fill)``:
            the deviation over the leg's full state (zero at the considered
            states, the shadow at the states not carried), the no-consider and
            the joint covariance (``None`` without considered states) over
            ``states``, the full-state indices of the states carried and the
            considered ones, and ``fill``, the ``(n_full,)`` shadow variances
            of the states not carried, NaN elsewhere.
        """
        idx_est, idx_con, n_full = self._partition_indices(self._leg_state_definition(leg))
        # Full-state indices stored: carried estimated + considered, sorted;
        # pe/pc their positions in that list
        est = idx_est[live]
        states = np.sort(np.concatenate((est, idx_con))).astype(int)
        pe = np.searchsorted(states, est)
        pc = np.searchsorted(states, idx_con)
        # Deviation over the full state: shadow, then the carried on top
        dev = None
        if x is not None:
            dev = np.zeros((n_full, 1))
            dev[idx_est, 0] = shadow_dx
            dev[est] = np.asarray(x, dtype=float).reshape(-1, 1)
        # Shadow variances of the states not carried (NaN where stored)
        fill = np.full(n_full, np.nan)
        excluded = np.ones(idx_est.size, dtype=bool)
        excluded[live] = False
        fill[idx_est[excluded]] = np.asarray(shadow_var)[excluded]
        if S is None:
            cov = np.zeros((states.size, states.size))
            cov[np.ix_(pe, pe)] = P
            return dev, cov, None, states, fill
        # With considered states: no-consider and joint [[Pc, Pxc], [Pcx, Pcc]]
        cov = self._no_consider_covariance(pe, pc, P, Pcc, states.size)
        SPcc = S @ Pcc
        joint = np.zeros((states.size, states.size))
        joint[np.ix_(pe, pe)] = P + SPcc @ S.T
        joint[np.ix_(pe, pc)] = SPcc
        joint[np.ix_(pc, pe)] = SPcc.T
        joint[np.ix_(pc, pc)] = Pcc
        return dev, cov, joint, states, fill

    @staticmethod
    def expand_history_covariance(P, states, fill):
        """
        A per-epoch covariance of a filter that carried only some states
        (:attr:`FilterSettings.stochastic_batches`), laid over the full state.

        The states the filter did not carry at that epoch get their shadow
        variance (the a priori of a batch not yet entered, its forward
        variance when it left for one that has) and no correlation with the
        others.

        Parameters
        ----------
        P : numpy.ndarray
            Covariance of the states carried.
        states : numpy.ndarray or None
            Their full-state indices; ``None`` when ``P`` is already full.
        fill : numpy.ndarray or None
            ``(n_full,)`` shadow variances, NaN at ``states``.

        Returns
        -------
        numpy.ndarray
        """
        if P is None or states is None:
            return P
        fill = np.asarray(fill, dtype=float)
        # Shadow variances on the diagonal, the stored block on top
        full = np.diag(np.where(np.isnan(fill), 0.0, fill))
        full[np.ix_(states, states)] = P
        return full

    # ------------------------------------------------------------------
    # Stochastic batches in a batch filter
    # ------------------------------------------------------------------
    # A batch filter (LSB, SRIFB) solves for the state at its leg's epoch, so
    # a batch acts on every later measurement through the trajectory. The
    # epoch state of Bierman (1977, appendix VII.B), the pseudo-epoch state of
    # JPL's orbit determination programs, takes it out of the array all the
    # same. Once a batch's window has closed, its columns of the STM are
    # Phi_PP G at every later epoch, with P the estimated states that are not
    # stochastic batches and G = Phi_PP^-1 Phi_Pg fixed at the window's end,
    # so the epoch state x~ = x0 + sum G p over the closed batches carries
    # everything the later data see of them. The array is moved onto it
    # (x~_old = x~_new - G p) and the batch is taken out, its rows given the
    # rest kept for the solution. The array therefore holds the epoch state,
    # the batches active at the current epoch and the permanent states, and
    # the data are processed against it as before, through the columns
    # H Phi of the states it holds. Where the filter needs its solution (at a
    # node, at the end), the array of the leg's whole state at its epoch is
    # rebuilt from the kept rows, the array held and the a priori of the
    # batches not entered yet: the one the filter carrying every batch
    # accumulates, so the rest of the filter is unchanged. Batches enter and
    # leave at the timeline epochs the sequential filters use (see
    # _stochastic_step). The array is a square-root information array
    # (form "sqrt", R and [Rc z]) or a normal matrix (form "normal", M and
    # [Mc b]); the information vector is the last of its further columns.

    def _epoch_state_leg(self, form: str, A, columns) -> tuple:
        """
        Start the epoch state of a leg from the array of its whole estimated
        state at its epoch: the closed batches are taken out keeping their
        rows, the batches not entered yet are marginalised out (they are
        uncorrelated with the rest, and enter again at their a priori, the
        shadow).

        Parameters
        ----------
        form : str
            ``"sqrt"`` or ``"normal"``.
        A : numpy.ndarray
            ``(n_est, n_est)`` square-root information or normal matrix.
        columns : numpy.ndarray
            ``(n_est, k)`` further columns, the information vector last.

        Returns
        -------
        tuple
            ``(A, columns)`` over the states held.
        """
        st = self._stochastic
        n_est = self.idx_est.size
        # Core: the states that are not stochastic batches (P in G)
        core = np.flatnonzero(~st["stoch"])
        core_row = np.full(n_est, -1, dtype=int)
        core_row[core] = np.arange(core.size)
        # Epoch-state map (xmap): each row as a combination of the leg's estimated
        # states, x0 + sum G p; the identity on the core to start with
        xmap = np.zeros((core.size, n_est))
        xmap[np.arange(core.size), core] = 1.0
        # Column order: estimated-state positions of the array's columns;
        # stars: kept rows of the batches taken out
        self._epoch_state = dict(
            form=form,
            core=core,
            core_row=core_row,
            xmap=xmap,
            order=np.arange(n_est),
            stars=[],
        )
        status = st["status"]
        ident = st["ident_est"]
        closed = [i for i in np.flatnonzero(st["stoch"]) if status[ident[i]] == "closed"]
        future = [i for i in np.flatnonzero(st["stoch"]) if status[ident[i]] == "future"]
        # Closed (earlier legs): rows kept; future: marginalised, a priori only
        A, columns = self._epoch_state_take(A, columns, closed, keep=True)
        A, columns = self._epoch_state_take(A, columns, future, keep=False)
        return A, columns

    def _epoch_state_map(self) -> np.ndarray:
        """
        ``(held, n_est)``: each state the array holds as a combination of the
        leg's estimated states at its epoch, the epoch state's rows its
        ``x0 + sum G p``.
        """
        es = self._epoch_state
        order = es["order"]
        E = np.zeros((order.size, es["xmap"].shape[1]))
        for j, i in enumerate(order):
            row = es["core_row"][i]
            if row >= 0:
                # Core: its epoch-state row, x0 + sum G p
                E[j] = es["xmap"][row]
            else:
                # Active batch: itself
                E[j, i] = 1.0
        return E

    @staticmethod
    def _epoch_state_rows(form: str, A, columns) -> tuple:
        """
        The array as square-root information rows: as is in the square-root
        form; a normal matrix :math:`M = L L^T` as :math:`L^T`, its further
        columns as :math:`L^{-1} C`.
        """
        if form == "sqrt":
            return np.array(A, dtype=float), np.asarray(columns, dtype=float)
        # M = L L^T (symmetrised), rows L^T, columns L^-1 C
        L = np.linalg.cholesky(0.5 * (A + A.T))
        return L.T.copy(), spln.solve_triangular(L, columns, lower=True)

    def _epoch_state_take(self, A, columns, positions, keep: bool, G=None) -> tuple:
        """
        Take the estimated states ``positions`` out of the array, keeping
        their rows given the rest for the solution when ``keep`` (a closed
        batch), dropping them otherwise (a batch not entered yet, whose
        information is its a priori alone).

        With ``G``, the batches are first moved into the epoch state,
        :math:`\\tilde x_{old} = \\tilde x_{new} - G p`: their columns of the
        square-root array take :math:`-G` times those of the epoch state
        (``self._epoch_state["xmap"]`` must hold :math:`\\tilde x_{new}`
        already).

        Both are done on square-root rows, a QR with the leaving columns
        first (:meth:`UtilsOD.sqrt_information_eliminate`), in either form:
        on a normal matrix the move and the marginal would subtract products
        of the size of :math:`G^T M G` and of the information the batch
        shares with the rest, and keep only what is left of them.
        """
        es = self._epoch_state
        positions = np.asarray(positions, dtype=int)
        if positions.size == 0:
            return A, columns
        # Estimated-state position -> column of the array
        where = {int(i): j for j, i in enumerate(es["order"])}
        cols = np.array([where[int(i)] for i in positions], dtype=int)
        R, C = self._epoch_state_rows(es["form"], A, columns)
        if G is not None:
            # Move onto the new epoch state: R_g <- R_g - R_P G
            core = np.array([where[int(i)] for i in es["core"]], dtype=int)
            R[:, cols] = R[:, cols] - R[:, core] @ G
        star, star_columns, R, C = UtilsOD.sqrt_information_eliminate(R, C, cols)
        if keep:
            # Kept rows over the leg's estimated states (not the array's)
            es["stars"].append((star @ self._epoch_state_map(), star_columns))
        es["order"] = np.delete(es["order"], cols)
        if es["form"] == "sqrt":
            return R, C
        # Back to normal equations: M = R^T R, b = R^T z
        return R.T @ R, R.T @ C

    def _epoch_state_step(self, k: int, epoch: float, A, columns, phi) -> tuple:
        """
        The batches entering and leaving at timeline epoch ``k``: those whose
        window the timeline has reached enter at their a priori, those whose
        window it has passed the end of are moved into the epoch state and
        taken out.

        Parameters
        ----------
        k : int
            Timeline index of ``epoch``.
        epoch : float
            TDB seconds past J2000.
        A, columns : numpy.ndarray
            The array held and its further columns.
        phi : callable
            Returns the ``(n_est, n_est)`` STM block of the estimated states
            at ``epoch``; called only when a batch leaves.

        Returns
        -------
        tuple
            ``(A, columns)``.
        """
        st = self._stochastic
        es = self._epoch_state
        enter, drop = self._stochastic_step(epoch)
        if enter.size:
            # Append the entering batches' a priori, uncorrelated: rows
            # 1/sigma (sqrt) or 1/sigma^2 (normal), info vector weight * dx
            n, ne = A.shape[0], enter.size
            var = st["shadow_var"][enter]
            dx = st["shadow_dx"][enter]
            weight = 1.0 / np.sqrt(var) if es["form"] == "sqrt" else 1.0 / var
            grown = np.zeros((n + ne, n + ne))
            grown[:n, :n] = A
            grown[n:, n:] = np.diag(weight)
            A = grown
            grown = np.zeros((n + ne, columns.shape[1]))
            grown[:n] = columns
            grown[n:, -1] = weight * dx
            columns = grown
            es["order"] = np.concatenate((es["order"], enter))
        if drop.size:
            # G = Phi_PP^-1 Phi_Pg at the window's end, into the epoch state
            Phi = np.asarray(phi(), dtype=float)
            core = es["core"]
            G = np.linalg.solve(Phi[np.ix_(core, core)], Phi[np.ix_(core, drop)])
            es["xmap"][:, drop] += G
            A, columns = self._epoch_state_take(A, columns, drop, keep=True, G=G)
        if enter.size or drop.size:
            self._stochastic_commit(k, enter, drop, None, st["shadow_var"][drop])
        return A, columns

    def _epoch_state_columns(self, Hx, Phi) -> np.ndarray:
        """
        The measurement partials mapped to the leg's epoch, :math:`H \\Phi`,
        on the states the array holds.

        Raises
        ------
        StochasticPartialsError
            If a measurement has a partial on a stochastic batch.
        """
        st = self._stochastic
        Hx = np.asarray(Hx, dtype=float)
        if np.any(Hx[:, st["stoch"]] != 0.0):
            raise self.StochasticPartialsError(
                "A measurement has a partial on a stochastic batch, which the "
                "batch filter takes out of its state once the batch's window has "
                "closed; set FilterSettings.stochastic_batches=False to carry "
                "every batch."
            )
        # H Phi on the held columns, over the nonzero partials only
        nz = np.flatnonzero(np.any(Hx != 0.0, axis=0))
        return Hx[:, nz] @ np.asarray(Phi, dtype=float)[np.ix_(nz, self._epoch_state["order"])]

    def _epoch_state_full(self, A, columns) -> tuple:
        """
        The array of the leg's whole estimated state at its epoch, the one a
        filter carrying every batch would hold now: the kept rows of the
        batches taken out, the array held, and the a priori of the batches
        not entered yet, in the order of the estimated states.

        Returns
        -------
        tuple
            ``(A, columns)``: ``(n_est, n_est)`` (upper triangular in the
            square-root form) and ``(n_est, k)``.
        """
        st = self._stochastic
        es = self._epoch_state
        n_est = es["xmap"].shape[1]
        E = self._epoch_state_map()
        ident = st["ident_est"]
        future = np.array(
            [i for i in np.flatnonzero(st["stoch"]) if st["status"][ident[i]] == "future"],
            dtype=int,
        )
        var = st["shadow_var"][future]
        dx = st["shadow_dx"][future]
        columns = np.asarray(columns, dtype=float)
        # The array held, over the leg's estimated states
        held, held_columns = self._epoch_state_rows(es["form"], A, columns)
        held = held @ E
        # A priori rows of the batches not entered yet
        prior = np.zeros((future.size, n_est))
        prior[np.arange(future.size), future] = 1.0 / np.sqrt(var)
        prior_columns = np.zeros((future.size, columns.shape[1]))
        prior_columns[:, -1] = dx / np.sqrt(var)
        # Kept rows + held + a priori, stacked and re-triangularised
        rows = np.vstack([star for star, _ in es["stars"]] + [held, prior])
        rows_columns = np.vstack([c for _, c in es["stars"]] + [held_columns, prior_columns])
        _, T = np.linalg.qr(np.hstack((rows, rows_columns)))
        R, C = np.triu(T[:n_est, :n_est]), T[:n_est, n_est:]
        if es["form"] == "sqrt":
            return R, C
        return R.T @ R, R.T @ C

    def _epoch_state_shadow(self, form: str, A, columns) -> tuple:
        """
        Deviation and variance of each estimated state from the array of the
        whole state, the shadow of the batches the array will not hold.
        """
        A = np.asarray(A, dtype=float)
        # The information vector is the last column
        b = np.asarray(columns, dtype=float).reshape(A.shape[0], -1)[:, -1]
        if form == "sqrt":
            # Deviation R^-1 z, variance the row norms of R^-1
            Rinv = np.linalg.inv(A)
            return Rinv @ b, np.sum(Rinv**2, axis=1)
        # Deviation M^-1 b, variance diag(M^-1)
        P = self._safe_inv(A)
        return P @ b, np.diag(P).copy()

    def _epoch_state_held(self, leg: int, epoch: float, cache: dict) -> np.ndarray:
        """
        Full-state indices of the states a batch filter's history holds at
        ``epoch``: the estimated states that are not stochastic batches, the
        batches active there (entered before ``epoch``, not left by it) and
        the considered states.
        """
        # Windows per leg, built once
        if leg not in cache:
            idx_est, idx_con, _ = self._partition_indices(self._leg_state_definition(leg))
            ident = self._state_identities(leg)
            windows = self._stochastic["windows"]
            t_enter = np.array([windows[ident[i]][0] if ident[i] in windows else -np.inf for i in idx_est])
            t_exit = np.array([windows[ident[i]][1] if ident[i] in windows else np.inf for i in idx_est])
            cache[leg] = (idx_est, idx_con, t_enter, t_exit)
        idx_est, idx_con, t_enter, t_exit = cache[leg]
        # Permanent states have (-inf, inf)
        held = (t_enter < epoch) & (t_exit > epoch)
        return np.sort(np.concatenate((idx_est[held], idx_con))).astype(int)

    def _split_stm_phi_psi(self, STM: np.ndarray) -> tuple:
        """
        Partition the State Transition Matrix into estimated and consider sub-matrices.

        Extracts three sub-blocks from the full-state STM according to the
        estimated (``idx_est``) and considered (``idx_con``) parameter indices.

        Parameters
        ----------
        STM : np.ndarray
            Full State Transition Matrix of shape ``(n_full, n_full)``.

        Returns
        -------
        Phi : np.ndarray
            STM block for estimated-to-estimated coupling,
            shape ``(n_est, n_est)``.
        Psi : np.ndarray
            STM block for consider-to-estimated coupling (sensitivity of
            estimated states to consider perturbations),
            shape ``(n_est, n_con)``.  Zero-column matrix when no consider
            parameters exist.
        Phi_c : np.ndarray
            STM block for consider-to-consider coupling,
            shape ``(n_con, n_con)``.  Zero matrix when no consider
            parameters exist.
        """
        if not self.has_consider:
            Phi = STM[np.ix_(self.idx_est, self.idx_est)]
            Psi = np.zeros((Phi.shape[0], 0))
            Phi_c = np.zeros((0, 0))
            return Phi, Psi, Phi_c

        Phi = STM[np.ix_(self.idx_est, self.idx_est)]
        Psi = STM[np.ix_(self.idx_est, self.idx_con)]
        Phi_c = STM[np.ix_(self.idx_con, self.idx_con)]
        return Phi, Psi, Phi_c

    def _split_partials_hx_hc(self, H: np.ndarray) -> tuple:
        """
        Partition the measurement partial-derivative matrix into estimated and consider columns.

        Parameters
        ----------
        H : np.ndarray
            Full measurement partial-derivative matrix of shape ``(m, n_full)``,
            where ``m`` is the number of measurements at a given epoch and
            ``n_full`` is the total state dimension.

        Returns
        -------
        Hx : np.ndarray
            Columns corresponding to estimated parameters,
            shape ``(m, n_est)``.
        Hc : np.ndarray
            Columns corresponding to consider parameters,
            shape ``(m, n_con)``.  Zero-column matrix ``(m, 0)`` when no
            consider parameters are configured.

        Raises
        ------
        IndexError
            If ``idx_est`` or ``idx_con`` contain out-of-range column indices.
        """
        if not self.has_consider:
            Hx = H
            Hc = np.zeros((H.shape[0], 0))
            return Hx, Hc

        Hx = H[:, self.idx_est]
        Hc = H[:, self.idx_con]
        return Hx, Hc

    def _safe_inv(self, A, min_svd=1e-14):
        """
        Compute a numerically robust matrix inverse.

        This routine first attempts a standard matrix inversion using
        :func:`numpy.linalg.inv`. If the matrix is singular or numerically
        ill-conditioned, the function falls back to a Moore-Penrose
        pseudo-inverse computed from the singular value decomposition (SVD).

        A runtime warning is issued whenever the pseudo-inverse is used.

        Parameters
        ----------
        A : ndarray of shape (n, n)
            Matrix to invert.

        min_svd : float, optional
            Minimum allowed singular value used during pseudo-inverse
            construction. Singular values smaller than this threshold are
            clipped to ``min_svd`` to avoid numerical overflow and improve
            stability. Default is ``1e-14``.

        Returns
        -------
        ndarray of shape (n, n)
            Inverse or pseudo-inverse of ``A``.

        Warns
        -----
        RuntimeWarning
            Raised when the matrix inversion fails and the function falls
            back to the pseudo-inverse.

        Notes
        -----
        The pseudo-inverse is computed as

        .. math::

            A^+ = V \\Sigma^{-1} U^T

        where

        .. math::

            A = U \\Sigma V^T

        is the singular value decomposition of ``A``.

        This function is useful in orbit determination and estimation
        problems where rank-deficient or poorly conditioned matrices may
        appear during filtering or covariance propagation.
        """

        try:
            return np.linalg.inv(A)

        except np.linalg.LinAlgError:
            warnings.warn(
                "Matrix is singular or ill-conditioned. "
                "Falling back to pseudo-inverse (pinv).",
                RuntimeWarning,
            )

        # SVD-based pseudo-inverse
        U, S, Vt = np.linalg.svd(A)

        # Clip small singular values
        S = np.maximum(S, min_svd)

        return Vt.T @ np.diag(1.0 / S) @ U.T

    def _sqrt_info_matrix(self, P, min_eig=1e-14):
        """
        Compute the square-root information matrix.

        Computes an upper-triangular matrix :math:`R` such that

        .. math::

            R^T R \\approx P^{-1}

        where :math:`P` is a covariance matrix.

        The factorisation is carried out on the correlation matrix, so the
        spread of units across the state (e.g. km next to km/s next to a
        unitless scale factor) does not reach the numerics, and without forming
        the inverse explicitly. If Cholesky factorization still fails (loss of
        positive definiteness), the function falls back to an eigenvalue-based
        construction.

        Parameters
        ----------
        P : ndarray of shape (n, n)
            Covariance matrix.

        min_eig : float, optional
            Smallest eigenvalue of the correlation matrix kept by the eigenvalue
            fallback, relative to its largest one. Default is ``1e-14``.

        Returns
        -------
        ndarray of shape (n, n)
            Upper-triangular square-root information matrix.

        Warns
        -----
        RuntimeWarning
            Raised when Cholesky decomposition fails and the routine falls
            back to the eigenvalue-based formulation.

        Notes
        -----
        Primary method
        ^^^^^^^^^^^^^^

        With :math:`P = D C D`, :math:`D = \\mathrm{diag}(\\sqrt{P_{ii}})`, and
        :math:`J` the reversal permutation, the lower Cholesky factor of the
        reversed correlation matrix :math:`J C J = L L^T` gives

        .. math::

            R = J L^{-1} J D^{-1},

        which is upper triangular with positive diagonal, i.e. exactly
        :math:`\\mathrm{chol}(P^{-1})`.

        Fallback method
        ^^^^^^^^^^^^^^^

        If Cholesky decomposition fails, :math:`C = V \\Lambda V^T` is used with
        the eigenvalues clipped from below, and the symmetric square root
        :math:`V \\Lambda^{-1/2} V^T` is brought back to upper-triangular form
        by a QR factorisation (which leaves :math:`R^T R` unchanged), so callers
        that back-substitute through :math:`R` still see a triangular matrix.
        """
        P = np.asarray(P, dtype=float)
        P = 0.5 * (P + P.T)
        n = P.shape[0]

        # Unit scaling: factor the correlation matrix, undo the scaling after
        scale = np.sqrt(np.abs(np.diag(P)))
        scale[scale == 0.0] = 1.0
        C = P / np.outer(scale, scale)

        try:
            L = spln.cholesky(C[::-1, ::-1], lower=True)
            R_C = spln.solve_triangular(L, np.eye(n), lower=True)[::-1, ::-1]
            return R_C / scale

        except np.linalg.LinAlgError:
            warnings.warn(
                "Cholesky factorization failed. Falling back to "
                "eigenvalue-based square-root information matrix.",
                RuntimeWarning,
            )

        # Eigenvalue fallback, clipping relative to the largest eigenvalue
        eigvals, eigvecs = np.linalg.eigh(C)
        eigvals = np.maximum(eigvals, min_eig * np.max(eigvals))

        # Symmetric square root of inv(C), re-triangularised
        _, R_C = np.linalg.qr(eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T)
        R_C = R_C * np.where(np.diag(R_C) < 0.0, -1.0, 1.0)[:, None]

        return R_C / scale

# Warnings are looked up by name on their module when they are passed between
# processes (pytest-xdist does this), so the nested warning classes are exposed
# here too.
SequenceStateDroppedWarning = FilterOD.SequenceStateDroppedWarning
UnnoisedBodyWarning = FilterOD.UnnoisedBodyWarning
CovarianceNotPSDWarning = FilterOD.CovarianceNotPSDWarning
