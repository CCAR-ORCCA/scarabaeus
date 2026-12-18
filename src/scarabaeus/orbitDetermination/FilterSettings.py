# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from typing import Optional, Dict, List, Union
from scarabaeus import CovarianceMatrix, ProcessNoiseSettings, OutputSettings
import numpy as np

# -----------------------#
#    Class Definition   #
# -----------------------#


class FilterSettings:
    """ Comprehensive filter configuration for orbit determination.

    Bundles the initial covariance, optional process noise model, measurement
    noise overrides, output configuration, and measurement editing settings
    into a single object passed to any :class:`~scarabaeus.FilterOD` subclass.

    Parameters
    ----------
    initial_covariance : CovarianceMatrix
        Initial covariance matrix :math:`P_0`. The filter converts each
        variance to the square of the units its state element is integrated in
        (km and km/s, and :attr:`~scarabaeus.StateDefinition.MODEL_UNITS` for
        the parameters the force models read); a dimensionless variance is
        taken as already in them. Each body's position and velocity are then
        rotated from the covariance's ``frame`` (a SPICE frame, or ``'RTN'``)
        to the base frame the state is integrated in.
    initial_deviation : np.ndarray or list of ArrayWUnits and ArrayWFrame, optional
        A priori state deviation :math:`\\bar x_0`: the a priori state is the
        initial state of the propagator plus it, and the filters take it as
        the mean of the prior. Numbers are in the base frame and the units the
        state is integrated in (km and km/s, and
        :attr:`~scarabaeus.StateDefinition.MODEL_UNITS`). One quantity per
        state component may be in any units of its dimension and, for a
        position or velocity, any frame: the filter converts them, each
        body's position and velocity together. ``None`` means zero deviation.
    process_noise : ProcessNoiseSettings or list of ProcessNoiseSettings, optional
        Process noise model configuration, one per noised body (see
        :attr:`~scarabaeus.ProcessNoiseSettings.body`). ``None`` disables
        process noise.
    measurement_sigmas : dict, optional
        Measurement sigmas keyed by dataset name, as ``ArrayWUnits`` (converted
        to the dataset's units) or bare floats (taken to be in them already).
        The filter sets them once, at construction, on the model that builds
        each dataset, so they win over the sigma the model was built with and
        ``model.sigma`` reports them; a sigma set on the model later wins over
        them. Changing this dict after construction does nothing: use
        :meth:`FilterOD.set_measurement_sigmas`. See that method for the rules
        on models that build several datasets.
    covariance_analysis : bool
        If ``True``, run in covariance-analysis mode (no measurement updates).
        Defaults to ``False``.
    output : OutputSettings, optional
        Output configuration. Defaults to all-default :class:`~scarabaeus.OutputSettings`.
    editing_method : str, optional
        Measurement editing mode: ``'lasso'``, ``'lasso_all'``, ``'chi2'``,
        ``'chi2_all'``, ``'kurtosis'``, ``'kurtosis_all'``, ``'date_range'``,
        or ``'interactive_date_range'``. ``None`` disables editing.
        ``'lasso'``, ``'chi2'`` and ``'kurtosis'`` open one figure per dataset
        in sequence; the ``'_all'`` variants open them all at once, which is
        the usable option on remote/browser backends.
    editing_datasets : str or list, optional
        Which datasets to edit: ``None`` = all, a string = one by name,
        a list of strings = a specific subset.
    editing_kwargs : dict, optional
        Extra keyword arguments forwarded to the editing method.
    editing_start_iteration : int, optional
        First :meth:`FilterOD.fit` iteration whose residuals are edited;
        iteration 1 is the one about the a priori trajectory. Defaults to
        ``1``. With a poor a priori, a statistical method (``'chi2'``,
        ``'kurtosis'``) flags most residuals on that pass: start at 2, and
        set ``editing_accumulate=False``, to edit about a converged reference.
    editing_accumulate : bool, optional
        If ``True``, a point flagged in one iteration stays flagged in every
        later one. If ``False``, each iteration's residuals are edited from
        scratch, so a point flagged about an earlier, worse reference comes
        back once the reference fits it. Flags stored on the observations
        (``ObsData.meas_outliers``) apply either way. Defaults to ``True``.
    stochastic_batches : bool, optional
        How the filters carry the batches of a batched acceleration
        (``a_pfogm``, ``a_ppoly``) whose propagation keeps a structured STM
        history. ``True`` (the default) treats them as stochastic parameters
        (Bierman 1977, ch. VII): the filter state holds only the batches
        active at the current epoch; a batch enters at the start of its
        window with its a priori and leaves at its end, its information
        kept. The sequential filters (:class:`~scarabaeus.LKF`,
        :class:`~scarabaeus.SRIF`) keep it for the smoother, and
        :meth:`~scarabaeus.FilterOD.fit` smooths every iteration so that
        every batch is estimated from all the data and the reference is moved
        by the smoothed solution. The batch filters
        (:class:`~scarabaeus.LSB`, :class:`~scarabaeus.SRIFB`) move a closed
        batch into the epoch state, which carries its effect on the later
        data (Bierman 1977, appendix VII.B), and keep its rows to put the
        whole state back together where they solve, so their solution is
        the one with every batch in the state. Either way the per-epoch
        covariances hold the states in the filter at that epoch. ``False``
        keeps every batch in the filter state for the whole arc.

    See Also
    --------
    scarabaeus.FilterOD : Base filter class that consumes this settings object.
    scarabaeus.ProcessNoiseSettings : Process noise model configuration.
    scarabaeus.OutputSettings : Controls what the solution stores and writes.

    Notes
    -----
    Pass a single :class:`~scarabaeus.FilterSettings` instance to any
    :class:`~scarabaeus.FilterOD` subclass constructor.  When ``output`` is
    omitted, an all-default :class:`~scarabaeus.OutputSettings` is created
    automatically.
    """

    class StochasticBatchesError(ValueError):
        """``stochastic_batches`` is not a bool."""

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def initial_covariance(self) -> "CovarianceMatrix":
        """Initial covariance matrix :math:`P_0`."""
        return self._initial_covariance

    @initial_covariance.setter
    def initial_covariance(self, value):
        self._initial_covariance = value

    @property
    def initial_deviation(self) -> Optional[np.ndarray]:
        """A priori state deviation :math:`\\bar x_0`, as given (see the class
        docstring). ``None`` means zero deviation."""
        return self._initial_deviation

    @initial_deviation.setter
    def initial_deviation(self, value):
        self._initial_deviation = value

    @property
    def process_noise(
        self,
    ) -> Optional[Union["ProcessNoiseSettings", List["ProcessNoiseSettings"]]]:
        """Process noise model configuration (:class:`~scarabaeus.ProcessNoiseSettings`),
        or a list of them, one per noised body."""
        return self._process_noise

    @process_noise.setter
    def process_noise(self, value):
        if isinstance(value, (list, tuple)):
            # An empty list disables process noise, like None
            value = list(value) or None
        self._process_noise = value

    @property
    def measurement_sigmas(
        self,
    ) -> Optional[Dict[str, Union["ArrayWUnits", float]]]:
        """Measurement sigmas by dataset name, set on the models at filter construction."""
        return self._measurement_sigmas

    @measurement_sigmas.setter
    def measurement_sigmas(self, value):
        self._measurement_sigmas = value

    @property
    def covariance_analysis(self) -> bool:
        """If ``True``, run in covariance-analysis mode (no measurement updates)."""
        return self._covariance_analysis

    @covariance_analysis.setter
    def covariance_analysis(self, value: bool):
        self._covariance_analysis = value

    @property
    def output(self) -> "OutputSettings":
        """Output configuration (:class:`~scarabaeus.OutputSettings`). Always non-``None``
        after construction — defaults to an all-default :class:`~scarabaeus.OutputSettings`."""
        return self._output

    @output.setter
    def output(self, value):
        self._output = value

    @property
    def editing_method(self) -> Optional[str]:
        """Measurement editing mode. One of ``'lasso'``, ``'chi2'``,
        ``'date_range'``, ``'interactive_date_range'``, or ``None``."""
        return self._editing_method

    @editing_method.setter
    def editing_method(self, value):
        self._editing_method = value

    @property
    def editing_datasets(self) -> Optional[str | list]:
        """Which datasets to edit: ``None`` = all, a single name string, or a
        list of dataset name strings."""
        return self._editing_datasets

    @editing_datasets.setter
    def editing_datasets(self, value):
        self._editing_datasets = value

    @property
    def editing_start_iteration(self) -> int:
        """First iteration whose residuals are edited; iteration 1 is the
        one about the a priori trajectory."""
        return self._editing_start_iteration

    @editing_start_iteration.setter
    def editing_start_iteration(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(
                f"editing_start_iteration must be an integer of at least 1, got {value!r}."
            )
        self._editing_start_iteration = int(value)

    @property
    def editing_accumulate(self) -> bool:
        """Whether a point flagged in one iteration stays flagged in every
        later one, rather than each iteration being edited from scratch."""
        return self._editing_accumulate

    @editing_accumulate.setter
    def editing_accumulate(self, value):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"editing_accumulate must be True or False, got {value!r}.")
        self._editing_accumulate = bool(value)

    @property
    def stochastic_batches(self) -> bool:
        """Whether the filters carry only the active batches of a batched
        acceleration, as stochastic parameters (see the class docstring)."""
        return self._stochastic_batches

    @stochastic_batches.setter
    def stochastic_batches(self, value):
        # Strict bool: 0/1 or strings are rejected
        if not isinstance(value, (bool, np.bool_)):
            raise self.StochasticBatchesError(
                f"stochastic_batches must be True or False, got {value!r}."
            )
        self._stochastic_batches = bool(value)

    @property
    def editing_kwargs(self) -> Optional[Dict]:
        """Extra keyword arguments forwarded to the editing method.
        E.g. ``{"sigma_scale": 4.0}`` for ``'chi2'``, or
        ``{"t_start": ..., "t_end": ..., "action": "flag"}`` for ``'date_range'``."""
        return self._editing_kwargs

    @editing_kwargs.setter
    def editing_kwargs(self, value):
        self._editing_kwargs = value

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(
        self,
        initial_covariance: "CovarianceMatrix",
        initial_deviation: Optional[np.ndarray] = None,
        process_noise: Optional[
            Union["ProcessNoiseSettings", List["ProcessNoiseSettings"]]
        ] = None,
        measurement_sigmas: Optional[Dict[str, Union["ArrayWUnits", float]]] = None,
        covariance_analysis: bool = False,
        output: Optional["OutputSettings"] = None,
        editing_method: Optional[str] = None,
        editing_datasets: Optional[str | list] = None,
        editing_kwargs: Optional[Dict] = None,
        editing_start_iteration: int = 1,
        editing_accumulate: bool = True,
        stochastic_batches: bool = True,
    ):
        self.initial_covariance = initial_covariance
        self.initial_deviation = initial_deviation
        self.process_noise = process_noise
        self.measurement_sigmas = measurement_sigmas
        self.covariance_analysis = covariance_analysis
        self.output = output if output is not None else OutputSettings()
        self.editing_method = editing_method
        self.editing_datasets = editing_datasets
        self.editing_kwargs = editing_kwargs
        self.editing_start_iteration = editing_start_iteration
        self.editing_accumulate = editing_accumulate
        self.stochastic_batches = stochastic_batches
