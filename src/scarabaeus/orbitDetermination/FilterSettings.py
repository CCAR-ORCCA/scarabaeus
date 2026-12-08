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
        Initial covariance matrix :math:`P_0`.
    initial_deviation : np.ndarray, optional
        Initial state deviation :math:`x_0`. ``None`` means zero deviation.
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
        """Initial state deviation :math:`x_0`. ``None`` means zero deviation."""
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
