# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    constants,
    Measurement,
    MeasurementOutliers,
    Units,
    Frame,
    ArrayWUnits,
    ArrayWFrame,
    EpochArray,
    Spacecraft,
    Instrument,
    SpiceManager,
    RampTableManager,
    MediaCorrections,
    StateDefinition,
)
from typing import Optional

import scarabaeus.utils.NumpyWrapper as np
import copy as copy
import warnings
from scarabaeus.measurements.TrackingAux import SequentialRangingAux
from scarabaeus.utils.Verbosity import Verbosity

# ------------------#
#  Generate Units  #
# ------------------#
km, unitless = Units.get_units(["km", "unitless"])
J2000, ITRF93, ECLIPJ2000, IAUEARTH = Frame.generate_common_frames()


# --------------------#
#  Class Definition  #
# --------------------#
class SequentialRangingReal(Measurement):
    """ Models the real sequential ranging measurement model.

    Generates computed sequential ranging observables between a DSN ground
    station and a spacecraft using the precise round-trip light-time (RTLT)
    formulation, including relativistic corrections and optional media
    corrections.  Observables are expressed in Range Units (RU).

    **Count observable**

    The sequential ranging observable integrates the piecewise-linear uplink
    ramp frequency :math:`f_T(t)` over the round-trip window
    :math:`[t_1,\\,t_3]`, converts to Range Units, and reduces modulo the
    ranging-code period :math:`M`:

    .. math::

        \\rho_{RU} = \\Bigl(\\mathrm{RU}\\cdot
                    \\int_{t_1}^{t_3} f_T(t)\\,dt\\Bigr)\\bmod M
                    + b_{RU}

    where :math:`\\mathrm{RU}` is the Range Unit conversion factor,
    :math:`M` is the modulo length of the ranging code in RU, and
    :math:`b_{RU}` is an optional station range bias.

    **Media corrections**

    When a :class:`~scarabaeus.MediaCorrections` object is attached, the
    total one-way excess path delay (Moyer eq. 10-27) is

    .. math::

        \\Delta\\tau_{total} = \\frac{1}{c}\\bigl(
            p_{tropo,t_3} + p_{tropo,t_1}
          + p_{iono,t_3}  + p_{iono,t_1}
        \\bigr)

    and the media-corrected observable becomes (Moyer eq. 13-127):

    .. math::

        \\rho_{RU}^{corr} = \\rho_{RU}
          + \\mathrm{RU}\\cdot f_{T,1}\\cdot\\Delta\\tau_{total}

    Note that the ionospheric contribution enters with a **positive** sign
    (opposite to Doppler).

    Parameters
    ----------
    name : str
        Name of the measurement model.
    instrument : Instrument
        Ground station or antenna instrument (e.g. GroundStation).
    sigma : ArrayWUnits, optional
        Measurement standard deviation. Defaults to ``None``.
    meas_bias : float or ArrayWUnits, optional
        Range bias of the ground station [RU], used when the state vector
        holds no ``range_bias_RU`` of this station. One value applies to every
        pass; more hold one per pass, grouped by
        :meth:`~scarabaeus.Measurement.set_pass_epochs`. The same holds for a
        ``range_bias_RU`` state component. Defaults to ``None``.
    state_definition : list, optional
        StateVector definition list. Defaults to ``None``.
    sequence_definition : MissionSequence, optional
        Mission sequence whose per-leg state definitions replace
        *state_definition*. Defaults to ``None``.
    epoch_sec : EpochArray, optional
        Epoch expressed in seconds of day. Defaults to ``None``.
    aux : SequentialRangingAux, optional
        Auxiliary tracking data required by :meth:`computed_measurements`
        (only optional when the model is used for observed measurements
        alone): the TRK-2-34 [1]_ auxiliary quantities of each tracking pass.
        :meth:`observed_measurements` reads it from the tracking file (each
        SFDU record aligned to the measurement epochs by time tag), and
        :meth:`default_seqranging_aux` builds one for synthetic measurements.
        See :class:`~scarabaeus.SequentialRangingAux` for its fields: the range
        unit ``RU`` (from the SFDU 7 exciter scalars) and modulo ``M`` [RU],
        turnaround ratio ``M2_num``/``M2_den`` (SFDU 16), uplink frequency and
        station calibrations (SFDU 7), time-tag delays and z-height
        corrections (SFDUs 2 and 3), transponder and array delays, the ranging
        type and version, the outlier flags and the SFDU 9 ramp table.
        Defaults to ``None``.
    computed_measurements_dict : dict, optional
        Deprecated: the same data as a dict, converted with
        :meth:`SequentialRangingAux.from_dict` (the legacy key names
        ``outlier_flag_sranging`` and ``year/doy/sec_SFDU7`` are accepted).
        Pass *aux* instead. Defaults to ``None``.
    solar_corona : bool, optional
        Apply the solar-corona delay to the light time. Defaults to ``True``.
    electronic_delays : bool, optional
        Apply the time-tag, spacecraft transponder and arraying delays of
        :attr:`aux`. The z-height corrections of :attr:`aux` are never
        applied: the DSN has already taken them out of the range observable
        (TRK-2-34 Note 76). Defaults to ``True``.
    light_time_settings : dict, optional
        Convergence settings of the light-time solution, any of the keys of
        :attr:`Measurement.LIGHT_TIME_SETTINGS`: ``"tolerance"`` [s],
        ``"max_iterations"`` per leg and ``"et_tai_iterations"``. Missing keys
        take the default. Raise the tolerance for a spacecraft beyond about
        8 AU, where 1e-12 s is below the float spacing of the light time and a
        leg runs to ``max_iterations``. Defaults to ``None``, i.e. all defaults.
    et_tai_bodies : tuple, optional
        ``(spice_id, GM)`` pairs of the Jupiter and Saturn terms of the ET-TAI
        series that converts the station's TAI epochs to TDB (Moyer 2000,
        eq. 2-26), in either light-time frame. Defaults to ``None``, i.e.
        :attr:`Constants.ET_TAI_BODIES`, the Jupiter and Saturn system
        barycentres; an empty tuple drops the terms. Pass the planet centres to
        reproduce the series of earlier versions; see
        :attr:`Constants.ET_TAI_BODIES` for the difference.

    See Also
    --------
    scarabaeus.Measurement : Abstract base class for all measurement models.
    scarabaeus.DopplerReal : Companion real Doppler model.
    scarabaeus.MediaCorrections : Tropospheric and ionospheric path-delay model.

    References
    ----------
    .. [1] "TRK-2-34, DSN Tracking System Data Archival Format",
           DSN No. 820-013, TRK-2-34, Rev. N.
    """

    AUX_CLASS = SequentialRangingAux
    """Auxiliary-data class of this model."""

    MEAS_NAME = "2W_sranging"
    """Block of a tracking file holding the observations: the TRK-2-34 name
    of two-way sequential ranging, so a simulated pass reads like a real one
    and can share a file with the Doppler of the same station
    (:meth:`~scarabaeus.Measurement.write_tracking_files`)."""

    RANGE_MODULO = 1073741824
    """Default sequential-ranging code modulo, :math:`2^{30}`, the starting
    :attr:`range_modulo` of a model.

    The observable wraps at this count, so a range change larger than the
    modulo is ambiguous. Carried per observation in the auxiliary data
    because a pass may use a shorter code.
    """

    RANGING_TYPE = 0
    """Default SFDU 7 ``rng_type`` code of simulated sequential ranging, the
    starting :attr:`ranging_type` of a model."""

    RANGING_VERSION = 2
    """Default SFDU 7 ``version_num`` of simulated sequential ranging, the
    starting :attr:`ranging_version` of a model."""

    # Units of the computed range (RU, dimensionless) and of the files the
    # model writes
    _MEAS_UNITS = unitless

    # -------------#
    # Constructor #
    # -------------#
    def __init__(
        self,
        name: str,
        instrument: Instrument,
        sigma: ArrayWUnits = None,
        meas_bias=None,
        state_definition=None,
        sequence_definition=None,
        epoch_sec=None,
        computed_measurements_dict=None,
        partials_method: str = None,
        eps_dict: dict = None,
        media_corrections: Optional[MediaCorrections] = None,
        light_time_frame: str = "barycentric",
        rlt_bodies: tuple = None,
        solar_corona: bool = True,
        electronic_delays: bool = True,
        light_time_settings: dict = None,
        et_tai_bodies: tuple = None,
        aux: SequentialRangingAux = None,
    ):
        super().__init__(name, instrument)

        # Initialize attributes
        self._name = name
        self._instrument = instrument
        self._sigma = sigma
        self._meas_bias = meas_bias
        self._state_definition = state_definition
        self._sequence_definition = sequence_definition
        self._epoch_sec = epoch_sec
        self._partials_method = Measurement._resolve_partials_method(
            partials_method, supported=type(self).PARTIALS_METHODS
        )
        self.compute_partials = self._compute_partials
        self.eps_dict = eps_dict
        self.computed_measurements = self.computed_measurements
        if computed_measurements_dict is not None:
            if aux is not None:
                raise TypeError(
                    "Pass aux or the deprecated computed_measurements_dict, not both."
                )
            warnings.warn(
                "The computed_measurements_dict argument is deprecated; pass "
                "aux=SequentialRangingAux(...).", DeprecationWarning, stacklevel=2,
            )
            aux = SequentialRangingAux.from_dict(computed_measurements_dict, check_coverage=False)
        self.aux = aux
        self._measurement_type = "SequentialRangingReal"
        self._units_label = "RU"
        self._station_override = None

        # Light-time corrections
        self._rlt_bodies = rlt_bodies
        self._et_tai_bodies = et_tai_bodies
        self._solar_corona = solar_corona
        self._electronic_delays = electronic_delays

        # Media correction
        if media_corrections is not None:
            self.media_corrections = media_corrections

        # Space-time frame of the light-time solution
        self._light_time_frame = Measurement._resolve_light_time_frame(light_time_frame)
        self._light_time_settings = Measurement._resolve_light_time_settings(
            light_time_settings
        )

        cls = type(self)
        self.range_modulo = cls.RANGE_MODULO
        self.ranging_type = cls.RANGING_TYPE
        self.ranging_version = cls.RANGING_VERSION

    # ------------#
    # Properties #
    # ------------#
    @property
    def range_modulo(self) -> int:
        """
        Code modulo [RU] of the sequential ranging
        :meth:`default_seqranging_aux` simulates, a positive whole number.
        Starts as :attr:`RANGE_MODULO`.

        A real pass keeps the modulo of its tracking file.
        """
        return self._range_modulo

    @range_modulo.setter
    def range_modulo(self, value: int) -> None:
        self._range_modulo = Measurement._radiometric_default(
            "range_modulo", value, integer=True, minimum=0, strict=True
        )

    @property
    def ranging_type(self) -> int:
        """
        SFDU 7 ``rng_type`` code of the simulated sequential ranging. Starts
        as :attr:`RANGING_TYPE`.
        """
        return self._ranging_type

    @ranging_type.setter
    def ranging_type(self, value: int) -> None:
        self._ranging_type = Measurement._radiometric_default(
            "ranging_type", value, integer=True, minimum=0
        )

    @property
    def ranging_version(self) -> int:
        """
        SFDU 7 ``version_num`` of the simulated sequential ranging. Starts as
        :attr:`RANGING_VERSION`.
        """
        return self._ranging_version

    @ranging_version.setter
    def ranging_version(self, value: int) -> None:
        self._ranging_version = Measurement._radiometric_default(
            "ranging_version", value, integer=True, minimum=0
        )

    # ---------#
    # Methods #
    # ---------#
    @SpiceManager._caches_states
    def computed_measurements(
        self,
        target: Spacecraft,
        epoch_array: EpochArray = None,
        epoch_start: EpochArray = None,
        epoch_end: EpochArray = None,
        tstep: float = 1,
        frame: Frame = J2000,
        noisy: bool = False,
        eps_override: dict = None,
    ) -> ArrayWFrame:
        """
        Generate the computed two-way DSN sequential ranging measurement.

        Parameters
        ----------
        target : Spacecraft
            target spacecraft for the two-way measurement model

        epoch_array : EpochArray
            An array of epochs (times) at which the measurements should be computed. If provided, it overrides epoch_start, epoch_end, and tstep.

        epoch_start : Epoch
            The starting epoch for the range measurement computations. Required if `epoch_array` is not provided.

        epoch_end : Epoch
            The ending epoch for the range measurement computations. Required if `epoch_array` is not provided.

        tstep : float
            The time step, in seconds, between consecutive range measurements. If `epoch_array` is not provided. Defaults to 1 second.

        frame : Frame
            The reference frame in which the measurement is generated.

        noisy: bool
            Whether to add AWGN at the model's sigma to the computed sequential ranging
            measurement. For simulating observations; leave False when computing
            predicted measurements for a filter. Defaults to False.

        eps_override: dict
            Dictionary of delta's to compute the numeric _partials

        Returns
        -------
        computed_meas : ArrayWFrame
            An ArrayWFrame object with the computed measurement values expressed in RU (adimensional)

        Raises
        ------
        Measurement.AuxDataError
            If :attr:`aux` is missing or describes another number of
            observations than the epochs.
        Measurement.MissingSigmaError
            If ``noisy`` is True and the model has no ``sigma``.
        Measurement.StationKernelRequiredError
            If the station is defined by body-fixed coordinates instead of an
            ephemeris.
        RuntimeError
            If a light-time solution fails (e.g. does not converge); it names
            the epoch and the target, and chains the original error.
        RampTableManager.RampTableYearError
            If the ramp table or a round trip crosses a new year and
            :attr:`aux` has no ``ramp_year``.
        MediaCorrections.IncompleteTroposphereError
            If ``media_corrections`` has only one of the two troposphere files.
        Measurement.MissingPassIndexError
            If the bias holds one value per pass (more than one element) and no
            epoch-to-pass mapping is set.

        Notes
        -----
        This model has been developed following the details in Moyer 2000.
        [1]: "TRK-2-34, DSN Tracking System Data Archival Format", DSN No. 820-013, TRK-2-34, Rev. N

        ``noisy=False`` gives the predicted observable, against which real
        observations are differenced. ``noisy=True`` adds white Gaussian
        noise of standard deviation ``sigma`` to it, which simulates
        observations.

        A round trip that starts before the first ramp record has no defined
        transmit frequency. Its computed value is NaN, with a warning, and
        :meth:`Measurement.generate_measurement_dataset` flags it as an
        outlier.

        Estimated electronic delays lengthen the round-trip light time on top of
        the tracking data's own: ``uplink_delay_bias_[tag]`` of this station at
        t1, ``transponder_delay_bias`` of *target* at t2 and
        ``downlink_delay_bias_[tag]`` of this station at t3. Each holds one
        value for every pass and applies even with ``electronic_delays=False``.

        """
        self._require_station_kernel()

        # 0. Parameters check
        # Accept either an explicit epoch_array or the documented
        # epoch_start/epoch_end/tstep interval form.
        epoch_array = Measurement._resolve_epoch_array(
            epoch_array, epoch_start, epoch_end, tstep
        )
        if epoch_array.system != "TDB":
            epoch_array = epoch_array.to(sys="TDB")
        if noisy and self.sigma is None:
            raise self.MissingSigmaError(
                "SequentialRangingReal: noisy=True needs the measurement sigma."
            )
        # 1. Initialization
        delta = self._build_perturbation_vector(
            eps_override
        )  # Delta dict for _partials
        media_corrections = self.media_corrections  # MediaCorrection object

        # Pull current bias + gs delta from state (if provided). The bias holds
        # one value for every pass or one per pass (see set_pass_epochs).
        bias = self._extract_bias("range_bias_RU", unitless)
        bias_RU = np.array(
            [
                0.0 if (b := self._bias_at_epoch(bias, epoch)) is None
                else float(np.squeeze(b.values))
                for epoch in epoch_array
            ]
        )  # [RU], one per epoch
        # Station location, Earth orientation and tides move the station inside
        # the light-time solution through this correction; the estimated zenith
        # delays are read once here and handed to the media model.
        station_correction = self._itrf_station_correction()
        zt, zi = self._zenith_delays()
        # Estimated electronic delays [s]: the station's at t1 and t3 and the
        # spacecraft's transponder delay at t2, one value for every pass.
        estimated_delays = self._estimated_electronic_delays(target)
        # Estimated scale on the solar-corona delay, 1 when not estimated.
        corona_scale = self._solar_corona_scale()
        # PPN gamma of the light-time solution, Constants.gamma_GR when not estimated.
        gamma = self._gamma_rel()
        # Antenna phase center of the spacecraft and axis offset of the
        # station, read once: both fixed over the arc
        antenna_offset = self._antenna_offset_function(target)
        axis_offset = self._axis_offset_solver_argument(self.instrument)

        # 2. Extract aux_dictionary quantities, one entry per epoch
        tt_et = np.atleast_1d(epoch_array.et)
        aux_dict = self._aux_per_epoch(len(tt_et))
        RU = aux_dict.RU  # RU conversion factor (pre-frequency multiplication factor)
        M = aux_dict.M  # Modulo M [RU]
        M2_num = aux_dict.M2_num  # Spacecraft turn-around ratio (NUMERATOR)
        M2_den = aux_dict.M2_den  # Spacecraft turn-around ratio (DENOMINATOR)
        M2 = M2_num / M2_den  # Spacecraft turn-around ratio

        # 3. Compute receive time t3 (et, and y,d,s), and group the ramp table,
        # read by the corona delay in the RTLT and by the integration below
        t3_year_all, t3_doy_all, t3_sec_all = SpiceManager.et2YDS(tt_et)
        ramp_data = Measurement._ramp_table(aux_dict)

        # 4. Compute precise RTLT
        rtlt = []
        t1 = []
        t2 = []
        t3 = epoch_array
        # Endpoint quantities kept for the analytical (Moyer) partials, which
        # differentiate this same light-time solution rather than re-solving it.
        # Recording them is pure observation: nothing below reads these lists, so
        # the computed measurement is unaffected whichever partials method runs.
        _gr_cache = []   # GR (down, up) delays per epoch [s]
        _sc_cache = []   # solar corona (down+up) per epoch [s]
        update, close = Measurement._progress_monitor(
            num_total=len(tt_et), desc="Computed"
        )
        # Loop through different t3; every aux entry is read at row i of the
        # measurement epochs (_aux_per_epoch checked the lengths)
        for i in range(len(tt_et)):
            tt_et_i = tt_et[i]
            # Pack a dictionary for the electronic delays of measurement i
            electronic_delays_dict = Measurement._generate_electronic_delays_dictionary(
                aux_dict, i, enabled=self._electronic_delays
            )
            # The tracking data's z-height corrections are not applied: the DSN
            # has already taken them out of the range observable (TRK-2-34
            # Note 76), so adding them again would move each station by its
            # own z-height. Doppler, which the DSN does not correct, keeps them.
            # The estimated delays still enter, whether or not the tracking
            # data's own are applied: t1 as the uplink z-height correction, t2
            # added to the transponder delay and t3 as the downlink z-height
            # correction. Those three enter only the uplink and downlink delays
            # of the light time; the time-tag delays would also move t3.
            electronic_delays_dict["ul_zheight_corr"] = estimated_delays["t1"]
            electronic_delays_dict["scft_transpd_delay_s"] = (
                electronic_delays_dict["scft_transpd_delay_s"] + estimated_delays["t2"])
            electronic_delays_dict["dl_zheight_corr"] = estimated_delays["t3"]
            # Pack a dictionary for Solar Corona delays (a zero uplink
            # frequency turns the corona delay off; the ramp gives the
            # frequency at t1)
            solar_corona_dict = {
                "M2": M2[i],
                "ul_freq": aux_dict.ul_freq[i] if self._solar_corona else 0.0,
                "ramp": ramp_data,
                "coefficient": self._solar_corona_coefficient,
            }
            # Generate the rtlt's

            try:
                rtlt_i, parts_i, t2_i, t1_i = self._rtlt_solver()(
                    sc_spice_id=str(target.spice_id),
                    gs_spice_id=str(self.instrument.spice_id),
                    tt_et=tt_et_i,
                    electronic_delays_dict=electronic_delays_dict,
                    solar_corona_dict=solar_corona_dict,
                    delta_partials=delta,
                    station_correction=station_correction,
                    rlt_bodies=self._rlt_bodies,
                    et_tai_bodies=self._et_tai_bodies,
                    light_time_settings=getattr(self, "_light_time_settings", None),
                    gamma=gamma,
                    antenna_offset=antenna_offset,
                    axis_offset=axis_offset,
                )
                #
            except Exception as e:
                # Previously this substituted rtlt = 0 and carried on, which
                # produced a computed measurement of zero that is
                # indistinguishable downstream from a real one: it reaches the
                # residuals, the filter and the solution as though valid.
                raise RuntimeError(
                    Measurement._rtlt_failure_message(
                        model=self,
                        index=i,
                        total=len(tt_et),
                        epoch_et=tt_et_i,
                        target=target,
                        cause=e,
                    )
                ) from e
            #
            rtlt_i, sc_i = Measurement._apply_solar_corona_scale(rtlt_i, parts_i, corona_scale)
            rtlt.append(rtlt_i)
            t2.append(t2_i)
            t1.append(t1_i)
            # Endpoint detail for the analytical partials. The parts vector packs
            # the per-leg delay breakdown: [1] and [3] are the down- and up-leg GR
            # (Shapiro) delays, [12] and [14] the down- and up-leg solar corona,
            # cached unscaled as the partial of the light time by its scale.
            parts_i = np.asarray(parts_i).ravel()
            _gr_cache.append((float(parts_i[1]), float(parts_i[3])))
            _sc_cache.append(sc_i)
            update(i)
            #
        close()

        rtlt = np.array(rtlt)
        t1 = np.array(t1)
        t2 = np.array(t2)

        # 5. Define begin and end intervals for integration with ramp tables,
        # t1 = t3 - RTLT in seconds of day as a (high, low) pair (a float
        # second of day resolves only ~7e-12 s, f_T*7e-12 ~ 0.05 cycles)
        t3_sec_integration = np.array(t3_sec_all, dtype=float)
        t1_sec_integration, t1_sec_l = EpochArray._add_duration(
            t3_sec_integration, 0.0, -rtlt
        )

        # Adjust for doy rollover events. The year is not rolled: the ramp
        # integration counts days from 1 January of the t3 year, so day 0 is
        # 31 December of the year before.
        t3_doy_integration = np.array(t3_doy_all, dtype=float)
        day_shift = np.floor(t1_sec_integration / constants.day_to_sec)
        t1_sec_integration, t1_sec_l = EpochArray._add_duration(
            t1_sec_integration, t1_sec_l, -day_shift * constants.day_to_sec
        )
        t1_doy_integration = t3_doy_integration + day_shift

        # 7. Generate the computed measurement by integration with the ramp table
        sranging_meas_list = []
        uncovered = []  # round trips with no ramp record at the transmit time
        first_gap = None  # the first such gap's explanation, reported once
        used_tropo_flag = np.zeros(len(rtlt))
        used_iono_flag = np.zeros(len(rtlt))
        _f_t1_cache = []   # transmit frequency f_T(t1) per epoch [Hz]
        for i in range(len(rtlt)):
            # 7.1 Perform the integration between t1 and t3 to generate f_int
            try:
                f_int, aux_int = RampTableManager.integrate(
                    ramp_data,
                    t1_sec_integration[i],
                    t3_sec_integration[i],
                    t1_doy_integration[i],
                    t3_doy_integration[i],
                    t3_year_all[i],
                    t3_year_all[i],
                    t1_q_sec_l=t1_sec_l[i],
                )
            except RampTableManager.RampCoverageError as e:
                # No uplink frequency at t1: the observable is undefined. Record
                # it so generate_measurement_dataset can flag it as an outlier --
                # the code that detected the problem names the point, rather than
                # leaving outlier rejection to infer it from a wild residual --
                # and emit NaN so that if the flag were ever missed the result is
                # conspicuous instead of a plausible-looking number.
                if not hasattr(self, "_uncomputable_indices"):
                    self._uncomputable_indices = []
                self._uncomputable_indices.append(i)
                # A coverage gap can span many consecutive observations; the
                # first explanation is reported once, with the count, below.
                if not uncovered:
                    first_gap = str(e)
                uncovered.append(i)
                f_int, aux_int = float("nan"), {"f_iq1": float("nan"),
                                               "f_iq2": float("nan"),
                                               "n_segments": 0}
            # Endpoint transmit frequency for the analytical partials. Taken here
            # rather than in the media branch below so it is recorded whether or
            # not media corrections are applied; ul_freq is the unramped fallback.
            _f_t1_cache.append(float(aux_int.get("f_iq1", aux_dict.ul_freq[i])))
            #
            sranging_meas = (RU[i] * f_int) % M[i] + bias_RU[i]

            # 7.2 Electronic delays. No calibration term is applied here: the
            # range observable of a TRK-2-34 file is the measured range less
            # the RU-domain correction of Note 76 (station calibrations less
            # the time-tag and array delays, the z-height corrections and the
            # file's transponder delay), so the DSN has already applied it.
            # The delays that correction leaves in the observable (time tags,
            # the transponder delay the file does not carry) are in the
            # precise round-trip light time instead (Moyer). Applying the
            # correction to the computed range as well would count it twice.

            # 7.3 Add media correction effects
            if media_corrections is None:
                sranging_meas_list.append(sranging_meas)
            else:
                if (
                    aux_int["n_segments"] >= 1
                ):  # Only compute media correction if the integration is successful
                    #
                    # Generate frequencies of interest to apply media effects
                    f_t1 = aux_int["f_iq1"]  # Moyer 13.2.8, [Hz]
                    f_t3 = f_t1 * M2[i]  # Moyer 13.2.8, [Hz]
                    # Compute tropo + iono delays
                    p_tropo_t3, p_iono_t3 = media_corrections.computed_rtlt_delays(
                        tt_et[i], str(target.spice_id), f_t3,
                        tropo_zenith_delay=zt, iono_zenith_delay=zi,
                    )  # [m]
                    p_tropo_t1, p_iono_t1 = media_corrections.computed_rtlt_delays(
                        tt_et[i] - rtlt[i], str(target.spice_id), f_t1,
                        tropo_zenith_delay=zt, iono_zenith_delay=zi,
                    )  # [m]
                    # NOTE: Sign of iono is negative for doppler, positive for sranging
                    p_total_s = MediaCorrections.path_delay_to_light_time(
                        p_tropo_t3 + p_tropo_t1 + p_iono_t3 + p_iono_t1
                    )  # Moyer 10-27, [s]
                    # Add delay into measurement
                    p_total_RU = p_total_s * RU[i] * f_t1  # Moyer 13-127
                    sranging_meas_list.append(sranging_meas + p_total_RU)
                    # Keep track of the media correction used
                    # .values because the media delays are unit-bearing now;
                    # ArrayWUnits refuses comparison against a bare number.
                    if (p_tropo_t3.values != 0.0) or (p_tropo_t1.values != 0.0):
                        used_tropo_flag[i] = 1
                    if (p_iono_t3.values != 0.0) or (p_iono_t1.values != 0.0):
                        used_iono_flag[i] = 1
                else:
                    sranging_meas_list.append(sranging_meas)

        # 7.4 Print which media corrections are being applied (tropo/iono) - for debugging purposes
        if media_corrections is not None:
            n_tropo = int(sum(used_tropo_flag))
            n_iono = int(sum(used_iono_flag))
            parts = []
            if n_tropo > 0:
                parts.append(f"tropo ({n_tropo}/{len(used_tropo_flag)} measurements)")
            if n_iono > 0:
                parts.append(f"iono ({n_iono}/{len(used_iono_flag)} measurements)")
            if Verbosity.resolve() >= Verbosity.FULL:
                print(f"  media corrections: {', '.join(parts)}")

        if uncovered:
            warnings.warn(
                f"SequentialRangingReal '{self.name}': {len(uncovered)} of "
                f"{len(rtlt)} round trips have no ramp record at their transmit "
                f"time (epoch indices {uncovered}); their computed range is NaN "
                f"and they are flagged as outliers. First: {first_gap}"
            )

        meas_awu = ArrayWUnits(sranging_meas_list, km / km)

        # Noise, for simulating observations. Predicted measurements for a
        # filter are computed with noisy=False and are left untouched.
        if noisy:
            meas_awu = meas_awu + ArrayWUnits(
                self._measurement_noise(meas_awu.units, len(sranging_meas_list)),
                meas_awu.units,
            )

        # Publish the endpoint cache for the analytical (Moyer) partials. Keyed by
        # the reception epochs so the partials can confirm the cache is current for
        # the epoch_array they are handed (see _cache_matches).
        self._last_gr = np.array(_gr_cache).reshape(-1, 2)  # GR (dn, up) per epoch [s]
        self._last_sc = np.array(_sc_cache)      # solar corona (dn+up) per epoch [s]
        self._last_rtlt = np.array(rtlt)         # round-trip light time per epoch [s]
        self._last_tt_et = np.array(tt_et)       # reception epoch t3 [ET s]
        self._last_f_t1 = np.array(_f_t1_cache)  # transmit frequency f_T(t1) [Hz]
        # Fingerprint of the reception epochs this cache was built for
        self._partials_cache_key = np.array(tt_et)

        return t1, t2, t3, ArrayWFrame(meas_awu, J2000)

    def _compute_partials(
        self,
        target: Spacecraft,
        epoch_array: EpochArray,
        frame: Frame = J2000,
    ) -> list[np.ndarray]:
        """
        Compute the sequential-ranging partials with the method chosen by
        ``partials_method``.

        Parameters
        ----------
        target : Spacecraft
            Spacecraft the ranging data tracks.
        epoch_array : EpochArray
            Measurement epochs.
        frame : Frame, optional
            Inertial frame the state partials are expressed in. Defaults to
            ``J2000``.

        Returns
        -------
        list of np.ndarray
            One partial row per epoch, with a column for each state component.

        Raises
        ------
        Measurement.SequencePartialsError
            If a sequence definition is set and ``partials_method`` is
            ``"fd"``, which builds every column from one state definition.
        ValueError
            If ``partials_method`` is not one of :attr:`PARTIALS_METHODS`. The
            constructor already rejects such a value, so this only fires when the
            attribute is set directly.

        Notes
        -----
        ``"analytical"`` (the default) calls :meth:`_compute_analytical_partials`
        and ``"fd"`` calls :meth:`_compute_partials_with_fd`.
        """

        method = self._partials_method
        if method == "fd" and self._sequence_definition is not None:
            raise Measurement.SequencePartialsError(
                f"{type(self).__name__} cannot finite-difference the partials "
                "across a mission sequence; use partials_method='analytical'."
            )
        if method == "fd":
            return self._compute_partials_with_fd(
                target, epoch_array, frame, bias_key="range_bias_RU"
            )
        if method == "analytical":
            return self._compute_analytical_partials(target, epoch_array, frame)
        # Unreachable via the constructor, which validates against
        # PARTIALS_METHODS. Guards against _partials_method being set
        # directly.
        raise ValueError(
            f"{type(self).__name__} has no implementation for "
            f"partials_method={method!r}. Supported: "
            f"{', '.join(type(self).PARTIALS_METHODS)}."
        )

    # ---------------------------------------------------------------------#
    # region   Analytical (Moyer) partials                                #
    # ---------------------------------------------------------------------#
    # Ported from giovanni_real_msr_experiments. These differentiate the same
    # light-time solution the forward model produces, reusing its cached
    # endpoints rather than re-solving, which is what makes them ~two orders of
    # magnitude cheaper than the finite-difference path.

    def _compute_h_tilde_pos_moyer(
        self,
        n_hat_down: np.ndarray,
        n_hat_up: np.ndarray,
        v_sc: np.ndarray,
        v_gs: np.ndarray,
        c: float,
        attitude_jacobian: np.ndarray = None,
    ) -> list:
        """
        Exact two-way range position partial at the spacecraft reflection time
        :math:`t_2`.

        Parameters
        ----------
        n_hat_down, n_hat_up : np.ndarray
            Unit vectors (3,) from the station to the spacecraft on the downleg and
            on the upleg.
        v_sc : np.ndarray
            Spacecraft velocity at :math:`t_2` in the light-time frame [km/s].
        v_gs : np.ndarray
            Station velocity at :math:`t_1` in the light-time frame [km/s].
        c : float
            Speed of light [km/s].
        attitude_jacobian : np.ndarray, optional
            :meth:`Measurement._antenna_offset_jacobian` at :math:`t_2`, shape
            (3, 6), when the phase-center offset rotates with an attitude that
            follows the spacecraft state. Defaults to None (no such offset).

        Returns
        -------
        list of float
            :math:`(c/2)\\, \\partial\\rho / \\partial\\mathbf{r}_{SC}(t_2)` [-]. The
            caller's scale factor :math:`2\\, RU\\, f_T(t_1) / c` completes the
            conversion to RU/km.

        Notes
        -----
        The range observable is :math:`F(t_1)\\, \\rho` with :math:`\\rho` the round-trip
        light time (Moyer eq. 13-128), so

        .. math::

            \\frac{\\partial\\rho_{RU}}{\\partial\\mathbf{r}(t_2)} = F(t_1)\\,
                \\frac{\\partial\\rho}{\\partial\\mathbf{r}_{SC}(t_2)}

        :math:`\\rho` is geometric in the reflection-time position of the phase
        center, :math:`\\mathbf{r}_{SC} + C\\,\\mathbf{p}_b`. With an attitude that
        follows the spacecraft state (``"nadirPointingSun"``) the offset moves
        with it, so the gradient :math:`\\mathbf{g}` becomes
        :math:`\\mathbf{g}\\,(I + J_r)`, :math:`J_r` the position block of
        ``attitude_jacobian``. The gradient of
        :meth:`Measurement.rtlt_grad_pos_exact` includes the :math:`v/c` corrections
        of Moyer eqs. 12-12 and 12-17, with the station velocity in the upleg
        denominator, :math:`\\dot{p}_{12} = \\hat{\\mathbf{r}}_{12} \\cdot \\mathbf{v}_{GS}`.

        References
        ----------
        .. [1] Moyer, T. D. (2000). *Formulation for Observed and Computed Values of
           Deep Space Network Data Types for Navigation*. JPL Monograph 2,
           eqs. 12-12, 12-17, 12-23 and 13-128.
        """
        grad = Measurement.rtlt_grad_pos_exact(n_hat_down, n_hat_up, v_sc, v_gs, c)
        # The phase center rides on a state-following attitude: g (I + J_r)
        if attitude_jacobian is not None:
            grad = grad + grad @ attitude_jacobian[:, 0:3]
        return list(grad * c / 2.0)

    def _compute_h_tilde_vel_moyer(
        self,
        n_hat_down: np.ndarray = None,
        n_hat_up: np.ndarray = None,
        v_sc: np.ndarray = None,
        v_gs: np.ndarray = None,
        c: float = None,
        attitude_jacobian: np.ndarray = None,
    ) -> list:
        """
        Velocity partial of the range at the reflection time :math:`t_2`.

        Parameters
        ----------
        n_hat_down, n_hat_up, v_sc, v_gs, c
            As in :meth:`_compute_h_tilde_pos_moyer`; used only with
            ``attitude_jacobian``. Default to None.
        attitude_jacobian : np.ndarray, optional
            :meth:`Measurement._antenna_offset_jacobian` at :math:`t_2`, shape
            (3, 6). Defaults to None, for which the partial is zero.

        Returns
        -------
        list of float
            :math:`(c/2)\\, \\mathbf{g}\\, J_v` [-], with :math:`J_v` the velocity
            block of ``attitude_jacobian``, or ``[0.0, 0.0, 0.0]`` without it.

        Notes
        -----
        A round-trip light time depends only on the position of the phase center
        at :math:`t_2`, not on its velocity (Moyer eq. 12-23). The center of
        mass gives no velocity term; the phase-center offset does when the
        attitude is built from the spacecraft velocity (``"nadirPointingSun"``),
        since :math:`C\\,\\mathbf{p}_b` then moves with it. The velocity sensitivity at
        the filter epoch comes from the STM mapping the filter applies downstream,

        .. math::

            H_{k,0} = \\left[ \\frac{\\partial\\rho}{\\partial\\mathbf{r}}, \\mathbf{0} \\right]
                \\Phi(t_0, t_2)

        so a center-of-mass velocity term here would count that mapping twice;
        the attitude term is a direct dependence the STM does not hold.
        """
        # Center of mass only: the light time does not see the velocity
        if attitude_jacobian is None:
            return [0.0, 0.0, 0.0]
        # The attitude turns the offset with the velocity: g J_v
        grad = Measurement.rtlt_grad_pos_exact(n_hat_down, n_hat_up, v_sc, v_gs, c)
        return list(grad @ attitude_jacobian[:, 3:6] * c / 2.0)

    def _compute_analytical_partials(
        self, target: Spacecraft, epoch_array: EpochArray, frame: Frame = J2000
    ) -> np.ndarray:
        """
        Assemble the analytical H-tilde rows for this ranging model.

        Groups together the different components of the measurement partials in
        the global H-tilde, one row per epoch, ordered by state component. The
        light-time geometry is evaluated on both legs, so the partials follow the
        Moyer formulation rather than an instantaneous approximation.

        Parameters
        ----------
        target : Spacecraft
            Target spacecraft the observable is computed to.
        epoch_array : EpochArray
            Epochs at which the partials are evaluated. These are the receive
            times ``t3``; the spacecraft transponding time ``t2`` and the station
            uplink transmit time ``t1`` are recovered from the light-time
            solution.
        frame : Frame, optional
            Reference frame in which the partials are expressed. Defaults to
            ``J2000``.

        Returns
        -------
        list
            One H-tilde row per epoch, holding the measurement partials by
            state component.

        Raises
        ------
        Measurement.MissingPassIndexError
            If the state holds a stacked per-pass ``range_bias_RU`` for this
            station (dimension > 1) and no epoch-to-pass mapping is set.

        Notes
        -----
        The light-time cache is populated on demand through
        :meth:`_ensure_partials_cache`, which runs the forward model when the
        cached RTLT, delays and transmit frequencies do not match
        ``epoch_array``.

        Each row is converted to Range Units with the per-epoch factor
        :math:`2\\,RU\\,f_{T_1} / c` (Moyer 13-128), since the range observable
        is :math:`\\rho_{RU} = RU \\int f_T\\,dt`.

        With a sequence definition each row takes the state definition of the
        leg holding its epoch (see :meth:`_use_leg_state_definition`), so rows
        of different legs can differ in width.
        """

        # Ensure the light-time cache (RTLT, GR/SC delays, transmit freqs) is current
        # for these epochs — transparently runs the forward model on a cache miss.
        self._ensure_partials_cache(target, epoch_array, frame)

        partials_list = []
        c_val = constants.c.values  # km/s
        state_allowed = StateDefinition._generate_allowed_state_dictionary()
        # The station the forward model ranged from: the kernel station plus
        # every estimated and attached correction (ITRF93).
        station_correction = self._itrf_station_correction()

        for i, epoch in enumerate(epoch_array):
            # In a sequence each row takes the state definition of its leg
            self._use_leg_state_definition(epoch)

            # ------------------------------------------------------------------ #
            # Downlink leg: LT-corrected (SC at transmit time t2, GS at t3)     #
            # ------------------------------------------------------------------ #
            rel_down = SpiceManager.get_state(
                trgt_bdy=target.name,
                epoch_time=epoch.et,
                reference_frame=frame.name,
                obsvr_bdy=self.instrument.name,
                aberration_correction="LT",
            )

            # Move the station where the forward model put it
            if station_correction is not None:
                t3_et = float(epoch.et)
                delta_in_frame = SpiceManager.get_xfrm(
                    frame_from="ITRF93", frame_to=frame.name, epoch=t3_et
                ) @ station_correction(t3_et)[:3]
                rel_down = ArrayWUnits(
                    np.hstack([
                        rel_down[0:3].values - delta_in_frame,
                        rel_down[3:6].values,
                    ]),
                    rel_down.units,
                )

            rho_down = float(rel_down[0:3].norm().values)
            n_hat_down = rel_down[0:3].values / rho_down

            # ------------------------------------------------------------------ #
            # Uplink leg: GS as seen from SC at t2, LT-corrected.               #
            # spkezr(GS, t2, 'LT', SC) → r_gs(t1) − r_sc(t2).                  #
            # Negate to get GS→SC direction (same convention as downlink).       #
            # ------------------------------------------------------------------ #
            t2 = epoch.et - rho_down / c_val
            rel_up_rev = SpiceManager.get_state(
                trgt_bdy=self.instrument.name,
                epoch_time=t2,
                reference_frame=frame.name,
                obsvr_bdy=target.name,
                aberration_correction="LT",
            )
            rho_up = float(rel_up_rev[0:3].norm().values)
            n_hat_up = -rel_up_rev[0:3].values / rho_up  # negate: SC→GS → GS→SC

            # Transmitter velocities of Moyer 8-60, in the light-time frame: the
            # SC at t2 on the downleg, the station at t1 on the upleg. The
            # LT-corrected state above carries the SC velocity relative to the
            # station, which is off by the station's own ~30 km/s and left the
            # position row ~1e-4 relative short of the forward model.
            v_sc_t2 = self._light_time_velocity(target.name, t2, frame.name)
            v_gs_t1 = self._light_time_velocity(
                self.instrument.name, t2 - rho_up / c_val, frame.name
            )

            # Derivative of the phase-center offset by the spacecraft state at
            # t2, None unless the attitude follows that state (nadirPointingSun)
            attitude_jacobian = self._antenna_offset_jacobian(
                target, float(np.asarray(t2).reshape(-1)[0]), frame.name)
            # Light-time geometry the two state helpers share
            geometry = (n_hat_down, n_hat_up, v_sc_t2, v_gs_t1, c_val)

            # Stack h_tilde based on StateVector components
            h_tilde = []
            target_sid = getattr(target, "spice_id", None)

            if self._state_definition is None:
                h_tilde.extend(self._compute_h_tilde_pos_moyer(
                    *geometry, attitude_jacobian=attitude_jacobian))
                h_tilde.extend(self._compute_h_tilde_vel_moyer(
                    *geometry, attitude_jacobian=attitude_jacobian))
            else:
                for component_def in self._state_definition:
                    component = component_def[0]
                    comp_body = component_def[4] if len(component_def) > 4 else None
                    comp_body_sid = getattr(comp_body, "spice_id", None)

                    if state_allowed["position"][2].match(component):
                        if comp_body_sid == target_sid:
                            h_tilde.extend(self._compute_h_tilde_pos_moyer(
                                *geometry, attitude_jacobian=attitude_jacobian))
                        else:
                            h_tilde.extend([0.0] * 3)

                    elif state_allowed["velocity"][2].match(component):
                        # Zero at t2 for the center of mass (ρ is geometric in
                        # position); the filter's Φ(t0,t2) produces the
                        # epoch-velocity sensitivity. A nadirPointingSun attitude
                        # turns the target's phase-center offset with its
                        # velocity, which adds g J_v.
                        h_tilde.extend(self._compute_h_tilde_vel_moyer(
                            *geometry,
                            attitude_jacobian=(attitude_jacobian
                                               if comp_body_sid == target_sid else None)))

                    elif state_allowed["eta_srp"][2].match(component):
                        # No direct sensitivity: SRP moves the light time only through
                        # the trajectory, which the filter maps through the STM.
                        h_tilde.extend([0.0])

                    elif self._is_station_parameter(component):
                        # Location (Cartesian or cylindrical), orientation, EOP
                        # and Love/Shida numbers move the station inside the
                        # light-time solution, at t1 and t3, so each end carries
                        # its own Jacobian, Moyer 12-12/12-17 weight and ET - TAI
                        # change. rtlt_parts[10] stays zero: adding it as well
                        # would double-count the geometric term.
                        t3 = float(self._last_tt_et[i])
                        t1 = t3 - float(self._last_rtlt[i])
                        row = self._rtlt_station_row(
                            component_def, t3, t1, n_hat_down, n_hat_up,
                            v_sc_t2, v_gs_t1, frame.name, c_val)
                        # ρ_km = c·ρ/2 ⇒ pre-scale ×c/2; trailing scale_fac=2·RU·f_T1/c → RU
                        h_tilde.extend(list(row * c_val / 2.0))

                    elif "range_bias_RU" in state_allowed and state_allowed["range_bias_RU"][
                        2
                    ].match(component):
                        # ρ_RU = ρ_RU_geom + bias_RU  ⇒  ∂ρ_RU/∂bias = 1 for THIS station,
                        # in the slot of the epoch's pass for one bias per pass.
                        # Stored pre-scaled (×1/scale_fac_i) so the trailing per-epoch
                        # scale_fac_i = 2·RU·f_T1/c yields exactly 1.
                        bias_partials = self._bias_partials(
                            component, component_def[1], comp_body, epoch,
                            self._MEAS_UNITS
                        )
                        if any(bias_partials):
                            aux_dict = self._aux
                            idx = min(i, aux_dict.n_obs - 1)
                            RU_i = float(aux_dict.RU[idx])
                            f_t1_i = float(self._last_f_t1[i])
                            scale_fac_i = 2.0 * RU_i * f_t1_i / c_val
                            bias_partials = [p / scale_fac_i for p in bias_partials]
                        h_tilde.extend(bias_partials)

                    elif state_allowed["dv_man"][2].match(component):
                        # "dv_man" regex already matches dv_man, dv_man1, dv_man2, ...
                        # No direct sensitivity: the maneuver moves the light time only
                        # through the trajectory, which the filter maps through the STM.
                        h_tilde.extend([0.0] * 3)
                    # ---------------------------------------------------- #
                    # Moyer correction partials (Ch. 10 + Eq. 13-127)       #
                    # ---------------------------------------------------- #
                    elif state_allowed["gamma_rel"][2].match(component):
                        # ∂ρ_RU/∂γ = F[t1]·∂ρ/∂γ, with each leg's RLT/(1+γ) weighted
                        # by its Moyer 12-12/12-17 factor, since the Shapiro delay sits
                        # inside the light-time solution and moves t2 and t1, plus the
                        # γ in the eq. 4-10 space-time transform of the station
                        # (barycentric) or spacecraft (geocentric). [Moyer 8-55, 13-128]
                        # Pre-scale (c/2)·∂ρ/∂γ matches the geometric pos/vel convention
                        # so the trailing scale_fac (= 2·RU·f_T1/c) recovers RU.
                        gamma = self._gamma_rel()  # what the light time used
                        w_dn, w_up = Measurement.rtlt_leg_weights(
                            n_hat_down, n_hat_up, v_sc_t2, v_gs_t1, c_val
                        )
                        gr_dn, gr_up = self._last_gr[i]
                        drho_dgamma = (w_dn * gr_dn + w_up * gr_up) / (1.0 + gamma)  # [s]
                        t3 = float(self._last_tt_et[i])
                        t1 = t3 - float(self._last_rtlt[i])
                        g_sc = Measurement.rtlt_grad_pos_exact(
                            n_hat_down, n_hat_up, v_sc_t2, v_gs_t1, c_val
                        )
                        g3, g1 = Measurement.rtlt_grad_station_exact(
                            n_hat_down, n_hat_up, v_sc_t2, v_gs_t1, c_val
                        )
                        drho_dgamma += (
                            g_sc @ self._gamma_position_shift(target.name, t2, frame.name)
                            + g3 @ self._gamma_position_shift(self.instrument.name, t3, frame.name)
                            + g1 @ self._gamma_position_shift(self.instrument.name, t1, frame.name)
                        )
                        h_tilde.extend([drho_dgamma * c_val / 2.0])

                    elif state_allowed["solar_corona_scale"][2].match(component):
                        # ∂ρ_RU/∂κ_SC = F[t1]·∆SC,  SC is part of ρ (Moyer 10-76, 13-128).
                        drho_dkappa = float(self._last_sc[i])  # [s]
                        h_tilde.extend([drho_dkappa * c_val / 2.0])

                    elif self._is_media_parameter(component):
                        # ∂ρ_RU/∂ρ_z = RU·f_T1/c·(m(E_t3, f_T3) + m(E_t1, f_T1)): the
                        # zenith delay is mapped on each leg at its own elevation
                        # and, for the ionosphere, its own frequency (Moyer 10-11,
                        # 10-27, 13-127). Positive for ranging, as in the forward model.
                        parameter = next((p for p in self._media_parameters()
                                          if p["name"] == component), None)
                        if self._media_corrections is None or parameter is None:
                            h_tilde.extend([0.0] * component_def[1])
                        else:
                            aux_dict = self._aux
                            idx = min(i, aux_dict.n_obs - 1)
                            RU_i = float(aux_dict.RU[idx])
                            f_t1_i = float(self._last_f_t1[i])
                            M2_i = float(aux_dict.M2_num[idx]) / float(aux_dict.M2_den[idx])
                            f_t3_i = f_t1_i * M2_i
                            t3 = float(self._last_tt_et[i])
                            t1 = t3 - float(self._last_rtlt[i])
                            column = 0 if parameter["kind"] == "tropo_zenith_delay" else 1
                            a3 = self._media_corrections.zenith_delay_partials(
                                t3, str(target.spice_id), f_t3_i)[column]
                            a1 = self._media_corrections.zenith_delay_partials(
                                t1, str(target.spice_id), f_t1_i)[column]
                            c_m_per_s = float(c_val) * constants.km_to_m
                            # Already in RU: divide by scale_fac_i like the bias row.
                            scale_fac_i = 2.0 * RU_i * f_t1_i / c_val
                            h_tilde.extend(list(RU_i * f_t1_i / c_m_per_s * (a3 + a1)
                                                * parameter["scale"] / scale_fac_i))

                    elif self._electronic_delay_kind(component) is not None:
                        # ∂ρ/∂τ = 1 for the station's delay at t1 or t3 and the
                        # spacecraft's at t2 (Moyer 11-7); pre-scaled by c/2 like
                        # the light-time rows, so scale_fac gives RU·f_T1.
                        h_tilde.extend([c_val / 2.0 * self._electronic_delay_partial(
                            component, comp_body, target)])

                    elif state_allowed["antenna_phase_center_offset"][2].match(component):
                        # The offset moves the spacecraft end by C(t2) p_b, so
                        # the row is the position gradient times C(t2);
                        # pre-scaled by c/2 like the position rows.
                        g_sc = Measurement.rtlt_grad_pos_exact(
                            n_hat_down, n_hat_up, v_sc_t2, v_gs_t1, c_val)
                        h_tilde.extend(list(self._antenna_offset_partial(
                            component, comp_body, target, g_sc,
                            float(np.asarray(t2).reshape(-1)[0]), frame.name) * c_val / 2.0))

                    elif state_allowed["gs_axis_offset"][2].match(component):
                        # ∂ρ/∂b = -(f3 + f1)/c, the sines of the ray-to-axis
                        # angles at reception and transmission (Moyer ch. 10);
                        # pre-scaled by c/2 like the light-time rows.
                        t3 = float(self._last_tt_et[i])
                        t1 = t3 - float(self._last_rtlt[i])
                        h_tilde.extend([self._axis_offset_partial(
                            component, comp_body, t3, t1, n_hat_down, n_hat_up,
                            frame.name, c_val) * c_val / 2.0])

                    else:
                        h_tilde.extend([0.0 for _ in range(component_def[1])])

            partials_list.append(h_tilde)
            #
        #
        # Per-epoch scale factor F[t1] = RU·f_T1 mapping the (c/2)-pre-scaled
        # light-time partials to Range Units (Moyer 13-128): the range observable
        # is ρ_RU = RU·∫f_T dt, so ∂ρ_RU/∂x = RU·f_T1·∂ρ/∂x and, since each
        # h_tilde entry is (c/2)·∂ρ/∂x, the trailing factor is scale_fac = 2·RU·f_T1/c.
        # (The previous constant 1000/RU assumed f_T1 = 500·c/RU², a ~4% approximation.)
        RU_arr = self._aux.RU
        out = []
        for ii in range(len(partials_list)):
            RU_i = float(RU_arr[min(ii, len(RU_arr) - 1)])
            f_t1_i = float(self._last_f_t1[ii])
            scale_fac_i = 2.0 * RU_i * f_t1_i / c_val
            out.append(scale_fac_i * np.array(partials_list[ii]))
        return out

    # endregion Analytical (Moyer) partials #
    # ---------------------------------------------------------------------#

    def _fd_difference(self, meas_pert: np.ndarray, meas_nom: np.ndarray) -> np.ndarray:
        """
        Difference a perturbed and a nominal range for finite differences.

        Parameters
        ----------
        meas_pert : np.ndarray
            Perturbed noise-free measurements (N,) [RU].
        meas_nom : np.ndarray
            Nominal noise-free measurements (N,) [RU].

        Returns
        -------
        np.ndarray
            ``meas_pert - meas_nom`` wrapped into :math:`[-M/2, M/2)`.

        Notes
        -----
        The observable is a phase modulo the range ambiguity :math:`M`, so a
        perturbed value that wraps past :math:`M` would otherwise difference to
        about :math:`-M`. See :meth:`_wrap_to_modulo`.
        """
        return self._wrap_to_modulo(meas_pert - meas_nom)

    def residuals(
        self, observed_meas: ArrayWFrame, computed_meas: ArrayWFrame
    ) -> ArrayWFrame:
        """
        Generates the sequential ranging residuals, wrapped to the range ambiguity.

        Parameters
        ----------
        observed_meas : ArrayWFrame
            The observed measurements values (O) [RU].

        computed_meas : ArrayWFrame
            The computed measurements values (C) [RU].

        Returns
        -------
        residuals : ArrayWFrame
            AWF with the residual O-C wrapped into :math:`[-M/2, M/2)`.

        Notes
        -----
        Both O and C are reported modulo :math:`M`, and C carries the bias and
        media terms added after the modulo, so a plain O-C lands anywhere in
        :math:`(-M, M)`: a point whose O and C sit on opposite sides of a wrap
        jumps by a whole modulus, which is frequent with a small :math:`M`. The
        residual is the difference closest to zero, see :meth:`_wrap_to_modulo`.
        """
        residuals_AWF = super().residuals(observed_meas, computed_meas)
        wrapped = self._wrap_to_modulo(residuals_AWF.quantity.values)
        return ArrayWFrame(wrapped, residuals_AWF.quantity.units, residuals_AWF.frame)

    def _wrap_to_modulo(self, delta: np.ndarray) -> np.ndarray:
        """
        Wrap a difference of two ranges into :math:`[-M/2, M/2)`.

        Parameters
        ----------
        delta : np.ndarray
            Differences of two sequential ranging observables (N,) [RU].

        Returns
        -------
        np.ndarray
            ``delta`` less the whole number of moduli :math:`M` closest to it,
            with :math:`M` taken per epoch from the aux data.

        Notes
        -----
        The whole cycles are removed from the difference itself: shifting by
        :math:`M/2` before the modulo would round the difference to the spacing
        of :math:`M/2`, 8192 RU for :math:`M = 10^{20}`.
        """
        delta = np.asarray(delta, dtype=float)
        M = self._aux_per_epoch(delta.size).M
        return delta - M * np.floor(delta / M + 0.5)

    def default_seqranging_aux(
        self,
        tstart: EpochArray,
        tend: EpochArray,
        N: int = 1,
        ramp_margin: float = None,
        n_ramp: int = None,
        band: str = "X",
    ) -> SequentialRangingAux:
        """
        Default aux data for synthetic sequential ranging.

        The simulated values are this model's radiometric defaults:
        :attr:`dsn_bands`, :attr:`range_modulo`, :attr:`ranging_type`,
        :attr:`ranging_version`, :attr:`ramp_rate`, :attr:`ramp_type`,
        :attr:`transponder_delay`, :attr:`rcv_time_tag_delay`,
        :attr:`ul_station_cal` and :attr:`dl_station_cal`. Set them on the model
        before calling to change the simulated data.

        Parameters
        ----------
        tstart, tend : EpochArray
            Span the simulated observations cover.
        N : int, optional
            Number of observations. Every per-observation entry is this long,
            including year/doy/sec. Defaults to ``1``.
        ramp_margin : float, optional
            Seconds the ramp grid extends beyond the span at each end. Defaults to
            :attr:`ramp_margin`. The ramp grid runs wider than the
            observation span because the ramp is queried at the uplink transmit
            time, one round-trip light time before the first time tag.
        n_ramp : int, optional
            Number of ramp-table entries. Defaults to :attr:`ramp_entries`.
        band : str, optional
            A key of :attr:`dsn_bands`, ``"X"`` or ``"S"`` by default
            (case-insensitive), resolved by :meth:`Measurement._resolve_dsn_band`. It sets the uplink frequency,
            turnaround ratio, exciter scalar and range unit. Defaults to ``"X"``.

        Returns
        -------
        SequentialRangingAux
            Aux data needed for computing measurements, checked to cover every
            observation's uplink. Every per-observation array is ``N`` long and
            every ramp array is ``n_ramp`` long; see
            :meth:`Measurement._default_aux_grids` and
            :meth:`SequentialRangingAux.defaults`.
        """
        obs, ramp = self._default_aux_grids(
            tstart, tend, N, ramp_margin=ramp_margin, n_ramp=n_ramp
        )
        return SequentialRangingAux.defaults(
            obs, ramp, self._resolve_dsn_band(band),
            range_modulo=self._range_modulo,
            ranging_type=self._ranging_type,
            ranging_version=self._ranging_version,
            ramp_rate=self._ramp_rate,
            ramp_type=self._ramp_type,
            transponder_delay=self._transponder_delay,
            rcv_time_tag_delay=self._rcv_time_tag_delay,
            ul_station_cal=self._ul_station_cal,
            dl_station_cal=self._dl_station_cal,
        )

    def _write_aux_data(self, dict_DB, dict_meas, rows=None):
        """
        Add this model's auxiliary data to a file being written.

        Called by :meth:`~scarabaeus.Measurement.write_observed_measurements`
        once it has built the measurement block, to fill in the fields that are
        specific to sequential ranging. Everything written comes from the
        model's :attr:`aux`, read either by ``_read_aux`` from a real pass or
        built by
        :meth:`~scarabaeus.SequentialRangingReal.default_seqranging_aux` for a
        simulated one, and is laid out by
        :meth:`SequentialRangingAux.write_trk234`.

        Both arguments are modified in place.

        Parameters
        ----------
        dict_DB : dict
            The top-level file dictionary. Gains an ``"aux_SFDU_9"`` entry
            holding the uplink ramp table, which is one row per ramp segment
            rather than one per observation and so cannot live in the
            measurement block, with the year of each record when the aux data
            has ``ramp_year``.
        dict_meas : dict
            The measurement block, one value per observation. Gains the ranging
            configuration (modulo, transponder turnaround ratio, type, version),
            the station delays and calibrations, the uplink frequency, the
            exciter scalars, the spacecraft transponder delay and the outlier
            flags.
        rows : numpy.ndarray of int, optional
            Which of the epochs the model was evaluated at the block holds,
            when it holds only some (one pass of a file per pass): the aux
            values of those rows are written, and the whole ramp table. None
            for all of them.

        Raises
        ------
        TypeError
            If the model has no auxiliary data, via
            :meth:`~scarabaeus.Measurement.validate_aux`. Raised here rather
            than surfacing as a less obvious error from the first field read.

        Notes
        -----
        Every column added here has to be as long as the set of epochs being
        simulated, or
        :meth:`~scarabaeus.Measurement.write_observed_measurements` refuses to
        write the file. The auxiliary data describes whichever observations it
        was built for, which need not be the ones being written.

        Two fields are handled specially (see
        :meth:`SequentialRangingAux.write_trk234`): the time columns are left
        as the caller wrote them, and the outlier flags are the aux data's,
        which hold the pass's one flag array, only when it describes these
        same observations.
        """
        # Reported here rather than as 'NoneType has no attribute' from the
        # first field read.
        Measurement.validate_aux(self._aux, label=self.name)
        self._aux_for_rows(rows).write_trk234(dict_DB, dict_meas)

    def _flag_invalid_rows(self, meas_values, meas_outliers, aux_dict):
        """Outlier flags with the rows whose range is not a phase in :math:`[0, M)`
        set to 1.

        DSN files open a pass with placeholder rows (range -1, logged while the
        ranging components are acquired) that carry no outlier flag.

        Parameters
        ----------
        meas_values : np.ndarray
            The observed ranges as read, one per row [RU].
        meas_outliers : np.ndarray
            The outlier flags so far, 1 = reject.
        aux_dict : SequentialRangingAux
            The model's auxiliary data; its ``M`` field is the range ambiguity of
            each row.

        Returns
        -------
        np.ndarray
            A copy of ``meas_outliers`` with the invalid rows set to 1.
        """
        M = np.asarray(aux_dict.M, dtype=float)
        valid = (meas_values >= 0.0) & (meas_values < M)
        flags = np.array(meas_outliers)
        flags[~valid] = 1
        return flags

    def _offset_observations(self, values, offsets, aux_dict):
        """Observed ranges with outlier offsets applied, wrapped into :math:`[0, M)`.

        Called by :meth:`~scarabaeus.Measurement.add_outliers`. A sequential
        range is a phase, so an offset range is reduced modulo the ambiguity
        :math:`M` of its row; the rows not offset are returned as they are.

        Parameters
        ----------
        values : np.ndarray
            The observed ranges, shape ``(n_rows, 1)`` [RU].
        offsets : np.ndarray
            The offsets, zero on untouched rows, same shape [RU].
        aux_dict : SequentialRangingAux
            The model's auxiliary data; its ``M`` field is the range ambiguity
            of each row.

        Returns
        -------
        np.ndarray
            The offset ranges, each in :math:`[0, M)` of its row.

        Raises
        ------
        MeasurementOutliers.AliasedOffsetError
            If an offset is :math:`M/2` or more in size. The residual is
            wrapped into :math:`[-M/2, M/2)` (:meth:`_wrap_to_modulo`), so
            such an offset would reach the filter as a different one.
        """
        n_rows = values.shape[0]
        M = np.broadcast_to(np.asarray(aux_dict.M, dtype=float), (n_rows,))
        offset = offsets[:, 0]
        aliased = np.abs(offset) >= M / 2.0
        if np.any(aliased):
            rows = np.flatnonzero(aliased)
            raise MeasurementOutliers.AliasedOffsetError(
                f"'{self.name}': {rows.size} outlier offset(s) reach half the "
                f"range ambiguity M (rows {rows[:10].tolist()}, largest "
                f"|offset| / M = {float(np.max(np.abs(offset[rows]) / M[rows])):.3g}), "
                "so they would wrap to a different residual. Lower the n_sigma "
                "of the outliers."
            )
        shifted = np.array(values, dtype=float)
        hit = offset != 0.0
        shifted[hit, 0] = np.mod(values[hit, 0] + offset[hit], M[hit])
        return shifted

    def _read_aux(self, trk_data, meas_name, sc_transponder_delay_RU=0.0,
                  band: str = "X"):
        """
        Collect the auxiliary data a sequential-ranging pass needs.

        Called by :meth:`~scarabaeus.Measurement.observed_measurements` on an
        already-loaded tracking file. The returned
        :class:`SequentialRangingAux` is both handed back as
        ``ObsData.aux_dict`` and installed on the model as its :attr:`aux`,
        which is what the forward model reads, so the two are one object.

        The observable cannot be reconstructed from the observations alone: the
        range unit, the transponder turnaround ratio, the station delays and
        the uplink ramp table are all needed to form a computed range, and all
        of them live in the file alongside the measurements.

        Parameters
        ----------
        trk_data : dict
            A loaded tracking-data file. Each quantity is read from the block
            named by *meas_name* when it is there, and otherwise from the
            auxiliary SFDU record that carries it (see
            :meth:`SequentialRangingAux.from_trk234`): ``"aux_SFDU_7"``
            for the ranging modulo and type, ``"aux_SFDU_16"`` for the
            transponder turnaround ratio, ``"aux_SFDU_2"`` and
            ``"aux_SFDU_3"`` for the zenith height corrections and time-tag
            delays, and ``"aux_SFDU_9"`` for the uplink ramp table.
        meas_name : str
            Key of the sequential-ranging measurement block, normally
            ``"2W_sranging"``.
        sc_transponder_delay_RU : float, optional
            The spacecraft transponder delay in range units. Defaults to
            ``0.0``, which takes the delay a file written by scb carries, or no
            delay when it has none. The TRK-2-34 ``scft_transpd_delay`` of a
            DSN file is not applied: the DSN has already taken it out of the
            range observable (TRK-2-34 Note 76).
        band : str, optional
            DSN band whose reference frequency converts the transponder delay
            to seconds, and whose range unit stands in when the file has no
            exciter scalars. Defaults to ``"X"``.

        Returns
        -------
        SequentialRangingAux
            The auxiliary data: the ranging configuration and per-observation
            time tags, the station and spacecraft delays, and the uplink ramp
            table from ``"aux_SFDU_9"``. The ramp entries are one per segment;
            everything else is one per observation.

        Raises
        ------
        Measurement.AuxDataError
            If a required field is in no block, the ramp table is missing, the
            transponder delay varies within the pass, or the per-observation
            fields or the ramp table are not each consistent in length (see
            :meth:`SequentialRangingAux.from_trk234`).
        ValueError
            If *band* is not one of the supported letters.

        Notes
        -----
        Each SFDU record of a TRK-2-34 file has its own cadence and time tags,
        so its rows do not correspond to the ranging rows. Every value that is
        not in the ranging block itself is therefore sampled at the ranging
        epochs by time tag, taking the entry in force at each (see
        :meth:`~scarabaeus.Measurement.align_aux_to_epochs`).

        The range unit ``"RU"`` is formed per observation from the exciter
        scalars recorded in the file (``16 * num / den``), so a pass in any
        band converts correctly; only a file without exciter scalars falls
        back to the range unit of *band*. See
        :meth:`~scarabaeus.Measurement.transponder_delay_seconds` for the
        transponder delay conversion.
        """
        return SequentialRangingAux.from_trk234(
            trk_data, meas_name, band_spec=self._resolve_dsn_band(band),
            sc_transponder_delay_RU=sc_transponder_delay_RU,
        )
