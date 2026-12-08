# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import warnings

import scarabaeus.utils.NumpyWrapper as np
from scarabaeus import constants
from scarabaeus.measurements.RampTableManager import RampTableManager


class TrackingAux:
    """Validated auxiliary data of a real radiometric pass.

    The data describe two grids: one value per observation (the uplink
    frequency, the turnaround ratio, the delays and calibrations, the outlier
    flags and the time tags) and one entry per ramp-table segment. Each field
    is an attribute named as in TRK-2-34 [1]_ where the two agree, and every
    check is made at construction:

    * every per-observation field has the same length ``N``; a single value
      applies to every observation and is broadcast;
    * every ramp field has the same length, at least one;
    * every value is numeric, held as a float array, or an integer array for
      the counts and codes (year, day of year, ramp type, flags);
    * the ramp table starts early enough to cover each observation's window
      and the round-trip light time, when the time tags are given.

    Every error names the field at fault. The arrays are read-only except the
    outlier flags, which are the one flag array of the pass:
    ``ObsData.meas_outliers`` is this same array once
    :meth:`Measurement.observed_measurements` has read it, and
    :meth:`MeasurementSpec.flag` writes it there.

    Use a subclass: :class:`DopplerAux` or :class:`SequentialRangingAux`.

    Parameters
    ----------
    light_time : float, optional
        Round-trip light time [s] the ramp table must cover besides the
        observation window, for the coverage check. Defaults to ``0.0``.
    check_coverage : bool, optional
        Whether to check the ramp table covers the observations. Defaults to
        True; it needs the observation time tags ``doy`` and ``sec``.
    **fields
        The fields of the subclass, by name (see :attr:`fields`). ``None`` is
        the same as leaving a field out.

    Raises
    ------
    TrackingAux.AuxDataError
        If a field is unknown, missing, not numeric, of the wrong length, not
        integral where it has to be, or if the ramp table does not cover the
        observations.

    References
    ----------
    .. [1] "TRK-2-34, DSN Tracking System Data Archival Format", DSN No.
       820-013, TRK-2-34, Rev. N.
    """

    class AuxDataError(ValueError):
        """Auxiliary data that cannot describe the observations.

        Raised when a field is missing, unknown, not numeric or of the wrong
        length, when the ramp table does not cover the observations, or when a
        tracking file lacks a field the model needs.
        """

    RAMP_FIELDS = ("ramp_sec", "ramp_day", "ramp_freq", "ramp_rate", "ramp_type")
    """Fields of the ramp table: start second of day, day of year, frequency,
    rate and type of each ramp segment."""

    RAMP_YEAR_FIELD = "ramp_year"
    """Year of each ramp segment. Optional: a table without it is taken to lie
    in the year of the observations."""

    TIME_TAG_FIELDS = ("year", "doy", "sec")
    """Time tags of the observations, as the measurement record gives them."""

    TRANSPONDER_DELAY_FIELD = "sc_transponder_delay_RU"
    """Measurement-record field of a file written by :meth:`write_trk234` that
    holds the spacecraft transponder delay the light time takes [RU], one value
    per row. Not a TRK-2-34 field: the TRK-2-34 ``scft_transpd_delay`` [s] is
    the delay the DSN has already taken out of the range observable (Notes 72
    and 76), so it is never applied (:meth:`_read_dsn_fields`)."""

    UPLINK_RECORD = "2W_sranging"
    """Record of a tracking file the uplink frequency, the station calibrations
    and the exciter scalars are read from when neither the measurement record
    nor ``"aux_SFDU_7"`` has them. A real TRK-2-34 pass also keeps them in its
    ranging records, and a Doppler file written before
    :meth:`DopplerAux.write_trk234` moved them to ``"aux_SFDU_7"`` holds them
    in a block of this name."""

    _SCALAR_FIELDS = ("scft_transpd_delay", "scft_transpd_delay_s")
    _PER_OBS_REQUIRED = (
        "ul_freq", "ul_stn_cal", "dl_stn_cal", "ul_zheight_corr",
        "dl_zheight_corr", "transmit_time_tag_delay", "rcv_time_tag_delay",
        "M2_num", "M2_den",
    )
    _PER_OBS_OPTIONAL = ("array_delay", "exc_scalar_num", "exc_scalar_den")
    _INTEGER_FIELDS = frozenset({
        "year", "doy", "ramp_year", "ramp_day", "ramp_type", "outlier_flag",
        "rng_type", "version_num", "prdx_mode", "ul_prdx_stn", "vld_dop_mode",
        "vld_ul_stn", "vld_scft_coh", "dl_dss_id",
    })
    # Per class: extra per-observation fields, required and optional
    _OWN_REQUIRED = ()
    _OWN_OPTIONAL = ()
    # Former dictionary key -> field
    _LEGACY_NAMES = {}
    # TRK-2-34 measurement-record field -> field, where the names differ
    _RECORD_FIELDS = {}

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------
    @classmethod
    def _required_per_obs(cls):
        return cls._PER_OBS_REQUIRED + cls._OWN_REQUIRED

    @classmethod
    def _optional_per_obs(cls):
        return (cls._PER_OBS_OPTIONAL + cls._OWN_OPTIONAL
                + cls.TIME_TAG_FIELDS + ("outlier_flag",))

    @classmethod
    def _per_obs_fields(cls):
        return cls._required_per_obs() + cls._optional_per_obs()

    @classmethod
    def _ramp_fields(cls):
        return cls.RAMP_FIELDS + (cls.RAMP_YEAR_FIELD,)

    @classmethod
    def fields(cls) -> tuple:
        """Every field of this kind of aux data, required and optional.

        Returns
        -------
        tuple of str
            Per-observation fields, then the transponder delays, then the ramp
            table.
        """
        return cls._per_obs_fields() + cls._SCALAR_FIELDS + cls._ramp_fields()

    @classmethod
    def required_fields(cls) -> tuple:
        """The fields every instance has.

        Returns
        -------
        tuple of str
            The required per-observation fields, the transponder delays and
            the ramp table without its years.
        """
        return cls._required_per_obs() + cls._SCALAR_FIELDS + cls.RAMP_FIELDS

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, *, light_time=0.0, check_coverage=True, **fields):
        cls = type(self)
        if cls is TrackingAux:
            raise TypeError(
                "TrackingAux is abstract: build a DopplerAux or a "
                "SequentialRangingAux."
            )
        known = cls.fields()
        given = {k: v for k, v in fields.items() if v is not None}
        unknown = sorted(k for k in given if k not in known)
        if unknown:
            raise cls.AuxDataError(
                f"{cls.__name__} has no field {unknown}; its fields are "
                f"{list(known)}."
            )
        missing = [k for k in cls.required_fields() if k not in given]
        if missing:
            raise cls.AuxDataError(
                f"{cls.__name__} is missing the required field(s) {missing}."
            )
        for a, b in (("exc_scalar_num", "exc_scalar_den"), ("doy", "sec")):
            if (a in given) != (b in given):
                present, absent = (a, b) if a in given else (b, a)
                raise cls.AuxDataError(
                    f"{cls.__name__} has '{present}' without '{absent}'; give "
                    "both or neither."
                )
        if "year" in given and "doy" not in given:
            raise cls.AuxDataError(
                f"{cls.__name__} has 'year' without 'doy' and 'sec'."
            )

        values = {k: cls._normalize(k, v) for k, v in given.items()}

        # One value per observation: every length other than one must agree
        per_obs = [k for k in cls._per_obs_fields() if k in values]
        by_length = {}
        for key in per_obs:
            by_length.setdefault(values[key].size, []).append(key)
        if 0 in by_length:
            raise cls.AuxDataError(
                f"{cls.__name__} field(s) {by_length[0]} are empty."
            )
        lengths = sorted(n for n in by_length if n != 1)
        if len(lengths) > 1:
            spread = "; ".join(f"{n}: {by_length[n]}" for n in sorted(by_length))
            raise cls.AuxDataError(
                f"{cls.__name__} per-observation fields have differing lengths "
                f"-- {spread}. Each describes the same observations, so all "
                "have one length (a single value applies to every observation)."
            )
        n_obs = lengths[0] if lengths else 1
        for key in per_obs:
            if values[key].size == 1 and n_obs > 1:
                if key in cls.TIME_TAG_FIELDS:
                    raise cls.AuxDataError(
                        f"{cls.__name__} time tag '{key}' has 1 entry for "
                        f"{n_obs} observations."
                    )
                values[key] = np.full(n_obs, values[key][0], dtype=values[key].dtype)
        values.setdefault("array_delay", np.zeros(n_obs))
        values.setdefault("outlier_flag", np.zeros(n_obs, dtype=int))

        # One entry per ramp segment
        ramp_lengths = {k: values[k].size for k in cls._ramp_fields() if k in values}
        if len(set(ramp_lengths.values())) != 1 or min(ramp_lengths.values()) < 1:
            raise cls.AuxDataError(
                f"{cls.__name__} ramp-table fields must be non-empty and of "
                f"equal length, got {ramp_lengths}."
            )

        for key, value in values.items():
            if key != "outlier_flag" and isinstance(value, np.ndarray):
                value.flags.writeable = False
        object.__setattr__(self, "_fields", values)
        object.__setattr__(self, "_n", int(n_obs))
        object.__setattr__(self, "_light_time", float(light_time))
        if check_coverage:
            self._check_ramp_coverage()

    @classmethod
    def _normalize(cls, key, value):
        """A field as a float scalar, a float array or an integer array."""
        try:
            array = np.array(value, dtype=float)
        except (TypeError, ValueError) as err:
            raise cls.AuxDataError(
                f"{cls.__name__} field '{key}' is not numeric: {err}"
            ) from err
        if key in cls._SCALAR_FIELDS:
            if array.size != 1:
                raise cls.AuxDataError(
                    f"{cls.__name__} field '{key}' is one value for the pass, "
                    f"got {array.size}."
                )
            return float(array.ravel()[0])
        array = array.ravel()
        if key in cls._INTEGER_FIELDS:
            if not np.all(array == np.round(array)):
                raise cls.AuxDataError(
                    f"{cls.__name__} field '{key}' has to be whole numbers."
                )
            return array.astype(int)
        return array

    def _window_lead(self):
        """Seconds each observation's window opens before its time tag."""
        return 0.0

    def _check_ramp_coverage(self):
        """Check the ramp table starts before every uplink it is queried for.

        Each observation queries the ramp from its window opening, one
        round-trip light time before. Skipped without ``doy`` and ``sec``.

        Raises
        ------
        TrackingAux.AuxDataError
            If any query falls before the first ramp record.
        """
        f = self._fields
        if "doy" not in f:
            return
        with_years = "year" in f and self.RAMP_YEAR_FIELD in f
        if with_years:
            obs_day = RampTableManager._day_number(f["year"], f["doy"])
            ramp_day = RampTableManager._day_number(f[self.RAMP_YEAR_FIELD], f["ramp_day"])
        else:
            obs_day = np.asarray(f["doy"], dtype=float)
            ramp_day = np.asarray(f["ramp_day"], dtype=float)
        day0 = np.min(ramp_day)
        t_ramp0 = np.min(f["ramp_sec"] + (ramp_day - day0) * constants.day_to_sec)
        lead = self._window_lead()
        t_query = f["sec"] + (obs_day - day0) * constants.day_to_sec - lead - self._light_time
        uncovered = np.flatnonzero(t_query < t_ramp0)
        if uncovered.size:
            i = int(uncovered[0])
            hint = "" if with_years else (
                " Without 'year' and 'ramp_year' the days are compared as days "
                "of year, so a table crossing a new year needs both."
            )
            raise self.AuxDataError(
                f"{type(self).__name__} ramp table (ramp_sec, ramp_day) starts "
                f"after the uplink of {uncovered.size} observation(s), the first "
                f"at index {i} (doy {int(f['doy'][i])}, sec {float(f['sec'][i])}),"
                f" queried {np.max(np.atleast_1d(lead))} s before its time tag "
                f"and {self._light_time} s of light time earlier. Extend the ramp "
                f"table back, or widen ramp_margin for simulated data.{hint}"
            )

    @classmethod
    def from_dict(cls, data, *, light_time=0.0, check_coverage=True):
        """Build from a dictionary, as the former ``computed_measurements_dict``.

        Former key names (e.g. ``outlier_flag_doppler``, ``year_SFDU16``) are
        accepted, and fields of the other kinds of aux data are ignored, so one
        dictionary can serve both models.

        Parameters
        ----------
        data : dict
            Field name -> value.
        light_time : float, optional
            See :class:`TrackingAux`.
        check_coverage : bool, optional
            See :class:`TrackingAux`.

        Returns
        -------
        TrackingAux
            An instance of the class this is called on.

        Raises
        ------
        TrackingAux.AuxDataError
            If a field is given under two names, a key is unknown to every
            kind of aux data, or the fields do not validate.
        """
        if isinstance(data, TrackingAux):
            data = data._fields
        known = set(cls.fields())
        foreign = set()
        for other in TrackingAux.__subclasses__():
            if other is not cls:
                foreign |= set(other.fields()) | set(other._LEGACY_NAMES)
        fields = {}
        for key, value in data.items():
            name = cls._LEGACY_NAMES.get(key, key)
            if name not in known:
                if key in foreign:
                    continue
                raise cls.AuxDataError(
                    f"'{key}' is not a field of {cls.__name__}; its fields are "
                    f"{sorted(known)}."
                )
            if name in fields:
                raise cls.AuxDataError(
                    f"{cls.__name__} field '{name}' is given twice (as '{name}' "
                    f"and under its former name)."
                )
            fields[name] = value
        return cls(light_time=light_time, check_coverage=check_coverage, **fields)

    # ------------------------------------------------------------------
    # Access
    # ------------------------------------------------------------------
    def __getattr__(self, name):
        # Only reached when normal lookup fails, i.e. for the fields
        if name.startswith("_"):
            raise AttributeError(name)
        if name in type(self).fields():
            return self._fields.get(name)
        raise AttributeError(
            f"'{type(self).__name__}' has no field '{name}'; its fields are "
            f"{list(type(self).fields())}."
        )

    def __setattr__(self, name, value):
        if name == "outlier_flag":
            object.__setattr__(self, name, value)  # the property below
            return
        raise AttributeError(
            f"{type(self).__name__} is read-only except outlier_flag; build a "
            f"changed copy with replace({name}=...)."
        )

    @property
    def outlier_flag(self) -> np.ndarray:
        """The outlier flags, one per observation, ``1`` meaning reject.

        This is the pass's one flag array, shared with
        ``ObsData.meas_outliers``. Assigning copies the values into it, so
        every holder of the array sees them.
        """
        return self._fields["outlier_flag"]

    @outlier_flag.setter
    def outlier_flag(self, flags):
        flags = type(self)._normalize("outlier_flag", flags)
        if flags.size != self._n:
            raise self.AuxDataError(
                f"{type(self).__name__} outlier_flag has {flags.size} entries "
                f"for {self._n} observations."
            )
        self._fields["outlier_flag"][:] = flags

    @property
    def n_obs(self) -> int:
        """Number of observations the per-observation fields describe."""
        return self._n

    @property
    def light_time(self) -> float:
        """Round-trip light time [s] the coverage check allowed for."""
        return self._light_time

    def __bool__(self):
        return True

    def __repr__(self):
        return (f"{type(self).__name__}(n_obs={self._n}, "
                f"n_ramp={self._fields['ramp_sec'].size})")

    def replace(self, **fields):
        """A copy with some fields changed.

        Parameters
        ----------
        **fields
            Fields to change; ``None`` removes an optional field.

        Returns
        -------
        TrackingAux
            A validated copy, with its own flag array.
        """
        merged = self.to_dict()
        merged.update(fields)
        return type(self)(light_time=self._light_time, check_coverage=False, **merged)

    def select(self, index):
        """The aux data of some of the observations.

        Parameters
        ----------
        index : slice or array_like of int or bool
            The observations to keep, as it would index an array of
            :attr:`n_obs` entries. The ramp table is kept whole.

        Returns
        -------
        TrackingAux
            A validated copy, with its own flag array.
        """
        rows = np.atleast_1d(np.arange(self._n)[index])
        fields = dict(self._fields)
        for key in self._per_obs_fields():
            if key in fields:
                fields[key] = fields[key][rows]
        return type(self)(light_time=self._light_time, check_coverage=False, **fields)

    def to_dict(self) -> dict:
        """The fields as a dictionary of copies, under their current names.

        Returns
        -------
        dict
            Field name -> value; arrays are copied.
        """
        return {k: (v.copy() if isinstance(v, np.ndarray) else v)
                for k, v in self._fields.items()}

    def _as_dict(self) -> dict:
        """The fields as a dictionary of the stored values, without copying."""
        return dict(self._fields)

    def per_epoch(self, n_epochs: int):
        """The aux data for ``n_epochs`` measurement epochs.

        Parameters
        ----------
        n_epochs : int
            Number of epochs the forward model evaluates.

        Returns
        -------
        TrackingAux
            This instance when it describes ``n_epochs`` observations; a copy
            with every per-observation value repeated when it describes one.

        Raises
        ------
        TrackingAux.AuxDataError
            If it describes another number of observations.
        """
        if self._n == n_epochs:
            return self
        if self._n == 1:
            fields = {k: v for k, v in self._fields.items()
                      if k not in self.TIME_TAG_FIELDS}
            for key in self._per_obs_fields():
                if key in fields:
                    fields[key] = np.repeat(fields[key], n_epochs)
            return type(self)(light_time=self._light_time, check_coverage=False, **fields)
        raise self.AuxDataError(
            f"{type(self).__name__} describes {self._n} observations, not the "
            f"{n_epochs} measurement epochs; align records with their own "
            "cadence to the measurement epochs by time tag "
            "(Measurement.align_aux_to_epochs)."
        )

    def ramp_table(self) -> list:
        """The ramp table as :meth:`RampTableManager.integrate` reads it.

        Returns
        -------
        list
            The columns of :attr:`RAMP_FIELDS` in order, then the years, or
            None when the table has none.
        """
        return [self._fields[k] for k in self.RAMP_FIELDS] + [
            self._fields.get(self.RAMP_YEAR_FIELD)
        ]

    # ------------------------------------------------------------------
    # Former dictionary interface (deprecated, read-only)
    # ------------------------------------------------------------------
    def _dict_key(self, key):
        warnings.warn(
            f"Dictionary access to {type(self).__name__} is deprecated; use "
            "its attributes (e.g. aux.ul_freq) or to_dict().",
            DeprecationWarning, stacklevel=3,
        )
        return type(self)._LEGACY_NAMES.get(key, key)

    def __getitem__(self, key):
        name = self._dict_key(key)
        if name not in self._fields:
            raise KeyError(key)
        return self._fields[name]

    def get(self, key, default=None):
        name = self._dict_key(key)
        return self._fields.get(name, default)

    def __contains__(self, key):
        return self._dict_key(key) in self._fields

    def keys(self):
        self._dict_key(None)
        return self._fields.keys()

    def values(self):
        self._dict_key(None)
        return self._fields.values()

    def items(self):
        self._dict_key(None)
        return self._fields.items()

    def __iter__(self):
        self._dict_key(None)
        return iter(self._fields)

    def __len__(self):
        return len(self._fields)

    def __setitem__(self, key, value):
        raise TypeError(
            f"{type(self).__name__} is read-only; build a changed copy with "
            f"replace({type(self)._LEGACY_NAMES.get(key, key)}=...), or set "
            "outlier_flag."
        )

    # ------------------------------------------------------------------
    # TRK-2-34 files
    # ------------------------------------------------------------------
    @staticmethod
    def transponder_delay_seconds(delay_RU, reference_frequency, range_unit):
        """A spacecraft transponder delay in seconds, from range units.

        See :meth:`Measurement.transponder_delay_seconds`.

        Parameters
        ----------
        delay_RU : float
            Transponder delay [RU].
        reference_frequency : float
            The band's range-unit reference frequency [1/s].
        range_unit : float
            The range unit.

        Returns
        -------
        float
            The delay [s].
        """
        return delay_RU / (range_unit * reference_frequency)

    @staticmethod
    def _range_unit(exc_scalar_num, exc_scalar_den):
        """Range unit from the exciter scalars, :math:`16\\,num/den` [1]_."""
        return 16.0 * exc_scalar_num / exc_scalar_den

    @staticmethod
    def align_aux_to_epochs(source: dict, key: str, target: dict, invalid=None) -> np.ndarray:
        """Sample a TRK-2-34 record at the epochs of another record by time tag.

        Each SFDU record of a tracking file has its own cadence (e.g. the
        uplink z-height correction every second, the ranging aux at the
        ranging cadence), so its rows do not correspond to the measurement
        rows. The value in force at each target epoch is the latest source
        entry at or before it (zero-order hold); target epochs earlier than
        the whole source take its first entry.

        Parameters
        ----------
        source : dict
            Record holding ``year``, ``doy``, ``sec`` and ``key``.
        key : str
            Field of ``source`` to sample.
        target : dict
            Record holding the ``year``, ``doy``, ``sec`` time tags to sample
            at, typically the measurement record (e.g. ``trk["2W_doppler"]``).
        invalid : float, optional
            Source entries equal to this value are skipped (e.g. ``0`` for
            the uplink frequency of rows with no uplink).

        Returns
        -------
        np.ndarray
            ``source[key]`` at each target epoch, of length ``len(target["sec"])``.

        Raises
        ------
        TrackingAux.AuxDataError
            If ``source`` holds no valid entry of ``key``.
        """
        year0 = min(np.min(source["year"]), np.min(target["year"]))

        def time_tag(record):
            # Monotone across midnight and new year: a 366-day year only
            # spaces the years apart, which a zero-order hold allows.
            return (
                (np.asarray(record["year"], dtype=float) - year0)
                * 366.0 * constants.day_to_sec
                + np.asarray(record["doy"], dtype=float) * constants.day_to_sec
                + np.asarray(record["sec"], dtype=float)
            )

        t_source = time_tag(source)
        values = np.asarray(source[key])
        if invalid is not None:
            valid = values != invalid
            t_source, values = t_source[valid], values[valid]
        if values.size == 0:
            raise TrackingAux.AuxDataError(
                f"record holds no valid '{key}' entry to align."
            )
        order = np.argsort(t_source, kind="stable")
        t_source, values = t_source[order], values[order]
        idx = np.searchsorted(t_source, time_tag(target), side="right") - 1
        return values[np.clip(idx, 0, values.size - 1)]

    @staticmethod
    def field_from_trk(trk_data: dict, meas_name: str, candidates, invalid=None, default=None):
        """One aux quantity at the rows of the measurement record of a tracking file.

        Parameters
        ----------
        trk_data : dict
            Tracking file contents.
        meas_name : str
            Measurement record (e.g. ``"2W_doppler"``); its rows set the output length.
        candidates : iterable of (str or None, str)
            ``(record, field)`` pairs tried in order; ``None`` names the
            measurement record itself, whose fields are row-aligned and taken
            as they are. A field of another record is sampled at the
            measurement epochs by time tag (:meth:`align_aux_to_epochs`),
            since each SFDU record has its own cadence.
        invalid : float, optional
            Sentinel skipped: rows holding it take the value in force from
            the valid rows, in the measurement record as in another record.
        default : float, optional
            Value broadcast to every row when no candidate is present, or
            when the first candidate present holds only ``invalid`` entries.

        Returns
        -------
        np.ndarray
            One value per row of ``trk_data[meas_name]``.

        Raises
        ------
        TrackingAux.AuxDataError
            If no candidate is present, or the first one present holds only
            ``invalid`` entries, and no default is given.
        """
        record = trk_data[meas_name]
        for record_name, field in candidates:
            if record_name is None and field in record:
                source = record
                values = np.asarray(record[field])
                if invalid is None or not np.any(values == invalid):
                    return values
            elif record_name is not None and field in trk_data.get(record_name, {}):
                source = trk_data[record_name]
            else:
                continue
            try:
                return TrackingAux.align_aux_to_epochs(
                    source, field, record, invalid=invalid
                )
            except TrackingAux.AuxDataError:
                if default is None:
                    raise
                break
        if default is not None:
            return np.full(len(record["sec"]), default)
        raise TrackingAux.AuxDataError(
            f"tracking file has none of {list(candidates)} for '{meas_name}' "
            "(None is the measurement record itself)."
        )

    @classmethod
    def _read_dsn_fields(cls, trk_data, meas_name, band_spec, sc_transponder_delay_RU):
        """Fields shared by the real DSN models, from a tracking file.

        Reads a TRK-2-34 file whose fields sit either in the measurement
        record (the layout of a file written by
        :meth:`Measurement.write_observed_measurements`, and of the uplink
        fields of some converted files) or in the auxiliary SFDU records,
        which are aligned to the measurement epochs by time tag
        (:meth:`field_from_trk`).

        Parameters
        ----------
        trk_data : dict
            Tracking file contents.
        meas_name : str
            Measurement record (e.g. ``"2W_doppler"``).
        band_spec : Measurement.DSNBand
            Band whose range-unit reference frequency converts the transponder
            delay to seconds, and whose range unit stands in when the file has
            no exciter scalars.
        sc_transponder_delay_RU : float
            Spacecraft transponder delay [RU] the light time takes. Zero takes
            the delay a file written by :meth:`write_trk234` carries
            (:attr:`TRANSPONDER_DELAY_FIELD`), or none. The TRK-2-34 field
            ``scft_transpd_delay`` is never applied: the DSN has already taken
            it out of the range observable (TRK-2-34 Notes 72 and 76), and a
            valid nonzero value of it raises a warning.

        Returns
        -------
        dict
            The uplink frequency, station calibrations, zenith height
            corrections, time-tag delays and ``array_delay``, one entry per
            measurement; the exciter scalars when the file has them; ``RU``
            (from the exciter scalars, or else the band's); the transponder
            delays ``scft_transpd_delay`` [RU] and ``scft_transpd_delay_s``
            [s]; and the ramp table from SFDU 9, with its years when the file
            gives them.

        Raises
        ------
        TrackingAux.AuxDataError
            If a required field is in no record, the ramp table is missing,
            or the transponder delay varies within the pass.
        """
        uplink = cls.UPLINK_RECORD

        def field(candidates, invalid=None, default=None):
            return cls.field_from_trk(
                trk_data, meas_name, candidates, invalid=invalid, default=default
            )

        aux = {
            # Zero marks a row with no uplink reported
            "ul_freq": field(
                [
                    (None, "ul_freq"),
                    ("aux_SFDU_7", "ul_freq"),
                    (uplink, "ul_freq"),
                    ("aux_SFDU_9", "ramp_freq"),
                ],
                invalid=0.0,
            ),
            "ul_stn_cal": field(
                [(None, "ul_stn_cal"), ("aux_SFDU_7", "ul_stn_cal"), (uplink, "ul_stn_cal")],
                invalid=0.0,
                default=0.0,
            ),
            "dl_stn_cal": field(
                [(None, "dl_stn_cal"), ("aux_SFDU_7", "dl_stn_cal"), (uplink, "dl_stn_cal")],
                invalid=0.0,
                default=0.0,
            ),
            "ul_zheight_corr": field(
                [(None, "ul_zheight_corr"), ("aux_SFDU_2", "ul_zheight_corr")]
            ),
            "dl_zheight_corr": field(
                [(None, "dl_zheight_corr"), ("aux_SFDU_3", "dl_zheight_corr")]
            ),
            "transmit_time_tag_delay": field(
                [(None, "transmit_time_tag_delay"), ("aux_SFDU_2", "transmit_time_tag_delay")]
            ),
            "rcv_time_tag_delay": field(
                [(None, "rcv_time_tag_delay"), ("aux_SFDU_3", "rcv_time_tag_delay")]
            ),
            "array_delay": field([(None, "array_delay")], default=0.0),
        }
        try:
            for key in ("exc_scalar_num", "exc_scalar_den"):
                aux[key] = field([(None, key), ("aux_SFDU_7", key), (uplink, key)])
        except cls.AuxDataError:
            aux.pop("exc_scalar_num", None)

        # Range unit of the pass, from its exciter scalars
        if "exc_scalar_num" in aux:
            aux["RU"] = cls._range_unit(
                float(aux["exc_scalar_num"][0]), float(aux["exc_scalar_den"][0])
            )
        else:
            aux["RU"] = band_spec.range_unit

        # Spacecraft transponder delay the light time takes, a mission
        # constant: the caller's, else the one a file written by write_trk234
        # carries. The TRK-2-34 field of that name is the delay the DSN has
        # already taken out of the range observable, so it is not applied.
        record = trk_data[meas_name]
        delay_RU = float(sc_transponder_delay_RU)
        written = np.asarray(record.get(cls.TRANSPONDER_DELAY_FIELD, []), dtype=float)
        if delay_RU == 0.0 and written.size:
            if np.unique(written).size > 1:
                raise cls.AuxDataError(
                    f"'{meas_name}' {cls.TRANSPONDER_DELAY_FIELD} varies within the "
                    "pass; pass the transponder delay as sc_transponder_delay_RU."
                )
            delay_RU = float(written[0])
        removed = np.asarray(record.get("scft_transpd_delay", []), dtype=float)
        removed = removed[removed > 0.0]  # -1 marks an invalid value
        if removed.size:
            warnings.warn(
                f"'{meas_name}': the tracking file gives a transponder delay "
                f"(scft_transpd_delay, up to {removed.max():g} s) that the DSN has "
                "already taken out of the range observable (TRK-2-34 Note 76), so "
                "it is not applied; sc_transponder_delay_RU should hold only the "
                "part of the delay the file leaves in."
            )
        aux["scft_transpd_delay"] = delay_RU  # [RU]
        aux["scft_transpd_delay_s"] = cls.transponder_delay_seconds(
            delay_RU, band_spec.ru_reference_frequency.values, aux["RU"]
        )  # [s]

        # Transmitter frequency ramp table, at its own cadence
        if "aux_SFDU_9" not in trk_data:
            raise cls.AuxDataError("tracking file has no ramp table (aux_SFDU_9).")
        ramp = trk_data["aux_SFDU_9"]
        aux["ramp_sec"] = ramp["sec"]
        aux["ramp_day"] = ramp["doy"]
        aux["ramp_freq"] = ramp["ramp_freq"]
        aux["ramp_rate"] = ramp["ramp_rate"]
        aux["ramp_type"] = ramp["ramp_type"]
        if "year" in ramp:
            aux[cls.RAMP_YEAR_FIELD] = ramp["year"]
        return aux

    @classmethod
    def _common_defaults(cls, obs, ramp, band_spec, *, ramp_rate, ramp_type,
                         transponder_delay, rcv_time_tag_delay, ul_station_cal,
                         dl_station_cal):
        """The fields both kinds of simulated aux data share."""
        n = len(obs["sec"])
        # A constant-rate ramp referenced to the first entry, so the
        # piecewise-linear interpolant RampTableManager.integrate builds is
        # continuous across the segment boundaries.
        ramp_freq = band_spec.uplink_frequency.values + ramp_rate * (
            np.asarray(ramp["et"], dtype=float) - ramp["et"][0]
        )
        n_ramp = len(ramp["sec"])
        return {
            "year": obs["year"],
            "doy": obs["doy"],
            "sec": obs["sec"],
            "M2_num": [band_spec.turnaround_num] * n,
            "M2_den": [band_spec.turnaround_den] * n,
            "ul_freq": [band_spec.uplink_frequency.values] * n,
            "ul_zheight_corr": [0.0] * n,
            "dl_zheight_corr": [0.0] * n,
            "transmit_time_tag_delay": [0.0] * n,
            "rcv_time_tag_delay": [rcv_time_tag_delay] * n,
            "array_delay": [0.0] * n,
            "ul_stn_cal": [ul_station_cal] * n,
            "dl_stn_cal": [dl_station_cal] * n,
            "exc_scalar_num": [band_spec.exciter_scalar_num] * n,
            "exc_scalar_den": [band_spec.exciter_scalar_den] * n,
            "scft_transpd_delay": transponder_delay,  # [RU]
            "scft_transpd_delay_s": cls.transponder_delay_seconds(
                transponder_delay, band_spec.ru_reference_frequency.values,
                band_spec.range_unit,
            ),  # [s]
            "ramp_sec": ramp["sec"],
            "ramp_day": ramp["day"],
            "ramp_freq": ramp_freq,
            "ramp_rate": [ramp_rate] * n_ramp,
            "ramp_type": [ramp_type] * n_ramp,
            # Year of each ramp record, so the table may cross a new year
            "ramp_year": ramp["year"],
        }

    def _write_common(self, dict_DB, dict_meas):
        """Write what both models write; return the source and the flags.

        Parameters
        ----------
        dict_DB, dict_meas : dict
            See :meth:`write_trk234`.

        Returns
        -------
        source : dict
            The fields, repeated for every written row when this aux data
            describes a single observation.
        flags : list
            The flags to write: this aux data's when it describes the rows
            being written, else the ones the measurement block already has.
        """
        n_meas = len(dict_meas["sec"])
        aux = self.per_epoch(n_meas) if self._n == 1 else self
        source = aux._fields
        # The transponder delay is a mission constant, written on every row
        # under a field of scb's own, which from_trk234 reads back. Not under
        # the TRK-2-34 scft_transpd_delay: that is the delay the DSN has taken
        # out of the observable, and the observations written keep theirs.
        dict_meas[self.TRANSPONDER_DELAY_FIELD] = [source["scft_transpd_delay"]] * n_meas

        ramp = {
            "sec": source["ramp_sec"].tolist(),
            "doy": source["ramp_day"].tolist(),
            "ramp_freq": source["ramp_freq"].tolist(),
            "ramp_rate": source["ramp_rate"].tolist(),
            "ramp_type": source["ramp_type"].tolist(),
        }
        if self.RAMP_YEAR_FIELD in source:
            ramp["year"] = source[self.RAMP_YEAR_FIELD].tolist()
        dict_DB["aux_SFDU_9"] = ramp

        # The flags follow this aux data when it describes these same rows:
        # it holds the pass's flag array, which MeasurementSpec.flag edits, so
        # a spec edited and then written back out saves the post-edit flags.
        # When the lengths disagree it is about different observations, and
        # the flags write_observed_measurements already wrote stand.
        if aux._n == len(dict_meas["outlier_flag"]):
            flags = source["outlier_flag"].tolist()
        else:
            flags = list(dict_meas["outlier_flag"])
        return source, flags

    def write_trk234(self, dict_DB: dict, dict_meas: dict) -> None:
        """Write these fields into a tracking file being built.

        Called through the model's ``_write_aux_data`` by
        :meth:`Measurement.write_observed_measurements` once it has built the
        measurement block, whose time tags describe the rows written. The
        layout is the one :meth:`from_trk234` reads back.

        Parameters
        ----------
        dict_DB : dict
            The top-level file dictionary; gains the ramp table
            (``"aux_SFDU_9"``) and the model's own records.
        dict_meas : dict
            The measurement block, one value per observation; gains the
            per-observation fields the model keeps there.
        """
        raise NotImplementedError

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        mine, theirs = self._fields, other._fields
        return mine.keys() == theirs.keys() and all(
            np.array_equal(mine[k], theirs[k]) for k in mine
        )

    __hash__ = None


class DopplerAux(TrackingAux):
    """Auxiliary data of a two-way Doppler pass (:class:`DopplerReal`).

    Besides the fields of :class:`TrackingAux`: the count interval ``Tc`` [s],
    one per observation, and optionally the range unit ``RU`` and the fields
    the Doppler mode of each observation is decided from
    (:attr:`DOPPLER_MODE_FIELDS`, :meth:`doppler_mode`).

    Examples
    --------
    .. code-block:: python

        aux = model.default_doppler_aux(t0, tf, band="X")
        aux.Tc, aux.ul_freq, aux.ramp_table()
        aux.outlier_flag[3] = 1          # the pass's one flag array
    """

    UNKNOWN_MODE = 0
    """Doppler mode of an observation with no predicts or an unknown mode."""

    ONE_WAY = 1
    """Doppler mode of an observation whose downlink is not coherent with an
    uplink."""

    TWO_WAY = 2
    """Doppler mode of an observation coherent with the uplink of the station
    that received it, the only mode :class:`DopplerReal` computes."""

    THREE_WAY = 3
    """Doppler mode of an observation coherent with the uplink of another
    station."""

    NON_COHERENT_CODES = (2, 3)
    """Values of the TRK-2-34 validated spacecraft coherency ``vld_scft_coh``
    that say the downlink is not coherent with any uplink: non-coherent, and
    transponded non-coherent (Table 3-4)."""

    DOPPLER_MODE_FIELDS = (
        "prdx_mode", "ul_prdx_stn", "vld_dop_mode", "vld_ul_stn", "vld_scft_coh",
        "dl_dss_id",
    )
    """Per-observation fields the Doppler mode is decided from, named as in
    TRK-2-34 (Table 3-4): the predicts mode and its uplink station, the
    validated Doppler mode, uplink station and spacecraft coherency, and the
    downlink station. Optional, read by :meth:`from_trk234` when the
    measurement record keeps ``prdx_mode``."""

    _OWN_REQUIRED = ("Tc",)
    _OWN_OPTIONAL = ("RU",) + DOPPLER_MODE_FIELDS
    _LEGACY_NAMES = {
        "outlier_flag_doppler": "outlier_flag",
        "year_SFDU16": "year",
        "doy_SFDU16": "doy",
        "sec_SFDU16": "sec",
    }
    _RECORD_FIELDS = {
        "cnt_time": "Tc",
        "scft_transpd_turn_num": "M2_num",
        "scft_transpd_turn_den": "M2_den",
    }

    def _window_lead(self):
        # The count window opens half a count interval before its time tag
        return self._fields["Tc"] / 2.0

    @classmethod
    def classify_doppler_mode(cls, prdx_mode, ul_prdx_stn, dl_dss_id, vld_dop_mode=0,
                              vld_ul_stn=0, vld_scft_coh=0) -> np.ndarray:
        """The Doppler mode of each observation, from its TRK-2-34 mode fields.

        The predicts mode ``prdx_mode`` and its uplink station ``ul_prdx_stn``
        are the configuration of the receiving station, which need not be what
        the spacecraft did; the DSN validation reports the actual mode in
        ``vld_dop_mode`` and ``vld_ul_stn`` [1]_ (Table 3-4, Note 61). So:

        * a validated spacecraft coherency of non-coherent, with or without a
          transponded uplink (:attr:`NON_COHERENT_CODES`), makes the
          observation :attr:`ONE_WAY`: its downlink carrier is referenced to
          no uplink;
        * otherwise the validated mode and uplink station are taken where the
          validation filled them in (a nonzero ``vld_dop_mode``), and the
          predicts mode and its uplink station elsewhere;
        * a two-way mode whose uplink station is known and is not the
          downlink station ``dl_dss_id`` is :attr:`THREE_WAY`; an unknown
          uplink station (``0``) leaves it two-way;
        * no predicts and an unknown mode give :attr:`UNKNOWN_MODE`.

        Parameters
        ----------
        prdx_mode, ul_prdx_stn, dl_dss_id : array_like of int
            Predicts mode (0 no predicts, 1 one-way, 2 two-way, 3 three-way,
            4 unknown), its uplink station and the downlink station, one per
            observation or one for all.
        vld_dop_mode, vld_ul_stn, vld_scft_coh : array_like of int, optional
            Validated Doppler mode, uplink station and spacecraft coherency
            (0 unknown, 1 coherent, 2 non-coherent, 3 transponded
            non-coherent). Default to ``0``, TRK-2-34's "unknown or not
            applicable".

        Returns
        -------
        np.ndarray of int
            :attr:`UNKNOWN_MODE`, :attr:`ONE_WAY`, :attr:`TWO_WAY` or
            :attr:`THREE_WAY`, one per observation.
        """
        prdx_mode, ul_prdx_stn, dl_dss_id, vld_dop_mode, vld_ul_stn, vld_scft_coh = (
            np.asarray(value, dtype=int)
            for value in (prdx_mode, ul_prdx_stn, dl_dss_id, vld_dop_mode, vld_ul_stn,
                          vld_scft_coh)
        )
        validated = vld_dop_mode != cls.UNKNOWN_MODE
        mode = np.where(validated, vld_dop_mode, prdx_mode)
        ul_stn = np.where(validated, vld_ul_stn, ul_prdx_stn)
        other_uplink = (ul_stn != 0) & (ul_stn != dl_dss_id)
        mode = np.where((mode == cls.TWO_WAY) & other_uplink, cls.THREE_WAY, mode)
        known = np.isin(mode, (cls.ONE_WAY, cls.TWO_WAY, cls.THREE_WAY))
        mode = np.where(known, mode, cls.UNKNOWN_MODE)
        return np.where(np.isin(vld_scft_coh, cls.NON_COHERENT_CODES), cls.ONE_WAY, mode)

    def doppler_mode(self) -> np.ndarray:
        """The Doppler mode of each observation (:meth:`classify_doppler_mode`).

        Returns
        -------
        np.ndarray of int
            :attr:`UNKNOWN_MODE`, :attr:`ONE_WAY`, :attr:`TWO_WAY` or
            :attr:`THREE_WAY`, one per observation.

        Raises
        ------
        TrackingAux.AuxDataError
            If ``prdx_mode`` or ``dl_dss_id`` is missing: the tracking file
            read did not keep the Doppler mode.
        """
        f = self._fields
        missing = [k for k in ("prdx_mode", "dl_dss_id") if k not in f]
        if missing:
            raise self.AuxDataError(
                f"{type(self).__name__} has no {missing}, so the Doppler mode of "
                "its observations is unknown; read it from a tracking file that "
                f"keeps {list(self.DOPPLER_MODE_FIELDS)}."
            )
        return self.classify_doppler_mode(
            **{k: f[k] for k in self.DOPPLER_MODE_FIELDS if k in f}
        )

    @classmethod
    def from_trk234(cls, trk_data, meas_name, *, band_spec, sc_transponder_delay_RU=0.0):
        """Read the aux data of a two-way Doppler pass from a tracking file.

        Each quantity is read from the measurement record when it is there,
        and otherwise from the SFDU record that carries it, sampled at the
        Doppler epochs by time tag (:meth:`align_aux_to_epochs`):
        ``"aux_SFDU_16"`` for the count interval, turnaround ratio and outlier
        flags, ``"aux_SFDU_7"`` or ``"2W_sranging"`` for the uplink frequency,
        station calibrations and exciter scalars, ``"aux_SFDU_2"`` and
        ``"aux_SFDU_3"`` for the zenith height corrections and time-tag delays,
        and ``"aux_SFDU_9"`` for the ramp table.

        When the Doppler record keeps ``prdx_mode``, the
        :attr:`DOPPLER_MODE_FIELDS` are read from it too. The validated fields
        and the predicts uplink station default to ``0``, TRK-2-34's "unknown",
        and the downlink station ``dl_dss_id`` is the record's ``spice_id``
        where it is not named so.

        Parameters
        ----------
        trk_data : dict
            Loaded tracking file.
        meas_name : str
            Key of the Doppler record, normally ``"2W_doppler"``.
        band_spec : Measurement.DSNBand
            Band of the pass (see :meth:`TrackingAux._read_dsn_fields`).
        sc_transponder_delay_RU : float, optional
            Spacecraft transponder delay [RU]; zero takes the one a file
            written by :meth:`write_trk234` carries (:meth:`_read_dsn_fields`).

        Returns
        -------
        DopplerAux
            One value per row of the Doppler record, tagged with its time tags.

        Raises
        ------
        TrackingAux.AuxDataError
            If a required field is in no record, the ramp table is missing, the
            transponder delay varies within the pass, the record keeps
            ``prdx_mode`` but no downlink station, or the fields do not
            validate.
        """
        aux = cls._read_dsn_fields(trk_data, meas_name, band_spec, sc_transponder_delay_RU)
        for record_field, key in cls._RECORD_FIELDS.items():
            aux[key] = cls.field_from_trk(
                trk_data, meas_name, [(None, record_field), ("aux_SFDU_16", key)]
            )
        if "prdx_mode" in trk_data[meas_name]:
            aux["prdx_mode"] = trk_data[meas_name]["prdx_mode"]
            aux["dl_dss_id"] = cls.field_from_trk(
                trk_data, meas_name, [(None, "dl_dss_id"), (None, "spice_id")]
            )
            for key in ("ul_prdx_stn", "vld_dop_mode", "vld_ul_stn", "vld_scft_coh"):
                aux[key] = cls.field_from_trk(trk_data, meas_name, [(None, key)], default=0)
        # The record's own flags first: they are what observed_measurements
        # takes as the pass's flags
        aux["outlier_flag"] = cls.field_from_trk(
            trk_data, meas_name,
            [(None, "outlier_flag"), ("aux_SFDU_16", "outlier_flag")],
            default=0,
        )
        # The values above are aligned to the Doppler epochs, so they carry
        # the Doppler record's time tags
        record = trk_data[meas_name]
        for key in cls.TIME_TAG_FIELDS:
            aux[key] = record[key]
        return cls(check_coverage=False, **aux)

    @classmethod
    def defaults(cls, obs, ramp, band_spec, *, count_interval, ramp_rate, ramp_type,
                 transponder_delay, rcv_time_tag_delay, ul_station_cal, dl_station_cal):
        """Aux data for simulated two-way Doppler.

        Parameters
        ----------
        obs, ramp : dict
            The observation and ramp grids of
            :meth:`Measurement._default_aux_grids`.
        band_spec : Measurement.DSNBand
            Band of the simulated pass: uplink frequency, turnaround ratio,
            exciter scalars and range unit.
        count_interval : float
            Doppler count interval [s].
        ramp_rate, ramp_type, transponder_delay, rcv_time_tag_delay, ul_station_cal, dl_station_cal : float
            The model's radiometric defaults.

        Returns
        -------
        DopplerAux
            Checked to cover the window of every observation.
        """
        fields = cls._common_defaults(
            obs, ramp, band_spec, ramp_rate=ramp_rate, ramp_type=ramp_type,
            transponder_delay=transponder_delay, rcv_time_tag_delay=rcv_time_tag_delay,
            ul_station_cal=ul_station_cal, dl_station_cal=dl_station_cal,
        )
        n = len(obs["sec"])
        fields["Tc"] = [count_interval] * n
        fields["RU"] = [band_spec.range_unit] * n
        return cls(**fields)

    def write_trk234(self, dict_DB, dict_meas):
        """Write the Doppler aux data into a tracking file being built.

        The measurement block gains the zenith height corrections, the
        time-tag delays, the array delay, the transponder delay, the outlier
        flags and the :attr:`DOPPLER_MODE_FIELDS` this aux data has
        (``dl_dss_id`` included). ``"aux_SFDU_16"`` gets the count interval, the
        turnaround ratio and the flags; ``"aux_SFDU_7"`` the uplink
        frequency, the station calibrations and the exciter scalars; both with
        the measurement block's time tags, which :meth:`from_trk234` aligns by.
        ``"aux_SFDU_9"`` gets the ramp table.

        Parameters
        ----------
        dict_DB, dict_meas : dict
            See :meth:`TrackingAux.write_trk234`.
        """
        source, flags = self._write_common(dict_DB, dict_meas)
        for key in ("ul_zheight_corr", "dl_zheight_corr", "transmit_time_tag_delay",
                    "rcv_time_tag_delay", "array_delay"):
            dict_meas[key] = source[key].tolist()
        for key in self.DOPPLER_MODE_FIELDS:
            if key in source:
                dict_meas[key] = source[key].tolist()
        dict_meas["outlier_flag"] = flags
        time_tags = {k: np.asarray(dict_meas[k]).tolist() for k in self.TIME_TAG_FIELDS}

        uplink = {k: source[k].tolist() for k in ("ul_freq", "ul_stn_cal", "dl_stn_cal")}
        for key in ("exc_scalar_num", "exc_scalar_den"):
            if key in source:
                uplink[key] = source[key].tolist()
        uplink.update(time_tags)
        # SFDU 7 is the TRK-2-34 record of these fields, and the first place
        # from_trk234 looks for them after the Doppler record itself. They used
        # to go under UPLINK_RECORD ("2W_sranging"), the other place the reader
        # finds them in a real pass, but that is the ranging measurement block:
        # a file holding both data types (Measurement.write_tracking_files)
        # would have had two blocks of one name. Files written that way still
        # read, through UPLINK_RECORD.
        dict_DB["aux_SFDU_7"] = uplink

        sfdu16 = {"Tc": source["Tc"].tolist(), "M2_num": source["M2_num"].tolist(),
                  "M2_den": source["M2_den"].tolist(), "outlier_flag": flags}
        sfdu16.update(time_tags)
        dict_DB["aux_SFDU_16"] = sfdu16


class SequentialRangingAux(TrackingAux):
    """Auxiliary data of a sequential-ranging pass (:class:`SequentialRangingReal`).

    Besides the fields of :class:`TrackingAux`: the range unit ``RU`` and the
    range ambiguity ``M`` [RU], one per observation, and optionally the
    ranging type ``rng_type`` and version ``version_num``.
    """

    _OWN_REQUIRED = ("RU", "M")
    _OWN_OPTIONAL = ("rng_type", "version_num")
    _LEGACY_NAMES = {
        "outlier_flag_sranging": "outlier_flag",
        "year_SFDU7": "year",
        "doy_SFDU7": "doy",
        "sec_SFDU7": "sec",
    }
    _RECORD_FIELDS = {
        "rng_modulo": "M",
        "scft_transpd_turn_num": "M2_num",
        "scft_transpd_turn_den": "M2_den",
    }

    @classmethod
    def from_trk234(cls, trk_data, meas_name, *, band_spec, sc_transponder_delay_RU=0.0):
        """Read the aux data of a sequential-ranging pass from a tracking file.

        Each quantity is read from the ranging record when it is there, and
        otherwise from the SFDU record that carries it, sampled at the ranging
        epochs by time tag (:meth:`align_aux_to_epochs`): ``"aux_SFDU_7"`` for
        the range modulo and type, ``"aux_SFDU_16"`` for the turnaround ratio,
        ``"aux_SFDU_2"`` and ``"aux_SFDU_3"`` for the zenith height corrections
        and time-tag delays, and ``"aux_SFDU_9"`` for the ramp table. The range
        unit is formed per observation from the exciter scalars
        (``16 * num / den``), or is the band's when the file has none.

        Parameters
        ----------
        trk_data : dict
            Loaded tracking file.
        meas_name : str
            Key of the ranging record, normally ``"2W_sranging"``.
        band_spec : Measurement.DSNBand
            Band of the pass (see :meth:`TrackingAux._read_dsn_fields`).
        sc_transponder_delay_RU : float, optional
            Spacecraft transponder delay [RU]; zero takes the one a file
            written by :meth:`write_trk234` carries (:meth:`_read_dsn_fields`).

        Returns
        -------
        SequentialRangingAux
            One value per row of the ranging record, tagged with its time tags.

        Raises
        ------
        TrackingAux.AuxDataError
            If a required field is in no record, the ramp table is missing, the
            transponder delay varies within the pass, or the fields do not
            validate.
        """
        aux = cls._read_dsn_fields(trk_data, meas_name, band_spec, sc_transponder_delay_RU)
        record = trk_data[meas_name]
        n_meas = len(record["sec"])
        if "exc_scalar_num" in aux:
            aux["RU"] = cls._range_unit(
                np.asarray(aux["exc_scalar_num"], dtype=float),
                np.asarray(aux["exc_scalar_den"], dtype=float),
            )
        else:
            aux["RU"] = np.full(n_meas, float(aux["RU"]))
        aux["M"] = cls.field_from_trk(
            trk_data, meas_name, [(None, "rng_modulo"), ("aux_SFDU_7", "rng_modulo")]
        )
        for record_field, key in cls._RECORD_FIELDS.items():
            if key == "M":
                continue
            aux[key] = cls.field_from_trk(
                trk_data, meas_name, [(None, record_field), ("aux_SFDU_16", key)]
            )
        for key in ("rng_type", "version_num"):
            try:
                aux[key] = cls.field_from_trk(
                    trk_data, meas_name, [(None, key), ("aux_SFDU_7", key)]
                )
            except cls.AuxDataError:
                pass
        aux["outlier_flag"] = record.get("outlier_flag", np.zeros(n_meas, dtype=int))
        for key in cls.TIME_TAG_FIELDS:
            aux[key] = record[key]
        return cls(check_coverage=False, **aux)

    @classmethod
    def defaults(cls, obs, ramp, band_spec, *, range_modulo, ranging_type, ranging_version,
                 ramp_rate, ramp_type, transponder_delay, rcv_time_tag_delay,
                 ul_station_cal, dl_station_cal):
        """Aux data for simulated sequential ranging.

        Parameters
        ----------
        obs, ramp : dict
            The observation and ramp grids of
            :meth:`Measurement._default_aux_grids`.
        band_spec : Measurement.DSNBand
            Band of the simulated pass: uplink frequency, turnaround ratio,
            exciter scalars and range unit.
        range_modulo : float
            Range ambiguity [RU].
        ranging_type, ranging_version : int
            Ranging type and version codes.
        ramp_rate, ramp_type, transponder_delay, rcv_time_tag_delay, ul_station_cal, dl_station_cal : float
            The model's radiometric defaults.

        Returns
        -------
        SequentialRangingAux
            Checked to cover every observation's uplink.
        """
        fields = cls._common_defaults(
            obs, ramp, band_spec, ramp_rate=ramp_rate, ramp_type=ramp_type,
            transponder_delay=transponder_delay, rcv_time_tag_delay=rcv_time_tag_delay,
            ul_station_cal=ul_station_cal, dl_station_cal=dl_station_cal,
        )
        n = len(obs["sec"])
        fields["RU"] = [band_spec.range_unit] * n
        fields["M"] = [range_modulo] * n
        fields["rng_type"] = [ranging_type] * n
        fields["version_num"] = [ranging_version] * n
        return cls(**fields)

    def write_trk234(self, dict_DB, dict_meas):
        """Write the sequential-ranging aux data into a tracking file being built.

        Sequential ranging has no aux record of its own: its SFDU 7 fields are
        the measurement block, which gains the range modulo, the turnaround
        ratio, the ranging type and version, the outlier flags, the uplink
        frequency, the delays and calibrations and the exciter scalars.
        ``"aux_SFDU_9"`` gets the ramp table.

        Parameters
        ----------
        dict_DB, dict_meas : dict
            See :meth:`TrackingAux.write_trk234`.
        """
        source, flags = self._write_common(dict_DB, dict_meas)
        dict_meas["rng_modulo"] = source["M"].tolist()
        dict_meas["scft_transpd_turn_num"] = source["M2_num"].tolist()
        dict_meas["scft_transpd_turn_den"] = source["M2_den"].tolist()
        for key in ("rng_type", "version_num"):
            if key in source:
                dict_meas[key] = source[key].tolist()

        # year / doy / sec are deliberately NOT copied from the aux data.
        #
        # Sequential ranging has no separate SFDU-7 block in the file: the
        # SFDU-7 fields *are* the measurement block, so from_trk234 reads the
        # time tags from there. write_observed_measurements has already
        # written them, converted from the epochs actually simulated, whereas
        # the aux time tags describe whatever pass was read, or the grid of
        # default_seqranging_aux, neither of which is the grid being
        # simulated. Overwriting with them would retag the measurements with
        # the wrong times (observed_measurements rebuilds its epochs from
        # these very columns), and could leave the block ragged. DopplerAux
        # writes its copies to its own aux_SFDU_16 block instead.
        dict_meas["outlier_flag"] = flags
        for key in ("ul_freq", "ul_zheight_corr", "dl_zheight_corr",
                    "transmit_time_tag_delay", "rcv_time_tag_delay", "array_delay",
                    "ul_stn_cal", "dl_stn_cal", "exc_scalar_num", "exc_scalar_den"):
            if key in source:
                dict_meas[key] = source[key].tolist()
