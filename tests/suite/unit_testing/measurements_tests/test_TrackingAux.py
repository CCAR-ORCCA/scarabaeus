# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =========================================#
#  Unit Tests for the TrackingAux classes  #
# =========================================#
import types

import numpy as np
import pytest

import scarabaeus as scb
from scarabaeus.measurements.MeasurementSpec import MeasurementSpec
from scarabaeus.measurements.TrackingAux import (
    DopplerAux,
    SequentialRangingAux,
    TrackingAux,
)

pytestmark = pytest.mark.skip(reason = 'SKIPPING WHOLE THING FOR NOW')

AuxDataError = TrackingAux.AuxDataError
BAND = scb.Measurement.DSN_BANDS["X"]
N = 4
COUNT_INTERVAL = 60.0  # [s]


# --------------------#
# region    Fixtures #
# --------------------#
def _fields(cls, n=N, *, ramp_start=900.0, time_tags=True, **changes):
    """Valid fields of ``cls`` for ``n`` observations a minute apart from
    second 1000 of day 100 of 2024, under a two-segment ramp table that
    starts at ``ramp_start`` on that day."""
    ru = BAND.range_unit
    fields = {
        "ul_freq": np.full(n, BAND.uplink_frequency.values),
        "ul_stn_cal": np.full(n, 1.5e-6),
        "dl_stn_cal": np.full(n, 2.5e-6),
        "ul_zheight_corr": np.full(n, 2.0),
        "dl_zheight_corr": np.full(n, 2.1),
        "transmit_time_tag_delay": np.zeros(n),
        "rcv_time_tag_delay": np.full(n, 1e-7),
        "M2_num": np.full(n, BAND.turnaround_num),
        "M2_den": np.full(n, BAND.turnaround_den),
        "exc_scalar_num": np.full(n, BAND.exciter_scalar_num),
        "exc_scalar_den": np.full(n, BAND.exciter_scalar_den),
        "scft_transpd_delay": 1000.0,
        "scft_transpd_delay_s": TrackingAux.transponder_delay_seconds(
            1000.0, BAND.ru_reference_frequency.values, ru
        ),
        "ramp_sec": np.array([ramp_start, ramp_start + 600.0]),
        "ramp_day": np.array([100, 100]),
        "ramp_freq": np.full(2, BAND.uplink_frequency.values),
        "ramp_rate": np.array([0.1, 0.1]),
        "ramp_type": np.array([2, 2]),
        "ramp_year": np.array([2024, 2024]),
    }
    if time_tags:
        fields.update(year=np.full(n, 2024), doy=np.full(n, 100),
                      sec=1000.0 + 60.0 * np.arange(n))
    if cls is DopplerAux:
        fields.update(Tc=np.full(n, COUNT_INTERVAL), RU=np.full(n, ru))
    else:
        fields.update(RU=np.full(n, ru), M=np.full(n, 2.0 ** 20),
                      rng_type=np.full(n, 2), version_num=np.full(n, 1))
    fields.update(changes)
    return fields


def _aux(cls, n=N, **kw):
    return cls(**_fields(cls, n, **kw))


BOTH = pytest.mark.parametrize("cls", [DopplerAux, SequentialRangingAux])
MEAS_NAME = {DopplerAux: "2W_doppler", SequentialRangingAux: "2W_sranging"}


def _measurement_block(aux):
    """The block write_observed_measurements builds before the aux is written."""
    return {"year": aux.year.tolist(), "doy": aux.doy.tolist(),
            "sec": aux.sec.tolist(), "meas": [0.0] * aux.n_obs,
            "outlier_flag": [0] * aux.n_obs}


def _bare_model(model_class):
    """A model instance without its constructor, enough to hold aux data."""
    model = object.__new__(model_class)
    model._aux = None
    return model


# endregion


# ----------------------#
# region    Validation #
# ----------------------#
class TestValidation:
    """Every malformed input is refused at construction, naming the field."""

    @BOTH
    def test_valid_fields_build(self, cls):
        aux = _aux(cls)
        assert aux.n_obs == N
        assert aux.ul_freq.dtype == float
        assert aux.doy.dtype.kind == "i"
        assert isinstance(aux.scft_transpd_delay, float)

    def test_base_class_is_abstract(self):
        with pytest.raises(TypeError, match="abstract"):
            TrackingAux(**_fields(DopplerAux))

    @BOTH
    def test_missing_required_field(self, cls):
        fields = _fields(cls)
        del fields["ul_stn_cal"]
        with pytest.raises(AuxDataError, match="ul_stn_cal"):
            cls(**fields)

    def test_class_specific_required_field(self):
        fields = _fields(DopplerAux)
        del fields["Tc"]
        with pytest.raises(AuxDataError, match="'Tc'"):
            DopplerAux(**fields)
        fields = _fields(SequentialRangingAux)
        del fields["M"]
        with pytest.raises(AuxDataError, match="'M'"):
            SequentialRangingAux(**fields)

    @BOTH
    def test_unknown_field(self, cls):
        with pytest.raises(AuxDataError, match="ul_frequency"):
            cls(**_fields(cls, ul_frequency=np.ones(N)))

    def test_field_of_the_other_class_is_unknown(self):
        with pytest.raises(AuxDataError, match="'Tc'"):
            SequentialRangingAux(**_fields(SequentialRangingAux, Tc=np.ones(N)))

    @BOTH
    def test_length_mismatch_names_the_fields(self, cls):
        with pytest.raises(AuxDataError, match="differing lengths") as err:
            cls(**_fields(cls, dl_stn_cal=np.zeros(N + 1)))
        assert f"{N + 1}: ['dl_stn_cal']" in str(err.value)

    @BOTH
    def test_empty_field(self, cls):
        with pytest.raises(AuxDataError, match=r"\['array_delay'\] are empty"):
            cls(**_fields(cls, array_delay=[]))

    @BOTH
    def test_non_numeric_field(self, cls):
        with pytest.raises(AuxDataError, match="'ul_freq' is not numeric"):
            cls(**_fields(cls, ul_freq=["x"] * N))

    @BOTH
    def test_scalar_field_takes_one_value(self, cls):
        with pytest.raises(AuxDataError, match="'scft_transpd_delay' is one value"):
            cls(**_fields(cls, scft_transpd_delay=[1.0, 2.0]))

    @BOTH
    def test_integer_field_takes_whole_numbers(self, cls):
        with pytest.raises(AuxDataError, match="'doy' has to be whole numbers"):
            cls(**_fields(cls, doy=np.full(N, 100.5)))

    @BOTH
    def test_ramp_fields_of_unequal_length(self, cls):
        with pytest.raises(AuxDataError, match="ramp-table fields") as err:
            cls(**_fields(cls, ramp_rate=[0.1]))
        assert "'ramp_rate': 1" in str(err.value)

    @BOTH
    def test_paired_fields_come_together(self, cls):
        fields = _fields(cls)
        del fields["exc_scalar_den"]
        with pytest.raises(AuxDataError, match="'exc_scalar_num' without 'exc_scalar_den'"):
            cls(**fields)
        fields = _fields(cls)
        del fields["doy"]
        with pytest.raises(AuxDataError, match="'sec' without 'doy'"):
            cls(**fields)

    @BOTH
    def test_single_value_is_broadcast(self, cls):
        aux = cls(**_fields(cls, ul_stn_cal=[3e-6], M2_num=BAND.turnaround_num))
        np.testing.assert_array_equal(aux.ul_stn_cal, np.full(N, 3e-6))
        np.testing.assert_array_equal(aux.M2_num, np.full(N, BAND.turnaround_num))

    @BOTH
    def test_single_time_tag_is_not_broadcast(self, cls):
        with pytest.raises(AuxDataError, match="time tag 'year' has 1 entry"):
            cls(**_fields(cls, year=[2024]))

    @BOTH
    def test_optional_fields_take_defaults(self, cls):
        aux = cls(**_fields(cls))
        np.testing.assert_array_equal(aux.array_delay, np.zeros(N))
        np.testing.assert_array_equal(aux.outlier_flag, np.zeros(N, dtype=int))

    @BOTH
    def test_none_leaves_an_optional_field_out(self, cls):
        aux = cls(**_fields(cls, exc_scalar_num=None, exc_scalar_den=None))
        assert aux.exc_scalar_num is None
        assert "exc_scalar_num" not in aux.to_dict()

    @BOTH
    def test_time_tags_are_optional(self, cls):
        """Hand-built aux data may give no time tags (and then no coverage check)."""
        aux = cls(**_fields(cls, time_tags=False, ramp_start=5000.0))
        assert aux.sec is None


# endregion


# -------------------------#
# region    Ramp coverage #
# -------------------------#
class TestRampCoverage:
    """The ramp table starts before every uplink it is queried for."""

    def test_doppler_window_opens_half_a_count_before(self):
        # First observation at 1000 s: its window opens at 970 s
        DopplerAux(**_fields(DopplerAux, ramp_start=970.0))
        with pytest.raises(AuxDataError, match="ramp table") as err:
            DopplerAux(**_fields(DopplerAux, ramp_start=970.5))
        assert "1 observation(s), the first at index 0" in str(err.value)
        assert "Extend the ramp" in str(err.value)

    def test_ranging_queries_at_its_time_tag(self):
        SequentialRangingAux(**_fields(SequentialRangingAux, ramp_start=1000.0))
        with pytest.raises(AuxDataError, match="ramp table"):
            SequentialRangingAux(**_fields(SequentialRangingAux, ramp_start=1000.5))

    @BOTH
    def test_light_time_moves_the_uplink_back(self, cls):
        lead = COUNT_INTERVAL / 2 if cls is DopplerAux else 0.0
        start = 1000.0 - lead - 20.0
        cls(light_time=20.0, **_fields(cls, ramp_start=start))
        with pytest.raises(AuxDataError, match="20.5 s of light time"):
            cls(light_time=20.5, **_fields(cls, ramp_start=start))

    @BOTH
    def test_check_can_be_skipped(self, cls):
        aux = cls(check_coverage=False, **_fields(cls, ramp_start=5000.0))
        assert aux.n_obs == N

    @BOTH
    def test_table_crossing_a_new_year(self, cls):
        """With years the table may start on the last day of the previous year;
        without them days of year compare wrongly, and the error says so."""
        fields = _fields(cls, year=np.full(N, 2025), doy=np.full(N, 1),
                         ramp_year=[2024, 2024], ramp_day=[366, 366],
                         ramp_sec=[86000.0, 86300.0])
        cls(**fields)
        del fields["ramp_year"]
        with pytest.raises(AuxDataError, match="crossing a new year needs both"):
            cls(**fields)


# endregion


# ---------------------------#
# region    Access and flags #
# ---------------------------#
class TestAccess:

    @BOTH
    def test_arrays_are_read_only(self, cls):
        aux = _aux(cls)
        with pytest.raises(ValueError):
            aux.ul_freq[0] = 1.0
        with pytest.raises(AttributeError, match=r"replace\(ul_freq=...\)"):
            aux.ul_freq = np.ones(N)

    @BOTH
    def test_unknown_attribute(self, cls):
        with pytest.raises(AttributeError, match="has no field 'ul_frequency'"):
            _aux(cls).ul_frequency

    @BOTH
    def test_constructor_copies_its_input(self, cls):
        fields = _fields(cls)
        aux = cls(**fields)
        fields["ul_stn_cal"][0] = 99.0
        assert aux.ul_stn_cal[0] == 1.5e-6

    @BOTH
    def test_outlier_flag_is_written_in_place(self, cls):
        aux = _aux(cls)
        flags = aux.outlier_flag
        flags[1] = 1
        aux.outlier_flag = [0, 0, 1, 0]
        assert aux.outlier_flag is flags
        np.testing.assert_array_equal(flags, [0, 0, 1, 0])

    @BOTH
    def test_outlier_flag_of_the_wrong_size(self, cls):
        with pytest.raises(AuxDataError, match=f"3 entries for {N} observations"):
            _aux(cls).outlier_flag = [0, 0, 1]

    @BOTH
    def test_replace(self, cls):
        aux = _aux(cls)
        changed = aux.replace(ul_stn_cal=np.full(N, 7e-6))
        np.testing.assert_array_equal(changed.ul_stn_cal, np.full(N, 7e-6))
        np.testing.assert_array_equal(aux.ul_stn_cal, np.full(N, 1.5e-6))
        assert changed.outlier_flag is not aux.outlier_flag
        with pytest.raises(AuxDataError, match="differing lengths"):
            aux.replace(ul_stn_cal=np.zeros(N + 1))

    @BOTH
    def test_select(self, cls):
        aux = _aux(cls)
        aux.outlier_flag[2] = 1
        part = aux.select(slice(1, 3))
        assert part.n_obs == 2
        np.testing.assert_array_equal(part.sec, aux.sec[1:3])
        np.testing.assert_array_equal(part.outlier_flag, [0, 1])
        np.testing.assert_array_equal(part.ramp_sec, aux.ramp_sec)
        assert part.scft_transpd_delay == aux.scft_transpd_delay
        mask = aux.select(np.array([True, False, False, True]))
        np.testing.assert_array_equal(mask.sec, aux.sec[[0, 3]])
        assert aux.select(2).n_obs == 1

    @BOTH
    def test_per_epoch(self, cls):
        aux = _aux(cls)
        assert aux.per_epoch(N) is aux
        one = _aux(cls, n=1)
        spread = one.per_epoch(5)
        assert spread.n_obs == 5
        assert spread.sec is None, "one time tag cannot describe five epochs"
        np.testing.assert_array_equal(spread.ul_freq, np.full(5, one.ul_freq[0]))
        with pytest.raises(AuxDataError, match="align_aux_to_epochs"):
            aux.per_epoch(N + 1)

    @BOTH
    def test_ramp_table(self, cls):
        aux = _aux(cls)
        table = aux.ramp_table()
        for column, key in zip(table, cls.RAMP_FIELDS + (cls.RAMP_YEAR_FIELD,)):
            np.testing.assert_array_equal(column, getattr(aux, key))

    @BOTH
    def test_equality(self, cls):
        assert _aux(cls) == _aux(cls)
        assert _aux(cls) != _aux(cls, ul_stn_cal=np.zeros(N))
        assert _aux(DopplerAux) != _aux(SequentialRangingAux)

    def test_package_exports(self):
        assert scb.DopplerAux is DopplerAux
        assert scb.SequentialRangingAux is SequentialRangingAux
        assert scb.TrackingAux is TrackingAux
        assert issubclass(DopplerAux.AuxDataError, ValueError)


# endregion


# ---------------------------------#
# region    Dictionary conversion #
# ---------------------------------#
class TestDict:

    @BOTH
    def test_round_trip(self, cls):
        aux = _aux(cls)
        assert cls.from_dict(aux.to_dict()) == aux

    @BOTH
    def test_to_dict_copies(self, cls):
        aux = _aux(cls)
        d = aux.to_dict()
        d["outlier_flag"][0] = 1
        assert aux.outlier_flag[0] == 0

    @pytest.mark.parametrize("cls, suffix, flag_key", [
        (DopplerAux, "SFDU16", "outlier_flag_doppler"),
        (SequentialRangingAux, "SFDU7", "outlier_flag_sranging"),
    ])
    def test_former_names(self, cls, suffix, flag_key):
        d = _fields(cls)
        for key in cls.TIME_TAG_FIELDS:
            d[f"{key}_{suffix}"] = d.pop(key)
        d[flag_key] = [0, 1, 0, 0]
        aux = cls.from_dict(d)
        np.testing.assert_array_equal(aux.sec, 1000.0 + 60.0 * np.arange(N))
        np.testing.assert_array_equal(aux.outlier_flag, [0, 1, 0, 0])

    def test_field_given_twice(self):
        d = _fields(DopplerAux, outlier_flag_doppler=np.zeros(N))
        d["outlier_flag"] = np.zeros(N)
        with pytest.raises(AuxDataError, match="'outlier_flag' is given twice"):
            DopplerAux.from_dict(d)

    def test_one_dict_serves_both(self):
        """Fields of the other kind of aux data are ignored, so the dict a
        test or script once shared between both models still loads."""
        d = _fields(SequentialRangingAux)
        d.update(Tc=np.full(N, COUNT_INTERVAL), outlier_flag_doppler=np.zeros(N),
                 outlier_flag_sranging=np.zeros(N))
        d.pop("outlier_flag", None)
        doppler = DopplerAux.from_dict(d)
        ranging = SequentialRangingAux.from_dict(d)
        np.testing.assert_array_equal(doppler.Tc, np.full(N, COUNT_INTERVAL))
        np.testing.assert_array_equal(ranging.M, np.full(N, 2.0 ** 20))

    def test_unknown_key(self):
        with pytest.raises(AuxDataError, match="'bogus' is not a field of DopplerAux"):
            DopplerAux.from_dict(_fields(DopplerAux, bogus=1.0))

    def test_without_time_tags(self):
        """The layout the station-estimation tests build: no time tags."""
        aux = SequentialRangingAux.from_dict(_fields(SequentialRangingAux, time_tags=False))
        assert aux.doy is None and aux.n_obs == N

    @BOTH
    def test_from_dict_checks_coverage_unless_told_not_to(self, cls):
        d = _fields(cls, ramp_start=5000.0)
        with pytest.raises(AuxDataError, match="ramp table"):
            cls.from_dict(d)
        assert cls.from_dict(d, check_coverage=False).n_obs == N


class TestDeprecatedDictView:

    @BOTH
    def test_reads_warn(self, cls):
        aux = _aux(cls)
        with pytest.warns(DeprecationWarning, match="Dictionary access"):
            assert aux["ul_freq"] is aux.ul_freq
        with pytest.warns(DeprecationWarning):
            assert "ramp_sec" in aux
        with pytest.warns(DeprecationWarning):
            assert set(aux.keys()) == set(aux.to_dict())
        with pytest.warns(DeprecationWarning):
            assert aux.get("bogus", 3) == 3
        with pytest.warns(DeprecationWarning), pytest.raises(KeyError):
            aux["bogus"]

    def test_former_names_read(self):
        aux = _aux(DopplerAux)
        with pytest.warns(DeprecationWarning):
            assert aux["outlier_flag_doppler"] is aux.outlier_flag
        with pytest.warns(DeprecationWarning):
            assert aux["sec_SFDU16"] is aux.sec

    @BOTH
    def test_writes_are_refused(self, cls):
        aux = _aux(cls)
        with pytest.raises(TypeError, match=r"read-only.*replace\(ul_freq=...\)"):
            aux["ul_freq"] = np.ones(N)


# endregion


# -------------------------#
# region    TRK-2-34 files #
# -------------------------#
class TestTrk234:
    """write_trk234 writes what from_trk234 reads back."""

    @staticmethod
    def _round_trip(aux, meas_name):
        dict_meas = _measurement_block(aux)
        trk = {meas_name: dict_meas}
        aux.write_trk234(trk, dict_meas)
        return trk, type(aux).from_trk234(trk, meas_name, band_spec=BAND)

    @staticmethod
    def _assert_same(read, written):
        assert set(read.to_dict()) == set(written.to_dict())
        for key, value in written.to_dict().items():
            np.testing.assert_allclose(getattr(read, key), value, rtol=1e-15,
                                       err_msg=key)

    def test_doppler(self):
        aux = _aux(DopplerAux)
        aux.outlier_flag[1] = 1
        trk, read = self._round_trip(aux, "2W_doppler")
        self._assert_same(read, aux)
        # The uplink fields go to SFDU 7, not to the ranging block's name, so
        # a file can hold the Doppler and the ranging of one pass
        uplink = trk["aux_SFDU_7"]
        assert "meas" not in uplink
        assert DopplerAux.UPLINK_RECORD not in trk
        np.testing.assert_array_equal(uplink["ul_freq"], aux.ul_freq)
        np.testing.assert_array_equal(trk["aux_SFDU_16"]["Tc"], aux.Tc)
        np.testing.assert_array_equal(trk["aux_SFDU_16"]["outlier_flag"], [0, 1, 0, 0])
        np.testing.assert_array_equal(trk["aux_SFDU_9"]["sec"], aux.ramp_sec)

    def test_sequential_ranging(self):
        aux = _aux(SequentialRangingAux)
        aux.outlier_flag[3] = 1
        trk, read = self._round_trip(aux, "2W_sranging")
        self._assert_same(read, aux)
        block = trk["2W_sranging"]
        np.testing.assert_array_equal(block["rng_modulo"], aux.M)
        np.testing.assert_array_equal(block["outlier_flag"], [0, 0, 0, 1])
        assert "aux_SFDU_16" not in trk

    def test_doppler_file_of_the_old_layout_reads(self):
        """Uplink fields under UPLINK_RECORD, as Doppler files used to be written."""
        aux = _aux(DopplerAux)
        trk, _ = self._round_trip(aux, "2W_doppler")
        trk[DopplerAux.UPLINK_RECORD] = trk.pop("aux_SFDU_7")
        self._assert_same(DopplerAux.from_trk234(trk, "2W_doppler", band_spec=BAND), aux)

    def test_doppler_and_ranging_share_a_file(self):
        """Each reads its own block back from one file holding both."""
        doppler, ranging = _aux(DopplerAux), _aux(SequentialRangingAux)
        doppler_block, ranging_block = _measurement_block(doppler), _measurement_block(ranging)
        trk = {"2W_doppler": doppler_block, "2W_sranging": ranging_block}
        doppler.write_trk234(trk, doppler_block)
        ranging.write_trk234(trk, ranging_block)
        self._assert_same(DopplerAux.from_trk234(trk, "2W_doppler", band_spec=BAND), doppler)
        self._assert_same(
            SequentialRangingAux.from_trk234(trk, "2W_sranging", band_spec=BAND), ranging
        )

    def test_ranging_keeps_the_written_time_tags(self):
        """The block's time tags are those of the epochs simulated, not the aux's."""
        aux = _aux(SequentialRangingAux)
        dict_meas = _measurement_block(aux)
        dict_meas["sec"] = [2000.0, 2060.0, 2120.0, 2180.0]
        aux.write_trk234({}, dict_meas)
        assert dict_meas["sec"] == [2000.0, 2060.0, 2120.0, 2180.0]

    @BOTH
    def test_flags_of_other_rows_are_left(self, cls):
        """Aux data of another number of rows does not overwrite their flags."""
        aux = _aux(cls)
        aux.outlier_flag[:] = 1
        dict_meas = {"year": [2024] * 3, "doy": [100] * 3,
                     "sec": [1000.0, 1060.0, 1120.0], "outlier_flag": [0, 1, 0]}
        aux.write_trk234({}, dict_meas)
        assert list(dict_meas["outlier_flag"]) == [0, 1, 0]

    @BOTH
    def test_one_observation_is_written_on_every_row(self, cls):
        one = _aux(cls, n=1)
        dict_meas = _measurement_block(_aux(cls))
        trk = {}
        one.write_trk234(trk, dict_meas)
        assert dict_meas[TrackingAux.TRANSPONDER_DELAY_FIELD] == [1000.0] * N
        assert "scft_transpd_delay" not in dict_meas

    @BOTH
    def test_the_dsn_transponder_delay_is_not_applied(self, cls):
        """
        The TRK-2-34 scft_transpd_delay [s] is already out of the range
        observable (Note 76): it is not taken as the delay, with a warning;
        the caller's delay is.
        """
        trk, _ = self._round_trip(_aux(cls), MEAS_NAME[cls])
        block = trk[MEAS_NAME[cls]]
        del block[TrackingAux.TRANSPONDER_DELAY_FIELD]
        block["scft_transpd_delay"] = [2.0e-6] * N

        with pytest.warns(UserWarning, match="not applied"):
            read = cls.from_trk234(trk, MEAS_NAME[cls], band_spec=BAND)
        assert read.scft_transpd_delay == 0.0

        with pytest.warns(UserWarning, match="not applied"):
            read = cls.from_trk234(trk, MEAS_NAME[cls], band_spec=BAND,
                                   sc_transponder_delay_RU=500.0)
        assert read.scft_transpd_delay == 500.0

    @BOTH
    def test_an_invalid_dsn_transponder_delay_is_ignored(self, cls, recwarn):
        """-1 marks an invalid value (TRK-2-34 Table 3-4), which may sit next to valid rows."""
        trk, _ = self._round_trip(_aux(cls), MEAS_NAME[cls])
        block = trk[MEAS_NAME[cls]]
        del block[TrackingAux.TRANSPONDER_DELAY_FIELD]
        block["scft_transpd_delay"] = [-1.0, 0.0, 0.0, 0.0]

        read = cls.from_trk234(trk, MEAS_NAME[cls], band_spec=BAND)

        assert read.scft_transpd_delay == 0.0
        assert not [w for w in recwarn if "scft_transpd_delay" in str(w.message)]

    @BOTH
    def test_a_written_delay_that_varies_within_the_pass_is_refused(self, cls):
        trk, _ = self._round_trip(_aux(cls), MEAS_NAME[cls])
        trk[MEAS_NAME[cls]][TrackingAux.TRANSPONDER_DELAY_FIELD] = [1000.0, 1000.0, 1000.0, 1.0]
        with pytest.raises(AuxDataError, match="varies within the pass"):
            cls.from_trk234(trk, MEAS_NAME[cls], band_spec=BAND)

    def test_missing_ramp_table(self):
        aux = _aux(DopplerAux)
        trk, _ = self._round_trip(aux, "2W_doppler")
        del trk["aux_SFDU_9"]
        with pytest.raises(AuxDataError, match="no ramp table"):
            DopplerAux.from_trk234(trk, "2W_doppler", band_spec=BAND)

    def test_missing_required_record_field(self):
        aux = _aux(DopplerAux)
        trk, _ = self._round_trip(aux, "2W_doppler")
        del trk["aux_SFDU_16"]
        with pytest.raises(AuxDataError, match="cnt_time"):
            DopplerAux.from_trk234(trk, "2W_doppler", band_spec=BAND)


class TestDopplerMode:
    """The Doppler mode of each observation, from the TRK-2-34 mode fields."""

    # Two-way with the uplink of the downlink station, nothing validated
    TWO_WAY_ROW = dict(prdx_mode=2, ul_prdx_stn=25, dl_dss_id=25, vld_dop_mode=0,
                       vld_ul_stn=0, vld_scft_coh=0)

    @pytest.mark.parametrize("changes, mode", [
        ({}, DopplerAux.TWO_WAY),
        ({"prdx_mode": 1, "ul_prdx_stn": 0}, DopplerAux.ONE_WAY),
        ({"prdx_mode": 3, "ul_prdx_stn": 26}, DopplerAux.THREE_WAY),
        # Predicted two-way on another station's uplink is three-way
        ({"ul_prdx_stn": 26}, DopplerAux.THREE_WAY),
        # An unknown uplink station does not contradict two-way
        ({"ul_prdx_stn": 0}, DopplerAux.TWO_WAY),
        # No predicts, and an unknown mode
        ({"prdx_mode": 0}, DopplerAux.UNKNOWN_MODE),
        ({"prdx_mode": 4}, DopplerAux.UNKNOWN_MODE),
        # A validated non-coherent downlink is one-way whatever the predicts
        ({"vld_scft_coh": 2}, DopplerAux.ONE_WAY),
        ({"vld_scft_coh": 3}, DopplerAux.ONE_WAY),
        ({"vld_scft_coh": 1}, DopplerAux.TWO_WAY),
        # The validated mode and uplink station override the predicts (Note 61)
        ({"vld_dop_mode": 1}, DopplerAux.ONE_WAY),
        ({"vld_dop_mode": 3, "vld_ul_stn": 34}, DopplerAux.THREE_WAY),
        ({"vld_dop_mode": 2, "vld_ul_stn": 34}, DopplerAux.THREE_WAY),
        ({"prdx_mode": 1, "ul_prdx_stn": 0, "vld_dop_mode": 2, "vld_ul_stn": 25},
         DopplerAux.TWO_WAY),
    ])
    def test_classify(self, changes, mode):
        assert DopplerAux.classify_doppler_mode(**(self.TWO_WAY_ROW | changes)) == mode

    def test_classify_takes_one_value_per_observation(self):
        modes = DopplerAux.classify_doppler_mode(
            prdx_mode=[0, 1, 2, 2], ul_prdx_stn=[0, 0, 25, 26], dl_dss_id=25
        )
        np.testing.assert_array_equal(
            modes, [DopplerAux.UNKNOWN_MODE, DopplerAux.ONE_WAY, DopplerAux.TWO_WAY,
                    DopplerAux.THREE_WAY]
        )

    def test_the_mode_fields_are_written_and_read_back(self):
        aux = _aux(DopplerAux, prdx_mode=[0, 1, 2, 2], ul_prdx_stn=[0, 0, 25, 25],
                   vld_dop_mode=0, vld_ul_stn=0, vld_scft_coh=[0, 0, 0, 2],
                   dl_dss_id=25)
        trk, read = TestTrk234._round_trip(aux, "2W_doppler")
        TestTrk234._assert_same(read, aux)
        assert trk["2W_doppler"]["prdx_mode"] == [0, 1, 2, 2]
        np.testing.assert_array_equal(
            read.doppler_mode(),
            [DopplerAux.UNKNOWN_MODE, DopplerAux.ONE_WAY, DopplerAux.TWO_WAY,
             DopplerAux.ONE_WAY],
        )

    def test_a_record_with_the_predicts_mode_alone_reads(self):
        """The validated fields and the uplink station default to 0 (unknown);
        the downlink station is the record's spice_id."""
        trk, _ = TestTrk234._round_trip(_aux(DopplerAux), "2W_doppler")
        trk["2W_doppler"].update(prdx_mode=[1, 2, 2, 2], spice_id=[25] * N)

        read = DopplerAux.from_trk234(trk, "2W_doppler", band_spec=BAND)

        np.testing.assert_array_equal(read.dl_dss_id, [25] * N)
        for key in ("ul_prdx_stn", "vld_dop_mode", "vld_ul_stn", "vld_scft_coh"):
            np.testing.assert_array_equal(getattr(read, key), [0] * N, err_msg=key)
        np.testing.assert_array_equal(
            read.doppler_mode(), [DopplerAux.ONE_WAY] + [DopplerAux.TWO_WAY] * 3
        )

    def test_a_record_without_the_mode_fields_has_no_mode(self):
        trk, read = TestTrk234._round_trip(_aux(DopplerAux), "2W_doppler")
        assert "prdx_mode" not in trk["2W_doppler"]
        assert read.prdx_mode is None
        with pytest.raises(AuxDataError, match="Doppler mode of its observations is unknown"):
            read.doppler_mode()

    def test_a_predicts_mode_without_a_downlink_station_is_refused(self):
        trk, _ = TestTrk234._round_trip(_aux(DopplerAux), "2W_doppler")
        trk["2W_doppler"]["prdx_mode"] = [2] * N
        with pytest.raises(AuxDataError, match="spice_id"):
            DopplerAux.from_trk234(trk, "2W_doppler", band_spec=BAND)

    def test_the_mode_fields_are_whole_numbers(self):
        with pytest.raises(AuxDataError, match="prdx_mode"):
            _aux(DopplerAux, prdx_mode=1.5, dl_dss_id=25)


class TestDefaults:
    """The aux data the models simulate with."""

    @staticmethod
    def _grids():
        sec = 1000.0 + 60.0 * np.arange(N)
        obs = {"year": [2024] * N, "doy": [100] * N, "sec": sec}
        ramp_sec = np.array([900.0, 1100.0, 1300.0])
        ramp = {"year": [2024] * 3, "day": [100] * 3, "sec": ramp_sec,
                "et": ramp_sec - ramp_sec[0]}
        return obs, ramp

    COMMON = dict(ramp_rate=0.5, ramp_type=2, transponder_delay=1000.0,
                  rcv_time_tag_delay=0.0, ul_station_cal=0.0, dl_station_cal=0.0)

    def test_doppler(self):
        obs, ramp = self._grids()
        aux = DopplerAux.defaults(obs, ramp, BAND, count_interval=COUNT_INTERVAL,
                                  **self.COMMON)
        assert aux.n_obs == N
        np.testing.assert_array_equal(aux.Tc, np.full(N, COUNT_INTERVAL))
        np.testing.assert_allclose(
            aux.ramp_freq, BAND.uplink_frequency.values + 0.5 * np.array([0.0, 200.0, 400.0])
        )

    def test_sequential_ranging(self):
        obs, ramp = self._grids()
        aux = SequentialRangingAux.defaults(obs, ramp, BAND, range_modulo=2.0 ** 20,
                                            ranging_type=2, ranging_version=1,
                                            **self.COMMON)
        np.testing.assert_array_equal(aux.M, np.full(N, 2.0 ** 20))
        np.testing.assert_array_equal(aux.RU, np.full(N, BAND.range_unit))

    def test_doppler_checks_the_window(self):
        obs, ramp = self._grids()
        with pytest.raises(AuxDataError, match="ramp table"):
            DopplerAux.defaults(obs, ramp, BAND, count_interval=240.0, **self.COMMON)


# endregion


# ----------------------------------------------#
# region    Models, observations and the spec #
# ----------------------------------------------#
class TestModels:

    @pytest.mark.parametrize("model_class, aux_class", [
        (scb.DopplerReal, DopplerAux),
        (scb.SequentialRangingReal, SequentialRangingAux),
    ])
    def test_aux_class(self, model_class, aux_class):
        assert model_class.AUX_CLASS is aux_class
        model = _bare_model(model_class)
        aux = _aux(aux_class)
        model.aux = aux
        assert model.aux is aux

    def test_the_other_class_is_refused(self):
        model = _bare_model(scb.DopplerReal)
        with pytest.raises(TypeError, match="takes a DopplerAux, got a SequentialRangingAux"):
            model.aux = _aux(SequentialRangingAux)

    def test_dict_is_converted_with_a_warning(self):
        model = _bare_model(scb.SequentialRangingReal)
        with pytest.warns(DeprecationWarning, match="Auxiliary data as a dict"):
            model.aux = _fields(SequentialRangingAux)
        assert isinstance(model.aux, SequentialRangingAux)

    def test_computed_measurements_dict_is_a_deprecated_alias(self):
        model = _bare_model(scb.DopplerReal)
        aux = _aux(DopplerAux)
        with pytest.warns(DeprecationWarning, match="computed_measurements_dict"):
            model.computed_measurements_dict = aux
        assert model.aux is aux
        with pytest.warns(DeprecationWarning, match="computed_measurements_dict"):
            assert model.computed_measurements_dict is aux

    def test_none_clears(self):
        model = _bare_model(scb.DopplerReal)
        model.aux = _aux(DopplerAux)
        model.aux = None
        assert model.aux is None

    def test_obs_data_alias(self):
        aux = _aux(DopplerAux)
        obs = scb.ObsData(None, aux.sec, None, aux.outlier_flag, aux)
        assert obs.aux is aux is obs.aux_dict


class TestOneFlagArray:
    """Flagging an observation changes the one array the aux data owns."""

    @staticmethod
    def _leaf(aux, flags, model_aux=None):
        obs = scb.ObsData(None, np.arange(N, dtype=float), None, flags, aux)
        return types.SimpleNamespace(observed_meas=obs,
                                     model=types.SimpleNamespace(aux=model_aux))

    def test_shared_array_is_flagged_in_place(self):
        aux = _aux(DopplerAux)
        leaf = self._leaf(aux, aux.outlier_flag)
        MeasurementSpec._write_flags_to_observations(leaf, [2])
        assert leaf.observed_meas.meas_outliers is aux.outlier_flag
        np.testing.assert_array_equal(aux.outlier_flag, [0, 0, 1, 0])

    def test_separate_array_is_linked(self):
        """Observations built with their own flag array are joined to the aux's."""
        aux = _aux(SequentialRangingAux)
        leaf = self._leaf(aux, np.array([1.0, 0.0, 0.0, 0.0]))
        MeasurementSpec._write_flags_to_observations(leaf, [3])
        assert leaf.observed_meas.meas_outliers is aux.outlier_flag
        np.testing.assert_array_equal(aux.outlier_flag, [1, 0, 0, 1])

    def test_model_aux_when_the_observations_carry_none(self):
        aux = _aux(DopplerAux)
        leaf = self._leaf(None, np.zeros(N), model_aux=aux)
        MeasurementSpec._write_flags_to_observations(leaf, [0])
        assert leaf.observed_meas.meas_outliers is aux.outlier_flag
        np.testing.assert_array_equal(aux.outlier_flag, [1, 0, 0, 0])

    def test_aux_of_other_observations_is_left(self):
        aux = _aux(DopplerAux, n=2)
        flags = np.zeros(N)
        leaf = self._leaf(None, flags, model_aux=aux)
        MeasurementSpec._write_flags_to_observations(leaf, [3])
        assert leaf.observed_meas.meas_outliers is flags
        np.testing.assert_array_equal(aux.outlier_flag, [0, 0])

    def test_written_file_carries_the_edit(self):
        """Flag, then write: the tracking file gets the post-edit flags."""
        aux = _aux(DopplerAux)
        leaf = self._leaf(aux, aux.outlier_flag)
        MeasurementSpec._write_flags_to_observations(leaf, [1])
        dict_meas = _measurement_block(aux)
        trk = {"2W_doppler": dict_meas}
        aux.write_trk234(trk, dict_meas)
        assert list(dict_meas["outlier_flag"]) == [0, 1, 0, 0]
        assert list(trk["aux_SFDU_16"]["outlier_flag"]) == [0, 1, 0, 0]


# endregion
