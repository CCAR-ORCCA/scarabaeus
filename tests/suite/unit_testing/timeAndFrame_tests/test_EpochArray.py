# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =======================================#
#  Unit Tests for the EpochArray class  #
# =======================================#
import scarabaeus as scb
import spiceypy as spice
from scarabaeus.units.ArrayWUnits import ArrayWUnits as awu
from scarabaeus.timeAndFrame.EpochArray import EpochArray
import pytest
import numpy as np
from fractions import Fraction

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, kg, sec, hr, day = scb.Units.get_units(["km", "kg", "sec", "hr", "day"])
J2000 = scb.Frame("J2000")


# --------------------#
# region    Fixtures #
# --------------------#
# setup
@pytest.fixture
def epoch():
    """Epoch to define state."""
    return scb.EpochArray("2000 JAN 01 00:00:00.000", "TDB")


@pytest.fixture
def lsk(test_data):
    """Leap seconds for UTC strings, loaded here because another test module
    may have cleared the kernel pool earlier in the session."""
    spice.furnsh(str(test_data / "kernels/lsk/naif0012.tls"))


# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
def test_um(test_data):
    data_dir = test_data
    assert data_dir.exists()

class TestConstruction:

    def test_initialization(self, epoch):
        """Skipped: EpochArray construction is covered in test_times.py."""
        pass
        # pytest.skip(
        #     "See system_testing/integration_testing/test_times.py for other EpochArray tests."
        # )
        pytest.skip('FIX')

    def test_split_fractional(self):
        """_split_fractional_part splits a float into integer and fractional parts."""
        fractional = 123.456
        split = EpochArray._split_fractional_part(fractional)
        assert split[0] == pytest.approx(123.0, 1e-6)
        assert split[1] == pytest.approx(0.456, 1e-6)

    def test_properties(self):
        """prec, disp_len, and sc_id return the values given at construction."""
        e = scb.EpochArray("2000 JAN 01 00:00:00.000", "TDB", prec=10, disp_len=20, sc_id=-64)
        assert e.prec == 10
        assert e.disp_len == 20
        assert e.sc_id == -64

    @pytest.mark.parametrize(
        "args, kwargs, error, match",
        [
            (
                ("2000 JAN 01 00:00:00.000", "TT"),
                {},
                TypeError,
                "String input not supported for",
            ),
            (
                (1000.0, "SCLK"),
                {"sc_id": -64},
                Exception,
                None,
            ),
            (
                ([None], "TDB"),
                {},
                TypeError,
                "Unsupported time input type",
            ),
        ],
        ids=[
            "String Input Unsupported System",
            "SCLK Attempts Conversion",
            "Unsupported Element Type",
        ],
    )
    def test_invalid_construction_input_raises(self, args, kwargs, error, match):
        pytest.skip('FIX ERROR')
        """Invalid time/system combinations raise the appropriate exception at construction."""
        with pytest.raises(error, match=match):
            scb.EpochArray(*args, **kwargs)


class TestSingleEpochIteration:
    """A single epoch (epochs[0]) is a 0-d EpochArray: iterating it must fail
    loudly instead of running zero times (issue #626)."""

    def test_iterating_a_single_epoch_raises(self):
        single = scb.EpochArray(np.array([0.0, 60.0]), sys="TDB")[0]
        with pytest.raises(TypeError, match="0-d EpochArray"):
            list(single)

    def test_iterating_an_array_yields_each_epoch(self):
        epochs = scb.EpochArray(np.array([0.0, 60.0, 120.0]), sys="TDB")
        assert [float(e.et) for e in epochs] == [0.0, 60.0, 120.0]

    def test_atleast_1d(self):
        epochs = scb.EpochArray(np.array([0.0, 60.0]), sys="TDB")
        single = epochs[1].atleast_1d()
        assert single.shape == (1,)
        assert float(single.et[0]) == 60.0
        assert epochs.atleast_1d() is epochs


class TestIsoStrings:
    """ISO timestamps read as TDB, which SPICE does not take with a time
    system appended (issue #597)."""

    @pytest.mark.parametrize("iso", [
        "2018-06-01T00:00:00",
        "2018-06-01T00:00",
        "2018-152T00:00:00",
    ])
    def test_iso_tdb_matches_calendar_string(self, iso):
        expected = scb.EpochArray("2018 JUN 01 00:00:00", sys="TDB")
        assert scb.EpochArray(iso, sys="TDB").et == expected.et

    def test_iso_tdb_keeps_fractional_seconds(self):
        expected = scb.EpochArray("2016 DEC 31 23:59:59.25", sys="TDB")
        assert scb.EpochArray("2016-12-31T23:59:59.25", sys="TDB").et == expected.et

    def test_iso_tdb_in_an_array(self):
        epochs = scb.EpochArray(["2018-06-01T00:00:00", "2018-06-02T00:00:00"], sys="TDB")
        np.testing.assert_array_equal(np.diff(epochs.et), [86400.0])

    def test_unparsable_string_still_raises(self):
        with pytest.raises(spice.utils.exceptions.SpiceyError):
            scb.EpochArray("not a date", sys="TDB")


class TestTwoPartEpoch:
    """(high, low) epoch helpers, checked against exact rational arithmetic."""

    @pytest.mark.parametrize(
        "a, b",
        [(8.4e8 + 0.123456789, 32.184001657), (1.0, 1e-17), (-3.5, 3.5), (8.4e8, -1234.56789)],
    )
    def test_two_sum_is_exact(self, a, b):
        s, e = EpochArray._two_sum(a, b)
        assert s == a + b
        assert Fraction(s) + Fraction(e) == Fraction(a) + Fraction(b)

    def test_add_duration_keeps_the_rounding(self):
        """A plain float sum near 8.4e8 s loses up to ~60 ns; the pair keeps it to < 1e-20 s."""
        rng = np.random.default_rng(0)
        worst_float = 0.0
        for _ in range(1000):
            t_h = 8.4e8 + rng.uniform(0.0, 86400.0)
            t_l = rng.uniform(-0.5, 0.5) * np.spacing(t_h)
            dt = rng.uniform(-3000.0, 3000.0)
            exact = Fraction(t_h) + Fraction(t_l) + Fraction(dt)

            h, l = EpochArray._add_duration(t_h, t_l, dt)
            assert abs(float(Fraction(h) + Fraction(l) - exact)) < 1e-20
            assert abs(l) <= np.spacing(h) / 2  # h is the nearest float
            worst_float = max(worst_float, abs(float(Fraction(t_h + dt) - exact)))
        assert worst_float > 1e-8


class TestSystemValidation:
    def test_invalid_system(self):
        """
        Verifies that constructing an EpochArray with an unrecognized time
        system raises a ValueError.
        """
        with pytest.raises(ValueError, match="Received unknown time system"):
            scb.EpochArray("2000 JAN 01 00:00:00.000", "NOT_A_SYSTEM")

    def test_sclk_without_sc_id(self):
        """
        Verifies that constructing an EpochArray with system="SCLK" but no
        associated spacecraft ID raises an error.
        """
        with pytest.raises(Exception, match="Cannot define the requested epoch in SCLK"):
            scb.EpochArray(0.0, "SCLK")


@pytest.mark.usefixtures("lsk")
class TestSystemLabel:
    """A trailing time-system label must agree with ``sys`` (issue #569)."""

    DATE = "2020 JAN 01 00:00:00.000"

    @pytest.mark.parametrize(
        "label, sys",
        [
            ("UTC", "TDB"),
            ("PST", "TDB"),
            ("TDT", "ET"),
            ("TDB", "UTC"),
            ("tdt", "UTC"),
            ("UTC", "TT"),
        ],
    )
    def test_mismatch_errors(self, label, sys):
        """A label naming another system raises instead of being ignored."""
        with pytest.raises(ValueError, match="labelled"):
            scb.EpochArray(f"{self.DATE} {label}", sys)

    def test_mismatch_in_array(self):
        """One mislabelled string in an array is enough to raise."""
        with pytest.raises(ValueError, match="labelled UTC"):
            scb.EpochArray([self.DATE, f"{self.DATE} UTC"], "TDB")

    @pytest.mark.parametrize("label", ["TDB", "tdb"])
    @pytest.mark.parametrize("sys", ["TDB", "ET"])
    def test_matching_tdb_label(self, label, sys):
        """A TDB label on a TDB string gives the same epoch as no label."""
        labelled = scb.EpochArray(f"{self.DATE} {label}", sys)
        assert labelled.et == scb.EpochArray(self.DATE, sys).et

    def test_matching_utc_label(self):
        """A UTC label on a UTC string gives the same epoch as no label."""
        labelled = scb.EpochArray(f"{self.DATE} UTC", "UTC")
        assert labelled.et == scb.EpochArray(self.DATE, "UTC").et

    def test_utc_offset_and_zone_kept(self):
        """UTC offsets and zones still shift the epoch as SPICE reads them."""
        plain = scb.EpochArray(self.DATE, "UTC").et
        assert scb.EpochArray(f"{self.DATE} UTC+5", "UTC").et == pytest.approx(
            plain - 5 * 3600.0
        )
        assert scb.EpochArray(f"{self.DATE} PST", "UTC").et == pytest.approx(
            plain + 8 * 3600.0
        )


class TestTimesProperty:
    @pytest.mark.parametrize(
        "representation, expected_substring",
        [
            ("DOY", "2000-001 // 00:00:00"),
            ("ISOC", "2000-01-01T00:00:00"),
            ("ISOD", "2000-001T00:00:00"),
            ("JDTDB", "2451544.5"),
        ],
    )
    def test_representations(self, epoch, representation, expected_substring):
        """
        Verifies that the DOY, ISOC, ISOD, and JDTDB representations
        return the correctly formatted value for a non-SCLK epoch. Calendar
        strings are rendered in the epoch's own time system (TDB here), not
        in UTC.
        """
        epoch._representation = representation
        assert expected_substring in str(epoch.times)
    # @pytest.mark.parametrize(
    #     "representation, expected_substring",
    #     [
    #         ("DOY", "1999-365"),
    #         ("ISOC", "1999-12-31"),
    #         ("ISOD", "1999-365"),
    #         ("JDTDB", "2451544.5"),
    #     ],
    # )
    # def test_representations(self, epoch, representation, expected_substring):
    #     """
    #     Verifies that the DOY, ISOC, ISOD, and JDTDB representations
    #     return the correctly formatted value for a non-SCLK epoch.
    #     """
    #     epoch._representation = representation
    #     assert expected_substring in str(epoch.times)

    def test_utc_num_is_tdb_seconds(self):
        """UTC has no numerical form of its own, so a UTC epoch with
        rep="NUM" gives its TDB seconds past J2000."""
        epoch = scb.EpochArray("2000 JAN 01 00:00:00.000", "UTC", rep="NUM")
        assert float(epoch.times) == spice.str2et("2000 JAN 01 00:00:00.000")

    @pytest.mark.parametrize(
        "representation",
        ["CAL", "DOY", "ISOC", "ISOD", "JDTDB", "JED", "JDTDT", "JDUTC"],
    )
    def test_sclk_representation_errors(self, epoch, representation):
        """
        Verifies that requesting any non-AWU/NUM representation for an
        SCLK-system epoch raises the internal SCLKError, since SCLK ticks
        can't be converted to those formats. A real SCLK EpochArray can't
        be constructed in this environment (no SCLK kernel in the locked
        generic kernel set, confirmed via a diagnostic run), so [system]
        is set directly to exercise just this branch.
        """
        epoch._system = "SCLK"
        epoch._representation = representation
        with pytest.raises(Exception, match="Cannot convert from SCLK ticks"):
            epoch.times

    def test_sclk_awu_attempts_conversion(self, epoch):
        """
        Verifies that requesting the AWU representation for an SCLK-system
        epoch reaches the tick-to-time conversion call rather than being
        blocked by an early representation check (unlike CAL/DOY/etc.). A
        real SCLK EpochArray can't be constructed in this environment (no
        SCLK kernel in the locked generic kernel set), so this only
        confirms the conversion is attempted, not a successful return.
        """
        epoch._system = "SCLK"
        epoch._sc_id = -64
        epoch._representation = "AWU"
        with pytest.raises(Exception):
            epoch.times

    @pytest.mark.parametrize(
        "system, times, sc_id",
        [
            ("TT", "2000 JAN 01 00:00:00.000", None),
            ("TT", ["2000 JAN 01 00:00:00.000", "2000 JAN 02 00:00:00.000"], None),
            ("SCLK", "2000 JAN 01 00:00:00.000", -64),
            ("SCLK", ["2000 JAN 01 00:00:00.000", "2000 JAN 02 00:00:00.000"], -64),
        ],
        ids=[
            "Non-SCLK Scalar",
            "Non-SCLK Array",
            "SCLK Scalar Attempts Conversion",
            "SCLK Array Attempts Conversion",
        ],
    )
    def test_in_sys(self, system, times, sc_id):
        """
        Verifies that _times_in_sys converts a non-SCLK system correctly
        for both scalar and array epochs, and that it reaches the real
        SCLK tick-to-time conversion call (spice.sce2c) for both scalar
        and array SCLK epochs. A real SCLK EpochArray can't be constructed
        in this environment (no SCLK kernel in the locked generic kernel
        set), so the SCLK cases only confirm the conversion is attempted.
        """
        epoch = scb.EpochArray(times, "TDB")
        epoch._system = system
        epoch._sc_id = sc_id
        epoch._representation = "AWU"

        if system == "SCLK":
            with pytest.raises(Exception):
                epoch.times
        else:
            result = epoch.times
            assert result.values is not None


class TestRepValidation:
    @pytest.mark.parametrize(
        "rep, error, match",
        [
            ("NOT_A_REP", Exception, "Unrecognized time representation"),
            (123, TypeError, "Received unsupported representation input"),
        ],
        ids=["Unrecognized Representation", "Non-String Representation"],
    )
    def test_input_errors(self, rep, error, match):
        """
        Verifies that constructing an EpochArray with an unrecognized
        representation or a non-string representation raises the
        appropriate exception.
        """
        with pytest.raises(error, match=match):
            scb.EpochArray("2000 JAN 01 00:00:00.000", "TDB", rep=rep)

    @pytest.mark.parametrize(
        "spice_error, expected_error, match",
        [
            ("SPICE(MISSINGTIMEINFO): no LSK loaded", Exception, "leapsecond kernel"),
            ("SPICE(SOMEOTHERERROR): unrelated", Exception, "SOMEOTHERERROR"),
        ],
        ids=["Missing LSK", "Other et2utc Error"],
    )
    def test_lsk_check_errors(self, mocker, spice_error, expected_error, match):
        """
        Verifies that _validate_and_set_rep raises a descriptive error when
        its LSK sanity check fails due to a missing leapsecond kernel, and
        re-raises the original exception for any other failure. LSK is
        always loaded in this environment, so spice.et2utc is mocked to
        force both branches.
        """
        mocker.patch("spiceypy.et2utc", side_effect=Exception(spice_error))
        with pytest.raises(expected_error, match=match):
            scb.EpochArray("2000 JAN 01 00:00:00.000", "TDB", rep="CAL")


class TestItemAccess:
    def test_getitem_scalar_raises(self, epoch):
        """
        Verifies that indexing a 0-dimensional (scalar) EpochArray raises
        an IndexError.
        """
        with pytest.raises(IndexError, match="too many indices"):
            epoch[0]

    def test_setitem_raises(self, epoch):
        """
        Verifies that item assignment raises the intended "not supported"
        exception (rather than a generic Python TypeError about argument
        count, which happened before __setitem__'s missing [value]
        parameter was fixed).
        """
        with pytest.raises(Exception, match="__setitem__ currently not supported"):
            epoch[0] = 5


class TestArithmeticErrors:
    @pytest.mark.parametrize(
        "other, error, match",
        [
            (awu(5.0, kg), ValueError, "Cannot add an ArrayWUnits with"),
            (5, TypeError, "unsupported operand type"),
        ],
        ids=["Non-Time Dimension", "Non-ArrayWUnits Operand"],
    )
    def test_add_errors(self, epoch, other, error, match):
        """
        Verifies that adding an ArrayWUnits with a non-Time dimension
        raises a ValueError, and adding a non-ArrayWUnits object raises a
        TypeError.
        """
        with pytest.raises(error, match=match):
            epoch + other

    @pytest.mark.parametrize(
        "other, error, match",
        [
            (awu(5.0, kg), ValueError, "Cannot subtract an ArrayWUnits with"),
            ("not valid", TypeError, "unsupported operand type"),
        ],
        ids=["Non-Time Dimension", "Unsupported Operand Type"],
    )
    def test_sub_errors(self, epoch, other, error, match):
        """
        Verifies that subtracting an ArrayWUnits with a non-Time dimension
        raises a ValueError, and subtracting an unsupported type (neither
        EpochArray nor ArrayWUnits) raises a TypeError.
        """
        with pytest.raises(error, match=match):
            epoch - other

    @pytest.mark.parametrize(
        "op",
        [
            lambda e: e * 2,
            lambda e: 2 * e,
            lambda e: e / 2,
            lambda e: 2 / e,
            lambda e: e**2,
        ],
        ids=["__mul__", "__rmul__", "__truediv__", "__rtruediv__", "__pow__"],
    )
    def test_unsupported_operators(self, epoch, op):
        """
        Verifies that multiplication, reverse multiplication, division,
        reverse division, and exponentiation are all undefined for
        EpochArray and raise an ArithmeticError.
        """
        with pytest.raises(ArithmeticError):
            op(epoch)


class TestEquality:
    def test_non_epocharray_error(self, epoch):
        """
        Verifies that comparing an EpochArray to a non-EpochArray object
        raises a TypeError.
        """
        with pytest.raises(TypeError, match="Equality is not defined for EpochArray"):
            epoch == "not an epoch"

    @pytest.mark.parametrize(
        "other_time, other_system, expected",
        [
            ("2000 JAN 01 00:00:00.000", "TDB", True),
            ("2000 JAN 02 00:00:00.000", "TDB", False),
        ],
        ids=["Same Time and System", "Different Time"],
    )
    def test_eq_and_ne(self, epoch, other_time, other_system, expected):
        """
        Verifies that two EpochArrays compare equal only when both their
        times and systems match, and that __ne__ is the exact opposite.
        """
        other = scb.EpochArray(other_time, other_system)
        assert (epoch == other) == expected
        assert (epoch != other) == (not expected)

    def test_different_system(self, epoch):
        """
        Verifies that two EpochArrays with the same displayed time but
        different systems compare unequal. Uses ET, which is numerically
        synonymous with TDB (no conversion applied), so the two epochs'
        displayed times match exactly and only the system differs --
        isolating this branch from the earlier time-mismatch check.
        """
        other = scb.EpochArray("2000 JAN 01 00:00:00.000", "TDB")
        other._system = "ET"
        assert (epoch == other) is False
        assert (epoch != other) is True


class TestOrdering:
    """``<``, ``<=``, ``>``, ``>=`` and ``compare`` (issue #582)."""

    @pytest.fixture
    def three(self):
        """Three epochs one day apart, in TDB."""
        return scb.EpochArray([0.0, 86400.0, 172800.0], "TDB")

    def test_scalar_returns_bool(self, epoch):
        """Two single epochs give plain Python bools."""
        later = epoch + awu(1.0, sec)
        assert (epoch < later) is True
        assert (epoch <= later) is True
        assert (epoch > later) is False
        assert (epoch >= later) is False
        assert (epoch <= epoch) is True
        assert (epoch >= epoch) is True
        assert (epoch < epoch) is False

    def test_array_vs_scalar_is_mask(self, three):
        """An array against one epoch gives a boolean mask."""
        mid = three[1]
        np.testing.assert_array_equal(three < mid, [True, False, False])
        np.testing.assert_array_equal(three >= mid, [False, True, True])
        np.testing.assert_array_equal(mid > three, [True, False, False])
        selected = three[three > mid]
        assert selected.size == 1
        assert selected.et[0] == three.et[2]

    def test_same_shape_elementwise(self, three):
        """Two arrays of the same shape compare element by element."""
        other = scb.EpochArray([10.0, 86400.0, 0.0], "TDB")
        np.testing.assert_array_equal(three < other, [True, False, False])
        np.testing.assert_array_equal(three <= other, [True, True, False])
        np.testing.assert_array_equal(three > other, [False, False, True])

    def test_length_one_broadcasts(self, three):
        """A length-1 array counts as a single epoch."""
        one = scb.EpochArray([86400.0], "TDB")
        np.testing.assert_array_equal(three < one, [True, False, False])

    def test_mismatched_shapes_error(self, three):
        """Arrays of different lengths cannot be paired up."""
        two = scb.EpochArray([0.0, 1.0], "TDB")
        with pytest.raises(ValueError, match="same shape"):
            three < two
        with pytest.raises(ValueError, match="same shape"):
            three.compare(two)

    @pytest.mark.parametrize(
        "other", [0.0, awu(0.0, sec), "2000 JAN 01"], ids=["float", "AWU", "str"]
    )
    def test_non_epocharray_error(self, epoch, other):
        """Only EpochArrays can be ordered against an EpochArray."""
        with pytest.raises(TypeError, match="not supported between an EpochArray"):
            epoch < other
        with pytest.raises(TypeError, match="not supported between an EpochArray"):
            epoch.compare(other)

    def test_across_time_systems(self, lsk):
        """Epochs in different systems compare by the instant they name."""
        tdb = scb.EpochArray("2020 JAN 01 00:00:00.000", "TDB")
        # 00:00:00 UTC is 69.184 s after 00:00:00 TDB on that date
        utc = scb.EpochArray("2020 JAN 01 00:00:00.000", "UTC")
        assert (tdb < utc) is True
        assert tdb.compare(utc) == "before"
        assert utc.compare(utc.to("TDB")) == "same"
        # same instant, different system: 'same' but not ==
        assert utc != utc.to("TDB")

    def test_compare_values(self, three):
        """compare gives 'before', 'after' or 'same'."""
        mid = three[1]
        assert mid.compare(mid) == "same"
        assert isinstance(mid.compare(mid), str)
        np.testing.assert_array_equal(
            three.compare(mid), ["before", "same", "after"]
        )

    def test_compare_tolerance(self, epoch):
        """Epochs within tol are 'same'; tol may be seconds or a time AWU."""
        near = epoch + awu(0.5, sec)
        assert epoch.compare(near) == "before"
        assert epoch.compare(near, tol=1.0) == "same"
        assert epoch.compare(near, tol=0.5) == "same"
        assert epoch.compare(near, tol=awu(1.0, hr)) == "same"
        assert near.compare(epoch, tol=0.1) == "after"

    @pytest.mark.parametrize(
        "tol, match",
        [(-1.0, "non-negative"), (awu(1.0, km), "units of time")],
        ids=["negative", "not time"],
    )
    def test_compare_bad_tolerance(self, epoch, tol, match):
        """A negative or non-time tolerance is rejected."""
        with pytest.raises(ValueError, match=match):
            epoch.compare(epoch, tol=tol)


class TestTo:

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, ValueError),
            ({"sys": "TT"}, ("TT", "AWU")),
            ({"rep": "CAL"}, ("TDB", "CAL")),
        ],
        ids=["No Args Error", "System Only", "Representation Only"],
    )
    def test_to(self, epoch, kwargs, expected):
        """to() requires a new system or representation, keeping the other unchanged."""
        if isinstance(expected, type) and issubclass(expected, Exception):
            with pytest.raises(expected, match="Received neither a new time system"):
                epoch.to(**kwargs)
        else:
            result = epoch.to(**kwargs)
            assert (result.system, result._representation) == expected


class TestDictConversion:
    def test_to_dict(self, epoch):
        """
        Verifies that to_dict serializes the internal ET value, shape,
        system, representation, and spacecraft ID into a plain dict.
        """
        assert epoch.to_dict() == {
            "et": [-43200.0],
            "shape": [],
            "system": "TDB",
            "representation": "AWU",
            "sc_id": None,
        }

    @pytest.mark.parametrize(
        "times, override_system",
        [
            ("2000 JAN 01 00:00:00.000", None),
            (["2000 JAN 01 00:00:00.000", "2000 JAN 02 00:00:00.000"], None),
            ("2000 JAN 01 00:00:00.000", "TT"),
        ],
        ids=["Scalar Roundtrip", "Array Roundtrip", "Non-ET System Restored"],
    )
    def test_from_dict(self, times, override_system):
        """
        Verifies that from_dict reconstructs an EpochArray from a dict
        produced by to_dict, for scalar and array shapes, and correctly
        restores a non-ET display system.
        """
        original = scb.EpochArray(times, "TDB")
        d = original.to_dict()
        if override_system:
            d["system"] = override_system

        reconstructed = scb.EpochArray.from_dict(d)

        assert np.array_equal(reconstructed._times, original._times)
        assert reconstructed.system == (override_system or "TDB")


class TestDuration:

    @pytest.mark.parametrize(
        "epoch_times, units, expected",
        [
            (["2000 JAN 01 00:00:00.000", "2000 JAN 01 00:00:00.000"], None, "non_chron"),
            ("2000 JAN 01 00:00:00.000", None, "scalar"),
            (["2000 JAN 02 00:00:00.000", "2000 JAN 01 00:00:00.000"], None, "non_chron"),
            (["2000 JAN 01 00:00:00.000", "2000 JAN 02 00:00:00.000"], 123, TypeError),
            (["2000 JAN 01 00:00:00.000", "2000 JAN 02 00:00:00.000"], kg, ValueError),
            (["2000 JAN 01 00:00:00.000", "2000 JAN 02 00:00:00.000"], sec, 86400.0),
            (["2000 JAN 01 00:00:00.000", "2000 JAN 02 00:00:00.000"], hr, 24.0),
            (["2000 JAN 01 00:00:00.000", "2000 JAN 02 00:00:00.000"], "hr", 24.0),
            (["2000 JAN 01 00:00:00.000", "2000 JAN 02 00:00:00.000"], None, 86400.0),
        ],
        ids=[
            "Identical Times Non-Chronological",
            "Scalar Epoch Error",
            "Reversed Times Non-Chronological",
            "Invalid Units Type",
            "Wrong Dimension",
            "Units Object (sec)",
            "Units Object (hr)",
            "String Units",
            "Default Units",
        ],
    )
    def test_duration(self, epoch_times, units, expected):
        """duration() raises for scalar/non-chronological epochs and computes elapsed time in the requested units."""
        e = scb.EpochArray(epoch_times, "TDB")

        if isinstance(expected, type) and issubclass(expected, Exception):
            with pytest.raises(expected):
                e.duration(units) if units is not None else e.duration()
        elif expected == "scalar":
            with pytest.raises(Exception, match="Cannot define duration for scalar"):
                e.duration()
        elif expected == "non_chron":
            with pytest.raises(Exception, match="Cannot define duration for non-chronological"):
                e.duration()
        else:
            result = e.duration() if units is None else e.duration(units)
            assert result.values == pytest.approx(expected)


class TestEnforcePrecision:

    @pytest.mark.parametrize(
        "epoch_times, precision, expected",
        [
            ("2000 JAN 01 00:00:00.000", 13, "success"),
            ("2000 JAN 01 00:00:00.000", 5, "success"),
            ("2000 JAN 01 00:00:00.000", 1, "truncation"),
            (["2000 JAN 01 00:00:00.000", "2000 JAN 02 00:00:00.000"], 13, ValueError),
        ],
        ids=["Default Precision", "Custom Precision", "Truncation", "Array Error"],
    )
    def test_enforce_precision(self, epoch_times, precision, expected):
        """enforce_precision() formats the internal ET as a fixed-length decimal string, raising for non-scalar epochs."""
        e = scb.EpochArray(epoch_times, "TDB")

        if expected == "success":
            result = e.enforce_precision(precision=precision)
            _, decimal_part = result.split(".")
            # the padding loop counts the leading "." towards [precision], so the
            # actual digit count after the decimal point is precision - 1
            assert len(decimal_part) == precision - 1
            assert float(result) == pytest.approx(e._times)
        elif expected == "truncation":
            result = e.enforce_precision(precision=precision)
            assert float(result) == pytest.approx(e._times, abs=1.0)
        else:
            with pytest.raises(expected, match="only defined for scalar EpochArray"):
                e.enforce_precision(precision=precision)


# raw float TDB values (not strings) so construction needs no SPICE call and
# is therefore safe at module/collection time, before kernels are loaded by
# the module-scoped `setup` fixture in conftest.py
_interval_start = scb.EpochArray(-43200.0, "TDB")
_interval_end = scb.EpochArray(43200.0, "TDB")


class TestInterval:
    @pytest.mark.parametrize(
        "start, end, kwargs, error, match",
        [
            (_interval_start, _interval_end, {"dt": 5}, TypeError, "Received invalid dt value"),
            (_interval_start, _interval_end, {"n_epochs": "5"}, TypeError, "Received invalid n_epochs value"),
            (
                _interval_start, _interval_end,
                {"dt": awu(1, hr), "n_epochs": 5},
                ValueError, "Cannot define interval in terms of both",
            ),
            (_interval_start, _interval_end, {"dt": awu(-1, hr)}, ValueError, "time step <= 0"),
            (_interval_start, _interval_end, {"dt": awu(0, hr)}, ValueError, "time step <= 0"),
            (_interval_start, _interval_end, {"n_epochs": 0}, ValueError, "0 or less epochs"),
            (_interval_start, _interval_end, {"n_epochs": -3}, ValueError, "0 or less epochs"),
            ([1, 2, 3], _interval_end, {"dt": awu(1, hr)}, TypeError, "Received invalid start value"),
            (_interval_start, [1, 2, 3], {"dt": awu(1, hr)}, TypeError, "Received invalid end value"),
            (0.0, 86400.0, {"dt": awu(1, hr)}, ValueError, "Neither start nor end contain time system"),
        ],
        ids=[
            "Invalid dt Type",
            "Invalid n_epochs Type",
            "Both dt And n_epochs",
            "Negative dt",
            "Zero dt",
            "Zero n_epochs",
            "Negative n_epochs",
            "Invalid Start Type",
            "Invalid End Type",
            "No System Information",
        ],
    )
    def test_errors(self, start, end, kwargs, error, match):
        """
        Verifies that interval() raises the appropriate exception for an
        invalid dt/n_epochs type, both or neither of dt/n_epochs given, a
        non-positive dt or n_epochs, an invalid start/end bound type, and
        bounds that carry no time system information.
        """
        with pytest.raises(error, match=match):
            scb.EpochArray.interval(start, end, **kwargs)

    def test_missing_dt_and_n_epochs_error(self):
        """
        Verifies that interval() raises when given neither dt nor
        n_epochs (a plain Python TypeError from passing None as np's
        array-length argument, since this combination isn't explicitly
        validated).
        """
        with pytest.raises(TypeError):
            scb.EpochArray.interval(_interval_start, _interval_end)

    @pytest.mark.parametrize(
        "start, end, kwargs, expected_system, expected_size",
        [
            (_interval_start, _interval_end, {"dt": awu(6, hr)}, "TDB", 4),
            (_interval_start, _interval_end, {"n_epochs": 5}, "TDB", 5),
            (_interval_start._times, _interval_end, {"dt": awu(12, hr)}, "TDB", 2),
            (_interval_start, _interval_end._times, {"dt": awu(12, hr)}, "TDB", 2),
            (_interval_start, _interval_end, {"dt": awu(12, hr), "sys": "TT"}, "TT", 2),
            (
                "2000 JAN 01 00:00:00.000",
                "2000 JAN 02 00:00:00.000",
                {"dt": awu(12, hr), "sys": "TDB"},
                "TDB",
                2,
            ),
        ],
        ids=[
            "dt-Based (Both EpochArray)",
            "n_epochs-Based (Both EpochArray)",
            "Start Float, System From End",
            "End Float, System From Start",
            "Explicit System Override",
            "String Bounds",
        ],
    )
    def test_build(self, start, end, kwargs, expected_system, expected_size):
        """
        Verifies that interval() correctly builds a step- or count-defined
        interval whether both bounds are EpochArray objects (the primary
        documented use case), only one is (inheriting the other's time
        system), or an explicit system is given to override it.
        """
        result = scb.EpochArray.interval(start, end, **kwargs)
        assert result.system == expected_system
        assert result.size == expected_size
