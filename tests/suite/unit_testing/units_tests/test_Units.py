# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==================================#
#  Unit Tests for the Units class  #
# ==================================#
import scarabaeus as scb
import pytest
import numpy as np

from scarabaeus.units.Units import _vandv_log

(
    N, kg, sec, km, dam, m, mm, mu, rad, mrad, deg, g, hr,
    microsec, msec, min_, day, Hz, lsec, lmin, LD, AU, arcsec, arcmin,
) = scb.Units.get_units(
    [
        "N", "kg", "sec", "km", "dam", "m", "mm", "mu", "rad", "mrad", "deg", "g", "hr",
        "microsec", "msec", "min", "day", "Hz", "lsec", "lmin", "LD", "AU", "arcsec", "arcmin",
    ]
)
kN, kHz, GHz, nsec = scb.Units.get_units(["kN", "kHz", "GHz", "nsec"])

# --------------------#
# region    Fixtures #
# --------------------#

# endregion Fixtures #
# --------------------#


class TestInitialization:
    @pytest.mark.parametrize(
        "dimensions, scales, expected",
        [
            (scb.Dimensions([0, 0, 0, 0]), [0, 0, 0, 0], "unitless"),
            (scb.Dimensions([1, 0, 0, 0]), [1, 0, 0, 0], "g"),
            (scb.Dimensions([0, 1, 0, 0]), [0, 1, 0, 0], "m"),
            (scb.Dimensions([0, 0, 1, 0]), [0, 0, 1, 0], "sec"),
            (scb.Dimensions([0, 0, 0, 1]), [0, 0, 0, 1], "rad"),
            (scb.Dimensions([1, 1, 1, 1]), [1, 1, 1, 1], "g*m*sec*rad"),
        ],
        ids=["Unitless", "Base Mass", "Base Length", "Base Time", "Base Angle", "Compound"],
    )
    def test_initialization(self, dimensions, scales, expected):
        """Verifies Units initializes correctly for base, unitless, and compound dimensions."""
        # construct unit
        unit = scb.Units(dimensions, scales)

        # verify that name is correct
        assert unit.name == expected
        assert repr(unit) == expected

        # verify that [unitless] flag is set properly
        if all(dimensions.powers == [0, 0, 0, 0]):
            assert unit.unitless == True
        else:
            assert unit.unitless == False


class TestSetterValidation:
    def test_dimensions(self):
        """
        Verifies that assigning a [dimensions] value that is not a
        Dimensions instance raises a TypeError.
        """
        unit = scb.Units(scb.Dimensions([1, 0, 0, 0]), [1, 0, 0, 0])
        with pytest.raises(TypeError):
            unit.dimensions = "not a dimensions object"

    @pytest.mark.parametrize(
        "scales",
        ["bad", ["a", "b", "c", "d"]],
        ids=["bad scales type", "bad scales dtype"],
    )
    def test_scales(self, scales):
        """
        Verifies that assigning an invalid [scales] value (bad type or
        non-numeric dtype) raises a TypeError.
        """
        unit = scb.Units(scb.Dimensions([1, 0, 0, 0]), [1, 0, 0, 0])
        with pytest.raises(TypeError):
            unit.scales = scales


class TestDictConversion:
    @pytest.mark.parametrize(
        "unit",
        [kg, km, N, scb.Units(scb.Dimensions([0, 0, 0, 0]), [0, 0, 0, 0])],
        ids=["Base Unit", "Scaled Unit", "Compound Unit", "Unitless"],
    )
    def test_to_dict(self, unit):
        """
        Verifies that to_dict serializes a Units object into a JSON-friendly
        dict containing its integer powers, float scales, and name.
        """
        result = unit.to_dict()

        assert result["powers"] == [int(p) for p in unit.dimensions.powers]
        assert result["scales"] == [float(s) for s in unit.scales]
        assert result["name"] == unit.name
        assert all(isinstance(p, int) for p in result["powers"])
        assert all(isinstance(s, float) for s in result["scales"])

    @pytest.mark.parametrize(
        "unit",
        [kg, km, N, scb.Units(scb.Dimensions([0, 0, 0, 0]), [0, 0, 0, 0])],
        ids=["Base Unit", "Scaled Unit", "Compound Unit", "Unitless"],
    )
    def test_from_dict(self, unit):
        """
        Verifies that from_dict reconstructs a Units object equivalent to
        the original from a dict produced by to_dict, round-tripping
        powers and scales correctly.
        """
        reconstructed = scb.Units.from_dict(unit.to_dict())

        assert reconstructed == unit
        assert np.array_equal(reconstructed.dimensions.powers, unit.dimensions.powers)
        assert np.array_equal(reconstructed.scales, unit.scales)


@pytest.mark.parametrize(
    "powers, scales, expected",
    [
        ([0, 0, 1, 0], [0, 0, 3600, 0], "hr"),
        ([1, 0, 0, 0], [1, 0, 0, 0], "g"),
        ([0, 1, 0, 0], [0, 1e3, 0, 0], "km"),
        ([0, 2, 0, 0], [0, 1e6, 0, 0], "km^2"),
        ([0, 0.5, 0, 0], [0, 31.622776601683793, 0, 0], "km^0.5"),
        ([0, 1, -1, 0], [0, 1e3, 1, 0], "km/sec"),
        ([0, -2, 0, 0], [0, 1e6, 0, 0], "km^-2"),
        ([1, 1, -2, 0], [1e3, 1e3, 1, 0], "(kg*km)/sec^2"),
        ([0, 1, -1, -1], [0, 1e3, 1, 1], "km/(sec*rad)"),
        ([0, -1, 0, 0], [0, 1e3, 0, 0], "[(1.00E+03 m^-1.0)]"),
        ([0, 2, -2, 0], [0, 1e3, 1, 0], "[(1.00E+03 m^2.0) (1.00E+00 sec^-2.0)]"),
        ([0, 0, -1, 0], [0, 0, 1e-9, 0], "GHz"),
        ([0, 3, -2, 0], [0, 1, 1, 0], "m^3/sec^2"),
    ],
    ids=[
        "named unit match",
        "base unit no prefix",
        "prefixed unit unity power",
        "prefixed unit integer power",
        "fractional power",
        "numerator and denominator",
        "denominator only, power != 1",
        "numerator and denominator, parens on numerator",
        "numerator and denominator, parens on denominator",
        "fallback: unnameable denominator-only unity power",
        "fallback: scale/power mismatch can't resolve a prefix",
        "prefixed single-dimension named unit",
        "base-unit product not renamed as a prefixed compound unit",
    ],
)
def test_name_casting(powers, scales, expected):
    """
    Verifies that _name_casting resolves named units directly, builds
    compound names for prefixed/unprefixed base units across integer
    and fractional powers and numerator/denominator combinations, and
    falls back to a bracketed description when a compound name can't
    be resolved (either because the denominator-only unity-power case
    has no exponent to negate, or because the scale doesn't correspond
    to any known metric prefix).
    """
    unit = scb.Units(scb.Dimensions([0, 0, 0, 0]), [0, 0, 0, 0])
    result = unit._name_casting(np.array(powers, dtype=float), np.array(scales, dtype=float))
    assert result == expected


class TestGetUnits:
    @pytest.mark.parametrize(
        "requested_units, expected_units",
        [
            ("km", km),
            (["km", "sec", "mrad", "N"], [km, sec, mrad, N]),
            ("common", [kg, km, sec, rad, deg, N, mu]),
            ("base", [g, m, sec, rad]),
            ("time set", [sec, microsec, msec, min_, hr, day, Hz]),
            ("length set", [km, lsec, lmin, LD, AU]),
            ("angular set", [rad, deg, arcsec, arcmin]),
            ("", ValueError),
            ("km/sec", Exception),
            ("kday", ValueError),
            ("xsec", ValueError),
            ("banana", ValueError),
        ],
        ids=[
            "Single Request",
            "Multiple Requests",
            "Common Set",
            "Base Set",
            "Time Set",
            "Length Set",
            "Angular Set",
            "Empty Unit String",
            "Compound Unit Not Supported",
            "Unit Incompatible With Prefixes",
            "Unrecognized Prefix",
            "Unrecognized Unit",
        ],
    )
    def test_requests(self, requested_units, expected_units):
        """
        Verifies that the get_units class method functions correctly for
        single/multiple requests and for each named unit-set shortcut
        (base, common, time, length, angular), that an empty unit string
        raises a ValueError, that a compound unit request (containing "/",
        "*", or "^") raises an Exception since that isn't implemented yet,
        that prefixing a unit that doesn't allow prefixes (e.g. "kday")
        raises a ValueError, that an unrecognized metric prefix (e.g.
        "xsec") raises a ValueError, and that a completely unrecognized
        unit (e.g. "banana") raises a ValueError.
        """
        if isinstance(expected_units, type) and issubclass(expected_units, Exception):
            with pytest.raises(expected_units):
                scb.Units.get_units(requested_units)
        else:
            assert np.array_equal(scb.Units.get_units(requested_units), expected_units)

    @pytest.mark.parametrize(
        "prefixed, base, factor",
        [
            ("GHz", "Hz", 1e9),
            ("kHz", "Hz", 1e3),
            ("mHz", "Hz", 1e-3),
            ("kN", "N", 1e3),
            ("mN", "N", 1e-3),
            ("kmu", "mu", 1e3),
        ],
        ids=["giga inverse", "kilo inverse", "milli inverse", "kilo compound", "milli compound", "kilo compound, zero net sign"],
    )
    def test_prefixed_named_units(self, prefixed, base, factor):
        """
        Verifies that a metric prefix on a named unit scales the unit as a
        whole, including units with negative powers (1 GHz = 1e9 Hz, not
        1e-9 Hz) and compound units whose powers have mixed signs.
        """
        prefixed_unit, base_unit = scb.Units.get_units([prefixed, base])
        converted = scb.ArrayWUnits(1.0, prefixed_unit).convert_to(base_unit)
        assert float(converted.values) == pytest.approx(factor, rel=1e-15)

    def test_GHz(self):
        """
        Verifies the case reported for GHz: 7e9 Hz converts to exactly 7 GHz,
        and GHz is the same unit as 1/nsec and keeps its name.
        """
        Hz, GHz, nsec = scb.Units.get_units(["Hz", "GHz", "nsec"])
        assert float(scb.ArrayWUnits(7e9, Hz).convert_to(GHz).values) == 7.0
        assert 1 / nsec == GHz
        assert GHz.name == "GHz"


class TestMathOperations:

    @pytest.mark.parametrize(
        "a, b, expected",
        [
            (m, m, m**2),
            (dam**3 * sec**-2, km**-2, mm / sec**2),
            # a
            (
                np.array([[km, N, kg], [1, 1, 1]]),
                # b
                np.array([[sec**-2, sec**2 * kg**-1, m**2], [m, m, m]]),
                # expected
                np.array([[km / sec**2, m, kg * m**2], [m, m, m]]),
            ),
            (kg, np.eye(3), np.array([[kg, 0, 0], [0, kg, 0], [0, 0, kg]])),
        (km, [1.0, 1.0, 1.0], np.array([km, km, km])),
        (km, [[1.0, 1.0], [1.0, 1.0]], np.array([[km, km], [km, km]])),
        (
            km**-1,
            m**-1,
            scb.Units(scb.Dimensions([0, -2, 0, 0]), [0, 1000.0, 0, 0]),
        ),
        (kg, "not a unit or number", TypeError),
        ],
        ids=["Scalar Units", "Scalar Compound", "Matrix Units", "Unit Times Matrix",
             "Unit Times 1D List", "Unit Times 2D List", "Same Dim Negative Power",
             "Invalid Type"],
    )
    def test_multiplication(self, a, b, expected):
        """
        Verifies that the multiplication operator functions as expected,
        and that multiplying by an unsupported type raises a TypeError.
        """
        if isinstance(expected, type) and issubclass(expected, Exception):
            with pytest.raises(expected):
                a * b
        elif isinstance(a, scb.Units) and isinstance(b, scb.Units):
            assert (a * b) == expected
        else:
            assert ((a * b) == expected).all()

    @pytest.mark.parametrize(
        "a, b, expected",
        [
            (m**2, m, m),
            # mm * km^2 = 1e-3 m * 1e6 m^2 = 1e3 m^3, a cubic decametre
            (mm / sec**2, km**-2, dam**3 * sec**-2),
            # a
            (
                np.array([[km / sec**2, m, kg * m**2], [m, m, m]]),
                # b
                np.array([[km, N, kg], [1, 1, 1]]),
                # expected
                np.array([[sec**-2, sec**2 * kg**-1, m**2], [m, m, m]]),
            ),
            (
                scb.Units(scb.Dimensions([0, 2, 0, 0]), [0, 0, 0, 0]),
                scb.Units(scb.Dimensions([0, 1, 0, 0]), [0, 0, 0, 0]),
                scb.Units(scb.Dimensions([0, 1, 0, 0]), [0, 0, 0, 0]),
            ),
            (kg, "not a unit or number", TypeError),
        ],
        ids=["Scalar Units", "Scalar Compound", "Matrix Units", "Both Scales Zero",
             "Invalid Type"],
    )
    def test_division(self, a, b, expected):
        """
        Verifies that the division operator functions as expected, and
        that dividing by an unsupported type raises a TypeError.
        """
        if isinstance(expected, type) and issubclass(expected, Exception):
            with pytest.raises(expected):
                a / b
        elif isinstance(a, scb.Units) and isinstance(b, scb.Units):
            assert (a / b) == expected
        else:
            assert ((a / b) == expected).all()

    @pytest.mark.parametrize(
        "result, expected",
        [
            (kN / kg, km / sec**2),
            (kN * kg**-1, km / sec**2),
            (N / kg, m / sec**2),
            (km / km**2, km**-1),
            (km / km**-1, km**2),
            (msec**-1 * sec**-1, scb.Units(scb.Dimensions([0, 0, -2, 0]), [0, 0, 1e-3, 0])),
            ((km / sec) / mu, scb.Units(scb.Dimensions([0, -2, 1, 0]), [0, 1e6, 1, 0])),
            (GHz * nsec, scb.Units(scb.Dimensions([0, 0, 0, 0]), [0, 0, 0, 0])),
            (km / km, scb.Units(scb.Dimensions([0, 0, 0, 0]), [0, 0, 0, 0])),
        ],
        ids=[
            "kN Div kg", "kN Times Inverse kg", "N Div kg", "km Div km Squared",
            "km Div Inverse km", "Inverse msec Times Inverse sec", "Velocity Div mu",
            "GHz Times nsec", "km Div km",
        ],
    )
    def test_cancelled_dimension_keeps_its_scale(self, result, expected):
        """
        Verifies that a dimension whose powers cancel in a product or quotient
        leaves its scale on the first dimension the result keeps: kN / kg is
        km/sec^2 (the Mg of the kilonewton over the kg), not m/sec^2. Also
        verifies the size of dimensions with negative powers, which hold the
        scale of their reciprocal.
        """
        assert result == expected

    @pytest.mark.parametrize(
        "a, b, op",
        [(km, m, "/"), (kHz, sec, "*"), (deg, rad, "/"), (g, kg, "/")],
        ids=["km Div m", "kHz Times sec", "deg Div rad", "g Div kg"],
    )
    def test_unitless_factor_is_refused(self, a, b, op):
        """
        Verifies that a product or quotient of bare units that is unitless
        but not of size 1 raises UnitlessFactorError instead of dropping the
        factor: km / m is a unitless 1000, and a Units object has no scale to
        hold it.
        """
        with pytest.raises(scb.Units.UnitlessFactorError):
            a / b if op == "/" else a * b
        assert issubclass(scb.Units.UnitlessFactorError, ValueError)

    @pytest.mark.parametrize(
        "result, expected",
        [
            (km * 2, scb.Units(scb.Dimensions([0, 1, 0, 0]), [0, 2000.0, 0, 0])),
            (2 * (km / sec), scb.Units(scb.Dimensions([0, 1, -1, 0]), [0, 2000.0, 1, 0])),
            (sec**-1 * 2, scb.Units(scb.Dimensions([0, 0, -1, 0]), [0, 0, 0.5, 0])),
            (km / 4, scb.Units(scb.Dimensions([0, 1, 0, 0]), [0, 250.0, 0, 0])),
            (1000 * msec, sec),
            (msec / 1e-3, sec),
            (1 / km, km**-1),
            (2 / km, scb.Units(scb.Dimensions([0, -1, 0, 0]), [0, 500.0, 0, 0])),
            (2.0 / (km / sec), scb.Units(scb.Dimensions([0, -1, 1, 0]), [0, 500.0, 1, 0])),
            (1000 / msec, microsec**-1),
        ],
        ids=[
            "km Times 2", "2 Times Velocity", "Inverse sec Times 2", "km Div 4",
            "1000 Times msec", "msec Div 1e-3", "1 Div km", "2 Div km", "2 Div Velocity",
            "1000 Div msec",
        ],
    )
    def test_number_goes_on_the_first_dimension(self, result, expected):
        """
        Verifies that a unit multiplied or divided by a plain number, on either
        side, grows by that number as a whole: the number goes on the first
        dimension the unit uses, inverted where that dimension's power is
        negative. 2 * km/sec is 2000 m/sec rather than 2000 m per 2 sec, and
        1000 / msec is 1/microsec rather than Hz.
        """
        assert result == expected

    @pytest.mark.parametrize(
        "operation",
        [lambda u: u * 2, lambda u: 2.0 * u, lambda u: u / 2, lambda u: 2 / u],
        ids=["Times", "Reverse Times", "Div", "Reverse Div"],
    )
    def test_unitless_times_number_is_refused(self, operation):
        """
        Verifies that a unitless unit times or over a plain number other than
        1 raises UnitlessFactorError instead of dropping the number, while 1
        leaves it unitless.
        """
        unitless = km / km
        with pytest.raises(scb.Units.UnitlessFactorError):
            operation(unitless)
        assert unitless * 1 == unitless
        assert 1.0 / unitless == unitless

    @pytest.mark.parametrize(
        "a, b, expected",
        [
            (1.0, sec, sec**-1),
            (1, km, km**-1),
            (np.array([m, km]), sec, np.array([m / sec, km / sec])),
            ([m, km], sec, [m / sec, km / sec]),
            ([m, "not a unit or number"], sec, TypeError),
            ("not a unit, array, or list", sec, TypeError),
        ],
        ids=[
            "Float Div Unit",
            "Int Div Unit",
            "Array Div Unit",
            "List Div Unit",
            "Invalid Element",
            "Invalid Type",
        ],
    )
    def test_rtruediv(self, a, b, expected):
        """
        Verifies that the reverse division operator functions correctly
        when a Unit appears on the right-hand side (scalar / unit,
        ndarray / unit, list / unit), and that an invalid array element
        or an unsupported [other] type each raise a TypeError.

        Calls __rtruediv__ directly rather than via the ``/`` operator:
        for an ndarray of objects, Python/NumPy dispatch the division
        elementwise to each element's own __truediv__ instead of
        invoking Units.__rtruediv__, which would silently skip the
        array-handling branch this test targets.
        """
        if isinstance(expected, type) and issubclass(expected, Exception):
            with pytest.raises(expected):
                b.__rtruediv__(a)
            return

        result = b.__rtruediv__(a)
        if isinstance(result, scb.Units):
            assert result == expected
        elif isinstance(result, list):
            assert result == expected
        else:
            assert (result == expected).all()

    @pytest.mark.parametrize(
        "to_raise, raised_to, expected",
        [
            (kg, 2, kg**2),
            (m / sec, 2, m**2 / sec**2),
            (kg, "not an int or float", TypeError),
        ],
        ids=["Scalar", "Non-Hom Matrix", "Invalid Type"],
    )
    def test_power(self, to_raise, raised_to, expected):
        """
        Verifies that the power operator functions as expected, and
        that raising a Unit to a non-numeric power raises a TypeError.
        """
        if isinstance(expected, type) and issubclass(expected, Exception):
            with pytest.raises(expected):
                to_raise**raised_to
        else:
            assert to_raise**raised_to == expected

    @pytest.mark.parametrize(
        "unit, expected",
        [
            (m**2, m),
            (km**2, km),
            ((km / sec)**2, km / sec),
        ],
        ids=["Scalar", "Scaled Unit", "Compound"],
    )
    def test_sqrt(self, unit, expected):
        """
        Verifies that sqrt returns the unit raised to the 0.5 power.
        """
        assert unit.sqrt() == expected

    @pytest.mark.parametrize(
        "a, b, case",
        [
            (kg, kg, "a = b"),
            (km / sec, km / sec, "a = b"),
            (sec, hr, "a != b"),
            (kg, m, "a != b"),
            (kg, "not a unit", "error"),
        ],
        ids=[
            "same unit", "equal compound units", "same type diff unit", "different types",
            "non-Units comparison",
        ],
    )
    def test_equal(self, a, b, case):
        """
        Verifies that the equality operator functions as expected, and
        that comparing to a non-Units object raises a TypeError.
        """
        match case:
            case "a = b":
                # ensure that a is to b
                assert a == b

            case "a != b":
                assert a != b

            case "error":
                with pytest.raises(TypeError):
                    a == b

    @pytest.mark.parametrize(
        "a, b, case",
        [
            (kg, kg, "a == b"),
            (m**2, km**2, "a != b"),
            (sec, hr, "a != b"),
            (kg, m, "a != b"),
        ],
        ids=[
            "same unit",
            "same type diffrent dim",
            "same type diff unit",
            "diffrent types",
        ],
    )
    def test_not_equal(self, a, b, case):
        """
        Verifies that the inequality operator functions as expected.
        """
        match case:
            case "a != b":
                # ensure that a is to b
                assert a != b

            case "a == b":
                assert (a != b) == False


class TestDisplay:
    @pytest.mark.parametrize(
        "option, value",
        [("verbose", True), ("unit_conventions", ["mg", "Gm", "ns", "deg"])],
        ids=["Verbose", "Unit Conventions"],
    )
    def test_print_options(self, option, value):
        """Verifies that unit printing options are respected."""
        # NOTE: need to do these with eval
        # scb.Units.set_print_options(verbose = value)
        # scb.Units.set_print_options(unit_conventions = value)
        pytest.skip("Not implemented in Units yet")

    def test_disp_named_units(self, capsys):
        """Verifies disp_named_units prints the expected header and known unit names."""
        result = scb.Units.disp_named_units()

        assert result is None

        captured = capsys.readouterr()
        assert "List of Named Units" in captured.out
        assert '"g"' in captured.out
        assert '"m"' in captured.out
        assert '"sec"' in captured.out
        assert '"N"' in captured.out
