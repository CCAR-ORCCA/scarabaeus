# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np
import pytest

from scarabaeus import ArrayWUnits as awu
from scarabaeus.units import km, m, sec, hr, kg, g, kHz, rad, deg, unitless

def assert_awu(result, values, units):
    """ Repeated assertion check for AWU """
    assert isinstance(result, awu)
    np.testing.assert_allclose(np.asarray(result.values, dtype=float), values, rtol=1e-15, atol=0.0)
    if isinstance(units, list):
        assert not result.homogeneous_units
        assert list(np.asarray(result.units).flat) == units
    else:
        assert result.homogeneous_units
        assert result.units == units

@pytest.fixture
def test_awu_mat():
    """ 2x2 matrix for testing. """
    return awu(np.array([[1.0, 2.0], [3.0, 4.0]]), km)

@pytest.fixture
def mixed_awu():
    """ 2x2 matrix with a different unit in every element. """
    return awu(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[km, sec], [kg, rad]]))

@pytest.fixture
def mixed_awu_other_scales():
    """ The same units as mixed_awu in other scales: 1000 m, 1 sec, 1000 g, 1 rad. """
    return awu(np.array([[1000.0, 1.0], [1000.0, 1.0]]), np.array([[m, sec], [g, rad]]))

@pytest.fixture
def mixed_awu_columns():
    """ 2x2 matrix whose columns are km and sec. """
    return awu(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[km, sec], [km, sec]]))

@pytest.fixture
def mixed_awu_rows():
    """ 2x2 matrix whose rows are km and sec. """
    return awu(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[km, km], [sec, sec]]))

# region Construction
class TestConstruction:
    @pytest.mark.parametrize('values, shape', [
        (2,                   (1,)),
        (2.0,                 (1,)),
        ([1, 2],              (2,)),
        (np.ones((2, 3)),     (2, 3)),
    ], ids=['int', 'float', 'list', 'ndarray'])
    def test_values(self, values, shape):
        """ Numbers, lists and arrays are accepted; scalars are stored as 1-element arrays. """
        quantity = awu(values, km)
        assert quantity.shape == shape
        assert quantity.units == km

    def test_scalar_values_unwrap(self):
        """ A single value reads back as a scalar, not an array. """
        assert awu(2.0, km).values == 2.0
        assert np.ndim(awu(2.0, km).values) == 0

    @pytest.mark.parametrize('units, expected', [
        (None,          unitless),
        ([km, km],      km),
    ], ids=['None is unitless', 'equal units collapse'])
    def test_homogeneous_units(self, units, expected):
        """ None means unitless; a list of equal units is stored as one unit. """
        quantity = awu([1.0, 2.0], units)
        assert quantity.homogeneous_units
        assert quantity.units == expected

    def test_non_homogeneous_units(self):
        """ Different units per element are kept per element, with None as unitless. """
        quantity = awu([1.0, 2.0, 3.0], [km, sec, None])
        assert not quantity.homogeneous_units
        assert list(quantity.units) == [km, sec, unitless]

    @pytest.mark.parametrize('values, units, error', [
        ('x',                 km,          TypeError),
        (np.array(['a']),     km,          TypeError),
        (np.array([]),        km,          Exception),
        (1.0,                 'km',        TypeError),
        ([1.0, 2.0],          [km, 'x'],   TypeError),
    ], ids=['bad values type', 'non-numeric values', 'empty values', 'bad units type', 'bad unit element'])
    def test_errors(self, values, units, error):
        """ Invalid values or units raise. """
        with pytest.raises(error):
            awu(values, units)

    def test_from_trusted(self):
        """ The unvalidated constructor gives the same object as the validated one. """
        assert_awu(awu.from_trusted(np.array([1.0, 2.0]), km), [1.0, 2.0], km)

    def test_from_trusted_non_homogeneous(self):
        """ The unvalidated constructor keeps a per-element unit array. """
        units = np.array([km, sec], dtype=object)
        assert_awu(awu.from_trusted(np.array([1.0, 2.0]), units), [1.0, 2.0], [km, sec])

    def test_from_row_units(self):
        """ One unit per row, repeated across the row. """
        quantity = awu.from_row_units(np.ones((2, 2)), [km, km / sec])
        assert_awu(quantity, [[1.0, 1.0], [1.0, 1.0]], [km, km, km / sec, km / sec])
# endregion

# region Indexing
class TestIndexing:
    @pytest.mark.parametrize('quantity, index, values, units', [
        (awu(np.array([1.0, 2.0, 3.0]), km),   1,              2.0,         km),
        (awu(np.array([1.0, 2.0, 3.0]), km),   slice(0, 2),    [1.0, 2.0],  km),
        (awu([1.0, 2.0], [km, sec]),           1,              2.0,         sec),
    ], ids=['element', 'slice', 'non-homogeneous element'])
    def test_getitem(self, quantity, index, values, units):
        """ Indexing returns the selected values with their units. """
        assert_awu(quantity[index], values, units)

    @pytest.mark.parametrize('items, values, units', [
        ([awu(5.0, km)],                    [1.0, 5.0, 3.0],  km),
        ([awu(5.0, sec)],                   [1.0, 5.0, 3.0],  [km, sec, km]),
        ([awu(5.0, m)],                     [1.0, 5.0, 3.0],  [km, m, km]),
        ([awu(5.0, sec), awu(2.0, km)],     [1.0, 2.0, 3.0],  km),
    ], ids=['same units', 'other dimension', 'other scale', 'back to one unit'])
    def test_setitem(self, items, values, units):
        """ Only the target slot changes, value and unit; equal units end up stored as one unit. """
        quantity = awu(np.array([1.0, 2.0, 3.0]), km)
        for item in items:
            quantity[1] = item
        assert_awu(quantity, values, units)

    def test_getitem_mixed_awu(self, mixed_awu):
        """ Rows, elements and columns of a non-homogeneous matrix keep their own units. """
        assert_awu(mixed_awu[1],    [3.0, 4.0],  [kg, rad])
        assert_awu(mixed_awu[0, 1], 2.0,         sec)
        assert_awu(mixed_awu[:, 0], [1.0, 3.0],  [km, kg])

    def test_setitem_mixed_awu(self, mixed_awu, mixed_awu_columns):
        """ Setting an element of a non-homogeneous matrix; equal units end up stored as one unit. """
        mixed_awu[0, 1] = awu(5.0, km)
        assert_awu(mixed_awu, [[1.0, 5.0], [3.0, 4.0]], [km, km, kg, rad])
        mixed_awu_columns[0, 1] = awu(5.0, km)
        mixed_awu_columns[1, 1] = awu(6.0, km)
        assert_awu(mixed_awu_columns, [[1.0, 5.0], [3.0, 6.0]], km)

    def test_setitem_needs_arraywunits(self):
        """ Only an ArrayWUnits can be assigned. """
        with pytest.raises(TypeError):
            awu(np.array([1.0, 2.0]), km)[0] = 5.0
# endregion

# region Math operations
class TestMathOperations:
    """
        Tests for AWU math operations.
    """
    @pytest.mark.parametrize('left, right, values, units', [
        (awu(2.0, km),            awu(3.0, km),              5.0,             km),
        (awu(2.0, km),            awu(3.0, m),               2.003,           km),
        (awu([1.0, 2.0], km),     awu([1.0, 2.0], m),        [1.001, 2.002],  km),
        (awu([1.0, 2.0], [km, sec]), awu([1000.0, 1.0], [m, sec]), [2.0, 3.0], [km, sec]),
        (awu(np.array([[1.0, 2.0], [3.0, 4.0]]), km), awu(np.array([1000.0, 0.0]), m),
                                                             [[2.0, 2.0], [4.0, 4.0]], km),
    ], ids=['same units', 'mixed units', 'array', 'non-homogeneous', 'matrix plus row'])
    def test_addition(self, left, right, values, units):
        """ The right operand is converted to the left operand's units before adding. """
        assert_awu(left + right, values, units)

    def test_addition_mixed_awu(self, mixed_awu, mixed_awu_other_scales, mixed_awu_columns):
        """ Non-homogeneous matrices add element by element, and a row adds to every row. """
        assert_awu(mixed_awu + mixed_awu_other_scales, [[2.0, 3.0], [4.0, 5.0]], [km, sec, kg, rad])
        assert_awu(mixed_awu_columns + awu(np.array([1000.0, 1.0]), [m, sec]),
                   [[2.0, 3.0], [4.0, 5.0]], [km, sec, km, sec])

    def test_addition_mixed_awu_mismatched_row(self, mixed_awu):
        """ A row whose units don't match every row of the matrix raises. """
        with pytest.raises(ValueError):
            mixed_awu + awu(np.array([1000.0, 1.0]), [m, sec])

    def test_subtraction(self):
        """ Subtraction converts the same way as addition. """
        assert_awu(awu(2.0, km) - awu(500.0, m), 1.5, km)

    def test_subtraction_non_homogeneous(self, mixed_awu, mixed_awu_other_scales):
        """ Subtraction of non-homogeneous vectors and matrices converts element by element. """
        assert_awu(awu([1.0, 2.0], [km, sec]) - awu([1000.0, 2.0], [m, sec]), [0.0, 0.0], [km, sec])
        assert_awu(mixed_awu - mixed_awu_other_scales, [[0.0, 1.0], [2.0, 3.0]], [km, sec, kg, rad])

    @pytest.mark.parametrize('left, right, values, units', [
        (awu(2.0, km),            awu(3.0, sec),             6.0,         km * sec),
        (awu(2.0, kHz),           awu(3.0, sec),             6000.0,      unitless),
        (awu(2.0, km),            3,                         6.0,         km),
        (3,                       awu(2.0, km),              6.0,         km),
        (awu([1.0, 2.0], [km, sec]), awu([3.0, 4.0], [sec, sec]), [3.0, 8.0], [km * sec, sec ** 2]),
    ], ids=['product', 'cancels with factor', 'times number', 'number times', 'non-homogeneous'])
    def test_multiplication(self, left, right, values, units):
        """ Multiplication for scalars """
        assert_awu(left * right, values, units)

    def test_multiplication_mixed_awu(self, mixed_awu):
        """ Non-homogeneous matrices multiply element by element. """
        assert_awu(mixed_awu * mixed_awu, [[1.0, 4.0], [9.0, 16.0]], [km ** 2, sec ** 2, kg ** 2, rad ** 2])
        assert_awu(mixed_awu * 2, [[2.0, 4.0], [6.0, 8.0]], [km, sec, kg, rad])
        assert_awu(mixed_awu * awu(2.0, sec), [[2.0, 4.0], [6.0, 8.0]],
                   [km * sec, sec ** 2, kg * sec, sec * rad])

    def test_bad_mul(self):
        """ Multiplying by non number or non AWU raises a TypeError. """
        with pytest.raises(TypeError):
            awu(1.0, km) * 'NOT VALID'

    @pytest.mark.parametrize('left, right, values, units', [
        (awu(2.0, km),            awu(4.0, sec),             0.5,         km / sec),
        (awu(2.0, km),            awu(500.0, m),             4.0,         unitless),
        (awu(2.0, km),            4,                         0.5,         km),
        (8,                       awu(2.0, km),              4.0,         km ** -1),
        (awu([1.0, 2.0], [km, sec]), awu([4.0, 8.0], [sec, sec]), [0.25, 0.25], [km / sec, unitless]),
        (awu([1.0, 2.0], [km, sec]), awu([1000.0, 2.0], [m, sec]), [1.0, 1.0], unitless),
    ], ids=['quotient', 'cancels with factor', 'divided by number', 'number divided by',
            'non-homogeneous', 'non-homogeneous cancels'])
    def test_division(self, left, right, values, units):
        """ Units divide, and a dimension that cancels leaves its scale in the values. """
        assert_awu(left / right, values, units)

    def test_division_mixed_awu(self, mixed_awu):
        """ Non-homogeneous matrices divide element by element. """
        assert_awu(mixed_awu / mixed_awu, [[1.0, 1.0], [1.0, 1.0]], unitless)
        assert_awu(mixed_awu / 2, [[0.5, 1.0], [1.5, 2.0]], [km, sec, kg, rad])
        assert_awu(2 / mixed_awu, [[2.0, 1.0], [2.0 / 3.0, 0.5]], [km ** -1, sec ** -1, kg ** -1, rad ** -1])

    @pytest.mark.parametrize('result, values, units', [
        (lambda: awu(2.0, km) ** 2,     4.0,    km ** 2),
        (lambda: awu(4.0, km) ** 0.5,   2.0,    km ** 0.5),
        (lambda: awu(4.0, km).sqrt(),   2.0,    km ** 0.5),
        (lambda: awu(2.0, km) ** -1,    0.5,    km ** -1),
        (lambda: -awu(2.0, km),         -2.0,   km),
        (lambda: awu([1.0, 2.0], [km, sec]) ** 2,   [1.0, 4.0],    [km ** 2, sec ** 2]),
        (lambda: -awu([1.0, 2.0], [km, sec]),       [-1.0, -2.0],  [km, sec]),
    ], ids=['square', 'fractional', 'sqrt', 'negative', 'negation', 'non-homogeneous square',
            'non-homogeneous negation'])
    def test_power(self, result, values, units):
        """ Raied to a power. """
        assert_awu(result(), values, units)

    def test_power_mixed_awu(self, mixed_awu):
        """ Powers of a non-homogeneous matrix apply to each element's unit. """
        assert_awu(mixed_awu ** 2, [[1.0, 4.0], [9.0, 16.0]], [km ** 2, sec ** 2, kg ** 2, rad ** 2])
        assert_awu(mixed_awu.sqrt(), [[1.0, 2.0 ** 0.5], [3.0 ** 0.5, 2.0]],
                   [km ** 0.5, sec ** 0.5, kg ** 0.5, rad ** 0.5])
        assert_awu(-mixed_awu, [[-1.0, -2.0], [-3.0, -4.0]], [km, sec, kg, rad])

    def test_cross_product(self):
        """ Cross product of two vectors """
        x = awu(np.array([1.0, 0.0, 0.0]), km)
        y = awu(np.array([0.0, 1.0, 0.0]), km / sec)
        assert_awu(x.cross(y), [0.0, 0.0, 1.0], km ** 2 / sec)

    def test_dot_product(self):
        """ @ of two 1d vectors """
        vec = awu(np.array([1.0, 2.0, 3.0]), km)
        assert_awu(vec @ vec, 14.0, km ** 2)

    def test_matmul(self):
        """ Matrix times column vector. """
        awu_2x2 = awu(np.array([[1.0, 2.0], [3.0, 4.0]]), km)
        awu_2x1 = awu(np.array([[1.0], [1.0]]), sec)
        assert_awu(awu_2x2 @ awu_2x1, [[3.0], [7.0]], km * sec)

    def test_matmul_mixed_awu(self, mixed_awu_rows):
        """ Matrix with one unit per row times column vector keeps the row units. """
        awu_2x1 = awu(np.array([[1.0], [1.0]]), unitless)
        assert_awu(mixed_awu_rows @ awu_2x1, [[3.0], [7.0]], [km, sec])

    def test_norm(self):
        """ Norm. """
        assert_awu(awu(np.array([3.0, 4.0]), km).norm(), 5.0, km)

    def test_norm_non_homogeneous(self):
        """ Norm of a non-homogeneous vector is unitless. """
        assert_awu(awu(np.array([3.0, 4.0]), [km, sec]).norm(), 5.0, unitless)

    def test_summation(self):
        """ Summation. """
        assert_awu(awu(np.array([1.0, 2.0]), km).summation(), 3.0, km)

    def test_unitary(self):
        """ Unit vector. """
        assert_awu(awu(np.array([3.0, 4.0]), km).unitary(), [0.6, 0.8], unitless)

    @pytest.mark.parametrize('values, inverse', [
        (np.array([[2.0, 0.0], [0.0, 4.0]]),   [[0.5, 0.0], [0.0, 0.25]]),
        (np.array([[2.0]]),                    [[0.5]]),
    ], ids=['2x2', '1x1'])
    def test_inverse(self, values, inverse):
        """ The inverse of a matrix has the reciprocal units. """
        assert_awu(awu(values, km).inverse(), inverse, km ** -1)

    def test_pseudo_inverse(self):
        """ The pseudo-inverse has the reciprocal units. """
        assert_awu(awu(np.array([[2.0, 0.0], [0.0, 4.0]]), km / sec).pseudo_inverse(),
                   [[0.5, 0.0], [0.0, 0.25]], sec / km)

    @pytest.mark.parametrize('method, error', [
        ('summation',       ValueError),
        ('unitary',         ValueError),
        ('inverse',         ValueError),
        ('pseudo_inverse',  Exception),
        ('sin',             Exception),
        ('cos',             ValueError),
        ('tan',             TypeError),
    ], ids=['summation', 'unitary', 'inverse', 'pseudo inverse', 'sin', 'cos', 'tan'])
    def test_mixed_awu_not_supported(self, mixed_awu, method, error):
        """ Operations that need one unit refuse a non-homogeneous matrix. """
        with pytest.raises(error):
            getattr(mixed_awu, method)()

    def test_cross_product_non_homogeneous(self):
        """ Cross product refuses non-homogeneous vectors. """
        with pytest.raises(Exception):
            awu(np.array([1.0, 0.0, 0.0]), [km, km, sec]).cross(awu(np.array([0.0, 1.0, 0.0]), km))

    @pytest.mark.parametrize('result, expected', [
        (lambda: awu(1.0, km) > awu(1.0, m),          True),
        (lambda: awu(1.0, m) < awu(1.0, km),          True),
        (lambda: awu(1000.0, m) >= awu(1.0, km),      True),
        (lambda: awu(1000.0, m) <= awu(1.0, km),      True),
        (lambda: awu(999.0, m) >= awu(1.0, km),       False),
        (lambda: awu([1.0, 2.0], km) > awu([1500.0, 1500.0], m), [False, True]),
        (lambda: awu([1.0, 2.0], [km, sec]) > awu([1.0, 1.0], [m, sec]), [True, True]),
    ], ids=['greater', 'less', 'greater or equal', 'less or equal', 'just under', 'array',
            'non-homogeneous'])
    def test_ordering(self, result, expected):
        """ Comparisons convert units before comparing, element by element. """
        assert np.array_equal(result(), expected)

    def test_ordering_mixed_awu(self, mixed_awu, mixed_awu_other_scales):
        """ Non-homogeneous matrices compare element by element: 1 km is 1000 m, the rest are larger. """
        assert np.array_equal(mixed_awu > mixed_awu_other_scales, [[False, True], [True, True]])
        assert np.array_equal(mixed_awu >= mixed_awu_other_scales, [[True, True], [True, True]])
        assert np.array_equal(mixed_awu < mixed_awu_other_scales, [[False, False], [False, False]])

    def test_ordering_different_dimensions(self):
        """ Comparing unlike dimensions raises. """
        with pytest.raises(ValueError):
            awu(1.0, km) > awu(1.0, sec)

    @pytest.mark.parametrize('left, right, expected', [
        (awu(2.0, km),           awu(2.0, km),               True),
        (awu(2.0, km),           awu(3.0, km),               False),
        (awu(2.0, km),           awu(2000.0, m),             True),
        (awu([1.0, 2.0], km),    awu([1000.0, 2000.0], m),   [True, True]),
        (awu([1.0, 2.0], km),    awu([1.0, 2.0], m),         [False, False]),
        (awu(2.0, km),           awu(2.0, sec),              False),
    ], ids=['same units', 'different values', 'converts units', 'array converts units',
            'same numbers in other units', 'different dimensions'])
    def test_equality(self, left, right, expected):
        """ The same quantity is equal whatever its units; != is the opposite. """
        assert np.array_equal(left == right, expected)
        assert np.array_equal(left != right, np.logical_not(expected))

    def test_equality_mixed_awu(self, mixed_awu, mixed_awu_other_scales):
        """ Non-homogeneous matrices are equal element by element: only 1 km and 1000 m match. """
        assert np.array_equal(mixed_awu == mixed_awu_other_scales, [[True, False], [False, False]])
        assert np.array_equal(mixed_awu != mixed_awu_other_scales, [[False, True], [True, True]])
        assert np.array_equal(mixed_awu == mixed_awu, [[True, True], [True, True]])

    @pytest.mark.parametrize('result, values', [
        (lambda: awu(np.pi / 2, rad).sin(),   1.0),
        (lambda: awu(0.0, rad).cos(),         1.0),
        (lambda: awu(np.pi / 4, rad).tan(),   0.9999999999999999),
    ], ids=['sin', 'cos', 'tan'])
    def test_trig(self, result, values):
        """ Trig functions of radians are unitless. """
        assert_awu(result(), values, unitless)

    def test_trig_needs_radians(self):
        """ Degrees must be converted first. """
        with pytest.raises(ValueError):
            awu(90.0, deg).sin()
# endregion

# region Conversion
class TestConvertTo:
    @pytest.mark.parametrize('from_unit, to_unit, ratio', [
        (km,     m,          1e3),
        (m,      km,         1e-3),
        (kHz,    hr ** -1,   3.6e6),
        (kHz,    kHz,        1.0),
    ], ids=['km to m', 'm to km', 'kHz to per hr', 'same unit'])
    def test_exact_ratio(self, from_unit, to_unit, ratio):
        """ Conversions between units whose sizes have an exact ratio are exact. """
        assert awu(1.0, from_unit).convert_to(to_unit).values == ratio

    @pytest.mark.parametrize('quantity, target, values, units', [
        (awu([1.0, 2.0], [km, km / sec]),   [m, m / sec],   [1000.0, 2000.0],  [m, m / sec]),
        (awu([1.0, 2.0], [km, m]),          m,              [1000.0, 2.0],     m),
    ], ids=['one target per element', 'one target for all'])
    def test_non_homogeneous(self, quantity, target, values, units):
        """ Mixed units convert element by element, to one unit each or one unit for all. """
        assert_awu(quantity.convert_to(target), values, units)

    def test_mixed_awu(self, mixed_awu):
        """ A non-homogeneous matrix converts each element to its own target. """
        targets = np.array([[m, sec], [g, rad]])
        assert_awu(mixed_awu.convert_to(targets), [[1000.0, 2.0], [3000.0, 4.0]], [m, sec, g, rad])
        with pytest.raises(ValueError):
            mixed_awu.convert_to(np.array([[m, sec], [g, km]]))

    def test_wrong_dimensions(self):
        """ Converting to a unit of another dimension raises. """
        with pytest.raises(ValueError):
            awu(1.0, km).convert_to(sec)
# endregion

# region Shape operations
class TestShape:
    @pytest.mark.parametrize('other, values, units', [
        (awu(3.0, km),    [1.0, 2.0, 3.0],  km),
        (awu(3.0, sec),   [1.0, 2.0, 3.0],  [km, km, sec]),
    ], ids=['same units', 'other units'])
    def test_append(self, other, values, units):
        """ Appending keeps each element's units. """
        assert_awu(awu([1.0, 2.0], km).append(other), values, units)

    def test_append_non_homogeneous(self):
        """ Appending to a non-homogeneous array keeps each element's units. """
        assert_awu(awu([1.0, 2.0], [km, sec]).append(awu(3.0, km)), [1.0, 2.0, 3.0], [km, sec, km])

    def test_append_needs_arraywunits(self):
        """ Only an ArrayWUnits can be appended. """
        with pytest.raises(TypeError):
            awu([1.0, 2.0], km).append(3.0)

    @pytest.mark.parametrize('quantity, values, units', [
        (awu(np.array([[1.0, 2.0]]), km),                 [[1.0], [2.0]],              km),
        (awu(np.array([[1.0, 2.0], [3.0, 4.0]]), km),     [[1.0, 3.0], [2.0, 4.0]],    km),
        (awu(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[km, sec], [kg, rad]])),
                                                          [[1.0, 3.0], [2.0, 4.0]],    [km, kg, sec, rad]),
    ], ids=['row to column', 'matrix', 'non-homogeneous matrix'])
    def test_transpose(self, quantity, values, units):
        """ Transpose """
        assert_awu(quantity.T(), values, units)

# endregion

class TestValues:
    @pytest.mark.parametrize('quantity, units, expected', [
        (awu(1.0, km),   m,     [1000.0]),
        (None,           km,    None),
        ([1.0, 2.0],     km,    [1.0, 2.0]),
        (awu(np.ones((2, 2)), np.array([[km, km], [km / sec, km / sec]])), [m, m / sec],
                                [[1000.0, 1000.0], [1000.0, 1000.0]]),
        (awu([1.0, 2.0], [km, sec]),  [m, sec],  [1000.0, 2.0]),
    ], ids=['converted', 'None', 'bare numbers', 'one unit per row', 'non-homogeneous'])
    def test_values_in(self, quantity, units, expected):
        """ values_in strips a quantity to numbers in the given units. """
        result = awu.values_in(quantity, units)
        if expected is None:
            assert result is None
        else:
            np.testing.assert_array_equal(result, expected)

    def test_values_in_mixed_awu(self, mixed_awu):
        """ values_in converts a non-homogeneous matrix element by element. """
        result = awu.values_in(mixed_awu, np.array([[m, sec], [g, rad]]))
        np.testing.assert_array_equal(result, [[1000.0, 2.0], [3000.0, 4.0]])

    def test_get_value_in_target_units(self):
        """ Matching units return the values; other units convert with a warning; other dimensions raise. """
        assert awu.get_value_in_target_units(awu(2.0, km), km) == 2.0
        assert awu.get_value_in_target_units(2.0, unitless) == 2.0
        with pytest.warns(UserWarning):
            assert awu.get_value_in_target_units(awu(2.0, km), m) == 2000.0
        with pytest.warns(UserWarning), pytest.raises(ValueError):
            awu.get_value_in_target_units(awu(2.0, km), sec)
class TestRepr:
    @pytest.mark.parametrize('quantity, text', [
        (awu(2.0, km),                     '2.0 km'),
        (awu(np.array([1.0, 2.0]), km),    '[1. 2.] [km ... km]'),
        (awu([1.0, 2.0], [km, sec]),       '[1. 2.] [non-homogeneous]'),
    ], ids=['scalar', 'row', 'non-homogeneous'])
    def test_repr(self, quantity, text):
        """ Values print beside their units. """
        assert repr(quantity) == text
        assert str(quantity) == text