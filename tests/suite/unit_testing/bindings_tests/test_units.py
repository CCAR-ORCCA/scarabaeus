# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import copy
import pickle

import numpy as np
import pytest

import scarabaeus as scb
import scarabaeus.units as u
from scarabaeus import rust

# region Binding and Construction
class TestExposure:
    def test_name(self):
        """ Make sure the name is correct in the package. """
        assert type(u.km).__name__ == 'Units'

    def test_in_module(self):
        """ Check that it's exported to the python side, with its error. """
        assert scb.Units is rust.Units
        assert issubclass(rust.UnitlessFactorError, ValueError)
        assert scb.Units.UnitlessFactorError is rust.UnitlessFactorError

class TestConstruction:
    @pytest.mark.parametrize('dims', [scb.Dimensions([0, 1, 0, 0]), [0, 1, 0, 0]],
                             ids=['Dimensions', 'list'])
    def test_from_powers_and_scales(self, dims):
        """ Dimensions (or plain powers) and scales give the matching unit. """
        assert scb.Units(dims, [0, 1e3, 0, 0]) == u.km

    def test_unitless(self):
        """ No arguments, or anything dimensionless, is unitless. """
        assert scb.Units() == u.unitless
        assert scb.Units([0, 0, 0, 0], [0, 5, 0, 0]) == u.unitless

    def test_properties(self):
        """ Name, dimensions and scales read back. """
        assert u.km.name == 'km'
        assert u.km.dimensions == scb.Dimensions([0, 1, 0, 0])
        assert np.array_equal(u.km.scales, [0, 1e3, 0, 0])

    def test_immutable(self):
        """ Scales can't be reassigned or edited in place. """
        with pytest.raises(AttributeError):
            u.km.scales = [0, 1, 0, 0]
        with pytest.raises(ValueError):
            u.km.scales[1] = 1.0
# endregion

# region Named units
class TestNamedUnits:
    def test_shared_instance(self):
        """ Arithmetic that lands on a named unit gives that same object back. """
        assert (u.km ** 0.5) ** 2 is u.km
        assert 1 / u.sec is u.Hz

    def test_get_units_deprecated(self):
        """ get_units still works, warns, and gives the shared named units. """
        with pytest.warns(DeprecationWarning):
            assert scb.Units.get_units('km') is u.km
        with pytest.warns(DeprecationWarning):
            assert scb.Units.get_units(['km', 'sec']) == (u.km, u.sec)

    @pytest.mark.parametrize('name', ['', 'xyz', 'kunitless', 'km/sec', 'common'],
                             ids=['empty', 'unknown', 'prefix not allowed', 'compound', 'old unit set'])
    def test_get_units_invalid(self, name):
        """ Names that aren't a unit raise ValueError. """
        with pytest.warns(DeprecationWarning), pytest.raises(ValueError):
            scb.Units.get_units(name)
# endregion

# region Math
class TestMath:
    @pytest.mark.parametrize('result, expected', [
        (u.km * u.km,               u.km ** 2),
        ((u.km ** 0.5) ** 2,        u.km),
        (u.km / u.km,               u.unitless),
        (u.km / u.km ** 2,          u.km ** -1),
        (u.km.sqrt(),               u.km ** 0.5),
    ], ids=['product', 'power round trip', 'cancels to unitless', 'cancels keeping scale', 'sqrt'])
    def test_unit_arithmetic(self, result, expected):
        """ Products, quotients and powers of units give the expected unit. """
        assert result == expected

    @pytest.mark.parametrize('op', [lambda: u.km / u.m, lambda: u.kHz * u.sec, lambda: u.unitless * 2],
                             ids=['km Div m', 'kHz Times sec', 'unitless Times number'])
    def test_unitless_factor_is_refused(self, op):
        """ A unitless result with a factor other than 1 can't be a Units: use ArrayWUnits. """
        with pytest.raises(scb.Units.UnitlessFactorError):
            op()

    def test_number_scales_the_unit(self):
        """ A number goes into the scale: 2 * km is a 2 km unit. """
        assert np.array_equal((2 * u.km).scales, [0, 2e3, 0, 0])

    def test_invalid_operand(self):
        """ Multiplying by something that isn't a number or unit raises TypeError. """
        with pytest.raises(TypeError):
            u.km * 'x'
# endregion

# region Comparison
class TestComparison:
    def test_equal(self):
        """ Equal units are equal and hash the same; different ones aren't. """
        assert u.km == scb.Units([0, 1, 0, 0], [0, 1e3, 0, 0])
        assert len({u.km, scb.Units([0, 1, 0, 0], [0, 1e3, 0, 0])}) == 1
        assert u.km != u.m

    def test_non_units(self):
        """ Comparing with something that isn't a unit is just False, not an error. """
        assert not (u.km == 'not a unit')
        assert u.km != 'not a unit'

# region Naming
class TestNaming:
    @pytest.mark.parametrize('unit, name', [
        (u.km / u.sec,                   'km/sec'),
        (u.km ** 2,                      'km^2'),
        (u.km ** -1,                     'km^-1'),
        (u.kg * u.km / u.sec ** 2,       '(kg*km)/sec^2'),
        (1 / u.sec,                      'Hz'),
        (u.GHz,                          'GHz'),
        (u.kN,                           'kN'),
        (2 * u.km,                       '[(2.00E+03 m^1)]'),
    ], ids=['quotient', 'power', 'negative power', 'parens', 'named', 'prefixed named',
            'prefixed compound', 'fallback'])
    def test_name(self, unit, name):
        """ Units are named after table entries where they match one, otherwise built from their parts. """
        assert unit.name == name
# endregion