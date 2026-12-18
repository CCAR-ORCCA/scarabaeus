# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import scarabaeus as scb

import pytest
import spiceypy as spice
import numpy as np

from scarabaeus.units import N, kg, sec, km, dam, m, mm, rad, mrad, deg, g, hr
mu = km**3 / sec**2

J2000 = scb.Frame('J2000')

@pytest.fixture(scope = 'function')
def sun_body():
    return scb.Body('SCB_SUN', 10)

class TestInitialization:
    @pytest.mark.parametrize(
        "init_args",
        [("Sun", 10, None, None),
         ("ORCCA", -1234, None, None),
         ("ORCCA", -1234, scb.ArrayWUnits(300, kg), None),
         ("TEST_BODY", -1000, scb.ArrayWUnits(300, kg), 3)],
        ids = ["Name in Kernels",
               "Name & New ID",
               "Name, ID, Const Mass",
               "Name, ID, Mass, Mass Poly"])
    def test_proper_init(self, init_args):
        """  Verifies that object is constructed correctly for all valid initialization configurations. """
        # construct body
        body = scb.Body(*init_args)

        # verify that name is correct
        assert body.name == init_args[0]
        assert body.spice_id == init_args[1]
        assert body.mass_profile is init_args[2]
        expected_deg = scb.Body.MASS_POLY_DEG if init_args[3] is None else init_args[3]
        assert body.mass_poly_deg == expected_deg
        assert body.mass_history == []

    def test_improper_init(self):
        """
        Verifies that a ValueError is raised when no spice_id is given and
        the body name isn't found in the kernel pool.
        """
        with pytest.raises(ValueError, match="not found in the kernel pool"):
            scb.Body("TOTALLY_UNKNOWN_BODY_XYZ", None)

class TestGetState:
    """ Verify that `get_state` returns correct values and 
        notes bad inputs when given them. 
    """
    @pytest.fixture(scope = 'class')
    def valid_epoch_0(self, test_constants):
        return scb.EpochArray(test_constants.epoch_0)

    VALID_FRAME  = 'J2000'
    VALID_ORIGIN = 'EARTH'

    def test_get_state(self, sun_body, test_constants):
        """ Check against direct SPICE call for body query. """
        # get solar position at J2000 from SPICE and from SCB
        sun_spice = spice.spkezr('SUN', test_constants.epoch_0, 
                                 'J2000', 'None', 'Earth')[0]
        sun_scb   = sun_body.get_state(scb.EpochArray(test_constants.epoch_0), 'J2000', 'EARTH')

        ## check values
        # matches SPICE
        assert np.array_equal(sun_spice, sun_scb.quantity.values)

        # correct units
        assert sun_scb[:3].quantity.units == km
        assert sun_scb[4:].quantity.units == km/sec

        # correct frame
        assert sun_scb.frame == J2000

    def test_bad_epoch0(self, sun_body):
        """ Ensure given incorrect `epoch_0` raises error. """
        with pytest.raises(TypeError, match = 'epoch_0 must be an instance of EpochArray.'):
            sun_body.get_state('NOT AN EPOCH', 
                               self.VALID_FRAME, 
                               self.VALID_ORIGIN)

    def test_bad_reference_frame(self, sun_body, valid_epoch_0):
            """ Ensure given incorrect `reference_frame` raises error. """
            with pytest.raises(TypeError, match = 'reference_frame must be a frame name or a Frame.'):
                sun_body.get_state(valid_epoch_0, 
                                   0, 
                                   self.VALID_ORIGIN)

    def test_bad_origin(self, sun_body, valid_epoch_0):
            """ Ensure given incorrect `origin` raises error. """
            with pytest.raises(TypeError, match = 'origin must be a body name or a Body.'):
                sun_body.get_state(valid_epoch_0, 
                                   self.VALID_FRAME, 
                                   0)
    @pytest.mark.parametrize(
        "frame, origin",
        [
            (lambda: scb.Frame("ECLIPJ2000"), lambda: "MOON"),
            (lambda: "ECLIPJ2000", lambda: scb.Body("Moon")),
            (lambda: scb.Frame("ECLIPJ2000"), lambda: scb.Body("Moon")),
        ],
        ids=["Frame", "Body", "Frame and Body"],
    )
    def test_get_state_scb_objects(self, frame, origin):
        """A Frame and a Body give the same state as their names (issue #628)."""
        body = scb.Body("Sun")
        epoch = scb.EpochArray("2000 JAN 01 12:00:00.000", "TDB")
        expected = body.get_state(epoch, reference_frame="ECLIPJ2000", origin="MOON")
        state = body.get_state(epoch, reference_frame=frame(), origin=origin())
        assert np.array_equal(state.quantity.values, expected.quantity.values)
        assert state.frame.name == "ECLIPJ2000"

    def test_get_state_any_representation(self):
        """The state is at the instant the epoch names, whatever its system
        and representation (a CAL epoch has string times)."""
        body = scb.Body("Sun")
        utc = scb.EpochArray("2000 JAN 01 12:00:00.000", "UTC", rep="CAL")
        expected = np.array(spice.spkezr("SUN", float(utc.et), "J2000", "None", "Earth")[0])
        state = body.get_state(utc)
        assert np.array_equal(state.quantity.values, expected)


class TestMass:
    @pytest.mark.parametrize(
        "t, expected",
        [(50.0, 495.0), (9999.0, ValueError), (np.array([50.0, 9999.0]), ValueError)],
        ids=["Within Range", "Outside Range", "Array Partly Outside Range"],
    )
    def test_get_mass(self, t, expected):
        """
        Verifies get_mass evaluates the fitted mass polynomial in-range and
        raises ValueError for a time, or any element of an array, outside
        every stored tspan.
        """
        body = scb.Body("TESTSAT_GETMASS", -999050)
        body.fit_mass_profile_from_data(
            np.array([0.0, 100.0, 200.0]), np.array([500.0, 490.0, 480.0]),
            domain=(0.0, 200.0), units=kg,
        )

        if isinstance(expected, type) and issubclass(expected, Exception):
            with pytest.raises(expected, match="No stored mass profile covers"):
                body.get_mass(t)
        else:
            result = body.get_mass(t)
            assert isinstance(result, scb.ArrayWUnits)
            assert float(result.values) == pytest.approx(expected)

    def test_get_mass_array_across_profiles(self):
        """
        Verifies that get_mass and mass evaluate an array of epochs straddling
        two stored profiles in one call, matching the epoch-by-epoch values, with
        the node shared by both profiles taken from the first.
        """
        body = scb.Body("TESTSAT_GETMASS_ARRAY", -999052)
        body.fit_mass_profile_from_data(
            np.array([0.0, 100.0, 200.0]), np.array([500.0, 490.0, 480.0]),
            domain=(0.0, 200.0), units=kg,
        )
        body.fit_mass_profile_from_data(
            np.array([200.0, 300.0, 400.0]), np.array([470.0, 460.0, 450.0]),
            domain=(200.0, 400.0), units=kg,
        )
        t = np.array([50.0, 200.0, 350.0])
        expected = [495.0, 480.0, 455.0]

        result = body.get_mass(t)

        assert isinstance(result, scb.ArrayWUnits)
        assert np.asarray(result.values) == pytest.approx(expected)
        assert [float(body.get_mass(ti).values) for ti in t] == pytest.approx(expected)
        assert np.asarray(body.mass(t).values) == pytest.approx(expected)

    def test_reset_mass_history(self):
        """
        Verifies that reset_mass_history restores the mass the body was built with
        and forgets every fitted profile, so propagating a mission again starts
        from that mass instead of the one the previous run ended with.
        """
        body = scb.Body("TESTSAT_RESETMASS", -999051, mass=scb.ArrayWUnits(500.0, kg))
        body.fit_mass_profile_from_data(
            np.array([0.0, 100.0, 200.0]), np.array([500.0, 490.0, 480.0]),
            domain=(0.0, 200.0), units=kg,
        )
        copy = scb.Body("TESTSAT_RESETMASS_COPY", -999055)
        copy.share_mass_history(body)

        body.reset_mass_history()

        assert float(body.mass(150.0).values) == pytest.approx(500.0)
        assert body.mass_history == []
        # cleared in place: force-model copies of the body share the history
        assert copy.mass_history == []

    def test_set_mass(self):
        """
        Verifies that set_mass replaces the mass the body was built with: it is
        the current mass at once, every fitted profile is forgotten, and
        reset_mass_history restores it after a later propagation, so the next
        run of a mission starts from it.
        """
        body = scb.Body("TESTSAT_SETMASS", -999053, mass=scb.ArrayWUnits(500.0, kg))
        body.fit_mass_profile_from_data(
            np.array([0.0, 100.0, 200.0]), np.array([500.0, 490.0, 480.0]),
            domain=(0.0, 200.0), units=kg,
        )
        copy = scb.Body("TESTSAT_SETMASS_COPY", -999056)
        copy.share_mass_history(body)

        body.set_mass(scb.ArrayWUnits(800.0, g))

        assert float(body.mass(150.0).values) == pytest.approx(800.0)
        assert body.mass(150.0).units == g
        assert body.mass_history == []
        # cleared in place: force-model copies of the body share the history
        assert copy.mass_history == []

        # a later propagation fits a new profile; resetting returns to 800 g,
        # not to the 500 kg the body was built with
        body.fit_mass_profile_from_data(
            np.array([0.0, 100.0]), np.array([800.0, 790.0]),
            domain=(0.0, 100.0), units=g,
        )
        body.reset_mass_history()

        assert float(body.mass(50.0).values) == pytest.approx(800.0)
        assert body.mass(50.0).units == g

    @pytest.mark.parametrize("mass", [None, 800.0], ids=["None", "Bare Float"])
    def test_set_mass_invalid(self, mass):
        """
        Verifies that set_mass refuses a mass that is neither an ArrayWUnits nor
        an SCBPolynomial, and leaves the body's mass unchanged.
        """
        body = scb.Body("TESTSAT_SETMASS_BAD", -999054, mass=scb.ArrayWUnits(500.0, kg))

        with pytest.raises(TypeError):
            body.set_mass(mass)

        assert float(body.mass().values) == pytest.approx(500.0)

    @pytest.mark.parametrize(
        "case, spice_id, mass_kind, t_kind, expected",
        [
            ("static", -999040, "static", None, "static"),
            ("poly_no_t", -999041, "poly", None, ValueError),
            ("poly_non_tdb_epoch", -999042, "poly", "non_tdb_epoch", ValueError),
            ("poly_tdb_epoch", -999043, "poly", "tdb_epoch", 490.0),
            ("poly_float_t", -999044, "poly", "float", 490.0),
            ("poly_invalid_t_type", -999045, "poly", "invalid", TypeError),
            ("no_mass", -999046, "none", None, scb.Body.MassTypeError),
        ],
        ids=[
            "Static ArrayWUnits Mass",
            "Polynomial: No t Given",
            "Polynomial: Non-TDB EpochArray",
            "Polynomial: TDB EpochArray",
            "Polynomial: Float t",
            "Polynomial: Invalid t Type",
            "Body Without Mass",
        ],
    )
    def test_mass(self, case, spice_id, mass_kind, t_kind, expected):
        """
        Verifies Body.mass() for static/polynomial mass profiles evaluated via
        EpochArray or float t, and the corresponding error paths.

        Mass/epoch objects are built inside the test body (not the
        parametrize decorator) because a non-TDB EpochArray needs SPICE
        kernels loaded, which happens via a module-scoped fixture that runs
        after collection-time code.
        """
        mass_arg = {
            "static": scb.ArrayWUnits(300, kg),
            "poly": scb.SCBPolynomial([500.0, -0.1], domain=(0.0, 1000.0)),
            "none": None,
        }[mass_kind]

        name = f"TESTSAT_MASS_{case.upper()}"
        body = scb.Body(name, spice_id, mass=mass_arg)

        t_arg = {
            None: None,
            "non_tdb_epoch": lambda: scb.EpochArray("2024 JAN 01 00:00:00", "UTC"),
            "tdb_epoch": lambda: scb.EpochArray(100.0, "TDB"),
            "float": lambda: 100.0,
            "invalid": lambda: "not a valid t",
        }[t_kind]
        if callable(t_arg):
            t_arg = t_arg()

        if isinstance(expected, type) and issubclass(expected, Exception):
            with pytest.raises(expected):
                body.mass(t_arg)
        elif expected == "static":
            assert body.mass() is body.mass_profile
            assert body.mass(scb.EpochArray(0.0, "TDB")) is body.mass_profile
        else:
            result = body.mass(t_arg)
            assert isinstance(result, scb.ArrayWUnits)
            assert float(result.values) == pytest.approx(expected)


@pytest.fixture
def poly_calls(monkeypatch):
    """Count every evaluation of any SCBPolynomial."""
    calls = []
    original = scb.SCBPolynomial.__call__

    def counting_call(self, t):
        calls.append(t)
        return original(self, t)

    monkeypatch.setattr(scb.SCBPolynomial, "__call__", counting_call)
    return calls


class TestMassPolyDeg:
    def test_default_and_given(self):
        """
        Verifies that the default fitting degree is MASS_POLY_DEG unless the
        body, or a spacecraft, is built with another, and that setting None
        restores the default.
        """
        assert scb.Body("TESTSAT_DEG_DEFAULT", -999060).mass_poly_deg == scb.Body.MASS_POLY_DEG

        body = scb.Body("TESTSAT_DEG_GIVEN", -999061, mass_poly_deg=3)
        assert body.mass_poly_deg == 3

        body.mass_poly_deg = np.int64(2)
        assert body.mass_poly_deg == 2 and type(body.mass_poly_deg) is int

        body.mass_poly_deg = None
        assert body.mass_poly_deg == scb.Body.MASS_POLY_DEG

        sc = scb.Spacecraft("TESTSAT_DEG_SC", -999062, scb.ArrayWUnits(500.0, kg), mass_poly_deg=2)
        assert sc.mass_poly_deg == 2

    @pytest.mark.parametrize("deg", [-1, 1.5, "2", True], ids=["Negative", "Float", "String", "Bool"])
    def test_invalid(self, deg):
        """Verifies MassPolyDegreeError for a degree that is not a non-negative integer."""
        with pytest.raises(scb.Body.MassPolyDegreeError):
            scb.Body("TESTSAT_DEG_BAD_INIT", -999063, mass_poly_deg=deg)

        body = scb.Body("TESTSAT_DEG_BAD_SET", -999064)
        with pytest.raises(scb.Body.MassPolyDegreeError):
            body.mass_poly_deg = deg
        with pytest.raises(scb.Body.MassPolyDegreeError):
            body.fit_mass_profile_from_data(np.arange(4.0), np.arange(4.0), deg=deg)
        assert body.mass_poly_deg == scb.Body.MASS_POLY_DEG

    def test_fit_uses_default_degree(self):
        """
        Verifies that fit_mass_profile_from_data fits with mass_poly_deg when
        given no degree, and with the degree given otherwise.
        """
        t = np.linspace(0.0, 200.0, 21)
        m = 500.0 - 0.1 * t + 1.0e-3 * t**2

        body = scb.Body("TESTSAT_FIT_DEG", -999065, mass=scb.ArrayWUnits(500.0, kg))
        body.fit_mass_profile_from_data(t, m)
        assert body.mass_profile.deg == 1
        # a straight line cannot follow the curvature
        assert float(body.mass(100.0).values) != pytest.approx(500.0, abs=1.0)

        body.mass_poly_deg = 2
        body.fit_mass_profile_from_data(t, m)
        assert body.mass_profile.deg == 2
        assert float(body.mass(100.0).values) == pytest.approx(500.0, abs=1e-9)

        body.fit_mass_profile_from_data(t, m, deg=0)
        assert body.mass_profile.deg == 0
        assert body.mass_poly_deg == 2

    def test_fit_defaults(self):
        """
        Verifies that a fit given no domain or units spans its first and last
        samples, backward in time too, and keeps the units of the current mass.
        """
        body = scb.Body("TESTSAT_FIT_DEFAULTS", -999066, mass=scb.ArrayWUnits(500.0, g))
        t = np.array([300.0, 200.0, 100.0])
        body.fit_mass_profile_from_data(t, np.array([480.0, 490.0, 500.0]))

        assert body.mass_units == g
        assert tuple(body.mass_profile.domain) == (300.0, 100.0)
        assert body.mass_history == [((300.0, 100.0), body.mass_profile)]
        assert float(body.mass(150.0).values) == pytest.approx(495.0)
        assert body.mass(150.0).units == g

    @pytest.mark.parametrize(
        "t, m, deg",
        [(np.arange(3.0), np.arange(4.0), None), (np.arange(2.0), np.arange(2.0), 2)],
        ids=["Length Mismatch", "Too Few Samples"],
    )
    def test_fit_invalid(self, t, m, deg):
        """Verifies MassFitError for mismatched samples or fewer samples than the degree needs."""
        body = scb.Body("TESTSAT_FIT_BAD", -999067, mass=scb.ArrayWUnits(500.0, kg))
        with pytest.raises(scb.Body.MassFitError):
            body.fit_mass_profile_from_data(t, m, deg=deg)
        assert body.mass_history == []


class TestMassHistory:
    def test_mass_types(self):
        """
        Verifies that a body refuses a mass that is neither an ArrayWUnits nor
        an SCBPolynomial when it is built, and takes a polynomial in kilograms.
        """
        with pytest.raises(scb.Body.MassTypeError):
            scb.Body("TESTSAT_BAD_MASS", -999070, mass=800.0)

        body = scb.Body("TESTSAT_POLY_MASS", -999071, mass=scb.SCBPolynomial([500.0, -0.1]))
        assert body.mass_units == kg
        assert body.mass(100.0).units == kg
        assert float(body.mass(100.0).values) == pytest.approx(490.0)

    def test_set_mass_profile_span(self):
        """
        Verifies that set_mass_profile records the span given, else the
        polynomial's domain, else every epoch, and refuses a profile that is
        not an SCBPolynomial or units that are not Units.
        """
        body = scb.Body("TESTSAT_PROFILE_SPAN", -999072, mass=scb.ArrayWUnits(500.0, kg))
        with_domain = scb.SCBPolynomial([490.0], domain=(0.0, 100.0))
        no_domain = scb.SCBPolynomial([480.0])

        body.set_mass_profile(with_domain)
        body.set_mass_profile(with_domain, span=(100.0, 0.0))
        body.set_mass_profile(no_domain, units=kg)

        spans = [span for span, _ in body.mass_history]
        assert spans == [(0.0, 100.0), (100.0, 0.0), (-np.inf, np.inf)]
        assert body.mass_profile is no_domain

        with pytest.raises(scb.Body.MassTypeError):
            body.set_mass_profile(scb.ArrayWUnits(470.0, kg))
        with pytest.raises(scb.Body.MassTypeError):
            body.set_mass_profile(with_domain, units="kg")
        assert len(body.mass_history) == 3

    def test_truncate_mass_history(self):
        """
        Verifies that truncate_mass_history keeps the first profiles, makes the
        last one kept the current mass or restores the built-with mass when it
        keeps none, keeps the history whole for a count past its end, and
        refuses a count that is negative or not an integer.
        """
        body = scb.Body("TESTSAT_TRUNCATE", -999073, mass=scb.ArrayWUnits(500.0, kg))
        for k in range(3):
            body.fit_mass_profile_from_data(
                np.array([100.0 * k, 100.0 * k + 100.0]),
                np.array([500.0 - 10.0 * k, 490.0 - 10.0 * k]),
            )
        first, second, _ = [profile for _, profile in body.mass_history]

        body.truncate_mass_history(10)
        assert len(body.mass_history) == 3

        body.truncate_mass_history(2)
        assert [profile for _, profile in body.mass_history] == [first, second]
        assert body.mass_profile is second
        with pytest.raises(scb.Body.MassEpochError, match="No stored mass profile covers"):
            body.mass(250.0)

        with pytest.raises(scb.Body.MassHistoryError):
            body.truncate_mass_history(-1)
        with pytest.raises(scb.Body.MassTypeError):
            body.truncate_mass_history(1.0)

        body.truncate_mass_history(0)
        assert body.mass_history == []
        assert float(body.mass(250.0).values) == pytest.approx(500.0)

    def test_share_mass_history(self):
        """
        Verifies that share_mass_history gives a copy the source's current mass
        and the same history, so profiles the source records later reach the
        copy as well.
        """
        body = scb.Body("TESTSAT_SHARE", -999074, mass=scb.ArrayWUnits(500.0, kg))
        body.fit_mass_profile_from_data(np.array([0.0, 100.0]), np.array([500.0, 490.0]))
        copy = scb.Body("TESTSAT_SHARE_COPY", -999075, mass=scb.ArrayWUnits(1.0, g))

        copy.share_mass_history(body)
        assert copy.mass_profile is body.mass_profile
        assert copy.mass_units == kg
        assert float(copy.mass(50.0).values) == pytest.approx(495.0)

        body.fit_mass_profile_from_data(np.array([100.0, 200.0]), np.array([490.0, 480.0]))
        assert copy.mass_history == body.mass_history
        assert float(copy.mass(150.0).values) == pytest.approx(485.0)

        with pytest.raises(scb.Body.MassTypeError):
            copy.share_mass_history("not a body")


class TestMassEvaluation:
    def test_constant_profile_not_evaluated(self, poly_calls):
        """
        Verifies that a profile constant in time, as a coast leg records,
        returns its mass at every epoch it covers without evaluating the
        polynomial.
        """
        body = scb.Body("TESTSAT_CONST_PROFILE", -999080, mass=scb.ArrayWUnits(500.0, kg))
        body.set_mass_profile(scb.SCBPolynomial([490.0, 0.0], domain=(0.0, 100.0)), kg)

        first = body.mass(10.0)
        assert float(first.values) == 490.0 and first.units == kg
        assert body.mass(np.float64(20.0)) is first
        assert body.mass(scb.EpochArray(30.0, "TDB")) is first
        assert poly_calls == []

    def test_one_evaluation_per_epoch(self, poly_calls):
        """
        Verifies that a time-varying mass is evaluated once per epoch however
        many times it is asked for there, as by every force model in one step
        of the integrator.
        """
        body = scb.Body("TESTSAT_MEMO", -999081, mass=scb.ArrayWUnits(500.0, kg))
        body.fit_mass_profile_from_data(np.array([0.0, 100.0]), np.array([500.0, 490.0]))
        poly_calls.clear()

        values = [float(body.mass(t).values) for t in (50.0, 50.0, np.array(50.0), 50, 60.0, 60.0)]

        assert values == pytest.approx([495.0] * 4 + [494.0] * 2)
        assert len(poly_calls) == 2

    def test_new_profile_at_same_epoch(self):
        """
        Verifies that the mass remembered at an epoch is dropped when a new
        profile, or the same one in other units, becomes the current mass.
        """
        body = scb.Body("TESTSAT_MEMO_PROFILE", -999082, mass=scb.ArrayWUnits(500.0, kg))
        poly = scb.SCBPolynomial([500.0, -0.1], domain=(0.0, 100.0))
        body.set_mass_profile(poly, kg)
        assert float(body.mass(50.0).values) == pytest.approx(495.0)

        body.set_mass_profile(scb.SCBPolynomial([400.0], domain=(0.0, 100.0)), kg)
        assert float(body.mass(50.0).values) == pytest.approx(400.0)

        body.set_mass_profile(poly, g)
        assert body.mass(50.0).units == g

    def test_epoch_outside_current_profile(self):
        """
        Verifies that an epoch outside the current profile is evaluated with
        the earlier profile covering it, and raises MassEpochError when none
        does.
        """
        body = scb.Body("TESTSAT_OUTSIDE", -999083, mass=scb.ArrayWUnits(500.0, kg))
        body.fit_mass_profile_from_data(np.array([0.0, 100.0]), np.array([500.0, 490.0]))
        body.fit_mass_profile_from_data(np.array([100.0, 200.0]), np.array([480.0, 470.0]))

        assert float(body.mass(50.0).values) == pytest.approx(495.0)
        assert float(body.mass(150.0).values) == pytest.approx(475.0)
        with pytest.raises(scb.Body.MassEpochError, match="No stored mass profile covers"):
            body.mass(250.0)
    """ Verify that `get_mass` returns correct values and 
        notes bad inputs when given them. 
    """
    ## class fixtures
    @pytest.fixture(scope = 'function')
    def no_mass_test_body(self) -> scb.Body:
        return scb.Body('TEST_MASS_BODY', -12345)

    @pytest.fixture(scope = 'function')
    def const_mass_test_body(self) -> tuple[scb.Body, scb.ArrayWUnits]:
        mass = scb.ArrayWUnits(10, kg)
        return scb.Body('TEST_MASS_BODY', -12345, mass), mass

    @pytest.fixture(scope = 'function')
    def poly_mass_test_body(self) -> tuple[scb.Body, scb.SCBPolynomial, tuple]:
        domain = (0, 10)
        mass = scb.SCBPolynomial([1, 2, 3], domain)
        return scb.Body('TEST_MASS_BODY', -12345, mass), mass, domain

    ## class tests
    def test_constant_get_mass(self, const_mass_test_body):
        """ Ensure get_mass returns a constant mass. """
        pytest.skip('FIX TEST')
        body, mass = const_mass_test_body
        assert body.get_mass(scb.EpochArray(0)) == mass

    def test_polynomial_get_mass(self, poly_mass_test_body):
        """ Ensure get_mass returns a time varying mass. """
        pytest.skip('FIX TEST')
        body, mass, _ = poly_mass_test_body
        assert body.get_mass(scb.EpochArray(0)) == mass

    @pytest.mark.parametrize('time', [0, scb.EpochArray(-10)],
            ids = ['Not EpochArray', 'Time Undefined for Polynomial'])
    def test_bad_get_mass(self, time, poly_mass_test_body):
        """ Ensure unsupported mass query raises correct errors. """
        pytest.skip('ERRORS NOT DISPLAYING CORRECTLY')
        match time:
            case int():
                # check bad time input
                with pytest.raises(TypeError, match = 'Received unsupported time.'):
                    body, _, _ = poly_mass_test_body
                    _ = body.get_mass(time)

            case scb.EpochArray():
                # check valid time input outside of polynomial's domain
                with pytest.raises(TypeError, match = 'Provided time t=-10 is outside the valid range []'):
                    body, _, _ = poly_mass_test_body
                    _ = body.get_mass(time)

    def test_set_mass_profile(self, no_mass_test_body):
        """  """
        # mass profile should be empty
        assert no_mass_test_body.mass_profile == None, 'Mass profile is not empty.'

        # make mass profile
        mp = scb.SCBPolynomial([1, 2, 3])

        # check that mass profile is set
        no_mass_test_body.set_mass_profile(mp, kg)
        assert no_mass_test_body.mass_profile == mp, 'Mass profile does not match.'

    def test_reset_mass_history(self, no_mass_test_body):
        """ Verify that mass history gets reset correctly. """
        # mass profile should be empty
        assert no_mass_test_body.mass_profile == None, 'Mass profile is not empty.'

        # make mass profile
        mp = scb.SCBPolynomial([1, 2, 3])

        # check that mass profile is set
        no_mass_test_body.set_mass_profile(mp, kg)
        assert no_mass_test_body.mass_profile == mp, 'Mass profile does not match.'

        # check that profile gets reset
        no_mass_test_body.reset_mass_history()
        assert no_mass_test_body.mass_profile == None, 'Mass profile not reset.'

    @pytest.mark.parametrize('degree', [0, 1, 2, 10])
    def test_fit_mass_profile_from_data(self, degree, no_mass_test_body):
        """ Verify that a mass profile is fit for varying polynomials. """
        pytest.skip('DEGREE DOESNT WORK RIGHT')
        ## create data
        # use same domain and times for each polynomial
        d, t = (0, 100), np.linspace(0, 100, 25)

        # make a polynomial for the given degree
        from numpy.polynomial import Polynomial
        coeffs = np.arange(1.0, degree + 2)
        poly = Polynomial(coeffs, domain = d)
        data = poly(t)

        ## fit to data and check
        no_mass_test_body.fit_mass_profile_from_data(t, data, degree, d, kg)
        fit = no_mass_test_body.mass_profile(t)

        np.testing.assert_allclose(data, fit, rtol = 1e-10, atol = 1e-12)