# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =============================================#
#  Unit Tests for the ThreeBodyGravity class  #
# =============================================#
import scarabaeus as scb
from scarabaeus.units.ArrayWUnits import ArrayWUnits as awu
import pytest
import os
import subprocess
import sys
import textwrap
import numpy as np
from types import SimpleNamespace

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, kg, sec = scb.Units.get_units(["km", "kg", "sec"])
J2000 = scb.Frame("J2000")


# --------------------#
# region    Fixtures #
# --------------------#
# setup
@pytest.fixture
def epoch():
    """Epoch to define state."""
    return scb.EpochArray("2000 JAN 01 12:00:00.000", "UTC")


@pytest.fixture
def origin():
    """Origin body to define state."""
    return scb.CelestialBody.from_constants("Earth")


@pytest.fixture
def sc_area():
    return awu(1e-06, km**2)


@pytest.fixture
def sc_ref_coeff():
    return 1.5


# construction
@pytest.fixture
def sc(sc_area, sc_ref_coeff):
    """Define spacecraft"""
    return scb.Spacecraft("ORCCA", -1234, area=sc_area, ref_coeff=sc_ref_coeff)


@pytest.fixture
def state(epoch, origin, sc):
    """Define stateArray object"""
    pos_0 = scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000)
    vel_0 = scb.ArrayWFrame(np.array([0.0, 70.0, 0.0]), km / sec, J2000)

    return scb.StateArray(epoch, origin, state=scb.StateDefinition()
                                                .position(sc, pos_0)
                                                .velocity(sc, vel_0),)


@pytest.fixture
def third_body():
    """List of third-body masses affecting the system."""
    return list(scb.CelestialBody.from_constants(["Mars", "Venus"]))


# endregion Fixtures #
# --------------------#


class TestInitialization:
    def test_initialization(self, state, third_body, origin):
        """Verifies that object is constructed correctly."""
        pytest.skip('USE GENERIC')
        # intialize
        # t0/tf bound the ephemeris cache and are required by the constructor
        t0 = state.epoch.et if hasattr(state.epoch, "et") else 0.0
        three_body_gravity = scb.ThreeBodyGravity(
            state.origin, third_body, J2000, t0=float(t0), tf=float(t0) + 86400.0
        )

        # ensure correct properties
        assert three_body_gravity._origin_name == origin.name
        assert three_body_gravity._origin_mu == awu.get_value_in_target_units(
            origin.grav_param, km**3 / sec**2
        )
        assert three_body_gravity._ref_frame == J2000
        assert three_body_gravity._pnt_masses == [b.name for b in third_body]

        # public property getters mirror the private attributes
        assert three_body_gravity.origin_name == three_body_gravity._origin_name
        assert three_body_gravity.origin_mu == three_body_gravity._origin_mu
        assert three_body_gravity.ref_frame is three_body_gravity._ref_frame
        assert three_body_gravity.pnt_masses == three_body_gravity._pnt_masses

    def test_no_spice_bodies_leaves_ephemeris_none(self, origin):
        """When every point mass is propagated, there's nothing to cache from SPICE."""
        mars = scb.CelestialBody.from_constants("Mars")
        et0 = scb.SpiceManager.cal2et("2000 JAN 01 12:00:00.000")
        tbg = scb.ThreeBodyGravity(
            origin, [mars], J2000, t0=et0, tf=et0 + 86400.0, propagated_bodies=[mars],
        )
        assert tbg._ephemeris is None


# NOTE: dead code?
# class TestOriginToPointMass:
#     def test_get_origin_to_point_mass_propagated_and_spice(self, origin):
#         """
#         _get_origin_to_point_mass has no caller anywhere in the codebase
#         (dead code) -- exercised directly here.
#         """
#         mars = scb.CelestialBody.from_constants("Mars")
#         venus = scb.CelestialBody.from_constants("Venus")
#         et0 = scb.SpiceManager.cal2et("2000 JAN 01 12:00:00.000")

#         tbg = scb.ThreeBodyGravity(
#             origin, [mars, venus], J2000,
#             t0=et0, tf=et0 + 86400.0, propagated_bodies=[mars],
#         )

#         # propagated body: position comes from current_state
#         pos = np.array([2.0e8, 1.0e7, 0.0])
#         result = tbg._get_origin_to_point_mass(
#             "MARS", {("position", mars.spice_id): pos}, et0
#         )
#         assert np.allclose(result, pos)

#         # ...missing from current_state -> raises
#         with pytest.raises(ValueError, match="missing in current_state"):
#             tbg._get_origin_to_point_mass("MARS", {}, et0)

#         # non-propagated body: resolved via SPICE, plain name
#         venus_pos = tbg._get_origin_to_point_mass("VENUS", {}, et0)
#         assert venus_pos.shape == (3,)

#         # same epoch -> cached (identical array object)
#         assert tbg._get_origin_to_point_mass("VENUS", {}, et0) is venus_pos

#         # different epoch -> cache resets
#         assert tbg._get_origin_to_point_mass("VENUS", {}, et0 + 3600.0) is not venus_pos

#         # barycenter spelling resolves too (its name never matches a propagated body)
#         mars_bary_pos = tbg._get_origin_to_point_mass("MARS BARYCENTER", {}, et0)
#         assert mars_bary_pos.shape == (3,)

#         # a "propagated" body with no spice_id can't be looked up in current_state
#         fake_body = SimpleNamespace(
#             name="Phony", spice_id=None, grav_param=SimpleNamespace(values=1.0)
#         )
#         tbg_fake = scb.ThreeBodyGravity(
#             origin, [mars], J2000, t0=et0, tf=et0 + 86400.0, propagated_bodies=[fake_body],
#         )
#         with pytest.raises(ValueError, match="no spice_id defined"):
#             tbg_fake._get_origin_to_point_mass("PHONY", {}, et0)


class TestComputeAcceleration:
    def test_propagated_body(self, origin):
        """
        A propagated third body's acceleration contribution is computed from
        current_state and summed with a non-propagated (SPICE-cached) body's
        contribution; a body whose position coincides exactly with the
        accelerated body's (the self term) is skipped rather than raising.
        """
        mars = scb.CelestialBody.from_constants("Mars")
        venus = scb.CelestialBody.from_constants("Venus")
        et0 = scb.SpiceManager.cal2et("2000 JAN 01 12:00:00.000")
        tbg = scb.ThreeBodyGravity(
            origin, [mars, venus], J2000, t0=et0, tf=et0 + 86400.0, propagated_bodies=[mars],
        )
        position = np.array([7000.0, 0.0, 0.0])

        acc = tbg.compute_acceleration(
            position, {("position", mars.spice_id): np.array([2.0e8, 0.0, 0.0])}, et0, origin
        )
        assert acc.shape == (3,)
        assert np.any(acc != 0.0)

        acc_self = tbg.compute_acceleration(
            position, {("position", mars.spice_id): position.copy()}, et0, origin
        )
        # Mars' self term is skipped, but Venus (SPICE) still contributes.
        assert np.any(acc_self != 0.0)


class TestComputePartials:
    def test_by_position_propagated_body(self, origin):
        """Same propagated + SPICE-body path as compute_acceleration, for the position partial."""
        mars = scb.CelestialBody.from_constants("Mars")
        venus = scb.CelestialBody.from_constants("Venus")
        et0 = scb.SpiceManager.cal2et("2000 JAN 01 12:00:00.000")
        tbg = scb.ThreeBodyGravity(
            origin, [mars, venus], J2000, t0=et0, tf=et0 + 86400.0, propagated_bodies=[mars],
        )
        position = np.array([7000.0, 0.0, 0.0])

        partial = tbg._compute_partial_by_position(
            position, {("position", mars.spice_id): np.array([2.0e8, 0.0, 0.0])}, et0, origin
        )
        assert partial.shape == (3, 3)
        assert np.any(partial != 0.0)

        partial_self = tbg._compute_partial_by_position(
            position, {("position", mars.spice_id): position.copy()}, et0, origin
        )
        # Mars' self term is skipped, but Venus (SPICE) still contributes.
        assert np.any(partial_self != 0.0)

    def test_by_third_body_position(self, origin):
        """None for a non-propagated body; zeros when either position norm is zero."""
        mars = scb.CelestialBody.from_constants("Mars")
        venus = scb.CelestialBody.from_constants("Venus")
        et0 = scb.SpiceManager.cal2et("2000 JAN 01 12:00:00.000")
        tbg = scb.ThreeBodyGravity(
            origin, [mars, venus], J2000, t0=et0, tf=et0 + 86400.0, propagated_bodies=[mars],
        )
        position = np.array([7000.0, 0.0, 0.0])

        assert tbg._compute_partial_by_third_body_position(
            position, {}, et0, origin, "VENUS"
        ) is None

        zero_partial = tbg._compute_partial_by_third_body_position(
            position, {("position", mars.spice_id): position.copy()}, et0, origin, "MARS"
        )
        assert np.allclose(zero_partial, 0.0)

        partial = tbg._compute_partial_by_third_body_position(
            position, {("position", mars.spice_id): np.array([2.0e8, 0.0, 0.0])}, et0, origin, "MARS"
        )
        assert partial.shape == (3, 3)
        assert np.any(partial != 0.0)

    def test_by_gm_propagated_body(self, origin):
        """Non-zero for a propagated body's own GM partial; zero for a non-propagated (SPICE) body."""
        mars = scb.CelestialBody.from_constants("Mars")
        venus = scb.CelestialBody.from_constants("Venus")
        et0 = scb.SpiceManager.cal2et("2000 JAN 01 12:00:00.000")
        tbg = scb.ThreeBodyGravity(
            origin, [mars, venus], J2000, t0=et0, tf=et0 + 86400.0, propagated_bodies=[mars],
        )
        position = np.array([7000.0, 0.0, 0.0])

        partial = tbg._compute_partial_by_gm(
            position, {("position", mars.spice_id): np.array([2.0e8, 0.0, 0.0])}, et0, origin, "MARS"
        )
        assert partial.shape == (3, 1)
        assert np.any(partial != 0.0)

        zero_partial = tbg._compute_partial_by_gm(position, {}, et0, origin, "VENUS")
        assert np.allclose(zero_partial, 0.0)


# NOTE: the rest of this class' methods are tested in integration tests


# ------------------------------------------------------------------#
#  Position and GM partials                                         #
# ------------------------------------------------------------------#
class TestPositionPartials:
    """The SPICE bodies' acceleration is numpy over positions from the Rust
    ephemeris cache. Autograd checks its analytical position and GM partials
    through check_force_model_partials; the autograd backend is chosen at
    import, so those checks run in a ``UseAutoGrad=TRUE`` process."""

    @pytest.fixture
    def tb(self, state, third_body):
        t0 = float(state.epoch.et)
        bodies = third_body + list(scb.CelestialBody.from_constants(["Sun", "Moon"]))
        return scb.ThreeBodyGravity(state.origin, bodies, J2000, t0=t0, tf=t0 + 86400.0)

    @pytest.fixture
    def samples(self, state):
        """Positions near Earth at epochs inside the cached interval."""
        rng = np.random.default_rng(3)
        t0 = float(state.epoch.et)
        epochs = t0 + rng.uniform(0.0, 86400.0, 10)
        positions = rng.uniform(-1.0, 1.0, (10, 3)) * rng.uniform(7e3, 4e5, (10, 1))
        return list(zip(epochs, positions))

    def test_cached_positions_match_single_lookups(self, tb, samples, origin):
        """The batched cache lookup gives, row by row, the single-body lookup."""
        assert [sid for _, sid, _ in tb._cached_bodies] == [499, 299, 10, 301]
        for t, _ in samples:
            single = [
                tb._ephemeris.get_relative_position(sid, origin.spice_id, t)
                for _, sid, _ in tb._cached_bodies
            ]
            np.testing.assert_array_equal(tb._cached_bodies_positions(t), np.array(single))

    def test_gm_state_override(self, tb, samples, sc):
        """A ``("gm", spice_id)`` state entry sets a SPICE body's GM in the
        acceleration, by its GM partial, and in the position partial, as it
        already did for propagated bodies; the cache used to ignore it. The GM
        partials of SPICE bodies used to be zero."""
        t, pos = samples[0]
        a_nominal = tb.compute_acceleration(pos, {}, t, sc)
        # the difference of two total accelerations is only good to eps*|a|
        roundoff = 8.0 * np.finfo(float).eps * np.abs(a_nominal).max()
        for name, sid, gm in tb._cached_bodies:
            state = {("gm", sid): awu(1.001 * gm, km**3 / sec**2)}
            da_dgm = tb._compute_partial_by_gm(pos, {}, t, sc, name).ravel()
            assert np.all(np.abs(0.001 * gm * da_dgm) > 1e3 * roundoff)
            np.testing.assert_allclose(
                tb.compute_acceleration(pos, state, t, sc) - a_nominal,
                0.001 * gm * da_dgm, rtol=1e-9, atol=roundoff,
            )

        state = {("gm", 10): awu(1.001 * tb._cached_bodies[2][2], km**3 / sec**2)}
        assert not np.allclose(
            tb._compute_partial_by_position(pos, state, t, sc),
            tb._compute_partial_by_position(pos, {}, t, sc),
            rtol=1e-6, atol=0.0,
        )

    @pytest.mark.parametrize("case, labels", [
        ("cached", {"x", "y", "z", "gm@499", "gm@299", "gm@10", "gm@301"}),
        ("propagated", {"x", "y", "z", "gm@499", "gm@10", "gm@301",
                        "x@301", "y@301", "z@301"}),
    ])
    def test_partial_check_under_autograd_backend(self, case, labels, tmp_path):
        """check_force_model_partials matches the analytical position and GM
        partials with autograd at several epochs and positions: with every
        body from the cache, and with the Moon propagated and GM overrides in
        the state, where the partials by the Moon's position are checked too."""
        script = textwrap.dedent('''
            import os, sys, types
            import numpy
            import scarabaeus as scb
            from scarabaeus.units.ArrayWUnits import ArrayWUnits as awu

            km, sec = scb.Units.get_units(["km", "sec"])
            J2000 = scb.Frame("J2000")
            for kernel in ("tests/test_data/kernels/lsk/naif0012.tls",
                           "tests/test_data/kernels/spk/de440s.bsp",
                           "tests/test_data/kernels/spk/mar097_mars_subset.bsp"):
                scb.SpiceManager.load_kernel(kernel)

            case, out_dir = sys.argv[1:]
            t0 = scb.SpiceManager.cal2et("2000 JAN 01 12:00:00.000")
            mars, venus, sun, moon = scb.CelestialBody.from_constants(
                ["Mars", "Venus", "Sun", "Moon"]
            )
            if case == "cached":
                bodies, propagated = [mars, venus, sun, moon], []
            else:
                bodies, propagated = [mars, sun, moon], [moon]
            tb = scb.ThreeBodyGravity(
                scb.CelestialBody.from_constants("Earth"), bodies, J2000,
                t0=t0, tf=t0 + 86400.0, propagated_bodies=propagated,
            )
            fm = types.SimpleNamespace(
                force_models={"ThreeBodyGravity": tb},
                _dynamics_mode_list=["ThreeBodyGravity"],
                _custom_models={},
            )

            os.chdir(out_dir)
            rng = numpy.random.default_rng(3)
            epochs = t0 + rng.uniform(0.0, 86400.0, 5)
            positions = rng.uniform(-1.0, 1.0, (5, 3)) * rng.uniform(7e3, 4e5, (5, 1))
            for t, pos in zip(epochs, positions):
                state = {}
                if case == "propagated":
                    state = {
                        ("position", 301): numpy.array(
                            scb.SpiceManager.get_pos_values("MOON", t, J2000, "EARTH")
                        ),
                        ("gm", 10): awu(1.001 * sun.grav_param.values, km**3 / sec**2),
                        ("gm", 301): 0.999 * moon.grav_param.values,
                    }
                scb.ForceModelTranslation._check_all_partials(
                    fm, pos, state, t, scb.Spacecraft("x", -1234),
                )
        ''')
        package_root = os.path.dirname(os.path.dirname(scb.__file__))
        repo = os.path.dirname(package_root)
        python_path = os.pathsep.join(filter(None, [package_root, os.environ.get("PYTHONPATH")]))
        env = {**os.environ, "UseAutoGrad": "TRUE", "PYTHONPATH": python_path}
        run = subprocess.run(
            [sys.executable, "-c", script, case, str(tmp_path)], cwd=repo, env=env,
            capture_output=True, text=True,
        )
        assert run.returncode == 0, run.stderr

        lines = [line.split(",") for line in (tmp_path / "partials_FMoutput.txt").read_text().splitlines()]
        assert {line[1] for line in lines} == {"ThreeBodyGravity"}
        assert {line[2].split("/d(")[1].rstrip(")") for line in lines} == labels
        # Per epoch: 3x3 by the spacecraft position, a 3-vector per GM and a
        # 3x3 per propagated body position
        n_gm = sum(label.startswith("gm@") for label in labels)
        n_propagated = sum(label.startswith("x@") for label in labels)
        assert len(lines) == 5 * (9 + 3 * n_gm + 9 * n_propagated)
        # A distant body's GM partial d/|d|^3 - b/|b|^3 cancels to ~|r|/|b| of
        # each term, so the two evaluations of it agree only to ~1e-10
        for line in lines:
            rel = 1e-9 if "/d(gm@" in line[2] else 1e-12
            assert float(line[3]) == pytest.approx(float(line[4]), rel=rel, abs=0.0)


# ------------------------------------------------------------------#
#  Third-body name resolution (ForceModelTranslation coercion)      #
# ------------------------------------------------------------------#
class TestThirdBodyCoercion:
    def test_accepts_names_and_objects(self):
        """third_bodies must accept plain names as well as CelestialBody objects.

        Third bodies used to be given as names and resolved through the constants
        library; when they became CelestialBody objects every name-based caller
        broke with ``AttributeError: 'str' object has no attribute 'name'`` deep
        inside ThreeBodyGravity. Names are resolved at the ForceModelTranslation
        boundary, so both spellings reach the model identically.
        """
        coerce = scb.ForceModelTranslation._coerce_third_bodies

        from_names = coerce(["MERCURY", "VENUS", "SUN"])
        assert all(isinstance(b, scb.CelestialBody) for b in from_names)
        assert [b.spice_id for b in from_names] == [199, 299, 10]

        # Objects pass through untouched, and a mixed list is fine
        venus = scb.CelestialBody.from_constants("VENUS")
        mixed = coerce(["MERCURY", venus])
        assert mixed[1] is venus
        assert mixed[0].spice_id == 199

        # A name and its object resolve to the same body and gravitational parameter
        assert from_names[1].spice_id == venus.spice_id
        assert from_names[1].grav_param.values == venus.grav_param.values

        # Empty inputs are left alone
        assert coerce(None) is None
        assert coerce([]) == []

    def test_accepts_barycenter_names(self):
        """Barycentre spellings must resolve to the system barycentre.

        The name-based API accepted "<BODY> BARYCENTER" (and the underscore and
        run-together spellings) before third bodies became objects, by stripping the
        suffix. Callers still pass them, so all spellings resolve here.
        """
        coerce = scb.ForceModelTranslation._coerce_third_bodies

        for spelling in ["MARS BARYCENTER", "MARS_BARYCENTER", "MARSBARYCENTER",
                         "mars barycenter", "  Mars_Barycenter  "]:
            body = coerce([spelling])[0]
            assert isinstance(body, scb.CelestialBody)
            assert body.spice_id == 4, f"{spelling!r} -> {body.spice_id}"

        # Other systems resolve to their own barycentre, and the plain name still
        # resolves to the body centre.
        assert coerce(["JUPITER BARYCENTER"])[0].spice_id == 5
        assert coerce(["EARTH BARYCENTER"])[0].spice_id == 3
        assert coerce(["MARS"])[0].spice_id == 499

        # Mixed with objects
        venus = scb.CelestialBody.from_constants("VENUS")
        assert [b.spice_id for b in coerce(["MARS BARYCENTER", venus])] == [4, 299]

    def test_rejects_unknown_entries(self):
        """An unresolvable name or a wrong type must say so plainly."""
        coerce = scb.ForceModelTranslation._coerce_third_bodies

        with pytest.raises(
            scb.ForceModelTranslation.UnknownThirdBodyError, match="constants library"
        ):
            coerce(["NOT_A_PLANET"])

        # ...including when it carries a BARYCENTER suffix
        with pytest.raises(
            scb.ForceModelTranslation.UnknownThirdBodyError, match="constants library"
        ):
            coerce(["NOT_A_PLANET BARYCENTER"])

        with pytest.raises(
            scb.ForceModelTranslation.UnknownThirdBodyError, match="int"
        ):
            coerce([399])


class TestBarycenterOrigin:
    """With a system barycentre as origin, the bodies of that system pull on
    the spacecraft but not on the origin (tudatpy issue 1284)."""

    @staticmethod
    def _direct(gm, origin2pm, position):
        body2pm = origin2pm - position
        return gm * body2pm / np.linalg.norm(body2pm) ** 3

    @staticmethod
    def _gm(body):
        return float(body.grav_param.convert_to(km**3 / sec**2).values)

    def test_system_bodies_pull_directly(self):
        """Earth and Moon add their direct terms alone; the Sun keeps its indirect term."""
        earth, moon, sun = scb.CelestialBody.from_constants(["EARTH", "MOON", "SUN"])
        emb = earth.barycenter()
        et0 = scb.SpiceManager.cal2et("2000 JAN 01 12:00:00.000")
        position = np.array([42164.0, 0.0, 0.0])
        tbg = scb.ThreeBodyGravity(emb, [earth, moon, sun], J2000, t0=et0, tf=et0 + 86400.0)

        def origin2(name):
            return np.asarray(scb.SpiceManager.get_pos_values(name, et0, "J2000", "EARTH BARYCENTER"), float)

        r_sun = origin2("SUN")
        expected = (
            self._direct(self._gm(earth), origin2("EARTH"), position)
            + self._direct(self._gm(moon), origin2("MOON"), position)
            + self._direct(self._gm(sun), r_sun, position)
            - self._gm(sun) * r_sun / np.linalg.norm(r_sun) ** 3
        )

        acc = tbg.compute_acceleration(position, {}, et0, emb)

        np.testing.assert_allclose(acc, expected, rtol=1e-10)

    def test_gm_partial_of_a_system_body_is_direct(self):
        """The GM partial of a body of the origin's system has no indirect term."""
        earth, moon = scb.CelestialBody.from_constants(["EARTH", "MOON"])
        emb = earth.barycenter()
        et0 = scb.SpiceManager.cal2et("2000 JAN 01 12:00:00.000")
        position = np.array([42164.0, 0.0, 0.0])
        tbg = scb.ThreeBodyGravity(emb, [earth, moon], J2000, t0=et0, tf=et0 + 86400.0)
        r_earth = np.asarray(scb.SpiceManager.get_pos_values("EARTH", et0, "J2000", "EARTH BARYCENTER"), float)

        partial = tbg._compute_partial_by_gm(position, {}, et0, emb, "EARTH")

        np.testing.assert_allclose(partial.ravel(), self._direct(1.0, r_earth, position), rtol=1e-10)

    def test_body_at_its_barycenter(self):
        """A body that sits at its barycentre (Mercury in DE440) gives a finite pull."""
        mercury = scb.CelestialBody.from_constants("MERCURY")
        barycenter = mercury.barycenter()
        et0 = scb.SpiceManager.cal2et("2000 JAN 01 12:00:00.000")
        position = np.array([3000.0, 0.0, 0.0])
        tbg = scb.ThreeBodyGravity(barycenter, [mercury], J2000, t0=et0, tf=et0 + 86400.0)

        acc = tbg.compute_acceleration(position, {}, et0, barycenter)

        np.testing.assert_allclose(acc, -self._gm(mercury) * position / 3000.0**3, rtol=1e-12)
