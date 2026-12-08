# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ===================================================#
#  Unit Tests for the RelativisticAcceleration class  #
# ===================================================#
import scarabaeus as scb
from scarabaeus.units.ArrayWUnits import ArrayWUnits as awu
import pytest
import numpy as np

km, kg, sec = scb.Units.get_units(["km", "kg", "sec"])
J2000 = scb.Frame("J2000")

SPICE_ID = -2468
EARTH_ID = 399
SUN_ID = 10
R0 = np.array([6800.0, 1200.0, 2400.0])
V0 = np.array([-1.4, 6.9, 2.1])
EPOCH = 2000.0
# Angular momentum per unit mass of the Earth [km^2/s]
J_EARTH = np.array([0.0, 0.0, 980.0])
C_KM_S = 299792.458

# --------------------#
# region    Fixtures  #
# --------------------#


@pytest.fixture
def earth():
    """Propagation origin."""
    return scb.CelestialBody.from_constants("Earth")


@pytest.fixture
def sun():
    """Owner of the PPN parameters, and the origin of a heliocentric leg."""
    return scb.CelestialBody.from_constants("Sun")


@pytest.fixture
def sc():
    """Spacecraft the acceleration acts on."""
    return scb.Spacecraft(
        "REL_SC", SPICE_ID, awu(100.0, kg), awu(1e-06, km**2), awu(1.5, None)
    )


def relativity(**kwargs):
    """Model with the Lense-Thirring angular momentum of the Earth."""
    kwargs.setdefault("angular_momentum", awu(J_EARTH, km**2 / sec))
    return scb.RelativisticAcceleration(**kwargs)


def ppn_state(origin, sc, sun, gamma=1.0, beta=1.0, r=R0, v=V0):
    """State carrying ``gamma_rel`` and ``beta_rel`` owned by the Sun."""
    definition = (
        scb.StateDefinition()
        .position(sc, scb.ArrayWFrame(np.asarray(r, dtype=float), km, J2000))
        .velocity(sc, scb.ArrayWFrame(np.asarray(v, dtype=float), km / sec, J2000))
    )
    if gamma is not None:
        definition = definition.param(
            "gamma_rel", sun, scb.ArrayWFrame(gamma, None, None), dynamics="static"
        )
    if beta is not None:
        definition = definition.param(
            "beta_rel", sun, scb.ArrayWFrame(beta, None, None), dynamics="static"
        )
    return scb.StateArray(
        epoch=scb.EpochArray(np.array([0.0]), sys="TDB", rep="NUM"),
        origin=origin,
        state=definition,
    )


def state_dict(v=V0, gamma=1.0, beta=1.0):
    """Propagated state seen by the model: the velocity and the PPN parameters."""
    return {
        ("velocity", SPICE_ID): np.asarray(v, dtype=float),
        ("gamma_rel", SUN_ID): gamma,
        ("beta_rel", SUN_ID): beta,
    }


def fd_jacobian(f, x, h):
    """Central-difference Jacobian of ``f`` at ``x``."""
    x = np.asarray(x, dtype=float)
    columns = []
    for i in range(x.size):
        step = np.zeros_like(x)
        step[i] = h
        columns.append((f(x + step) - f(x - step)) / (2.0 * h))
    return np.column_stack(columns)


def relative_error(analytic, numeric):
    """Largest entry-wise difference, scaled by the size of the Jacobian."""
    analytic = np.asarray(analytic, dtype=float)
    numeric = np.asarray(numeric, dtype=float)
    return np.abs(analytic - numeric).max() / np.abs(numeric).max()


# --------------------#
# endregion Fixtures  #
# --------------------#

# --------------------#
# region    Tests     #
# --------------------#


class TestConstruction:
    def test_defaults(self):
        """The default model is the Schwarzschild term of general relativity."""
        model = scb.RelativisticAcceleration()

        assert model.terms == ["schwarzschild"]
        assert model.gamma == 1.0
        assert model.beta == 1.0
        assert model.angular_momentum is None
        assert model.depends_on_velocity is True

    def test_lense_thirring_needs_angular_momentum(self):
        with pytest.raises(scb.RelativisticAcceleration.MissingAngularMomentumError):
            scb.RelativisticAcceleration(lense_thirring=True)

    def test_unbound_model_cannot_be_evaluated(self, sc):
        with pytest.raises(scb.RelativisticAcceleration.UnboundModelError):
            scb.RelativisticAcceleration().compute_acceleration(
                R0, state_dict(), EPOCH, sc
            )

    def test_missing_velocity_is_reported(self, earth, sc):
        model = scb.RelativisticAcceleration().bind(earth, J2000)

        with pytest.raises(scb.RelativisticAcceleration.MissingVelocityError):
            model.compute_acceleration(R0, {}, EPOCH, sc)

    def test_dict_round_trip(self):
        model = relativity(
            schwarzschild=False, de_sitter=True, lense_thirring=True, gamma=0.9, beta=1.1
        )

        restored = scb.RelativisticAcceleration.from_dict(model.to_dict())

        assert restored.terms == ["lense_thirring", "de_sitter"]
        assert (restored.gamma, restored.beta) == (0.9, 1.1)
        assert np.array_equal(
            awu.get_value_in_target_units(restored.angular_momentum, km**2 / sec),
            J_EARTH,
        )


class TestBinding:
    def test_bind_returns_a_bound_copy(self, earth):
        """One configuration can be bound to each leg; it stays unbound."""
        model = scb.RelativisticAcceleration()
        bound = model.bind(earth, J2000)

        assert bound is not model
        assert model.origin_name is None
        assert bound.origin_name == earth.name
        assert bound.ref_frame == J2000

    def test_reads_the_ppn_parameters_of_the_state(self, earth, sc, sun):
        bound = scb.RelativisticAcceleration().bind(earth, J2000, ppn_state(earth, sc, sun))

        assert bound.gamma_key == ("gamma_rel", SUN_ID)
        assert bound.beta_key == ("beta_rel", SUN_ID)

    def test_without_ppn_parameters_uses_the_configured_values(self, earth, sc, sun):
        state = ppn_state(earth, sc, sun, gamma=None, beta=None)
        bound = scb.RelativisticAcceleration(gamma=0.5).bind(earth, J2000, state)

        assert bound.gamma_key is None and bound.beta_key is None
        assert bound._get_gamma(state_dict()) == 0.5

    def test_duplicate_parameter_is_rejected(self, earth, sc, sun):
        state = scb.StateArray(
            epoch=scb.EpochArray(np.array([0.0]), sys="TDB", rep="NUM"),
            origin=earth,
            state=scb.StateDefinition()
            .position(sc, scb.ArrayWFrame(R0, km, J2000))
            .velocity(sc, scb.ArrayWFrame(V0, km / sec, J2000))
            .param("gamma_rel", sun, scb.ArrayWFrame(1.0, None, None), dynamics="static")
            .param("gamma_rel", earth, scb.ArrayWFrame(1.0, None, None), dynamics="static"),
        )

        with pytest.raises(scb.RelativisticAcceleration.DuplicateParameterError):
            scb.RelativisticAcceleration().bind(earth, J2000, state)

    def test_ownerless_parameter_is_rejected(self):
        """The propagator places a dynamics partial by its owner's spice_id."""
        entries = [("gamma_rel", 1, "estimated", "static", None, None)]

        with pytest.raises(scb.RelativisticAcceleration.OwnerlessParameterError):
            scb.RelativisticAcceleration._parameter_key(entries, "gamma_rel")


class TestAcceleration:
    def test_all_terms_off_is_zero(self, earth, sc):
        model = scb.RelativisticAcceleration(schwarzschild=False).bind(earth, J2000)

        assert model.terms == []
        assert not np.any(model.compute_acceleration(R0, state_dict(), EPOCH, sc))

    @pytest.mark.parametrize("gamma, beta", [(1.0, 1.0), (0.8, 1.3)])
    def test_schwarzschild_on_a_circular_orbit(self, earth, sc, sun, gamma, beta):
        """With r.v = 0 and v^2 = mu/r the term is (2 beta + gamma) mu^2 r / (c^2 r^4),
        here read from the state."""
        mu = awu.get_value_in_target_units(earth.grav_param, km**3 / sec**2)
        r_vec = np.array([7000.0, 0.0, 0.0])
        v_vec = np.array([0.0, np.sqrt(mu / 7000.0), 0.0])
        model = scb.RelativisticAcceleration().bind(earth, J2000, ppn_state(earth, sc, sun))

        acc = model.compute_acceleration(
            r_vec, state_dict(v=v_vec, gamma=gamma, beta=beta), EPOCH, sc
        )

        expected = (2.0 * beta + gamma) * mu**2 * r_vec / (C_KM_S**2 * 7000.0**4)
        assert acc == pytest.approx(expected, rel=1e-13)

    def test_lense_thirring_on_an_equatorial_orbit(self, earth, sc):
        """With r.J = 0 the term is (1 + gamma) mu / (c^2 r^3) v x J."""
        mu = awu.get_value_in_target_units(earth.grav_param, km**3 / sec**2)
        r_vec = np.array([7000.0, 0.0, 0.0])
        v_vec = np.array([0.0, 7.5, 0.0])
        model = relativity(schwarzschild=False, lense_thirring=True).bind(earth, J2000)

        acc = model.compute_acceleration(r_vec, state_dict(v=v_vec), EPOCH, sc)

        expected = 2.0 * mu / (C_KM_S**2 * 7000.0**3) * np.cross(v_vec, J_EARTH)
        assert acc == pytest.approx(expected, rel=1e-13)

    def test_de_sitter_precesses_at_the_geodetic_rate(self, earth, sc):
        """a = (1 + 2 gamma) Omega x v; Omega is along the normal to the Earth's
        orbit, and (1 + 2 gamma)/2 |Omega| is the geodetic precession. Its
        19.2 mas/yr mean grows by sqrt(1 - e^2)/(1 - e)^3 at perihelion, where
        the Earth is on 1 January 2000."""
        model = scb.RelativisticAcceleration(schwarzschild=False, de_sitter=True).bind(
            earth, J2000
        )
        a_x, a_y = (
            model.compute_acceleration(R0, state_dict(v=v), EPOCH, sc)
            for v in np.identity(3)[:2]
        )
        omega = np.array([a_y[2], -a_x[2], a_x[1]]) / 3.0

        obliquity = np.radians(23.4392911)
        pole = np.array([0.0, -np.sin(obliquity), np.cos(obliquity)])
        mas_per_year = 1.5 * np.linalg.norm(omega) * 365.25 * 86400.0 * np.degrees(1.0) * 3.6e6
        assert np.arccos(np.dot(omega, pole) / np.linalg.norm(omega)) < 1e-4
        e = 0.0167
        assert mas_per_year == pytest.approx(
            19.2 * np.sqrt(1.0 - e**2) / (1.0 - e) ** 3, rel=1e-2
        )

    def test_no_de_sitter_term_around_the_sun(self, sun, sc):
        model = scb.RelativisticAcceleration(schwarzschild=False, de_sitter=True).bind(
            sun, J2000
        )
        r_sun = np.array([1.2e8, 8.0e7, 1.0e7])

        assert not np.any(model.compute_acceleration(r_sun, state_dict(), EPOCH, sc))
        assert model._compute_partial_by_gm(r_sun, state_dict(), EPOCH, sc, SUN_ID) is None


class TestPartials:
    @pytest.fixture(
        params=[
            {"schwarzschild": True},
            {"schwarzschild": False, "lense_thirring": True},
            {"schwarzschild": False, "de_sitter": True},
            {"schwarzschild": True, "lense_thirring": True, "de_sitter": True},
        ],
        ids=["schwarzschild", "lense_thirring", "de_sitter", "all"],
    )
    def model(self, request, earth, sc, sun):
        return relativity(**request.param).bind(earth, J2000, ppn_state(earth, sc, sun))

    @staticmethod
    def state(v=V0):
        """PPN parameters away from general relativity, and the GMs estimated."""
        return {
            **state_dict(v=v, gamma=1.02, beta=0.97),
            ("gm", EARTH_ID): 398600.4415,
            ("gm", SUN_ID): 1.32712440041939e11,
        }

    def test_by_position(self, model, sc):
        state = self.state()
        numeric = fd_jacobian(
            lambda r: model.compute_acceleration(r, state, EPOCH, sc), R0, 1e-2
        )
        if not np.any(numeric):
            # The de Sitter term does not depend on position
            assert not np.any(model._compute_partial_by_position(R0, state, EPOCH, sc))
            return

        assert relative_error(
            model._compute_partial_by_position(R0, state, EPOCH, sc), numeric
        ) < 1e-8

    def test_by_velocity(self, model, sc):
        state = self.state()
        numeric = fd_jacobian(
            lambda v: model.compute_acceleration(R0, self.state(v=v), EPOCH, sc), V0, 1e-4
        )

        assert relative_error(
            model._compute_partial_by_velocity(R0, state, EPOCH, sc), numeric
        ) < 1e-8

    @pytest.mark.parametrize(
        "key, partial",
        [
            (("gamma_rel", SUN_ID), "_compute_partial_by_gamma"),
            (("beta_rel", SUN_ID), "_compute_partial_by_beta"),
        ],
    )
    def test_by_ppn_parameter(self, model, sc, key, partial):
        state = self.state()
        numeric = fd_jacobian(
            lambda x: model.compute_acceleration(R0, {**state, key: x[0]}, EPOCH, sc),
            [state[key]],
            1e-3,
        )
        analytic = getattr(model, partial)(R0, state, EPOCH, sc)
        if not np.any(numeric):
            # Only the Schwarzschild term depends on beta
            assert not np.any(analytic)
            return

        assert relative_error(np.reshape(analytic, (3, 1)), numeric) < 1e-8

    @pytest.mark.parametrize("spice_id", [EARTH_ID, SUN_ID])
    def test_by_gm(self, model, sc, spice_id):
        state = self.state()
        key = ("gm", spice_id)
        numeric = fd_jacobian(
            lambda x: model.compute_acceleration(R0, {**state, key: x[0]}, EPOCH, sc),
            [state[key]],
            # At most quadratic in a GM, so the central difference is exact and
            # a large step keeps it clear of round-off
            1e-2 * state[key],
        )
        analytic = model._compute_partial_by_gm(R0, state, EPOCH, sc, spice_id)
        if not np.any(numeric):
            assert analytic is None
            return

        assert relative_error(analytic, numeric) < 1e-8

    def test_no_gm_partial_for_other_bodies(self, model, sc):
        assert model._compute_partial_by_gm(R0, self.state(), EPOCH, sc, 301) is None


class TestForceModel:
    def test_rejects_other_types(self, sc):
        with pytest.raises(scb.ForceModelTranslation.RelativisticAccelerationTypeError):
            scb.ForceModelTranslation(primary_body=sc, relativistic_acceleration=True)

    def test_asks_for_the_velocity_partial(self, sc):
        force_model = scb.ForceModelTranslation(
            primary_body=sc, relativistic_acceleration=scb.RelativisticAcceleration()
        )

        assert force_model._velocity_partial_active is True

    @pytest.mark.parametrize(
        "origin_name, label",
        [
            ("Earth", "RelativisticAcceleration(schwarzschild, lense_thirring, de_sitter)"),
            ("Sun", "RelativisticAcceleration(schwarzschild, lense_thirring)"),
        ],
    )
    def test_force_list_names_the_active_terms(self, sc, sun, origin_name, label):
        origin = scb.CelestialBody.from_constants(origin_name)
        force_model = scb.ForceModelTranslation(
            primary_body=sc,
            relativistic_acceleration=relativity(lense_thirring=True, de_sitter=True),
        )
        force_model.initialize_force_models(ppn_state(origin, sc, sun), J2000, 0.0)

        assert label in force_model.list_forces()

    def test_dict_round_trip(self, earth, sc, sun):
        force_model = scb.ForceModelTranslation(
            primary_body=sc,
            relativistic_acceleration=relativity(lense_thirring=True, gamma=0.9),
        )

        restored = scb.ForceModelTranslation.from_dict(force_model.to_dict(), sc)
        restored.initialize_force_models(ppn_state(earth, sc, sun), J2000, 0.0)

        rebuilt = restored.force_models["RelativisticAcceleration"]
        assert rebuilt.terms == ["schwarzschild", "lense_thirring"]
        assert rebuilt.gamma == 0.9
        assert rebuilt.gamma_key == ("gamma_rel", SUN_ID)

    @pytest.mark.parametrize(
        "rhs, partial",
        [
            (f"gamma_rel@{SUN_ID}", "_compute_partial_by_gamma"),
            (f"beta_rel@{SUN_ID}", "_compute_partial_by_beta"),
        ],
    )
    def test_reports_the_ppn_partials(self, earth, sc, sun, rhs, partial):
        force_model = scb.ForceModelTranslation(
            primary_body=sc, relativistic_acceleration=scb.RelativisticAcceleration()
        )
        force_model.initialize_force_models(ppn_state(earth, sc, sun), J2000, 0.0)
        model = force_model.force_models["RelativisticAcceleration"]

        reported = force_model._collect_partials(
            f"acceleration@{SPICE_ID}_by_{rhs}", awu(R0, km), state_dict(), EPOCH, sc
        )

        assert reported.units == km / sec**2
        assert reported.values[:, 0] == pytest.approx(
            getattr(model, partial)(R0, state_dict(), EPOCH, sc)
        )

    def test_unowned_ppn_partial_is_not_reported(self, earth, sc, sun):
        """A gamma_rel the model does not read has no dynamics partial."""
        force_model = scb.ForceModelTranslation(
            primary_body=sc, relativistic_acceleration=scb.RelativisticAcceleration()
        )
        force_model.initialize_force_models(ppn_state(earth, sc, sun), J2000, 0.0)

        assert force_model._collect_partials(
            f"acceleration@{SPICE_ID}_by_gamma_rel@{EARTH_ID}",
            awu(R0, km),
            state_dict(),
            EPOCH,
            sc,
        ) is None

    def test_gm_partial_adds_the_point_mass_and_relativity(self, earth, sc, sun):
        force_model = scb.ForceModelTranslation(
            primary_body=sc, relativistic_acceleration=scb.RelativisticAcceleration()
        )
        force_model.initialize_force_models(ppn_state(earth, sc, sun), J2000, 0.0)
        point_mass = force_model.force_models["PointMassGravity"]
        model = force_model.force_models["RelativisticAcceleration"]

        reported = force_model._collect_partials(
            f"acceleration@{SPICE_ID}_by_gm@{EARTH_ID}",
            awu(R0, km),
            state_dict(),
            EPOCH,
            sc,
        )

        expected = np.reshape(
            point_mass._compute_partial_by_gm(awu(R0, km), state_dict(), EPOCH, sc).values,
            (3, 1),
        ) + model._compute_partial_by_gm(R0, state_dict(), EPOCH, sc, EARTH_ID)
        assert reported.values == pytest.approx(expected, rel=1e-15)


# --------------------#
# endregion Tests     #
# --------------------#

# ------------------------------------------------------------------#
# region  Propagation                                                #
# ------------------------------------------------------------------#
R_PROP = np.array([7000.0, 0.0, 1000.0])
V_PROP = np.array([0.0, 7.3, 0.5])
PROP_END = 6000.0


def propagate(origin, sc, sun, x0):
    """Propagate ``[r, v, gamma_rel, beta_rel]`` with every term on; return the
    final position and velocity and the final STM."""
    propagator = scb.Propagator(
        primary_body=sc,
        state_vector=ppn_state(origin, sc, sun, x0[6], x0[7], x0[:3], x0[3:6]),
        tspan=scb.EpochArray(np.linspace(0.0, PROP_END, 4), sys="TDB", rep="NUM"),
        force_models=scb.ForceModelTranslation(
            primary_body=sc,
            relativistic_acceleration=relativity(lense_thirring=True, de_sitter=True),
        ),
        display_progress=False,
    )
    propagator.propagate()

    propagated = propagator.propagated_state_array
    final = np.concatenate(
        [np.asarray(component[5].quantity.values)[-1] for component in propagated.state[:2]]
    )
    stm = np.asarray(propagator.STM.quantity.values)
    size = int(round(stm.shape[-1] ** 0.5))
    return final, stm[-1].reshape(size, size)


class TestPropagation:
    def test_stm_matches_re_propagation(self, earth, sc, sun):
        """gamma_rel and beta_rel are estimable: their STM columns are the
        sensitivity of the trajectory to them."""
        x0 = np.concatenate((R_PROP, V_PROP, [1.0, 1.0]))
        _, stm = propagate(earth, sc, sun, x0)

        # The acceleration is linear in gamma and beta, so a large step keeps
        # the difference well above the integration error
        step = 0.5
        for j in (6, 7):
            ends = []
            for sign in (1.0, -1.0):
                x = x0.copy()
                x[j] += sign * step
                end, _ = propagate(earth, sc, sun, x)
                ends.append(end)
            numeric = (ends[0] - ends[1]) / (2.0 * step)

            assert relative_error(stm[:6, j], numeric) < 1e-5


# endregion                                                          #
# ------------------------------------------------------------------#
