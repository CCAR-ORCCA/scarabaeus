# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
#=============================================#
#  Integration Tests for the ScenarioSetup   #
#=============================================#
import scarabaeus as scb
import numpy as np
import pytest

pytestmark = pytest.mark.skip(reason = 'UPDATE')
from pathlib import Path
km, kg, sec = scb.Units.get_units(['km', 'kg', 'sec'])
J2000   = scb.Frame('J2000')

#--------------------#
# region    Fixtures #
#--------------------#

@pytest.fixture
def epochs():
    time_0 = scb.SpiceManager.jd2et(2461809.72995654 + 1 / 3)
    time_f = scb.SpiceManager.jd2et(2461809.72995654 + 1)
    dt = 60 * 60
    epoch_array = scb.EpochArray(np.arange(time_0, time_f, dt), sys="TDB")

    return epoch_array

@pytest.fixture
def origin():

    origin = scb.CelestialBody.from_constants("SUN")

    return origin

@pytest.fixture
def sc():
    Orbiter_area = scb.ArrayWUnits(1e-06, km**2)
    Orbiter_cr_srp = scb.ArrayWUnits(1.5, None)
    return scb.Spacecraft("Orbiter",-1000,  scb.ArrayWUnits(2000.0, kg), Orbiter_area,Orbiter_cr_srp)

@pytest.fixture
def state_dict(sc):
    leg1_state_definition = [
    (
        "position",
        3,
        "estimated",
        "dynamic",
        sc,
        scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000),
    ),
    (
        "velocity",
        3,
        "estimated",
        "dynamic",
        sc,
        scb.ArrayWFrame(np.array([0.0, 7.546049, 0.0]), km / sec, J2000),
    ),
]
    return leg1_state_definition

@pytest.fixture
def state(epochs, origin, state_dict):
    """ Define stateArray object """
    return scb.StateArray(epochs[0], origin,  state=scb.StateDefinition.from_components(state_dict))

@pytest.fixture
def force_model(sc):
    return scb.ForceModelTranslation(primary_body=sc,)

@pytest.fixture
def propagator(sc, state,epochs,force_model):

    prop = scb.Propagator(
    primary_body=sc,
    state_vector=state,
    tspan=epochs,
    force_models=force_model)
    return prop

# ---- "leo_*" fixtures: a safe, realistic Earth-LEO setup used by the new
# tests below that need a real (non-exploding) propagate() call. The
# module's own `epochs`/`origin`/`sc`/`state` fixtures above place a 7000 km
# circular-ish state around the SUN, which is numerically unsafe to
# integrate (real Sun-centered circular speed at that radius is ~4359 km/s,
# so those fixtures are fine for construction-only tests but not for actual
# propagation). These fixtures mirror the safe pattern used throughout
# test_mission_propagation.py (Earth origin, 60s steps).
@pytest.fixture
def leo_epochs():
    time_0 = scb.SpiceManager.cal2et("2029 APR 01 00:00:00")
    time_f = scb.SpiceManager.cal2et("2029 APR 01 00:20:00")
    dt = 60
    return scb.EpochArray(np.arange(time_0, time_f, dt), sys="TDB")

@pytest.fixture
def leo_origin():
    return scb.CelestialBody.from_constants("Earth")

@pytest.fixture
def leo_sc():
    area = scb.ArrayWUnits(1e-06, km**2)
    cr = scb.ArrayWUnits(1.5, None)
    return scb.Spacecraft("LeoOrbiter", -1001, scb.ArrayWUnits(2000.0, kg), area, cr)

@pytest.fixture
def leo_init_state(leo_epochs, leo_origin, leo_sc):
    a = 6778.0
    mu = leo_origin.grav_param.values
    v = float(np.sqrt(mu / a))
    pos0 = scb.ArrayWFrame(np.array([a, 0.0, 0.0]), km, J2000)
    vel0 = scb.ArrayWFrame(np.array([0.0, v, 0.0]), km / sec, J2000)
    return scb.StateArray(
        leo_epochs[0], leo_origin,
        state=scb.StateDefinition().position(leo_sc, pos0).velocity(leo_sc, vel0),
    )

@pytest.fixture
def leo_force_model(leo_sc):
    return scb.ForceModelTranslation(primary_body=leo_sc)

@pytest.fixture
def leo_propagator(leo_sc, leo_init_state, leo_epochs, leo_force_model):
    return scb.Propagator(
        primary_body=leo_sc,
        state_vector=leo_init_state,
        tspan=leo_epochs,
        force_models=leo_force_model,
    )

@pytest.fixture
def propagated_mission(leo_sc, leo_init_state, leo_epochs, leo_propagator):
    """A single-leg, already-propagated ScenarioSetup on a safe LEO orbit."""
    MS = scb.MissionSequence("LEO_SEQUENCE")
    MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
    mission = scb.ScenarioSetup(MS)
    mission.propagate(verbose=False)
    return mission

# endregion Fixtures #
#--------------------#

#--------------#
# region Tests #
#--------------#

def _dv_leg_setup(leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator, dv1_model):
    """Shared 2-leg-plus-burn scaffold for the ImpulsiveBurn TypeError tests."""
    leg2_state = scb.StateArray(
        epoch=scb.EpochArray(np.full(1, np.nan), sys="TDB"),
        origin=leo_origin,
        state=scb.StateDefinition()
        .position(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km, J2000))
        .velocity(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km / sec, J2000)),
    )
    t0_leg2 = float(leo_epochs[-1].et)
    leg2_epochs = scb.EpochArray(np.arange(t0_leg2, t0_leg2 + 300, 60), sys="TDB")
    leg2_prop = scb.Propagator(
        primary_body=leo_sc, state_vector=leg2_state, tspan=leg2_epochs, force_models=leo_force_model
    )

    MS = scb.MissionSequence("DV_TYPE_SEQUENCE")
    MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
    MS.addBurn("dv1", dv1_model, leo_propagator)
    MS.addLeg("leg2", None, leg2_state, leg2_prop, None, leg2_epochs)
    return MS


class TestInitialization:

    def test_initialization(self, state_dict, state, epochs, origin, propagator):
        """Object is constructed correctly."""
        leg1_model = scb.StateArray(epoch=epochs[0],origin=origin,state=scb.StateDefinition.from_components(state_dict))
        MS = scb.MissionSequence("ORCCA_SEQUENCE")
        MS.addLeg("First Leg", scb.ArrayWUnits(58000, sec), leg1_model, propagator, scb.ArrayWUnits(360, sec))
        Scenario = scb.ScenarioSetup(MS)

        assert Scenario._mission_sequence == MS
        assert Scenario._len_sequence == len(MS.names)
        assert Scenario._propagator == propagator
        assert Scenario._origin == origin

        # origin property getter/setter
        assert Scenario.origin == origin
        new_origin = scb.CelestialBody.from_constants("EARTH")
        Scenario.origin = new_origin
        assert Scenario.origin == new_origin
        Scenario.origin = origin

        # tolerance properties
        assert Scenario.atol == 2.220446049250313e-11
        assert Scenario.rtol == 2.220446049250313e-11

        # propagated_state_array before propagate() has been called: no result
        # to return yet, consistent with total_position/total_velocity's
        # RuntimeError for the same precondition.
        with pytest.raises(RuntimeError, match="Call scenario.propagate"):
            _ = Scenario.propagated_state_array

        # accumulators are empty until propagate() runs
        assert Scenario.total_parameters == []
        assert Scenario.STM == []
        assert Scenario.total_components == {}

        # total_position/total_velocity require propagate() to have populated totals
        # (this is _pick_primary's empty-_total_components RuntimeError, not the
        # fallback-search branches covered separately in TestPickPrimary below)
        with pytest.raises(RuntimeError):
            _ = Scenario.total_position
        with pytest.raises(RuntimeError):
            _ = Scenario.total_velocity

        # full_state_vector reflects the scenario-global state definition
        full_state = Scenario.full_state_vector
        assert isinstance(full_state, scb.StateArray)
        assert full_state.origin == origin


class TestMergeStateListWithOld:

    def test_inherits_from_old_state_vector(self, state_dict, state, epochs, origin, propagator):
        """_merge_state_list_with_old inherits values from the previous state vector."""
        leg1_model = scb.StateArray(epoch=epochs[0], origin=origin, state=scb.StateDefinition.from_components(state_dict))
        MS = scb.MissionSequence("ORCCA_SEQUENCE")
        MS.addLeg("First Leg", scb.ArrayWUnits(58000, sec), leg1_model, propagator, scb.ArrayWUnits(360, sec))
        Scenario = scb.ScenarioSetup(MS)

        update_list = Scenario._merge_state_list_with_old(state_dict)

        assert len(update_list) == len(state_dict)
        for (orig_name, orig_size, orig_est, orig_dyn, orig_body, orig_awf), \
                (new_name, new_size, new_est, new_dyn, new_body, new_awf) in zip(state_dict, update_list):
            assert new_name == orig_name
            assert new_size == orig_size
            assert new_est == orig_est
            assert new_dyn == orig_dyn
            assert new_body is orig_body
            assert np.allclose(new_awf.quantity.values, orig_awf.quantity.values)

    def test_new_component_keeps_own_initial_condition(self, state_dict, state, epochs, origin, propagator, sc):
        """A component absent from the old state list keeps its own IC rather than inheriting one."""
        leg1_model = scb.StateArray(epoch=epochs[0], origin=origin, state=scb.StateDefinition.from_components(state_dict))
        MS = scb.MissionSequence("ORCCA_SEQUENCE")
        MS.addLeg("First Leg", scb.ArrayWUnits(58000, sec), leg1_model, propagator, scb.ArrayWUnits(360, sec))
        Scenario = scb.ScenarioSetup(MS)

        # A genuinely new component: not present in state_dict (and therefore not
        # in Scenario._state_vector_old.state, which was built from state_dict).
        new_ic = scb.ArrayWFrame(scb.ArrayWUnits(np.array([1.0]), None), None)
        new_component = ("eta_srp", 1, "estimated", "static", sc, new_ic)

        new_list = list(state_dict) + [new_component]
        updated = Scenario._merge_state_list_with_old(new_list)

        assert len(updated) == len(new_list)
        # position/velocity are inherited (same as test_inherits_from_old_state_vector)
        assert np.allclose(updated[0][5].quantity.values, state_dict[0][5].quantity.values)
        assert np.allclose(updated[1][5].quantity.values, state_dict[1][5].quantity.values)
        # eta_srp is truly new: its value comes from its OWN initial condition,
        # not inherited from anything in _state_vector_old.
        eta_name, eta_size, eta_est, eta_dyn, eta_body, eta_awf = updated[2]
        assert eta_name == "eta_srp"
        assert eta_body is sc
        assert np.allclose(eta_awf.quantity.values, new_ic.quantity.values)


class TestCompKey:

    def test_comp_key_direct(self, state_dict, state, epochs, origin, propagator, sc):
        """_comp_key builds the (name, size, spice_id, frame, occ) tuple key."""
        leg1_model = scb.StateArray(epoch=epochs[0], origin=origin, state=scb.StateDefinition.from_components(state_dict))
        MS = scb.MissionSequence("ORCCA_SEQUENCE")
        MS.addLeg("First Leg", scb.ArrayWUnits(58000, sec), leg1_model, propagator, scb.ArrayWUnits(360, sec))
        Scenario = scb.ScenarioSetup(MS)

        awf = scb.ArrayWFrame(np.array([1.0, 2.0, 3.0]), km, J2000)
        key = Scenario._comp_key("position", 3, sc, awf, occ=0)

        assert key == ("position", 3, sc.spice_id, "J2000", 0)


class TestPickPrimary:

    def test_pick_primary_fallback_branches(self, propagated_mission, leo_sc):
        """_pick_primary falls back to body-identity, first-occ, then any-name matches."""
        mission = propagated_mission
        pb = mission.primary_body
        assert pb is leo_sc

        # Locate the real 'position' key produced by propagate().
        pos_key = next(k for k in mission.total_components if k[0] == "position")
        item = mission.total_components.pop(pos_key)
        name, size, sid, frame_name, occ = pos_key

        # --- Branch 2: body-identity match (meta['body'] is pb), sid no longer matches.
        # Propagator.__init__ deep-copies the state vector, so the 'body' object
        # inside a real propagated component's meta is a deep-copied Spacecraft,
        # not `pb` itself - set it explicitly to `pb` to exercise this branch.
        item_b2 = dict(item)
        item_b2["meta"] = dict(item["meta"])
        item_b2["meta"]["body"] = pb
        key_b2 = (name, size, None, frame_name, occ)
        mission.total_components[key_b2] = item_b2
        awf2, ep2 = mission._pick_primary("position")
        assert awf2 is item_b2["awf"]
        assert ep2 is item_b2["epochs"]
        del mission.total_components[key_b2]

        # --- Branch 3: first occ==0 regardless of body (body identity broken too)
        item_b3 = dict(item)
        item_b3["meta"] = dict(item["meta"])
        item_b3["meta"]["body"] = object()  # no longer `pb`
        key_b3 = (name, size, None, frame_name, 0)
        mission.total_components[key_b3] = item_b3
        awf3, ep3 = mission._pick_primary("position")
        assert awf3 is item_b3["awf"]
        del mission.total_components[key_b3]

        # --- Branch 4: any match by name (occ != 0, so branch 3 no longer matches)
        key_b4 = (name, size, None, frame_name, 1)
        mission.total_components[key_b4] = item_b3
        awf4, ep4 = mission._pick_primary("position")
        assert awf4 is item_b3["awf"]
        del mission.total_components[key_b4]

        # restore
        mission.total_components[pos_key] = item


class TestAppendTotalFromState:

    def test_static_vector_tile_branch(self, leo_sc, leo_origin, leo_epochs, leo_force_model):
        """A static vector-valued parameter is tiled across every retained epoch."""
        a_fogm0 = scb.ArrayWFrame(np.array([1e-9, 2e-9, 3e-9]), km * sec**-2, J2000)
        state_def = (
            scb.StateDefinition()
            .position(leo_sc, scb.ArrayWFrame(np.array([6778.0, 0.0, 0.0]), km, J2000))
            .velocity(leo_sc, scb.ArrayWFrame(np.array([0.0, 7.6, 0.0]), km / sec, J2000))
            .param("a_fogm", leo_sc, a_fogm0, dynamics="static")
        )
        state = scb.StateArray(epoch=leo_epochs[0], origin=leo_origin, state=state_def)
        prop = scb.Propagator(
            primary_body=leo_sc, state_vector=state, tspan=leo_epochs, force_models=leo_force_model
        )
        MS = scb.MissionSequence("STATIC_VEC_SEQUENCE")
        MS.addLeg("leg1", None, state, prop, None, leo_epochs)
        mission = scb.ScenarioSetup(MS)
        mission.propagate(verbose=False)

        a_fogm_key = ("a_fogm", 3, leo_sc.spice_id, "J2000", 0)
        total = mission.total_components[a_fogm_key]
        vals = np.asarray(total["awf"].quantity.values)
        # tiled across every retained epoch of the (only) leg
        assert vals.shape == (total["epochs"].size, 3)
        np.testing.assert_allclose(vals, np.tile(a_fogm0.quantity.values, (vals.shape[0], 1)))


class TestBuildFullPropagatedStateArray:

    def test_defensive_fallback_branches(self, propagated_mission):
        """Empty totals, a missing 'position' component, and stray keys all fall back safely."""
        mission = propagated_mission
        saved = mission.total_components
        sample_item = next(iter(saved.values()))

        # empty _total_components falls back to the last-leg array
        mission._total_components = {}
        fallback = mission._build_full_propagated_state_array()
        assert fallback is mission._propagated_state_array

        # non-empty but no 'position' component -> _pick_primary returns
        # (None, None) -> fallback to the last-leg array
        renamed = {}
        for key, item in saved.items():
            new_key = ("not_position",) + key[1:]
            new_item = dict(item)
            new_item["meta"] = dict(item["meta"])
            new_item["meta"]["name"] = "not_position"
            renamed[new_key] = new_item
        mission._total_components = renamed
        fallback2 = mission._build_full_propagated_state_array()
        assert fallback2 is mission._propagated_state_array

        # a stray key absent from the scenario state-def map is skipped
        mutated = dict(saved)
        bogus_key = ("bogus_component", 1, None, None, 0)
        mutated[bogus_key] = {
            "awf": sample_item["awf"],
            "epochs": sample_item["epochs"],
            "meta": {"name": "bogus_component", "size": 1, "body": None, "frame": None, "occ": 0},
        }
        mission._total_components = mutated
        built = mission._build_full_propagated_state_array()
        names = [c[0] for c in built.state]
        assert "bogus_component" not in names
        assert "position" in names

        # every key is a stray key -> components list ends up empty -> fallback
        # to the last-leg array. Named 'position' so _pick_primary still
        # resolves full_epochs, but with a (sid, frame_name) that can't match
        # the real scenario map.
        all_bogus = {
            ("position", 3, None, None, 0): {
                "awf": sample_item["awf"],
                "epochs": sample_item["epochs"],
                "meta": {"name": "position", "size": 3, "body": None, "frame": None, "occ": 0},
            }
        }
        mission._total_components = all_bogus
        fallback3 = mission._build_full_propagated_state_array()
        assert fallback3 is mission._propagated_state_array

        # restore
        mission._total_components = saved


class TestPropagateRaises:

    def test_missing_velocity_after_burn(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """A leg with no 'velocity' component right after a pending burn raises RuntimeError."""
        dv1_model = scb.ImpulsiveBurn(
            dv_magnitude=scb.ArrayWUnits(np.array([0.05]), km / sec),
            dv_unit_vector=scb.ArrayWUnits(np.array([[0.0, 1.0, 0.0]]), None),
            t_burn=scb.ArrayWUnits(float(leo_epochs[-1].et), sec),
        )

        pos_only_state = scb.StateArray(
            epoch=scb.EpochArray(np.array([float(leo_epochs[-1].et)]), sys="TDB"),
            origin=leo_origin,
            state=scb.StateDefinition().position(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km, J2000)),
        )
        fb_epochs = scb.EpochArray(
            np.array([float(leo_epochs[-1].et), float(leo_epochs[-1].et) + 60.0]), sys="TDB"
        )
        fb_prop = scb.Propagator(
            primary_body=leo_sc, state_vector=pos_only_state, tspan=fb_epochs, force_models=leo_force_model
        )

        MS = scb.MissionSequence("MISSING_VEL_SEQUENCE")
        MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        MS.addBurn("dv1", dv1_model, leo_propagator)
        MS.addFiniteBurn("fb1", None, pos_only_state, fb_prop, None, fb_epochs)

        mission = scb.ScenarioSetup(MS)
        with pytest.raises(RuntimeError, match="no 'velocity' component"):
            mission.propagate(verbose=False)

    def test_swapped_leg_model_outside_union_raises(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """A leg's model swapped in for one with a component outside the scenario's state-def union raises KeyError."""
        MS = scb.MissionSequence("KEYERROR_SEQUENCE")
        MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        mission = scb.ScenarioSetup(MS)

        extra_state = scb.StateArray(
            epoch=leo_epochs[0], origin=leo_origin,
            state=scb.StateDefinition()
            .position(leo_sc, scb.ArrayWFrame(np.array([6778.0, 0.0, 0.0]), km, J2000))
            .velocity(leo_sc, scb.ArrayWFrame(np.array([0.0, 7.6, 0.0]), km / sec, J2000))
            .param("eta_srp", leo_sc, scb.ArrayWFrame(scb.ArrayWUnits(np.array([1.0]), None), None), dynamics="static"),
        )
        MS.models[0] = extra_state

        with pytest.raises(KeyError):
            mission.propagate(verbose=False)

    def test_velocity_block_not_3d_after_burn(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """A non-3D global 'velocity' block for a leg following a burn raises RuntimeError."""
        dv1_model = scb.ImpulsiveBurn(
            dv_magnitude=scb.ArrayWUnits(np.array([0.05]), km / sec),
            dv_unit_vector=scb.ArrayWUnits(np.array([[0.0, 1.0, 0.0]]), None),
            t_burn=scb.ArrayWUnits(float(leo_epochs[-1].et), sec),
        )

        # A second, distinct spacecraft owns fb1's position/velocity, so it is
        # not deduplicated against leg1's own position/velocity in the
        # scenario-global union.
        fb_area = scb.ArrayWUnits(1e-06, km**2)
        fb_cr = scb.ArrayWUnits(1.5, None)
        fb_sc = scb.Spacecraft("FbOrbiter", -1002, scb.ArrayWUnits(2000.0, kg), fb_area, fb_cr)

        fb_state = scb.StateArray(
            epoch=scb.EpochArray(np.array([float(leo_epochs[-1].et)]), sys="TDB"),
            origin=leo_origin,
            state=scb.StateDefinition()
            .position(fb_sc, scb.ArrayWFrame(np.full(3, np.nan), km, J2000))
            .velocity(fb_sc, scb.ArrayWFrame(np.full(3, np.nan), km / sec, J2000)),
        )
        fb_epochs = scb.EpochArray(
            np.array([float(leo_epochs[-1].et), float(leo_epochs[-1].et) + 60.0]), sys="TDB"
        )

        MS = scb.MissionSequence("WRONG_VEL_SIZE_SEQUENCE")
        MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        MS.addBurn("dv1", dv1_model, leo_propagator)
        MS.addFiniteBurn("fb1", None, fb_state, leo_propagator, None, fb_epochs)

        mission = scb.ScenarioSetup(MS)

        vel_key = ("velocity", 3, fb_sc.spice_id, "J2000", 0)
        gs, ge = mission._scenario_index_map[vel_key]
        mission._scenario_index_map[vel_key] = (gs, gs + 2)

        with pytest.raises(RuntimeError, match="not 3D"):
            mission.propagate(verbose=False)

    def test_impulsive_burn_as_first_segment(self, leo_sc, leo_epochs, leo_init_state, leo_propagator):
        """An Impulsive Burn as the first segment raises RuntimeError."""
        dv1_model = scb.ImpulsiveBurn(
            dv_magnitude=scb.ArrayWUnits(np.array([0.05]), km / sec),
            dv_unit_vector=scb.ArrayWUnits(np.array([[0.0, 1.0, 0.0]]), None),
            t_burn=scb.ArrayWUnits(float(leo_epochs[-1].et), sec),
        )

        MS = scb.MissionSequence("BURN_FIRST_SEQUENCE")
        MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        MS.addBurn("dv1", dv1_model, leo_propagator)

        mission = scb.ScenarioSetup(MS)

        for lst in (
            MS.types, MS.names, MS.periods, MS.models, MS.states_n, MS.props,
            MS.origins, MS.dts, MS.num_steps, MS.last_idx, MS.epochs_vec, MS.deferred_grids,
        ):
            lst.pop(0)
        mission._len_sequence = len(MS.names)

        with pytest.raises(RuntimeError, match="before any propagated leg"):
            mission.propagate(verbose=False)

    def test_burn_base_frame_mismatch_raises(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """A burn's base_frame differing from the velocity frame raises TypeError."""
        other_frame = scb.Frame("ECLIPJ2000")
        dv1_model = scb.ImpulsiveBurn(
            dv_magnitude=scb.ArrayWUnits(np.array([0.05]), km / sec),
            dv_unit_vector=scb.ArrayWUnits(np.array([[0.0, 1.0, 0.0]]), None),
            t_burn=scb.ArrayWUnits(float(leo_epochs[-1].et), sec),
            base_frame=other_frame,
        )

        MS = _dv_leg_setup(leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator, dv1_model)
        mission = scb.ScenarioSetup(MS)
        with pytest.raises(TypeError, match="base frame"):
            mission.propagate(verbose=False)

    def test_burn_delta_v_units_mismatch_raises(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """A burn's delta-v units differing from the velocity's units raises TypeError."""
        km2, hr = scb.Units.get_units(["km", "hr"])
        dv1_model = scb.ImpulsiveBurn(
            dv_magnitude=scb.ArrayWUnits(np.array([100.0]), km2 / hr),
            dv_unit_vector=scb.ArrayWUnits(np.array([[0.0, 1.0, 0.0]]), None),
            t_burn=scb.ArrayWUnits(float(leo_epochs[-1].et), sec),
        )

        MS = _dv_leg_setup(leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator, dv1_model)
        mission = scb.ScenarioSetup(MS)
        with pytest.raises(TypeError, match="units"):
            mission.propagate(verbose=False)


def _earth_then_sun_mission(leo_sc, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
    """A propagated LEO mission whose second leg is propagated about the Sun."""
    sun = scb.CelestialBody.from_constants("SUN")
    leg2_state = scb.StateArray(
        epoch=scb.EpochArray(np.full(1, np.nan), sys="TDB"),
        origin=sun,
        state=scb.StateDefinition()
        .position(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km, J2000))
        .velocity(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km / sec, J2000)),
    )
    t0_leg2 = float(leo_epochs[-1].et)
    leg2_epochs = scb.EpochArray(np.arange(t0_leg2, t0_leg2 + 300, 60), sys="TDB")
    leg2_prop = scb.Propagator(
        primary_body=leo_sc, state_vector=leg2_state, tspan=leg2_epochs, force_models=leo_force_model
    )
    MS = scb.MissionSequence("ORIGIN_SWITCH_SEQUENCE")
    MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
    MS.addLeg("leg2", None, leg2_state, leg2_prop, None, leg2_epochs)
    mission = scb.ScenarioSetup(MS)
    mission.propagate(verbose=False)
    return mission


class TestPropagateOriginSwitch:

    def test_full_state_array_about_first_origin(self, leo_sc, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """
        The full propagated state array is about the first leg's origin
        throughout: the Sun-centred leg after the switch is re-expressed about
        the Earth, so the array is continuous at the switch (an SPK written
        from it no longer jumps by an astronomical unit there).
        """
        mission = _earth_then_sun_mission(leo_sc, leo_epochs, leo_force_model, leo_init_state, leo_propagator)
        full = mission.propagated_state_array
        assert full.origin.name == mission.mission_sequence.origins[0].name

        pos = np.asarray(full.values_array[("position", leo_sc.spice_id)][0], dtype=float)
        vel = np.asarray(full.values_array[("velocity", leo_sc.spice_id)][0], dtype=float)
        leg2_et = np.asarray(mission.segment_epochsTDB["leg2"], dtype=float)
        leg2_pos = np.asarray(mission.segment_positions["leg2"].quantity.values)
        leg2_vel = np.asarray(mission.segment_velocities["leg2"].quantity.values)
        n2 = leg2_et.size  # the node sample belongs to the later leg
        assert pos.shape[0] == len(leo_epochs) - 1 + n2

        # Leg 2 samples: their Sun-centred state plus the Sun about the Earth
        sun_about_earth = np.array([
            np.asarray(scb.SpiceManager.get_state("SUN", t, "J2000", "EARTH").values)
            for t in leg2_et
        ])
        np.testing.assert_allclose(pos[-n2:], leg2_pos + sun_about_earth[:, :3], rtol=0, atol=1e-6)
        np.testing.assert_allclose(vel[-n2:], leg2_vel + sun_about_earth[:, 3:], rtol=0, atol=1e-9)

        # Continuous: one 60 s step of a 7.7 km/s orbit, not 1.5e8 km
        assert np.max(np.linalg.norm(np.diff(pos, axis=0), axis=1)) < 1000.0

    def test_origin_switch_converts_state(self, leo_sc, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """propagate() converts state across consecutive legs whose Propagators use different origins."""
        sun = scb.CelestialBody.from_constants("SUN")
        earth = scb.CelestialBody.from_constants("EARTH")
        t0_leg2 = float(leo_epochs[-1].et)
        mission = _earth_then_sun_mission(leo_sc, leo_epochs, leo_force_model, leo_init_state, leo_propagator)

        # Independent cross-check: leg1's terminal (Earth-centered) state minus
        # the offset of Sun relative to Earth at the boundary epoch should equal
        # leg2's Sun-centered initial sample.
        leg1_pos_terminal = np.asarray(mission.segment_positions["leg1"].quantity.values)[-1]
        leg1_vel_terminal = np.asarray(mission.segment_velocities["leg1"].quantity.values)[-1]

        offset = scb.SpiceManager.get_state(sun, t0_leg2, "J2000", earth)
        offset_pos = np.asarray(offset.values[0:3])
        offset_vel = np.asarray(offset.values[3:6])

        expected_leg2_pos0 = leg1_pos_terminal - offset_pos
        expected_leg2_vel0 = leg1_vel_terminal - offset_vel

        leg2_pos0 = np.asarray(mission.segment_positions["leg2"].quantity.values)[0]
        leg2_vel0 = np.asarray(mission.segment_velocities["leg2"].quantity.values)[0]

        np.testing.assert_allclose(leg2_pos0, expected_leg2_pos0, rtol=1e-8)
        np.testing.assert_allclose(leg2_vel0, expected_leg2_vel0, rtol=1e-8)


class TestPropagateDeferredGrid:

    def test_leg_adopts_integrator_grid(self, leo_sc, leo_origin, leo_epochs):
        """A deferred (tuple-tspan) leg's integrator-chosen grid is adopted when run through propagate()."""
        t_start, t_end = leo_epochs[0], leo_epochs[-1]
        state_vector = scb.StateArray(
            t_start, leo_origin,
            state=scb.StateDefinition()
            .position(leo_sc, scb.ArrayWFrame(np.array([6778.0, 0.0, 0.0]), km, J2000))
            .velocity(leo_sc, scb.ArrayWFrame(np.array([0.0, 7.6, 0.0]), km / sec, J2000)),
        )
        prop = scb.Propagator(
            integrator="IAS15",
            primary_body=leo_sc,
            state_vector=state_vector,
            tspan=(t_start, t_end),
            force_models=scb.ForceModelTranslation(primary_body=leo_sc),
            propagate_STM=False,
            display_progress=False,
        )

        MS = scb.MissionSequence("DEFERRED_GRID_SEQUENCE")
        MS.addLeg("coast", prop=prop)
        assert MS.deferred_grids == [True]

        mission = scb.ScenarioSetup(MS)
        mission.propagate(verbose=True)

        assert mission.mission_sequence.deferred_grids[0] is True
        adopted_epochs = mission.segment_epochsTDB["coast"]
        assert adopted_epochs.size > 2
        np.testing.assert_allclose(adopted_epochs[0], float(t_start.et), atol=1e-6)
        np.testing.assert_allclose(adopted_epochs[-1], float(t_end.et), atol=1e-6)


class TestPropagateSTM:

    def test_burn_stm_none_no_stm(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state):
        """A burn's STM snapshot is None when the preceding leg used propagate_STM=False."""
        prop_no_stm = scb.Propagator(
            primary_body=leo_sc, state_vector=leo_init_state, tspan=leo_epochs,
            force_models=leo_force_model, propagate_STM=False,
        )
        dv1_model = scb.ImpulsiveBurn(
            dv_magnitude=scb.ArrayWUnits(np.array([0.05]), km / sec),
            dv_unit_vector=scb.ArrayWUnits(np.array([[0.0, 1.0, 0.0]]), None),
            t_burn=scb.ArrayWUnits(float(leo_epochs[-1].et), sec),
        )

        MS = scb.MissionSequence("NO_STM_SEQUENCE")
        MS.addLeg("leg1", None, leo_init_state, prop_no_stm, None, leo_epochs)
        MS.addBurn("dv1", dv1_model, prop_no_stm)

        mission = scb.ScenarioSetup(MS)
        mission.propagate(verbose=False)

        assert mission.segment_STMs["dv1"] is None

    def test_dv_man_leg_after_burn_stm_injection(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """_update_stm injects the dv_man MTM into the leg right after a burn."""
        dv1_model = scb.ImpulsiveBurn(
            dv_magnitude=scb.ArrayWUnits(np.array([0.05]), km / sec),
            dv_unit_vector=scb.ArrayWUnits(np.array([[0.0, 1.0, 0.0]]), None),
            t_burn=scb.ArrayWUnits(float(leo_epochs[-1].et), sec),
        )

        dv_man0 = scb.ArrayWFrame(np.array([0.05, 0.0, 0.0]), km / sec, J2000)
        leg2_state = scb.StateArray(
            epoch=scb.EpochArray(np.full(1, np.nan), sys="TDB"),
            origin=leo_origin,
            state=scb.StateDefinition()
            .position(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km, J2000))
            .velocity(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km / sec, J2000))
            .param("dv_man", leo_sc, dv_man0, dynamics="static"),
        )
        t0_leg2 = float(leo_epochs[-1].et)
        leg2_epochs = scb.EpochArray(np.arange(t0_leg2, t0_leg2 + 300, 60), sys="TDB")
        leg2_prop = scb.Propagator(
            primary_body=leo_sc, state_vector=leg2_state, tspan=leg2_epochs, force_models=leo_force_model
        )

        MS = scb.MissionSequence("DV_MAN_SEQUENCE")
        MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        MS.addBurn("dv1", dv1_model, leo_propagator)
        MS.addLeg("leg2", None, leg2_state, leg2_prop, None, leg2_epochs)

        mission = scb.ScenarioSetup(MS)  # map_STM_to_t0=False (default)
        mission.propagate(verbose=False)

        assert "dv_man" in [c[0] for c in mission.full_state_vector.state]
        # The velocity block's column under dv_man carries the injected identity
        # (up to min(vdim, ddim) = 3), i.e. d(velocity)/d(dv_man) = I at t0.
        first_stm = scb.Trajectory.stm_at(mission.segment_STMs["leg2"], 0)
        np.testing.assert_allclose(first_stm[3:6, 6:9], np.eye(3))

    def test_map_stm_to_t0_reorders_across_legs(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """map_STM_to_t0=True chains the accumulated STM across legs instead of resetting to identity."""
        leg2_state = scb.StateArray(
            epoch=scb.EpochArray(np.full(1, np.nan), sys="TDB"),
            origin=leo_origin,
            state=scb.StateDefinition()
            .position(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km, J2000))
            .velocity(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km / sec, J2000)),
        )
        t0_leg2 = float(leo_epochs[-1].et)
        leg2_epochs = scb.EpochArray(np.arange(t0_leg2, t0_leg2 + 300, 60), sys="TDB")
        leg2_prop = scb.Propagator(
            primary_body=leo_sc, state_vector=leg2_state, tspan=leg2_epochs, force_models=leo_force_model
        )

        MS_true = scb.MissionSequence("REORDER_TRUE_SEQUENCE")
        MS_true.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        MS_true.addLeg("leg2", None, leg2_state, leg2_prop, None, leg2_epochs)
        mission_true = scb.ScenarioSetup(MS_true, map_STM_to_t0=True)
        mission_true.propagate(verbose=False)
        stm_true = scb.Trajectory.stm_at(mission_true.segment_STMs["leg2"], -1)

        MS_false = scb.MissionSequence("REORDER_FALSE_SEQUENCE")
        MS_false.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        MS_false.addLeg("leg2", None, leg2_state, leg2_prop, None, leg2_epochs)
        mission_false = scb.ScenarioSetup(MS_false, map_STM_to_t0=False)
        mission_false.propagate(verbose=False)
        stm_false = scb.Trajectory.stm_at(mission_false.segment_STMs["leg2"], -1)

        # map_STM_to_t0=True chains Phi2 @ Phi1 (accumulated w.r.t. t0), while
        # False resets to identity at each node: the two must differ.
        assert not np.allclose(stm_true, stm_false)

    def test_map_stm_to_t0_reorders_with_dv_man(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """Reorders the STM across legs when a dv_man block is present after a burn."""
        dv1_model = scb.ImpulsiveBurn(
            dv_magnitude=scb.ArrayWUnits(np.array([0.05]), km / sec),
            dv_unit_vector=scb.ArrayWUnits(np.array([[0.0, 1.0, 0.0]]), None),
            t_burn=scb.ArrayWUnits(float(leo_epochs[-1].et), sec),
        )

        dv_man0 = scb.ArrayWFrame(np.array([0.05, 0.0, 0.0]), km / sec, J2000)
        leg2_state = scb.StateArray(
            epoch=scb.EpochArray(np.full(1, np.nan), sys="TDB"),
            origin=leo_origin,
            state=scb.StateDefinition()
            .position(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km, J2000))
            .velocity(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km / sec, J2000))
            .param("dv_man", leo_sc, dv_man0, dynamics="static"),
        )
        t0_leg2 = float(leo_epochs[-1].et)
        leg2_epochs = scb.EpochArray(np.arange(t0_leg2, t0_leg2 + 300, 60), sys="TDB")
        leg2_prop = scb.Propagator(
            primary_body=leo_sc, state_vector=leg2_state, tspan=leg2_epochs, force_models=leo_force_model
        )

        MS = scb.MissionSequence("DV_MAN_REORDER_SEQUENCE")
        MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        MS.addBurn("dv1", dv1_model, leo_propagator)
        MS.addLeg("leg2", None, leg2_state, leg2_prop, None, leg2_epochs)

        mission = scb.ScenarioSetup(MS, map_STM_to_t0=True)
        mission.propagate(verbose=False)  # previously raised a shape ValueError

        first_stm = scb.Trajectory.stm_at(mission.segment_STMs["leg2"], 0)

        # dv_man MTM injection still holds in the reorder path.
        np.testing.assert_allclose(first_stm[3:6, 6:9], np.eye(3))

        # Position/velocity block is chained from leg1's real terminal STM
        # (via Q), not reset to a fresh 6x6 identity.
        stm_leg1 = scb.Trajectory.stm_at(mission.segment_STMs["leg1"], -1)
        assert not np.allclose(first_stm[0:6, 0:6], np.eye(6))
        np.testing.assert_allclose(first_stm[0:6, 0:6], stm_leg1)


class TestReinitializeFromDeviationGlobal:

    def test_direct(self, propagated_mission):
        """_reinitialize_from_deviation_global updates or commits the global deviation, and resets caches."""
        mission = propagated_mission
        x_ref0_before = mission._x_ref0.copy()

        dx = np.zeros(mission._x_ref0.size)
        dx[0] = 1.0  # perturb position[0] by 1 km

        # commit=False: leaves _x_ref0 unchanged, updates _x_ic/_global_state_value
        mission._reinitialize_from_deviation_global(dx, commit=False, relative_to_ref=True)
        np.testing.assert_allclose(mission._x_ref0, x_ref0_before)
        np.testing.assert_allclose(mission._x_ic, x_ref0_before + dx)
        np.testing.assert_allclose(mission._global_state_value, x_ref0_before + dx)

        # Cache resets performed by _reinitialize_scenario_state_def / the tail
        # of _reinitialize_from_deviation_global.
        assert all(v is None for v in mission.segment_positions.values())
        assert all(v is None for v in mission.segment_velocities.values())
        assert all(v is None for v in mission.segment_STMs.values())
        assert mission.total_components == {}
        assert mission.STM == []
        assert mission.delta_v is None

        # commit=True: _x_ref0 accumulates.
        dx2 = np.zeros(mission._x_ref0.size)
        dx2[1] = 2.0
        prior_ic = mission._x_ic.copy()
        mission._reinitialize_from_deviation_global(dx2, commit=True, relative_to_ref=False)
        np.testing.assert_allclose(mission._x_ic, prior_ic + dx2)
        np.testing.assert_allclose(mission._x_ref0, mission._x_ic)

        # size-mismatch ValueError
        with pytest.raises(ValueError):
            mission._reinitialize_from_deviation_global(np.zeros(mission._x_ref0.size + 1))

    def test_lazy_init(self, leo_sc, leo_init_state, leo_epochs, leo_propagator):
        """_reinitialize_from_deviation_global rebuilds _x_ref0/_global_state_value when unset."""
        MS = scb.MissionSequence("LAZY_INIT_SEQUENCE")
        MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        mission = scb.ScenarioSetup(MS)

        expected_size = mission._global_state_value.size
        del mission._x_ref0
        mission._global_state_value = None
        dx = np.zeros(expected_size)
        mission._reinitialize_from_deviation_global(dx, commit=True)

        assert hasattr(mission, "_x_ref0")
        assert mission._x_ref0 is not None
        assert mission._global_state_value.size == expected_size


class TestReinitializeScenarioStateDef:

    def test_dv_man_block_rebuilds_burn_model(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """Perturbing the global dv_man block rebuilds the burn model with the updated delta-v."""
        dv1_model = scb.ImpulsiveBurn(
            dv_magnitude=scb.ArrayWUnits(np.array([0.05]), km / sec),
            dv_unit_vector=scb.ArrayWUnits(np.array([[0.0, 1.0, 0.0]]), None),
            t_burn=scb.ArrayWUnits(float(leo_epochs[-1].et), sec),
        )
        dv_man0 = scb.ArrayWFrame(np.array([0.05, 0.0, 0.0]), km / sec, J2000)
        leg2_state = scb.StateArray(
            epoch=scb.EpochArray(np.full(1, np.nan), sys="TDB"),
            origin=leo_origin,
            state=scb.StateDefinition()
            .position(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km, J2000))
            .velocity(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km / sec, J2000))
            .param("dv_man", leo_sc, dv_man0, dynamics="static"),
        )
        t0_leg2 = float(leo_epochs[-1].et)
        leg2_epochs = scb.EpochArray(np.arange(t0_leg2, t0_leg2 + 300, 60), sys="TDB")
        leg2_prop = scb.Propagator(
            primary_body=leo_sc, state_vector=leg2_state, tspan=leg2_epochs, force_models=leo_force_model
        )

        MS = scb.MissionSequence("DV_MAN_REINIT_SEQUENCE")
        MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        MS.addBurn("dv1", dv1_model, leo_propagator)
        MS.addLeg("leg2", None, leg2_state, leg2_prop, None, leg2_epochs)
        mission = scb.ScenarioSetup(MS)
        mission.propagate(verbose=False)

        dv_man_key = next(k for k in mission._scenario_index_map if k[0].startswith("dv_man"))
        gs, ge = mission._scenario_index_map[dv_man_key]

        dx = np.zeros(mission._x_ref0.size)
        dx[gs:ge] = np.array([0.01, 0.02, 0.03])
        mission._reinitialize_from_deviation_global(dx, commit=True)

        # The burn model at that sequence index was rebuilt from the updated
        # global dv_man block.
        burn_idx = mission.mission_sequence.types.index("Impulsive Burn")
        rebuilt_burn = mission.mission_sequence.models[burn_idx]
        assert isinstance(rebuilt_burn, scb.ImpulsiveBurn)
        np.testing.assert_allclose(
            np.asarray(rebuilt_burn.delta_v.values),
            dv_man0.quantity.values + np.array([0.01, 0.02, 0.03]),
        )


class TestDeviationHistoryToGlobalDx:

    def test_deviation_history_to_global_dx_direct(self, leo_sc, leo_origin, leo_epochs, leo_force_model, leo_init_state, leo_propagator):
        """_deviation_history_to_global_dx covers the happy path, as_column, length/size-mismatch errors, strict=False truncation, and first-write-wins."""
        leg2_state = scb.StateArray(
            epoch=scb.EpochArray(np.full(1, np.nan), sys="TDB"),
            origin=leo_origin,
            state=scb.StateDefinition()
            .position(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km, J2000))
            .velocity(leo_sc, scb.ArrayWFrame(np.full(3, np.nan), km / sec, J2000)),
        )
        t0_leg2 = float(leo_epochs[-1].et)
        leg2_epochs = scb.EpochArray(np.arange(t0_leg2, t0_leg2 + 300, 60), sys="TDB")
        leg2_prop = scb.Propagator(
            primary_body=leo_sc, state_vector=leg2_state, tspan=leg2_epochs, force_models=leo_force_model
        )
        MS = scb.MissionSequence("DEVIATION_HISTORY_SEQUENCE")
        MS.addLeg("leg1", None, leo_init_state, leo_propagator, None, leo_epochs)
        MS.addLeg("leg2", None, leg2_state, leg2_prop, None, leg2_epochs)
        mission = scb.ScenarioSetup(MS)
        mission.propagate(verbose=False)

        local_dim = sum(int(t[1]) for t in mission.mission_sequence.models[0].state)

        # (a) happy path, 2 active segments -> 2-entry deviation_history. leg2's
        # entry (all 999s) targets the SAME global 'position'/'velocity' slots as
        # leg1's, so first-write-wins must keep leg1's values there.
        dx_leg1 = np.arange(local_dim, dtype=float)
        dx_leg2 = np.full(local_dim, 999.0)
        dxg = mission._deviation_history_to_global_dx([dx_leg1, dx_leg2])
        assert dxg.shape == (mission._global_state_value.size, 1)
        np.testing.assert_allclose(dxg.reshape(-1), dx_leg1)
        assert not np.any(dxg == 999.0)

        # (e) as_column=False -> flat (N,) vector
        dxg_flat = mission._deviation_history_to_global_dx([dx_leg1, dx_leg2], as_column=False)
        assert dxg_flat.shape == (mission._global_state_value.size,)

        # (b) length mismatch -> ValueError
        with pytest.raises(ValueError):
            mission._deviation_history_to_global_dx([dx_leg1])

        # (c) strict=True size mismatch -> ValueError
        with pytest.raises(ValueError):
            mission._deviation_history_to_global_dx([dx_leg1[:-1], dx_leg2], strict=True)

        # (d) strict=False truncate/pad: a SHORTER vector is safely truncated
        # (partial write, only up to what's available) instead of raising.
        short_vec = dx_leg1[:4]
        dxg_short = mission._deviation_history_to_global_dx([short_vec, dx_leg2], strict=False)
        assert dxg_short.shape == (mission._global_state_value.size, 1)
        np.testing.assert_allclose(dxg_short.reshape(-1)[:4], short_vec)
        np.testing.assert_allclose(dxg_short.reshape(-1)[4:6], 0.0)

        # lazy _scenario_index_map rebuild: usable even before propagate() /
        # __init__'s own map has been (re)established.
        del mission._scenario_index_map
        dxg2 = mission._deviation_history_to_global_dx([dx_leg1, dx_leg2])
        assert dxg2.shape == (mission._global_state_value.size, 1)


def _two_burn_sequence(sc, origin, burn_a_extra, burn_b_extra):
    """
    Coast -> burn A -> coast -> burn B -> coast, with extra state components on
    each burn leg. Built from a function so each test gets a fresh sequence.
    """
    N = scb.Units.get_units("N")
    t0 = scb.SpiceManager.jd2et(2461809.72995654)
    tA0, tA1, tB0, tB1, tf = t0 + 3600, t0 + 7200, t0 + 10800, t0 + 14400, t0 + 18000

    def leg_state(extra=(), first=False):
        pos = np.array([-1.1123095885148e08, 8.9094345479316e07, 3.8656500948069e07]) if first else np.full(3, np.nan)
        vel = np.array([-20.6936999825159, -16.7800270812616, -6.6437327193572]) if first else np.full(3, np.nan)
        components = [
            ("position", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(pos, km, J2000)),
            ("velocity", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(vel, km / sec, J2000)),
        ] + list(extra(sc) if callable(extra) else extra)
        return scb.StateArray(
            epoch=scb.EpochArray(t0 if first else np.full(1, np.nan), sys="TDB"),
            origin=origin,
            state=scb.StateDefinition.from_components(components),
        )

    def maneuver(start, end):
        return scb.Maneuver(
            thrust=scb.ArrayWUnits(1.0, N), mass_flow=scb.ArrayWUnits(6.5e-5, kg / sec),
            start_time=scb.EpochArray(start, "TDB"), end_time=scb.EpochArray(end, "TDB"),
            ux=scb.ArrayWUnits(0.0, None), uy=scb.ArrayWUnits(1.0, None), uz=scb.ArrayWUnits(0.0, None),
        )

    def prop(state, start, end, force_model):
        return scb.Propagator(
            primary_body=sc, state_vector=state,
            tspan=scb.EpochArray(np.linspace(start, end, 20), sys="TDB"),
            force_models=force_model, display_progress=False,
        )

    coast = scb.ForceModelTranslation(primary_body=sc)
    burn_a = scb.ForceModelTranslation(primary_body=sc, finite_burn=True, maneuver=maneuver(tA0, tA1))
    burn_b = scb.ForceModelTranslation(primary_body=sc, finite_burn=True, maneuver=maneuver(tB0, tB1))

    MS = scb.MissionSequence("ORDERING")
    MS.addLeg("coast0", prop=prop(leg_state(first=True), t0, tA0, coast))
    MS.addFiniteBurn("burnA", prop=prop(leg_state(burn_a_extra), tA0, tA1, burn_a))
    MS.addLeg("coast1", prop=prop(leg_state(), tA1, tB0, coast))
    MS.addFiniteBurn("burnB", prop=prop(leg_state(burn_b_extra), tB0, tB1, burn_b))
    MS.addLeg("coast2", prop=prop(leg_state(), tB1, tf, coast))
    return MS


def _static(name, est_type):
    return lambda sc: [(name, 1, est_type, "static", sc, scb.ArrayWFrame(scb.ArrayWUnits(1, None), None))]


def _u_vec_and_static(name, est_type):
    return lambda sc: [
        ("u_vec1", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(scb.ArrayWUnits(np.array([0.0, 1.0, 0.0]), None), J2000)),
    ] + _static(name, est_type)(sc)


def _rank(component):
    _name, _size, est_type, dyn_type, _body, _awf = component
    return (dyn_type == "static") + (est_type == "considered")


def _u_vec(name):
    return lambda sc: [
        (name, 3, "estimated", "dynamic", sc, scb.ArrayWFrame(scb.ArrayWUnits(np.array([0.0, 1.0, 0.0]), None), J2000)),
    ]


class TestScenarioStateOrder:

    @pytest.mark.parametrize(
        "burn_a_extra, burn_b_extra, expected_order",
        [
            (_static("k_thrust1", "estimated"), _u_vec_and_static("k_thrust2", "estimated"),
             ["position", "velocity", "u_vec1", "k_thrust1", "k_thrust2"]),
            (_static("k_thrust1", "considered"), _u_vec_and_static("k_thrust2", "estimated"),
             ["position", "velocity", "u_vec1", "k_thrust2", "k_thrust1"]),
        ],
        ids=["Static Before Later Dynamic", "Considered Before Later Estimated"],
    )
    def test_scenario_state_order_across_legs(self, sc, origin, burn_a_extra, burn_b_extra, expected_order):
        """
        Verifies that a mission whose legs are each valid, but whose union across
        legs would break StateDefinition's ordering rules (a static component of an
        earlier leg before a dynamic one of a later leg, or a considered one before
        a later estimated one), builds and propagates: the scenario state definition
        and the propagated state array are both put in rank order (dynamic/estimated,
        then dynamic/considered or static/estimated, then static/considered), keeping
        first-appearance order within each rank.
        """
        MS = _two_burn_sequence(sc, origin, burn_a_extra, burn_b_extra)
        mission = MS.propagate(verbose=False)

        scenario_def = list(mission._scenario_full_state_def)
        assert [c[0] for c in scenario_def] == expected_order
        assert [_rank(c) for c in scenario_def] == sorted(_rank(c) for c in scenario_def)

        # the propagated state array follows the same order, u_vec included: the
        # burn is pointed along it, so it is propagated like any other state
        output = list(mission.propagated_state_array.state)
        assert [c[0] for c in output] == expected_order


    def test_scenario_state_order_unchanged_when_valid(self, sc, origin):
        """
        Verifies that a union already in a valid order is returned in
        first-appearance order, i.e. the ordering step changes nothing for it.
        """
        MS = _two_burn_sequence(sc, origin, _u_vec_and_static("k_thrust1", "estimated"), _static("k_thrust1", "estimated"))
        mission = MS.propagate(verbose=False)

        assert [c[0] for c in mission._scenario_full_state_def] == ["position", "velocity", "u_vec1", "k_thrust1"]


class TestBurnUVecStates:

    def test_duplicate_u_vec_name_refused(self, sc, origin):
        """
        Verifies that two burn legs with the same u_vec name are refused: they
        would share one scenario slot, so the second burn would fly the first
        one's direction.
        """
        MS = _two_burn_sequence(sc, origin, _u_vec("u_vec1"), _u_vec("u_vec1"))

        with pytest.raises(scb.ScenarioSetup.DuplicateUVecNameError, match="'burnA' and 'burnB'.*'u_vec1'"):
            scb.ScenarioSetup(MS)
        assert issubclass(scb.ScenarioSetup.DuplicateUVecNameError, ValueError)


    def test_distinct_u_vec_names_accepted(self, sc, origin):
        """Verifies that each burn leg may carry its own u_vec state."""
        MS = _two_burn_sequence(sc, origin, _u_vec("u_vec1"), _u_vec("u_vec2"))

        scenario = scb.ScenarioSetup(MS)
        assert [c[0] for c in scenario.full_state_vector.state].count("u_vec1") == 1
        assert [c[0] for c in scenario.full_state_vector.state].count("u_vec2") == 1


class TestUpdateSTM:

    def test_update_stm(self):
        """DESC"""
        pass

# NOTE: the rest of this class' methods are tested in integration tests


def _gm_two_leg_mission(sc, origin, epochs, length, frame=J2000, leg2_base_frame=J2000):
    """Two LEO legs, the second carrying on from the first, with the Earth's
    gm in the state, every length in ``length`` and the orbit given in
    ``frame``; the legs integrate in J2000 unless told otherwise."""
    a = 6778.0
    v = float(np.sqrt(origin.grav_param.values / a))
    to_length = float(scb.ArrayWUnits(1.0, km).convert_to(length).values)
    gm = scb.ArrayWUnits(398600.4418, km**3 / sec**2).convert_to(length**3 / sec**2)

    def state(epoch, position, velocity):
        return scb.StateArray(
            epoch, origin,
            state=scb.StateDefinition()
            .position(sc, scb.ArrayWFrame(position, length, frame))
            .velocity(sc, scb.ArrayWFrame(velocity, length / sec, frame))
            .param("gm", origin, scb.ArrayWFrame(gm, None), dynamics="static"),
        )

    # The same orbit, whatever frame it is given in
    rv = scb.SpiceManager.transform_states(
        epochs[0], np.array([a, 0.0, 0.0, 0.0, v, 0.0]), origin, J2000, origin, frame,
    )
    state1 = state(epochs[0], rv[:3] * to_length, rv[3:] * to_length)
    state2 = state(scb.EpochArray(np.full(1, np.nan), sys="TDB"),
                   np.full(3, np.nan), np.full(3, np.nan))
    t0_leg2 = float(epochs[-1].et)
    epochs2 = scb.EpochArray(np.arange(t0_leg2, t0_leg2 + 300, 60), sys="TDB")
    force_model = scb.ForceModelTranslation(primary_body=sc)

    MS = scb.MissionSequence("MODEL_UNITS_SEQUENCE")
    MS.addLeg("leg1", None, state1, scb.Propagator(
        primary_body=sc, state_vector=state1, tspan=epochs, force_models=force_model,
    ), None, epochs)
    MS.addLeg("leg2", None, state2, scb.Propagator(
        primary_body=sc, state_vector=state2, tspan=epochs2, force_models=force_model,
        base_frame=leg2_base_frame,
    ), None, epochs2)
    return scb.ScenarioSetup(MS)


def _segment_states(mission):
    """The states of the mission's legs, nodes left out."""
    states = [m for m in mission.mission_sequence.models if isinstance(m, scb.StateArray)]
    assert len(states) == 2
    return states


class TestModelUnits:
    """The sequence is held in the units its legs integrate in, whatever
    units the segments were given in."""

    def test_segments_are_held_in_model_units(self, leo_sc, leo_origin, leo_epochs):
        """Positions in m and gm in m^3/s^2 are held in km and km^3/s^2, in
        the segment states and in the scenario state."""
        mission = _gm_two_leg_mission(leo_sc, leo_origin, leo_epochs, scb.Units.get_units("m"))

        for model in _segment_states(mission):
            units = {entry[0]: entry[5].quantity.units for entry in model.state}
            assert units["position"] == km
            assert units["velocity"] == km / sec
            assert units["gm"] == km**3 / sec**2
        gs, ge = next(span for key, span in mission._scenario_index_map.items() if key[0] == "gm")
        assert mission._global_state_value[gs] == pytest.approx(398600.4418, rel=1e-14)

    def test_orbit_does_not_depend_on_the_units_given(self, leo_sc, leo_origin, leo_epochs):
        """Given in m, the two legs fly the orbit they fly in km: the second
        leg starts from the first's end and reads the same gm."""
        in_m = _gm_two_leg_mission(leo_sc, leo_origin, leo_epochs, scb.Units.get_units("m"))
        in_km = _gm_two_leg_mission(leo_sc, leo_origin, leo_epochs, km)
        in_m.propagate(verbose=False)
        in_km.propagate(verbose=False)

        for leg in ("leg1", "leg2"):
            np.testing.assert_allclose(
                np.asarray(in_m.segment_positions[leg].quantity.values),
                np.asarray(in_km.segment_positions[leg].quantity.values),
                rtol=1e-12,
            )

    def test_deviation_is_applied_in_model_units(self, leo_sc, leo_origin, leo_epochs):
        """A filter's correction, in km^3/s^2, moves a gm given in m^3/s^2 by
        that much."""
        mission = _gm_two_leg_mission(leo_sc, leo_origin, leo_epochs, scb.Units.get_units("m"))
        mission.propagate(verbose=False)
        gs, ge = next(span for key, span in mission._scenario_index_map.items() if key[0] == "gm")

        dx = np.zeros(mission._x_ref0.size)
        dx[gs] = 1.0
        mission._reinitialize_from_deviation_global(dx, commit=True)

        for model in _segment_states(mission):
            gm = next(entry[5].quantity for entry in model.state if entry[0] == "gm")
            assert gm.units == km**3 / sec**2
            assert float(np.ravel(gm.values)[0]) == pytest.approx(398601.4418, rel=1e-14)


class TestBaseFrame:
    """The sequence is held in the frame its legs integrate in, whatever
    frame the segments were given in."""

    PCK = str(Path(__file__).resolve().parents[3] / "data/kernels/locked/pck/pck00010.tpc")

    @pytest.fixture(autouse=True)
    def iau_frames(self):
        # Unloaded after, so the session's kernels are left as they were
        import spiceypy as spice
        spice.furnsh(self.PCK)
        yield
        spice.unload(self.PCK)

    @pytest.mark.parametrize("frame", ["ECLIPJ2000", "IAU_EARTH"])
    def test_segments_are_held_in_base_frame(self, leo_sc, leo_origin, leo_epochs, frame):
        """An orbit given in another frame is held in J2000, the base frame,
        in the segment states and in the scenario state."""
        mission = _gm_two_leg_mission(leo_sc, leo_origin, leo_epochs, km, scb.Frame(frame))

        for model in _segment_states(mission):
            frames = {entry[0]: entry[5].frame.name for entry in model.state[:2]}
            assert frames == {"position": "J2000", "velocity": "J2000"}
        leg1 = _segment_states(mission)[0]
        np.testing.assert_allclose(np.ravel(leg1.state[0][5].quantity.values), [6778.0, 0.0, 0.0], atol=1e-9)
        gs, ge = next(span for key, span in mission._scenario_index_map.items() if key[0] == "position")
        np.testing.assert_allclose(mission._global_state_value[gs:ge], [6778.0, 0.0, 0.0], atol=1e-9)

    @pytest.mark.parametrize("frame", ["ECLIPJ2000", "IAU_EARTH"])
    def test_orbit_does_not_depend_on_the_frame_given(self, leo_sc, leo_origin, leo_epochs, frame):
        """Given in another frame, the two legs fly the orbit they fly in
        J2000: the second leg starts from the first's end."""
        other = _gm_two_leg_mission(leo_sc, leo_origin, leo_epochs, km, scb.Frame(frame))
        in_j2000 = _gm_two_leg_mission(leo_sc, leo_origin, leo_epochs, km)
        other.propagate(verbose=False)
        in_j2000.propagate(verbose=False)

        for leg in ("leg1", "leg2"):
            np.testing.assert_allclose(
                np.asarray(other.segment_positions[leg].quantity.values),
                np.asarray(in_j2000.segment_positions[leg].quantity.values),
                rtol=1e-10, atol=1e-9,
            )

    def test_mixed_base_frames_raise(self, leo_sc, leo_origin, leo_epochs):
        """Legs integrating in different base frames are refused."""
        with pytest.raises(scb.ScenarioSetup.MixedBaseFramesError, match="leg2: ECLIPJ2000"):
            _gm_two_leg_mission(
                leo_sc, leo_origin, leo_epochs, km, leg2_base_frame=scb.Frame("ECLIPJ2000"),
            )
