# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ============================================#
#  Unit Tests for the MissionSequence class  #
# ============================================#
import scarabaeus as scb
import numpy as np
import pytest

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, kg, sec, hr, day, rad, N, unitless = scb.Units.get_units(
    ["km", "kg", "sec", "hr", "day", "rad", "N", "unitless"])
J2000 = scb.Frame("J2000")

SEGMENT = 600.0
BATCH = 1800.0
LEG = 3 * 3600.0


def pfogm_settings(batch_length, n_batches, beta):
    """PFOGM settings of ``n_batches`` batches of ``batch_length`` seconds,
    decaying at ``beta`` 1/s on every axis."""
    return dict(pfogm_batch_length=scb.ArrayWUnits(batch_length, sec), pfogm_n_batches=n_batches,
                pfogm_beta=scb.ArrayWUnits(np.full(3, beta), sec**-1))
PFOGM = 1e-8 * np.array([1.0, -2.0, 3.0, -1.0, 2.0, 1.0, 3.0, 1.0, -2.0])

# --------------------#
# region    Fixtures #
# --------------------#


@pytest.fixture
def origin():
    """Origin body to define state."""
    return scb.CelestialBody.from_constants("Earth")


@pytest.fixture
def sc():
    """Define spacecraft"""
    return scb.Spacecraft(
        "ORCCA",
        -1234,
        tot_mass=scb.ArrayWUnits(1500.0, kg),
        area=scb.ArrayWUnits(1e-06, km**2),
        ref_coeff=1.5,
    )


@pytest.fixture
def build(origin, sc):
    """
    Build a coast / burn / coast / ... sequence of contiguous 600 s segments.

    ``burns`` holds, per burn, the extra state components as
    ``(name, "estimated" | "considered")``; a coast goes before every burn and
    after the last one. A batched empirical acceleration gets one batch of
    three components, anything else a single one.
    """

    def component(name, kind):
        if name.startswith("k_thrust"):
            return (name, 1, kind, "static", sc, scb.ArrayWFrame(scb.ArrayWUnits(1.0, unitless), None))
        if name.startswith(("a_pfogm", "a_ppoly")):
            return (name, 3, kind, "static", sc, scb.ArrayWFrame(np.zeros(3), km / sec**2, J2000))
        return (name, 1, kind, "static", sc, scb.ArrayWFrame(0.0, rad, J2000))

    def pos_vel(first):
        position = np.array([7000.0, 0.0, 0.0]) if first else np.full(3, np.nan)
        velocity = np.array([0.0, 7.5, 0.0]) if first else np.full(3, np.nan)
        return [
            ("position", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(position, km, J2000)),
            ("velocity", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(velocity, km / sec, J2000)),
        ]

    t0 = float(scb.EpochArray("2021 January 1, 00:00:00", sys="TDB").et)

    def state(components, first):
        epoch = scb.EpochArray(t0, sys="TDB") if first else scb.EpochArray(np.full(1, np.nan), sys="TDB", rep="NUM")
        return scb.StateArray(epoch, origin, state=scb.StateDefinition.from_components(components))

    def _build(burns):
        MS = scb.MissionSequence("Seq")
        t = t0
        for k in range(len(burns) + 1):
            epochs = scb.EpochArray.interval(t, t + SEGMENT, n_epochs=11, sys="TDB")
            coast = state(pos_vel(k == 0), k == 0)
            prop = scb.Propagator(primary_body=sc, state_vector=coast, tspan=epochs,
                                  force_models=scb.ForceModelTranslation(primary_body=sc))
            MS.addLeg(f"Coast {k}", state_vector=coast, prop=prop, epochs=epochs)
            t += SEGMENT
            if k == len(burns):
                break

            epochs = scb.EpochArray.interval(t, t + SEGMENT, n_epochs=11, sys="TDB")
            maneuver = scb.Maneuver(scb.ArrayWUnits(0.5, N), scb.ArrayWUnits(3e-4, kg / sec), epochs[0], epochs[-1],
                                    scb.ArrayWUnits(1, None), scb.ArrayWUnits(0, None), scb.ArrayWUnits(0, None))
            burn = state(pos_vel(False) + [component(name, kind) for name, kind in burns[k]], False)
            prop = scb.Propagator(primary_body=sc, state_vector=burn, tspan=epochs,
                                  force_models=scb.ForceModelTranslation(primary_body=sc, finite_burn=True,
                                                                         maneuver=maneuver))
            MS.addFiniteBurn(f"Burn {k}", state_vector=burn, prop=prop, epochs=epochs)
            t += SEGMENT
        return MS

    return _build


@pytest.fixture
def two_legs(origin, sc):
    """
    Build a sequence of two legs from ``period`` + ``dt`` pairs, the way
    case 7a does: the first leg starts at 2021-01-01 TDB, the second one
    continues from its end through an automatic boundary node.
    """
    t0 = float(scb.EpochArray("2021 January 1, 00:00:00", sys="TDB").et)

    def components(first):
        position = np.array([7000.0, 0.0, 0.0]) if first else np.full(3, np.nan)
        velocity = np.array([0.0, 7.5, 0.0]) if first else np.full(3, np.nan)
        return [
            ("position", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(position, km, J2000)),
            ("velocity", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(velocity, km / sec, J2000)),
        ]

    def _build(periods, dt):
        MS = scb.MissionSequence("Seq")
        for k, period in enumerate(periods):
            epoch = scb.EpochArray(t0, sys="TDB") if k == 0 else scb.EpochArray(np.full(1, np.nan), sys="TDB", rep="NUM")
            state = scb.StateArray(epoch, origin, state=scb.StateDefinition.from_components(components(k == 0)))
            prop = scb.Propagator(primary_body=sc, state_vector=state,
                                  tspan=scb.EpochArray.interval(t0, t0 + SEGMENT, n_epochs=11, sys="TDB"),
                                  force_models=scb.ForceModelTranslation(primary_body=sc))
            MS.addLeg(f"Leg {k}", period=period, state_vector=state, prop=prop, dt=dt)
        return MS

    return _build


@pytest.fixture
def pfogm_legs(origin, sc):
    """
    Build three legs of one PFOGM batch each, with ``a_pfogm`` declared on
    the legs whose ``layout`` character is ``"1"`` (``a_pfogm2`` on a ``"2"``,
    and so on); ``middle`` adds components to the second leg.
    """
    t0 = float(scb.EpochArray("2021 January 1, 00:00:00", sys="TDB").et)

    def _build(layout, values, middle=(), propagate_STM=True):
        MS = scb.MissionSequence("Seq")
        for k, declared in enumerate(layout):
            start = t0 + k * BATCH
            if k == 0:
                definition = (scb.StateDefinition()
                              .position(sc, scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000))
                              .velocity(sc, scb.ArrayWFrame(np.array([0.0, 7.5, 0.1]), km / sec, J2000)))
            else:
                definition = scb.StateDefinition.empty_pv(sc, frame=J2000)
            if declared != "0":
                definition = definition.param("a_pfogm" if declared == "1" else f"a_pfogm{declared}", sc,
                                              scb.ArrayWFrame(values, km / sec**2, J2000), dynamics="dynamic")
            if k == 1:
                definition = scb.StateDefinition.from_components(definition.components + list(middle))
            state = scb.StateArray(scb.EpochArray(np.array([start]), sys="TDB"), origin, state=definition)
            force_model = (scb.ForceModelTranslation(
                primary_body=sc, piecewise_first_order_gauss_markov=True,
                **pfogm_settings(BATCH, len(layout), 1 / 3600.0), t0=t0)
                if declared != "0" else scb.ForceModelTranslation(primary_body=sc))
            prop = scb.Propagator(primary_body=sc, state_vector=state,
                                  tspan=scb.EpochArray(np.linspace(start, start + BATCH, 31), sys="TDB"),
                                  force_models=force_model, display_progress=False,
                                  propagate_STM=propagate_STM)
            MS.addLeg(f"Leg {k}", prop=prop)
        return MS

    return _build


@pytest.fixture
def pfogm_leg(origin, sc):
    """
    Build the propagator of the ``k``-th 1800 s leg after 2021-01-01 TDB, from
    ``position`` and ``velocity`` (unknown, for a sequence to fill in, when
    None). With ``pfogm`` settings, ``name`` (``a_pfogm``) is ``values`` and its
    model starts at the leg's start.
    """
    t0 = float(scb.EpochArray("2021 January 1, 00:00:00", sys="TDB").et)

    def _build(k, values=None, pfogm=None, position=None, velocity=None, name="a_pfogm"):
        start = t0 + k * BATCH
        if position is None:
            definition = scb.StateDefinition.empty_pv(sc, frame=J2000)
        else:
            definition = (scb.StateDefinition()
                          .position(sc, scb.ArrayWFrame(position, km, J2000))
                          .velocity(sc, scb.ArrayWFrame(velocity, km / sec, J2000)))
        settings = {}
        if pfogm is not None:
            definition = definition.param(name, sc, scb.ArrayWFrame(values, km / sec**2, J2000),
                                          dynamics="dynamic")
            settings = dict(piecewise_first_order_gauss_markov=True, t0=start, **pfogm)
        state = scb.StateArray(scb.EpochArray(np.array([start]), sys="TDB"), origin, state=definition)
        return scb.Propagator(primary_body=sc, state_vector=state,
                              tspan=scb.EpochArray(np.linspace(start, start + BATCH, 31), sys="TDB"),
                              force_models=scb.ForceModelTranslation(primary_body=sc, **settings),
                              display_progress=False, propagate_STM=True)

    return _build


@pytest.fixture
def srp_legs(origin, sc):
    """
    Build legs of 1800 s, one per entry of ``declared``: an SRP scale factor of
    that name (with cannonball SRP), or nothing (no SRP) for None.
    """
    t0 = float(scb.EpochArray("2021 January 1, 00:00:00", sys="TDB").et)

    def _build(declared):
        MS = scb.MissionSequence("Seq")
        for k, name in enumerate(declared):
            start = t0 + k * BATCH
            if k == 0:
                definition = (scb.StateDefinition()
                              .position(sc, scb.ArrayWFrame(np.array([7000.0, 0.0, 0.0]), km, J2000))
                              .velocity(sc, scb.ArrayWFrame(np.array([0.0, 7.5, 0.1]), km / sec, J2000)))
            else:
                definition = scb.StateDefinition.empty_pv(sc, frame=J2000)
            if name is not None:
                definition = definition.param(name, sc, scb.ArrayWFrame(scb.ArrayWUnits(1.2, unitless), None),
                                              dynamics="static")
            state = scb.StateArray(scb.EpochArray(np.array([start]), sys="TDB"), origin, state=definition)
            prop = scb.Propagator(primary_body=sc, state_vector=state,
                                  tspan=scb.EpochArray(np.linspace(start, start + BATCH, 31), sys="TDB"),
                                  force_models=scb.ForceModelTranslation(primary_body=sc,
                                                                         cannonball_SRP=name is not None),
                                  display_progress=False, propagate_STM=True)
            MS.addLeg(f"Leg {k}", prop=prop)
        return MS

    return _build


@pytest.fixture
def moon_orbiter(origin, sc):
    """
    Build the propagator of a spacecraft 2000 km from the Moon, integrated
    together with it about the Earth, across ``n_legs`` three-hour legs from
    the ``k``-th one; after the first leg the state is unknown, for a sequence
    to fill in. ``centered`` integrates the spacecraft relative to the Moon.
    """
    moon = scb.CelestialBody.from_constants("Moon")
    t0 = float(scb.EpochArray("2021 January 1, 00:00:00", sys="TDB").et)

    def _build(k, n_legs=1, centered=True):
        start, first = t0 + k * LEG, k == 0

        def known(values):
            return np.array(values) if first else np.full(3, np.nan)

        epoch = scb.EpochArray(start, sys="TDB") if first else scb.EpochArray(np.full(1, np.nan), sys="TDB", rep="NUM")
        state = scb.StateArray(epoch, origin, state=scb.StateDefinition()
                               .position(sc, scb.ArrayWFrame(known([386400.0, 0.0, 0.0]), km, J2000))
                               .velocity(sc, scb.ArrayWFrame(known([0.0, 2.5, 0.2]), km / sec, J2000))
                               .position(moon, scb.ArrayWFrame(known([384400.0, 0.0, 0.0]), km, J2000))
                               .velocity(moon, scb.ArrayWFrame(known([0.0, 1.0, 0.0]), km / sec, J2000)))
        return scb.Propagator(primary_body=sc, state_vector=state,
                              tspan=scb.EpochArray.interval(start, start + n_legs * LEG,
                                                            n_epochs=6 * n_legs + 1, sys="TDB"),
                              force_models=[scb.ForceModelTranslation(primary_body=sc, third_bodies=[moon]),
                                            scb.ForceModelTranslation(primary_body=moon)],
                              display_progress=False, propagate_STM=True,
                              integration_centers={sc: moon} if centered else None)

    return _build


@pytest.fixture
def moon_orbiter_legs(moon_orbiter):
    """
    Build a sequence of two ``moon_orbiter`` legs, with an impulsive burn of
    1 m/s along y between them when ``burn``.
    """

    def _build(centered=True, burn=False):
        MS = scb.MissionSequence("Seq")
        for k in range(2):
            prop = moon_orbiter(k, centered=centered)
            if k == 1 and burn:
                delta_v = scb.ArrayWFrame(np.array([0.0, 1e-3, 0.0]), km / sec, J2000)
                MS.addBurn("Burn", scb.ImpulsiveBurn(delta_v=delta_v), previous)
            MS.addLeg(f"Leg {k}", state_vector=prop.state_vector, prop=prop, epochs=prop.tspan)
            previous = prop
        return MS

    return _build


# endregion Fixtures #
# --------------------#

# --------------#
# region Tests #
# --------------#


def names(model):
    return [entry[0] for entry in model.state]


def test_interrupted_group_is_carried_through_the_coast(build, sc):
    """A group declared on two burns is carried, dormant, through the coast between them only."""
    MS = build([[("k_thrust1", "estimated")], [("k_thrust1", "estimated")]])
    middle = MS.names.index("Coast 1")

    dormant = MS.carry_static_parameters()

    assert len(dormant) == len(MS.types)
    assert dormant[middle] == {("k_thrust1", sc.spice_id)}
    assert all(not d for i, d in enumerate(dormant) if i != middle)
    assert names(MS.models[middle]) == ["position", "velocity", "k_thrust1"]
    assert MS.states_n[middle] == 7
    for name in ("Coast 0", "Coast 2"):
        i = MS.names.index(name)
        assert names(MS.models[i]) == ["position", "velocity"]
        assert MS.states_n[i] == 6


def test_carry_is_idempotent(build):
    """A second call returns the same carry and keeps the carrying state object."""
    MS = build([[("k_thrust1", "estimated")], [("k_thrust1", "estimated")]])
    middle = MS.names.index("Coast 1")

    first = MS.carry_static_parameters()
    carrying = MS.models[middle]
    second = MS.carry_static_parameters()

    assert second == first
    assert MS.models[middle] is carrying
    assert names(MS.models[middle]) == ["position", "velocity", "k_thrust1"]


def test_consecutive_group_carries_nothing(build):
    """A group on adjacent burns has no segment in between, so nothing changes."""
    MS = build([[("k_thrust1", "estimated")], [("k_thrust2", "estimated")]])
    before = list(MS.models)

    dormant = MS.carry_static_parameters()

    assert not any(dormant)
    assert all(after is model for after, model in zip(MS.models, before))


def test_carried_estimates_go_before_considered(build, sc):
    """Mixed groups k1 / k2 / k1: carried estimated entries precede the segment's considered ones."""
    group1 = [("k_thrust1", "estimated"), ("dRA1", "considered"), ("dDEC1", "considered")]
    group2 = [("k_thrust2", "estimated"), ("dRA2", "considered"), ("dDEC2", "considered")]
    MS = build([group1, group2, group1])
    burn2 = MS.names.index("Burn 1")
    carried = {("k_thrust1", sc.spice_id), ("dRA1", sc.spice_id), ("dDEC1", sc.spice_id)}

    dormant = MS.carry_static_parameters()

    assert names(MS.models[burn2]) == [
        "position", "velocity", "k_thrust2", "k_thrust1", "dRA2", "dDEC2", "dRA1", "dDEC1"]
    assert [entry[2] for entry in MS.models[burn2].state] == ["estimated"] * 4 + ["considered"] * 4
    assert dormant[burn2] == carried
    # The coasts either side of the group-2 burn carry group 1 but not group 2.
    for name in ("Coast 1", "Coast 2"):
        i = MS.names.index(name)
        assert names(MS.models[i]) == ["position", "velocity", "k_thrust1", "dRA1", "dDEC1"]
        assert dormant[i] == carried
    assert not dormant[MS.names.index("Coast 0")] and not dormant[MS.names.index("Coast 3")]


def test_scenario_union_puts_considered_last(build):
    """A burn's considered parameter goes after the estimated one a later burn adds."""
    MS = build([[("k_thrust1", "considered")], [("k_thrust2", "estimated")]])

    scenario = scb.ScenarioSetup(MS)

    union = scenario.full_state_vector
    assert names(union) == ["position", "velocity", "k_thrust2", "k_thrust1"]
    assert [entry[2] for entry in union.state] == ["estimated"] * 3 + ["considered"]
    offsets = {key[0]: span for key, span in scenario._scenario_index_map.items()}
    assert offsets["k_thrust2"] == (6, 7) and offsets["k_thrust1"] == (7, 8)


def assert_close_by_column(A, B, rtol=1e-7):
    """Each column within ``rtol`` of its largest entry, zeros kept zero."""
    scale = np.abs(B).max(axis=0)
    np.testing.assert_array_less(np.abs(A - B).max(axis=0)[scale > 0], rtol * scale[scale > 0])
    np.testing.assert_array_equal(A[:, scale == 0], 0.0)


@pytest.mark.parametrize("map_STM_to_t0", [False, True])
def test_structured_stms_match_the_dense_ones_across_legs(pfogm_legs, sc, monkeypatch, tmp_path,
                                                          map_STM_to_t0):
    """
    Each PFOGM leg keeps its STM history factored (Propagator.structured_STM),
    mapped to the sequence start or not. Read through the trajectory, from
    memory or from the STM sidecar, it gives the matrices of the dense
    integration.
    """
    scenarios = []
    for structured in (True, False):
        monkeypatch.setattr(scb.Propagator, "_STRUCTURED_STM", structured)
        scenarios.append(pfogm_legs("111", PFOGM).propagate(map_STM_to_t0=map_STM_to_t0, verbose=False))
    structured, dense = scenarios
    assert all(scb.Trajectory.is_structured_stm(stm) for stm in structured.STM)

    trajectory, dense_trajectory = scb.Trajectory(leg_array=structured), scb.Trajectory(leg_array=dense)
    trajectory.max_interp_error = dense_trajectory.max_interp_error = None
    probes = []
    for k, stm in enumerate(structured.STM):
        assert_close_by_column(trajectory.get_stored_STM(-1, idx_leg=k),
                               dense_trajectory.get_stored_STM(-1, idx_leg=k))
        grid = stm["epochs"]
        for epoch in (grid[3], 0.5 * (grid[10] + grid[11])):
            assert_close_by_column(trajectory.get_STM_sequence(epoch, idx_leg=k),
                                   dense_trajectory.get_STM_sequence(epoch, idx_leg=k))
        probes.append((k, 0.5 * (grid[10] + grid[11])))

    spk = tmp_path / "sequence.bsp"
    trajectory.write_to_spk(str(spk))
    scb.SpiceManager.load_kernel(str(spk))
    for k, epoch in probes:
        from_disk = scb.SpiceManager.get_STMs(sc, float(epoch), J2000, "EARTH", sidecar_path=str(spk))
        np.testing.assert_array_equal(from_disk, trajectory.get_STM_sequence(epoch, idx_leg=k))


@pytest.mark.parametrize("map_STM_to_t0", [False, True])
@pytest.mark.parametrize("layout", ["110", "010", "100", "101"])
def test_partially_declared_pfogm_flies_the_zeroed_full_arc(pfogm_legs, layout, map_STM_to_t0):
    """
    A PFOGM declared on some legs flies what declaring it on all of them, with
    the other legs' batches zeroed, flies: the same trajectory, the same a_pfogm
    history (held before its first leg, after its last one and, carried, on the
    legs in between) and the same STM block of the position and velocity.
    """
    values = np.where(np.repeat([declared == "1" for declared in layout], 3), PFOGM, 0.0)

    partial = pfogm_legs(layout, values).propagate(map_STM_to_t0=map_STM_to_t0, verbose=False)
    full = pfogm_legs("111", values).propagate(map_STM_to_t0=map_STM_to_t0, verbose=False)

    def a_pfogm(scenario):
        entry = next(e for e in scenario.propagated_state_array.state if e[0] == "a_pfogm")
        return np.asarray(entry[5].quantity.values, dtype=float)

    def final_stm(scenario):
        return scb.Trajectory.stm_at(scenario.STM[-1], -1)[:6, :6]

    np.testing.assert_allclose(np.asarray(partial.total_position.quantity.values, dtype=float),
                               np.asarray(full.total_position.quantity.values, dtype=float), rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(a_pfogm(partial), a_pfogm(full), rtol=1e-8, atol=1e-20)
    np.testing.assert_allclose(final_stm(partial), final_stm(full), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("layout, declared, carried", [
    ("101", [["a_pfogm"], ["a_pfogm"], ["a_pfogm"]], [False, True, False]),
    ("102", [["a_pfogm"], [], ["a_pfogm2"]], [False] * 3),
    ("110", [["a_pfogm"], ["a_pfogm"], []], [False] * 3),
    ("121", [["a_pfogm"], ["a_pfogm2", "a_pfogm"], ["a_pfogm"]], [False, True, False]),
])
def test_pfogm_name_decides_the_carry(pfogm_legs, sc, layout, declared, carried):
    """
    a_pfogm declared again after a leg without it is the same parameter,
    carried through the gap as a static, dormant copy; a_pfogm2 is another
    one. A second call keeps the carrying states.
    """
    MS = pfogm_legs(layout, np.zeros(9))

    dormant = MS.carry_static_parameters()
    legs = [model for model in MS.models if hasattr(model, "state")]
    second = MS.carry_static_parameters()
    leg_dormant = [d for d, model in zip(dormant, MS.models) if hasattr(model, "state")]

    assert second == dormant
    assert [names(model)[2:] for model in legs] == declared
    assert [bool(d) for d in leg_dormant] == carried
    for leg, is_carrying, d in zip(legs, carried, leg_dormant):
        if is_carrying:
            assert d == {("a_pfogm", sc.spice_id)}
            assert [e[3] for e in leg.state if e[0] == "a_pfogm"] == ["static"]
    assert all(after is before for after, before in zip(
        [model for model in MS.models if hasattr(model, "state")], legs))


@pytest.mark.parametrize("parameter", ["a_ppoly"])
def test_same_name_is_carried_numbered_names_are_not(build, sc, parameter):
    """
    A parameter on two burns is carried through the coast between them like
    the thrust group beside it; numbered on each burn, it is two parameters
    and nothing is carried.
    """
    same = build([[("k_thrust1", "estimated"), (parameter, "estimated")]] * 2)
    numbered = build([[("k_thrust1", "estimated"), (f"{parameter}1", "estimated")],
                      [("k_thrust1", "estimated"), (f"{parameter}2", "estimated")]])
    coast = same.names.index("Coast 1")

    assert same.carry_static_parameters()[coast] == {("k_thrust1", sc.spice_id), (parameter, sc.spice_id)}
    assert names(same.models[coast]) == ["position", "velocity", "k_thrust1", parameter]
    assert numbered.carry_static_parameters()[coast] == {("k_thrust1", sc.spice_id)}
    assert names(numbered.models[coast]) == ["position", "velocity", "k_thrust1"]
    assert names(numbered.models[numbered.names.index("Burn 1")]) == [
        "position", "velocity", "k_thrust1", f"{parameter}2"]


def test_carried_srp_scale_factor_is_one_parameter(srp_legs):
    """
    eta_srp on the first and third legs is one parameter, held through the
    second: its final position partial is the sum of what eta_srp1 and
    eta_srp2, two parameters, contribute through the chain of leg STMs.
    """
    def final_stms(scenario):
        return [scb.Trajectory.stm_at(stm, -1) for stm in scenario.STM]

    same = srp_legs(["eta_srp", None, "eta_srp"]).propagate(map_STM_to_t0=True, verbose=False)
    numbered = srp_legs(["eta_srp1", None, "eta_srp2"]).propagate(map_STM_to_t0=False, verbose=False)
    phi0, phi1, phi2 = final_stms(numbered)
    first, second = phi2[:6, :6] @ phi1 @ phi0[:6, 6], phi2[:6, 6]

    assert names(same.full_state_vector) == ["position", "velocity", "eta_srp"]
    assert names(numbered.full_state_vector) == ["position", "velocity", "eta_srp1", "eta_srp2"]
    np.testing.assert_allclose(np.asarray(same.total_position.quantity.values, dtype=float),
                               np.asarray(numbered.total_position.quantity.values, dtype=float),
                               rtol=0.0, atol=1e-9)
    # control: both legs' SRP act, and differently
    assert np.max(np.abs(first[:3] - second[:3])) > 1e-6
    np.testing.assert_allclose(final_stms(same)[-1][:6, 6], first + second, rtol=1e-6, atol=1e-14)


def test_redeclared_pfogm_flies_its_own_force_model(pfogm_leg):
    """
    A PFOGM declared again after a coast as a_pfogm2, with other batches and
    beta, flies what a propagator of that leg alone flies: the sequence matches
    a chain of single legs, and the last leg's STM is the single leg's, a_pfogm2
    decaying with its own beta.
    """
    position, velocity = np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.1])
    legs = [
        (PFOGM[:6], pfogm_settings(BATCH / 2, 2, 1 / 3600.0)),
        (None, None),
        (PFOGM[6:], pfogm_settings(BATCH, 1, 1 / 1000.0)),
    ]
    MS = scb.MissionSequence("Seq")
    for k, (values, pfogm) in enumerate(legs):
        MS.addLeg(f"Leg {k}", prop=pfogm_leg(k, values, pfogm, *((position, velocity) if k == 0 else (None, None)),
                                             name="a_pfogm2" if k == 2 else "a_pfogm"))

    scenario = MS.propagate(map_STM_to_t0=False, verbose=False)

    chain = []
    for k, (values, pfogm) in enumerate(legs):
        prop = pfogm_leg(k, values, pfogm, position, velocity)
        prop.propagate()
        position, velocity = (
            np.asarray(next(e for e in prop.propagated_state_array.state if e[0] == name)[5].quantity.values,
                       dtype=float)
            for name in ("position", "velocity"))
        chain.append(position if k == 0 else position[1:])
        position, velocity = position[-1], velocity[-1]
    stm = scb.Trajectory.stm_at(scenario.STM[-1], -1).ravel()
    single = np.asarray(prop.STM.quantity.values, dtype=float)[-1]

    assert names(scenario.full_state_vector) == ["position", "velocity", "a_pfogm", "a_pfogm2"]
    np.testing.assert_allclose(np.asarray(scenario.total_position.quantity.values, dtype=float),
                               np.vstack(chain), rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(stm, single, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(np.diag(stm.reshape(9, 9))[6:], np.exp(-BATCH / 1000.0), rtol=1e-8)


@pytest.mark.parametrize("gap", [True, False])
def test_resized_pfogm_is_refused(pfogm_leg, gap):
    """
    a_pfogm declared again with another number of batches cannot be the same
    parameter, so the sequence refuses it, with or without a leg in between,
    and points to a numbered name instead.
    """
    position, velocity = np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.1])
    two_batches = pfogm_settings(BATCH / 2, 2, 1 / 3600.0)
    one_batch = pfogm_settings(BATCH, 1, 1 / 3600.0)
    MS = scb.MissionSequence("Seq")
    MS.addLeg("Leg 0", prop=pfogm_leg(0, PFOGM[:6], two_batches, position, velocity))
    if gap:
        MS.addLeg("Leg 1", prop=pfogm_leg(1))
    k = 2 if gap else 1

    with pytest.raises(scb.MissionSequence.ParameterSizeMismatchError,
                       match=rf"3 components on segment 'Leg {k}' but 6 on 'Leg 0'.*a_pfogm2"):
        MS.addLeg(f"Leg {k}", prop=pfogm_leg(k, PFOGM[6:], one_batch))


def test_period_and_dt_in_other_time_units(two_legs):
    """A period in days and a step in hours give the same grid as in seconds (case 7a)."""
    in_sec = two_legs([scb.ArrayWUnits(2 * 86400.0, sec), scb.ArrayWUnits(86400.0, sec)],
                      scb.ArrayWUnits(3600.0, sec))
    in_day = two_legs([scb.ArrayWUnits(2.0, day), scb.ArrayWUnits(1.0, day)], scb.ArrayWUnits(1.0, hr))
    t0 = float(in_sec.epochs_vec[0][0].et)

    assert in_day.types == ["Leg", "Node", "Leg"]
    for mine, ref in zip(in_day.epochs_vec, in_sec.epochs_vec):
        np.testing.assert_allclose(np.atleast_1d(mine.et), np.atleast_1d(ref.et), rtol=0.0, atol=1e-6)
    assert in_day.periods[1].epoch == pytest.approx(t0 + 2 * 86400.0, abs=1e-6)
    assert float(in_day.epochs_vec[-1][-1].et) == pytest.approx(t0 + 3 * 86400.0, abs=1e-6)
    assert in_day.num_steps[0] == in_sec.num_steps[0] == 48
    for k in (0, 2):
        assert in_day.periods[k].units == sec
        assert float(in_day.periods[k].values) == pytest.approx(float(in_sec.periods[k].values))


@pytest.mark.parametrize("period, dt", [
    (scb.ArrayWUnits(600.0, km), scb.ArrayWUnits(60.0, sec)),
    (scb.ArrayWUnits(600.0, sec), scb.ArrayWUnits(60.0, unitless)),
])
def test_period_or_dt_not_a_time_raises(two_legs, period, dt):
    """A period or step that is not a time is rejected instead of read as seconds."""
    with pytest.raises(scb.MissionSequence.TimeSpanError):
        two_legs([period], dt)


def test_quiet_run_silences_legs_and_keeps_their_setting(build, capsys):
    """verbose=False prints no leg progress, and each leg keeps its own display_progress."""
    MS = build([[]])
    for prop in MS.props:
        prop.display_progress = 2
    MS.propagate(verbose=False)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert all(prop.display_progress == 2 for prop in MS.props)


@pytest.mark.parametrize("verbose, lines", [(0, 0), (1, 1)])
def test_summary_run_prints_one_line(build, capsys, verbose, lines):
    """verbose=1 prints the scenario's one line and nothing of its legs."""
    MS = build([[]])
    MS.propagate(verbose=verbose)

    out = capsys.readouterr().out.splitlines()
    assert len(out) == lines
    assert all(line.startswith("ScenarioSetup: ") for line in out)


def matrices(stm, integrated=False):
    """An STM history as one square matrix per epoch, a structured one
    rebuilt (in the integrated coordinates if asked)."""
    if scb.Trajectory.is_structured_stm(stm):
        values = scb.Trajectory.structured_stm_history(stm, integrated=integrated)
    else:
        values = np.asarray(stm.quantity.values, dtype=float)
    n = int(np.sqrt(values.shape[-1]))
    return values.reshape(-1, n, n)


def test_centered_legs_keep_their_centers(moon_orbiter_legs):
    """The sequence propagates every segment with the pairs it was built with."""
    MS = moon_orbiter_legs(burn=True)
    MS.propagate(verbose=False)
    assert all(prop.integration_centers == {-1234: 301} for prop in MS.props)


def test_centered_legs_match_one_centered_propagation(moon_orbiter_legs, moon_orbiter):
    """Two centered legs with the STM mapped to t0 end where one centered
    propagation across both ends, with the same STM."""
    scenario = moon_orbiter_legs().propagate(map_STM_to_t0=True, verbose=False)
    single = moon_orbiter(0, n_legs=2)
    single.propagate()

    position = np.asarray(scenario.segment_positions["Leg 1"].quantity.values, dtype=float)[-1]
    np.testing.assert_allclose(position, np.asarray(single.ys, dtype=float)[-1, :3], rtol=0.0, atol=1e-8)
    stm, expected = matrices(scenario.segment_STMs["Leg 1"])[-1], matrices(single.STM)[-1]
    np.testing.assert_allclose(stm, expected, rtol=0.0, atol=1e-11 * np.max(np.abs(expected)))


@pytest.mark.parametrize("map_STM_to_t0", [False, True])
def test_integrated_stms_are_the_centered_stms(moon_orbiter_legs, map_STM_to_t0):
    """segment_integrated_STMs holds W = T Phi T^-1 of every leg's STM, and
    the burn its snapshot of the leg before it."""
    scenario = moon_orbiter_legs(burn=True).propagate(map_STM_to_t0=map_STM_to_t0, verbose=False)

    # Spacecraft position and velocity referred to the Moon's.
    T = np.eye(12)
    T[0:6, 6:12] = -np.eye(6)
    for leg in ("Leg 0", "Leg 1"):
        W, Phi = matrices(scenario.segment_integrated_STMs[leg], True), matrices(scenario.segment_STMs[leg])
        np.testing.assert_allclose(W, T @ Phi @ np.linalg.inv(T), rtol=0.0,
                                   atol=1e-14 * np.max(np.abs(Phi)))

    np.testing.assert_array_equal(matrices(scenario.segment_integrated_STMs["Burn"], True)[0],
                                  matrices(scenario.segment_integrated_STMs["Leg 0"], True)[-1])
    np.testing.assert_array_equal(matrices(scenario.segment_STMs["Burn"])[0],
                                  matrices(scenario.segment_STMs["Leg 0"])[-1])


def test_uncentered_integrated_stms_are_the_stms(moon_orbiter_legs):
    """Without integration centers the two dictionaries hold the same arrays."""
    scenario = moon_orbiter_legs(centered=False).propagate(verbose=False)
    for leg in ("Leg 0", "Leg 1"):
        assert scenario.segment_integrated_STMs[leg] is scenario.segment_STMs[leg]


@pytest.mark.parametrize("burn", [False, True])
def test_centered_legs_chain_without_a_jump(moon_orbiter_legs, burn):
    """With the STM mapped to t0, a centered leg starts from the centered STM
    the leg before it ended with, digit for digit, not from that STM referred
    to the origin and centered again."""
    scenario = moon_orbiter_legs(burn=burn).propagate(map_STM_to_t0=True, verbose=False)
    np.testing.assert_array_equal(matrices(scenario.segment_integrated_STMs["Leg 1"], True)[0],
                                  matrices(scenario.segment_integrated_STMs["Leg 0"], True)[-1])
    np.testing.assert_array_equal(matrices(scenario.segment_STMs["Leg 1"])[0],
                                  matrices(scenario.segment_STMs["Leg 0"])[-1])


def test_centered_legs_keep_the_coupling_digits(moon_orbiter_legs, moon_orbiter):
    """The spacecraft's sensitivity to the Moon, in the integrated coordinates,
    at the end of two legs matches one centered propagation across both to
    the integration error. A boundary crossed through the origin-referred STM
    limits it to the digits that STM holds, some 1e-9 here."""
    scenario = moon_orbiter_legs().propagate(map_STM_to_t0=True, verbose=False)
    single = moon_orbiter(0, n_legs=2)
    single.propagate()

    coupling = matrices(scenario.segment_integrated_STMs["Leg 1"], True)[-1][0:6, 6:12]
    expected = matrices(single.integrated_STM, True)[-1][0:6, 6:12]
    np.testing.assert_allclose(coupling, expected, rtol=0.0, atol=1e-10 * np.max(np.abs(expected)))


def test_estimated_burn_enters_the_next_leg_stm(moon_orbiter, origin, sc):
    """An estimated dv_man appended by the next leg: the leg starts from the
    previous centered STM in the old states, and the burn moves only the
    spacecraft velocity and itself."""
    MS = scb.MissionSequence("Seq")
    before, after = moon_orbiter(0), moon_orbiter(1)
    delta_v = scb.ArrayWFrame(np.array([0.0, 1e-3, 0.0]), km / sec, J2000)
    after.reinitialize(state_vector=scb.StateArray(
        after.state_vector.epoch, origin,
        state=scb.StateDefinition.from_components(list(after.state_vector.state))
        .param("dv_man", sc, delta_v, estimation="estimated", dynamics="static")))
    MS.addLeg("Leg 0", state_vector=before.state_vector, prop=before, epochs=before.tspan)
    MS.addBurn("Burn", scb.ImpulsiveBurn(delta_v=delta_v), before)
    MS.addLeg("Leg 1", state_vector=after.state_vector, prop=after, epochs=after.tspan)
    scenario = MS.propagate(map_STM_to_t0=True, verbose=False)

    # d(state)/d(dv_man): the spacecraft velocity and dv_man itself, whether
    # the velocity is referred to the origin or to the Moon.
    dv_columns = np.zeros((15, 3))
    dv_columns[3:6] = np.eye(3)
    dv_columns[12:15] = np.eye(3)
    for stms, integrated in ((scenario.segment_integrated_STMs, True), (scenario.segment_STMs, False)):
        start, end = matrices(stms["Leg 1"], integrated)[0], matrices(stms["Leg 0"], integrated)[-1]
        np.testing.assert_array_equal(start[:12, :12], end)
        np.testing.assert_array_equal(start[:, 12:15], dv_columns)
        np.testing.assert_array_equal(start[12:15, :12], np.zeros((3, 12)))


@pytest.mark.parametrize("burn", [False, True])
def test_propagating_again_restarts_the_stm_chain(moon_orbiter_legs, burn):
    """Propagating again from the same initial state, as a filter iteration
    does, starts the first leg from the identity and repeats the first run."""
    scenario = moon_orbiter_legs(burn=burn).propagate(map_STM_to_t0=True, verbose=False)
    first = {leg: matrices(scenario.segment_STMs[leg]).copy() for leg in ("Leg 0", "Leg 1")}

    scenario._reinitialize_from_deviation_global(np.zeros(scenario._x_ref0.size))
    scenario.propagate(verbose=False)
    np.testing.assert_array_equal(matrices(scenario.segment_STMs["Leg 0"])[0], np.eye(12))
    for leg, stms in first.items():
        np.testing.assert_array_equal(matrices(scenario.segment_STMs[leg]), stms)


def outputs(scenario):
    """Copies of the scenario's per-segment positions and STMs and of its
    concatenated positions and epochs."""
    copies = {}
    for name, segments in (("positions", scenario.segment_positions), ("STMs", scenario.segment_STMs)):
        for segment, awf in segments.items():
            if awf is not None:
                copies[name, segment] = np.asarray(awf.quantity.values).copy()
    copies["total"] = np.asarray(scenario.total_position.quantity.values).copy()
    copies["epochs"] = np.asarray(scenario.total_epochsTDB.times.values).copy()
    return copies


@pytest.mark.parametrize("burn", [False, True])
def test_propagating_again_repeats_the_run(moon_orbiter_legs, burn):
    """A second propagate() starts again from the scenario's initial state,
    not from where the first run ended, and replaces its outputs rather than
    adding to them."""
    scenario = moon_orbiter_legs(burn=burn).propagate(map_STM_to_t0=True, verbose=False)
    first = outputs(scenario)

    scenario.propagate(verbose=False)
    second = outputs(scenario)
    assert second.keys() == first.keys()
    for key, values in first.items():
        np.testing.assert_array_equal(second[key], values)


@pytest.mark.parametrize("map_STM_to_t0", [False, True])
@pytest.mark.parametrize("burn", [False, True])
def test_centered_legs_hand_over_the_integrated_state(moon_orbiter_legs, burn, map_STM_to_t0):
    """A centered leg starts from the integrated state the leg before it ended
    with, digit for digit, plus the burn on the spacecraft velocity: not from
    that state referred to the origin and centered again, which rounds the
    spacecraft's offset from the Moon to the precision of the Moon's distance."""
    scenario = moon_orbiter_legs(burn=burn).propagate(map_STM_to_t0=map_STM_to_t0, verbose=False)
    before, after = scenario.mission_sequence.props[0], scenario.mission_sequence.props[-1]

    end = np.asarray(before.integrated_state.quantity.values)[-1]
    start = np.asarray(after.integrated_state.quantity.values)[0]
    delta_v = np.zeros(12)
    if burn:
        delta_v[3:6] = [0.0, 1e-3, 0.0]
    np.testing.assert_array_equal(start, end + delta_v)


def test_centered_legs_keep_the_relative_orbit_digits(moon_orbiter_legs, moon_orbiter):
    """The spacecraft's position relative to the Moon at the end of two
    centered legs, with the STM mapped to t0, matches one centered
    propagation across both to the integration error, some 2e-11 km here. A
    node crossed through the state referred to the origin rounds it to the
    precision of the Moon's distance, and the two end some 7e-10 km apart.
    (Each leg restarting its STM from the identity steers the step sizes
    elsewhere, a few 1e-10 km.)"""
    scenario = moon_orbiter_legs().propagate(map_STM_to_t0=True, verbose=False)
    single = moon_orbiter(0, n_legs=2)
    single.propagate()

    relative = np.asarray(scenario.mission_sequence.props[-1].integrated_state.quantity.values)[-1, :3]
    expected = np.asarray(single.integrated_state.quantity.values)[-1, :3]
    np.testing.assert_allclose(relative, expected, rtol=0.0, atol=1e-10)


# endregion Tests #
# --------------#
