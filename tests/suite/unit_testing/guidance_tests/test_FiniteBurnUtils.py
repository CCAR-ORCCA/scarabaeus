# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ============================================#
#  Unit Tests for the FiniteBurnUtils class  #
# ============================================#
import numpy as np
import pytest

import scarabaeus as scb

kg, km, sec, N = scb.Units.get_units(["kg", "km", "sec", "N"])
J2000 = scb.Frame("J2000")

# Sun-centred mission: coast -> burn A -> coast -> burn B -> coast. Burn A
# carries a "u_vec" state, burn B does not; both carry a k_thrust. Burn A is
# followed by more legs, so its timing partials have to be chained through
# coast 1, burn B and coast 2; burn B is followed by the final coast only.
# Each burn uses 3.6 kg of 1000 kg, so leaving out the mass term of the timing
# partials would be off by ~1e-3, well above the tolerance below.
T0 = 1.0e8  # s, TDB
DAY = 86400.0
POS0 = np.array([-2.6561672815488e08, 1.8837080839972e08, 1.0199307996915e08])
VEL0 = np.array([-9.0779264528807, -12.4823165310294, -4.4599484708606])
NOMINAL = dict(
    tA0=T0 + 1 * DAY, tA1=T0 + 1 * DAY + 3600.0, uA=np.array([0.6, 0.0, 0.8]),
    tB0=T0 + 2 * DAY + 3600.0, tB1=T0 + 2 * DAY + 7200.0, uB=np.array([0.0, 1.0, 0.0]),
)
TF = T0 + 3 * DAY + 7200.0


# --------------------#
# region    Fixtures #
# --------------------#
def leg_state(sc, origin, extra=(), first=False):
    """StateArray for a leg; NaN unless it is the first leg of the mission."""
    pos = POS0 if first else np.full(3, np.nan)
    vel = VEL0 if first else np.full(3, np.nan)
    components = [
        ("position", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(pos, km, J2000)),
        ("velocity", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(vel, km / sec, J2000)),
    ] + list(extra)
    return scb.StateArray(
        epoch=scb.EpochArray(T0 if first else np.full(1, np.nan), sys="TDB"),
        origin=origin,
        state=scb.StateDefinition.from_components(components),
    )


def propagate_mission(p, k_names=("k_thrust1", "k_thrust2")):
    """
    Build and propagate the mission for the burn parameters in ``p``. Burn A
    and burn B carry ``k_names[0]`` and ``k_names[1]`` (``None`` for none).

    Returns the mission, the FiniteBurn models and the burn boundary epochs
    that compute_finite_burn_partials needs.
    """
    sun = scb.CelestialBody.from_constants("SUN")
    sc = scb.Spacecraft("ORCCA", -1234, tot_mass=scb.ArrayWUnits(1000.0, kg))
    coast_fm = scb.ForceModelTranslation(primary_body=sc)

    def maneuver(t0, t1, u):
        return scb.Maneuver(
            thrust=scb.ArrayWUnits(5.0, N),
            mass_flow=scb.ArrayWUnits(1e-3, kg / sec),
            start_time=scb.EpochArray(t0, "TDB"),
            end_time=scb.EpochArray(t1, "TDB"),
            ux=scb.ArrayWUnits(float(u[0]), None),
            uy=scb.ArrayWUnits(float(u[1]), None),
            uz=scb.ArrayWUnits(float(u[2]), None),
        )

    def k_thrust(name):
        if name is None:
            return []
        return [(name, 1, "estimated", "static", sc, scb.ArrayWFrame(scb.ArrayWUnits(1, None), None))]

    def prop(state, t0, t1, force_model):
        return scb.Propagator(
            primary_body=sc,
            state_vector=state,
            tspan=scb.EpochArray(np.linspace(t0, t1, 100), sys="TDB"),
            force_models=force_model,
            base_frame=J2000,
            display_progress=False,
        )

    man_A = maneuver(p["tA0"], p["tA1"], p["uA"])
    man_B = maneuver(p["tB0"], p["tB1"], p["uB"])

    u_vec = ("u_vec", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(man_A.get_u_vec(p["tA0"]), J2000))
    state_A = leg_state(sc, sun, [u_vec] + k_thrust(k_names[0]))
    state_B = leg_state(sc, sun, k_thrust(k_names[1]))

    fm_A = scb.ForceModelTranslation(primary_body=sc, finite_burn=True, maneuver=man_A)
    fm_B = scb.ForceModelTranslation(primary_body=sc, finite_burn=True, maneuver=man_B)

    MS = scb.MissionSequence("FiniteBurnUtils test")
    MS.addLeg("coast0", prop=prop(leg_state(sc, sun, first=True), T0, p["tA0"], coast_fm))
    MS.addFiniteBurn("burnA", prop=prop(state_A, p["tA0"], p["tA1"], fm_A))
    MS.addLeg("coast1", prop=prop(leg_state(sc, sun), p["tA1"], p["tB0"], coast_fm))
    MS.addFiniteBurn("burnB", prop=prop(state_B, p["tB0"], p["tB1"], fm_B))
    MS.addLeg("coast2", prop=prop(leg_state(sc, sun), p["tB1"], TF, coast_fm))
    mission = MS.propagate(verbose=False)

    fb_A = scb.FiniteBurn(sc, J2000, man_A)
    fb_A._state_vector = state_A
    fb_B = scb.FiniteBurn(sc, J2000, man_B)
    fb_B._state_vector = state_B
    epoch_dict = {"burnA.t_start": p["tA0"], "burnA.t_end": p["tA1"],
                  "burnB.t_start": p["tB0"], "burnB.t_end": p["tB1"]}
    return mission, {"burnA": fb_A, "burnB": fb_B}, epoch_dict


def compute_partials(nominal, segment_level=False):
    """compute_finite_burn_partials on a propagated mission."""
    mission, fb_models, epoch_dict = nominal
    return scb.FiniteBurnUtils.compute_finite_burn_partials(
        mission=mission,
        control_keys=("u_vec",),
        time_keys=("t_start", "t_end"),
        finite_burn_models=fb_models,
        epoch_dict=epoch_dict,
        segment_level=segment_level,
        partial_burn=False,
    )


def final_state(p):
    """Position and velocity at TF for the burn parameters in ``p``."""
    mission, _, _ = propagate_mission(p)
    pos = mission.total_position.quantity.values
    vel = mission.total_velocity.quantity.values
    return np.concatenate([pos[-1], vel[-1]])


def central_difference(param, h, component=None):
    """Central difference of the final state in one burn parameter."""
    states = []
    for sign in (+1, -1):
        p = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in NOMINAL.items()}
        if component is None:
            p[param] += sign * h
        else:
            p[param][component] += sign * h
        states.append(final_state(p))
    return (states[0] - states[1]) / (2 * h)


@pytest.fixture(scope="module")
def partials():
    """Partials of the final state, keyed by segment_level."""
    nominal = propagate_mission(NOMINAL)
    return {segment_level: compute_partials(nominal, segment_level) for segment_level in (False, True)}


# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
@pytest.mark.parametrize(
    "burn, which, param",
    [
        ("burnA", "t_start", "tA0"),
        ("burnA", "t_end", "tA1"),
        ("burnB", "t_start", "tB0"),
        ("burnB", "t_end", "tB1"),
    ],
    ids=["Burn A Start", "Burn A End", "Burn B Start", "Burn B End"],
)
def test_timing_partials(partials, burn, which, param):
    """
    Verifies the t_start/t_end partials of the final state against central
    differences, including burn A, whose sensitivity has to be chained through
    every leg after it, and the change in spacecraft mass a timing change
    causes for the rest of the mission.
    """
    analytic = partials[False][("coast2", burn, which)][-1]
    fd = central_difference(param, h=1.0)

    assert np.linalg.norm(analytic - fd) / np.linalg.norm(fd) < 1e-5


@pytest.mark.parametrize("component", [0, 1, 2], ids=["ux", "uy", "uz"])
def test_u_vec_partials(partials, component):
    """
    Verifies the u_vec partials of the final state against central
    differences, scaled by the size of the whole (6, 3) partial since the
    column along u_hat is zero.
    """
    key = [k for k in partials[False] if k[:2] == ("coast2", "burnA") and k[2] not in ("t_start", "t_end")]
    assert len(key) == 1
    analytic = partials[False][key[0]][-1]
    fd = central_difference("uA", h=1e-4, component=component)

    assert np.linalg.norm(analytic[:, component] - fd) / np.linalg.norm(analytic) < 1e-5


def test_burn_without_u_vec(partials):
    """
    Verifies a burn leg without a u_vec state gets timing partials but no
    control partials.
    """
    names = {k[2] for k in partials[False] if k[1] == "burnB"}

    assert names == {"t_start", "t_end"}


def test_segment_level(partials):
    """
    Verifies segment_level=True runs past the "Start Node" entries (which
    carry no STM) and gives the same final-leg partials as segment_level=False.
    """
    for key, val in partials[False].items():
        assert np.allclose(partials[True][key], val, rtol=1e-12, atol=0.0)


def test_grouped_k_thrust(partials):
    """
    Verifies a k_thrust shared by both burns (an OD burn group) gives the same
    partials: each leg's STM restarts at the identity, so each burn still gets
    its own k_thrust column.
    """
    grouped = compute_partials(propagate_mission(NOMINAL, k_names=("k_thrust1", "k_thrust1")))

    for key, val in partials[False].items():
        assert np.allclose(grouped[key], val, rtol=1e-10, atol=0.0)


def test_missing_k_thrust_raises():
    """Verifies a burn leg without a k_thrust state is rejected."""
    nominal = propagate_mission(NOMINAL, k_names=("k_thrust1", None))

    with pytest.raises(ValueError, match="Expected exactly one 'k_thrust'"):
        compute_partials(nominal)


# endregion Tests #
# ----------------#
