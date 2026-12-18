# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ============================================================#
#  Functional Tests for Finite-Burn B-Plane Targeting         #
# ============================================================#
"""
Regression tests for finite-burn targeting of a planetary flyby, the
capability maneuver design is built on: burns (``Maneuver``) in a
``MissionSequence`` of Sun-centred legs and a body-centred flyby leg, solved
with ``DecisionVector``, ``ConstraintVector``, ``TrajectoryOptProblem`` and
IPOPT to a B-plane aim point (B.T, B.R, and r.v = 0 at the encounter epoch).

Three generic scenarios cover the three shapes of maneuver design:

- ``two_chemical_tcms``: two short high-thrust burns; the first keeps its
  length and only turns (ra, dec), the second also chooses its end time,
  never later than its guess.
- ``long_low_thrust_tcm``: one low-thrust burn lasting more than a day that
  turns and chooses its end time, up to 200 s past its guess.
- ``consecutive_low_thrust_burns``: several low-thrust burns that all turn,
  the last also choosing its end time, never later than its guess.

The low-thrust scenarios run with cannonball SRP and with n-plate SRP on a
CK attitude. Every leg's force model is written to JSON and read back
(``ForceModelTranslation.save`` / ``load``), as a design reads an OD
force-model file.

The scenarios are manufactured solutions: each target is the B-plane of a
known set of "true" burns at that trajectory's closest approach, so it is
reachable by construction. The solver starts from a perturbed guess. The
tests check that it converges, that the solution meets the target when
re-propagated, that flying the solved burns in a newly built mission meets
it too, that the analytical Jacobian matches finite differences, and that
the solution has not changed (regression values).

Everything is generic: a 525 kg probe approaching Venus in 2009, on the
public test kernels.
"""
import numpy as np
import pytest

pytestmark = pytest.mark.skip(reason = 'NEED IPOPT INSTALLED ON CETUS')
# import cyipopt

import scarabaeus as scb
from scarabaeus.guidance.DecisionVector import DecisionVector
from scarabaeus.guidance.ConstraintVector import ConstraintVector
from scarabaeus.guidance.TrajectoryOptProblem import TrajectoryOptProblem
from scarabaeus.guidance.StateOptObject import StateOptObject
from scarabaeus.guidance.SolutionMV import SolutionMV


kg, sec, N, km, deg = scb.Units.get_units(["kg", "sec", "N", "km", "deg"])
ECLIPJ2000 = scb.Frame("ECLIPJ2000")
DAY = 86400.0

# Spacecraft: SPICE ID -82 so the CK can use the Cassini SCLK in the test kernels
PROBE_NAME = "FBT_PROBE"
PROBE_ID = -82
PROBE_MASS_KG = 525.2
PROBE_AREA_KM2 = 7.0e-5      # 70 m^2, cannonball and the n-plate model's total
BODY_CK_ID = PROBE_ID * 1000  # the spacecraft attitude CK (Spacecraft.get_attitude)

# Heliocentric ECLIPJ2000 state [km, km/s] at T0, 5 days before the flyby
# (2009 MAY 06 09:23:31.259661 TDB, as ET so nothing needs SPICE at import)
T0 = 294873811.259661
X0 = np.array([-3.719346903077316e+07, -1.007692951778996e+08, -1.959110030000000e+05,
               3.520318710000000e+01, -1.558471200000000e+01, -3.400774920000000e-02])
# The last leg is Venus-centred from here to the encounter
ORIGIN_SWITCH = T0 + 3.64179738 * DAY

# Output sampling [s]: Sun-centred coasts, burns, the Venus-centred leg
COAST_STEP, BURN_STEP, FLYBY_STEP = 3600.0, 600.0, 120.0

# The thread tests' constraint tolerances and IPOPT settings
ACCEPTABLE_ERROR = {"bdott": 0.01, "bdotr": 0.01, "rdotv": 0.07}   # km, km, km^2/s
NLP_OPTIONS = {
    "tol":                1e-8,
    "acceptable_tol":     1e-6,
    "acceptable_iter":    20,
    "bound_relax_factor": 0.0,
    "mu_strategy":        "adaptive",
    "mu_oracle":          "quality-function",
    "max_iter":           300,
    "print_level":        0,
}


def _burn(ra, dec, thrust, mass_flow, start, duration):
    """A Maneuver: ra/dec [deg], thrust [N], mass flow [kg/s], start [ET s], duration [s]."""
    burn = scb.Maneuver()
    burn.ra, burn.dec = scb.ArrayWUnits(ra, deg), scb.ArrayWUnits(dec, deg)
    burn.thrust = scb.ArrayWUnits(thrust, N)
    burn.mass_flow = scb.ArrayWUnits(mass_flow, kg / sec)
    burn.start_time = scb.EpochArray(start, "TDB")
    burn.end_time = scb.EpochArray(start + duration, "TDB")
    return burn


# Chemical TCMs: 1 N at Isp ~226 s; low thrust: 50 mN at Isp ~1800 s
CHEM = (1.0, 4.51e-4)
SEP = (0.05, 2.83e-6)

# Per scenario: the true burns (ra, dec, start offset from T0, duration), the
# guess's changes to them, the decision variables, and (generated from the
# true burns, see _manufacture) the encounter epoch and B-plane target.
SCENARIOS = {
    "two_chemical_tcms": {
        "propulsion": CHEM,
        "truth": [(150.0, -50.0, 3600.0, 1800.0), (155.0, -45.0, DAY, 1200.0)],
        "guess": [(151.5, -51.0, 3600.0, 1800.0), (153.5, -46.0, DAY, 1800.0)],
        "optimize": [{"maneuver": 0, "vars": ["ra", "dec"]},
                     {"maneuver": 1, "vars": ["ra", "dec", "end_time"], "bounds": {"end_time": [-1799.0, 0.0]}}],
        "encounter": 295301058.316537,
        "target": {"bdott": 27434.67536205955, "bdotr": 1307.7190591988856},
    },
    "long_low_thrust_tcm": {
        "propulsion": SEP,
        "truth": [(150.0, -50.0, 3600.0, 1.2 * DAY)],
        "guess": [(151.5, -51.0, 3600.0, 1.3 * DAY)],
        "optimize": [{"maneuver": 0, "vars": ["ra", "dec", "end_time"],
                      "bounds": {"end_time": [-1.3 * DAY + 60.0, 200.0]}}],
        "encounter": 295301326.666173,
        "target": {"bdott": 27798.22436838038, "bdotr": 2050.275048533098},
    },
    "consecutive_low_thrust_burns": {
        "propulsion": SEP,
        "truth": [(150.0, -50.0, 3600.0 + k * 12 * 3600.0, 10 * 3600.0) for k in range(3)]
                 + [(150.0, -50.0, 3600.0 + 36 * 3600.0, 8 * 3600.0)],
        "guess": [(151.5, -51.0, 3600.0 + k * 12 * 3600.0, 10 * 3600.0) for k in range(4)],
        "optimize": [{"maneuver": k, "vars": ["ra", "dec"]} for k in range(3)]
                    + [{"maneuver": 3, "vars": ["ra", "dec", "end_time"],
                        "bounds": {"end_time": [-10 * 3600.0 + 60.0, 0.0]}}],
        "encounter": 295301482.619566,
        "target": {"bdott": 28046.518100801728, "bdotr": 2448.539112813364},
    },
}

# (scenario, SRP model) pairs under test
CASES = [("two_chemical_tcms", "cannonball"),
         ("long_low_thrust_tcm", "cannonball"),
         ("long_low_thrust_tcm", "nplate"),
         ("consecutive_low_thrust_burns", "cannonball"),
         ("consecutive_low_thrust_burns", "nplate")]

# Solved burns (ra [deg], dec [deg], duration [s]) per case, from this suite's
# own solve; a change means the answer changed. Regenerate them only for an
# intended change in the dynamics or the solver.
REGRESSION = {
    ("two_chemical_tcms", "cannonball"): [
        (151.826168, -48.223318, 1800.000),
        (151.927684, -48.374402, 1195.541),
    ],
    ("long_low_thrust_tcm", "cannonball"): [
        (150.000000, -50.000000, 103680.000),
    ],
    ("long_low_thrust_tcm", "nplate"): [
        (152.231971, -50.308938, 103170.622),
    ],
    ("consecutive_low_thrust_burns", "cannonball"): [
        (149.939371, -49.881655, 36000.000),
        (149.984301, -49.962032, 36000.000),
        (150.034476, -50.063662, 36000.000),
        (150.087795, -50.184058, 28799.656),
    ],
    ("consecutive_low_thrust_burns", "nplate"): [
        (151.750955, -50.140220, 36000.000),
        (151.801572, -50.219126, 36000.000),
        (151.860168, -50.319068, 36000.000),
        (151.923972, -50.436538, 28172.620),
    ],
}
REGRESSION_TOL = {"ra": 1e-3, "dec": 1e-3, "duration": 1.0}   # deg, deg, s

# Finite-difference step (scaled) and the largest error allowed per Jacobian
# column, relative to that column's largest entry
FD_STEP, FD_RTOL = 1e-5, 1e-4


# --------------------#
# region    Helpers  #
# --------------------#
def _burns(scenario, which):
    thrust, mass_flow = SCENARIOS[scenario]["propulsion"]
    return [_burn(ra, dec, thrust, mass_flow, T0 + offset, duration)
            for ra, dec, offset, duration in SCENARIOS[scenario][which]]


def _spacecraft(srp):
    """The probe, with a cannonball or a two-plate model oriented by its CK."""
    if srp == "cannonball":
        return scb.Spacecraft(PROBE_NAME, PROBE_ID, scb.ArrayWUnits(PROBE_MASS_KG, kg),
                              scb.ArrayWUnits(PROBE_AREA_KM2, km**2), scb.ArrayWUnits(1.0, None))
    plates = scb.nPlateModel(plates_data={
        "names":          ["plus_x", "minus_x"],
        "areas":          [PROBE_AREA_KM2 / 2, PROBE_AREA_KM2 / 2],
        "ref coeffs":     [1.5, 1.5],
        "abs coeffs":     [0.33, 0.33],
        "dref coeffs":    [0.33, 0.33],
        "sref coeffs":    [0.34, 0.34],
        "normal vectors": [[1, 0, 0], [-1, 0, 0]],
        "types":          ["Fixed", "Fixed"],
        "ids":            [None, None],
    })
    return scb.Spacecraft(PROBE_NAME, PROBE_ID, scb.ArrayWUnits(PROBE_MASS_KG, kg),
                          scb.ArrayWUnits(PROBE_AREA_KM2, km**2), scb.ArrayWUnits(1.0, None),
                          n_plate_model=plates, attitudeMode="CK")


def _force_model(sc, srp, third_bodies, maneuver=None, json_dir=None):
    """A leg's force model; with json_dir, written to JSON and read back."""
    model = scb.ForceModelTranslation(
        primary_body=sc, third_bodies=third_bodies,
        cannonball_SRP=(srp == "cannonball"), nplate_SRP=(srp == "nplate"),
        finite_burn=maneuver is not None, maneuver=maneuver)
    if json_dir is None:
        return model
    path = model.save(json_dir / f"force_model_{len(list(json_dir.iterdir()))}.json")
    return scb.ForceModelTranslation.load(path, primary_body=sc)


def _grid(start, end, step):
    """Sample epochs from start to end, both included."""
    count = max(2, int(np.ceil((end - start) / step)) + 1)
    return scb.EpochArray(np.linspace(start, end, count), sys="TDB")


def _state(sc, origin, epoch=np.nan, x=None, extra=()):
    """A leg's state: the known state on the first leg, NaN after."""
    x = np.full(6, np.nan) if x is None else x
    components = [
        ("position", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(x[:3], km, ECLIPJ2000)),
        ("velocity", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(x[3:], km / sec, ECLIPJ2000)),
    ]
    return scb.StateArray(epoch=scb.EpochArray(np.atleast_1d(epoch), sys="TDB"), origin=origin,
                          state=scb.StateDefinition.from_components(components + list(extra)))


def _mission(sc, srp, burns, encounter, json_dir=None):
    """
    Coasts and burns about the Sun, then a Venus-centred leg from
    ORIGIN_SWITCH to the encounter epoch. Coast legs carry Venus as a third
    body; the Venus-centred leg carries the Sun.
    """
    sun = scb.CelestialBody.from_constants("SUN")
    venus = scb.CelestialBody.from_constants("VENUS")
    cruise_model = _force_model(sc, srp, ["VENUS"], json_dir=json_dir)
    flyby_model = _force_model(sc, srp, ["SUN"], json_dir=json_dir)

    def leg(state, start, end, step, model):
        return scb.Propagator(primary_body=sc, state_vector=state, tspan=_grid(start, end, step),
                              force_models=model, base_frame=ECLIPJ2000, display_progress=False)

    sequence = scb.MissionSequence("fbt")
    first_state = _state(sc, sun, T0, X0)
    time = T0
    for n, burn in enumerate(burns, start=1):
        start, end = float(burn.start_time.times.values), float(burn.end_time.times.values)
        if start > time:
            sequence.addLeg(f"coast_{n}", prop=leg(first_state or _state(sc, sun), time, start, COAST_STEP, cruise_model))
            first_state = None
        burn_state = _state(sc, sun, extra=[
            (f"u_vec{n}", 3, "estimated", "dynamic", sc, scb.ArrayWFrame(burn.get_u_vec(start), ECLIPJ2000)),
            (f"k_thrust{n}", 1, "estimated", "static", sc, scb.ArrayWFrame(scb.ArrayWUnits(1, None), None)),
        ])
        sequence.addFiniteBurn(f"FiniteBurn_{n}", prop=leg(
            burn_state, start, end, BURN_STEP, _force_model(sc, srp, ["VENUS"], burn, json_dir)))
        time = end
    sequence.addLeg("cruise", prop=leg(first_state or _state(sc, sun), time, ORIGIN_SWITCH, COAST_STEP, cruise_model))
    sequence.addLeg("venus_flyby", prop=leg(_state(sc, venus), ORIGIN_SWITCH, encounter, FLYBY_STEP, flyby_model))

    mission = scb.ScenarioSetup(sequence)
    mission.propagate(verbose=False)
    return mission


def _bplane(mission, epoch):
    """B.T [km], B.R [km] and r.v [km^2/s] about Venus at epoch."""
    state = StateOptObject(trajectory=mission, epoch=epoch, tol=None)
    cart = np.array([state.x, state.y, state.z, state.vx, state.vy, state.vz])
    bdott, bdotr = scb.Bplane.cart_to_bplane(cart, float(scb.constants.VENUS.GM.values))
    return {"bdott": float(bdott), "bdotr": float(bdotr), "rdotv": float(cart[:3] @ cart[3:])}


def _constraints(scenario):
    target = SCENARIOS[scenario]["target"]
    return [{
        "epoch":            scb.EpochArray(SCENARIOS[scenario]["encounter"], sys="TDB"),
        "targets":          {"bdott": scb.ArrayWUnits(target["bdott"], km),
                             "bdotr": scb.ArrayWUnits(target["bdotr"], km),
                             "rdotv": scb.ArrayWUnits(0.0, km**2 / sec)},
        "type":             "equal",
        "gm":               scb.constants.VENUS.GM,
        "acceptable_error": {"bdott": scb.ArrayWUnits(ACCEPTABLE_ERROR["bdott"], km),
                             "bdotr": scb.ArrayWUnits(ACCEPTABLE_ERROR["bdotr"], km),
                             "rdotv": scb.ArrayWUnits(ACCEPTABLE_ERROR["rdotv"], km**2 / sec)},
    }]


def _problem(scenario, sc, burns, mission):
    """The targeting problem and its IPOPT wrapper, as the tutorial builds them."""
    optimization_variables = SCENARIOS[scenario]["optimize"]
    decision_vector = DecisionVector(optimization_variables, burns)
    constraint_vector = ConstraintVector(_constraints(scenario), burns, mission)
    names, types = mission.mission_sequence.names, mission.mission_sequence.types
    burn_legs = [idx for idx, kind in enumerate(types) if kind == "Finite Burn"]
    problem = TrajectoryOptProblem(
        decision_vector, mission, burn_legs, sc, constraint_vector, burns,
        constraint_vector.constraints, decision_vector.decision_variables,
        list(constraint_vector.states_by_epoch.values()),
        [entry["maneuver"] for entry in optimization_variables],
        [names[idx] for idx in burn_legs])
    lb, ub = decision_vector.get_bounds()
    cl, cu = constraint_vector.get_bounds()
    nlp = cyipopt.Problem(n=decision_vector.get_n_vars(), m=constraint_vector.get_n_constraints(),
                          problem_obj=problem, lb=lb, ub=ub, cl=cl, cu=cu)
    for key, value in NLP_OPTIONS.items():
        nlp.add_option(key, value)
    return decision_vector, problem, nlp


def _burn_table(burns):
    """(ra [deg], dec [deg], duration [s]) per burn."""
    return [(float(b.ra.values), float(b.dec.values),
             float(b.end_time.times.values) - float(b.start_time.times.values)) for b in burns]


def _assert_on_target(bplane, scenario):
    target = dict(SCENARIOS[scenario]["target"], rdotv=0.0)
    for key, limit in ACCEPTABLE_ERROR.items():
        assert abs(bplane[key] - target[key]) <= limit, f"{key}: {bplane[key]} vs {target[key]} (limit {limit})"


# endregion Helpers #
# --------------------#


# --------------------#
# region    Fixtures #
# --------------------#
@pytest.fixture(scope="module")
def body_ck(tmp_path_factory):
    """A constant attitude CK for the probe body over the whole arc (n-plate SRP reads it)."""
    path = str(tmp_path_factory.mktemp("fbt_ck") / "probe_body.bc")
    epochs = list(np.linspace(T0 - DAY, T0 + 7 * DAY, 9))
    scb.SpiceManager.write_ck_type3(
        path, inst_id=BODY_CK_ID, ref_frame="J2000", sclk_id=PROBE_ID, et_list=epochs,
        quats=np.tile([1.0, 0.0, 0.0, 0.0], (len(epochs), 1)), avvs=np.zeros((len(epochs), 3)),
        segid="FBT PROBE BODY", make_intervals="single")
    yield
    scb.SpiceManager.unload_kernel_from_pool(path)


@pytest.fixture(scope="module", params=CASES, ids=[f"{s}-{srp}" for s, srp in CASES])
def solved(request, body_ck, tmp_path_factory):
    """The case solved from its guess, with force models read back from JSON."""
    scenario, srp = request.param
    sc = _spacecraft(srp)
    burns = _burns(scenario, "guess")
    json_dir = tmp_path_factory.mktemp(f"fbt_{scenario}_{srp}")
    mission = _mission(sc, srp, burns, SCENARIOS[scenario]["encounter"], json_dir)
    decision_vector, problem, nlp = _problem(scenario, sc, burns, mission)
    x0 = decision_vector.get_initial_guess()
    _, info = nlp.solve(x0)
    best = SolutionMV.best_record(problem)
    return {"scenario": scenario, "srp": srp, "sc": sc, "x0": x0, "info": info, "best": best,
            "problem": problem, "burns": decision_vector.unpack_solution(best["x"])}


# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
@pytest.mark.timeout(600)
class TestFiniteBurnTargeting:

    def test_solver_converges(self, solved):
        """IPOPT reports success (status 0, or 1: solved to an acceptable level)."""
        assert solved["info"]["status"] in (0, 1), solved["info"]["status_msg"]

    def test_solution_meets_the_target(self, solved):
        """The best iterate, re-propagated, meets B.T, B.R and r.v = 0 within the acceptable errors."""
        mission = solved["problem"].evaluate_x(solved["best"]["x"])
        _assert_on_target(_bplane(mission, SCENARIOS[solved["scenario"]]["encounter"]), solved["scenario"])

    def test_flying_the_solved_burns_meets_the_target(self, solved):
        """
        The solved burns, flown in a newly built mission whose force models are
        built directly (not read from JSON), meet the target: the solution is
        a property of the burns, not of the problem object.
        """
        scenario = solved["scenario"]
        mission = _mission(solved["sc"], solved["srp"], solved["burns"], SCENARIOS[scenario]["encounter"])
        _assert_on_target(_bplane(mission, SCENARIOS[scenario]["encounter"]), scenario)

    def test_jacobian_matches_finite_differences(self, solved):
        """
        The analytical constraint Jacobian at the guess agrees with central
        differences, column by column (one column per decision variable).
        """
        problem, x0 = solved["problem"], solved["x0"]
        rows, cols = problem.jacobianstructure()
        analytic = np.zeros((len(problem._constraints), len(x0)))
        for row, col, value in zip(rows, cols, problem.jacobian(x0)):
            analytic[row, col] = value
        numeric = np.column_stack(problem.finite_difference_check(x0, FD_STEP))
        column_error = np.max(np.abs(analytic - numeric), axis=0) / np.max(np.abs(numeric), axis=0)
        worst = int(np.argmax(column_error))
        assert column_error[worst] <= FD_RTOL, (
            f"column {worst} ({problem._decision_variables[worst].variable_name}): "
            f"relative error {column_error[worst]:.2e}")

    @pytest.mark.parametrize("solved", [("long_low_thrust_tcm", "cannonball")],
                             ids=["long_low_thrust_tcm-cannonball"], indirect=True)
    def test_square_problem_recovers_the_true_burn(self, solved):
        """
        With as many decision variables as constraints (ra, dec, end time
        against B.T, B.R, r.v) and the dynamics the target was made with, the
        solution is unique: the solver must find the true burn.
        """
        (ra, dec, _, duration), = SCENARIOS["long_low_thrust_tcm"]["truth"]
        (got_ra, got_dec, got_duration), = _burn_table(solved["burns"])
        assert got_ra == pytest.approx(ra, abs=1e-6)
        assert got_dec == pytest.approx(dec, abs=1e-6)
        assert got_duration == pytest.approx(duration, abs=1e-3)

    def test_solution_is_unchanged(self, solved):
        """The solved burns match the stored regression values."""
        expected = REGRESSION[(solved["scenario"], solved["srp"])]
        for n, (got, want) in enumerate(zip(_burn_table(solved["burns"]), expected), start=1):
            for key, g, w in zip(("ra", "dec", "duration"), got, want):
                assert abs(g - w) <= REGRESSION_TOL[key], f"burn {n} {key}: {g} vs {w}"


# endregion Tests #
# --------------#
