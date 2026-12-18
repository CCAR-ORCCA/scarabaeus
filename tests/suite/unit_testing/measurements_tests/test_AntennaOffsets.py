# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
"""Spacecraft antenna phase-center offset and station antenna axis offset.

Both enter the light time of the real radiometric models only. The forward
model is checked against geometry built here -- a spacecraft ephemeris
displaced by the rotated offset, the AZ-EL elevation from the reference
ellipsoid -- and the analytical partials against differences of that forward
model. The kernels are written by the fixture, so the numbers do not depend on
any delivery.
"""
import numpy as np
import pytest
import spiceypy as spice
import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, sec, m = scb.Units.get_units(["km", "sec", "m"])
J2000, ITRF = scb.Frame("J2000"), scb.Frame("ITRF93")
ET = 1.e6
C_KM_S = 299792.458
P1 = np.array([4300., 3200., 3000.])
P2 = np.array([-3800., 2700., 4200.])
SC_POSITION = np.array([25000., 12000., 28000.])
SC_VELOCITY = np.array([.15, .08, -.05])
SPK_TIMES = ET + np.linspace(-1e5, 1e5, 9)
# Spacecraft-fixed to J2000. Not symmetric, so using C for its transpose shows.
C_BODY = spice.eul2m(0.3, -0.7, 1.1, 3, 1, 3).T
PCO = np.array([0.0021, -0.0013, 0.0034])      # km, a few metres
AXIS_OFFSET = 0.0067                            # km, a DSN 34 m dish
# Float spacing of a solar-system-barycentric position near 1 AU, as light
# time [s]: the noise of one light-time endpoint in the barycentric solution
# (see Measurement.station_eps_defaults). A round trip has two legs of two
# endpoints each.
ENDPOINT_NOISE = np.spacing(1.5e8) / C_KM_S
RTLT_NOISE = 4 * ENDPOINT_NOISE
# The fixture's RU, uplink frequency, M2 and count time (real_aux)
RU, F_UPLINK, TURN_RATIO, COUNT_TIME = 1., 8e9, 1.1, 60.
# An RTLT error is RU f [RU] of range, and M2 f / Tc [Hz] at each end of a count.
NOISE = {"SequentialRangingReal": RU * F_UPLINK * RTLT_NOISE,
         "DopplerReal": 2 * TURN_RATIO * F_UPLINK * RTLT_NOISE / COUNT_TIME}


@pytest.fixture(scope="module", autouse=True)
def setup(tmp_path_factory):
    spice.kclear()
    spice.furnsh("tests/test_data/kernels/lsk/naif0012.tls")
    spice.furnsh("tests/test_data/kernels/pck/pck00010.tpc")
    tmp = tmp_path_factory.mktemp("antenna_geometry")
    scb.BodyOrientation.earth_eop(1e-6, 2e-6, 32.).write_pck(tmp/"earth.bpc", ET-1e5, ET+1e5)
    spice.furnsh(str(tmp/"earth.bpc"))
    path = tmp/"states.bsp"
    h = spice.spkopn(str(path), "independent test geometry", 0)
    def segment(sid, origin, frame, p, v=(0, 0, 0)):
        states = np.array([np.r_[np.array(p)+np.array(v)*(t-ET), v] for t in SPK_TIMES])
        spice.spkw09(h, sid, origin, frame, SPK_TIMES[0], SPK_TIMES[-1], str(sid), 3,
                     len(SPK_TIMES), states, SPK_TIMES)
    segment(399, 0, "J2000", [1.5e8, 0, 0], [0, 30, 0])
    segment(3, 399, "J2000", [3000, 0, 0])
    # The barycentres are the default relativistic light-time bodies.
    for sid, p in [(10,[0,0,0]),(301,[1.504e8,1e5,0]),(499,[2e8,1e8,0]),
                   (599,[5e8,2e8,1e7]),(699,[1e9,1e8,3e7]),
                   (4,[2e8,1e8,0]),(5,[5e8,2e8,1e7]),(6,[1e9,1e8,3e7])]:
        segment(sid, 0, "J2000", p)
    segment(399014, 399, "ITRF93", P1)
    segment(399065, 399, "ITRF93", P2)
    segment(-1001, 399, "J2000", SC_POSITION, SC_VELOCITY)
    spice.spkcls(h)
    spice.furnsh(str(path))
    yield
    spice.kclear()


def spacecraft(*antennas, attitude=True):
    antennas = antennas or (scb.Antenna("radio", turn_ratio=1.1, spice_id=-1001),)
    target = scb.Spacecraft("OFFSET_SC", -1001, instrument_list=list(antennas))
    if attitude:
        target.attitudeMode = "inertialFixedAttitude"
        target.fixedInertialAttitude = C_BODY.copy()
    return target


def station(**kwargs):
    return scb.GroundStation("OFFSET_GS1", 399014, **kwargs)


def real_aux(epochs):
    _, days, _ = scb.SpiceManager.et2YDS(epochs.times.values)
    day = float(np.atleast_1d(days)[0]); n = epochs.size
    aux = {key: [0.]*n for key in ('rcv_time_tag_delay', 'transmit_time_tag_delay', 'ul_stn_cal',
                                   'dl_stn_cal', 'ul_zheight_corr', 'dl_zheight_corr')}
    aux.update(scft_transpd_delay=0., scft_transpd_delay_s=0., RU=[1.]*n, M=[1e20]*n,
               M2_num=[11.]*n, M2_den=[10.]*n, Tc=[60.]*n, ul_freq=[8e9]*n,
               ramp_sec=[0., 86400.], ramp_day=[day, day], ramp_freq=[8e9, 8e9],
               ramp_rate=[0., 0.], ramp_type=[1, 1])
    return aux


EPOCHS = scb.EpochArray([ET+314.7, ET+2711.3], sys="TDB")


def model(kind, gs, state=(), frame="barycentric", fd=False, **kwargs):
    return getattr(scb, kind)("offset test", gs, state_definition=list(state),
                              aux=getattr(scb, kind).AUX_CLASS.from_dict(real_aux(EPOCHS)),
                              light_time_frame=frame,
                              partials_method="fd" if fd else "analytical", **kwargs)


def observe(meas, target):
    return np.asarray(meas.computed_measurements(target, EPOCHS, frame=J2000)[-1]
                      .quantity.values, dtype=float).ravel()


def pco_entry(owner, value=PCO, unit=km):
    value = None if value is None else scb.ArrayWFrame(np.array(value, dtype=float), unit, None)
    return ("antenna_phase_center_offset", 3, "estimated", "parameter", owner, value)


def axis_entry(owner, value=AXIS_OFFSET, unit=km):
    value = None if value is None else scb.ArrayWFrame(np.array([value]), unit, None)
    return ("gs_axis_offset_GS1", 1, "estimated", "parameter", owner, value)


def displaced_spacecraft(tmp_path, offset):
    """An SPK that moves the spacecraft by a constant J2000 offset."""
    path = tmp_path/"displaced.bsp"
    h = spice.spkopn(str(path), "displaced spacecraft", 0)
    states = np.array([np.r_[SC_POSITION+offset+SC_VELOCITY*(t-ET), SC_VELOCITY]
                       for t in SPK_TIMES])
    spice.spkw09(h, -1001, 399, "J2000", SPK_TIMES[0], SPK_TIMES[-1], "displaced", 3,
                 len(SPK_TIMES), states, SPK_TIMES)
    spice.spkcls(h)
    return str(path)


KINDS = ["SequentialRangingReal", "DopplerReal"]
FRAMES = ["barycentric", "geocentric"]


# --------------------------------------------------------------------------- #
# Phase-center offset: the forward model                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("estimated", [False, True])
def test_phase_center_offset_is_a_displaced_spacecraft_ephemeris(kind, frame, estimated, tmp_path):
    """The offset moves the light-time endpoint by exactly C p_b.

    Under a fixed inertial attitude C p_b is a constant J2000 vector, so an
    ephemeris shifted by it is the same light path, up to the float noise of
    the two solutions. The estimated value, in metres, replaces a different
    nominal one.
    """
    gs = station()
    if estimated:
        target = spacecraft(scb.Antenna("radio", turn_ratio=1.1, spice_id=-1001,
                                        phase_center_offset=-3 * PCO))
        state = [pco_entry(target, PCO * 1e3, m)]
    else:
        target = spacecraft(scb.Antenna("radio", turn_ratio=1.1, spice_id=-1001,
                                        phase_center_offset=PCO))
        state = []
    with_offset = observe(model(kind, gs, state, frame), target)
    path = displaced_spacecraft(tmp_path, C_BODY @ PCO)
    spice.furnsh(path)
    try:
        shifted = observe(model(kind, gs, (), frame), spacecraft())
    finally:
        spice.unload(path)
    plain = observe(model(kind, gs, (), frame), spacecraft())
    noise = 2 * NOISE[kind]              # two independent solutions
    # The comparison discriminates only if ignoring the offset would fail it.
    # SR sees ~1e2 RU; Doppler sees only the LOS turn over a count, ~1e-3 Hz.
    assert np.all(np.abs(shifted - plain) > noise)
    np.testing.assert_allclose(with_offset, shifted, rtol=0, atol=noise)


@pytest.mark.parametrize("kind", KINDS)
def test_unset_offsets_leave_the_light_time_alone(kind):
    """No offset, a zero one or a zero-valued state entry change nothing, and
    never read the attitude: the spacecraft here has none."""
    gs = station(mount_type="AZ-EL")
    reference = observe(model(kind, station()), spacecraft(attitude=False))
    zero = spacecraft(scb.Antenna("radio", turn_ratio=1.1, spice_id=-1001,
                                  phase_center_offset=np.zeros(3)), attitude=False)
    gs_zero = station(mount_type="AZ-EL", axis_offset=0.)
    for meas, target in [(model(kind, gs), spacecraft(attitude=False)),
                         (model(kind, gs_zero), zero),
                         (model(kind, gs_zero, [pco_entry(zero, np.zeros(3)),
                                                axis_entry(gs_zero, 0.)]), zero)]:
        np.testing.assert_array_equal(observe(meas, target), reference)
        assert meas._antenna_offset_function(target) is None
        assert meas._axis_offset_solver_argument(meas.instrument) is None


def test_unvalued_entry_starts_from_the_nominal_offset():
    """An entry without a value reads the antenna's nominal, scaled per km."""
    target = spacecraft(scb.Antenna("radio", turn_ratio=1.1, spice_id=-1001,
                                    phase_center_offset=PCO))
    meas = model("SequentialRangingReal", station(), [pco_entry(target, None)])
    name, offset, scale = meas._antenna_phase_center_offset(target)
    assert name == "antenna_phase_center_offset"
    np.testing.assert_array_equal(offset, PCO)
    np.testing.assert_array_equal(scale, np.ones(3))
    nominal = observe(model("SequentialRangingReal", station()), target)
    np.testing.assert_array_equal(observe(meas, target), nominal)
    bare = spacecraft()
    assert model("SequentialRangingReal", station(), [pco_entry(bare, None)]) \
        ._antenna_phase_center_offset(bare)[1].tolist() == [0., 0., 0.]


# --------------------------------------------------------------------------- #
# Phase-center offset: the partials                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("frame", FRAMES)
def test_phase_center_offset_partials_match_finite_differences(kind, frame):
    """The analytical row equals central differences of the forward model,
    in the declared unit (metres here) of the entry."""
    gs = station()
    target = spacecraft()
    state = [pco_entry(target, PCO * 1e3, m)]
    H = np.asarray(model(kind, gs, state, frame).compute_partials(target, EPOCHS, J2000))
    H_fd = np.asarray(model(kind, gs, state, frame, fd=True).compute_partials(target, EPOCHS, J2000))
    assert H.shape == (2, 3) and np.all(np.abs(H) > 0)
    np.testing.assert_allclose(H, H_fd, rtol=1e-4,
                               atol=1e-6 * np.abs(H_fd).max())


def test_phase_center_offset_partial_is_the_position_partial_rotated():
    """∂ρ/∂p_b = ∂ρ/∂r C: pins the body-to-inertial direction of C."""
    gs = station()
    target = spacecraft()
    state = [("position", 3, "estimated", "dynamic", target,
              scb.ArrayWFrame(np.zeros(3), km, J2000)),
             pco_entry(target)]
    H = np.asarray(model("SequentialRangingReal", gs, state).compute_partials(target, EPOCHS, J2000))
    np.testing.assert_allclose(H[:, 3:6], H[:, :3] @ C_BODY, rtol=1e-10)
    assert not np.allclose(H[:, 3:6], H[:, :3] @ C_BODY.T, rtol=1e-3)


@pytest.mark.parametrize("kind", ["RangeIdeal", "DopplerIdeal"])
def test_ideal_models_stay_at_the_center_of_mass(kind):
    """The geometric models ignore both offsets: their columns are zero."""
    gs = station(mount_type="AZ-EL", axis_offset=AXIS_OFFSET)
    target = spacecraft(scb.Antenna("radio", turn_ratio=1.1, spice_id=-1001,
                                    phase_center_offset=PCO))
    state = [("position", 3, "estimated", "dynamic", target,
              scb.ArrayWFrame(np.zeros(3), km, J2000)),
             pco_entry(target), axis_entry(gs)]
    options = dict(name="ideal", state_definition=state)
    if kind == "RangeIdeal":
        meas = scb.RangeIdeal(instrument=gs, sigma=scb.ArrayWUnits(.001, km), **options)
    else:
        meas = scb.DopplerIdeal(instrument=gs, antenna_name="radio",
                                doppler_transmit_frequency=scb.ArrayWUnits(8e9, 1/sec),
                                sigma=scb.ArrayWUnits(.01, 1/sec), **options)
    H = np.asarray(meas.compute_partials(target, EPOCHS, J2000))
    assert H.shape == (2, 7) and np.all(np.abs(H[:, :3]).sum(axis=1) > 0)
    np.testing.assert_array_equal(H[:, 3:], 0.)


def test_another_spacecraft_offset_has_no_partial():
    gs = station()
    target, other = spacecraft(), scb.Spacecraft("OTHER_SC", -1002)
    state = [pco_entry(other)]
    H = np.asarray(model("SequentialRangingReal", gs, state).compute_partials(target, EPOCHS, J2000))
    np.testing.assert_array_equal(H, 0.)


# --------------------------------------------------------------------------- #
# Phase-center offset: which antenna                                           #
# --------------------------------------------------------------------------- #
def test_the_named_antenna_is_the_one_tracked():
    hga = scb.Antenna("OFFSET_HGA", spice_id=-1001, phase_center_offset=PCO)
    lga = scb.Antenna("OFFSET_LGA", spice_id=-1001, phase_center_offset=-PCO)
    target = spacecraft(hga, lga)
    meas = model("SequentialRangingReal", station())
    with pytest.raises(scb.Measurement.AntennaOffsetError, match="antenna_name"):
        meas._antenna_phase_center_offset(target)
    meas.antenna_name = "OFFSET_LGA"
    np.testing.assert_array_equal(meas._antenna_phase_center_offset(target)[1], -PCO)
    meas.antenna_name = "OFFSET_MGA"
    with pytest.raises(scb.Measurement.AntennaOffsetError, match="OFFSET_MGA"):
        meas._antenna_phase_center_offset(target)
    with pytest.raises(TypeError):
        meas.antenna_name = 3


def test_one_antenna_with_an_offset_needs_no_name():
    target = spacecraft(scb.Antenna("OFFSET_PLAIN", spice_id=-1001),
                        scb.Antenna("OFFSET_HGA", spice_id=-1001, phase_center_offset=PCO))
    np.testing.assert_array_equal(
        model("SequentialRangingReal", station())._antenna_phase_center_offset(target)[1], PCO)


def test_an_offset_without_an_attitude_is_refused():
    target = spacecraft(scb.Antenna("radio", spice_id=-1001, phase_center_offset=PCO),
                        attitude=False)
    with pytest.raises(RuntimeError, match="InvalidAttitudeModeError") as failure:
        observe(model("SequentialRangingReal", station()), target)
    assert isinstance(failure.value.__cause__, scb.DynamicalUtils.InvalidAttitudeModeError)


# --------------------------------------------------------------------------- #
# Axis offset: the forward model                                               #
# --------------------------------------------------------------------------- #
def elevation_cosine(et):
    """cos E of the spacecraft from the AZ-EL station, built from the ellipsoid normal."""
    radii = spice.bodvrd("399", "RADII", 3)[1]
    normal = spice.surfnm(*radii, spice.nearpt(P1, *radii)[0])
    up = spice.pxform("ITRF93", "J2000", et) @ normal
    los = spice.spkezr("-1001", et, "J2000", "NONE", "399")[0][:3] \
        - spice.pxform("ITRF93", "J2000", et) @ P1
    los /= np.linalg.norm(los)
    return np.sqrt(1. - (los @ up)**2)


@pytest.mark.parametrize("frame", FRAMES)
def test_az_el_axis_offset_shortens_the_light_time_by_b_cos_elevation(frame):
    """Δτ = -(b/c)(cos E3 + cos E1) for an AZ-EL mount (Moyer 2000, ch. 10).

    The two ends are 0.3 s apart and the ray is aberrated by β ~ 1e-4, so the
    reference uses one elevation and a 1e-3 relative tolerance.
    """
    target = spacecraft()
    plain = model("SequentialRangingReal", station(mount_type="AZ-EL"), (), frame)
    offset = model("SequentialRangingReal", station(mount_type="az-el", axis_offset=AXIS_OFFSET),
                   (), frame)
    observe(plain, target), observe(offset, target)
    delta = np.asarray(offset._last_rtlt) - np.asarray(plain._last_rtlt)
    expected = np.array([-2 * AXIS_OFFSET / C_KM_S * elevation_cosine(et)
                         for et in EPOCHS.times.values])
    np.testing.assert_allclose(delta, expected, rtol=1e-3)


def test_an_axis_offset_needs_a_mount():
    meas = model("SequentialRangingReal", station(axis_offset=AXIS_OFFSET))
    with pytest.raises(scb.Measurement.AntennaOffsetError, match="mount_type"):
        observe(meas, spacecraft())
    gs = station()
    with pytest.raises(scb.Measurement.AntennaOffsetError, match="mount_type"):
        model("SequentialRangingReal", gs, [axis_entry(gs, None)])._axis_offset(gs)


def test_axis_offset_factor_is_the_sine_in_the_station_rest_frame():
    """At rest the factor is sin of the ray-to-axis angle; moving, the ray is
    the Lorentz-aberrated one, still unit, and first order in β."""
    rng = np.random.default_rng(7)
    k, a = rng.normal(size=3), rng.normal(size=3)
    k /= np.linalg.norm(k); a /= np.linalg.norm(a)
    factor = scb.Measurement._axis_offset_factor
    assert factor(k, a, np.zeros(3), C_KM_S) == pytest.approx(np.sqrt(1 - (k @ a)**2), rel=1e-14)
    v = np.array([20., -15., 9.])
    beta = v / C_KM_S
    k_first = k - beta + (k @ beta) * k
    k_first /= np.linalg.norm(k_first)
    assert factor(k, a, v, C_KM_S) == pytest.approx(np.linalg.norm(np.cross(k_first, a)), rel=1e-7)
    assert abs(factor(k, a, v, C_KM_S) - factor(k, a, np.zeros(3), C_KM_S)) > 1e-6


# --------------------------------------------------------------------------- #
# Axis offset: the partials                                                    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("mount", ["AZ-EL", "HA-DEC", "X-Y-E"])
def test_axis_offset_partials_match_finite_differences(kind, frame, mount):
    gs = station(mount_type=mount)
    state = [axis_entry(gs, AXIS_OFFSET * 1e3, m)]
    target = spacecraft()
    H = np.asarray(model(kind, gs, state, frame).compute_partials(target, EPOCHS, J2000))
    H_fd = np.asarray(model(kind, gs, state, frame, fd=True).compute_partials(target, EPOCHS, J2000))
    assert H.shape == (2, 1) and np.all(np.abs(H) > 0)
    np.testing.assert_allclose(H, H_fd, rtol=1e-4, atol=1e-6 * np.abs(H_fd).max())


def test_another_station_axis_offset_has_no_partial():
    gs, other = station(mount_type="AZ-EL"), scb.GroundStation("OTHER_GS", 399065,
                                                              mount_type="AZ-EL")
    H = np.asarray(model("SequentialRangingReal", gs, [axis_entry(other)])
                   .compute_partials(spacecraft(), EPOCHS, J2000))
    np.testing.assert_array_equal(H, 0.)


# --------------------------------------------------------------------------- #
# Ground station mount                                                         #
# --------------------------------------------------------------------------- #
def test_mount_and_axis_offset_are_validated():
    gs = station(mount_type="ha-dec", axis_offset=scb.ArrayWUnits(6.7, m))
    assert gs.mount_type == "HA-DEC"
    assert float(gs.axis_offset.values) == pytest.approx(AXIS_OFFSET)
    with pytest.raises(ValueError):
        gs.mount_type = "ALT-AZ"
    for bad in (-1e-3, np.nan, [1e-3, 2e-3]):
        with pytest.raises(ValueError):
            gs.axis_offset = bad
    gs.axis_offset = None
    assert gs.axis_offset is None
    with pytest.raises(ValueError, match="mount_type"):
        station().antenna_axis(ET)


def test_antenna_axes_follow_the_ellipsoid():
    radii = spice.bodvrd("399", "RADII", 3)[1]
    up = spice.surfnm(*radii, spice.nearpt(P1, *radii)[0])
    axes = {mount: station(mount_type=mount).antenna_axis(ET) for mount in scb.GroundStation.MOUNT_TYPES}
    np.testing.assert_allclose(axes["AZ-EL"], up, atol=1e-12)
    np.testing.assert_array_equal(axes["HA-DEC"], [0., 0., 1.])
    for mount in ("X-Y-N", "X-Y-E"):
        assert np.linalg.norm(axes[mount]) == pytest.approx(1.)
        assert axes[mount] @ up == pytest.approx(0., abs=1e-12)
    assert axes["X-Y-E"][2] == 0. and axes["X-Y-N"][2] > 0.
    np.testing.assert_allclose(station(mount_type="AZ-EL").antenna_axis(ET, "J2000"),
                               spice.pxform("ITRF93", "J2000", ET) @ up, atol=1e-12)
