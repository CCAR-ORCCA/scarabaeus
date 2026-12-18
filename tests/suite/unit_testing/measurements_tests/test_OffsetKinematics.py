# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
"""Motion of a spacecraft-fixed offset: its velocity and its state dependence.

A point fixed in the spacecraft body, :math:`\\mathbf{e} = C(t)\\,\\mathbf{p}_b`,
moves with the attitude: :math:`\\dot{\\mathbf{e}} = \\dot{C}\\,\\mathbf{p}_b`
is checked against a time difference of :math:`C(t)\\,\\mathbf{p}_b` for each
attitude mode, and the dependence of a ``nadirPointingSun`` attitude on the
spacecraft state against a difference over that state, both on their own and
inside the partials of the real radiometric models. The kernels are written by
the fixture: a spacecraft on a circular Earth orbit, and a C-kernel spinning
it about a fixed axis at a known rate.
"""
import numpy as np
import pytest
import spiceypy as spice
import scarabaeus as scb


pytestmark = pytest.mark.skip(reason = 'SKIPPING WHOLE THING FOR NOW')

km, sec = scb.Units.get_units(["km", "sec"])
J2000 = scb.Frame("J2000")
ET = 1.e6
GM_EARTH = 398600.4418
SC_ID, SC_NAME = -1003, "KINEMATICS_SC"
# Circular orbit about the Earth, in an inclined plane spanned by U and W
ORBIT_RADIUS = 12000.                                   # km
MEAN_MOTION = np.sqrt(GM_EARTH / ORBIT_RADIUS**3)       # rad/s
_NORMAL = np.array([.3, -.4, .87]) / np.linalg.norm([.3, -.4, .87])
ORBIT_U = np.cross(_NORMAL, [1., 0., 0.]) / np.linalg.norm(np.cross(_NORMAL, [1., 0., 0.]))
ORBIT_W = np.cross(_NORMAL, ORBIT_U)
ORBIT_TIMES = ET + np.arange(-1000., 4000. + 1., 10.)
SPK_TIMES = ET + np.linspace(-1e5, 1e5, 9)
# C-kernel attitude: C(t) = R(SPIN_AXIS, SPIN_RATE (t - ET)) C_BODY, spacecraft-fixed to J2000
SPIN_AXIS = np.array([.3, .5, -.8]) / np.linalg.norm([.3, .5, -.8])
SPIN_RATE = 1e-3                                        # rad/s
C_BODY = np.ascontiguousarray(spice.eul2m(.3, -.7, 1.1, 3, 1, 3).T)
PCO = np.array([.0072, -.0051, .0083])                  # km, about 12 m
P1 = np.array([4300., 3200., 3000.])                    # station, ITRF93 km
EPOCHS = scb.EpochArray([ET + 314.7, ET + 2711.3], sys="TDB")
FRAMES = ["J2000", "ITRF93"]


def orbit_state(t):
    """Earth-relative J2000 state of the spacecraft [km, km/s]."""
    theta = MEAN_MOTION * (t - ET)
    position = ORBIT_RADIUS * (np.cos(theta) * ORBIT_U + np.sin(theta) * ORBIT_W)
    velocity = ORBIT_RADIUS * MEAN_MOTION * (-np.sin(theta) * ORBIT_U + np.cos(theta) * ORBIT_W)
    return np.r_[position, velocity]


def ck_rotation(t):
    """Spacecraft-fixed to J2000 rotation the C-kernel holds."""
    return spice.axisar(SPIN_AXIS, SPIN_RATE * (t - ET)) @ C_BODY


@pytest.fixture(scope="module", autouse=True)
def setup(tmp_path_factory):
    spice.kclear()
    spice.furnsh("tests/test_data/kernels/lsk/naif0012.tls")
    spice.furnsh("tests/test_data/kernels/pck/pck00010.tpc")
    tmp = tmp_path_factory.mktemp("offset_kinematics")
    scb.BodyOrientation.earth_eop(1e-6, 2e-6, 32.).write_pck(tmp/"earth.bpc", ET-1e5, ET+1e5)
    spice.furnsh(str(tmp/"earth.bpc"))
    # Ephemerides: the Earth moving about a Sun at rest, the barycentres the
    # relativistic light time reads, a station and the spacecraft
    path = tmp/"states.bsp"
    h = spice.spkopn(str(path), "offset kinematics", 0)
    def segment(sid, origin, frame, p, v=(0, 0, 0)):
        states = np.array([np.r_[np.array(p)+np.array(v)*(t-ET), v] for t in SPK_TIMES])
        spice.spkw09(h, sid, origin, frame, SPK_TIMES[0], SPK_TIMES[-1], str(sid), 3,
                     len(SPK_TIMES), states, SPK_TIMES)
    segment(399, 0, "J2000", [1.5e8, 0, 0], [0, 30, 0])
    segment(3, 399, "J2000", [3000, 0, 0])
    for sid, p in [(10,[0,0,0]),(301,[1.504e8,1e5,0]),(499,[2e8,1e8,0]),
                   (599,[5e8,2e8,1e7]),(699,[1e9,1e8,3e7]),
                   (4,[2e8,1e8,0]),(5,[5e8,2e8,1e7]),(6,[1e9,1e8,3e7])]:
        segment(sid, 0, "J2000", p)
    segment(399014, 399, "ITRF93", P1)
    orbit = np.array([orbit_state(t) for t in ORBIT_TIMES])
    spice.spkw09(h, SC_ID, 399, "J2000", ORBIT_TIMES[0], ORBIT_TIMES[-1], "orbit", 7,
                 len(ORBIT_TIMES), orbit, ORBIT_TIMES)
    spice.spkcls(h)
    spice.furnsh(str(path))
    # Spacecraft clock: one tick of the first field per TDB second from J2000
    sclk = tmp/"clock.tsc"
    n = -SC_ID
    sclk.write_text("\\begindata\n"
                    f"SCLK_KERNEL_ID = ( @2000-01-01/00:00 )\n"
                    f"SCLK_DATA_TYPE_{n} = ( 1 )\nSCLK01_TIME_SYSTEM_{n} = ( 1 )\n"
                    f"SCLK01_N_FIELDS_{n} = ( 2 )\nSCLK01_MODULI_{n} = ( 4294967296 65536 )\n"
                    f"SCLK01_OFFSETS_{n} = ( 0 0 )\nSCLK01_OUTPUT_DELIM_{n} = ( 1 )\n"
                    f"SCLK_PARTITION_START_{n} = ( 0.0 )\n"
                    f"SCLK_PARTITION_END_{n} = ( 2.8147497671065E+14 )\n"
                    f"SCLK01_COEFFICIENTS_{n} = ( 0.0 0.0 1.0 )\n\\begintext\n")
    spice.furnsh(str(sclk))
    # C-kernel: the spin about SPIN_AXIS, with its angular velocity in J2000
    ck = tmp/"spin.bc"
    h = spice.ckopn(str(ck), "offset kinematics", 0)
    ticks = np.array([spice.sce2c(SC_ID, t) for t in ORBIT_TIMES])
    quats = np.array([spice.m2q(np.ascontiguousarray(ck_rotation(t).T)) for t in ORBIT_TIMES])
    rates = np.tile(SPIN_RATE * SPIN_AXIS, (len(ORBIT_TIMES), 1))
    spice.ckw03(h, ticks[0], ticks[-1], SC_ID * 1000, "J2000", True, "spin", len(ticks),
                ticks, quats, rates, 1, [ticks[0]])
    spice.ckcls(h)
    spice.furnsh(str(ck))
    yield
    spice.kclear()


def spacecraft(mode, pco=PCO):
    antenna = scb.Antenna("KINEMATICS_RADIO", turn_ratio=1.1, spice_id=SC_ID, phase_center_offset=pco)
    target = scb.Spacecraft(SC_NAME, SC_ID, instrument_list=[antenna])
    target.attitudeMode = mode
    if mode == "inertialFixedAttitude":
        target.fixedInertialAttitude = C_BODY.copy()
    return target


def station():
    return scb.GroundStation("KINEMATICS_GS", 399014)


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


def model(kind, state=(), partials="analytical", **kwargs):
    return getattr(scb, kind)("kinematics test", station(), state_definition=list(state),
                              aux=getattr(scb, kind).AUX_CLASS.from_dict(real_aux(EPOCHS)),
                              light_time_frame="geocentric", partials_method=partials, **kwargs)


def state_of(target):
    return [("position", 3, "estimated", "dynamic", target,
             scb.ArrayWFrame(np.zeros(3), km, J2000)),
            ("velocity", 3, "estimated", "dynamic", target,
             scb.ArrayWFrame(np.zeros(3), km/sec, J2000))]


def observe(meas, target, **eps):
    eps = {key: scb.ArrayWUnits(value, km if key in ("dx", "dy", "dz") else km/sec)
           for key, value in eps.items()}
    return np.asarray(meas.computed_measurements(target, EPOCHS, frame=J2000, noisy=False,
                                                 eps_override=eps or None)[-1]
                      .quantity.values, dtype=float).ravel()


def central_difference(function, size, step):
    """Columns of the central difference of ``function`` over a ``size``-vector."""
    columns = []
    for k in range(size):
        delta = np.zeros(size)
        delta[k] = step
        columns.append((np.asarray(function(delta)) - np.asarray(function(-delta))) / (2 * step))
    return np.stack(columns, axis=-1)


def assert_block(actual, expected, rtol):
    """Relative to the block's largest entry, so near-zero entries do not set the bar."""
    np.testing.assert_allclose(actual, expected, rtol=rtol,
                               atol=rtol * np.max(np.abs(expected)))


# --------------------------------------------------------------------------- #
# The offset point and its velocity                                            #
# --------------------------------------------------------------------------- #
def test_ck_pointing_is_the_body_to_inertial_rotation():
    """C p_b with C the transpose of the C-kernel's inertial-to-body matrix."""
    target, meas = spacecraft("CK"), model("SequentialRangingReal")
    t = ET + 314.7
    np.testing.assert_allclose(meas._antenna_offset_state(target, t) @ PCO,
                               ck_rotation(t) @ PCO, rtol=1e-12, atol=1e-15)
    assert not np.allclose(meas._antenna_offset_state(target, t) @ PCO,
                           ck_rotation(t).T @ PCO, rtol=1e-3)


@pytest.mark.parametrize("mode", ["CK", "inertialFixedAttitude", "nadirPointingSun"])
@pytest.mark.parametrize("frame", FRAMES)
def test_offset_velocity_is_the_rate_of_the_rotated_offset(mode, frame):
    """[C p_b; Ċ p_b] against a central difference of C(t) p_b over 1 s.

    The difference is off by (h ω)²/6 of the rate, 2e-7 for the 1e-3 rad/s
    spin; the nadir attitude turns at most at the orbit's 5e-4 rad/s.
    ITRF93 adds the Earth's rotation, which sxform carries: a fixed attitude
    moves there too.
    """
    target, meas = spacecraft(mode), model("SequentialRangingReal")
    for t in (ET + 314.7, ET + 2711.3):
        kinematics = meas._offset_kinematics(target, t, PCO, frame)
        np.testing.assert_allclose(kinematics[:3], meas._antenna_offset_state(target, t, frame) @ PCO,
                                   rtol=1e-14, atol=1e-17)
        rate = central_difference(
            lambda dt: meas._antenna_offset_state(target, t + dt[0], frame) @ PCO, 1, 1.)[:, 0]
        if mode == "inertialFixedAttitude" and frame == "J2000":
            np.testing.assert_array_equal(kinematics[3:], 0.)
            np.testing.assert_allclose(rate, 0., atol=1e-17)
        else:
            assert_block(kinematics[3:], rate, 1e-6)


def test_nadir_rate_reads_both_position_and_velocity():
    """ė = J_r v + J_v a: without the position term the rate is 0.2 % off.

    The Sun-relative velocity, ~30 km/s, turns the Sun direction by v/r; the
    orbital acceleration turns the velocity direction by a/v.
    """
    target, meas = spacecraft("nadirPointingSun"), model("SequentialRangingReal")
    t = ET + 314.7
    jacobian = meas._offset_state_jacobian(target, t, PCO)
    sun = meas._sun_relative_state(target, t)
    rate = meas._offset_kinematics(target, t, PCO)[3:]
    position_term = jacobian[:, :3] @ sun[3:]
    assert np.linalg.norm(position_term) > 1e-3 * np.linalg.norm(rate)
    exact = central_difference(
        lambda dt: meas._antenna_offset_state(target, t + dt[0]) @ PCO, 1, 1.)[:, 0]
    # The full rate meets the difference to 1e-6, the velocity term alone does not
    assert np.linalg.norm(rate - exact) < 1e-6 * np.linalg.norm(exact)
    assert np.linalg.norm(rate - position_term - exact) > 1e-3 * np.linalg.norm(exact)


@pytest.mark.parametrize("frame", FRAMES)
def test_nadir_offset_jacobian_is_the_derivative_by_the_state(frame):
    """∂(C p_b)/∂[r; v] in ``frame`` against a central difference over a state shift.

    The shift is applied in ``frame`` and carried to J2000 by sxform, so the
    ITRF93 Jacobian is the one of the ITRF93 state.
    """
    target, meas = spacecraft("nadirPointingSun"), model("SequentialRangingReal")
    t = ET + 314.7
    to_j2000 = np.asarray(spice.sxform(frame, "J2000", t))
    jacobian = meas._offset_state_jacobian(target, t, PCO, frame)
    for block, step in ((slice(0, 3), 1e2), (slice(3, 6), 1e-3)):
        def moved(delta):
            shift = np.zeros(6)
            shift[block] = delta
            return meas._antenna_offset_state(target, t, frame, to_j2000 @ shift) @ PCO
        assert_block(jacobian[:, block], central_difference(moved, 3, step), 1e-6)


@pytest.mark.parametrize("mode", ["CK", "inertialFixedAttitude"])
def test_attitudes_that_ignore_the_state_have_no_jacobian(mode):
    target, meas = spacecraft(mode), model("SequentialRangingReal")
    assert meas._offset_state_jacobian(target, ET, PCO) is None
    assert meas._antenna_offset_jacobian(target, ET) is None


def test_no_offset_has_no_jacobian():
    meas = model("SequentialRangingReal")
    assert meas._antenna_offset_jacobian(spacecraft("nadirPointingSun", pco=None), ET) is None
    assert meas._antenna_offset_jacobian(spacecraft("nadirPointingSun", pco=np.zeros(3)), ET) is None


@pytest.mark.parametrize("mode", ["CK", "nadirPointingSun"])
def test_light_time_offset_is_position_and_velocity(mode):
    """The function the light time reads gives the offset kinematics, shifted state included."""
    target, meas = spacecraft(mode), model("SequentialRangingReal")
    offset = meas._antenna_offset_function(target)
    shift = np.array([50., -20., 30., .02, -.01, .03])
    t = ET + 314.7
    np.testing.assert_array_equal(offset(t), meas._offset_kinematics(target, t, PCO))
    np.testing.assert_array_equal(offset(t, shift),
                                  meas._offset_kinematics(target, t, PCO, "J2000", shift))
    moved = not np.allclose(offset(t, shift), offset(t), rtol=1e-12, atol=0.)
    assert moved == (mode == "nadirPointingSun")


# --------------------------------------------------------------------------- #
# Partials of the real radiometric models                                      #
# --------------------------------------------------------------------------- #
def test_ranging_velocity_partial_follows_the_attitude():
    """g J_v: the velocity turns a nadir attitude and moves the phase center with it.

    The reference is a central difference of the forward model over the
    spacecraft state, which moves the attitude through the same shift. Without
    J the velocity column is zero; the difference sees ~20 RU/(km/s).
    """
    target = spacecraft("nadirPointingSun")
    meas = model("SequentialRangingReal", state_of(target))
    H = np.asarray(meas.compute_partials(target, EPOCHS, J2000), dtype=float)
    keys = ("dx", "dy", "dz", "dvx", "dvy", "dvz")
    difference = np.stack(
        [(observe(meas, target, **{key: 1e-2}) - observe(meas, target, **{key: -1e-2})) / 2e-2
         for key in keys], axis=1)
    assert_block(H[:, :3], difference[:, :3], 1e-3)
    assert_block(H[:, 3:], difference[:, 3:], 1e-3)
    assert np.min(np.abs(H[:, 3:]).sum(axis=1)) > 1.
    meas._antenna_offset_jacobian = lambda *_: None
    without = np.asarray(meas.compute_partials(target, EPOCHS, J2000), dtype=float)
    np.testing.assert_array_equal(without[:, 3:], 0.)


def test_doppler_velocity_partial_follows_the_attitude():
    """The attitude's share of the Doppler partial, analytic against the endpoint difference.

    The share is the difference of each method with and without the attitude
    following the state, so the center-of-mass partial, which both have,
    drops out. It is the change of g J_v over the 60 s count, ~1e-6 of the
    partial, so the velocity step is 1 km/s to lift it above the light-time
    rounding; the attitude is smooth on the 35 km/s scale of the Sun-relative
    velocity, so the step costs (1/35)^2/6 ~ 1e-4 of truncation. The
    endpoint difference also carries the offset's velocity into the light
    time, which the analytic partial leaves out: the two meet to 1e-2.
    """
    target = spacecraft("nadirPointingSun")
    steps = {key: scb.ArrayWUnits(1., km/sec) for key in ("dvx", "dvy", "dvz")}
    analytic = model("DopplerReal", state_of(target))
    endpoint = model("DopplerReal", state_of(target), partials="fd_endpoint", eps_dict=steps)
    H = np.asarray(analytic.compute_partials(target, EPOCHS, J2000), dtype=float)
    F = np.asarray(endpoint.compute_partials(target, EPOCHS, J2000), dtype=float)
    analytic._antenna_offset_jacobian = lambda *_: None
    sun_state = endpoint._sun_relative_state
    endpoint._sun_relative_state = lambda target, value, d_state=None: sun_state(target, value)
    H0 = np.asarray(analytic.compute_partials(target, EPOCHS, J2000), dtype=float)
    F0 = np.asarray(endpoint.compute_partials(target, EPOCHS, J2000), dtype=float)
    share = (H - H0)[:, 3:]
    assert np.max(np.abs(share)) > 1e-3
    assert_block(share, (F - F0)[:, 3:], 1e-2)
    # The position columns hold g J_r, ~|p_b|/r of the gradient: below the rounding
    assert np.max(np.abs((H - H0)[:, :3])) < 1e-6 * np.max(np.abs(H[:, :3]))
