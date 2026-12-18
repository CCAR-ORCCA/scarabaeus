# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==========================================================#
#  Unit Tests for the camera mounting offset and rotation    #
# ==========================================================#
import scarabaeus as scb

import types

import pytest
import numpy as np
import spiceypy as spice


pytestmark = pytest.mark.skip(reason = 'SKIPPING WHOLE THING FOR NOW')

J2000, _, ECLIPJ2000, _ = scb.Frame.generate_common_frames()
kg, km, m, sec, rad = scb.Units.get_units(["kg", "km", "m", "sec", "rad"])

# Small epoch on purpose: at 1e9 s, consecutive doubles are 1.2e-7 s apart,
# while a 1e-4 km finite-difference step changes the 14 us light time by only
# 3e-10 s, so t - tau would not move and the differences would miss the
# light-time term of the observer partial
EPOCH = 100.0
MODELS = ("centroiding", "angular")

# Optical center 1.5, -0.8, 2.0 m from the center of mass, in the body frame
OFFSET_M = np.array([1.5, -0.8, 2.0])
OFFSET_KM = OFFSET_M * 1.0e-3
# Eros 4.2 km from the spacecraft: close proximity, where 2.6 m is ~25 pixels
EROS_FROM_SC = np.array([3.0, -2.5, 1.5])
# Image shift a 2.6 m offset must exceed, and rounding the equivalence may
# show, per model: pixels for centroiding, radians for the angles
MOVED = {"centroiding": 1.0, "angular": 1.0e-5}
ROUNDING = {"centroiding": 1.0e-5, "angular": 1.0e-10}
# Camera frame served by the SPICE stand-in of the field-of-view tests
CAMERA_FRAME = "MOUNT_OFFSET_CAM"
# Inertial frames the SPICE stand-in serves, related by SPICE's built-in rotations
INERTIAL_FRAMES = {"J2000", "ECLIPJ2000"}
# Boresight of a camera mounted on the spacecraft, 25 m off Eros: Eros images
# ~200 pixels from the principal point, a generic point of the image
MOUNTED_BORESIGHT = EROS_FROM_SC + np.array([0.02, 0.01, -0.015])

# --------------------#
# region     Helpers #
# --------------------#


def _rotation(axis, angle):
    """Rotation by ``angle`` about ``axis`` (Rodrigues)."""
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


# Body-to-J2000 attitude of the spacecraft; not symmetric, so C and C^T differ
C_BODY = _rotation([0.2, 0.9, -0.4], 1.1)


def _seconds(epoch):
    """TDB seconds of an EpochArray, an array or a number."""
    return float(np.ravel(getattr(epoch, "et", epoch))[0])


def _camera(name, sc, offset=None, **kwargs):
    """A 2000 x 2000 camera of 25 urad pixels on ``sc``'s SPICE ID."""
    return scb.Camera(
        name=name,
        associated_body_spice_id=sc.spice_id,
        camera_frame=J2000,
        fov_angular=scb.ArrayWUnits(np.array([np.deg2rad(2.5), np.deg2rad(2.5)]), rad),
        fov_pixels=(2000, 2000),
        ifov_angle=scb.ArrayWUnits(np.array([25e-6, 25e-6]), rad),
        focal_length=scb.ArrayWUnits(150e-6, km),
        mounting_offset=offset,
        **kwargs,
    )


def _boresight_rotation(boresight):
    """J2000 to camera rotation with the boresight along the J2000 ``boresight``."""
    z = np.asarray(boresight, dtype=float) / np.linalg.norm(boresight)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    return np.vstack([x, np.cross(z, x), z])


def _point_camera(monkeypatch, camera, boresight):
    """Point the camera with its boresight along the J2000 ``boresight``."""
    R_ci = _boresight_rotation(boresight)
    monkeypatch.setattr(camera, "get_rotation_to_camera", lambda *_: R_ci)
    return R_ci


def _mount_on(camera, C, boresight):
    """
    Mount the camera so that its spacecraft, at the body-to-J2000 attitude
    ``C``, points it along the J2000 ``boresight``: R_cb = R_ci C.
    """
    R_cb = _boresight_rotation(boresight) @ C
    camera.mounting_rotation = R_cb
    return R_cb


def _hold_attitude(sc):
    """Fix the spacecraft attitude to ``C_BODY``."""
    sc.attitudeMode = "inertialFixedAttitude"
    sc.fixedInertialAttitude = C_BODY.copy()


def _model(kind, camera, **kwargs):
    """A centroiding model on the camera, or an angular one observing from it."""
    if kind == "centroiding":
        return scb.CentroidingIdeal("optical", camera=camera, **kwargs)
    return scb.AngularIdeal("optical", observer=camera, **kwargs)


def _state(sc, eros, *entries):
    """
    Spacecraft and Eros positions and velocities, then each static
    ``(name, owner, value, units)`` entry.
    """
    state_def = scb.StateDefinition()
    for body in (sc, eros):
        state_def.position(body, scb.ArrayWFrame(np.zeros(3), km, J2000))
        state_def.velocity(body, scb.ArrayWFrame(np.zeros(3), km / sec, J2000))
    for name, owner, value, units in entries:
        state_def.param(
            name,
            owner,
            scb.ArrayWFrame(np.array(value, dtype=float), units, J2000),
            dynamics="static",
        )
    return state_def


def _epochs(et=EPOCH):
    return scb.EpochArray(np.array([et]), sys="TDB")


def _measure(model, target, et=EPOCH, frame=J2000):
    """The two observables of one row at ``et``, in ``frame`` for the angles."""
    _, _, _, meas = model.computed_measurements(target, epoch_array=_epochs(et), frame=frame)
    return np.ravel(meas.quantity.values[0])


def _partials(model, target, et=EPOCH, frame=J2000):
    """The two rows of partials at ``et``, by a state in ``frame``."""
    return np.array(model._partials(target, _epochs(et)[0], frame))


def _columns(model):
    """Column slice of each state component, keyed by (name, owner name)."""
    _, components = model._state_layout()
    return {
        (name, getattr(owner, "name", None)): slice(start, start + dim)
        for name, dim, owner, start in components
    }


def _central_difference(measure, vector, step, axes=None):
    """
    Derivative of ``measure()`` with respect to ``vector``, perturbed in place,
    or to its components on the columns of ``axes``: those of another frame
    when ``axes`` rotates that frame to the vector's.
    """
    axes = np.eye(vector.size) if axes is None else np.asarray(axes, dtype=float)
    nominal = vector.copy()
    columns = []
    for axis in axes.T:
        vector[:] = nominal + step * axis
        plus = measure()
        vector[:] = nominal - step * axis
        minus = measure()
        columns.append((plus - minus) / (2 * step))
    vector[:] = nominal
    return np.stack(columns, axis=-1)


def _assert_matches(analytic, numeric):
    # Entries that vanish to first order are compared on the scale of the block.
    np.testing.assert_allclose(
        analytic, numeric, rtol=1e-6, atol=1e-6 * np.abs(numeric).max()
    )


class _Trajectory:
    """STMs of bodies moving in straight lines from ``t0``."""

    def __init__(self, columns, linear=("Orbiter", "Eros"), t0=EPOCH):
        self._size = max(column.stop for column in columns.values())
        self._linear = [
            (columns[("position", name)], columns[("velocity", name)]) for name in linear
        ]
        self._t0 = t0

    def get_STM_sequence(self, epoch):
        phi = np.eye(self._size)
        for r, v in self._linear:
            phi[r, v] = (_seconds(epoch) - self._t0) * np.eye(3)
        return phi


def _nadir_attitude(ephemeris, et=EPOCH):
    """Body-to-J2000 rotation of a nadirPointingSun ``"-1000"`` at ``et``."""
    (r, v), (r_sun, v_sun) = ephemeris.state("-1000", et), ephemeris.state("SUN", et)
    return np.asarray(scb.DynamicalUtils.nadirPointingSun(r - r_sun, v - v_sun)[0], dtype=float)


def _sample(camera, R_ci, direction):
    """Sample coordinate [px] of a J2000 ``direction`` through the pinhole."""
    r = R_ci @ direction
    return (camera._calibration_matrix @ r / r[2])[0]


def _edge_rotation(camera, inside, outside):
    """
    J2000 to camera rotation with the sample edge halfway between two J2000
    directions, ``inside`` within the sensor and ``outside`` beyond it.

    The edge is the angle theta off the boresight with a tan(theta) + c the
    largest sample. The boresight leans by theta from the bisector m of the
    two directions, away from d, their separation, normal to m since both
    are unit vectors. Both lie in the camera's x-z plane, at theta minus and
    plus half their separation from the boresight.
    """
    K = camera._calibration_matrix
    theta = np.arctan((camera._max_sample_line.values[0] - K[0, 2]) / K[0, 0])
    u_in, u_out = (np.asarray(u, dtype=float) / np.linalg.norm(u) for u in (inside, outside))
    mid = (u_in + u_out) / np.linalg.norm(u_in + u_out)
    d = (u_out - u_in) / np.linalg.norm(u_out - u_in)
    z = np.cos(theta) * mid - np.sin(theta) * d
    x = np.sin(theta) * mid + np.cos(theta) * d
    return np.vstack([x, np.cross(z, x), z])


def _serve_camera_frame(monkeypatch, camera, R_ci):
    """
    Give the camera the frame ``CAMERA_FRAME``, ``R_ci`` from J2000, and
    serve states in it as SPICE would with a frame kernel: observed from
    the camera, which is at its spacecraft's center of mass. J2000 states
    observed from the spacecraft are refused, so a screen that answers did
    not fall back to them.
    """
    j2000 = scb.SpiceManager.get_state
    host = str(camera._associated_body_spice_id)

    def get_state(trgt_bdy, epoch_time, reference_frame, obsvr_bdy, **kwargs):
        if getattr(reference_frame, "name", reference_frame) != CAMERA_FRAME:
            if str(obsvr_bdy) == host:
                raise AssertionError("the screen fell back to the J2000 state")
            return j2000(trgt_bdy, epoch_time, reference_frame, obsvr_bdy, **kwargs)
        observer = host if obsvr_bdy == camera.name else obsvr_bdy
        rel = np.asarray(j2000(trgt_bdy, epoch_time, "J2000", observer).values, dtype=float)
        return scb.ArrayWUnits(np.concatenate([R_ci @ rel[:3], R_ci @ rel[3:]]), km)

    monkeypatch.setattr(camera, "_camera_frame", CAMERA_FRAME)
    monkeypatch.setattr(scb.SpiceManager, "get_state", staticmethod(get_state))


# endregion Helpers #
# --------------------#

# --------------------#
# region    Fixtures #
# --------------------#


@pytest.fixture
def sc():
    return scb.Spacecraft(
        "Orbiter",
        -1000,
        scb.ArrayWUnits(2000.0, kg),
        scb.ArrayWUnits(1e-06, km**2),
        scb.ArrayWUnits(1.5, None),
    )


@pytest.fixture
def eros():
    return scb.Body("Eros", spice_id=2000433)


@pytest.fixture
def camera(sc):
    return _camera("ORCCA_camera", sc)


@pytest.fixture
def ephemeris(monkeypatch):
    """
    Barycentric J2000 states that stand in for SPICE. Each body moves in a
    straight line from its ``pos`` and ``vel`` at ``EPOCH``; perturbing an
    array in place moves that body for every later query. SPICE ids are
    aliases of the names and "0" is the solar-system barycentre. States and
    rotations are served in the ``INERTIAL_FRAMES``, by SPICE's built-in
    rotations, which need no kernel.
    """
    pos = {
        "-1000": np.array([1.2e5, -3.4e4, 2.1e4]),
        "SUN": np.array([-1.0e8, 5.0e7, 2.0e7]),
        "0": np.zeros(3),
    }
    pos["Eros"] = pos["-1000"] + EROS_FROM_SC
    vel = {
        "-1000": np.array([12.0, -25.0, 8.0]),
        "Eros": np.array([12.003, -25.001, 8.0005]),
        "SUN": np.zeros(3),
        "0": np.zeros(3),
    }
    aliases = {"2000433": "Eros", "10": "SUN", "Sun": "SUN"}

    def state(name, t):
        name = aliases.get(str(name), str(name))
        dt = _seconds(t) - EPOCH
        return pos[name] + vel[name] * dt, vel[name].copy()

    def get_state(trgt_bdy, epoch_time, reference_frame, obsvr_bdy, **_):
        frame = getattr(reference_frame, "name", reference_frame)
        if frame not in INERTIAL_FRAMES:
            raise KeyError(f"No test states in {frame}.")
        r_t, v_t = state(trgt_bdy, epoch_time)
        r_o, v_o = state(obsvr_bdy, epoch_time)
        rel = np.concatenate([r_t - r_o, v_t - v_o])
        if frame != "J2000":
            rel = np.asarray(spice.sxform("J2000", frame, _seconds(epoch_time))) @ rel
        return scb.ArrayWUnits(rel, km)

    def get_xfrm(frame_from, frame_to, epoch):
        frames = (getattr(frame_from, "name", frame_from), getattr(frame_to, "name", frame_to))
        if frames[0] == frames[1]:
            return np.eye(3)
        if set(frames) <= INERTIAL_FRAMES:
            return np.asarray(spice.pxform(*frames, _seconds(epoch)))
        raise KeyError(f"No test rotation from {frames[0]} to {frames[1]}.")

    monkeypatch.setattr(scb.SpiceManager, "get_state", staticmethod(get_state))
    monkeypatch.setattr(scb.SpiceManager, "get_xfrm", staticmethod(get_xfrm))
    return types.SimpleNamespace(pos=pos, vel=vel, state=state)


@pytest.fixture
def pointed(camera, ephemeris, monkeypatch):
    """The camera boresight on Eros."""
    _point_camera(monkeypatch, camera, EROS_FROM_SC)
    return camera


# endregion Fixtures #
# --------------------#

# --------------#
# region Tests #
# --------------#


# Camera and spacecraft ---


def test_mounting_offset_is_validated(sc, camera):
    """Three finite lengths in km, or None; set and read as copies."""
    assert camera.mounting_offset is None

    # Lengths in any unit are stored in km
    camera.mounting_offset = scb.ArrayWUnits(OFFSET_M.copy(), m)
    np.testing.assert_allclose(camera.mounting_offset.values, OFFSET_KM, rtol=1e-15)
    assert camera.mounting_offset.units == km
    # Bare values are km; the constructor takes the same values
    np.testing.assert_array_equal(
        _camera("MountOffsetCam", sc, OFFSET_KM.tolist()).mounting_offset.values, OFFSET_KM
    )

    # Neither the caller's array nor the returned one reaches the camera
    given = OFFSET_KM.copy()
    camera.mounting_offset = given
    given[0] = 99.0
    camera.mounting_offset.values[1] = 99.0
    np.testing.assert_array_equal(camera.mounting_offset.values, OFFSET_KM)

    for bad in ([1.0, 2.0], [[1.0, 2.0, 3.0]], [np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0]):
        with pytest.raises(ValueError, match="three finite Cartesian lengths"):
            camera.mounting_offset = bad
    camera.mounting_offset = None
    assert camera.mounting_offset is None


def test_instruments_learn_their_host(sc, camera):
    """A camera knows its spacecraft, by either way of attaching it."""
    assert camera.host is None
    sc.add_instrument([camera])
    assert camera.host is sc

    navcam = _camera("NavCam", sc)
    carrier = scb.Spacecraft("Carrier", -1000, instrument_list=[navcam])
    assert navcam.host is carrier
    assert carrier.instrument_list == [navcam]


def test_spacecraft_do_not_share_instruments():
    """Each spacecraft built without instruments gets a list of its own."""
    first, second = scb.Spacecraft("First", -2001), scb.Spacecraft("Second", -2002)
    assert first.instrument_list is not second.instrument_list
    first.add_instrument([scb.Antenna("MountOffsetRadio", spice_id=-2001)])
    assert second.instrument_list == []


# Forward model ---


@pytest.mark.parametrize("light_time", [False, True], ids=["geometric", "light_time"])
@pytest.mark.parametrize("kind", MODELS)
def test_offset_moves_the_optical_center(kind, light_time, sc, eros, pointed, ephemeris):
    """
    An offset camera sees what a centered one sees from C m_b further on:
    the image moves by tens of pixels 4.2 km from Eros.
    """
    _hold_attitude(sc)
    sc.add_instrument([pointed])

    def measure():
        return _measure(_model(kind, pointed, light_time=light_time), target=eros)

    pointed.mounting_offset = scb.ArrayWUnits(OFFSET_M.copy(), m)
    offset = measure()
    pointed.mounting_offset = None
    centered = measure()
    assert np.abs(offset - centered).max() > MOVED[kind]

    # The center of mass moved to where the optical center was
    ephemeris.pos["-1000"] += C_BODY @ OFFSET_KM
    np.testing.assert_allclose(measure(), offset, rtol=0.0, atol=ROUNDING[kind])


@pytest.mark.parametrize("kind", MODELS)
def test_no_offset_reads_no_attitude(kind, sc, eros, pointed, ephemeris):
    """Without an offset, or with a zero one, no attitude is needed."""
    centered = _measure(_model(kind, pointed), target=eros)
    sc.add_instrument([pointed])
    pointed.mounting_offset = np.zeros(3)
    np.testing.assert_array_equal(_measure(_model(kind, pointed), target=eros), centered)


def test_offset_needs_an_attitude_and_a_host(sc, eros, pointed, ephemeris):
    """An offset is rotated by the attitude of the spacecraft carrying it."""
    pointed.mounting_offset = OFFSET_KM
    with pytest.raises(scb.Measurement.CameraOffsetError, match="attached to no spacecraft"):
        _measure(_model("centroiding", pointed), target=eros)

    sc.add_instrument([pointed])
    with pytest.raises(scb.DynamicalUtils.InvalidAttitudeModeError):
        _measure(_model("centroiding", pointed), target=eros)

    # The center of mass is read at the camera's SPICE ID: the host must be that body
    other = scb.Spacecraft("MountOffsetOther", -2000)
    _hold_attitude(other)
    other.add_instrument([pointed])
    with pytest.raises(scb.Measurement.CameraOffsetError, match="has SPICE ID"):
        _measure(_model("centroiding", pointed), target=eros)


# Field of view ---


@pytest.mark.parametrize("path", ["spice", "fallback"])
@pytest.mark.parametrize(
    "attitude", ["inertialFixedAttitude", "nadirPointingSun"], ids=["fixed", "nadir"]
)
def test_fov_is_seen_from_the_optical_center(attitude, path, sc, eros, camera, ephemeris, monkeypatch):
    """
    The screen projects the line of sight from the optical center. With the
    sample edge halfway between the directions of Eros from the center of
    mass and from the optical center, 11 pixels apart with the fixed
    attitude and 25 with the nadir one, Eros is in view of a centered camera
    and out of view of the offset one. The SPICE path
    rotates the lever arm into the camera frame; the fallback takes it off
    the J2000 line of sight.
    """
    sc.attitudeMode = attitude
    if attitude == "inertialFixedAttitude":
        sc.fixedInertialAttitude = C_BODY.copy()
        C = C_BODY
    else:
        C = _nadir_attitude(ephemeris)
    sc.add_instrument([camera])

    from_com = ephemeris.pos["Eros"] - ephemeris.pos["-1000"]
    from_optical = from_com - C @ OFFSET_KM
    R_ci = _edge_rotation(camera, inside=from_com, outside=from_optical)
    monkeypatch.setattr(camera, "get_rotation_to_camera", lambda *_: R_ci)
    if path == "spice":
        _serve_camera_frame(monkeypatch, camera, R_ci)
    # The two lines of sight straddle the edge
    edge = camera._max_sample_line.values[0]
    assert abs(_sample(camera, R_ci, from_com)) < edge < abs(_sample(camera, R_ci, from_optical))

    camera.mounting_offset = scb.ArrayWUnits(OFFSET_M.copy(), m)
    assert not camera.target_in_fov(eros, _epochs())
    for centered in (None, np.zeros(3)):
        camera.mounting_offset = centered
        assert camera.target_in_fov(eros, _epochs())


def test_fov_offset_needs_its_host(sc, eros, pointed, ephemeris):
    """
    Without an offset the screen needs no host. With one, the host's
    attitude turns it, and the host must be the body SPICE looks from.
    """
    assert pointed.target_in_fov(eros, _epochs())

    pointed.mounting_offset = OFFSET_KM
    with pytest.raises(scb.Measurement.CameraOffsetError, match="attached to no spacecraft"):
        pointed.target_in_fov(eros, _epochs())

    other = scb.Spacecraft("MountOffsetOther", -2000)
    _hold_attitude(other)
    other.add_instrument([pointed])
    with pytest.raises(scb.Measurement.CameraOffsetError, match="SPICE ID is not the camera's"):
        pointed.target_in_fov(eros, _epochs())


# Estimation ---


@pytest.mark.parametrize("light_time", [False, True], ids=["geometric", "light_time"])
@pytest.mark.parametrize("kind", MODELS)
def test_mounting_offset_partials(kind, light_time, sc, eros, pointed, ephemeris):
    """
    d(obs)/d m_b = d(obs)/d r_observer C, per unit of the entry, and a zero
    offset still has its column. The center of mass partials are unchanged:
    d r_cam / d r_CoM = I.
    """
    _hold_attitude(sc)
    sc.add_instrument([pointed])
    name = "cam_mounting_offset_ORCCA_camera"

    # (entry units, km per entry unit, value, difference step)
    for units, scale, value, step in (
        (km, 1.0, OFFSET_KM, 1e-4),
        (m, 1e-3, OFFSET_M, 1e-1),
        (km, 1.0, np.zeros(3), 1e-4),
    ):
        value = value.copy()

        def build():
            state_def = _state(sc, eros, (name, sc, value.copy(), units))
            return _model(kind, pointed, state_definition=state_def, light_time=light_time)

        model = build()
        cols = _columns(model)
        if light_time:
            model.set_trajectory(_Trajectory(cols))
        H = _partials(model, target=eros)

        _assert_matches(
            H[:, cols[(name, "Orbiter")]],
            _central_difference(lambda: _measure(build(), target=eros), value, step),
        )
        # Rotated by C, not by C^T
        np.testing.assert_allclose(
            H[:, cols[(name, "Orbiter")]],
            H[:, cols[("position", "Orbiter")]] @ C_BODY * scale,
            rtol=1e-10,
        )
        assert not np.allclose(
            H[:, cols[(name, "Orbiter")]],
            H[:, cols[("position", "Orbiter")]] @ C_BODY.T * scale,
            rtol=1e-3,
        )
        for body in ("-1000", "Eros"):
            owner = "Orbiter" if body == "-1000" else body
            _assert_matches(
                H[:, cols[("position", owner)]],
                _central_difference(lambda: _measure(model, target=eros), ephemeris.pos[body], 1e-4),
            )


def test_an_estimate_replaces_the_nominal(sc, eros, pointed, ephemeris):
    """The estimated offset, not the camera's, places the optical center."""
    _hold_attitude(sc)
    sc.add_instrument([pointed])
    pointed.mounting_offset = OFFSET_KM
    nominal = _measure(_model("centroiding", pointed), target=eros)

    pointed.mounting_offset = -3.0 * OFFSET_KM
    state_def = _state(sc, eros, ("cam_mounting_offset_main", sc, OFFSET_M, m))
    estimated = _measure(_model("centroiding", pointed, state_definition=state_def), target=eros)
    np.testing.assert_allclose(estimated, nominal, rtol=0.0, atol=ROUNDING["centroiding"])


def test_entries_of_other_cameras_are_left_alone(sc, eros, pointed, ephemeris, monkeypatch):
    """
    The entry tagged with the camera's name is the camera's. Entries tagged
    with another camera of the spacecraft, or owned by another spacecraft,
    neither move the image nor take a partial.
    """
    _hold_attitude(sc)
    navcam = _camera("NavCam", sc)
    _point_camera(monkeypatch, navcam, EROS_FROM_SC)
    sc.add_instrument([pointed, navcam])
    other = scb.Spacecraft("MountOffsetOther", -2000)
    centered = _measure(_model("centroiding", pointed), target=eros)

    entries = (
        ("cam_mounting_offset_ORCCA_camera", sc, OFFSET_KM, km),
        ("cam_mounting_offset_spare", sc, 5.0 * OFFSET_KM, km),
        ("cam_mounting_offset_NavCam", sc, -OFFSET_KM, km),
        ("cam_mounting_offset_ORCCA_camera", other, 7.0 * OFFSET_KM, km),
    )
    pointed.mounting_offset = OFFSET_KM
    nominal = _measure(_model("centroiding", pointed), target=eros)
    pointed.mounting_offset = None

    model = _model("centroiding", pointed, state_definition=_state(sc, eros, *entries))
    np.testing.assert_allclose(
        _measure(model, target=eros), nominal, rtol=0.0, atol=ROUNDING["centroiding"]
    )
    H, cols = _partials(model, target=eros), _columns(model)
    assert np.abs(H[:, cols[("cam_mounting_offset_ORCCA_camera", "Orbiter")]]).max() > 0.0
    for column in (
        ("cam_mounting_offset_spare", "Orbiter"),
        ("cam_mounting_offset_NavCam", "Orbiter"),
        ("cam_mounting_offset_ORCCA_camera", "MountOffsetOther"),
    ):
        np.testing.assert_array_equal(H[:, cols[column]], 0.0)

    # Without the tagged entry, the spare one is the only candidate left
    model = _model("centroiding", pointed, state_definition=_state(sc, eros, *entries[1:]))
    pointed.mounting_offset = 5.0 * OFFSET_KM
    spare = _measure(_model("centroiding", pointed), target=eros)
    pointed.mounting_offset = None
    np.testing.assert_allclose(
        _measure(model, target=eros), spare, rtol=0.0, atol=ROUNDING["centroiding"]
    )

    # Another spacecraft's entry alone leaves the optical center at the CoM
    model = _model("centroiding", pointed, state_definition=_state(sc, eros, entries[3]))
    np.testing.assert_array_equal(_measure(model, target=eros), centered)


def test_an_ambiguous_entry_is_refused(sc, eros, pointed, ephemeris):
    """Two untagged entries could both be the camera's."""
    _hold_attitude(sc)
    sc.add_instrument([pointed])
    state_def = _state(
        sc,
        eros,
        ("cam_mounting_offset_front", sc, OFFSET_KM, km),
        ("cam_mounting_offset_back", sc, -OFFSET_KM, km),
    )
    with pytest.raises(
        scb.Measurement.CameraOffsetError, match="cam_mounting_offset_ORCCA_camera"
    ):
        _measure(_model("centroiding", pointed, state_definition=state_def), target=eros)


@pytest.mark.parametrize("light_time", [False, True], ids=["geometric", "light_time"])
@pytest.mark.parametrize("kind", MODELS)
def test_nadir_offset_follows_the_spacecraft_state(kind, light_time, sc, eros, pointed, ephemeris):
    """
    A nadirPointingSun spacecraft turns with its Sun-relative state, so the
    optical center r + C(r, v) m_b moves with the velocity too: the observer
    velocity gains H_r J_v and the position H_r (I + J_r).

    J_v m_b is ~1e-4 km per km/s, so the velocity difference is only good
    to a few 1e-6: its truncation is (h/|v|)^2 = 3e-6 at a 5e-2 km/s step
    for the 30 km/s heliocentric velocity, and the rounding of the light-time
    solution, growing as 1/h, reaches 5e-6 at 1e-2 km/s. It is compared at
    1e-4. J_r m_b is ~|m_b|/1.1e8 km, below the rounding of the position:
    the position check is that the offset leaves the center of mass partial
    intact.
    """
    sc.attitudeMode = "nadirPointingSun"
    sc.add_instrument([pointed])
    pointed.mounting_offset = scb.ArrayWUnits(OFFSET_M.copy(), m)

    model = _model(kind, pointed, state_definition=_state(sc, eros), light_time=light_time)
    cols = _columns(model)
    if light_time:
        model.set_trajectory(_Trajectory(cols))
    H = _partials(model, target=eros)
    position = H[:, cols[("position", "Orbiter")]]
    velocity = H[:, cols[("velocity", "Orbiter")]]

    def measure():
        return _measure(model, target=eros)

    numeric = _central_difference(measure, ephemeris.vel["-1000"], 5e-2)
    np.testing.assert_allclose(velocity, numeric, rtol=1e-4, atol=1e-4 * np.abs(numeric).max())
    _assert_matches(position, _central_difference(measure, ephemeris.pos["-1000"], 1e-4))

    # The attitude's share outweighs the aberration, all a centered camera has
    pointed.mounting_offset = None
    centered = _partials(model, target=eros)[:, cols[("velocity", "Orbiter")]]
    assert np.abs(velocity - centered).max() > np.abs(centered).max()


# Mounting rotation ---


def test_mounting_rotation_is_validated(sc, camera):
    """
    A proper rotation, to Camera.MOUNTING_ROTATION_TOLERANCE, or None; set
    and read as copies.
    """
    assert camera.mounting_rotation is None
    R_cb = C_BODY.T
    np.testing.assert_array_equal(
        _camera("MountRotationCam", sc, mounting_rotation=R_cb).mounting_rotation, R_cb
    )

    # Neither the caller's array nor the returned one reaches the camera
    given = R_cb.copy()
    camera.mounting_rotation = given
    given[0, 0] = 99.0
    camera.mounting_rotation[1, 1] = 99.0
    np.testing.assert_array_equal(camera.mounting_rotation, R_cb)

    # Off a rotation by a tenth of the tolerance: RᵀR and det move by at
    # most 3 such shifts
    camera.mounting_rotation = R_cb + 0.1 * scb.Camera.MOUNTING_ROTATION_TOLERANCE * np.eye(3)

    for bad in (np.eye(2), np.eye(3).ravel(), np.full((3, 3), np.nan), np.diag([np.inf, 1.0, 1.0])):
        with pytest.raises(ValueError, match="finite 3 x 3 matrix"):
            camera.mounting_rotation = bad
    # Scaled, sheared, and a reflection: orthonormal with determinant -1
    for bad in (1.01 * R_cb, R_cb + 1e-6 * np.triu(np.ones((3, 3)), 1), np.diag([1.0, 1.0, -1.0])):
        with pytest.raises(ValueError, match="proper rotation"):
            camera.mounting_rotation = bad
    camera.mounting_rotation = None
    assert camera.mounting_rotation is None


@pytest.mark.parametrize(
    "attitude", ["inertialFixedAttitude", "nadirPointingSun"], ids=["fixed", "nadir"]
)
def test_mounting_rotation_turns_with_the_host(attitude, sc, camera, ephemeris, monkeypatch):
    """
    A mounted camera points along R_cb C^T, C its spacecraft's attitude, and
    reads neither a SPICE camera frame nor attitude_matrix, which do not
    follow that attitude.
    """
    if attitude == "inertialFixedAttitude":
        _hold_attitude(sc)
        C = C_BODY
    else:
        sc.attitudeMode = attitude
        C = _nadir_attitude(ephemeris)
    sc.add_instrument([camera])
    R_cb = _rotation([0.7, -0.1, 0.3], 2.0)
    camera.mounting_rotation = R_cb
    camera.attitude_matrix = C_BODY

    def refuse(*_, **__):
        raise AssertionError("the SPICE camera frame was read")

    monkeypatch.setattr(scb.SpiceManager, "get_xfrm", staticmethod(refuse))
    for epoch in (EPOCH, np.array([EPOCH])):
        np.testing.assert_allclose(
            camera.get_rotation_to_camera(epoch), R_cb @ C.T, rtol=0.0, atol=1e-15
        )
    # One pointing per call
    with pytest.raises(ValueError, match="at one epoch, not 2"):
        camera.get_rotation_to_camera(np.array([EPOCH, EPOCH + 1.0]))

    # Without the mounting rotation, the pointing is the camera's own again
    camera.mounting_rotation = None
    np.testing.assert_array_equal(camera.get_rotation_to_camera(EPOCH), C_BODY)


def test_mounting_rotation_needs_its_host(sc, camera, ephemeris):
    """
    A mounting rotation is turned by the attitude of the spacecraft carrying
    the camera, which must be the body SPICE looks from.
    """
    camera.mounting_rotation = C_BODY.T
    model = _model("centroiding", camera)
    u = EROS_FROM_SC / np.linalg.norm(EROS_FROM_SC)
    no_host = "has a mounting rotation but is attached to no spacecraft"
    with pytest.raises(scb.Measurement.CameraOffsetError, match=no_host):
        camera.get_rotation_to_camera(EPOCH)
    with pytest.raises(scb.Measurement.CameraOffsetError, match=no_host):
        model._camera_pointing_jacobian(camera, EPOCH, u)

    other = scb.Spacecraft("MountRotationOther", -2000)
    other.attitudeMode = "nadirPointingSun"
    other.add_instrument([camera])
    with pytest.raises(scb.Measurement.CameraOffsetError, match="SPICE ID is not the camera's"):
        camera.get_rotation_to_camera(EPOCH)
    with pytest.raises(scb.Measurement.CameraOffsetError, match="has SPICE ID"):
        model._camera_pointing_jacobian(camera, EPOCH, u)


@pytest.mark.parametrize(
    "attitude", ["inertialFixedAttitude", "nadirPointingSun"], ids=["fixed", "nadir"]
)
def test_centroid_turns_with_the_spacecraft(attitude, sc, eros, camera, ephemeris):
    """
    The centroid of a mounted camera is the pinhole image of the line of
    sight through R_ci = R_cb C^T: geometrically, of Eros from the
    spacecraft.
    """
    if attitude == "inertialFixedAttitude":
        _hold_attitude(sc)
        C = C_BODY
    else:
        sc.attitudeMode = attitude
        C = _nadir_attitude(ephemeris)
    sc.add_instrument([camera])
    R_cb = _mount_on(camera, C, MOUNTED_BORESIGHT)

    r = R_cb @ C.T @ EROS_FROM_SC
    expected = camera.calibration_matrix @ r / r[2]
    measured = _measure(_model("centroiding", camera), target=eros)
    np.testing.assert_allclose(measured, expected, rtol=0.0, atol=ROUNDING["centroiding"])
    # Not the principal point: the projection is checked off axis
    assert np.abs(measured - camera.calibration_matrix[:, 2]).max() > 100.0


def test_pointing_jacobian_matches_differences(sc, eros, camera, ephemeris):
    """
    d(R_ci u)/d[r; v] = R_cb d(C^T u)/d[r; v] on a nadirPointingSun
    spacecraft, against central differences of get_rotation_to_camera as
    the spacecraft moves.

    The axes turn by ~1/|r| rad per km and ~1/|v| rad per km/s, with |r| ~1.1e8 km
    and |v| ~29 km/s from the Sun. Steps of 1e2 km and 1e-3 km/s keep the
    truncation, (h/|r|)^2 and (h/|v|)^2, at or below 1e-9, and the rounding
    of unit rows, 1e-16 / h, below that relative to each block, so each block
    is compared at 1e-6.
    """
    sc.attitudeMode = "nadirPointingSun"
    sc.add_instrument([camera])
    R_cb = _mount_on(camera, _nadir_attitude(ephemeris), MOUNTED_BORESIGHT)
    model = _model("centroiding", camera)
    u = np.array([0.3, -0.5, 0.8])

    jacobian = model._camera_pointing_jacobian(camera, _epochs(), u)
    assert jacobian.shape == (3, 6)
    np.testing.assert_allclose(
        jacobian, R_cb @ model._body_components_jacobian(sc, EPOCH, u), rtol=1e-15, atol=0.0
    )

    def view():
        return camera.get_rotation_to_camera(EPOCH) @ u

    for block, vector, step in ((slice(0, 3), ephemeris.pos["-1000"], 1e2),
                                (slice(3, 6), ephemeris.vel["-1000"], 1e-3)):
        _assert_matches(jacobian[:, block], _central_difference(view, vector, step))

    # No term from an attitude that does not follow the state, from a
    # camera without a mounting rotation, or from an observer that is no camera
    _hold_attitude(sc)
    assert model._camera_pointing_jacobian(camera, EPOCH, u) is None
    assert model._body_components_jacobian(sc, EPOCH, u) is None
    sc.attitudeMode = "nadirPointingSun"
    assert model._camera_pointing_jacobian(eros, EPOCH, u) is None
    camera.mounting_rotation = None
    assert model._camera_pointing_jacobian(camera, EPOCH, u) is None


@pytest.mark.parametrize("light_time", [False, True], ids=["geometric", "light_time"])
@pytest.mark.parametrize("offset", [None, OFFSET_M], ids=["centered", "offset"])
def test_pointing_partials_follow_the_spacecraft_state(
    offset, light_time, sc, eros, camera, ephemeris, monkeypatch
):
    """
    A camera mounted on a nadirPointingSun spacecraft points along
    R_cb C^T(r, v), so the centroid moves with the spacecraft state through
    the pointing as well as through the line of sight: the observer columns
    gain H C_off R_cb d(C^T u)/d[r; v].

    The pointing turns by ~1/|v| ~ 3.4e-2 rad per km/s, ~1400 pixels,
    against the ~1 pixel per km/s of the lever arm and the aberration: the
    velocity partial is compared at a 1e-3 km/s step, with truncation
    (h/|v|)^2 ~ 1e-9, and at a 1e-4 km step for the position, where the
    pointing's 1/|r| share is below the rounding.
    """
    sc.attitudeMode = "nadirPointingSun"
    sc.add_instrument([camera])
    if offset is not None:
        camera.mounting_offset = scb.ArrayWUnits(offset.copy(), m)
    _mount_on(camera, _nadir_attitude(ephemeris), MOUNTED_BORESIGHT)

    model = _model("centroiding", camera, state_definition=_state(sc, eros), light_time=light_time)
    cols = _columns(model)
    if light_time:
        model.set_trajectory(_Trajectory(cols))
    H = _partials(model, target=eros)
    position = H[:, cols[("position", "Orbiter")]]
    velocity = H[:, cols[("velocity", "Orbiter")]]

    def measure():
        return _measure(model, target=eros)

    _assert_matches(velocity, _central_difference(measure, ephemeris.vel["-1000"], 1e-3))
    _assert_matches(position, _central_difference(measure, ephemeris.pos["-1000"], 1e-4))

    # The same pointing held fixed: only the lever arm and the aberration
    # remain, two orders of magnitude and more below the pointing's share
    R_ci = camera.get_rotation_to_camera(EPOCH)
    camera.mounting_rotation = None
    monkeypatch.setattr(camera, "get_rotation_to_camera", lambda *_: R_ci)
    frozen = _partials(model, target=eros)[:, cols[("velocity", "Orbiter")]]
    assert np.abs(velocity - frozen).max() > 100.0 * np.abs(frozen).max()


@pytest.mark.parametrize("light_time", [False, True], ids=["geometric", "light_time"])
@pytest.mark.parametrize("kind", MODELS)
def test_partials_by_a_state_in_another_frame(kind, light_time, sc, eros, camera, ephemeris):
    """
    A state in ECLIPJ2000, q_J = X q_F with X = sxform(ECLIPJ2000, J2000):
    the camera mounted off the center of mass of a nadirPointingSun
    spacecraft, with a mounting rotation, so the line of sight, the lever arm
    and the pointing all reach the state through X. Each column of the
    observer and of Eros matches central differences along the columns of
    X, the observables of the angles taken in that frame.

    The pixels do not depend on the state frame, so each centroid column is
    the J2000 one times X, and the mounting offset, a spacecraft-fixed
    vector, keeps its column. The velocity step and tolerance are those of
    the J2000 tests: 1e-3 km/s where the pointing turns the centroid by
    ~1400 pixels per km/s, 5e-2 km/s at 1e-4 where the lever arm moves the
    angles by ~1e-4 km per km/s only.
    """
    sc.attitudeMode = "nadirPointingSun"
    sc.add_instrument([camera])
    _mount_on(camera, _nadir_attitude(ephemeris), MOUNTED_BORESIGHT)
    name = "cam_mounting_offset_ORCCA_camera"
    state_def = _state(sc, eros, (name, sc, OFFSET_M.copy(), m))

    model = _model(kind, camera, state_definition=state_def, light_time=light_time)
    cols = _columns(model)
    if light_time:
        model.set_trajectory(_Trajectory(cols))
    H = _partials(model, target=eros, frame=ECLIPJ2000)

    # Inertial: X is diag(P, P), P the rotation to J2000
    X = np.asarray(spice.sxform("ECLIPJ2000", "J2000", EPOCH))
    P = X[0:3, 0:3]
    np.testing.assert_array_equal(X, np.kron(np.eye(2), P))
    assert not np.allclose(P, np.eye(3), atol=0.1)

    def measure():
        return _measure(model, target=eros, frame=ECLIPJ2000)

    step, rtol = {"centroiding": (1e-3, 1e-6), "angular": (5e-2, 1e-4)}[kind]
    numeric = _central_difference(measure, ephemeris.vel["-1000"], step, axes=P)
    np.testing.assert_allclose(
        H[:, cols[("velocity", "Orbiter")]], numeric, rtol=rtol, atol=rtol * np.abs(numeric).max()
    )
    for body in ("-1000", "Eros"):
        owner = "Orbiter" if body == "-1000" else body
        _assert_matches(
            H[:, cols[("position", owner)]],
            _central_difference(measure, ephemeris.pos[body], 1e-4, axes=P),
        )

    if kind == "centroiding":
        in_j2000 = _partials(model, target=eros)
        for owner in ("Orbiter", "Eros"):
            for block in ("position", "velocity"):
                np.testing.assert_allclose(
                    H[:, cols[(block, owner)]],
                    in_j2000[:, cols[(block, owner)]] @ P,
                    rtol=1e-12,
                    atol=1e-12 * np.abs(in_j2000[:, cols[(block, owner)]]).max(),
                )
        np.testing.assert_allclose(
            H[:, cols[(name, "Orbiter")]], in_j2000[:, cols[(name, "Orbiter")]], rtol=1e-12
        )


def test_fov_follows_the_mounting_rotation(sc, eros, camera, ephemeris, monkeypatch):
    """
    The screen points a mounted camera by its spacecraft's attitude: Eros is
    in view when the mounting looks at it and out of view 0.1 rad away, four
    half-widths of the field. A SPICE camera frame, which does not follow the
    modeled attitude, is not read.
    """
    sc.attitudeMode = "nadirPointingSun"
    sc.add_instrument([camera])
    C = _nadir_attitude(ephemeris)
    frames = []
    j2000 = scb.SpiceManager.get_state

    def get_state(trgt_bdy, epoch_time, reference_frame, obsvr_bdy, **kwargs):
        frames.append(getattr(reference_frame, "name", reference_frame))
        return j2000(trgt_bdy, epoch_time, reference_frame, obsvr_bdy, **kwargs)

    monkeypatch.setattr(camera, "_camera_frame", CAMERA_FRAME)
    monkeypatch.setattr(scb.SpiceManager, "get_state", staticmethod(get_state))

    _mount_on(camera, C, MOUNTED_BORESIGHT)
    assert camera.target_in_fov(eros, _epochs())
    _mount_on(camera, C, _rotation(np.cross(EROS_FROM_SC, [0.0, 0.0, 1.0]), 0.1) @ EROS_FROM_SC)
    assert not camera.target_in_fov(eros, _epochs())
    assert frames and CAMERA_FRAME not in frames


# endregion Tests #
# --------------#
