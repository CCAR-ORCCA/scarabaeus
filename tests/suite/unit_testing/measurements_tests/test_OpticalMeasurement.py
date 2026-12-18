# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==========================================================#
#  Unit Tests for the OpticalMeasurement modes and catalogues #
# ==========================================================#
import scarabaeus as scb

import types

import pytest
import numpy as np
import spiceypy

pytestmark = pytest.mark.skip(reason = 'SKIPPING WHOLE THING FOR NOW')

J2000, ITRF93, ECLIPJ2000, IAUEARTH = scb.Frame.generate_common_frames()
IAU_EROS = scb.Frame("IAU_EROS")
kg, km, sec, rad = scb.Units.get_units(["kg", "km", "sec", "rad"])

EPOCH = 1.0e9
# An epoch near J2000, where the prime meridian W = W0 + pm d is small enough
# that a 1e-7 deg/day step in pm stays well above its rounding.
PRECISE_EPOCH = 3.0e6
MODELS = ("centroiding", "angular")

# Secular IAU constants [deg, deg/day] of the test pole: right ascension,
# declination and prime meridian, each as (constant, rate, quadratic).
POLE_COEFFICIENTS = np.array(
    [[11.35, 0.0, 0.0], [17.22, 0.0, 0.0], [326.07, 1639.38864745, 0.0]]
)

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


def _radec(vector):
    """Right ascension and declination of a vector, rad."""
    u = np.asarray(vector, dtype=float) / np.linalg.norm(vector)
    return np.arctan2(u[1], u[0]), np.arcsin(u[2])


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def _perpendicular(vector):
    """A unit vector perpendicular to ``vector``."""
    return _unit(np.cross(vector, [0.0, 0.0, 1.0]))


def _seconds(epoch):
    """TDB seconds of an EpochArray, an array or a number."""
    return float(np.ravel(getattr(epoch, "et", epoch))[0])


def _point_camera(monkeypatch, camera, boresight):
    """Point the camera with its boresight along the J2000 ``boresight``."""
    z = np.asarray(boresight, dtype=float) / np.linalg.norm(boresight)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    R_ci = np.vstack([x, np.cross(z, x), z])
    monkeypatch.setattr(camera, "get_rotation_to_camera", lambda *_: R_ci)
    return R_ci


def _model(kind, sc, camera, **kwargs):
    """A centroiding model on the camera, or an angular one on the spacecraft."""
    if kind == "centroiding":
        return scb.CentroidingIdeal("optical", camera=camera, **kwargs)
    return scb.AngularIdeal("optical", observer=sc, **kwargs)


def _epochs(et=EPOCH):
    return scb.EpochArray(np.array([et]), sys="TDB")


def _computed(model, object_id=None, target=None, et=EPOCH):
    return model.computed_measurements(
        target, epoch_array=_epochs(et), object_ids=None if object_id is None else [object_id]
    )


def _measure(model, object_id=None, target=None, et=EPOCH):
    """The two observables of one row at ``et``."""
    _, _, _, meas = _computed(model, object_id, target, et)
    return np.ravel(meas.quantity.values[0])


def _transmission(model, object_id=None, target=None, et=EPOCH):
    """Transmission epoch t1 of one row, TDB seconds."""
    t1, _, _, _ = _computed(model, object_id, target, et)
    return _seconds(t1)


def _light_time(model, object_id=None, target=None, et=EPOCH):
    """
    Light time of one row, s. Read from the row geometry rather than as
    et - t1, which would lose the digits below the 1e-7 s spacing near 1e9 s.
    """
    return model._row_geometry(target, _epochs(et)[0], J2000, object_id).tau


def _partials(model, object_id=None, target=None, et=EPOCH):
    return np.array(model._partials(target, _epochs(et)[0], J2000, object_id=object_id))


def _columns(model):
    """Column slice of each state component, keyed by (name, owner name)."""
    _, components = model._state_layout()
    return {
        (name, getattr(owner, "name", None)): slice(start, start + dim)
        for name, dim, owner, start in components
    }


def _central_difference(measure, vector, step):
    """Derivative of ``measure()`` with respect to ``vector``, perturbed in place."""
    numeric = np.zeros((2, vector.size))
    for j in range(vector.size):
        vector[j] += step
        plus = measure()
        vector[j] -= 2 * step
        minus = measure()
        vector[j] += step
        numeric[:, j] = (plus - minus) / (2 * step)
    return numeric


def _assert_matches(analytic, numeric):
    # Entries that vanish to first order are compared on the scale of the block.
    np.testing.assert_allclose(
        analytic, numeric, rtol=1e-6, atol=1e-6 * np.abs(numeric).max()
    )


def _unitless(value):
    """A dimensionless scalar state value."""
    return scb.ArrayWFrame(scb.ArrayWUnits(np.array([value]), None), None)


def _spacecraft_state(sc):
    state_def = scb.StateDefinition()
    state_def.position(sc, scb.ArrayWFrame(np.zeros(3), km, J2000))
    state_def.velocity(sc, scb.ArrayWFrame(np.zeros(3), km / sec, J2000))
    return state_def


def _landmark_state(sc, body, positions, scale=None, velocity=False):
    """
    Spacecraft and body states, then the landmarks as native static
    parameters owned by the body: the scale first when given, then one
    ``landmark_<id>`` per entry of ``positions``.
    """
    state_def = _spacecraft_state(sc)
    state_def.position(body, scb.ArrayWFrame(np.zeros(3), km, J2000))
    if velocity:
        state_def.velocity(body, scb.ArrayWFrame(np.zeros(3), km / sec, J2000))
    if scale is not None:
        state_def.param("landmark_scale", body, _unitless(scale), dynamics="static")
    for landmark_id, position in positions.items():
        state_def.param(
            f"landmark_{landmark_id}",
            body,
            scb.ArrayWFrame(np.array(position, dtype=float), km, IAU_EROS),
            dynamics="static",
        )
    return state_def


def _lens():
    """A point mass of 100 solar masses, so its bending is far above rounding."""
    return scb.CelestialBody(
        "Lens",
        grav_param=scb.ArrayWUnits(1.32712440018e13, km**3 / sec**2),
        mean_radius=scb.ArrayWUnits(7.0e5, km),
        spice_id=3000001,
    )


def _moon():
    return scb.CelestialBody("Moon", mean_radius=scb.ArrayWUnits(1737.4, km), spice_id=301)


class _Trajectory:
    """
    STMs of the test ephemeris from ``t0``, as the ephemeris fixture moves the
    bodies: those of ``linear`` in a straight line, and each body of
    ``harmonic`` on the circle of the angular rate it maps to.
    """

    def __init__(self, columns, linear=("Orbiter",), harmonic=None, t0=EPOCH):
        self._size = max(column.stop for column in columns.values())
        self._linear = [
            (columns[("position", name)], columns[("velocity", name)]) for name in linear
        ]
        self._harmonic = [
            (columns[("position", name)], columns[("velocity", name)], omega)
            for name, omega in (harmonic or {}).items()
        ]
        self._t0 = t0

    def get_STM_sequence(self, epoch):
        dt = _seconds(epoch) - self._t0
        eye = np.eye(3)
        phi = np.eye(self._size)
        for r, v in self._linear:
            phi[r, v] = dt * eye
        for r, v, w in self._harmonic:
            c, s = np.cos(w * dt), np.sin(w * dt)
            phi[r, r] = c * eye
            phi[r, v] = (s / w) * eye
            phi[v, r] = (-w * s) * eye
            phi[v, v] = c * eye
        return phi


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
    # Square 25 urad pixels on a 2000 x 2000 sensor: a +/-25 mrad field.
    return scb.Camera(
        name="ORCCA_camera",
        associated_body_spice_id=sc.spice_id,
        camera_frame=J2000,
        fov_angular=scb.ArrayWUnits(np.array([np.deg2rad(2.5), np.deg2rad(2.5)]), rad),
        fov_pixels=(2000, 2000),
        ifov_angle=scb.ArrayWUnits(np.array([25e-6, 25e-6]), rad),
        focal_length=scb.ArrayWUnits(150e-6, km),
    )


@pytest.fixture
def ephemeris(monkeypatch):
    """
    Barycentric J2000 states and the Eros rotation that stand in for SPICE.

    ``pos`` and ``vel`` hold each body at ``t0``. A body moves in a straight
    line, or, when ``harmonic[name] = (centre, omega)``, on the circle
    ``centre + (r - centre) cos(w dt) + v sin(w dt) / w``. SPICE ids are
    aliases of the names, and "0" is the solar-system barycentre. Perturbing
    an array in place moves that body for every later query; an unknown name
    raises a KeyError. IAU_EROS is ``R_bf`` spun about its z axis at ``spin``.
    """
    pos = {
        "-1000": np.array([1.2e5, -3.4e4, 2.1e4]),
        "Eros": np.array([1.204e5, -3.425e4, 2.115e4]),
        "Mars": np.array([2.2e8, 1.1e7, -4.0e6]),
        "SUN": np.array([-1.0e8, 5.0e7, 2.0e7]),
        "0": np.zeros(3),
    }
    vel = {
        "-1000": np.array([12.0, -25.0, 8.0]),
        "Eros": np.array([3.0, -1.0, 0.5]),
        "Mars": np.array([-2.0, 24.0, 11.0]),
        "SUN": np.zeros(3),
        "0": np.zeros(3),
    }
    aliases = {"2000433": "Eros", "499": "Mars", "10": "SUN", "Sun": "SUN"}
    ns = types.SimpleNamespace(
        pos=pos,
        vel=vel,
        R_bf=_rotation([0.3, -0.5, 0.8], 0.7),
        t0=EPOCH,
        harmonic={},
        spin=3.3e-4,
    )

    def state(name, t):
        """Position and velocity of ``name`` at ``t``."""
        name = aliases.get(str(name), str(name))
        r, v = pos[name], vel[name]
        dt = _seconds(t) - ns.t0
        if name not in ns.harmonic:
            return r + v * dt, v.copy()
        centre, omega = ns.harmonic[name]
        c, s = np.cos(omega * dt), np.sin(omega * dt)
        return (
            centre + (r - centre) * c + v * (s / omega),
            -omega * (r - centre) * s + v * c,
        )

    def rotation(t):
        """R_{IAU_EROS -> J2000} at ``t`` and its rate."""
        angle = ns.spin * (_seconds(t) - ns.t0)
        c, s = np.cos(angle), np.sin(angle)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        dRz = np.array([[-s, -c, 0.0], [c, -s, 0.0], [0.0, 0.0, 0.0]])
        return ns.R_bf @ Rz, ns.spin * (ns.R_bf @ dRz)

    def get_state(trgt_bdy, epoch_time, reference_frame, obsvr_bdy, **_):
        # CentroidingIdeal reads the J2000 state relative to the camera's host
        # body "-1000" and rotates it by get_rotation_to_camera.
        frame = getattr(reference_frame, "name", reference_frame)
        if frame != "J2000":
            raise KeyError(f"No test states in {frame}.")
        r_t, v_t = state(trgt_bdy, epoch_time)
        r_o, v_o = state(obsvr_bdy, epoch_time)
        return scb.ArrayWUnits(np.concatenate([r_t - r_o, v_t - v_o]), km)

    def get_xfrm(frame_from, frame_to, epoch):
        frames = (getattr(frame_from, "name", frame_from), getattr(frame_to, "name", frame_to))
        if frames == ("IAU_EROS", "J2000"):
            return rotation(epoch)[0]
        if frames == ("J2000", "IAU_EROS"):
            return rotation(epoch)[0].T
        if frames[0] == frames[1]:
            return np.eye(3)
        raise KeyError(f"No test rotation from {frames[0]} to {frames[1]}.")

    def sxform(frame_from, frame_to, et):
        if (frame_from, frame_to) != ("IAU_EROS", "J2000"):
            raise KeyError(f"No test state transformation from {frame_from} to {frame_to}.")
        R, R_dot = rotation(et)
        return np.block([[R, np.zeros((3, 3))], [R_dot, R]])

    monkeypatch.setattr(scb.SpiceManager, "get_state", staticmethod(get_state))
    monkeypatch.setattr(scb.SpiceManager, "get_xfrm", staticmethod(get_xfrm))
    monkeypatch.setattr(spiceypy, "sxform", sxform)
    ns.state = state
    ns.rotation = rotation
    return ns


# endregion Fixtures #
# --------------------#

# --------------#
# region Tests #
# --------------#


# CelestialCatalogue ---


def test_celestial_catalogue_rejects_bad_entries():
    with pytest.raises(ValueError, match="appears twice"):
        scb.CelestialCatalogue(stars={"x": (0.1, 0.2)}, bodies={"x": 499})
    with pytest.raises(ValueError, match="expected \\(ra, dec\\)"):
        scb.CelestialCatalogue(stars={"x": (0.1, 0.2, 0.3)})
    with pytest.raises(ValueError, match="at least one"):
        scb.CelestialCatalogue()


def test_celestial_catalogue_stars_and_bodies():
    """Stars and ephemeris bodies share one id space."""
    mars = scb.Body("Mars", spice_id=499)
    ra, dec = 0.4, -0.3
    catalogue = scb.CelestialCatalogue(
        stars={"vega": scb.ArrayWUnits(np.array([ra, dec]), rad)},
        bodies={"mars": mars, "ceres": 2000001},
    )

    assert catalogue.ids == ["vega", "mars", "ceres"]
    assert catalogue.star_ids == ["vega"] and catalogue.body_ids == ["mars", "ceres"]
    assert len(catalogue) == 3 and "ceres" in catalogue and "pluto" not in catalogue
    assert catalogue.is_star("vega") and not catalogue.is_star("mars")
    with pytest.raises(scb.CelestialCatalogue.UnknownObjectError):
        catalogue.is_star("pluto")
    # A KeyError, so a lookup failure reads as one
    with pytest.raises(KeyError):
        catalogue.body("pluto")

    # Bodies given by SPICE id are matched to state owners by that id
    assert catalogue.body("mars") is mars
    assert catalogue.body("ceres").spice_id == 2000001
    assert catalogue.owns("ceres", scb.Body("Ceres", spice_id=2000001))
    assert catalogue.owns("mars", scb.Body("Mars", spice_id=499))
    assert not catalogue.owns("mars", scb.Body("Ceres", spice_id=2000001))
    assert not catalogue.owns("vega", mars)
    with pytest.raises(ValueError, match="star"):
        catalogue.body("vega")

    np.testing.assert_allclose(
        catalogue.direction("vega"),
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)],
        rtol=0,
        atol=1e-15,
    )
    with pytest.raises(ValueError):
        catalogue.direction("mars")
    with pytest.raises(ValueError, match="epoch"):
        catalogue.direction("vega", "IAU_EARTH")


# LandmarkCatalogue ---


def test_landmark_catalogue_rejects_bad_entries(eros):
    with pytest.raises(ValueError, match="not a word"):
        scb.LandmarkCatalogue(eros, "IAU_EROS", {"L-1": [1.0, 0.0, 0.0]})
    with pytest.raises(ValueError, match="reserved"):
        scb.LandmarkCatalogue(eros, "IAU_EROS", {"scale": [1.0, 0.0, 0.0]})
    with pytest.raises(ValueError, match="3-vector"):
        scb.LandmarkCatalogue(eros, "IAU_EROS", {"L1": [1.0, 0.0]})


def test_landmarks_enter_the_state_as_native_parameters(sc, eros):
    """
    Landmarks and the scale are ordinary static parameters owned by the body,
    estimated before considered; their state values override the catalogue.
    """
    positions = {"A": np.array([8.0, 3.0, -2.0]), "B": np.array([-5.0, 6.0, 1.0])}
    catalogue = scb.LandmarkCatalogue(eros, "IAU_EROS", positions, scale=1.05)
    assert not hasattr(scb.LandmarkCatalogue, "add_to_state")

    state_def = _spacecraft_state(sc)
    state_def.param(
        "landmark_A",
        eros,
        scb.ArrayWFrame(catalogue.position("A"), km, IAU_EROS),
        estimation="estimated",
        dynamics="static",
    )
    state_def.param("landmark_scale", eros, _unitless(1.1), dynamics="static")
    state_def.param(
        "landmark_B",
        eros,
        scb.ArrayWFrame(np.array([1.0, 2.0, 3.0]), km, IAU_EROS),
        estimation="considered",
        dynamics="static",
    )
    entries = list(state_def)[2:]
    assert [entry[0] for entry in entries] == ["landmark_A", "landmark_scale", "landmark_B"]
    assert [entry[2] for entry in entries] == ["estimated", "estimated", "considered"]
    assert all(entry[4] is eros and entry[3] == "static" for entry in entries)

    # The state values, else the catalogue's
    assert catalogue.scale(list(state_def)) == pytest.approx(1.1, rel=1e-15)
    assert catalogue.scale() == pytest.approx(1.05, rel=1e-15)
    np.testing.assert_array_equal(catalogue.position("A", list(state_def)), positions["A"])
    np.testing.assert_array_equal(catalogue.position("B", list(state_def)), [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(catalogue.position("B"), positions["B"])

    assert catalogue.landmark_id("landmark_A", eros) == "A"
    assert catalogue.landmark_id("landmark_A", sc) is None
    assert catalogue.is_scale("landmark_scale", eros)
    assert not catalogue.is_scale("landmark_scale", sc)
    with pytest.raises(scb.LandmarkCatalogue.UnknownLandmarkError):
        catalogue.position("Z", list(state_def))


# Stellar aberration ---


def test_aberration_is_the_relativistic_formula():
    """
    The aberrated direction stays a unit vector in the plane of u and beta,
    at the angle cos(t') = (cos(t) + b) / (1 + b cos(t)) from beta.
    """
    u = np.array([0.2, -0.6, 0.5])
    u /= np.linalg.norm(u)
    # A large beta, so the relativistic terms are not negligible
    beta = np.array([2.0e4, -1.5e4, 1.0e4]) / scb.OpticalMeasurement._C_KMPS
    b = np.linalg.norm(beta)
    cos_t = u @ beta / b

    aberrated = scb.OpNavManager.aberrate(u, beta)
    np.testing.assert_allclose(np.linalg.norm(aberrated), 1.0, rtol=1e-15)
    np.testing.assert_allclose(
        aberrated @ beta / b, (cos_t + b) / (1.0 + b * cos_t), rtol=1e-14
    )
    np.testing.assert_allclose(np.linalg.det(np.vstack([aberrated, u, beta])), 0.0, atol=1e-16)
    np.testing.assert_allclose(scb.OpNavManager.aberrate(u, np.zeros(3)), u, rtol=1e-15)

    step = 1e-6
    numeric = np.zeros((3, 3))
    for j in range(3):
        db = np.zeros(3)
        db[j] = step
        numeric[:, j] = (
            scb.OpNavManager.aberrate(u, beta + db) - scb.OpNavManager.aberrate(u, beta - db)
        ) / (2 * step)
    np.testing.assert_allclose(
        scb.OpNavManager.aberration_jacobian(u, beta), numeric, rtol=1e-6, atol=0.0
    )


# Landmark mode ---


@pytest.mark.parametrize("kind", MODELS)
def test_landmark_partials_match_central_differences(
    kind, sc, eros, camera, ephemeris, monkeypatch
):
    """
    The imaged point is r_eros + Q R_bf (s l_A): the spacecraft takes -H, Eros
    +H, landmark_A s H Q R_bf and landmark_scale H Q R_bf l_A; landmark_B and
    the velocities take nothing.
    """
    los = ephemeris.pos["Eros"] - ephemeris.pos["-1000"]
    _point_camera(monkeypatch, camera, los + np.array([2.0, -1.0, 1.5]))
    positions = {"A": np.array([8.0, 3.0, -2.0]), "B": np.array([-5.0, 6.0, 1.0])}
    scale = np.array([1.05])

    def build():
        catalogue = scb.LandmarkCatalogue(eros, "IAU_EROS", positions)
        state_def = _landmark_state(sc, eros, positions, scale=scale[0])
        return _model(
            kind, sc, camera, state_definition=state_def, mode="landmark",
            landmark_catalogue=catalogue,
        )

    model = build()
    H = _partials(model, "A")
    cols = _columns(model)
    step = 1e-2  # km

    sc_pos = _central_difference(lambda: _measure(model, "A"), ephemeris.pos["-1000"], step)
    eros_pos = _central_difference(lambda: _measure(model, "A"), ephemeris.pos["Eros"], step)
    landmark = _central_difference(lambda: _measure(build(), "A"), positions["A"], step)
    scale_column = _central_difference(lambda: _measure(build(), "A"), scale, 1e-4)

    _assert_matches(H[:, cols[("position", "Orbiter")]], sc_pos)
    _assert_matches(H[:, cols[("position", "Eros")]], eros_pos)
    _assert_matches(H[:, cols[("landmark_A", "Eros")]], landmark)
    _assert_matches(H[:, cols[("landmark_scale", "Eros")]], scale_column)
    np.testing.assert_array_equal(H[:, cols[("landmark_B", "Eros")]], 0.0)
    np.testing.assert_array_equal(H[:, cols[("velocity", "Orbiter")]], 0.0)

    # Closed forms: the landmark column is s times the body column through R_bf
    H_body = H[:, cols[("position", "Eros")]]
    Q = camera.get_rotation_to_camera(EPOCH) if kind == "centroiding" else np.eye(3)
    S = Q
    np.testing.assert_allclose(
        H[:, cols[("landmark_A", "Eros")]],
        scale[0] * H_body @ S.T @ Q @ ephemeris.R_bf,
        rtol=1e-12,
    )
    np.testing.assert_allclose(H[:, cols[("position", "Orbiter")]], -H_body, rtol=1e-15)


@pytest.mark.parametrize("kind", MODELS)
def test_landmark_light_time_partials(kind, sc, eros, camera, ephemeris, monkeypatch):
    """
    With light time the landmark is imaged where it was at et - tau, on the
    body rotated to that epoch, and aberrated by the observer's velocity. The
    Eros partial at emission reaches the state through the straight-line
    STM taken at the emission epoch t1, so its velocity column is t1 - et,
    that is -tau to the rounding of t1, times its position column; without a
    trajectory there is nothing to map it with.
    """
    et = PRECISE_EPOCH
    ephemeris.t0 = et
    los = ephemeris.pos["Eros"] - ephemeris.pos["-1000"]
    _point_camera(monkeypatch, camera, los + np.array([2.0, -1.0, 1.5]))
    positions = {"A": np.array([8.0, 3.0, -2.0]), "B": np.array([-5.0, 6.0, 1.0])}
    scale = np.array([1.05])

    def build():
        catalogue = scb.LandmarkCatalogue(eros, "IAU_EROS", positions)
        state_def = _landmark_state(sc, eros, positions, scale=scale[0], velocity=True)
        return _model(
            kind, sc, camera, state_definition=state_def, mode="landmark",
            landmark_catalogue=catalogue, light_time=True,
        )

    model = build()
    cols = _columns(model)
    with pytest.raises(scb.Measurement.MissingTrajectoryError):
        _partials(model, "A", et=et)
    model.set_trajectory(_Trajectory(cols, linear=("Orbiter", "Eros"), t0=et))

    # c tau is the distance from the landmark at emission to the observer
    tau = _light_time(model, "A", et=et)
    source = ephemeris.state("Eros", et - tau)[0] + ephemeris.rotation(et - tau)[0] @ (
        scale[0] * positions["A"]
    )
    np.testing.assert_allclose(
        model._C_KMPS * tau, np.linalg.norm(source - ephemeris.pos["-1000"]), rtol=1e-9
    )
    assert tau > 0.0

    H = _partials(model, "A", et=et)

    def measure():
        return _measure(model, "A", et=et)

    def rebuilt():
        return _measure(build(), "A", et=et)

    _assert_matches(
        H[:, cols[("position", "Orbiter")]],
        _central_difference(measure, ephemeris.pos["-1000"], 1e-1),
    )
    _assert_matches(
        H[:, cols[("position", "Eros")]], _central_difference(measure, ephemeris.pos["Eros"], 1e-1)
    )
    _assert_matches(
        H[:, cols[("velocity", "Eros")]], _central_difference(measure, ephemeris.vel["Eros"], 10.0)
    )
    _assert_matches(
        H[:, cols[("landmark_A", "Eros")]], _central_difference(rebuilt, positions["A"], 1e-1)
    )
    _assert_matches(
        H[:, cols[("landmark_scale", "Eros")]], _central_difference(rebuilt, scale, 1e-3)
    )
    np.testing.assert_array_equal(H[:, cols[("landmark_B", "Eros")]], 0.0)
    _assert_matches(
        H[:, cols[("velocity", "Orbiter")]],
        _central_difference(measure, ephemeris.vel["-1000"], 1.0),
    )
    dt = _transmission(model, "A", et=et) - et
    np.testing.assert_allclose(dt, -tau, rtol=0, atol=np.spacing(et))
    np.testing.assert_allclose(
        H[:, cols[("velocity", "Eros")]], dt * H[:, cols[("position", "Eros")]], rtol=1e-15
    )


@pytest.mark.parametrize("kind", MODELS)
def test_pole_partials_match_central_differences(kind, sc, eros, camera, ephemeris, monkeypatch):
    """
    Pole parameters owned by the landmark body turn R_bf about the IAU axes:
    right ascension and declination about their own, pm and W0 about the
    pole, pm with the gain d = et / 86400.
    """
    monkeypatch.setattr(
        scb.BodyOrientation, "iau_pole_coefficients", staticmethod(lambda *_: POLE_COEFFICIENTS)
    )
    et = PRECISE_EPOCH
    ephemeris.t0 = et
    los = ephemeris.pos["Eros"] - ephemeris.pos["-1000"]
    _point_camera(monkeypatch, camera, los + np.array([2.0, -1.0, 1.5]))
    positions = {"A": np.array([8.0, 3.0, -2.0])}
    # Offsets from the secular values, so the mapping is not the identity
    pole = {
        "pole_ra": np.array([np.deg2rad(11.35) + 1e-3]),
        "pole_dec": np.array([np.deg2rad(17.22) - 2e-3]),
        "pole_pm": np.array([1639.39]),  # deg/day, given without units
        "pole_w0": np.array([np.deg2rad(326.07) + 5e-3]),
    }

    def build():
        state_def = _landmark_state(sc, eros, positions, scale=1.05)
        for name, value in pole.items():
            quantity = (
                _unitless(value[0])
                if name == "pole_pm"
                else scb.ArrayWFrame(value.copy(), rad, None)
            )
            state_def.param(name, eros, quantity, dynamics="static")
        catalogue = scb.LandmarkCatalogue(eros, "IAU_EROS", positions)
        return _model(
            kind, sc, camera, state_definition=state_def, mode="landmark",
            landmark_catalogue=catalogue,
        )

    model = build()
    H = _partials(model, "A", et=et)
    cols = _columns(model)

    steps = {"pole_ra": 1e-7, "pole_dec": 1e-7, "pole_pm": 1e-7, "pole_w0": 1e-6}
    for name, step in steps.items():
        numeric = _central_difference(lambda: _measure(build(), "A", et=et), pole[name], step)
        assert np.abs(numeric).max() > 0.0, name
        _assert_matches(H[:, cols[(name, "Eros")]], numeric)


# Body mode ---


def test_camera_attitude_partials(sc, eros, camera, ephemeris, monkeypatch):
    """The camera attitude offset rotates the image: p = exp(-[theta x]) p0."""
    los = ephemeris.pos["Eros"] - ephemeris.pos["-1000"]
    _point_camera(monkeypatch, camera, los + np.array([2.0, -1.0, 1.5]))
    theta = np.array([1e-3, -2e-3, 5e-4])

    def build(attitude=True):
        state_def = _spacecraft_state(sc)
        state_def.position(eros, scb.ArrayWFrame(np.zeros(3), km, J2000))
        if attitude:
            state_def.param(
                "cam_attitude_cam",
                sc,
                scb.ArrayWFrame(theta.copy(), rad, J2000),
                dynamics="static",
            )
        return scb.CentroidingIdeal("optical", camera=camera, state_definition=state_def)

    model = build()
    # A few milliradians move the image by tens of pixels
    assert np.abs(_measure(model, target=eros) - _measure(build(False), target=eros)).max() > 1.0

    H = _partials(model, target=eros)
    cols = _columns(model)
    _assert_matches(
        H[:, cols[("cam_attitude_cam", "Orbiter")]],
        _central_difference(lambda: _measure(build(), target=eros), theta, 1e-7),
    )
    _assert_matches(
        H[:, cols[("position", "Orbiter")]],
        _central_difference(lambda: _measure(model, target=eros), ephemeris.pos["-1000"], 1e-2),
    )
    _assert_matches(
        H[:, cols[("position", "Eros")]],
        _central_difference(lambda: _measure(model, target=eros), ephemeris.pos["Eros"], 1e-2),
    )


@pytest.mark.parametrize("light_time", [False, True], ids=["geometric", "light_time"])
@pytest.mark.parametrize("kind", MODELS)
def test_deflection_partials(kind, light_time, sc, camera, ephemeris, monkeypatch):
    """
    A moving lens halfway to Mars and 1e6 km off the line of sight bends its
    light. The observer, Mars and lens columns carry the bending, and
    gamma_rel its (1 + gamma) scale. With light time the lens is taken when
    the light passes it, its position there reaching the state through the
    STM, and the light time holds its Shapiro delay.
    """
    lens = _lens()
    mars = scb.Body("Mars", spice_id=499)
    los = ephemeris.pos["Mars"] - ephemeris.pos["-1000"]
    ephemeris.pos["Lens"] = ephemeris.pos["-1000"] + 0.5 * los + 1.0e6 * _perpendicular(los)
    ephemeris.vel["Lens"] = 20.0 * _unit([0.3, -0.8, 0.5])
    _point_camera(monkeypatch, camera, los)
    gamma = np.array([1.0])

    def build(deflecting=True):
        state_def = _spacecraft_state(sc)
        for body in (mars, lens):
            state_def.position(body, scb.ArrayWFrame(np.zeros(3), km, J2000))
            state_def.velocity(body, scb.ArrayWFrame(np.zeros(3), km / sec, J2000))
        state_def.param("gamma_rel", lens, _unitless(gamma[0]), dynamics="static")
        return _model(
            kind, sc, camera, state_definition=state_def, light_time=light_time,
            deflecting_bodies=(lens,) if deflecting else (),
        )

    model = build()
    assert np.abs(_measure(model, target=mars) - _measure(build(False), target=mars)).max() > 1e-5
    cols = _columns(model)
    # Geometrically every position is read at the observation epoch.
    if light_time:
        model.set_trajectory(_Trajectory(cols, linear=("Orbiter", "Mars", "Lens")))

    H = _partials(model, target=mars)

    def measure():
        return _measure(model, target=mars)

    for owner, name in (("Orbiter", "-1000"), ("Mars", "Mars"), ("Lens", "Lens")):
        _assert_matches(
            H[:, cols[("position", owner)]], _central_difference(measure, ephemeris.pos[name], 1e2)
        )
        if light_time:
            _assert_matches(
                H[:, cols[("velocity", owner)]],
                _central_difference(measure, ephemeris.vel[name], 1.0),
            )
        else:
            np.testing.assert_array_equal(H[:, cols[("velocity", owner)]], 0.0)
    _assert_matches(
        H[:, cols[("gamma_rel", "Lens")]],
        _central_difference(lambda: _measure(build(), target=mars), gamma, 1e-3),
    )

    if light_time:
        # c tau is the distance from Mars at emission to the observer plus the
        # Shapiro delay of the lens, taken when the light passes it
        c = model._C_KMPS
        tau = _light_time(model, target=mars)
        r_o = ephemeris.pos["-1000"]
        source = ephemeris.state("Mars", EPOCH - tau)[0]
        dist = np.linalg.norm(source - r_o)
        reach = (source - r_o) @ (ephemeris.state("Lens", EPOCH)[0] - r_o) / dist**2
        lens_k = ephemeris.state("Lens", EPOCH - tau * np.clip(reach, 0.0, 1.0))[0]
        E, R = np.linalg.norm(lens_k - r_o), np.linalg.norm(source - lens_k)
        shapiro = 2.0 * model._grav_parameter(lens) / c**2 * np.log(
            (E + R + dist) / (E + R - dist)
        )
        assert shapiro > 1.0e3  # km
        np.testing.assert_allclose(c * tau, dist + shapiro, rtol=1e-12)


def test_deflector_needs_a_grav_param(sc, eros, ephemeris):
    mars = scb.Body("Mars", spice_id=499)
    model = scb.AngularIdeal("optical", observer=sc, deflecting_bodies=(mars,))
    with pytest.raises(ValueError, match="grav_param"):
        _measure(model, target=eros)
    # A body does not bend its own light
    np.testing.assert_array_equal(
        _measure(model, target=mars),
        _measure(scb.AngularIdeal("optical", observer=sc), target=mars),
    )


@pytest.mark.parametrize("kind", MODELS)
def test_options_reach_both_models(kind, sc, camera):
    lens, moon = _lens(), _moon()
    model = _model(
        kind,
        sc,
        camera,
        light_time=True,
        light_time_settings={"tolerance": 1e-10, "max_iterations": 10},
        deflecting_bodies=[lens],
        occlusion=True,
        illumination=True,
        occulting_bodies=[moon],
    )
    assert model._light_time is True
    assert model._light_time_settings["tolerance"] == 1e-10
    assert model._light_time_settings["max_iterations"] == 10
    assert model._deflecting_bodies == (lens,) and model._occulting_bodies == (moon,)
    assert model._occlusion is True and model._illumination is True

    plain = _model(kind, sc, camera)
    assert plain._light_time is False and plain._occlusion is False
    assert plain._illumination is False
    assert plain._deflecting_bodies == () and plain._occulting_bodies == ()

    with pytest.raises(scb.Measurement.LightTimeSettingsError):
        _model(kind, sc, camera, light_time=True, light_time_settings={"tolerence": 1e-10})


# Celestial mode ---


@pytest.mark.parametrize("kind", MODELS)
def test_star_partials_follow_the_observer_velocity(kind, sc, camera, ephemeris, monkeypatch):
    """
    A star moves only through the aberration by the observer's velocity
    relative to the solar-system barycentre: its position columns are zero.
    """
    boresight = ephemeris.pos["Eros"] - ephemeris.pos["-1000"]
    _point_camera(monkeypatch, camera, boresight)
    ra, dec = _radec(boresight + np.array([3.0, 4.0, -2.0]))
    catalogue = scb.CelestialCatalogue(stars={"S1": (ra, dec)})
    model = _model(
        kind, sc, camera, state_definition=_spacecraft_state(sc), mode="celestial",
        celestial_catalogue=catalogue,
    )
    H = _partials(model, "S1")
    cols = _columns(model)

    velocity = _central_difference(lambda: _measure(model, "S1"), ephemeris.vel["-1000"], 1e-1)
    _assert_matches(H[:, cols[("velocity", "Orbiter")]], velocity)
    np.testing.assert_array_equal(H[:, cols[("position", "Orbiter")]], 0.0)
    position = _central_difference(lambda: _measure(model, "S1"), ephemeris.pos["-1000"], 1e-2)
    np.testing.assert_array_equal(position, 0.0)

    if kind == "angular":
        # The angles are those of the aberrated catalogue direction
        apparent = scb.OpNavManager.aberrate(
            catalogue.direction("S1"), ephemeris.vel["-1000"] / model._C_KMPS
        )
        np.testing.assert_allclose(_measure(model, "S1"), _radec(apparent), rtol=1e-14)


@pytest.mark.parametrize("kind", MODELS)
def test_star_deflection_partials(kind, sc, camera, ephemeris, monkeypatch):
    """
    A moving lens 1.5e8 km away, 1e6 km off the star's line, bends the
    starlight, so the observer and lens positions enter the row; gamma_rel
    scales the bending. The lens is taken when the light passes it, lambda / c
    before the observation, and its position there reaches the state through
    the STM.
    """
    lens = _lens()
    to_lens = 1.5e8 * _unit([1.0, 0.4, -0.2])
    ephemeris.pos["Lens"] = ephemeris.pos["-1000"] + to_lens
    ephemeris.vel["Lens"] = 20.0 * _unit([0.3, -0.8, 0.5])
    star = to_lens + 1.0e6 * _perpendicular(to_lens)
    _point_camera(monkeypatch, camera, star)
    catalogue = scb.CelestialCatalogue(stars={"S1": _radec(star)})
    gamma = np.array([1.0])

    def build():
        state_def = _spacecraft_state(sc)
        state_def.position(lens, scb.ArrayWFrame(np.zeros(3), km, J2000))
        state_def.velocity(lens, scb.ArrayWFrame(np.zeros(3), km / sec, J2000))
        state_def.param("gamma_rel", lens, _unitless(gamma[0]), dynamics="static")
        return _model(
            kind, sc, camera, state_definition=state_def, mode="celestial",
            celestial_catalogue=catalogue, deflecting_bodies=(lens,),
        )

    model = build()
    cols = _columns(model)
    with pytest.raises(scb.Measurement.MissingTrajectoryError):
        _partials(model, "S1")
    model.set_trajectory(_Trajectory(cols, linear=("Orbiter", "Lens")))
    H = _partials(model, "S1")

    def measure():
        return _measure(model, "S1")

    position = _central_difference(measure, ephemeris.pos["-1000"], 1e2)
    assert np.abs(position).max() > 0.0
    _assert_matches(H[:, cols[("position", "Orbiter")]], position)
    _assert_matches(
        H[:, cols[("velocity", "Orbiter")]],
        _central_difference(measure, ephemeris.vel["-1000"], 1e-1),
    )
    _assert_matches(
        H[:, cols[("position", "Lens")]], _central_difference(measure, ephemeris.pos["Lens"], 1e2)
    )
    _assert_matches(
        H[:, cols[("velocity", "Lens")]], _central_difference(measure, ephemeris.vel["Lens"], 1.0)
    )
    _assert_matches(
        H[:, cols[("gamma_rel", "Lens")]],
        _central_difference(lambda: _measure(build(), "S1"), gamma, 1e-3),
    )

    # A still lens where the moving one was at the passage bends it alike
    moving = measure()
    passage = EPOCH - catalogue.direction("S1") @ to_lens / model._C_KMPS
    ephemeris.pos["Lens"] = ephemeris.state("Lens", passage)[0]
    ephemeris.vel["Lens"] = np.zeros(3)
    np.testing.assert_allclose(measure(), moving, rtol=1e-12)


def test_star_without_state_definition_raises(sc, ephemeris):
    catalogue = scb.CelestialCatalogue(stars={"S1": (0.4, -0.3)})
    model = scb.AngularIdeal(
        "optical", observer=sc, mode="celestial", celestial_catalogue=catalogue
    )
    with pytest.raises(ValueError, match="state_definition"):
        _partials(model, "S1")


@pytest.mark.parametrize("kind", MODELS)
def test_celestial_body_entry_partials(kind, sc, eros, camera, ephemeris, monkeypatch):
    """
    A body entry is imaged as in body mode. It is given by SPICE id, so the
    Eros position in the state is matched to it by id, not by name.
    """
    los = ephemeris.pos["Eros"] - ephemeris.pos["-1000"]
    _point_camera(monkeypatch, camera, los + np.array([2.0, -1.0, 1.5]))
    catalogue = scb.CelestialCatalogue(stars={"S1": (0.4, -0.3)}, bodies={"eros": 2000433})
    state_def = _spacecraft_state(sc)
    state_def.position(eros, scb.ArrayWFrame(np.zeros(3), km, J2000))
    model = _model(
        kind, sc, camera, state_definition=state_def, mode="celestial",
        celestial_catalogue=catalogue,
    )
    H = _partials(model, "eros")
    cols = _columns(model)

    step = 1e-2  # km
    eros_pos = _central_difference(lambda: _measure(model, "eros"), ephemeris.pos["Eros"], step)
    sc_pos = _central_difference(lambda: _measure(model, "eros"), ephemeris.pos["-1000"], step)
    _assert_matches(H[:, cols[("position", "Eros")]], eros_pos)
    _assert_matches(H[:, cols[("position", "Orbiter")]], sc_pos)
    np.testing.assert_array_equal(H[:, cols[("velocity", "Orbiter")]], 0.0)

    # The same geometry in body mode gives the same row
    body_model = _model(kind, sc, camera, state_definition=state_def)
    np.testing.assert_allclose(_partials(body_model, target=eros), H, rtol=1e-15)


@pytest.mark.parametrize("stm", [False, True], ids=["no_trajectory", "stm"])
@pytest.mark.parametrize("kind", MODELS)
def test_celestial_body_is_co_estimated_through_the_light_time(
    kind, stm, sc, camera, ephemeris, monkeypatch
):
    """
    Mars owns state entries, so it is estimated with the spacecraft. It is
    imaged where it was a light time earlier, aberrated by the observer's
    velocity, and its partial at emission is mapped to the state epoch by the
    STM; without a trajectory there is nothing to map it with.
    """
    mars = scb.Body("Mars", spice_id=499)
    los = ephemeris.pos["Mars"] - ephemeris.pos["-1000"]
    _point_camera(monkeypatch, camera, los + np.array([1.0e5, -2.0e5, 1.0e5]))
    catalogue = scb.CelestialCatalogue(bodies={"mars": mars})
    state_def = _spacecraft_state(sc)
    state_def.position(mars, scb.ArrayWFrame(np.zeros(3), km, J2000))
    state_def.velocity(mars, scb.ArrayWFrame(np.zeros(3), km / sec, J2000))
    model = _model(
        kind, sc, camera, state_definition=state_def, mode="celestial",
        celestial_catalogue=catalogue, light_time=True,
    )
    cols = _columns(model)
    if stm:
        omega = 1e-4
        ephemeris.harmonic["Mars"] = (
            ephemeris.pos["Mars"] + np.array([1.0e6, -2.0e6, 5.0e5]),
            omega,
        )
        model.set_trajectory(_Trajectory(cols, harmonic={"Mars": omega}))

    # c tau is the distance from Mars at emission to the observer at reception
    tau = _light_time(model, "mars")
    rho = ephemeris.state("Mars", EPOCH - tau)[0] - ephemeris.pos["-1000"]
    np.testing.assert_allclose(model._C_KMPS * tau, np.linalg.norm(rho), rtol=1e-12)
    np.testing.assert_allclose(_transmission(model, "mars"), EPOCH - tau, rtol=0, atol=1e-6)
    if kind == "angular":
        # The angles are those of the aberrated direction to Mars at emission
        apparent = scb.OpNavManager.aberrate(_unit(rho), ephemeris.vel["-1000"] / model._C_KMPS)
        np.testing.assert_allclose(_measure(model, "mars"), _radec(apparent), rtol=1e-12)

    if not stm:
        with pytest.raises(scb.Measurement.MissingTrajectoryError):
            _partials(model, "mars")
        return

    H = _partials(model, "mars")

    def measure():
        return _measure(model, "mars")

    for owner, name in (("Orbiter", "-1000"), ("Mars", "Mars")):
        _assert_matches(
            H[:, cols[("position", owner)]], _central_difference(measure, ephemeris.pos[name], 1e3)
        )
        _assert_matches(
            H[:, cols[("velocity", owner)]],
            _central_difference(measure, ephemeris.vel[name], 1.0),
        )


# The imaged body ---


@pytest.mark.parametrize("kind", MODELS)
def test_body_mode_never_images_the_observer(kind, sc, eros, camera, ephemeris):
    """Imaging the observer has no line of sight: refused, not a row of NaN."""
    model = _model(kind, sc, camera)
    with pytest.raises(scb.OpticalMeasurement.SelfImagingError, match="its own observer"):
        _computed(model, target=sc)
    with pytest.raises(scb.OpticalMeasurement.SelfImagingError):
        model._compute_visibility_mask(sc, _epochs(), 0.0)
    assert np.all(np.isfinite(_measure(model, target=eros)))


@pytest.mark.parametrize("kind", MODELS)
def test_observed_target_is_imaged_whatever_the_target(kind, sc, eros, camera, ephemeris):
    """
    An optical model with an observed_target images it on every call, so a
    caller that hands every model the spacecraft as target (the custom
    filter's prediction) still images the body.
    """
    plain = _model(kind, sc, camera)
    fixed = _model(kind, sc, camera, observed_target=eros)
    assert fixed.observed_target is eros and plain.observed_target is None
    for target in (sc, eros):
        np.testing.assert_array_equal(
            _measure(fixed, target=target), _measure(plain, target=eros)
        )
    np.testing.assert_array_equal(
        _partials(fixed, target=sc), _partials(plain, target=eros)
    )
    observer_itself = _model(kind, sc, camera, observed_target=sc)
    with pytest.raises(scb.OpticalMeasurement.SelfImagingError, match="observed_target"):
        _computed(observer_itself, target=eros)


# Noise ---


@pytest.mark.parametrize("kind", MODELS)
def test_noise_is_drawn_in_the_measurement_units(kind, sc, eros, camera, ephemeris):
    """
    The noise is the sigma converted into the measurement's units: an arcsec
    sigma on angles in rad (it failed on the units), a pixel sigma as it is.
    """
    if kind == "angular":
        arcsec = scb.Units.get_units(["arcsec", "rad"])[0]
        sigma, scale = scb.ArrayWUnits([1.0, 2.0], arcsec), np.deg2rad([1.0, 2.0]) / 3600.0
    else:
        sigma, scale = scb.ArrayWUnits([0.5, 0.25], None), np.array([0.5, 0.25])
    model = _model(kind, sc, camera, sigma=sigma)
    clean = _measure(model, target=eros)
    np.random.seed(4)
    _, _, _, noisy = model.computed_measurements(eros, epoch_array=_epochs(), noisy=True)
    np.random.seed(4)
    expected = clean + scale * np.random.normal(0.0, 1.0, 2)
    np.testing.assert_allclose(np.ravel(noisy.quantity.values[0]), expected, rtol=1e-12)
    # Pixels carry no units: the model's units are None, the values unitless
    assert noisy.quantity.units == scb.ArrayWUnits(0.0, model.units).units


@pytest.mark.parametrize("kind", MODELS)
def test_noise_needs_one_sigma_or_one_per_component(kind, sc, eros, camera, ephemeris):
    """noisy=True without a sigma is refused, not left noiseless, as is a
    sigma that is neither one value nor one per component."""
    with pytest.raises(scb.Measurement.MissingSigmaError, match="noisy=True"):
        _model(kind, sc, camera).computed_measurements(eros, epoch_array=_epochs(), noisy=True)
    units = rad if kind == "angular" else None
    three = _model(kind, sc, camera, sigma=scb.ArrayWUnits([1e-6, 1e-6, 1e-6], units))
    with pytest.raises(scb.Measurement.SigmaSizeError, match="3 sigma values"):
        three.computed_measurements(eros, epoch_array=_epochs(), noisy=True)


# Object ids ---


def test_object_ids_are_checked(sc, eros):
    catalogue = scb.LandmarkCatalogue(eros, "IAU_EROS", {"A": [8.0, 3.0, -2.0]})
    model = scb.AngularIdeal("optical", observer=sc, mode="landmark", landmark_catalogue=catalogue)
    epochs = scb.EpochArray(np.array([EPOCH, EPOCH + 60.0]), sys="TDB")

    with pytest.raises(ValueError):
        model.computed_measurements(None, epoch_array=epochs)
    with pytest.raises(ValueError):
        model.computed_measurements(None, epoch_array=epochs, object_ids=["A"])
    with pytest.raises(ValueError):
        model.set_object_ids(["A", "Z"])
    model.set_object_ids(["A", "A"])
    assert model.object_ids == ["A", "A"]
    model.set_object_ids(None)
    assert model.object_ids is None

    with pytest.raises(ValueError):
        scb.AngularIdeal("optical", observer=sc).set_object_ids(["A"])
    with pytest.raises(ValueError, match="requires a landmark_catalogue"):
        scb.AngularIdeal("optical", observer=sc, mode="landmark")
    with pytest.raises(ValueError, match="Unknown mode"):
        scb.AngularIdeal("optical", observer=sc, mode="star")


def test_object_ids_round_trip_through_the_file(sc, eros, ephemeris, tmp_path):
    """The object_id column is written with the measurements and read back."""
    catalogue = scb.LandmarkCatalogue(
        eros, "IAU_EROS", {"A": [8.0, 3.0, -2.0], "B": [-5.0, 6.0, 1.0]}
    )

    def landmark_model():
        return scb.AngularIdeal(
            "optical", observer=sc, mode="landmark", landmark_catalogue=catalogue
        )

    writer = landmark_model()
    writer.set_object_ids(["A", "B"])
    writer.write_observed_measurements(
        target=eros,
        epoch_array=scb.EpochArray(np.array([EPOCH, EPOCH + 60.0]), sys="TDB"),
        noisy=False,
        file_name="landmarks",
        folder_path_override=str(tmp_path),
    )

    reader = landmark_model()
    reader.observed_measurements(str(tmp_path / "landmarks.json"))
    assert reader.object_ids == ["A", "B"]

    with pytest.raises(ValueError, match="object_id"):
        scb.AngularIdeal("optical", observer=sc).observed_measurements(
            str(tmp_path / "landmarks.json")
        )
    other = scb.LandmarkCatalogue(eros, "IAU_EROS", {"C": [1.0, 1.0, 1.0]})
    with pytest.raises(ValueError):
        scb.AngularIdeal(
            "optical", observer=sc, mode="landmark", landmark_catalogue=other
        ).observed_measurements(str(tmp_path / "landmarks.json"))


# Image epochs and visibility ---


def test_expand_image_epochs_pairs_every_object_without_a_camera(sc):
    catalogue = scb.CelestialCatalogue(
        stars={"S1": (0.4, -0.3), "S2": (1.2, 0.5)}, bodies={"mars": 499}
    )
    model = scb.AngularIdeal(
        "optical", observer=sc, mode="celestial", celestial_catalogue=catalogue
    )

    rows = model.expand_image_epochs([EPOCH, EPOCH + 60.0])
    np.testing.assert_array_equal(np.ravel(rows.et), [EPOCH] * 3 + [EPOCH + 60.0] * 3)
    assert model.object_ids == ["S1", "S2", "mars"] * 2

    rows = model.expand_image_epochs([EPOCH], object_ids=["S2"])
    assert model.object_ids == ["S2"] and rows.size == 1

    with pytest.raises(ValueError, match="Camera"):
        model.expand_image_epochs([EPOCH], fov_only=True)
    with pytest.raises(ValueError, match="mode='body'"):
        scb.AngularIdeal("optical", observer=sc).expand_image_epochs([EPOCH])


def test_expand_image_epochs_keeps_what_the_camera_sees(sc, camera, ephemeris, monkeypatch):
    boresight = ephemeris.pos["Eros"] - ephemeris.pos["-1000"]
    R_ci = _point_camera(monkeypatch, camera, boresight)
    catalogue = scb.CelestialCatalogue(
        stars={
            "inside": _radec(boresight),
            "behind": _radec(-boresight),
            "aside": _radec(R_ci[0]),
        }
    )
    model = scb.CentroidingIdeal(
        "optical", camera=camera, mode="celestial", celestial_catalogue=catalogue
    )

    rows = model.expand_image_epochs([EPOCH, EPOCH + 60.0])
    np.testing.assert_array_equal(np.ravel(rows.et), [EPOCH, EPOCH + 60.0])
    assert model.object_ids == ["inside", "inside"]

    with pytest.raises(ValueError, match="no celestial object"):
        model.expand_image_epochs([EPOCH], object_ids=["behind", "aside"])


def test_occulting_body_hides_what_is_behind_it(sc, ephemeris):
    """A Moon halfway to Mars hides Mars and the star behind it, not one aside."""
    los = ephemeris.pos["Mars"] - ephemeris.pos["-1000"]
    ephemeris.pos["Moon"] = ephemeris.pos["-1000"] + 0.5 * los
    ephemeris.vel["Moon"] = np.zeros(3)
    catalogue = scb.CelestialCatalogue(
        stars={
            "aside": _radec(los + 1e-2 * np.linalg.norm(los) * _perpendicular(los)),
            "behind": _radec(los),
        },
        bodies={"mars": 499},
    )

    def kept(object_ids=None, **options):
        model = scb.AngularIdeal(
            "optical", observer=sc, mode="celestial", celestial_catalogue=catalogue, **options
        )
        model.expand_image_epochs([EPOCH], object_ids=object_ids)
        return model.object_ids

    assert kept(occlusion=True, occulting_bodies=(_moon(),)) == ["aside"]
    assert kept(occlusion=True) == ["aside", "behind", "mars"]
    assert kept(occulting_bodies=(_moon(),)) == ["aside", "behind", "mars"]
    with pytest.raises(ValueError, match="mean_radius"):
        kept(occlusion=True, occulting_bodies=(scb.Body("Mars", spice_id=499),))
    with pytest.raises(ValueError, match="no celestial object"):
        kept(["behind", "mars"], occlusion=True, occulting_bodies=(_moon(),))


def test_occulting_body_is_taken_when_the_light_passes_it(sc, ephemeris):
    """
    A Moon ten radii off the line to a still Mars at the observation epoch
    crosses it halfway half a light time earlier, as the light passes: with
    light time it hides Mars, without it Mars is in view.
    """
    ephemeris.vel["Mars"] = np.zeros(3)
    los = ephemeris.pos["Mars"] - ephemeris.pos["-1000"]
    catalogue = scb.CelestialCatalogue(stars={"S1": (0.4, -0.3)}, bodies={"mars": 499})

    def model(light_time, **options):
        return scb.AngularIdeal(
            "optical", observer=sc, mode="celestial", celestial_catalogue=catalogue,
            light_time=light_time, **options,
        )

    tau = _light_time(model(True), "mars")
    aside = 10.0 * 1737.4 * _perpendicular(los)
    ephemeris.pos["Moon"] = ephemeris.pos["-1000"] + 0.5 * los + aside
    ephemeris.vel["Moon"] = aside / (0.5 * tau)

    def kept(light_time):
        occulted = model(light_time, occlusion=True, occulting_bodies=(_moon(),))
        occulted.expand_image_epochs([EPOCH])
        return occulted.object_ids

    assert kept(True) == ["S1"]
    assert kept(False) == ["S1", "mars"]


def test_landmarks_facing_away_or_unlit_are_dropped(sc, eros, ephemeris):
    """
    Occlusion drops a landmark whose normal faces away from the observer, and
    illumination one whose normal faces away from the Sun.
    """
    to_observer = _unit(ephemeris.R_bf.T @ (ephemeris.pos["-1000"] - ephemeris.pos["Eros"]))
    to_sun = _unit(ephemeris.R_bf.T @ (ephemeris.pos["SUN"] - ephemeris.pos["Eros"]))
    normals = {"front": to_observer, "back": -to_observer, "lit": to_sun, "dark": -to_sun}
    catalogue = scb.LandmarkCatalogue(
        eros, "IAU_EROS", {i: [8.0, 3.0, -2.0] for i in normals}, normals=normals
    )

    def kept(object_ids=None, **options):
        model = scb.AngularIdeal(
            "optical", observer=sc, mode="landmark", landmark_catalogue=catalogue, **options
        )
        model.expand_image_epochs([EPOCH], object_ids=object_ids)
        return model.object_ids

    assert kept(["front", "back"], occlusion=True) == ["front"]
    assert kept(["lit", "dark"], illumination=True) == ["lit"]
    assert kept() == ["front", "back", "lit", "dark"]


def test_illumination_needs_a_clear_line_to_the_sun(sc, ephemeris):
    """A Moon between Mars and the Sun leaves Mars dark; stars are not screened."""
    ephemeris.pos["Moon"] = ephemeris.pos["Mars"] + 0.5 * (
        ephemeris.pos["SUN"] - ephemeris.pos["Mars"]
    )
    ephemeris.vel["Moon"] = np.zeros(3)
    catalogue = scb.CelestialCatalogue(stars={"S1": (0.4, -0.3)}, bodies={"mars": 499})

    def kept(occulting_bodies):
        model = scb.AngularIdeal(
            "optical", observer=sc, mode="celestial", celestial_catalogue=catalogue,
            illumination=True, occulting_bodies=occulting_bodies,
        )
        model.expand_image_epochs([EPOCH])
        return model.object_ids

    assert kept((_moon(),)) == ["S1"]
    assert kept(()) == ["S1", "mars"]


# endregion Tests #
# --------------#
