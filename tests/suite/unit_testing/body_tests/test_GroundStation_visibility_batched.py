# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==================================================================#
#  GroundStation.station_visibility: batched SPICE queries         #
# ==================================================================#
"""The batched station_visibility gives the numbers the per-epoch version gave.

Only the test kernels (naif0012, de440s) are needed: the table stations are
fixed in IAU_EARTH (IAU_MOON for a lunar one), whose rotation a text PCK written
here defines, and the kernel station is an SPK written here, turning with the
Earth in ECLIPJ2000 axes. They look at the Moon or the Sun, which rise and set.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import spiceypy as spice

import scarabaeus as scb

T0 = 581000000.0  # 2018-06-01
ETS = T0 + 600.0 * np.arange(300)  # two days every 10 minutes
STATION_ID = 399901
MOON, SUN = SimpleNamespace(spice_id=301), SimpleNamespace(spice_id=10)
POSITION = np.array([-2353.6, -4641.3, 3677.0])  # km, roughly DSS-14


def old_station_visibility(gs, target, ets, elevation_mask=10.0, frame="J2000", origin="EARTH"):
    """station_visibility as it was before the batching: one SPICE call per epoch."""
    obs_pos = np.array([gs._nominal_state(t, frame)[:3] + gs._centre_offset(t, frame, origin) for t in ets])
    tgt_pos = np.array([spice.spkezr(str(target.spice_id), t, frame, "None", origin)[0][:3] for t in ets])
    delta = tgt_pos - obs_pos
    obs_norm = np.linalg.norm(obs_pos, axis=1)
    delta_norm = np.linalg.norm(delta, axis=1)
    cos_theta = np.clip(np.sum(delta * obs_pos, axis=1) / (obs_norm * delta_norm), -1.0, 1.0)
    elevation = np.degrees(np.pi / 2.0 - np.arccos(cos_theta))
    obs_unit = obs_pos / obs_norm[:, None]
    delta_unit = delta / delta_norm[:, None]
    delta_horiz = delta_unit - np.sum(delta_unit * obs_unit, axis=1)[:, None] * obs_unit
    z_axis = np.array([0.0, 0.0, 1.0])
    north = z_axis - np.sum(z_axis * obs_unit, axis=1)[:, None] * obs_unit
    north /= np.linalg.norm(north, axis=1)[:, None]
    east = np.cross(obs_unit, north)
    azimuth = np.degrees(np.arctan2(np.sum(delta_horiz * east, axis=1), np.sum(delta_horiz * north, axis=1))) % 360.0
    return elevation >= elevation_mask, elevation, azimuth


PCK = """KPL/PCK
\\begindata
BODY399_POLE_RA  = ( 0.       -0.641      0. )
BODY399_POLE_DEC = ( 90.      -0.557      0. )
BODY399_PM       = ( 190.147  360.9856235 0. )
BODY301_POLE_RA  = ( 269.9949  0.0031     0. )
BODY301_POLE_DEC = ( 66.5392   0.0130     0. )
BODY301_PM       = ( 38.3213   13.17635815 0. )
\\begintext
"""


@pytest.fixture(scope="module")
def station_kernel(tmp_path_factory):
    """The Earth and Moon rotation (text PCK), and an SPK for a station turning with the Earth in ECLIPJ2000 axes."""
    folder = tmp_path_factory.mktemp("station")
    pck = folder / "rotation.tpc"
    pck.write_text(PCK)
    spice.furnsh(str(pck))
    path = str(folder / "station.bsp")
    epochs = np.arange(T0 - 3600.0, ETS[-1] + 3600.0, 300.0)
    omega = 7.2921159e-5
    angle = omega * (epochs - T0)
    radius, z = np.hypot(*POSITION[:2]), POSITION[2]
    states = np.column_stack([radius * np.cos(angle), radius * np.sin(angle), np.full(angle.size, z),
                              -radius * omega * np.sin(angle), radius * omega * np.cos(angle), np.zeros(angle.size)])
    handle = spice.spkopn(path, "station", 0)
    spice.spkw09(handle, STATION_ID, 399, "ECLIPJ2000", epochs[0], epochs[-1], "station", 7, epochs.size,
                 states.tolist(), epochs.tolist())
    spice.spkcls(handle)
    spice.furnsh(path)
    yield path
    spice.unload(path)
    spice.unload(str(pck))


def stations():
    """(id, station) pairs covering every branch of the batched station positions."""
    return {
        "kernel station": lambda: scb.GroundStation("KERNEL", STATION_ID, body_fixed_frame="ECLIPJ2000"),
        "table station": lambda: scb.GroundStation("TABLE", 399902, body_fixed_frame="IAU_EARTH",
                                                   body_fixed_position=POSITION),
        "moving table station": lambda: scb.GroundStation(
            "MOVING", 399903, body_fixed_frame="IAU_EARTH", body_fixed_position=POSITION,
            body_fixed_velocity=np.array([1e-6, -2e-6, 3e-6]), position_epoch=T0),
        "station on the Moon": lambda: scb.GroundStation("LUNAR", 301901, central_body="MOON", body_fixed_frame="IAU_MOON",
                                                         body_fixed_position=np.array([1737.4, 0.0, 0.0])),
        "barycentric (epoch by epoch)": lambda: scb.GroundStation(
            "BARYCENTRIC", 399904, body_fixed_frame="IAU_EARTH", body_fixed_position=POSITION,
            barycentric_transformation=True),
    }


@pytest.mark.parametrize("name", list(stations()))
@pytest.mark.parametrize("target", [MOON, SUN], ids=["Moon", "Sun"])
@pytest.mark.parametrize("frame", ["J2000", "IAU_EARTH"])
def test_batched_visibility_is_the_per_epoch_visibility(station_kernel, name, target, frame):
    gs = stations()[name]()
    epochs = scb.EpochArray(ETS, sys="TDB")
    visible, elevation, azimuth = gs.station_visibility(target, epochs, return_angles=True, frame=frame)
    old_visible, old_elevation, old_azimuth = old_station_visibility(gs, target, ETS, frame=frame)
    # The same SPICE calls and the same arithmetic: the same numbers, not close ones
    np.testing.assert_array_equal(elevation, old_elevation)
    np.testing.assert_array_equal(azimuth, old_azimuth)
    np.testing.assert_array_equal(visible, old_visible)
    if name != "station on the Moon":  # the Moon turns once a month, too slowly for two days
        assert 0 < visible.mean() < 1  # the target rises and sets: the comparison covers both


@pytest.mark.parametrize("name", list(stations()))
def test_batched_station_positions_are_the_per_epoch_positions(station_kernel, name):
    gs = stations()[name]()
    old = np.array([gs._nominal_state(t, "J2000")[:3] + gs._centre_offset(t, "J2000", "EARTH") for t in ETS])
    np.testing.assert_array_equal(gs._station_positions(ETS, "J2000", "EARTH"), old)


def test_a_single_epoch_still_gives_scalars(station_kernel):
    gs = stations()["kernel station"]()
    visible, elevation, azimuth = gs.station_visibility(MOON, scb.EpochArray(ETS[:1], sys="TDB"), return_angles=True)
    assert isinstance(visible, bool) and isinstance(elevation, float) and isinstance(azimuth, float)
    _, old_elevation, old_azimuth = old_station_visibility(gs, MOON, ETS[:1])
    assert (elevation, azimuth) == (old_elevation[0], old_azimuth[0])


def test_a_given_target_position_replaces_the_spice_query(station_kernel):
    gs = stations()["kernel station"]()
    epochs = scb.EpochArray(ETS, sys="TDB")
    moon = spice.spkezr("301", ETS, "J2000", "NONE", "EARTH")[0][:, :3]
    queried = gs.station_visibility(MOON, epochs, return_angles=True)
    given = gs.station_visibility(None, epochs, return_angles=True, target_position=moon)
    for a, b in zip(queried, given):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="rows"):
        gs.station_visibility(None, epochs, target_position=moon[:-1])
