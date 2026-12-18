# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =======================================#
#  Unit Tests for the Spacecraft class  #
# =======================================#

import scarabaeus as scb
import numpy as np
import pytest
import spiceypy as spice

km, kg, sec = scb.Units.get_units(["km", "kg", "sec"])
J2000 = scb.Frame("J2000")

# A spacecraft whose C-kernel holds a fixed attitude over [CK_T0, CK_T0 + 600] s
CK_SC_ID = -1009
CK_T0 = 9.5e8
CK_CMAT = spice.eul2m(0.3, 1.1, -0.7, 3, 1, 3)

# --------------------#
# region    Fixtures #
# --------------------#


# endregion Fixtures #
# --------------------#
def write_test_sclk(path, spice_id):
    """An SCLK kernel for ``spice_id`` that counts 65536 ticks per TDB second."""
    n = -spice_id
    path.write_text(
        "\\begindata\n"
        "SCLK_KERNEL_ID = ( @2000-01-01/00:00 )\n"
        f"SCLK_DATA_TYPE_{n} = ( 1 )\nSCLK01_TIME_SYSTEM_{n} = ( 1 )\n"
        f"SCLK01_N_FIELDS_{n} = ( 2 )\nSCLK01_MODULI_{n} = ( 4294967296 65536 )\n"
        f"SCLK01_OFFSETS_{n} = ( 0 0 )\nSCLK01_OUTPUT_DELIM_{n} = ( 1 )\n"
        f"SCLK_PARTITION_START_{n} = ( 0.0 )\n"
        f"SCLK_PARTITION_END_{n} = ( 2.8147497671065E+14 )\n"
        f"SCLK01_COEFFICIENTS_{n} = ( 0.0 0.0 1.0 )\n\\begintext\n"
    )


def write_test_ck(path, spice_id, frame_id, t0, cmat, angular_velocity):
    """A type-3 C-kernel holding ``cmat`` over [t0, t0 + 600] s, with or
    without angular velocity."""
    nodes = np.arange(t0, t0 + 601.0, 60.0)
    ticks = np.array([spice.sce2c(spice_id, float(t)) for t in nodes])
    quats = np.tile(spice.m2q(cmat), (len(nodes), 1))
    handle = spice.ckopn(str(path), "attitude", 0)
    spice.ckw03(handle, ticks[0], ticks[-1], frame_id, "J2000", angular_velocity,
                "attitude", len(ticks), ticks, quats, np.zeros((len(ticks), 3)),
                1, [ticks[0]])
    spice.ckcls(handle)


@pytest.fixture(scope="class")
def attitude_kernels(tmp_path_factory):
    """The clock of CK_SC_ID and a C-kernel of its attitude that carries no
    angular velocity."""
    tmp = tmp_path_factory.mktemp("sc_attitude")
    sclk, ck = tmp / "sc.tsc", tmp / "sc.bc"
    write_test_sclk(sclk, CK_SC_ID)
    spice.furnsh(str(sclk))
    write_test_ck(ck, CK_SC_ID, CK_SC_ID * 1000, CK_T0, CK_CMAT, False)
    spice.furnsh(str(ck))
    yield
    for path in (ck, sclk):
        spice.unload(str(path))


@pytest.fixture
def sc_area():
    return scb.ArrayWUnits(1e-06, km**2)


@pytest.fixture
def sc_ref_coeff():
    return scb.ArrayWUnits(1.5, None)


# construction
@pytest.fixture
def sc(sc_area, sc_ref_coeff):
    """Define spacecraft"""
    return scb.Spacecraft(
        "orbiter_ref_it1",
        -1001,
        scb.ArrayWUnits(2000.0, kg),
        sc_area,
        sc_ref_coeff,)


class TestInitialization:
    def test_initialization(self, sc_area, sc_ref_coeff):
        """Verifies construction, including the thruster and body_fixed_frame_id properties."""
        name = "orbiter_ref_it1"
        spice_id = -1001
        tot_mass = scb.ArrayWUnits(2000.0, kg)
        thruster = "dummy_thruster_obj"
        body_fixed_frame_id = 12345
        spacecraft = scb.Spacecraft(
            name, spice_id, tot_mass, sc_area, sc_ref_coeff,
            thruster=thruster, body_fixed_frame_id=body_fixed_frame_id,
        )

        assert spacecraft._name == name
        assert spacecraft._spice_id == spice_id
        assert spacecraft.mass_profile is tot_mass
        assert spacecraft.mass_poly_deg == scb.Body.MASS_POLY_DEG
        assert spacecraft.area == sc_area
        assert spacecraft._ref_coeff == sc_ref_coeff
        assert spacecraft.thruster == thruster
        assert spacecraft.body_fixed_frame_id == body_fixed_frame_id

    def test_body_fixed_frame_id_invalid_type(self, sc):
        """Verifies TypeError when body_fixed_frame_id is set to a non-int."""
        with pytest.raises(TypeError, match="body_fixed_frame_id"):
            sc.body_fixed_frame_id = "not an int"


class TestInstrumentManagement:
    def test_add(self, sc):
        """
        Verifies that instruments can be added to the spacecraft.
        """
        # create instrument
        name = "sc_unit_antenna"
        test_antenna = scb.Antenna(name, turn_ratio=880.0 / 749.0, spice_id=-9901)

        # add instrument to spacecraft
        sc.add_instrument([test_antenna])

        # ensure instrument is stored in spacecraft
        assert test_antenna in sc.instrument_list

    def test_dependent_spice_ids(self, sc):
        """
        Verifies that dependent spice ids are correctly returned.
        """
        # create instrument
        name = "sc_unit_antenna"
        test_antenna = scb.Antenna(name, turn_ratio=880.0 / 749.0, spice_id=-9901)

        # add instrument to spacecraft
        sc.add_instrument([test_antenna])

        # ensure dependent spice ids are correct
        dependent_ids = sc.get_dependent_spice_ids()
        assert test_antenna.spice_id in dependent_ids["instruments"]


class TestGetAttitude:
    @pytest.mark.parametrize(
        "from_frame, tol, expected",
        [("not a frame", 0, TypeError), (J2000, "not an int", TypeError)],
        ids=["Invalid from_frame Type", "Invalid tol Type"],
    )
    def test_invalid_args(self, sc, from_frame, tol, expected):
        """Verifies TypeError for a non-Frame from_frame and a non-int tol."""
        epoch = scb.EpochArray(0.0, "TDB")
        with pytest.raises(expected):
            sc.get_attitude(from_frame, epoch, tol)

    def test_returns_quaternion(self, tmp_path):
        """
        Verifies that get_attitude returns a 4-element quaternion derived
        from a synthetic CK segment (via write_ck_type3, reusing Cassini's
        SCLK already in the locked generic kernel set).
        """
        sc_attitude = scb.Spacecraft("CASSINI_TEST_SC", -82)

        et0 = scb.SpiceManager.cal2et("2024 JAN 01 00:00:00")
        et_list = [et0 + 60.0 * i for i in range(5)]
        quats = np.tile([1.0, 0.0, 0.0, 0.0], (5, 1))
        avvs = np.tile([0.001, 0.002, 0.003], (5, 1))

        ck_path = str(tmp_path / "test_sc_attitude.bc")
        try:
            scb.SpiceManager.write_ck_type3(
                ck_path, inst_id=-82000, ref_frame="J2000", sclk_id=-82,
                et_list=et_list, quats=quats, avvs=avvs, segid="TEST SC ATTITUDE SEG",
            )
            epoch = scb.EpochArray(et0 + 120.0, "TDB")
            q = sc_attitude.get_attitude(J2000, epoch)

            assert isinstance(q, np.ndarray)
            assert q.shape == (4,)
        finally:
            scb.SpiceManager.unload_kernel_from_pool(ck_path)


@pytest.mark.usefixtures("attitude_kernels")
class TestGetAttitudeFromCK:
    """The attitude read from a C-kernel, and the error when SPICE has none."""

    @pytest.fixture
    def sc_ck(self):
        return scb.Spacecraft(f"ck_attitude_sc_{-CK_SC_ID}", CK_SC_ID)

    def test_reads_a_ck_without_angular_velocity(self, sc_ck):
        """Only the rotation is asked for, so a C-kernel whose segments carry
        no angular velocity serves as well."""
        q = sc_ck.get_attitude(J2000, scb.EpochArray(CK_T0 + 100.0, "TDB"))

        np.testing.assert_allclose(spice.q2m(q), CK_CMAT, atol=1e-15)

    def test_raises_when_spice_has_no_attitude(self, sc_ck):
        """No attitude is assumed in place of the one SPICE cannot give."""
        with pytest.raises(scb.SpiceManager.AttitudeLookupError,
                           match=f"frame ID {CK_SC_ID * 1000}"):
            sc_ck.get_attitude(J2000, CK_T0 + 5000.0)

    def test_ck_dcm_raises_too(self, sc_ck):
        """The force models' CK attitude goes through get_attitude."""
        with pytest.raises(scb.SpiceManager.AttitudeLookupError):
            scb.DynamicalUtils.ck_dcm(sc_ck, CK_T0 - 5000.0)
        np.testing.assert_allclose(
            scb.DynamicalUtils.ck_dcm(sc_ck, CK_T0 + 100.0), CK_CMAT.T, atol=1e-15
        )


class TestInertialToBodyDCMNadirPointingSun:
    @pytest.mark.parametrize(
        "case",
        ["keyed_by_spice_id", "plain_velocity_key_raw_list", "frame_as_string", "missing_velocity"],
        ids=["Keyed by (velocity, spice_id)", "Plain 'velocity' Key (Raw List)",
             "Frame Given as String", "Missing Velocity Raises KeyError"],
    )
    def test_inertial_to_body_DCM_nadirPointingSun(self, sc, case):
        """
        Verifies the deprecated nadir-to-sun DCM: a velocity keyed by
        ("velocity", spice_id) as an ArrayWUnits, a plain "velocity" key
        given as a raw list, a frame given as a plain string instead of a
        Frame object, and a KeyError when no velocity entry is found. Every
        call warns, and the result is the transpose of
        DynamicalUtils.nadirPointingSun.
        """
        et0 = scb.SpiceManager.cal2et("2024 JAN 01 00:00:00")
        sun2body_pos = scb.ArrayWUnits(np.array([1.0e8, 0.0, 0.0]), km)
        frame = "J2000" if case == "frame_as_string" else J2000

        match case:
            case "keyed_by_spice_id":
                vel = scb.ArrayWUnits(np.array([0.0, 30.0, 0.0]), km / sec)
                current_state = {("velocity", sc.spice_id): vel}
            case "plain_velocity_key_raw_list" | "frame_as_string":
                current_state = {"velocity": [0.0, 30.0, 0.0]}
            case "missing_velocity":
                current_state = {}

        if case == "missing_velocity":
            with pytest.warns(DeprecationWarning), pytest.raises(
                KeyError, match="needs the spacecraft velocity"
            ):
                sc.inertial_to_body_DCM_nadirPointingSun(
                    "EARTH", frame, sun2body_pos, current_state, et0, sc
                )
            return

        with pytest.warns(DeprecationWarning, match="DynamicalUtils.nadirPointingSun"):
            dcm = sc.inertial_to_body_DCM_nadirPointingSun(
                "EARTH", frame, sun2body_pos, current_state, et0, sc
            )
        assert dcm.shape == (3, 3)
        np.testing.assert_allclose(dcm @ dcm.T, np.eye(3), atol=1e-8)

        sun2earth_vel = scb.SpiceManager.get_vel(
            trgt_bdy="EARTH", epoch_time=et0, reference_frame="J2000", obsvr_bdy="SUN"
        ).values
        body2inertial, _, _ = scb.DynamicalUtils.nadirPointingSun(
            sun2body_pos.values, sun2earth_vel + np.array([0.0, 30.0, 0.0])
        )
        np.testing.assert_allclose(dcm, body2inertial.T, atol=1e-15)
# NOTE: old code?
# class TestInertialToBodyDCMNadirPointingToSun:
#     @pytest.mark.parametrize(
#         "case",
#         ["keyed_by_spice_id", "plain_velocity_key_raw_list", "frame_as_string", "missing_velocity"],
#         ids=["Keyed by (velocity, spice_id)", "Plain 'velocity' Key (Raw List)",
#              "Frame Given as String", "Missing Velocity Raises KeyError"],
#     )
#     def test_inertial_to_body_DCM_nadir_pointing_to_sun(self, sc, case):
#         """
#         Verifies the nadir-to-sun DCM computation for a velocity keyed by
#         spice_id, a plain "velocity" key as a raw list, a frame given as a
#         string, and a KeyError when no velocity entry is found.
#         """
#         et0 = scb.SpiceManager.cal2et("2024 JAN 01 00:00:00")
#         sun2body_pos = scb.ArrayWUnits(np.array([1.0e8, 0.0, 0.0]), km)
#         frame = "J2000" if case == "frame_as_string" else J2000

#         match case:
#             case "keyed_by_spice_id":
#                 vel = scb.ArrayWUnits(np.array([0.0, 30.0, 0.0]), km / sec)
#                 current_state = {("velocity", sc.spice_id): vel}
#             case "plain_velocity_key_raw_list" | "frame_as_string":
#                 current_state = {"velocity": [0.0, 30.0, 0.0]}
#             case "missing_velocity":
#                 current_state = {}

#         if case == "missing_velocity":
#             with pytest.raises(KeyError, match="Velocity not found"):
#                 sc.inertial_to_body_DCM_nadir_pointing_to_sun(
#                     "EARTH", frame, sun2body_pos, current_state, et0, sc
#                 )
#             return

#         dcm = sc.inertial_to_body_DCM_nadir_pointing_to_sun(
#             "EARTH", frame, sun2body_pos, current_state, et0, sc
#         )
#         assert dcm.shape == (3, 3)
#         np.testing.assert_allclose(dcm @ dcm.T, np.eye(3), atol=1e-8)
