# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==================================#
#  Unit Tests for the Frame class  #
# ==================================#
import scarabaeus as scb
import numpy as np
import pytest

J2000, ITRF93, ECLIPJ2000, IAUEARTH = scb.Frame.generate_common_frames()
km, kg, sec, hr, day, m, rad, unitless = scb.Units.get_units(
    ["km", "kg", "sec", "hr", "day", "m", "rad", "unitless"]
)

# --------------------#
# region    Fixtures #
# --------------------#

# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
class TestInitialization:
    def test_init(self):
        """
        Verifies that object is constructed correctly.
        """
        Frame_1 = scb.Frame("J2000")

        assert Frame_1._origin is None
        assert Frame_1._name == "J2000"
        assert Frame_1._frame_class == 1
        assert Frame_1._class_id == 1
        # SPICE's own centre for J2000 is kept, privately, for SpiceManager
        assert Frame_1._spice_center == 0

        # exercise the public property getters as well as the private attributes
        assert Frame_1.origin is None
        assert Frame_1.frame_class == 1
        assert Frame_1.class_id == 1
        assert repr(Frame_1) == "J2000"

    def test_invalid_frame_raises(self):
        """
        Verifies that constructing a Frame with an unrecognized name
        raises a ValueError.
        """
        with pytest.raises(ValueError, match="is not in the list of regonized frames"):
            scb.Frame("NOT_A_REAL_FRAME_XYZ")

    def test_disp_properties(self, capsys):
        """disp_properties prints name, ID, origin, class, and class ID, and returns None."""
        pytest.skip('UPDATE')
        Frame_1 = scb.Frame("J2000")
        result = Frame_1.disp_properties()

        assert result is None

        captured = capsys.readouterr()
        assert "Frame Properties" in captured.out
        assert "Frame Name:     J2000" in captured.out
        assert "Frame ID:       1" in captured.out
        assert "Origin:         None" in captured.out
        assert "Frame Class:    1" in captured.out
        assert "Class ID:       1" in captured.out


def test_equality_and_hash():
    """
    Verifies that separately built frames with the same SPICE frame ID
    are equal and hash alike, so they can be combined in ArrayWFrame
    arithmetic and used as set or dict keys, and that other frames and
    non-Frame objects are not equal to them.
    """
    first, second = scb.Frame("J2000"), scb.Frame("J2000")

    assert first is not second
    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second, J2000}) == 1
    assert first != ITRF93
    assert first != "J2000"


class TestGetDCM:
    @pytest.mark.parametrize(
        "a, b, c, expected",
        [
            (
                J2000,
                ITRF93,
                scb.EpochArray(1096804869.182, "TDB"),
                np.array(
                    [
                        [9.7694412361129e-01, 2.1346994242815e-01, -3.2807043600831e-03],
                        [-2.1346855355350e-01, 9.7694963062890e-01, 7.7191827746788e-04],
                        [3.3698642630361e-03, -5.3793810696780e-05, 9.9999432054441e-01],
                    ]
                ),
            ),
            (
                J2000,
                J2000,
                scb.EpochArray(1096804869.182, "TDB"),
                np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            ),
        ],
        ids=["J2000 to ITRF93", "J2000 to J2000"],
    )
    def test_dcm(self, a, b, c, expected):
        """
        Verifies that the correct DCM is returned.
        """
        pytest.skip('KERNEL UPDATE')
        assert np.allclose(a.get_DCM(a, b, c), expected)

    @pytest.mark.parametrize(
        "case",
        ["non_tdb_epoch", "non_square", "non_orthonormal"],
        ids=["Non-TDB Epoch", "Non-Square DCM", "Non-Orthonormal DCM"],
    )
    def test_edge_cases(self, mocker, case):
        """
        Verifies that get_DCM converts a non-TDB epoch to TDB before
        computing the transformation, and raises a ValueError when the
        DCM returned by SpiceManager is not square or not orthonormal.

        A real non-TDB EpochArray is avoided for the conversion case since
        converting one to a different moment in UTC lands outside the
        loaded PCK's coverage window; mocking isolates just the conversion
        behavior instead.
        """
        match case:
            case "non_tdb_epoch":
                tdb_epoch = scb.EpochArray(1096804869.182, "TDB")
                non_tdb_epoch = mocker.MagicMock()
                non_tdb_epoch.system = "UTC"
                non_tdb_epoch.to.return_value = tdb_epoch

                expected = np.array(
                    [
                        [9.7694412361129e-01, 2.1346994242815e-01, -3.2807043600831e-03],
                        [-2.1346855355350e-01, 9.7694963062890e-01, 7.7191827746788e-04],
                        [3.3698642630361e-03, -5.3793810696780e-05, 9.9999432054441e-01],
                    ]
                )

                dcm = scb.Frame.get_DCM(J2000, ITRF93, non_tdb_epoch)

                non_tdb_epoch.to.assert_called_once_with(sys="TDB")
                assert np.allclose(dcm, expected)

            case "non_square":
                mocker.patch.object(
                    scb.SpiceManager, "get_xfrm", return_value=np.ones((3, 2))
                )
                with pytest.raises(ValueError, match="should be a square Matrix"):
                    scb.Frame.get_DCM(J2000, ITRF93, scb.EpochArray(1096804869.182, "TDB"))

            case "non_orthonormal":
                mocker.patch.object(
                    scb.SpiceManager, "get_xfrm", return_value=np.eye(3) * 2
                )
                with pytest.raises(ValueError, match="should be an Orthonormal Matrix"):
                    scb.Frame.get_DCM(J2000, ITRF93, scb.EpochArray(1096804869.182, "TDB"))


# The relative transforms use our origins; these are the origins the SPICE
# centres of J2000 and ITRF93 used to stand in for
J2000_SSB = J2000.with_origin("SOLAR SYSTEM BARYCENTER")
ITRF93_EARTH = ITRF93.with_origin("EARTH")


class TestRelativeTransforms:
    def test_update(self):
        pytest.skip('FIX FRAME DEFS')
    # @pytest.mark.parametrize(ß
    #     "a, b, c, expected",
    #     [
    #         (
    #             J2000_SSB,
    #             ITRF93_EARTH,
    #             scb.EpochArray(1096804869.182, "TDB"),
    #             scb.ArrayWUnits(
    #                 [1.4824386025344e08, -7.7148149059754e06, 1.0964030655836e07], km
    #             ),
    #         ),
    #         (
    #             J2000_SSB,
    #             J2000_SSB,
    #             scb.EpochArray(1096804869.182, "TDB"),
    #             scb.ArrayWUnits([0, 0, 0], km),
    #         ),
    #     ],
    #     ids=["J2000 to ITRF93", "J2000 to J2000"],
    # )
    # def test_position(self, a, b, c, expected):
    #     """
    #     Verifies that the correct translation is returned.
    #     """
    #     assert np.allclose((a.get_relative_pos(a, b, c)).quantity.values, expected.values)
    #     assert (a.get_relative_pos(a, b, c)).quantity.units == expected.units

    # @pytest.mark.parametrize(
    #     "a, b, c, expected",
    #     [
    #         (
    #             J2000_SSB,
    #             ITRF93_EARTH,
    #             scb.EpochArray(1096804869.182, "TDB"),
    #             scb.ArrayWUnits(
    #                 [-562.5883813609161, -10782.705827176937, 11.5618578354427], km / sec
    #             ),
    #         ),
    #         (
    #             J2000_SSB,
    #             J2000_SSB,
    #             scb.EpochArray(1096804869.182, "TDB"),
    #             scb.ArrayWUnits([0, 0, 0], km / sec),
    #         ),
    #     ],
    #     ids=["J2000 to ITRF93", "J2000 to J2000"],
    # )
    # def test_velocity(self, a, b, c, expected):
    #     """
    #     Verifies that the correct translation velocity is returned.
    #     """
    #     assert np.allclose((a.get_relative_vel(a, b, c)).quantity.values, expected.values)
    #     assert (a.get_relative_vel(a, b, c)).quantity.units == expected.units

    # @pytest.mark.parametrize(
    #     "a, b, c, expected",
    #     [
    #         (
    #             J2000_SSB,
    #             ITRF93_EARTH,
    #             scb.EpochArray(1096804869.182, "TDB"),
    #             [
    #                 [
    #                     9.7694412361129e-01,
    #                     2.1346994242815e-01,
    #                     -3.2807043600831e-03,
    #                     -1.4824386025344e08,
    #                 ],
    #                 [
    #                     -2.1346855355350e-01,
    #                     9.7694963062890e-01,
    #                     7.7191827746788e-04,
    #                     7.7148149059754e06,
    #                 ],
    #                 [
    #                     3.3698642630361e-03,
    #                     -5.3793810696780e-05,
    #                     9.9999432054441e-01,
    #                     -1.0964030655836e07,
    #                 ],
    #                 [0.0, 0.0, 0.0, 1.0],
    #             ],
    #         ),
    #         (
    #             J2000_SSB,
    #             J2000_SSB,
    #             scb.EpochArray(1096804869.182, "TDB"),
    #             [
    #                 [1.0, 0.0, 0.0, 0.0],
    #                 [0.0, 1.0, 0.0, 0.0],
    #                 [0.0, 0.0, 1.0, 0.0],
    #                 [0.0, 0.0, 0.0, 1.0],
    #             ],
    #         ),
    #     ],
    #     ids=["J2000 to ITRF93", "J2000 to J2000"],
    # )

    # def test_transformation(self, a, b, c, expected):
    #     """
    #     Verifies that the correct transformation is returned.
    #     """
    #     assert np.allclose(a.get_transformation(a, b, c)[0].values, np.array(expected))

    # @pytest.mark.parametrize(
    #     "method_name",
    #     ["get_relative_pos", "get_relative_vel", "get_transformation"],
    # )
    # def test_non_tdb_epoch_raises(self, method_name):
    #     """
    #     Verifies that get_relative_pos, get_relative_vel, and
    #     get_transformation each raise a ValueError when given a non-TDB
    #     epoch.
    #     """
    #     non_tdb_epoch = scb.EpochArray("2004-10-03T00:00:00", "UTC")

    #     method = getattr(scb.Frame, method_name)
    #     with pytest.raises(ValueError, match="must be in TDB"):
    #         method(J2000_SSB, ITRF93_EARTH, non_tdb_epoch)

    # @pytest.mark.parametrize(
    #     "method_name",
    #     ["get_relative_pos", "get_relative_vel", "get_transformation"],
    # )
    # def test_frame_without_origin_raises(self, method_name):
    #     """The relative transforms need both frames to have an origin."""
    #     method = getattr(scb.Frame, method_name)
    #     with pytest.raises(ValueError, match="Frame ITRF93 has no origin"):
    #         method(J2000_SSB, ITRF93, scb.EpochArray(1096804869.182, "TDB"))

    # def test_relative_vectors_are_about_the_source_origin(self):
    #     """Earth seen from the SSB: ITRF93 axes, origin at the SSB."""
    #     epoch = scb.EpochArray(1096804869.182, "TDB")
    #     for method in (scb.Frame.get_relative_pos, scb.Frame.get_relative_vel):
    #         v = method(J2000_SSB, ITRF93_EARTH, epoch)
    #         assert v.frame == ITRF93.with_origin("SOLAR SYSTEM BARYCENTER")

    # def test_transformation_maps_a_point_between_frames(self):
    #     """T @ [p, 1] takes a point about the source origin in source axes to
    #     the same point about the target origin in target axes (checked with
    #     SPICE: the Moon, J2000 about the SSB -> ITRF93 about the Earth)."""
    #     import spiceypy as spice

    #     et = 1096804869.182
    #     T = np.asarray(
    #         scb.Frame.get_transformation(J2000_SSB, ITRF93_EARTH, scb.EpochArray(et, "TDB"))[0].values,
    #         dtype=float,
    #     )
    #     moon_ssb, _ = spice.spkpos("MOON", et, "J2000", "NONE", "SOLAR SYSTEM BARYCENTER")
    #     moon_earth, _ = spice.spkpos("MOON", et, "ITRF93", "NONE", "EARTH")
    #     np.testing.assert_allclose((T @ np.r_[moon_ssb, 1.0])[:3], moon_earth, rtol=0, atol=1e-6)

    # def test_transformation_multi_epoch(self):
    #     """
    #     Verifies that get_transformation iterates over each epoch and
    #     returns one 4x4 transformation matrix per epoch when the given
    #     EpochArray contains more than one epoch. Uses the J2000-to-J2000
    #     identity transform, since ITRF93's loaded PCK only covers a
    #     single instant in this environment and a second, different epoch
    #     would fail to resolve the Earth-fixed frame's orientation.
    #     """
    #     epoch = scb.EpochArray([1096804869.182, 1096804869.182 + 3600], "TDB")

    #     T = scb.Frame.get_transformation(J2000_SSB, J2000_SSB, epoch)

    #     assert len(T) == 2
    #     identity = np.eye(4)
    #     for t in T:
    #         assert np.allclose(t.values, identity)


@pytest.mark.parametrize(
    "method_name, spice_method_name, args",
    [
        ("write_pck_frame", "_write_pck_frame", ("file.pck", "EROS_FIXED", 2, 2000433)),
        (
            "write_ck_frame",
            "_write_ck_frame",
            ("file.tf", "MGS_SPACECRAFT", -94000, -94, -94, -94),
        ),
        (
            "write_tk_frame",
            "_write_tk_frame",
            (
                "file.tf",
                "MARS_FIXED",
                1400499,
                499,
                "IAU_MARS",
                [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            ),
        ),
    ],
)
def test_write_frame_delegates_to_spice_manager(
    mocker, method_name, spice_method_name, args
):
    """
    Verifies that write_pck_frame, write_ck_frame, and write_tk_frame
    each delegate to their corresponding SpiceManager private method
    with the given arguments unchanged.
    """
    mock = mocker.patch.object(scb.SpiceManager, spice_method_name)

    method = getattr(scb.Frame, method_name)
    method(*args)

    mock.assert_called_once_with(*args)



# ---------------------------------------#
# region  Coordinate frame: axes, origin #
# ---------------------------------------#


class TestOrigin:
    def test_axes_only_by_default(self):
        assert J2000.origin is None and repr(J2000) == "J2000"

    def test_with_origin_is_a_new_frame(self):
        earth = J2000.with_origin("EARTH")
        assert earth.origin == "EARTH" and repr(earth) == "J2000 @ EARTH"
        assert J2000.origin is None
        assert earth.with_origin(None) == J2000

    def test_same_axes_different_origin_are_different_frames(self):
        assert J2000.with_origin("EARTH") != J2000.with_origin("MARS")
        assert J2000.with_origin("EARTH").same_axes(J2000.with_origin("MARS"))
        assert J2000.with_origin("EARTH") != J2000

    def test_origin_names_ids_and_bodies_compare_equal(self):
        earth = scb.CelestialBody.from_constants("Earth")
        frames = [scb.Frame("J2000", origin=o) for o in (earth, "earth", 399)]
        assert frames[0] == frames[1] == frames[2]
        assert len({*frames}) == 1

    def test_different_axes_are_different_frames(self):
        assert scb.Frame("J2000") == scb.Frame("J2000")
        assert J2000 != ECLIPJ2000 and not J2000.same_axes(ECLIPJ2000)

    def test_unpickled_frame_from_before_the_origin_was_ours(self):
        """Old pickles held SPICE's centre in ``_origin``: it must not become an origin."""
        import pickle

        old = scb.Frame.__new__(scb.Frame)
        old.__setstate__({
            "_name": "J2000", "_frame_id": 1, "_origin": 0,
            "_origin_name": "SOLAR SYSTEM BARYCENTER", "_frame_class": 1, "_class_id": 1,
        })
        assert old.origin is None and old._spice_center == 0 and old == J2000
        assert pickle.loads(pickle.dumps(J2000.with_origin("EARTH"))).origin == "EARTH"


# endregion Coordinate frame: axes, origin #
