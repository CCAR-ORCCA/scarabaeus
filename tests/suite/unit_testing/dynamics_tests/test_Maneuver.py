# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ======================================#
#  Unit Tests for the Maneuver class   #
# ======================================#
import numpy as np
import pytest

import scarabaeus as scb

kg, sec, N = scb.Units.get_units(["kg", "sec", "N"])

# --------------------#
# region    Fixtures #
# --------------------#


@pytest.fixture
def maneuver():
    """
    Full maneuver with already-7-element mass_flow, ux, uy, uz inputs,
    exercising each setter's non-padding branch.
    """
    return scb.Maneuver(
        thrust=scb.ArrayWUnits(0.5, N),
        mass_flow=scb.ArrayWUnits(np.array([3e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), kg / sec),
        start_time=scb.EpochArray(1000.0, "TDB"),
        end_time=scb.EpochArray(2000.0, "TDB"),
        ux=scb.ArrayWUnits(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), None),
        uy=scb.ArrayWUnits(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), None),
        uz=scb.ArrayWUnits(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), None),
    )


# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
def test_initialization(maneuver):
    """
    Verifies correct attribute assignment on construction, including
    all property getters and the mass_flow/ux/uy/uz setters'
    non-padding branch (already-7-element input, stored descending
    with the constant term at index 6).
    """
    assert maneuver.thrust is not None

    assert np.allclose(maneuver.mass_flow.values, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3e-4])

    assert maneuver.start_time.times.values == pytest.approx(1000.0)
    assert maneuver.end_time.times.values == pytest.approx(2000.0)

    assert np.allclose(maneuver.ux.values, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert np.allclose(maneuver.uy.values, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.allclose(maneuver.uz.values, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


class TestErrorHandling:
    @pytest.mark.parametrize(
        "case",
        ["not_epoch_array", "negative", "start_ge_end"],
        ids=["Not EpochArray", "Negative Epoch", "start_time >= end_time"],
    )
    def test_start_time(self, case):
        """
        Verifies TypeError for a non-EpochArray value, ValueError for a
        negative epoch, and ValueError when start_time >= end_time.
        """
        match case:
            case "not_epoch_array":
                m = scb.Maneuver()
                with pytest.raises(TypeError, match="Start time must be EpochArray"):
                    m.start_time = "not an epoch"
            case "negative":
                m = scb.Maneuver()
                with pytest.raises(ValueError, match="Start time cannot be negative"):
                    m.start_time = scb.EpochArray(-5.0, "TDB")
            case "start_ge_end":
                m = scb.Maneuver(end_time=scb.EpochArray(100.0, "TDB"))
                with pytest.raises(
                    ValueError, match="Start time cannot be greater than or equal to end time"
                ):
                    m.start_time = scb.EpochArray(200.0, "TDB")

    @pytest.mark.parametrize(
        "case",
        ["not_epoch_array", "negative", "end_le_start"],
        ids=["Not EpochArray", "Negative Epoch", "end_time <= start_time"],
    )
    def test_end_time(self, case):
        """
        Verifies TypeError for a non-EpochArray value, ValueError for a
        negative epoch, and ValueError when end_time <= start_time.
        """
        match case:
            case "not_epoch_array":
                m = scb.Maneuver()
                with pytest.raises(TypeError, match="End time must be EpochArray"):
                    m.end_time = "not an epoch"
            case "negative":
                m = scb.Maneuver()
                with pytest.raises(ValueError, match="End time cannot be negative"):
                    m.end_time = scb.EpochArray(-5.0, "TDB")
            case "end_le_start":
                m = scb.Maneuver(start_time=scb.EpochArray(200.0, "TDB"))
                with pytest.raises(
                    ValueError, match="End time cannot be less than or equal to start time"
                ):
                    m.end_time = scb.EpochArray(100.0, "TDB")


class TestRaDecFromDirection:
    @pytest.mark.parametrize(
        "u, ra_dec",
        [
            ((0.6, 0.0, 0.8), (0.0, np.degrees(np.arcsin(0.8)))),
            ((0.0, 1.0, 0.0), (90.0, 0.0)),
            ((1.0, 3.0, 2.0), (np.degrees(np.arctan2(3.0, 1.0)), np.degrees(np.arcsin(2.0 / np.sqrt(14.0))))),
        ],
        ids=["x-z plane", "+y", "unnormalized"],
    )
    def test_constant_direction(self, u, ra_dec):
        """
        Verifies ra/dec are derived from the constant term of constant
        ux/uy/uz polynomials (normalized), not from the t^6 coefficient.
        """
        m = scb.Maneuver(
            ux=scb.ArrayWUnits(u[0], None),
            uy=scb.ArrayWUnits(u[1], None),
            uz=scb.ArrayWUnits(u[2], None),
        )
        assert float(m.ra.values) == pytest.approx(ra_dec[0])
        assert float(m.dec.values) == pytest.approx(ra_dec[1])

    def test_polynomial_direction_clears_ra_dec(self):
        """
        Verifies ra/dec are None for a time-varying direction, including
        after a to_dict/from_dict round trip.
        """
        m = scb.Maneuver(
            ux=scb.ArrayWUnits(np.array([0.6, 1e-4, 0.0, 0.0, 0.0, 0.0, 1e-21]), None),
            uy=scb.ArrayWUnits(0.0, None),
            uz=scb.ArrayWUnits(np.array([0.8, -1e-4, 2e-8]), None),
        )
        assert m.ra is None
        assert m.dec is None

        reloaded = scb.Maneuver.from_dict(m.to_dict())
        assert reloaded.ra is None
        assert reloaded.dec is None

    def test_ra_dec_setter_drives_direction(self):
        """
        Verifies setting ra/dec explicitly still overwrites ux/uy/uz with
        the matching constant direction.
        """
        deg = scb.Units.get_units("deg")
        m = scb.Maneuver()
        m.ra = scb.ArrayWUnits(200.0, deg)
        m.dec = scb.ArrayWUnits(-35.0, deg)

        ra, dec = np.radians(200.0), np.radians(-35.0)
        assert m.ux.values[-1] == pytest.approx(np.cos(dec) * np.cos(ra))
        assert m.uy.values[-1] == pytest.approx(np.cos(dec) * np.sin(ra))
        assert m.uz.values[-1] == pytest.approx(np.sin(dec))
        assert float(m.ra.values) == pytest.approx(200.0)
        assert float(m.dec.values) == pytest.approx(-35.0)


# endregion Tests #
# ----------------#