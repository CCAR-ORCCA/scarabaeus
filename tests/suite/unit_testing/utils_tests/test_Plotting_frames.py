# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ===================================================================#
#  Unit Tests for Plotting trajectories in a chosen origin and frame #
# ===================================================================#
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import spiceypy as spice

import scarabaeus as scb
from scarabaeus import Plotting

km, kg, sec = scb.Units.get_units(["km", "kg", "sec"])
J2000 = scb.Frame("J2000")


# --------------------#
# region    Fixtures #
# --------------------#


@pytest.fixture
def ets():
    et0 = spice.str2et("2028 Feb 8 00:00:00 TDB")
    return et0 + np.arange(0.0, 6 * 3600.0, 600.0)


@pytest.fixture
def earth_states(ets):
    """A spacecraft on a circular-ish orbit about Earth, in J2000."""
    n = 2 * np.pi / 5800.0
    t = ets - ets[0]
    r = 7000.0
    return np.column_stack([
        r * np.cos(n * t), r * np.sin(n * t), np.zeros_like(t),
        -r * n * np.sin(n * t), r * n * np.cos(n * t), np.zeros_like(t),
    ])


@pytest.fixture
def state_arrays(ets, earth_states):
    """Single-epoch StateArrays, as SolutionOD.propagate_state returns them."""
    sc = scb.Spacecraft(
        "plot_frames_sc", -1001, scb.ArrayWUnits(2000.0, kg),
        scb.ArrayWUnits(1e-6, km**2), scb.ArrayWUnits(1.5, None),
    )
    earth = scb.CelestialBody.from_constants("Earth")
    out = []
    for et, x in zip(ets, earth_states):
        definition = (
            scb.StateDefinition()
            .position(sc, scb.ArrayWFrame(x[:3], km, J2000))
            .velocity(sc, scb.ArrayWFrame(x[3:], km / sec, J2000))
        )
        out.append(scb.StateArray(scb.EpochArray(np.array([et]), sys="TDB"), earth, state=definition))
    return out


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


# endregion Fixtures #


def expected(ets, states, origin, frame):
    """Reference: shift and rotate with SPICE one epoch at a time."""
    out = []
    for et, x in zip(ets, states):
        offset = np.array(spice.spkezr("EARTH", et, "J2000", "NONE", origin)[0])
        out.append(np.array(spice.sxform("J2000", frame, et)) @ (x + offset))
    return np.array(out)


def test_array_source_origin_shift_and_rotation(ets, earth_states):
    out_ets, out = Plotting.get_states_in_frame(
        (earth_states, ets, "EARTH", "J2000"), origin="SUN", frame="ECLIPJ2000"
    )
    np.testing.assert_array_equal(out_ets, ets)
    np.testing.assert_allclose(out, expected(ets, earth_states, "SUN", "ECLIPJ2000"), rtol=1e-12)


def test_array_source_same_origin_and_frame_is_identity(ets, earth_states):
    _, out = Plotting.get_states_in_frame((earth_states, ets, "EARTH", "J2000"), origin="EARTH")
    np.testing.assert_allclose(out, earth_states, atol=1e-9)


def test_positions_only_array_source(ets, earth_states):
    _, out = Plotting.get_states_in_frame(
        (earth_states[:, :3], ets, "EARTH", "J2000"), origin="SUN", frame="ECLIPJ2000"
    )
    assert out.shape == (len(ets), 3)
    np.testing.assert_allclose(
        out, expected(ets, earth_states, "SUN", "ECLIPJ2000")[:, :3], rtol=1e-12
    )


def test_body_frame_rotation_preserves_position_norm(ets, earth_states):
    _, out = Plotting.get_states_in_frame(
        (earth_states, ets, "EARTH", "J2000"), origin="EARTH", frame="IAU_EARTH"
    )
    np.testing.assert_allclose(
        np.linalg.norm(out[:, :3], axis=1), np.linalg.norm(earth_states[:, :3], axis=1)
    )
    np.testing.assert_allclose(out, expected(ets, earth_states, "EARTH", "IAU_EARTH"), rtol=1e-12)


def test_spice_body_source_is_vectorized_spkezr(ets):
    out_ets, out = Plotting.get_states_in_frame("MARS BARYCENTER", ets, origin="EARTH", frame="J2000")
    ref = np.array([spice.spkezr("MARS BARYCENTER", et, "J2000", "NONE", "EARTH")[0] for et in ets])
    np.testing.assert_array_equal(out_ets, ets)
    np.testing.assert_allclose(out, ref)


def test_spice_body_source_needs_epochs():
    with pytest.raises(ValueError, match="epochs are required"):
        Plotting.get_states_in_frame("EARTH", origin="SUN")


def test_epoch_array_input_matches_ets(ets):
    _, from_ets = Plotting.get_states_in_frame("EARTH", ets, origin="SUN")
    _, from_epochs = Plotting.get_states_in_frame(
        "EARTH", scb.EpochArray(ets, sys="TDB"), origin="SUN"
    )
    np.testing.assert_allclose(from_epochs, from_ets)


def test_state_array_list_source(ets, earth_states, state_arrays):
    out_ets, out = Plotting.get_states_in_frame(state_arrays, origin="SUN", frame="ECLIPJ2000")
    np.testing.assert_allclose(out_ets, ets)
    np.testing.assert_allclose(out, expected(ets, earth_states, "SUN", "ECLIPJ2000"), rtol=1e-12)


def test_state_array_source_in_metres_is_converted(ets, earth_states, state_arrays):
    m = scb.Units.get_units("m")
    in_m = []
    for sa in state_arrays:
        (_, _, _, _, sc, pos), (_, _, _, _, _, vel) = sa.state
        definition = (
            scb.StateDefinition()
            .position(sc, scb.ArrayWFrame(np.asarray(pos.quantity.values) * 1e3, m, J2000))
            .velocity(sc, scb.ArrayWFrame(np.asarray(vel.quantity.values) * 1e3, m / sec, J2000))
        )
        in_m.append(scb.StateArray(sa.epoch, sa.origin, state=definition))
    _, out = Plotting.get_states_in_frame(in_m, origin="SUN", frame="ECLIPJ2000")
    np.testing.assert_allclose(out, expected(ets, earth_states, "SUN", "ECLIPJ2000"), rtol=1e-12)


def test_solution_source_uses_propagate_state(ets, earth_states, state_arrays):
    requested = {}

    def propagate_state(epochs):
        requested["ets"] = np.asarray(epochs.to(sys="TDB").et, dtype=float)
        return state_arrays

    solution = scb.SolutionOD.__new__(scb.SolutionOD)
    solution._filter = type("F", (), {"trajectory": type("T", (), {"epoch": scb.EpochArray(ets, sys="TDB")})()})()
    solution.propagate_state = propagate_state

    _, out = Plotting.get_states_in_frame(solution, origin="SUN")
    np.testing.assert_allclose(requested["ets"], ets)
    np.testing.assert_allclose(out, expected(ets, earth_states, "SUN", "J2000"), rtol=1e-12)


def test_plot_trajectory_3d_delegates_to_plot_multiple_orbits_3d(ets, earth_states, monkeypatch):
    calls = {}

    def spy(positions_list, **kwargs):
        calls["positions"] = positions_list
        calls["kwargs"] = kwargs
        return "fig"

    monkeypatch.setattr(Plotting, "plot_multiple_orbits_3d", staticmethod(spy))
    fig = Plotting.plot_trajectory_3d(
        [(earth_states, ets, "EARTH", "J2000")], origin="SUN", frame="ECLIPJ2000",
        labels=["sc"], bodies=["EARTH"], view_xy_plane=False,
    )

    assert fig == "fig"
    assert len(calls["positions"]) == 2
    np.testing.assert_allclose(
        calls["positions"][0], expected(ets, earth_states, "SUN", "ECLIPJ2000")[:, :3], rtol=1e-12
    )
    assert calls["kwargs"]["labels"] == ["sc", "EARTH"]
    assert calls["kwargs"]["origin"] == "SUN"
    assert calls["kwargs"]["title"] == "@SUN, ECLIPJ2000"
    assert calls["kwargs"]["view_xy_plane"] is False


def test_plot_trajectory_3d_draws_figure(ets, earth_states):
    fig = Plotting.plot_trajectory_3d(
        (earth_states, ets, "EARTH", "J2000"), origin="EARTH", bodies=["MOON"]
    )
    assert len(fig.axes[0].lines) == 2


def test_plot_state_components_overlays_sources(ets, earth_states, monkeypatch):
    calls = []
    original = Plotting.plot_position_velocity

    def spy(data, **kwargs):
        calls.append(kwargs)
        return original(data, **kwargs)

    monkeypatch.setattr(Plotting, "plot_position_velocity", staticmethod(spy))
    later = (earth_states, ets + 600.0, "EARTH", "J2000")
    fig = Plotting.plot_state_components(
        [(earth_states, ets, "EARTH", "J2000"), later], origin="EARTH", labels=["a", "b"]
    )

    assert len(calls) == 1
    np.testing.assert_allclose(calls[0]["times"], ets - ets[0])
    assert len(fig.axes) == 6
    for ax in fig.axes:
        assert len(ax.lines) == 2
    # second source: the vx panel (row x, column vel) holds its x-velocity, 600 s later
    np.testing.assert_allclose(fig.axes[1].lines[1].get_xdata(), ets - ets[0] + 600.0)
    np.testing.assert_allclose(fig.axes[1].lines[1].get_ydata(), earth_states[:, 3], atol=1e-9)
    assert fig.legends


def test_plot_state_components_rejects_positions_only(ets, earth_states):
    with pytest.raises(ValueError, match="position and velocity"):
        Plotting.plot_state_components((earth_states[:, :3], ets, "EARTH", "J2000"))


# ---- drawer layer and ax= / axs= ----


def test_plot_trajectory_3d_draws_on_given_axes(ets, earth_states):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    out = Plotting.plot_trajectory_3d((earth_states, ets, "EARTH", "J2000"), origin="EARTH", ax=ax)
    assert out is fig and len(ax.lines) == 1
    # layering: a second call adds to the same axes
    Plotting.plot_trajectory_3d((2 * earth_states, ets, "EARTH", "J2000"), origin="EARTH", ax=ax)
    assert len(ax.lines) == 2
    assert len(plt.get_fignums()) == 1


def test_plot_state_components_draws_on_given_axes(ets, earth_states):
    fig, axs = plt.subplots(3, 2)
    out = Plotting.plot_state_components((earth_states, ets, "EARTH", "J2000"), origin="EARTH", axs=axs)
    assert out is fig and len(plt.get_fignums()) == 1
    np.testing.assert_allclose(axs[2, 1].lines[0].get_ydata(), earth_states[:, 5], atol=1e-12)


def test_draw_components_layout(ets, earth_states):
    fig, axs = plt.subplots(3, 2)
    lines = Plotting.draw_components(axs, ets, earth_states, label="sc")
    assert len(lines) == 6
    for row in range(3):
        for col in range(2):
            np.testing.assert_array_equal(axs[row, col].lines[0].get_ydata(), earth_states[:, 3 * col + row])


def test_draw_errors_signed_and_absolute():
    t = np.arange(5.0)
    err = np.array([[1.0, -2.0]] * 5)
    sig = np.full((5, 2), 0.5)
    fig, axs = plt.subplots(1, 2)
    out = Plotting.draw_errors(axs, t, err, sig, n_sigma=2)
    assert len(out["bands"][0]) == 2
    np.testing.assert_array_equal(out["errors"][1].get_ydata(), -2.0)
    fig, axs = plt.subplots(1, 2)
    out = Plotting.draw_errors(axs, t, err, sig, n_sigma=1, absolute=True)
    np.testing.assert_array_equal(out["errors"][1].get_ydata(), 2.0)
    assert axs[0].get_yscale() == "log"


def test_draw_residuals_separates_edited_points():
    t = np.array([3.0, 0.0, 1.0, 2.0])
    r = np.array([0.3, 0.0, 9.0, 0.2])
    sig = np.array([1.0, 1.0, 5.0, 2.0])
    fig, ax = plt.subplots()
    out = Plotting.draw_residuals(ax, t, r, sig, n_sigma=2, outlier=[False, False, True, False])
    np.testing.assert_array_equal(out["points"].get_ydata(), [0.3, 0.0, 0.2])
    np.testing.assert_array_equal(out["outliers"].get_xdata(), [1.0])
    assert len(out["bands"]) == 2
    # Bands follow the kept points in time order, without the edited point's sigma
    top = out["bands"][0].get_paths()[0].vertices[:, 1]
    assert top.max() == 2.0 and 5.0 not in top
    fig, ax = plt.subplots()
    out = Plotting.draw_residuals(ax, t, r)
    assert out["outliers"] is None and out["bands"] == []


def test_draw_residual_histogram_fits_the_points():
    r = np.random.default_rng(1).normal(2.0, 0.5, 2000)
    fig, ax = plt.subplots()
    out = Plotting.draw_residual_histogram(ax, r, bins=30)
    assert len(out["bars"]) == 30
    assert abs(out["mean"] - 2.0) < 0.05 and abs(out["std"] - 0.5) < 0.05
    # Horizontal: the fit's y values span the residuals
    assert out["fit"].get_ydata().min() == r.min()
    fig, ax = plt.subplots()
    assert Plotting.draw_residual_histogram(ax, [])["bars"] is None


def test_draw_residual_histogram_stacks_one_colour_per_arc():
    rng = np.random.default_rng(2)
    arcs = [rng.normal(-1.0, 0.3, 300), rng.normal(1.0, 0.3, 100)]
    fig, ax = plt.subplots()
    out = Plotting.draw_residual_histogram(
        ax, arcs, bins=20, color=["C0", "C1"], stacked=True, labels=["a", "b"]
    )
    assert len(out["bars"]) == 2
    assert out["bars"][0][0].get_facecolor()[:3] != out["bars"][1][0].get_facecolor()[:3]
    # The stack's total is the density of the pooled residuals
    pooled, edges = np.histogram(np.concatenate(arcs), bins=20, density=True)
    top = np.array([p.get_x() + p.get_width() for p in out["bars"][1]])
    np.testing.assert_allclose(top, pooled, atol=1e-12)
    assert abs(out["mean"] - np.mean(np.concatenate(arcs))) < 1e-12


def test_rtn_axes_on_a_circular_orbit():
    # Position along x, velocity along y: R = x, T = y, N = z
    C = Plotting._rtn_axes(np.array([[7000.0, 0, 0, 0, 7.5, 0], [0, 7000.0, 0, -7.5, 0, 0]]))
    np.testing.assert_allclose(C[0], np.eye(3), atol=1e-15)
    np.testing.assert_allclose(C[1], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-15)
    np.testing.assert_allclose(C @ np.transpose(C, (0, 2, 1)), np.broadcast_to(np.eye(3), (2, 3, 3)), atol=1e-15)


def test_dataset_units_prefers_the_units_label():
    # Range units are dimensionless, so their units read "unitless"; the label names them
    unitless = scb.Units.get_units("unitless")
    ranging = scb.MeasurementDataSet("DSS-25 Range", [], [], None, None, None, units=unitless, units_label="RU")
    doppler = scb.MeasurementDataSet("DSS-25 Doppler", [], [], None, None, None, units=sec)
    assert Plotting._dataset_units(ranging) == "RU"
    assert Plotting._dataset_units(doppler) is sec
    assert Plotting._dataset_units(None) is None
    assert Plotting._residual_ylabel("Residual", Plotting._dataset_units(ranging)) == "Residual [RU]"
