# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==========================================================================#
#  Round trip of every simulated measurement type through both tools:      #
#  MeasurementScheduler.schedule -> file -> MeasurementSpec.build -> compute #
# ==========================================================================#
import os

import numpy as np
import pytest
import spiceypy as spice

import scarabaeus as scb

MS = scb.MeasurementScheduler
kg, km, sec, minute, hr, deg, rad, Hz = scb.Units.get_units(
    ["kg", "km", "sec", "min", "hr", "deg", "rad", "Hz"]
)
AWU = scb.ArrayWUnits
J2000 = scb.Frame("J2000")

SC_ID = -1000
# Where the stations are and how the Earth is turned: not part of the kernel
# set the suite ships, so the station types skip on a checkout without them.
STATION_KERNELS = [
    os.path.join("data", "kernels", "locked", *parts)
    for parts in (
        ("pck", "pck00010.tpc"),
        ("spk", "earth_200101_990628_predict.bpc"),
        ("spk", "earthstns_itrf93_201023.bsp"),
    )
]
WINDOW = dict(start="2030 JAN 01 00:00:00", end="2030 JAN 01 01:00:00", cadence=AWU(10, minute))


# --------------------#
# region    Fixtures #
# --------------------#
@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """A spacecraft far below the Earth's south pole, on a two-body arc.

    From there the Earth sits on the +Z axis of J2000, which is the boresight
    of a camera fixed in J2000, and the spacecraft stays above the horizon of
    the Canberra stations: one geometry serves every measurement type.
    """
    folder = tmp_path_factory.mktemp("round_trip")
    earth = scb.CelestialBody.from_constants("EARTH")
    mu = float(earth.grav_param.values)

    et0 = scb.SpiceManager.cal2et(WINDOW["start"]) - 3600.0
    ets = et0 + 60.0 * np.arange(0, 241)
    distance = 1.0e6
    state0 = np.array([0.0, 0.0, -distance, np.sqrt(mu / distance), 0.0, 0.0])
    states = np.array([spice.prop2b(mu, state0, et - et0) for et in ets])

    spk = str(folder / "orbiter.bsp")
    handle = spice.spkopn(spk, "round trip", 0)
    spice.spkw13(handle, SC_ID, 399, "J2000", ets[0], ets[-1], "orbiter", 3, len(ets), states, ets)
    spice.spkcls(handle)
    kernels = [spk]
    stations = all(os.path.isfile(kernel) for kernel in STATION_KERNELS)
    if stations:
        kernels += STATION_KERNELS
    for kernel in kernels:
        scb.SpiceManager.load_kernel(kernel)

    antenna = scb.Antenna("HGA", turn_ratio=880.0 / 749.0, spice_id=-1200)
    camera = scb.Camera(
        name="NavCam",
        associated_body_spice_id=SC_ID,
        camera_frame=J2000,
        fov_angular=AWU(np.deg2rad([2.5, 2.5]), rad),
        fov_pixels=(2000, 2000),
        focal_length=AWU(150e-6, km),
        ifov_angle=AWU(np.array([25e-6, 25e-6]), rad),
        measurement_type="image",
    )
    orbiter = scb.Spacecraft("Orbiter", SC_ID, AWU(2000.0, kg), AWU(1e-06, km**2), AWU(1.5, None))
    orbiter.add_instrument([antenna])
    orbiter.add_instrument([camera])

    yield dict(
        orbiter=orbiter, camera=camera, earth=scb.Body("EARTH", 399), folder=str(folder),
        stations=stations,
    )
    for kernel in kernels:
        scb.SpiceManager.unload_kernel_from_pool(kernel)


def requests(scene):
    """One schedule() request per simulated type: (type, observer, target, sigma, model keywords)."""
    orbiter, camera, earth = scene["orbiter"], scene["camera"], scene["earth"]
    return {
        "RangeIdeal": ("DSS-43", orbiter, AWU(1e-3, km), {}),
        "RangeRateIdeal": ("DSS-43", orbiter, AWU(1e-6, km / sec), {}),
        "DopplerIdeal": (
            "DSS-43", orbiter, AWU(5e-3, Hz),
            dict(antenna_name="HGA", doppler_transmit_frequency=AWU(7.2e9, Hz)),
        ),
        "DiffOneWayRangeIdeal": (
            "DSS-43", orbiter, AWU(1e-9, sec), dict(ground_station_2=scb.GroundStation("DSS-34")),
        ),
        "CentroidingIdeal": (camera, earth, AWU([0.5, 0.5], None), {}),
        "AngularIdeal": (orbiter, earth, AWU([1e-6, 1e-6], rad), {}),
        "CustomMeasurement": (orbiter, earth, AWU(1e-3, km), dict(observable=distance)),
    }


def distance(position):
    """Observable of the CustomMeasurement request: the target's distance."""
    return np.linalg.norm(position)


# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
def test_every_simulated_type_is_covered(scene):
    """A type added to the registry without a round trip fails here."""
    assert set(requests(scene)) == set(MS.MODEL_CLASSES)


@pytest.mark.parametrize("type_name", sorted(MS.MODEL_CLASSES))
def test_schedule_write_build_compute(scene, type_name):
    observer, target, sigma, model_kwargs = requests(scene)[type_name]
    entry = scb.MeasurementRegistry.resolve(type_name)
    if isinstance(observer, str) and not scene["stations"]:
        pytest.skip(f"station kernels not found: {STATION_KERNELS}")

    sched = MS(elevation_mask=AWU(5, deg), noisy=False, output_dir=scene["folder"])
    scheduled = sched.schedule(observer, type_name, sigma=sigma, target=target, **WINDOW, **model_kwargs)
    record = sched.scheduled[scheduled.dataset_name]
    assert record.measurement_type == entry.name
    assert record.epochs.size > 0

    # The file the scheduler wrote, read by the other tool
    built = scb.MeasurementSpec.build(
        [(record.file_path, type_name, record.observer)],
        config=scb.MeasurementConfig(sigma={type_name: sigma}, extra=model_kwargs),
    )
    (leaf,) = built.leaves

    # One naming rule and one model for both paths
    assert leaf.dataset_name == scheduled.dataset_name == entry.dataset_base_name(record.observer)
    assert type(leaf.model) is type(record.model) is entry.model_class

    # Same observations, and they are the ones the model computes
    for spec in (scheduled, built):
        spec.compute(target, frame=J2000)
    assert scheduled.dataset_names() == built.dataset_names()
    from_schedule, from_build = scheduled.computed_datasets(), built.computed_datasets()
    # One dataset per component: two for the optical types, one otherwise
    assert list(from_build) == list(from_schedule)
    for name, dataset in from_build.items():
        assert dataset.measurement_type == from_schedule[name].measurement_type
        assert dataset.measurement_type.split()[0] == entry.name
        assert scb.MeasurementRegistry.describe(dataset.measurement_type).startswith(entry.label)
        assert str(dataset.units) == str(from_schedule[name].units)
    for name, residuals in built.residuals().items():
        values = np.asarray(getattr(residuals, "values", residuals), dtype=float)
        assert values.size == record.epochs.size
        scale = float(np.atleast_1d(sigma.values)[0])
        assert np.all(np.abs(values) < scale), name


# endregion Tests #
# --------------#


# -----------------------#
# region Residual plots #
# -----------------------#
def solution_of(spec):
    """What a SolutionOD holds of a filter run on ``spec``: its residuals, their
    epochs, and what each dataset measures, read as SolutionOD reads them."""
    from types import SimpleNamespace

    datasets = spec.computed_datasets()
    data = SimpleNamespace(datasets=list(datasets.values()))
    types, units = scb.SolutionOD._dataset_metadata(SimpleNamespace(filter=SimpleNamespace(measurement_data=data)))
    column = lambda d, key: np.asarray(getattr(d.data[key], "values", d.data[key]), dtype=float).ravel()
    return SimpleNamespace(
        postfits={n: [[r, s] for r, s in zip(column(d, "residuals"), column(d, "sigma"))] for n, d in datasets.items()},
        postfit_epochs={n: column(d, "t2") for n, d in datasets.items()},
        postfits_smoother=None, postfit_epochs_smooth=None,
        dataset_types=types, dataset_units=units,
    )


@pytest.mark.parametrize("source", ["scheduler", "registry"])
@pytest.mark.parametrize("type_name", sorted(MS.MODEL_CLASSES))
def test_residual_plots_group_by_measurement_type(scene, type_name, source):
    """Every residual plot takes the datasets of either tool, of every type and
    of both optical components, and never reads a dataset name to do so."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    observer, target, sigma, model_kwargs = requests(scene)[type_name]
    entry = scb.MeasurementRegistry.resolve(type_name)
    if isinstance(observer, str) and not scene["stations"]:
        pytest.skip(f"station kernels not found: {STATION_KERNELS}")

    # A name that says nothing of the type, and would have been refused
    sched = MS(elevation_mask=AWU(5, deg), noisy=False, output_dir=scene["folder"])
    spec = sched.schedule(
        observer, type_name, sigma=sigma, target=target, dataset_name=f"pass 7 {source}",
        **WINDOW, **model_kwargs,
    )
    if source == "registry":
        record = sched.scheduled[spec.dataset_name]
        spec = scb.MeasurementSpec.build(
            [scb.MeasurementStream(record.file_path, type_name, record.observer, name="pass 7 registry")],
            config=scb.MeasurementConfig(sigma={type_name: sigma}, extra=model_kwargs),
        )
    spec.compute(target, frame=J2000)
    solution = solution_of(spec)
    names = list(solution.postfits)
    components = len(names)
    assert components == (2 if entry.name in MS.OPTICAL_TYPES else 1)
    titles = [scb.MeasurementRegistry.describe(solution.dataset_types[n]) for n in names]
    assert all(title.startswith(entry.label) for title in titles)
    n_obs = len(solution.postfit_epochs[names[0]])
    epochs = scb.EpochArray(solution.postfit_epochs[names[0]], "TDB")

    # One axes per type; the two optical components are two types
    fig = scb.Plotting.plot_postfit_residuals(solution, by_type=True)
    assert [ax.get_title() for ax in fig.axes] == titles
    assert all(str(solution.dataset_units[n]) in ax.get_ylabel() for n, ax in zip(names, fig.axes)
               if solution.dataset_units[n] is not None)

    _, figs = scb.Plotting.plot_postfits_scatter(solution, epochs, names)
    assert [f.axes[0].get_title() for f in figs] == [f"{t} Residuals" for t in titles]
    with pytest.warns(DeprecationWarning):
        _, figs = scb.Plotting.plot_postfits_histogram(solution, epochs, names)
    assert [f.axes[0].get_title() for f in figs] == [f"{t} Residuals" for t in titles]
    with pytest.warns(DeprecationWarning):
        scb.Plotting.plot_postfits_asynchronous(solution, names, 3)
    assert [ax.get_title() for ax in plt.gcf().axes] == [f"{t} Residuals" for t in titles]
    with pytest.warns(DeprecationWarning):
        scb.Plotting.plot_postfits_asynchronous_with_hist(solution, names)
    assert len(plt.gcf().axes) == 2 * components
    assert n_obs > 0
    plt.close("all")


def test_residual_plots_take_an_unknown_type():
    """A dataset no registry entry describes is plotted under its own tag, and one
    with no type at all under its name: neither is refused."""
    from types import SimpleNamespace

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [[1e-3 * k, 1e-2] for k in range(-3, 4)]
    names = ["A Range Rate", "custom", "untyped"]
    solution = SimpleNamespace(
        postfits={n: rows for n in names}, postfits_smoother=None,
        postfit_epochs={n: np.arange(7.0) for n in names}, postfit_epochs_smooth=None,
        # The first is named like one type and is another
        dataset_types={"A Range Rate": "RangeIdeal", "custom": "MyModel"},
        dataset_units={"A Range Rate": "km", "custom": "mm"},
    )
    kinds = scb.Plotting._measurement_kinds(names, solution)
    assert kinds == {"A Range Rate": ("Range", "km"), "custom": ("MyModel", "mm"), "untyped": ("untyped", None)}
    fig = scb.Plotting.plot_postfit_residuals(solution, by_type=True)
    assert [ax.get_title() for ax in fig.axes] == ["Range", "MyModel", "untyped"]
    with pytest.warns(DeprecationWarning):
        scb.Plotting.plot_postfits_asynchronous(solution, names, 3)
    assert [ax.get_title() for ax in plt.gcf().axes] == ["Range Residuals", "MyModel Residuals", "untyped Residuals"]
    plt.close("all")

    # Real and simulated streams of one type share an axes; other units do not
    solution.dataset_types = {"A Range Rate": "DopplerReal", "custom": "DopplerIdeal", "untyped": "RangeIdeal"}
    solution.dataset_units = {"A Range Rate": "Hz", "custom": "Hz", "untyped": "km"}
    fig = scb.Plotting.plot_postfit_residuals(solution, by_type=True)
    assert [ax.get_title() for ax in fig.axes] == ["Doppler", "Range"]
    plt.close("all")

    solution.dataset_types = None
    with pytest.raises(ValueError, match="by_type needs"):
        scb.Plotting.plot_postfit_residuals(solution, by_type=True)


# endregion Residual plots #
# -----------------------#
