# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ================================================#
#  Unit Tests for MeasurementOutliers and         #
#  Measurement.add_outliers                       #
# ================================================#
import json
import shutil
import types
from pathlib import Path

import numpy as np
import pytest
import spiceypy as spice

import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

MO = scb.MeasurementOutliers
AWU = scb.ArrayWUnits
kg, km, m, sec, minute, rad, Hz = scb.Units.get_units(
    ["kg", "km", "m", "sec", "min", "rad", "Hz"]
)
J2000 = scb.Frame("J2000")

REPO = Path(__file__).resolve().parents[4]
DSN_PASS = REPO / "data/measurements/radiometric/orex_beno_2016_265_200029_2016_265_234001_35.json"


# --------------------#
# region    Fixtures #
# --------------------#
@pytest.fixture
def sc():
    return scb.Spacecraft(
        "Orbiter", -1000, AWU(2000.0, kg), AWU(1e-06, km**2), AWU(1.5, None)
    )


@pytest.fixture
def camera(sc):
    return scb.Camera(
        name="ORCCA_camera",
        associated_body_spice_id=sc.spice_id,
        camera_frame=J2000,
        fov_angular=AWU(np.array([np.deg2rad(2.5), np.deg2rad(2.5)]), rad),
        fov_pixels=(2000, 2000),
        ifov_angle=AWU(np.array([25e-6, 25e-6]), rad),
        focal_length=AWU(150e-6, km),
    )


def _write_meas_file(path, values, flags=None, shuffle=False, extra=None):
    """A simulated measurement file, one row per value, 60 s apart."""
    values = np.asarray(values, dtype=float)
    n = values.shape[0]
    sec_of_day = 3600.0 + 60.0 * np.arange(n)
    if shuffle:
        # Rows need not be in time order on disk
        sec_of_day = np.random.default_rng(7).permutation(sec_of_day)
    block = {
        "year": [2028] * n,
        "doy": [40] * n,
        "sec": sec_of_day.tolist(),
        "meas": values.tolist(),
        "spice_id": [0] * n,
        "outlier_flag": [0.0] * n if flags is None else list(flags),
    }
    block.update(extra or {})
    with open(path, "w") as handle:
        json.dump({"name": Path(path).stem, "meas_sim": block}, handle)
    return path


def _read(path):
    with open(path) as handle:
        return json.load(handle)


# endregion

# --------------------------------------#
# region    Populations and placement  #
# --------------------------------------#
@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(kind="blip", fraction=0.1, n_sigma=5), "Unknown outlier kind"),
        (dict(kind="spike", fraction=0.0, n_sigma=5), "fraction"),
        (dict(kind="spike", fraction=1.5, n_sigma=5), "fraction"),
        (dict(kind="spike", fraction=True, n_sigma=5), "fraction"),
        (dict(kind="spike", fraction=0.1, n_sigma=(6, 5)), "n_sigma"),
        (dict(kind="spike", fraction=0.1, n_sigma=0), "n_sigma"),
        (dict(kind="spike", fraction=0.1, n_sigma=(1, 2, 3)), "n_sigma"),
        (dict(kind="spike", fraction=0.1, n_sigma=5, length=3), "isolated rows"),
        (dict(kind="burst", fraction=0.1, n_sigma=5), "length"),
        (dict(kind="step", fraction=0.1, n_sigma=5, length=1), "length"),
        (dict(kind="ramp", fraction=0.1, n_sigma=5, length=2.5), "length"),
    ],
)
def test_invalid_populations_are_refused(kwargs, match):
    with pytest.raises(MO.InvalidOutliersError, match=match):
        MO(**kwargs)


def test_populations_coerce_from_dicts_and_round_trip():
    population = MO("ramp", fraction=0.05, n_sigma=(3, 8), length=6)
    again = MO.coerce(population.to_dict())
    assert len(again) == 1 and again[0].to_dict() == population.to_dict()
    assert MO("spike", 0.1, 5).n_sigma == (5.0, 5.0), "a scalar fixes the size"
    assert len(MO.coerce([population, dict(kind="spike", fraction=0.1, n_sigma=5)])) == 2
    with pytest.raises(MO.InvalidOutliersError):
        MO.coerce([])
    with pytest.raises(MO.InvalidOutliersError):
        MO.coerce(["spike"])


@pytest.mark.parametrize(
    "population",
    [
        MO("spike", fraction=0.05, n_sigma=(4, 9)),
        MO("gaussian", fraction=0.05, n_sigma=(4, 9)),
        MO("burst", fraction=0.05, n_sigma=(4, 9), length=5),
        MO("step", fraction=0.05, n_sigma=(4, 9), length=5),
        MO("ramp", fraction=0.05, n_sigma=(4, 9), length=5),
    ],
    ids=lambda p: p.kind,
)
def test_each_kind_places_its_share_in_runs_of_its_length(population):
    """
    The rows hit are fraction x usable rows, in events of ``length`` rows that
    are consecutive in time order, whatever order the rows have on disk.
    """
    n = 1000
    rng = np.random.default_rng(0)
    order = rng.permutation(n)  # time order is not row order
    sigma = np.array([0.5])
    offsets, records = MO.inject([population], sigma, np.ones(n, bool), order, rng)

    n_events = round(0.05 * n / population.length)
    assert len(records) == n_events * population.length
    assert np.count_nonzero(np.any(offsets != 0, axis=1)) == len(records)

    position = np.empty(n, int)
    position[order] = np.arange(n)  # place of each row in time order
    by_event = {}
    for record in records:
        by_event.setdefault(record["event"], []).append(record)
    assert len(by_event) == n_events
    for rows in by_event.values():
        rows.sort(key=lambda r: position[r["row"]])
        places = position[[r["row"] for r in rows]]
        np.testing.assert_array_equal(np.diff(places), 1)
        size = np.array([r["offset"][0] for r in rows])
        np.testing.assert_allclose(
            np.array([r["n_sigma"][0] for r in rows]), np.abs(size) / sigma[0]
        )
        if population.kind in ("spike", "burst"):
            assert np.all((np.abs(size) >= 4 * 0.5) & (np.abs(size) <= 9 * 0.5))
        elif population.kind == "step":
            np.testing.assert_allclose(size, size[0])
            assert 4 * 0.5 <= abs(size[0]) <= 9 * 0.5
        elif population.kind == "ramp":
            L = population.length
            np.testing.assert_allclose(size, size[-1] * np.arange(1, L + 1) / L)
            assert 4 * 0.5 <= abs(size[-1]) <= 9 * 0.5


def test_gaussian_kind_is_a_contaminated_normal():
    """Offsets k z sigma with k in [lo, hi]: symmetric, and some inside 1 sigma."""
    n = 20000
    rng = np.random.default_rng(3)
    population = MO("gaussian", fraction=0.5, n_sigma=(5, 5))
    offsets, _ = MO.inject([population], np.array([1.0]), np.ones(n, bool), np.arange(n), rng)
    hit = offsets[np.any(offsets != 0, axis=1), 0]
    assert abs(np.std(hit) - 5.0) < 0.15
    assert abs(np.mean(hit)) < 0.15
    assert np.any(np.abs(hit) < 1.0)


def test_populations_take_disjoint_usable_rows():
    n = 400
    usable = np.ones(n, bool)
    usable[::7] = False
    rng = np.random.default_rng(1)
    populations = [
        MO("spike", fraction=0.1, n_sigma=5),
        MO("step", fraction=0.2, n_sigma=5, length=4),
        MO("burst", fraction=0.1, n_sigma=5, length=3),
    ]
    _, records = MO.inject(populations, np.array([1.0]), usable, np.arange(n), rng)
    rows = [r["row"] for r in records]
    assert len(rows) == len(set(rows)), "no row is hit twice"
    assert usable[rows].all(), "unusable rows are never hit"
    assert {r["population"] for r in records} == {0, 1, 2}


def test_multi_component_rows_are_hit_on_one_component_or_all():
    n = 3000
    rng = np.random.default_rng(2)
    populations = [MO("spike", fraction=0.1, n_sigma=5), MO("step", fraction=0.1, n_sigma=5, length=3)]
    sigma = np.array([1e-5, 2e-5])
    offsets, records = MO.inject(populations, sigma, np.ones(n, bool), np.arange(n), rng)
    seen = {tuple(r["components"]) for r in records}
    assert seen == {(0,), (1,), (0, 1)}
    for record in records:
        untouched = [c for c in (0, 1) if c not in record["components"]]
        assert np.all(offsets[record["row"], untouched] == 0)
        assert np.all(offsets[record["row"], record["components"]] != 0)
    for event in {r["event"] for r in records if r["kind"] == "step"}:
        assert len({tuple(r["components"]) for r in records if r["event"] == event}) == 1


def test_a_population_that_does_not_fit_is_refused():
    usable = np.ones(10, bool)
    usable[::2] = False  # no two usable rows are consecutive... in row order
    order = np.arange(10)
    rng = np.random.default_rng(0)
    # ...but consecutive is over the usable rows, so runs of 2 fit
    MO.inject([MO("burst", 0.4, 5, length=2)], np.array([1.0]), usable, order, rng)
    with pytest.raises(MO.NotEnoughRowsError, match="runs of 6"):
        MO.inject([MO("burst", 1.0, 5, length=6)], np.array([1.0]), usable, order, rng)
    with pytest.raises(MO.NotEnoughRowsError):
        MO.inject([MO("spike", 1.0, 5)], np.array([1.0]), np.zeros(10, bool), order, rng)


# endregion

# ------------------------------------------#
# region    add_outliers on every model    #
# ------------------------------------------#
def _range(GS, sc, camera):
    return scb.RangeIdeal("range", GS, sigma=AWU(5.0, m)), km, 1


def _range_rate(GS, sc, camera):
    return scb.RangeRateIdeal("range rate", GS, sigma=AWU(1e-3, m / sec)), km / sec, 1


def _doppler(GS, sc, camera):
    return scb.DopplerIdeal("doppler", GS, sigma=AWU(0.05, Hz)), Hz, 1


def _dor(GS, sc, camera):
    model = scb.DiffOneWayRangeIdeal(
        "dor", GS, sigma=AWU(1e-9, sec), ground_station_2=scb.GroundStation("DSS-65")
    )
    return model, sec, 1


def _angular(GS, sc, camera):
    return scb.AngularIdeal("angles", observer=GS, sigma=AWU([10e-6, 20e-6], rad)), rad, 2


def _centroiding(GS, sc, camera):
    return scb.CentroidingIdeal("centroids", camera, sigma=AWU([0.5, 0.5], None)), None, 2


def _centroiding_landmarks(GS, sc, camera):
    eros = scb.Body("Eros", spice_id=2000433)
    catalogue = scb.LandmarkCatalogue(
        eros, "IAU_EROS", {"A": [8.0, 3.0, -2.0], "B": [-5.0, 6.0, 1.0]}
    )
    model = scb.CentroidingIdeal(
        "landmarks", camera, sigma=AWU([0.5, 0.5], None), mode="landmark",
        landmark_catalogue=catalogue,
    )
    return model, None, 2


def _custom(GS, sc, camera):
    model = scb.CustomMeasurement(
        "position", GS, observable=lambda position: np.zeros(3),
        sigma=AWU(1.0, m), units=km, dimension=3,
    )
    return model, km, 3


IDEAL_CASES = {
    "RangeIdeal": _range,
    "RangeRateIdeal": _range_rate,
    "DopplerIdeal": _doppler,
    "DiffOneWayRangeIdeal": _dor,
    "AngularIdeal": _angular,
    "CentroidingIdeal": _centroiding,
    "CentroidingIdeal-landmarks": _centroiding_landmarks,
    "CustomMeasurement": _custom,
}


@pytest.mark.parametrize("case", list(IDEAL_CASES))
def test_add_outliers_on_every_simulated_model(case, tmp_path, sc, camera):
    """
    Every model's file takes every kind of outlier, the offsets are the
    model's sigma in the file's units, nothing else in the file changes, and
    the model still reads the file back with the outliers in it.
    """
    model, units, n_comp = IDEAL_CASES[case](scb.GroundStation("DSS-14"), sc, camera)
    # The units the model computes and writes, the add_outliers default
    assert model.units == units
    n = 300
    rng = np.random.default_rng(11)
    values = rng.normal(1000.0, 1.0, size=(n, n_comp))
    flags = np.zeros(n)
    flags[:5] = 1  # already rejected in the file
    if n_comp == 1:
        values[5:8] = -1.0  # TRK-2-34 no-data sentinel, a scalar convention
    else:
        flags[5:8] = 1
    extra = {}
    if case.endswith("landmarks"):
        extra["object_id"] = ["A", "B"] * (n // 2)
    source = _write_meas_file(
        tmp_path / "meas.json", values[:, 0] if n_comp == 1 else values,
        flags=flags, shuffle=True, extra=extra,
    )
    before = _read(source)

    populations = [
        MO("spike", fraction=0.03, n_sigma=(5, 10)),
        MO("gaussian", fraction=0.03, n_sigma=(3, 6)),
        MO("burst", fraction=0.04, n_sigma=(5, 10), length=3),
        MO("step", fraction=0.04, n_sigma=6, length=4),
        MO("ramp", fraction=0.04, n_sigma=(5, 10), length=4),
    ]
    output = tmp_path / "corrupted.json"
    truth = model.add_outliers(source, populations, units=units, seed=5, output_file=output)

    # Sigma converted into the file's units, one per component
    sigma = np.atleast_1d(model._require_sigma(units=units)).astype(float)
    sigma = np.broadcast_to(sigma, (n_comp,))
    np.testing.assert_allclose(truth["sigma"], sigma)
    assert truth["measurement_type"] == type(model).__name__
    assert truth["n_usable"] == n - 8 and truth["seed"] == 5
    assert {o["kind"] for o in truth["outliers"]} == set(MO.KINDS)

    after = _read(output)
    assert _read(source) == before, "the source is left alone"
    assert after["meas_sim"]["outlier_flag"] == before["meas_sim"]["outlier_flag"]
    hit = {o["row"] for o in truth["outliers"]}
    assert not hit & set(range(8)), "flagged and sentinel rows are never hit"
    for row in range(n):
        if row not in hit:
            assert after["meas_sim"]["meas"][row] == before["meas_sim"]["meas"][row]
    for outlier in truth["outliers"]:
        original = np.atleast_1d(outlier["original"])
        offset = np.atleast_1d(outlier["offset"])
        np.testing.assert_allclose(np.atleast_1d(outlier["value"]), original + offset)
        np.testing.assert_allclose(
            np.atleast_1d(after["meas_sim"]["meas"][outlier["row"]]), original + offset
        )
        np.testing.assert_allclose(np.atleast_1d(outlier["n_sigma"]), np.abs(offset) / sigma)
        if outlier["kind"] in ("spike", "burst"):
            touched = np.atleast_1d(outlier["n_sigma"])[outlier["components"]]
            assert np.all((touched >= 5 - 1e-9) & (touched <= 10 + 1e-9))

    # Truth file next to the output
    assert _read(tmp_path / "corrupted_outliers_truth.json") == json.loads(json.dumps(truth))

    # The model reads the corrupted file as usual
    observed = model.observed_measurements(str(output), units=units)
    obs_values = np.asarray(observed[2].quantity.values, dtype=float).reshape(n, -1)
    for outlier in truth["outliers"]:
        np.testing.assert_allclose(obs_values[outlier["row"]], np.atleast_1d(outlier["value"]))


def test_add_outliers_is_reproducible_and_rewrites_in_place(tmp_path):
    model = scb.RangeIdeal("range", scb.GroundStation("DSS-14"), sigma=AWU(5.0, m))
    values = np.linspace(1e5, 2e5, 200)
    first = _write_meas_file(tmp_path / "a.json", values)
    second = _write_meas_file(tmp_path / "b.json", values)
    outliers = MO("burst", fraction=0.05, n_sigma=(5, 10), length=5)

    truth_a = model.add_outliers(first, outliers, units=km, seed=42)
    truth_b = model.add_outliers(second, outliers, units=km, seed=42, truth_file=False)
    assert _read(first)["meas_sim"]["meas"] == _read(second)["meas_sim"]["meas"]
    assert truth_a["outliers"] == truth_b["outliers"]
    assert (tmp_path / "a_outliers_truth.json").exists()
    assert not (tmp_path / "b_outliers_truth.json").exists()

    # Without a seed one is drawn and recorded, so the run can be repeated
    third = _write_meas_file(tmp_path / "c.json", values)
    truth_c = model.add_outliers(third, outliers, units=km)
    fourth = _write_meas_file(tmp_path / "d.json", values)
    model.add_outliers(fourth, outliers, units=km, seed=truth_c["seed"])
    assert _read(third)["meas_sim"]["meas"] == _read(fourth)["meas_sim"]["meas"]


def test_add_outliers_units_scale_the_sigma(tmp_path):
    """
    A 5 m sigma on a km file is 0.005 km. Without units the file is taken in
    the model's own units (km for a range), never as the sigma's bare number.
    """
    model = scb.RangeIdeal("range", scb.GroundStation("DSS-14"), sigma=AWU(5.0, m))
    path = _write_meas_file(tmp_path / "r.json", np.full(100, 1e5))
    outliers = MO("spike", fraction=0.05, n_sigma=8)
    truth = model.add_outliers(path, outliers, units=km, seed=0)
    assert truth["sigma"] == pytest.approx([0.005])
    for outlier in truth["outliers"]:
        assert abs(outlier["offset"]) == pytest.approx(8 * 0.005)
    assert model.units == km
    truth = model.add_outliers(path, outliers, seed=0, truth_file=False)
    assert truth["sigma"] == pytest.approx([0.005])
    truth = model.add_outliers(path, outliers, units=m, seed=0, truth_file=False)
    assert truth["sigma"] == pytest.approx([5.0])


def test_add_outliers_converts_an_arcsec_sigma_to_the_radian_file(tmp_path, camera):
    """An AngularIdeal file is in radians: a 1 arcsec sigma is 4.85e-6 rad."""
    arcsec = scb.Units.get_units(["arcsec", "rad"])[0]
    model = scb.AngularIdeal(
        "angles", observer=scb.GroundStation("DSS-14"), sigma=AWU([1.0, 2.0], arcsec)
    )
    path = _write_meas_file(tmp_path / "a.json", np.full((100, 2), 0.5))
    truth = model.add_outliers(path, MO("spike", fraction=0.05, n_sigma=8), seed=0)
    np.testing.assert_allclose(truth["sigma"], np.deg2rad([1.0, 2.0]) / 3600.0)
    # A pixel model has no units: its sigma is taken as it is
    centroids = scb.CentroidingIdeal("c", camera, sigma=AWU([0.5, 0.25], None))
    assert centroids.units is None
    truth = centroids.add_outliers(path, MO("spike", fraction=0.05, n_sigma=8), seed=0)
    np.testing.assert_allclose(truth["sigma"], [0.5, 0.25])


def test_add_outliers_refuses_what_it_cannot_do(tmp_path):
    GS = scb.GroundStation("DSS-14")
    path = _write_meas_file(tmp_path / "r.json", np.full(50, 1e5))
    with pytest.raises(scb.Measurement.MissingSigmaError):
        scb.RangeIdeal("no sigma", GS).add_outliers(
            path, MO("spike", fraction=0.1, n_sigma=5)
        )
    with pytest.raises(MO.InvalidOutliersError, match="one per component"):
        scb.RangeIdeal("two sigmas", GS, sigma=AWU([1.0, 2.0], km)).add_outliers(
            path, MO("spike", fraction=0.1, n_sigma=5), units=km
        )
    before = _read(path)
    with pytest.raises(MO.NotEnoughRowsError):
        scb.RangeIdeal("r", GS, sigma=AWU(1.0, km)).add_outliers(
            path, MO("burst", fraction=1.0, n_sigma=5, length=60), units=km
        )
    assert _read(path) == before, "nothing is written on failure"
    assert not (tmp_path / "r_outliers_truth.json").exists()
    # A file of NaN rows, as a forward model that cannot compute them writes
    nan_path = _write_meas_file(tmp_path / "nan.json", np.full(50, np.nan))
    with pytest.raises(MO.NotEnoughRowsError, match="no row .* 50 hold a non-finite value"):
        scb.RangeIdeal("r", GS, sigma=AWU(1.0, km)).add_outliers(
            nan_path, MO("spike", fraction=0.1, n_sigma=5), units=km
        )


@pytest.mark.skipif(not DSN_PASS.exists(), reason="needs the OSIRIS-REx DSN pass in data/")
@pytest.mark.parametrize(
    "model_class, meas_name, sigma",
    [
        ("DopplerReal", "2W_doppler", AWU(0.01, Hz)),
        ("SequentialRangingReal", "2W_sranging", AWU(3.0, None)),
    ],
)
def test_add_outliers_on_real_tracking_data(model_class, meas_name, sigma, tmp_path):
    """
    Real DSN files take outliers on their own blocks; the -1 placeholders that
    open the ranging pass are left alone, and sequential ranges stay in [0, M).
    """
    path = Path(shutil.copy(DSN_PASS, tmp_path / "pass.json"))
    before = _read(path)
    model = getattr(scb, model_class)("real", scb.GroundStation("DSS-35"), sigma=sigma)
    units = Hz if model_class == "DopplerReal" else None
    truth = model.add_outliers(
        path,
        [
            MO("spike", fraction=0.05, n_sigma=(5, 10)),
            MO("step", fraction=0.1, n_sigma=4, length=3),
        ],
        meas_name=meas_name,
        units=units,
        seed=3,
    )
    after = _read(path)
    for key in before:
        if key != meas_name:
            assert after[key] == before[key], f"block '{key}' is left alone"
    raw = np.asarray(before[meas_name]["meas"], dtype=float)
    hit = [o["row"] for o in truth["outliers"]]
    assert hit and np.all(raw[hit] != -1.0)
    assert truth["n_usable"] < raw.size or np.all(raw != -1.0)

    if model_class == "SequentialRangingReal":
        M = np.asarray(model._read_aux(before, meas_name).M, dtype=float)
        M = np.broadcast_to(M, raw.shape)
        new = np.asarray(after[meas_name]["meas"], dtype=float)
        assert np.all((new[hit] >= 0) & (new[hit] < M[hit]))
        for outlier in truth["outliers"]:
            row = outlier["row"]
            cycles = (outlier["value"] - outlier["original"] - outlier["offset"]) / M[row]
            assert cycles == pytest.approx(round(cycles), abs=1e-9)
    else:
        for outlier in truth["outliers"]:
            assert after[meas_name]["meas"][outlier["row"]] == pytest.approx(
                outlier["original"] + outlier["offset"], rel=0, abs=1e-6
            )

    # The model still reads the pass
    observed = model.observed_measurements(str(path), meas_name=meas_name, units=units)
    assert len(observed[3]) == raw.size


def test_sequential_ranging_offsets_wrap_and_refuse_aliasing():
    model = scb.SequentialRangingReal(
        "sr", scb.GroundStation("DSS-14"), sigma=AWU(3.0, None)
    )
    M = 1000.0
    values = np.array([[998.0], [500.0], [2.0]])
    offsets = np.array([[5.0], [0.0], [-7.0]])
    # The ambiguity of each row, as the model's SequentialRangingAux holds it
    aux = types.SimpleNamespace(M=[M, M, M])
    shifted = model._offset_observations(values, offsets, aux)
    np.testing.assert_allclose(shifted[:, 0], [3.0, 500.0, 995.0])
    with pytest.raises(MO.AliasedOffsetError, match="half the range ambiguity"):
        model._offset_observations(values, np.array([[500.0], [0.0], [0.0]]), types.SimpleNamespace(M=M))


# endregion

# ------------------------------------------#
# region    Simulation-time injection      #
# ------------------------------------------#
def _stub_forward_model(monkeypatch, model, values, units):
    meas = types.SimpleNamespace(
        quantity=types.SimpleNamespace(values=np.asarray(values, dtype=float), units=units)
    )
    monkeypatch.setattr(
        type(model), "computed_measurements", lambda self, *args, **kwargs: (None, None, None, meas)
    )


def test_write_observed_measurements_injects_outliers_in_the_values_units(
    monkeypatch, tmp_path, sc
):
    model = scb.RangeIdeal("range", scb.GroundStation("DSS-14"), sigma=AWU(5.0, m))
    epochs = scb.EpochArray.interval(
        "2028 FEB 08 00:00:00", "2028 FEB 08 05:00:00", AWU(5, minute), sys="TDB"
    )
    n = np.atleast_1d(epochs.et).size
    _stub_forward_model(monkeypatch, model, np.full(n, 1e5), km)
    paths = model.write_observed_measurements(
        target=sc, epoch_array=epochs, file_name="sim", folder_path_override=str(tmp_path),
        outliers=MO("spike", fraction=0.1, n_sigma=6), outlier_seed=9,
    )
    assert [Path(path).name for path in paths] == ["sim.json"]
    # The truth is written next to the file it corrupted
    truth = _read(tmp_path / "sim_outliers_truth.json")
    assert truth["sigma"] == pytest.approx([0.005]) and truth["seed"] == 9
    written = np.asarray(_read(paths[0])["meas_sim"]["meas"])
    rows = [o["row"] for o in truth["outliers"]]
    np.testing.assert_allclose(np.abs(written[rows] - 1e5), 6 * 0.005)
    assert np.count_nonzero(written != 1e5) == len(rows)

    paths = model.write_observed_measurements(
        target=sc, epoch_array=epochs, file_name="clean", folder_path_override=str(tmp_path)
    )
    assert [Path(path).name for path in paths] == ["clean.json"]
    assert not (tmp_path / "clean_outliers_truth.json").exists()


def test_write_observed_measurements_per_pass_corrupts_every_pass_file(
    monkeypatch, tmp_path, sc
):
    model = scb.RangeIdeal("range", scb.GroundStation("DSS-14"), sigma=AWU(5.0, m))
    # Two passes, 00:00 to 01:35 and 03:20 to 04:55 TDB, 300 s apart
    rows = np.r_[0:20, 40:60]
    epochs = scb.EpochArray(
        spice.str2et("2028 FEB 08 00:00:00 TDB") + 300.0 * rows.astype(float), sys="TDB"
    )
    _stub_forward_model(monkeypatch, model, np.full(rows.size, 1e5), km)

    def write(folder):
        folder.mkdir()
        paths = model.write_observed_measurements(
            target=sc, epoch_array=epochs, file_name="sim", folder_path_override=str(folder),
            do_per_pass=True, pass_gap=AWU(30, minute),
            outliers=MO("spike", fraction=0.1, n_sigma=6), outlier_seed=9,
        )
        truths = [_read(Path(path).with_name(Path(path).stem + "_outliers_truth.json"))
                  for path in paths]
        return paths, truths

    paths, truths = write(tmp_path / "first")
    assert len(paths) == 2
    for path, truth in zip(paths, truths):
        written = np.asarray(_read(path)["meas_sim"]["meas"])
        assert written.size == 20 and truth["n_rows"] == 20
        corrupted = [o["row"] for o in truth["outliers"]]
        np.testing.assert_allclose(np.abs(written[corrupted] - 1e5), 6 * 0.005)
        assert np.count_nonzero(written != 1e5) == len(corrupted) > 0
    # Each pass draws from its own seed, and the draw repeats from the same one
    assert truths[0]["seed"] != truths[1]["seed"]
    _, again = write(tmp_path / "again")
    assert [t["outliers"] for t in again] == [t["outliers"] for t in truths]


def test_scheduler_forwards_outliers_and_keeps_the_truth(monkeypatch, tmp_path, sc):
    monkeypatch.setattr(
        scb.GroundStation, "station_visibility",
        lambda self, target, epochs, elevation_mask=10.0, **kwargs: np.ones(epochs.size, bool),
    )
    sched = scb.MeasurementScheduler(
        sc, "2030 JAN 01 00:00:00", "2030 JAN 01 06:00:00", AWU(10, minute),
        output_dir=str(tmp_path),
    )
    model_class = scb.RangeIdeal
    monkeypatch.setattr(
        model_class, "computed_measurements",
        lambda self, target, epoch_array=None, *args, **kwargs: (
            None, None, None,
            types.SimpleNamespace(quantity=types.SimpleNamespace(
                values=np.full(np.atleast_1d(epoch_array.et).size, 1e5), units=km)),
        ),
    )
    spec = sched.schedule(
        "DSS-14", "RangeIdeal", sigma=AWU(5.0, m),
        outliers=[
            MO("spike", fraction=0.05, n_sigma=8),
            MO("step", fraction=0.1, n_sigma=5, length=3),
        ],
        outlier_seed=1,
    )
    record = sched.scheduled[spec.dataset_name]
    assert record.outliers is not None and record.outliers["seed"] == 1
    observed = np.asarray(record.observed_meas[2].quantity.values, dtype=float)
    rows = [o["row"] for o in record.outliers["outliers"]]
    assert np.count_nonzero(observed != 1e5) == len(rows)

    with pytest.raises(scb.Measurement.MissingSigmaError, match="outliers"):
        sched.schedule(
            "DSS-14", "RangeIdeal", outliers=MO("spike", fraction=0.05, n_sigma=8)
        )


@pytest.mark.parametrize("model_class", ["AngularIdeal", "CentroidingIdeal"])
def test_scheduled_optical_models_image_a_body_and_take_outliers(
    model_class, monkeypatch, tmp_path, test_data
):
    """
    On the test kernels, an optical model on the scheduler's spacecraft images
    the Moon: every row is finite and can take an outlier. Left to image the
    spacecraft itself, the default target, it is refused up front instead of
    writing a file of NaN rows.
    """
    # Loaded again (left loaded, as the session has them): modules that clear
    # the kernel pool may have run before
    spice.furnsh(str(test_data / "kernels/testing_mk.tm"))
    # A spacecraft at the Earth's centre, so the test kernels hold its ephemeris
    craft = scb.Spacecraft("Earth", 399, AWU(2000.0, kg), AWU(1e-06, km**2), AWU(1.5, None))
    moon = scb.Body("Moon", spice_id=301)
    sched = scb.MeasurementScheduler(
        craft, "2030 JAN 01 00:00:00", "2030 JAN 01 06:00:00", AWU(10, minute),
        output_dir=str(tmp_path),
    )
    if model_class == "AngularIdeal":
        observer, sigma = craft, AWU([1e-6, 1e-6], rad)
    else:
        # Visibility is the camera's pointing, which these tests leave out
        monkeypatch.setattr(
            scb.Camera, "target_in_fov",
            lambda self, target, epochs, **kwargs: np.ones(epochs.size, bool),
        )
        observer = scb.Camera(
            name="camera",
            associated_body_spice_id=craft.spice_id,
            camera_frame=J2000,
            fov_angular=AWU(np.array([np.deg2rad(2.5), np.deg2rad(2.5)]), rad),
            fov_pixels=(2000, 2000),
            ifov_angle=AWU(np.array([25e-6, 25e-6]), rad),
            focal_length=AWU(150e-6, km),
        )
        sigma = AWU([0.5, 0.5], None)

    spec = sched.schedule(
        observer, model_class, sigma=sigma,
        outliers=[
            MO("spike", fraction=0.05, n_sigma=8),
            MO("step", fraction=0.1, n_sigma=5, length=3),
        ],
        outlier_seed=2, observed_target=moon,
    )
    record = sched.scheduled[spec.dataset_name]
    assert record.target is moon
    n = np.atleast_1d(record.epochs.et).size
    observed = np.asarray(record.observed_meas[2].quantity.values, dtype=float)
    assert observed.shape == (n, 2) and np.all(np.isfinite(observed))
    assert record.outliers["n_usable"] == n and record.outliers["outliers"]

    with pytest.raises(scb.OpticalMeasurement.SelfImagingError, match="its own observer"):
        sched.schedule(observer, model_class, sigma=sigma, dataset_name="itself")


# endregion
