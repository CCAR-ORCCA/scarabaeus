# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =================================================#
#  Unit Tests for the DiffOneWayRangeIdeal class  #
# =================================================#
import scarabaeus as scb
import numpy as np
import pytest

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, m, sec, kg, hr = scb.Units.get_units(["km", "m", "sec", "kg", "hr"])
J2000 = scb.Frame("J2000")


# --------------------#
# region    Fixtures #
# --------------------#
@pytest.fixture
def epochs():
    return scb.EpochArray.interval(
        "2028 Feb 1 00:00:00", "2028 Feb 2 00:00:00", scb.ArrayWUnits(1, hr), sys="TDB")


@pytest.fixture
def GS1():
    """
    Fixture to create a sample measurement for testing.
    """
    return scb.GroundStation("DSS-14")


@pytest.fixture
def GS2():
    """
    Fixture to create a sample measurement for testing.
    """
    return scb.GroundStation("DSS-63")


@pytest.fixture
def sc():
    Orbiter_area = scb.ArrayWUnits(1e-06, km**2)
    Orbiter_cr_srp = scb.ArrayWUnits(1.5, None)
    return scb.Spacecraft(
        "Orbiter", -1000, scb.ArrayWUnits(2000.0, kg), Orbiter_area, Orbiter_cr_srp)


@pytest.fixture
def target_body():
    """A real body (Moon) so computed_measurements/_partials can query SPICE directly."""
    return scb.Body("Moon", spice_id=301)


@pytest.fixture
def et0():
    # Within the loaded earth orientation (PCK) predict window; ground-station
    # frames (ITRF93 etc.) aren't defined outside it.
    return scb.SpiceManager.cal2et("2029 APR 01 00:00:00.000 TDB")


# endregion Fixtures #
# --------------------#

# --------------#
# region Tests #
# --------------#


def _gs_delta_state(station, origin, delta_val, tag="GS1"):
    """A minimal reference state vector carrying a gs_delta_location_ECEF
    entry for ``station`` (matched by spice_id, so ``tag`` only names it)."""
    delta_awf = scb.ArrayWFrame(delta_val, km, scb.Frame("ITRF93"))
    state_def = (
        scb.StateDefinition()
        .position(station, scb.ArrayWFrame(np.zeros(3), km, J2000))
        .param(f"gs_delta_location_ECEF_{tag}", station, delta_awf, dynamics="dynamic")
    )
    return scb.StateArray(scb.EpochArray(0.0, sys="TDB"), origin, state=state_def)


def _shift_gs_delta_location(model, GS1, origin):
    """Perturbation: shift GS1's ECEF location via the reference state vector."""
    model._reference_state_vector = _gs_delta_state(GS1, origin, np.array([1.0, 0.0, 0.0]))


def _apply_meas_bias(model, GS1, origin):
    """Perturbation: apply a constant measurement bias."""
    model._meas_bias = scb.ArrayWFrame(np.array([1.0]), km, J2000)


class TestInitialization:
    def test_attributes_are_stored(self, GS1, GS2):
        """Verifies that object is constructed correctly."""
        name = "GS1 DOR"
        dor_sigma = scb.ArrayWUnits(1e-3, sec)
        Dor_GS1GS2 = scb.DiffOneWayRangeIdeal(
            name=name, instrument=GS1, sigma=dor_sigma, ground_station_2=GS2)

        assert Dor_GS1GS2._name == name
        assert Dor_GS1GS2._instrument == GS1
        assert Dor_GS1GS2._sigma == dor_sigma
        assert Dor_GS1GS2._station == GS2
        assert Dor_GS1GS2.station == GS2
        assert Dor_GS1GS2.sigma == dor_sigma
        assert Dor_GS1GS2.meas_bias is None
        assert Dor_GS1GS2.state_definition is None
        assert Dor_GS1GS2.sequence_definition is None

        state_def = [("position", 3, "estimated", "dynamic", GS1, None)]
        seq_def = ["leg1"]
        Dor_with_defs = scb.DiffOneWayRangeIdeal(
            name=name, instrument=GS1, ground_station_2=GS2,
            state_definition=state_def, sequence_definition=seq_def,
        )
        assert Dor_with_defs.state_definition is state_def
        assert Dor_with_defs.sequence_definition is seq_def


class TestValidation:
    def test_epochs_xor_observed_meas_required(self, sc, epochs, GS1, GS2):
        """Verify that the function prevents invalid input combinations."""
        sigma = scb.ArrayWUnits(1e-3, sec)
        meas_model = scb.DiffOneWayRangeIdeal(
            name="GS1 DOR", instrument=GS1, sigma=sigma, ground_station_2=GS2)  # Example instantiation

        # Test 1: Provide nothing
        with pytest.raises(ValueError, match="Provide exactly one of"):
            meas_model.generate_measurement_dataset("test", target=sc)

        # Test 2: Provide both
        obs_mock = (epochs, np.zeros(epochs.size), None, np.zeros(epochs.size))
        with pytest.raises(ValueError, match="Provide only one of"):
            meas_model.generate_measurement_dataset(
                "test", target=sc, epochs=epochs, observed_meas=obs_mock)


class TestBiasExtraction:
    def test_extract_dor_bias(self, GS1, GS2):
        """Falls back to meas_bias without a reference state vector; with a
        reference state vector, returns the registered dor_bias component
        owned by the instrument station, or None if absent/not matching. The
        bias is a range on the first leg, in km whatever length units it is
        given in; a time is not one."""
        pytest.skip('OLD?')
        bias = scb.ArrayWFrame(np.array([1e-3]), km, J2000)
        meas_model = scb.DiffOneWayRangeIdeal(
            name="DOR", instrument=GS1, ground_station_2=GS2, meas_bias=bias
        )
        assert meas_model._extract_bias("dor_bias", km) is bias.quantity

        meas_model._meas_bias = scb.ArrayWFrame(np.array([1.0]), m, J2000)
        np.testing.assert_allclose(meas_model._extract_bias("dor_bias", km).values, [1e-3])

        meas_model._meas_bias = scb.ArrayWFrame(np.array([1e-3]), sec, J2000)
        with pytest.raises(ValueError, match="do not convert"):
            meas_model._extract_bias("dor_bias", km)

        meas_model_no_bias = scb.DiffOneWayRangeIdeal(
            name="DOR", instrument=GS1, ground_station_2=GS2
        )
        assert meas_model_no_bias._extract_bias("dor_bias", km) is None

        origin = scb.CelestialBody.from_constants("Earth")
        state_def = scb.StateDefinition().position(
            GS1, scb.ArrayWFrame(np.zeros(3), km, J2000)
        )
        state_array = scb.StateArray(
            scb.EpochArray(0.0, sys="TDB"), origin, state=state_def
        )
        meas_model_no_bias._reference_state_vector = state_array
        assert "dor_bias" in scb.StateDefinition._generate_allowed_state_dictionary()
        assert meas_model_no_bias._extract_bias("dor_bias", km) is None

        bias_val = scb.ArrayWFrame(np.array([2e-3]), km, J2000)
        state_def2 = (
            scb.StateDefinition()
            .position(GS1, scb.ArrayWFrame(np.zeros(3), km, J2000))
            .param("dor_bias_GS1", GS1, bias_val, dynamics="dynamic")
        )
        state_array2 = scb.StateArray(
            scb.EpochArray(0.0, sys="TDB"), origin, state=state_def2
        )
        meas_model_no_bias._reference_state_vector = state_array2
        assert meas_model_no_bias._extract_bias("dor_bias", km) is bias_val.quantity

        # dor_bias registered for GS2, not the instrument (GS1) -> no match.
        state_def3 = (
            scb.StateDefinition()
            .position(GS1, scb.ArrayWFrame(np.zeros(3), km, J2000))
            .param("dor_bias_GS2", GS2, bias_val, dynamics="dynamic")
        )
        state_array3 = scb.StateArray(
            scb.EpochArray(0.0, sys="TDB"), origin, state=state_def3
        )
        meas_model_no_bias._reference_state_vector = state_array3
        assert meas_model_no_bias._extract_bias("dor_bias", km) is None


class TestComputedMeasurements:
    def test_requires_epochs(self, GS1, GS2, target_body):
        """Raises when neither epoch_array nor epoch_start/epoch_end is given."""
        pytest.skip('OLD?')
        meas_model = scb.DiffOneWayRangeIdeal(name="DOR", instrument=GS1, ground_station_2=GS2)
        with pytest.raises(ValueError, match="No epochs to evaluate"):
            meas_model.computed_measurements(target_body)

    def test_noisy(self, GS1, GS2, target_body, et0):
        """noisy=True perturbs the ideal measurement."""
        pytest.skip('USE GENERIC')
        sigma = scb.ArrayWUnits(1e-6, sec)
        meas_model = scb.DiffOneWayRangeIdeal(
            name="DOR", instrument=GS1, ground_station_2=GS2, sigma=sigma
        )
        epoch_array = scb.EpochArray(np.array([et0]), sys="TDB")

        clean = meas_model.computed_measurements(
            target_body, epoch_array=epoch_array, frame=J2000, noisy=False
        )[3]
        noisy = meas_model.computed_measurements(
            target_body, epoch_array=epoch_array, frame=J2000, noisy=True
        )[3]
        assert np.any(noisy.quantity.values != clean.quantity.values)

    def test_epoch_array(self, GS1, GS2, target_body, et0):
        """The happy path: DOR computed at each epoch in a given EpochArray."""
        pytest.skip('REDO. What is happy path?')
        meas_model = scb.DiffOneWayRangeIdeal(name="DOR", instrument=GS1, ground_station_2=GS2)
        epoch_array = scb.EpochArray(np.array([et0, et0 + 60.0]), sys="TDB")

        t1, t2, t3, meas = meas_model.computed_measurements(
            target_body, epoch_array=epoch_array, frame=J2000
        )
        assert t1 is epoch_array and t2 is epoch_array and t3 is epoch_array
        assert meas.quantity.values.shape == (2,)
        assert meas.frame is J2000

    def test_start_end_epochs(self, GS1, GS2, target_body, et0):
        """An epoch array is built from epoch_start/epoch_end/tstep when no
        EpochArray is given directly."""
        pytest.skip('USE GENERIC')
        meas_model = scb.DiffOneWayRangeIdeal(name="DOR", instrument=GS1, ground_station_2=GS2)
        epoch_start = scb.EpochArray(et0, sys="TDB")
        epoch_end = scb.EpochArray(et0 + 120.0, sys="TDB")

        t1, _, _, meas = meas_model.computed_measurements(
            target_body, epoch_start=epoch_start, epoch_end=epoch_end, tstep=60.0, frame=J2000
        )
        assert len(t1) == 2
        assert np.allclose(t1.times.values, [et0, et0 + 60.0])
        assert meas.quantity.values.shape == (2,)

    @pytest.mark.parametrize(
        "perturb", [_shift_gs_delta_location, _apply_meas_bias],
        ids=["gs_delta_location", "meas_bias"],
    )
    def test_perturbation_changes_output(self, perturb, GS1, GS2, target_body, et0):
        """A gs_delta_location shift or a meas_bias each change the computed DOR value."""
        pytest.skip('USE GENERIC')
        origin = scb.CelestialBody.from_constants("Earth")
        epoch_array = scb.EpochArray(np.array([et0]), sys="TDB")

        baseline = scb.DiffOneWayRangeIdeal(name="DOR", instrument=GS1, ground_station_2=GS2)
        plain = baseline.computed_measurements(target_body, epoch_array=epoch_array, frame=J2000)[3]

        perturbed_model = scb.DiffOneWayRangeIdeal(name="DOR", instrument=GS1, ground_station_2=GS2)
        perturb(perturbed_model, GS1, origin)
        perturbed = perturbed_model.computed_measurements(
            target_body, epoch_array=epoch_array, frame=J2000
        )[3]

        assert not np.allclose(perturbed.quantity.values, plain.quantity.values)


class TestHTilde:
    def test_eta_srp_gs_delta_bias_dv_man(self, GS1, GS2, target_body, et0):
        """The remaining constant/analytic h_tilde helpers: eta_srp, both
        ground-station delta-location partials, dor_bias, and dv_man."""
        pytest.skip('USE GENERIC')
        meas_model = scb.DiffOneWayRangeIdeal(name="DOR", instrument=GS1, ground_station_2=GS2)

        assert np.allclose(meas_model._compute_h_tilde_eta_srp(), [0.0])
        assert np.allclose(meas_model._compute_h_tilde_dv_man(), [0.0, 0.0, 0.0])

        dor_bias_partial = meas_model._compute_h_tilde_dor_bias()
        c = scb.constants.c.values
        assert dor_bias_partial == pytest.approx(-1.0 / c)

        relative_state_1 = scb.SpiceManager.get_state(
            trgt_bdy=target_body.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS1.name,
        )
        relative_state_2 = scb.SpiceManager.get_state(
            trgt_bdy=target_body.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS2.name,
        )
        h1 = meas_model._compute_h_tilde_gs1_delta_location(relative_state_1)
        h2 = meas_model._compute_h_tilde_gs2_delta_location(relative_state_2)
        h_pos = meas_model._compute_h_tilde_pos(relative_state_1, relative_state_2)

        range1 = relative_state_1[0:3].norm().values
        assert np.allclose(h1, relative_state_1[0:3].values / range1 / c)
        range2 = relative_state_2[0:3].norm().values
        assert np.allclose(h2, -relative_state_2[0:3].values / range2 / c)
        # h_tilde_pos is the target-position partial: +d/dr2 - d/dr1, i.e. -h1 + -h2's negation...
        # simplest cross-check: h1 alone matches the range1-only term of h_tilde_pos.
        assert np.allclose(h_pos, -h1 + (-h2))


class TestPartials:
    def test_legacy_no_state_definition(self, GS1, GS2, target_body, et0):
        """Without a state_definition, assumes target position + zero velocity."""
        pytest.skip('USE GENERIC')
        meas_model = scb.DiffOneWayRangeIdeal(name="DOR", instrument=GS1, ground_station_2=GS2)
        epoch = scb.EpochArray(et0, sys="TDB")

        h_tilde = meas_model._partials(target_body, epoch, frame=J2000)

        relative_state_1 = scb.SpiceManager.get_state(
            trgt_bdy=target_body.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS1.name,
        )
        relative_state_2 = scb.SpiceManager.get_state(
            trgt_bdy=target_body.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS2.name,
        )
        h_pos = meas_model._compute_h_tilde_pos(relative_state_1, relative_state_2)
        assert np.allclose(h_tilde, list(h_pos) + [0.0, 0.0, 0.0])

    def test_state_definition_components(self, GS1, GS2, target_body, et0):
        """Position/velocity are +/-h_tilde for the target and zero for other
        bodies; eta_srp and dv_man use their analytic partials; unknown
        components are zero; gs_delta_location_ECEF and dor_bias both raise
        NotImplementedError."""
        pytest.skip('USE GENERIC')
        other_body = scb.Body("Other", spice_id=-12345)
        meas_model = scb.DiffOneWayRangeIdeal(name="DOR", instrument=GS1, ground_station_2=GS2)
        epoch = scb.EpochArray(et0, sys="TDB")

        meas_model._state_definition = [
            ("position", 3, "estimated", "dynamic", target_body, None),
            ("position", 3, "estimated", "dynamic", other_body, None),
            ("velocity", 3, "estimated", "dynamic", target_body, None),
            ("velocity", 3, "estimated", "dynamic", other_body, None),
            ("eta_srp", 1, "estimated", "static", target_body, None),
            ("dv_man", 3, "estimated", "static", target_body, None),
            ("unknown_param", 2, "estimated", "dynamic", target_body, None),
        ]

        h_tilde = np.array(meas_model._partials(target_body, epoch, frame=J2000))

        relative_state_1 = scb.SpiceManager.get_state(
            trgt_bdy=target_body.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS1.name,
        )
        relative_state_2 = scb.SpiceManager.get_state(
            trgt_bdy=target_body.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS2.name,
        )
        h_pos = meas_model._compute_h_tilde_pos(relative_state_1, relative_state_2)

        assert np.allclose(h_tilde[0:3], h_pos)
        assert np.allclose(h_tilde[3:6], 0.0)
        assert np.allclose(h_tilde[6:9], 0.0)
        assert np.allclose(h_tilde[9:12], 0.0)
        assert h_tilde[12] == pytest.approx(meas_model._compute_h_tilde_eta_srp()[0])
        assert np.allclose(h_tilde[13:16], meas_model._compute_h_tilde_dv_man())
        assert np.allclose(h_tilde[16:18], 0.0)  # unknown_param -> zero

        meas_model._state_definition = [
            ("dor_bias_GS1", 1, "estimated", "dynamic", GS1, None),
            ("dor_bias_GS2", 1, "estimated", "dynamic", GS2, None),
        ]
        h_bias = np.array(meas_model._partials(target_body, epoch, frame=J2000))
        assert np.allclose(h_bias, [-1.0 / scb.constants.c.values, 0.0])

        # Central differences of the computed DOR in each ECEF offset
        # component of either station. The DOR is smooth in the station
        # position, so the truncation error of a 1 m step is far below the
        # tolerance.
        origin = scb.CelestialBody.from_constants("Earth")
        epoch_array = scb.EpochArray(np.array([et0]), sys="TDB")
        step = 1.0e-3
        for tag, station in (("GS1", GS1), ("GS2", GS2)):
            meas_model._state_definition = [
                (f"gs_delta_location_ECEF_{tag}", 3, "estimated", "dynamic", station, None),
            ]
            h_station = np.array(meas_model._partials(target_body, epoch, frame=J2000))
            h_fd = np.empty(3)
            for i in range(3):
                shifted = []
                for sign in (1.0, -1.0):
                    model = scb.DiffOneWayRangeIdeal(
                        name="DOR", instrument=GS1, ground_station_2=GS2
                    )
                    model._reference_state_vector = _gs_delta_state(
                        station, origin, sign * step * np.eye(3)[i], tag=tag
                    )
                    shifted.append(model.computed_measurements(
                        target_body, epoch_array=epoch_array, frame=J2000
                    )[3].quantity.values)
                h_fd[i] = (shifted[0] - shifted[1]) / (2.0 * step)
            assert h_station.shape == (3,)
            assert np.allclose(h_station, h_fd, rtol=1e-6, atol=0.0)

    def test_gs_delta_location_shifts_relative_state(self, GS1, GS2, target_body, et0):
        """A gs_delta_location_ECEF entry for the instrument station shifts
        relative_state_1 before computing partials, same as in
        computed_measurements."""
        pytest.skip('USE GENERIC')
        origin = scb.CelestialBody.from_constants("Earth")
        epoch = scb.EpochArray(et0, sys="TDB")

        plain_model = scb.DiffOneWayRangeIdeal(name="DOR", instrument=GS1, ground_station_2=GS2)
        plain = plain_model._partials(target_body, epoch, frame=J2000)

        shifted_model = scb.DiffOneWayRangeIdeal(name="DOR", instrument=GS1, ground_station_2=GS2)
        shifted_model._reference_state_vector = _gs_delta_state(
            GS1, origin, np.array([1.0e5, 0.0, 0.0])
        )
        shifted = shifted_model._partials(target_body, epoch, frame=J2000)

        assert np.any(np.abs(np.array(shifted) - np.array(plain)) > 1e-10)
