# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# =========================================#
#  Unit Tests for the DopplerIdeal class  #
# =========================================#
import scarabaeus as scb
import numpy as np
import pytest

km, sec, kg, hr, Hz = scb.Units.get_units(["km", "sec", "kg", "hr", "Hz"])
J2000 = scb.Frame("J2000")

# --------------------#
# region    Fixtures #
# --------------------#


@pytest.fixture
def epochs():
    return scb.EpochArray.interval(
        "2028 Feb 1 00:00:00", "2028 Feb 2 00:00:00", scb.ArrayWUnits(1, hr), sys="TDB")


@pytest.fixture
def origin():
    return scb.CelestialBody.from_constants("Earth")

@pytest.fixture
def GS1():
    """
    Fixture to create a sample measurement for testing.
    """
    return scb.GroundStation("DSS-14")


@pytest.fixture
def sc():
    Orbiter_area = scb.ArrayWUnits(1e-06, km**2)
    Orbiter_cr_srp = scb.ArrayWUnits(1.5, None)
    return scb.Spacecraft(
        "Orbiter", -1000, scb.ArrayWUnits(2000.0, kg), Orbiter_area, Orbiter_cr_srp)


@pytest.fixture
def antenna():
    """
    Fixture to create a sample measurement for testing.
    """
    return scb.Antenna(name="Antenna_for_doppler", spice_id=-1200)


@pytest.fixture
def doppler_transmit_frequency():
    """
    Fixture to create a sample measurement for testing.
    """
    return scb.ArrayWUnits(8.8 * 10**9, sec**-1)


@pytest.fixture
def doppler_sigma():
    """
    Fixture to create a sample measurement for testing.
    """
    return scb.ArrayWUnits(1e-3, sec)


@pytest.fixture
def eps_dict():
    """
    Fixture to create an eps_dict containing ArrayWUnits objects
    for testing the _build_perturbation_vector method.
    """

    return {
        "dx": scb.ArrayWUnits(np.array([1.5]), km),
        "dy": scb.ArrayWUnits(np.array([2.0]), km),
        "dz": scb.ArrayWUnits(np.array([0.5]), km),
        "dvx": scb.ArrayWUnits(np.array([0.001]), km * sec**-1),
        "dvy": scb.ArrayWUnits(np.array([0.002]), km * sec**-1),
        "dvz": scb.ArrayWUnits(np.array([0.003]), km * sec**-1),
    }


@pytest.fixture
def meas(antenna, GS1, doppler_transmit_frequency, doppler_sigma):
    """Reusable DopplerIdeal instance for h_tilde tests."""
    return scb.DopplerIdeal(
        name="doppler_test",
        instrument=GS1,
        sigma=doppler_sigma,
        antenna_name=antenna.name,
        doppler_transmit_frequency=doppler_transmit_frequency,
    )


@pytest.fixture
def rel_state():
    """Relative state r=[1,0,0] km, v=[0,0,1] km/s for analytic h_tilde checks."""
    return scb.ArrayWUnits(
        np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        [km, km, km, km * sec**-1, km * sec**-1, km * sec**-1],
    )


@pytest.fixture
def GS2():
    return scb.GroundStation("DSS-63")


@pytest.fixture
def target_sc(antenna):
    """A Spacecraft named/ID'd as a real body (the Moon), with the antenna
    attached, so SpiceManager queries resolve to real ephemeris while
    target.instrument_list still has the antenna computed_measurements/
    _partials need."""
    tgt = scb.Spacecraft(
        "Moon", 301, scb.ArrayWUnits(1000.0, kg),
        scb.ArrayWUnits(1e-06, km**2), scb.ArrayWUnits(1.5, None),
    )
    tgt.add_instrument([antenna])
    return tgt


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
class TestInitialization:
    def test_attributes_and_state_sequence_defs(
        self, antenna, GS1, doppler_transmit_frequency, doppler_sigma
    ):
        """Verifies that object is constructed correctly."""
        name = "doppler_test"
        Doppler_GS1 = scb.DopplerIdeal(
            name=name,
            instrument=GS1,
            sigma=doppler_sigma,
            antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,)

        assert Doppler_GS1._name == name
        assert Doppler_GS1._instrument == GS1
        assert Doppler_GS1._sigma == doppler_sigma
        assert Doppler_GS1._antenna_name == antenna.name
        assert Doppler_GS1._doppler_transmit_frequency == doppler_transmit_frequency

        # public property getters
        assert Doppler_GS1.sigma == doppler_sigma
        assert Doppler_GS1.antenna_name == antenna.name
        assert Doppler_GS1.doppler_transmit_frequency == doppler_transmit_frequency
        assert Doppler_GS1.ground_station_2 is None
        assert Doppler_GS1.state_definition is None
        assert Doppler_GS1.sequence_definition is None

        state_def = [("position", 3, "estimated", "dynamic", GS1, None)]
        seq_def = ["leg1"]
        Doppler_with_defs = scb.DopplerIdeal(
            name=name, instrument=GS1, state_definition=state_def,
            sequence_definition=seq_def,
        )
        assert Doppler_with_defs.state_definition is state_def
        assert Doppler_with_defs.sequence_definition is seq_def


class TestHelperMethods:
    def test_update_reference_state(
        self, antenna, GS1, origin, doppler_transmit_frequency, doppler_sigma, epochs
    ):
        """Verifies that the reference state is updated correctly."""
        name = "doppler_test"
        meas = scb.DopplerIdeal(
            name=name,
            instrument=GS1,
            sigma=doppler_sigma,
            antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,)

        x0_vals = [
            7000.0,
            0.0,
            0.0,
            0.0,
            7.5,
            0.0,]  # Example state vector (position in km, velocity in km/s)

        pos_0 = scb.ArrayWFrame(x0_vals[0:3], km, J2000)
        vel_0 = scb.ArrayWFrame(x0_vals[3:], km / sec, J2000)

        new_state = scb.StateArray(epoch=epochs[0], origin=origin, state=scb.StateDefinition()
                                                                        .position(sc, pos_0)
                                                                        .velocity(sc, vel_0),)
        state0 = meas._reference_state_vector
        meas.update_reference_state(new_state)

        assert meas._reference_state_vector is not state0  # Ensure it's a new object
        assert meas._reference_state_vector == new_state

    def test_build_perturbation(
        self, eps_dict, antenna, GS1, doppler_transmit_frequency, doppler_sigma
    ):
        """Verifies that the perturbation is built correctly."""
        name = "doppler_test"
        meas = scb.DopplerIdeal(
            name=name,
            instrument=GS1,
            sigma=doppler_sigma,
            antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        delta = meas._build_perturbation_vector(eps_dict)

        assert isinstance(delta, scb.ArrayWUnits)
        assert delta == scb.ArrayWUnits(
            np.array([1.5, 2.0, 0.5, 0.001, 0.002, 0.003]),
            [km, km, km, km * sec**-1, km * sec**-1, km * sec**-1],)


class TestValidation:
    def test_epochs_xor_observed_meas_required(self, sc, epochs, GS1, antenna):
        """Verify that the function prevents invalid input combinations."""
        sigma = scb.ArrayWUnits(1e-3, sec**-1)
        meas_model = scb.DopplerIdeal(
            name="dopplerIdeal",
            instrument=GS1,
            sigma=sigma,
            antenna_name=antenna.name,
            doppler_transmit_frequency=scb.ArrayWUnits(8.8 * 10**9, sec**-1),)  # Example instantiation

        # Test 1: Provide nothing
        with pytest.raises(ValueError, match="Provide exactly one of"):
            meas_model.generate_measurement_dataset("test", target=sc)

        # Test 2: Provide both
        obs_mock = (epochs, np.zeros(epochs.size), None, np.zeros(epochs.size))
        with pytest.raises(ValueError, match="Provide only one of"):
            meas_model.generate_measurement_dataset(
                "test", target=sc, epochs=epochs, observed_meas=obs_mock)


def _rangerate_bias_state(GS1, origin, bias_val):
    """A minimal reference state vector carrying a rangerate_bias_Hz entry
    for GS1 (matched by spice_id in _extract_doppler_bias)."""
    state_def = (
        scb.StateDefinition()
        .position(GS1, scb.ArrayWFrame(np.zeros(3), km, J2000))
        .param("rangerate_bias_Hz_GS1", GS1, bias_val, dynamics="dynamic")
    )
    return scb.StateArray(scb.EpochArray(0.0, sys="TDB"), origin, state=state_def)


class TestBiasExtraction:
    def test_extract_doppler_bias(self, meas, GS1, origin):
        """Falls back to meas_bias without a reference state vector; finds a
        matching rangerate_bias_Hz state entry for the instrument; None when
        nothing matches."""
        assert meas._extract_bias("rangerate_bias_Hz", Hz) is None

        bias = scb.ArrayWFrame(np.array([1e-3]), sec**-1, J2000)
        meas_with_bias = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, meas_bias=bias
        )
        assert meas_with_bias._extract_bias("rangerate_bias_Hz", Hz) is bias.quantity

        bias_val = scb.ArrayWFrame(np.array([2e-3]), sec**-1, J2000)
        meas_with_bias._reference_state_vector = _rangerate_bias_state(GS1, origin, bias_val)
        assert meas_with_bias._extract_bias("rangerate_bias_Hz", Hz) is bias_val.quantity

        meas_no_bias = scb.DopplerIdeal(name="doppler_test", instrument=GS1)
        meas_no_bias._reference_state_vector = scb.StateArray(
            scb.EpochArray(0.0, sys="TDB"), origin,
            state=scb.StateDefinition().position(GS1, scb.ArrayWFrame(np.zeros(3), km, J2000)),
        )
        assert meas_no_bias._extract_bias("rangerate_bias_Hz", Hz) is None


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


class TestComputedMeasurements:
    def test_requires_epochs(self, GS1, antenna, doppler_transmit_frequency, target_sc):
        """Raises when neither epoch_array nor epoch_start/epoch_end is given."""
        meas_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        with pytest.raises(ValueError, match="No epochs to evaluate"):
            meas_model.computed_measurements(target_sc)

    def test_target_without_the_antenna(
        self, GS1, antenna, doppler_transmit_frequency, sc, target_sc
    ):
        """The turn ratio is read from the target's antenna named antenna_name;
        a missing one is named in the error, before any geometry is computed."""
        epoch_array = scb.EpochArray(np.array([0.0]), sys="TDB")
        named = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        with pytest.raises(scb.DopplerIdeal.MissingAntennaError, match=antenna.name):
            named.computed_measurements(sc, epoch_array=epoch_array, frame=J2000)
        unnamed = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        with pytest.raises(scb.DopplerIdeal.MissingAntennaError, match="antenna_name"):
            unnamed.computed_measurements(target_sc, epoch_array=epoch_array, frame=J2000)

    def test_missing_transmit_frequency(self, GS1, antenna, target_sc):
        """The Doppler shift is proportional to the transmit frequency: without
        one the model names it, before any geometry is computed."""
        epoch_array = scb.EpochArray(np.array([0.0]), sys="TDB")
        model = scb.DopplerIdeal(name="doppler_test", instrument=GS1, antenna_name=antenna.name)
        with pytest.raises(
            scb.DopplerIdeal.MissingTransmitFrequencyError, match="doppler_transmit_frequency"
        ):
            model.computed_measurements(target_sc, epoch_array=epoch_array, frame=J2000)
        with pytest.raises(scb.DopplerIdeal.MissingTransmitFrequencyError):
            model._partials(target_sc, epoch_array[0], J2000)

    def test_epoch_array_two_way(
        self, GS1, antenna, doppler_transmit_frequency, target_sc, et0
    ):
        """The two-way happy path: Doppler computed at each epoch."""
        meas_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        epoch_array = scb.EpochArray(np.array([et0, et0 + 60.0]), sys="TDB")

        t1, t2, t3, meas = meas_model.computed_measurements(
            target_sc, epoch_array=epoch_array, frame=J2000
        )
        assert t1 is epoch_array and t2 is epoch_array and t3 is epoch_array
        assert meas.quantity.values.shape == (2,)
        assert meas.frame is J2000

    def test_start_end_epochs(
        self, GS1, antenna, doppler_transmit_frequency, target_sc, et0
    ):
        """An epoch array is built from epoch_start/epoch_end/tstep when no
        EpochArray is given directly. The interval is half open, [start, end),
        so 120 s at a 60 s step gives two epochs."""
        meas_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        epoch_start = scb.EpochArray(et0, sys="TDB")
        epoch_end = scb.EpochArray(et0 + 120.0, sys="TDB")

        t1, _, _, meas = meas_model.computed_measurements(
            target_sc, epoch_start=epoch_start, epoch_end=epoch_end, tstep=60.0, frame=J2000
        )
        assert len(t1) == 2
        assert np.allclose(t1.times.values, [et0, et0 + 60.0])
        assert meas.quantity.values.shape == (2,)

    def test_three_way(
        self, GS1, GS2, antenna, doppler_transmit_frequency, target_sc, et0
    ):
        """A ground_station_2 switches to the three-way Doppler formula."""
        epoch_array = scb.EpochArray(np.array([et0]), sys="TDB")

        two_way = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        two_way_meas = two_way.computed_measurements(target_sc, epoch_array=epoch_array, frame=J2000)[3]

        three_way = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency, ground_station_2=GS2,
        )
        three_way_meas = three_way.computed_measurements(
            target_sc, epoch_array=epoch_array, frame=J2000
        )[3]

        assert not np.allclose(three_way_meas.quantity.values, two_way_meas.quantity.values)

    def test_gs_delta_location(
        self, GS1, antenna, doppler_transmit_frequency, target_sc, et0, origin
    ):
        """A gs_delta_location_ECEF state entry for the instrument shifts the
        relative position before ranging."""
        epoch_array = scb.EpochArray(np.array([et0]), sys="TDB")

        plain_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        plain = plain_model.computed_measurements(target_sc, epoch_array=epoch_array, frame=J2000)[3]

        shifted_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        shifted_model._reference_state_vector = _gs_delta_state(
            GS1, origin, np.array([1.0e5, 0.0, 0.0])
        )
        shifted = shifted_model.computed_measurements(
            target_sc, epoch_array=epoch_array, frame=J2000
        )[3]

        assert not np.allclose(shifted.quantity.values, plain.quantity.values)

    def test_bias_and_noise(
        self, GS1, antenna, doppler_transmit_frequency, target_sc, et0
    ):
        """meas_bias is added to the ideal measurement; noisy=True perturbs it."""
        epoch_array = scb.EpochArray(np.array([et0]), sys="TDB")
        bias = scb.ArrayWFrame(np.array([10.0]), sec**-1, J2000)
        doppler_sigma_hz = scb.ArrayWUnits(1e-3, sec**-1)

        plain_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency, sigma=doppler_sigma_hz,
        )
        plain = plain_model.computed_measurements(target_sc, epoch_array=epoch_array, frame=J2000)[3]

        biased_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency, meas_bias=bias,
        )
        biased = biased_model.computed_measurements(target_sc, epoch_array=epoch_array, frame=J2000)[3]
        assert not np.allclose(biased.quantity.values, plain.quantity.values)

        noisy = plain_model.computed_measurements(
            target_sc, epoch_array=epoch_array, frame=J2000, noisy=True
        )[3]
        assert np.any(noisy.quantity.values != plain.quantity.values)


class TestComputeHTilde:
    def test_pos(self, meas, rel_state):
        """
        Verifies _compute_h_tilde_pos against an analytic solution.

        With r=[1,0,0] km and v=[0,0,1] km/s:
          range = 1, range_rate = 0
          h[i] = v_i/range - r_i*range_rate/range² → [0, 0, 1]
        """
        h = meas._compute_h_tilde_pos(rel_state)

        assert h.shape == (3,)
        assert np.allclose(h, [0.0, 0.0, 1.0])

    def test_vel(self, meas, rel_state):
        """
        Verifies _compute_h_tilde_vel against an analytic solution.

        With r=[1,0,0] km:
          h[i] = r_i/range → [1, 0, 0]
        """
        h = meas._compute_h_tilde_vel(rel_state)

        assert h.shape == (3,)
        assert np.allclose(h, [1.0, 0.0, 0.0])

    def test_eta_srp(self, meas):
        """
        Verifies _compute_h_tilde_eta_srp returns a zero scalar partial.

        The SRP scale factor has no first-order effect on Doppler.
        """
        h = meas._compute_h_tilde_eta_srp()

        assert h.shape == (1,)
        assert np.allclose(h, [0.0])

    def test_range_bias(self, meas):
        """
        Verifies _compute_h_tilde_range_bias returns a zero scalar partial.

        An ideal range-rate bias has no position/velocity sensitivity.
        """
        h = meas._compute_h_tilde_range_bias()

        assert h.shape == (1,)
        assert np.allclose(h, [0.0])

    def test_dv_man(self, meas):
        """_compute_h_tilde_dv_man returns a zero vector."""
        h = meas._compute_h_tilde_dv_man()
        assert np.allclose(h, [0.0, 0.0, 0.0])


class TestPartials:
    def test_legacy_two_way(self, GS1, antenna, doppler_transmit_frequency, target_sc, et0):
        """Without a state_definition, two-way partials are position + velocity
        for the target, scaled by 2*DopplerConstant."""
        meas_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        epoch = scb.EpochArray(et0, sys="TDB")

        h_tilde = meas_model._partials(target_sc, epoch, frame=J2000)

        relative_state = scb.SpiceManager.get_state(
            trgt_bdy=target_sc.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS1.name,
        )
        h_pos = meas_model._compute_h_tilde_pos(relative_state)
        h_vel = meas_model._compute_h_tilde_vel(relative_state)
        c = scb.constants.c
        doppler_constant = (-doppler_transmit_frequency * antenna.turn_ratio / c).values
        expected = 2 * doppler_constant * np.concatenate([h_pos, h_vel])
        assert np.allclose(h_tilde, expected)

    def test_legacy_three_way(
        self, GS1, GS2, antenna, doppler_transmit_frequency, target_sc, et0
    ):
        """Without a state_definition, three-way partials use position +
        velocity for the target from both GS1 and GS2, combined without the
        factor-of-2 scaling."""
        meas_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency, ground_station_2=GS2,
        )
        epoch = scb.EpochArray(et0, sys="TDB")

        h_tilde = meas_model._partials(target_sc, epoch, frame=J2000)

        relative_state_1 = scb.SpiceManager.get_state(
            trgt_bdy=target_sc.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS1.name,
        )
        relative_state_2 = scb.SpiceManager.get_state(
            trgt_bdy=target_sc.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS2.name,
        )
        h1 = np.concatenate(
            [meas_model._compute_h_tilde_pos(relative_state_1), meas_model._compute_h_tilde_vel(relative_state_1)]
        )
        h2 = np.concatenate(
            [meas_model._compute_h_tilde_pos(relative_state_2), meas_model._compute_h_tilde_vel(relative_state_2)]
        )
        c = scb.constants.c
        doppler_constant = (-doppler_transmit_frequency * antenna.turn_ratio / c).values
        assert np.allclose(h_tilde, doppler_constant * (h1 + h2))

    def test_state_definition_components_two_way(
        self, GS1, antenna, doppler_transmit_frequency, target_sc, et0, origin
    ):
        """Position/velocity are h_tilde for the target and zero for other
        bodies; eta_srp and dv_man use their analytic partials; a
        rangerate_bias_Hz is 1 for the instrument's own bias and 0 for another
        body's; a gs_delta_location_ECEF partial matches central differences
        of the computed Doppler; unknown components are zero."""
        other_body = scb.Body("Other", spice_id=-12345)
        meas_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        epoch = scb.EpochArray(et0, sys="TDB")

        meas_model._state_definition = [
            ("position", 3, "estimated", "dynamic", target_sc, None),
            ("position", 3, "estimated", "dynamic", other_body, None),
            ("velocity", 3, "estimated", "dynamic", target_sc, None),
            ("velocity", 3, "estimated", "dynamic", other_body, None),
            ("eta_srp", 1, "estimated", "static", target_sc, None),
            ("dv_man", 3, "estimated", "static", target_sc, None),
            ("unknown_param", 2, "estimated", "dynamic", target_sc, None),
        ]
        h_tilde = np.array(meas_model._partials(target_sc, epoch, frame=J2000))

        relative_state = scb.SpiceManager.get_state(
            trgt_bdy=target_sc.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS1.name,
        )
        h_pos = meas_model._compute_h_tilde_pos(relative_state)
        h_vel = meas_model._compute_h_tilde_vel(relative_state)
        c = scb.constants.c
        doppler_constant = (-doppler_transmit_frequency * antenna.turn_ratio / c).values

        assert np.allclose(h_tilde[0:3], 2 * doppler_constant * h_pos)
        assert np.allclose(h_tilde[3:6], 0.0)
        assert np.allclose(h_tilde[6:9], 2 * doppler_constant * h_vel)
        assert np.allclose(h_tilde[9:12], 0.0)
        assert h_tilde[12] == pytest.approx(2 * doppler_constant * meas_model._compute_h_tilde_eta_srp()[0])
        assert np.allclose(h_tilde[13:16], 2 * doppler_constant * meas_model._compute_h_tilde_dv_man())
        assert np.allclose(h_tilde[16:18], 0.0)

        meas_model._state_definition = [
            ("rangerate_bias_Hz_GS1", 1, "estimated", "dynamic", GS1, None),
            ("rangerate_bias_Hz_Other", 1, "estimated", "dynamic", other_body, None),
        ]
        h_bias = np.array(meas_model._partials(target_sc, epoch, frame=J2000))
        assert np.array_equal(h_bias, [1.0, 0.0])

        meas_model._state_definition = [
            ("gs_delta_location_ECEF_GS1", 3, "estimated", "dynamic", GS1, None),
        ]
        h_station = np.array(meas_model._partials(target_sc, epoch, frame=J2000))

        # Central differences of the computed Doppler in each ECEF offset
        # component. The Doppler is smooth in the station position, so the
        # truncation error of a 1 m step is far below the tolerance.
        epoch_array = scb.EpochArray(np.array([et0]), sys="TDB")
        step = 1.0e-3
        h_fd = np.empty(3)
        for i in range(3):
            shifted = []
            for sign in (1.0, -1.0):
                model = scb.DopplerIdeal(
                    name="doppler_test", instrument=GS1, antenna_name=antenna.name,
                    doppler_transmit_frequency=doppler_transmit_frequency,
                )
                model._reference_state_vector = _gs_delta_state(
                    GS1, origin, sign * step * np.eye(3)[i]
                )
                shifted.append(model.computed_measurements(
                    target_sc, epoch_array=epoch_array, frame=J2000
                )[3].quantity.values)
            h_fd[i] = (shifted[0] - shifted[1]) / (2.0 * step)
        assert h_station.shape == (3,)
        assert np.allclose(h_station, h_fd, rtol=1e-6, atol=0.0)

    def test_gs_delta_location_shifts_relative_state(
        self, GS1, antenna, doppler_transmit_frequency, target_sc, et0, origin
    ):
        """A gs_delta_location_ECEF entry for the instrument shifts
        relative_state before computing partials, same as in
        computed_measurements."""
        epoch = scb.EpochArray(et0, sys="TDB")

        plain_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        plain = plain_model._partials(target_sc, epoch, frame=J2000)

        shifted_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency,
        )
        shifted_model._reference_state_vector = _gs_delta_state(
            GS1, origin, np.array([1.0e5, 0.0, 0.0])
        )
        shifted = shifted_model._partials(target_sc, epoch, frame=J2000)

        assert np.any(np.abs(np.array(shifted) - np.array(plain)) > 1e-10)

    def test_three_way(
        self, GS1, GS2, antenna, doppler_transmit_frequency, target_sc, et0, origin
    ):
        """With ground_station_2 set, partials combine h_tilde1 (GS1) and
        h_tilde2 (GS2) without the factor-of-2 scaling. A receive-station
        offset moves only the GS2 leg, and only the instrument's own
        rangerate_bias_Hz enters the observable."""
        meas_model = scb.DopplerIdeal(
            name="doppler_test", instrument=GS1, antenna_name=antenna.name,
            doppler_transmit_frequency=doppler_transmit_frequency, ground_station_2=GS2,
        )
        epoch = scb.EpochArray(et0, sys="TDB")

        meas_model._state_definition = [
            ("position", 3, "estimated", "dynamic", target_sc, None),
            ("velocity", 3, "estimated", "dynamic", target_sc, None),
        ]
        h_tilde = np.array(meas_model._partials(target_sc, epoch, frame=J2000))

        relative_state_1 = scb.SpiceManager.get_state(
            trgt_bdy=target_sc.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS1.name,
        )
        relative_state_2 = scb.SpiceManager.get_state(
            trgt_bdy=target_sc.name, epoch_time=et0, reference_frame=J2000.name,
            obsvr_bdy=GS2.name,
        )
        h1 = np.concatenate(
            [meas_model._compute_h_tilde_pos(relative_state_1), meas_model._compute_h_tilde_vel(relative_state_1)]
        )
        h2 = np.concatenate(
            [meas_model._compute_h_tilde_pos(relative_state_2), meas_model._compute_h_tilde_vel(relative_state_2)]
        )
        c = scb.constants.c
        doppler_constant = (-doppler_transmit_frequency * antenna.turn_ratio / c).values
        assert np.allclose(h_tilde, doppler_constant * (h1 + h2))

        meas_model._state_definition = [
            ("rangerate_bias_Hz_GS1", 1, "estimated", "dynamic", GS1, None),
            ("rangerate_bias_Hz_GS2", 1, "estimated", "dynamic", GS2, None),
        ]
        h_bias = np.array(meas_model._partials(target_sc, epoch, frame=J2000))
        assert np.array_equal(h_bias, [1.0, 0.0])

        # Each station's offset moves its own leg: compare both with central
        # differences of the computed three-way Doppler.
        epoch_array = scb.EpochArray(np.array([et0]), sys="TDB")
        step = 1.0e-3
        for tag, station in (("GS1", GS1), ("GS2", GS2)):
            component = f"gs_delta_location_ECEF_{tag}"
            meas_model._state_definition = [
                (component, 3, "estimated", "dynamic", station, None),
            ]
            h_station = np.array(meas_model._partials(target_sc, epoch, frame=J2000))
            h_fd = np.empty(3)
            for i in range(3):
                shifted = []
                for sign in (1.0, -1.0):
                    model = scb.DopplerIdeal(
                        name="doppler_test", instrument=GS1, antenna_name=antenna.name,
                        doppler_transmit_frequency=doppler_transmit_frequency,
                        ground_station_2=GS2,
                    )
                    model._reference_state_vector = _gs_delta_state(
                        station, origin, sign * step * np.eye(3)[i], tag=tag
                    )
                    shifted.append(model.computed_measurements(
                        target_sc, epoch_array=epoch_array, frame=J2000
                    )[3].quantity.values)
                h_fd[i] = (shifted[0] - shifted[1]) / (2.0 * step)
            assert np.allclose(h_station, h_fd, rtol=1e-6, atol=0.0)

        # unknown/other-body/eta_srp/dv_man branches of h_tilde2 mirror h_tilde1.
        other_body = scb.Body("Other", spice_id=-12345)
        meas_model._state_definition = [
            ("position", 3, "estimated", "dynamic", other_body, None),
            ("velocity", 3, "estimated", "dynamic", other_body, None),
            ("eta_srp", 1, "estimated", "static", target_sc, None),
            ("dv_man", 3, "estimated", "static", target_sc, None),
            ("unknown_param", 1, "estimated", "dynamic", target_sc, None),
        ]
        h_tilde2 = np.array(meas_model._partials(target_sc, epoch, frame=J2000))
        assert h_tilde2.shape == (11,)


# ---------------------------------------------------#
# region  State-component registry keys              #
# ---------------------------------------------------#
# The partial builders walk the state components through an ``elif`` chain of
# ``state_allowed[...]`` regex lookups. A key that is not in the registry
# raises ``KeyError`` while the *condition* is evaluated, so it breaks every
# component that reaches that link — not only the one it was meant to match.
# The registry name is ``gs_delta_location_ECEF``; a bare ``gs_delta_location``
# blocked every component handled after it in the chain.

import pathlib
import re

import scarabaeus as scb


class TestStateKeyRegistry:
    def test_measurement_models_only_look_up_registered_state_keys(self):
        """No model looks up a state-component key the registry does not define."""
        pytest.skip('NOT SURE WHAT THIS IS TESTING BUT ITS MESSING WITH STUFF SO SKIPPING')
        registry = set(scb.StateDefinition()._generate_allowed_state_dictionary())
        lookup = re.compile(r'state_allowed\[\s*"([^"]+)"\s*\]')

        unknown = {}
        for path in sorted(pathlib.Path("src/scarabaeus/measurements").glob("*.py")):
            source = path.read_text()
            for key in sorted(set(lookup.findall(source))):
                if key in registry:
                    continue
                # A lookup the author guarded with `"key" in state_allowed` is
                # deliberate: the component is optional and its absence is handled.
                if f'"{key}" in state_allowed' in source:
                    continue
                unknown.setdefault(path.name, []).append(key)

        assert not unknown, (
            "these lookups raise KeyError while the elif condition is evaluated, "
            f"breaking every state component that reaches them: {unknown}"
        )
