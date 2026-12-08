# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==============================================#
#  Unit Tests for the MeasurementConfig class  #
# ==============================================#
import scarabaeus as scb


# --------------#
# region Tests #
# --------------#
class TestConfig:
    def test_sigma_by_type(self):
        cfg = scb.MeasurementConfig(sigma={"SequentialRangingReal": 1.0})
        assert cfg.get_sigma("SequentialRangingReal") == 1.0

    def test_sigma_by_dataset_name_wins(self):
        cfg = scb.MeasurementConfig(
            sigma={"SequentialRangingReal": 1.0, "GS1 Real Range": 2.0})
        assert cfg.get_sigma("SequentialRangingReal", "GS1 Real Range") == 2.0

    def test_missing_sigma_is_none(self):
        """There is no default; the model that needs one reports it missing."""
        assert scb.MeasurementConfig().get_sigma("SequentialRangingReal") is None

    def test_bias_defaults_to_zero(self):
        assert scb.MeasurementConfig().get_bias("SequentialRangingReal") == 0.0

    def test_table_is_keyed_by_model_class_name(self):
        """A key is the model class name, so the real and the ideal Doppler
        model are configured apart and a short name matches nothing."""
        cfg = scb.MeasurementConfig(
            sigma={"DopplerReal": 1.0, "Doppler": 5.0},
            bias={"SequentialRangingReal": 2.0})
        assert cfg.get_sigma("DopplerReal") == 1.0
        assert cfg.get_sigma("DopplerIdeal") is None
        assert cfg.get_bias("SequentialRangingReal") == 2.0
        assert cfg.get_sigma("RangeRateIdeal") is None

    def test_extra_is_extensible(self):
        cfg = scb.MeasurementConfig(extra={"anything": 1})
        assert cfg.extra["anything"] == 1


# endregion Tests #
# --------------#
