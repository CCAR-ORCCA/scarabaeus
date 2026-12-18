# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==========================================#
#  Unit Tests for the FilterSettings class  #
# ==========================================#
import scarabaeus as scb
import pytest

km, sec = scb.Units.get_units(["km", "sec"])


@pytest.fixture
def covariance():
    return scb.CovarianceMatrix(
        [scb.ArrayWUnits(1.0, km)] * 3 + [scb.ArrayWUnits(1e-3, km / sec)] * 3,
        scb.EpochArray(662731200.0, sys="TDB"),
        from_list=True,
    )


class TestStochasticBatches:
    def test_on_by_default(self, covariance):
        assert scb.FilterSettings(initial_covariance=covariance).stochastic_batches is True

    def test_can_be_turned_off(self, covariance):
        settings = scb.FilterSettings(initial_covariance=covariance, stochastic_batches=False)
        assert settings.stochastic_batches is False

    @pytest.mark.parametrize("value", ["yes", 1, None])
    def test_takes_a_bool_only(self, covariance, value):
        with pytest.raises(scb.FilterSettings.StochasticBatchesError):
            scb.FilterSettings(initial_covariance=covariance, stochastic_batches=value)
