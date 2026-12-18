# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==============================================#
#  Unit Tests for the FilterDataManager class  #
# ==============================================#
import scarabaeus as scb

import numpy as np
import pytest

pytestmark = pytest.mark.skip(reason = 'SKIPPING FOR NOW')

# --------------------#
# region    Fixtures #
# --------------------#
NAMES = ["t1", "t2", "t3", "computed", "observed",
         "residuals", "partials", "sigma", "outlier_flag"]


def _dataset(name, t2, flags, residuals=None):
    """Minimal MeasurementDataSet with controllable t2 and outlier flags."""
    n = len(t2)
    residuals = np.zeros(n) if residuals is None else np.asarray(residuals, float)
    values = [
        np.asarray(t2, float) - 1.0,     # t1
        np.asarray(t2, float),           # t2
        np.asarray(t2, float) + 1.0,     # t3
        np.zeros(n),                     # computed
        residuals.copy(),                # observed
        residuals,                       # residuals
        np.zeros((n, 6)),                # partials
        np.ones(n),                      # sigma
        np.asarray(flags, float),        # outlier_flag
    ]
    return scb.MeasurementDataSet(
        set_name=name, measurements=values, names=NAMES,
        instrument=scb.GroundStation("DSS-24"), target=None,
        epochs_t3=None, measurement_type="TestRange",
    )

# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
# def test_initialization():
#     """
#     Verifies that object is constructed correctly.
#     """
#     pytest.skip()


# Outlier gating
class TestFilterGating:
    def test_flagged_measurements_excluded(self):
        ds = _dataset("d", t2=[10.0, 20.0, 30.0], flags=[0, 1, 0])
        idx = scb.FilterDataManager._combine_indices_by_t2([ds])

        assert sorted(idx) == [10.0, 30.0], "flagged t2 must not appear"
        for entries in idx.values():
            for e in entries:
                assert 1 not in e["indices"], "flagged index must not be selected"

    def test_fully_flagged_epoch_dropped_not_empty(self):
        """A t2 with every measurement flagged must vanish, not survive empty.

        get_spacecraft_times() is built from these keys and the filters then
        index straight back in, so an empty entry would raise rather than
        simply skip the epoch.
        """
        ds = _dataset("d", t2=[10.0, 20.0], flags=[1, 0])
        idx = scb.FilterDataManager._combine_indices_by_t2([ds])

        assert 10.0 not in idx
        mgr = scb.FilterDataManager([ds])
        assert 10.0 not in mgr.get_spacecraft_times()

    def test_shared_epoch_keeps_unflagged_dataset(self):
        """Two datasets at one t2; flagging one must not drop the other."""
        a = _dataset("a", t2=[10.0], flags=[1])
        b = _dataset("b", t2=[10.0], flags=[0])
        idx = scb.FilterDataManager._combine_indices_by_t2([a, b])

        assert 10.0 in idx
        names = [e["dataset"].set_name for e in idx[10.0]]
        assert names == ["b"]

    def test_unflagged_data_passes_through_unchanged(self):
        ds = _dataset("d", t2=[10.0, 20.0, 30.0], flags=[0, 0, 0])
        idx = scb.FilterDataManager._combine_indices_by_t2([ds])
        assert sorted(idx) == [10.0, 20.0, 30.0]

    def test_missing_outlier_flag_column_tolerated(self):
        """Datasets built without an outlier_flag column still combine."""
        ds = _dataset("d", t2=[10.0, 20.0], flags=[0, 0])
        del ds.data["outlier_flag"]
        idx = scb.FilterDataManager._combine_indices_by_t2([ds])
        assert sorted(idx) == [10.0, 20.0]


class _CountingList(list):
    """A list that counts how often it is iterated."""

    def __init__(self, items):
        super().__init__(items)
        self.passes = 0

    def __iter__(self):
        self.passes += 1
        return super().__iter__()


# Combined blocks
class TestCombinedBlocks:
    def test_block_selects_the_rows_of_each_dataset(self):
        """One epoch shared by two datasets: each contributes its own rows,
        in dataset order, with the partials as rows of one 2-D array and the
        residuals as a column."""
        a = _dataset("a", t2=[10.0, 20.0], flags=[0, 0], residuals=[1.0, 2.0])
        b = _dataset("b", t2=[10.0, 30.0], flags=[0, 0], residuals=[3.0, 4.0])
        a.data["partials"] = [np.full(6, 1.0), np.full(6, 2.0)]
        b.data["partials"] = np.vstack([np.full(6, 3.0), np.full(6, 4.0)])

        block = scb.FilterDataManager([a, b]).get_combined_for_t2(10.0)[10.0]

        np.testing.assert_array_equal(block["residuals"], [[1.0], [3.0]])
        np.testing.assert_array_equal(block["partials"], [np.full(6, 1.0), np.full(6, 3.0)])
        np.testing.assert_array_equal(block["t3"], [11.0, 11.0])
        assert block["dataset_names"] == ["a", "b"]

    def test_partials_are_stacked_once_per_dataset(self):
        """Every epoch selects rows of one stacked array: the per-measurement
        partials are gathered once, not once per epoch."""
        t2 = [10.0 * k for k in range(1, 9)]
        ds = _dataset("d", t2=t2, flags=[0] * 8)
        ds.data["partials"] = _CountingList([np.full(6, float(k)) for k in range(8)])
        manager = scb.FilterDataManager([ds])

        rows = [manager.get_combined_for_t2(t)[t]["partials"] for t in t2]

        np.testing.assert_array_equal(np.vstack(rows), np.repeat(np.arange(8.0), 6).reshape(8, 6))
        assert ds.data["partials"].passes == 1

    def test_a_replaced_field_is_read_again(self):
        """A field the dataset replaces after a block was built (new sigmas,
        edited flags) is the one the next block reads."""
        ds = _dataset("d", t2=[10.0, 20.0], flags=[0, 0])
        manager = scb.FilterDataManager([ds])
        np.testing.assert_array_equal(manager.get_combined_for_t2(10.0)[10.0]["sigma"], [1.0])

        ds.data["sigma"] = np.array([5.0, 6.0])

        np.testing.assert_array_equal(manager.get_combined_for_t2(10.0)[10.0]["sigma"], [5.0])

# endregion Tests #
# --------------#
