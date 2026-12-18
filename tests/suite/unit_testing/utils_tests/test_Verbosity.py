# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ======================================#
#  Unit Tests for the Verbosity class  #
# ======================================#
import numpy as np
import pytest

import scarabaeus as scb
from scarabaeus.measurements.Measurement import Measurement

V = scb.Verbosity

pytestmark = pytest.mark.skip(reason = 'NEEDS UPDATES')

@pytest.fixture(autouse=True)
def default_level():
    """Every test starts from, and leaves, the default of 1."""
    V.set(V.SUMMARY)
    yield
    V.set(V.SUMMARY)


class TestLevels:
    def test_default_is_summary(self):
        assert V.get() == V.SUMMARY == 1
        assert V.resolve() == 1

    @pytest.mark.parametrize(
        "given, level",
        [(None, 1), (False, 0), (True, 2), (0, 0), (1, 1), (2, 2), (np.int64(2), 2)],
    )
    def test_resolve(self, given, level):
        """None follows the default, a bool is 0 or 2, an integer is itself."""
        assert V.resolve(given) == level

    @pytest.mark.parametrize("bad", [3, -1, 1.0, "full"])
    def test_resolve_refuses_other_values(self, bad):
        with pytest.raises(V.InvalidVerbosityError):
            V.resolve(bad)

    def test_set_moves_the_default(self):
        V.set(0)
        assert V.get() == 0
        assert V.resolve() == 0
        # a call's own level is not capped by the default
        assert V.resolve(2) == 2

    def test_set_refuses_none(self):
        with pytest.raises(V.InvalidVerbosityError):
            V.set(None)

    def test_package_functions(self):
        """scb.set_verbosity and scb.get_verbosity are the class's."""
        scb.set_verbosity(True)
        assert scb.get_verbosity() == V.FULL

    def test_normalize_keeps_none(self):
        assert V.normalize(None) is None
        assert V.normalize(True) == 2

    def test_inner(self):
        """A call's stages print in full at 2 and nothing below."""
        assert [V.inner(level) for level in (0, 1, 2)] == [0, 0, 2]


class TestScope:
    def test_scope_caps_and_restores(self):
        with V.scope(0):
            assert V.resolve() == 0
            assert V.resolve(2) == 0
        assert V.resolve() == 1
        assert V.resolve(2) == 2

    def test_none_takes_the_scope_level(self):
        """Inside a scope, a call without a level runs at the scope's, above the default too."""
        with V.scope(2):
            assert V.resolve() == 2
            assert V.resolve(1) == 1

    def test_nested_scopes_keep_the_lower(self):
        with V.scope(0):
            with V.scope(2):
                assert V.resolve() == 0
        with V.scope(2):
            with V.scope(1):
                assert V.resolve() == 1
            assert V.resolve() == 2

    def test_scope_restores_on_error(self):
        with pytest.raises(RuntimeError):
            with V.scope(0):
                raise RuntimeError
        assert V.resolve() == 1


class TestFormat:
    def test_banner_outside_a_scope(self, capsys):
        V.banner("Propagator: propagating sc with DOP853")
        out = capsys.readouterr().out.splitlines()
        assert out == ["", "=" * V.WIDTH, "Propagator: propagating sc with DOP853", "=" * V.WIDTH]

    def test_banner_inside_a_scope_is_a_heading(self, capsys):
        """A call run as a stage of another opens with a heading."""
        with V.scope(2):
            V.banner("Propagator: propagating sc with DOP853")
        out = capsys.readouterr().out.splitlines()
        assert out == ["", "--- Propagator: propagating sc with DOP853 ---"]

    @pytest.mark.parametrize("level, shown", [(1, False), (2, True)])
    def test_progress_bars_only_at_full(self, capsys, level, shown):
        """The measurement progress bars are the detail of full verbosity."""
        with V.scope(level):
            update, close = Measurement._progress_monitor(num_total=3, desc="Partials")
            for i in range(3):
                update(i)
            close()
        assert ("Partials" in capsys.readouterr().err) is shown

    def test_fields_align_the_values(self, capsys):
        """Detail lines of a report: indented, labels padded to the longest."""
        V.fields([("epochs", 450), ("covariance analysis", "no")])
        V.fields([])
        assert capsys.readouterr().out.splitlines() == [
            "  epochs:              450",
            "  covariance analysis: no",
        ]

    def test_reports_print_at_quiet(self, capsys):
        """A report is the output asked for: the library default does not mute it."""
        V.set(0)
        try:
            scb.Dimensions.disp_named_dims()
        finally:
            V.set(1)
        assert "Dimensions: " in capsys.readouterr().out
