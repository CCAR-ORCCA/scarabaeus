# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import types

import numpy as np
import pytest
import spiceypy as spice
import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, sec = scb.Units.get_units(["km", "sec"])

# --------------------#
# region    Fixtures  #
# --------------------#


def stub(global_names=("gm",), flag_sequence=False):
    """Minimal FilterOD-like stub for MultiFilterOD construction tests."""
    state_def = [
        ("position", 3, "estimated", "dynamic", None, None),
        ("velocity", 3, "estimated", "dynamic", None, None),
    ]
    for name in global_names:
        state_def.append((name, 1, "estimated", "static", None, None))

    traj = types.SimpleNamespace(state_definition=state_def)
    return types.SimpleNamespace(flag_sequence=flag_sequence, trajectory=traj)

# endregion Fixtures #


# ---------------#
# region  Tests  #
# ---------------#


class TestInitialization:

    def test_attributes_stored(self):
        """Valid input → filters, global_param_names, apriori_cov, subtract_arc_priors set."""
        s = stub(["gm"])
        multi = scb.MultiFilterOD(
            filters=[s, s],
            global_param_names=["gm"],
            global_apriori_cov=np.eye(1),
            subtract_arc_priors=False,
        )
        assert len(multi.filters) == 2
        assert multi.global_param_names == {"gm"}
        assert multi.global_apriori_cov is not None
        assert multi.subtract_arc_priors is False

    @pytest.mark.parametrize("apriori, subtract", [
        (None, True),
        (np.eye(1), True),
        (None, False),
    ])
    def test_defaults_and_overrides(self, apriori, subtract):
        """global_apriori_cov and subtract_arc_priors are stored as given."""
        s = stub(["gm"])
        multi = scb.MultiFilterOD(
            filters=[s], global_param_names=["gm"],
            global_apriori_cov=apriori, subtract_arc_priors=subtract,
        )
        assert multi.global_apriori_cov is apriori
        assert multi.subtract_arc_priors is subtract

    @pytest.mark.parametrize("bad_filters, match", [
        ([stub(["gm"], flag_sequence=True)], "flag_sequence=True"),
        ([stub(global_names=[])], "no estimated parameters matching"),
    ])
    def test_invalid_filter_raises(self, bad_filters, match):
        """Sequence filter or missing global param each raise ValueError."""
        with pytest.raises(ValueError, match=match):
            scb.MultiFilterOD(bad_filters, ["gm"])

    def test_second_filter_in_list_raises(self):
        """Error message identifies the offending arc index."""
        with pytest.raises(ValueError, match="Arc filter 1"):
            scb.MultiFilterOD([stub(["gm"]), stub([], False)], ["gm"])


class TestSafeInv:

    @pytest.mark.parametrize("A, expected", [
        (np.diag([2.0, 4.0, 8.0]), np.diag([0.5, 0.25, 0.125])),
        (np.eye(3),                 np.eye(3)),
        (np.array([[4.0]]),         np.array([[0.25]])),
    ])
    def test_invertible(self, A, expected):
        np.testing.assert_allclose(scb.MultiFilterOD._safe_inv(A), expected, atol=1e-12)

    def test_satisfies_A_inv_A_identity(self):
        A = np.array([[3.0, 1.0], [1.0, 5.0]])
        np.testing.assert_allclose(scb.MultiFilterOD._safe_inv(A) @ A, np.eye(2), atol=1e-12)

    def test_singular_returns_finite(self):
        A = np.outer([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        result = scb.MultiFilterOD._safe_inv(A)
        assert result.shape == (3, 3)
        assert np.all(np.isfinite(result))


class TestExtractDxPAtT0:
    """(dx_0, P_0) is the arc-correction row mapped back to the initial epoch."""

    T0 = 1000.0

    @staticmethod
    def shift(dt):
        """Constant-velocity STM over ``dt`` for a (position, velocity) state."""
        return np.array([[1.0, dt], [0.0, 1.0]])

    @classmethod
    def arc(cls, timeline, deviations, covariances, smoothed=False, stm=None,
            idx_est=None):
        """Filter and solution stubs; the STM defaults to ``shift(t - T0)``."""
        stm = stm or (lambda t: cls.shift(t - cls.T0))

        class StubTraj:
            def get_STM(self, epoch, idx=None):
                return stm(epoch)

        class StubEpoch:
            et = np.array([cls.T0])

        class StubState:
            epoch = StubEpoch()

        class StubPropagator:
            full_state_vector = StubState()

        class StubFilter:
            pass

        class StubSolution:
            deviation_est = deviation_smooth = None
            covariance_est = covariance_smooth = None

            def _timeline_epochs(self):
                return np.asarray(timeline, dtype=float)

            def covariance_at(self, k, smoothed=False):
                return (self.covariance_smooth if smoothed else self.covariance_est)[k]

        f = StubFilter()
        f.trajectory = StubTraj()
        f.propagator = StubPropagator()
        if idx_est is not None:
            f.idx_est = np.asarray(idx_est)
        sol = StubSolution()
        if smoothed:
            sol.deviation_smooth, sol.covariance_smooth = deviations, covariances
        else:
            sol.deviation_est, sol.covariance_est = deviations, covariances
        return f, sol

    def test_filtered_row_is_mapped_back_not_forward(self):
        """dx_N = Φ(t_N) dx_0 must return dx_0 (the old code applied Φ again)."""
        dx_true = np.array([1.0, 0.5])
        P_true = np.diag([4.0, 1.0])
        Phi_N = self.shift(30.0)
        f, sol = self.arc(
            [1000.0, 1010.0, 1030.0],
            [np.zeros(2), np.ones(2), Phi_N @ dx_true],
            [np.eye(2), np.eye(2), Phi_N @ P_true @ Phi_N.T],
        )

        dx_0, P_0 = scb.MultiFilterOD._extract_dx_P_at_t0(f, sol)

        np.testing.assert_allclose(dx_0, dx_true, atol=1e-12)
        np.testing.assert_allclose(P_0, P_true, atol=1e-12)

    def test_last_update_wins_at_the_final_epoch(self):
        """Simultaneous rows at t_N: the last stored one is used."""
        f, sol = self.arc(
            [1000.0, 1030.0, 1030.0, 1010.0],
            [np.zeros(2), np.array([9.0, 9.0]), np.array([3.0, 0.0]), np.ones(2)],
            [np.eye(2)] * 4,
        )

        dx_0, _ = scb.MultiFilterOD._extract_dx_P_at_t0(f, sol)

        np.testing.assert_allclose(dx_0, [3.0, 0.0], atol=1e-12)

    def test_smoothed_history_uses_its_first_epoch(self):
        """A smoothed arc is read at its first epoch and mapped from there."""
        dx_true = np.array([2.0, -1.0])
        Phi_1 = self.shift(5.0)
        f, sol = self.arc(
            [1005.0, 1020.0],
            [Phi_1 @ dx_true, np.array([7.0, 7.0])],
            [Phi_1 @ np.eye(2) @ Phi_1.T, np.eye(2)],
            smoothed=True,
        )

        dx_0, P_0 = scb.MultiFilterOD._extract_dx_P_at_t0(f, sol)

        np.testing.assert_allclose(dx_0, dx_true, atol=1e-12)
        np.testing.assert_allclose(P_0, np.eye(2), atol=1e-12)

    def test_stored_stm_need_not_start_at_t0(self):
        """M = Φ(t_0) Φ(t_r)^{-1}, not Φ(t_r)^{-1} alone."""
        f, sol = self.arc(
            [1000.0, 1030.0], [np.zeros(2), np.array([0.0, 1.0])],
            [np.eye(2)] * 2, stm=lambda t: self.shift(t - 900.0),
        )

        dx_0, _ = scb.MultiFilterOD._extract_dx_P_at_t0(f, sol)

        np.testing.assert_allclose(dx_0, [-30.0, 1.0], atol=1e-12)

    def test_considered_states_are_held_at_nominal(self):
        """Estimated block of M on the conditional covariance; consider dropped."""
        Phi = np.array([[1.0, 30.0, 5.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
        P_r = np.array([[4.0, 1.0, 0.5], [1.0, 2.0, 0.3], [0.5, 0.3, 9.0]])
        dx_r = np.array([1.0, 2.0, 0.0])
        f, sol = self.arc(
            [1000.0, 1030.0], [np.zeros(3), dx_r], [np.eye(3), P_r],
            stm=lambda t: Phi if t > 1000.0 else np.eye(3), idx_est=[0, 1],
        )

        dx_0, P_0 = scb.MultiFilterOD._extract_dx_P_at_t0(f, sol)

        M_ee = np.linalg.inv(Phi)[:2, :2]
        np.testing.assert_allclose(dx_0, M_ee @ dx_r[:2], atol=1e-12)
        np.testing.assert_allclose(P_0, M_ee @ P_r[:2, :2] @ M_ee.T, atol=1e-12)

    def test_batch_filter_epoch_covariance_with_stochastic_batches(self):
        """Rows holding only some states (stochastic batches): the batch
        filter's full covariance at its epoch, mapped with Φ(t_0)."""
        P_epoch = np.array([[4.0, 1.0], [1.0, 2.0]])
        f, sol = self.arc([1000.0, 1030.0], [np.zeros(2), np.ones(2)], [np.eye(1)] * 2,
                          stm=lambda t: self.shift(t - 900.0))
        sol.covariance_states = [np.array([0])] * 2
        sol.covariance_epoch = [P_epoch]

        _, P_0 = scb.MultiFilterOD._extract_dx_P_at_t0(f, sol)

        Phi_0 = self.shift(100.0)
        np.testing.assert_allclose(P_0, Phi_0 @ P_epoch @ Phi_0.T, atol=1e-12)

    def test_row_missing_batch_correlations_raises(self):
        """A sequential filter's row without the correlations of a batch it
        did not carry cannot give P_0."""
        f, sol = self.arc([1000.0, 1030.0], [np.zeros(2), np.ones(2)], [np.eye(2)] * 2)
        sol.covariance_states = [np.array([0])] * 2
        sol.covariance_epoch = None
        sol._uncarried_states = lambda *args, **kwargs: np.array([1])
        with pytest.raises(scb.MultiFilterOD.ArcSolutionError, match="stochastic batches"):
            scb.MultiFilterOD._extract_dx_P_at_t0(f, sol)

    @pytest.mark.parametrize("timeline, deviations", [
        ([1000.0], None),
        ([1000.0, 1010.0], [np.zeros(2)]),
    ])
    def test_missing_or_misaligned_history_raises(self, timeline, deviations):
        f, sol = self.arc(timeline, deviations, None if deviations is None
                          else [np.eye(2)] * len(deviations))
        with pytest.raises(scb.MultiFilterOD.ArcSolutionError, match="aligned"):
            scb.MultiFilterOD._extract_dx_P_at_t0(f, sol)


def value(x, units=None):
    """State-entry value stub: ``value.quantity.values`` (and ``.units``)."""
    return types.SimpleNamespace(quantity=types.SimpleNamespace(
        values=np.atleast_1d(np.asarray(x, dtype=float)), units=units))


def linear_arc(layout, ref, H, y, R, P_bar, x_bar):
    """
    Stub arc of the linear problem ``y = H x + e``, ``e ~ N(0, R)``, run about ``ref``.

    Returns the filter stub and, as its "solution", the posterior ``(dx_0, P_0)``
    an arc filter returns: data plus the prior ``(x_bar, P_bar)``.
    """
    state_def, cursor = [], 0
    for name, dim in layout:
        state_def.append((name, dim, "estimated", "static", None,
                          value(ref[cursor:cursor + dim])))
        cursor += dim
    W = np.linalg.inv(R)
    N_d = H.T @ W @ H
    b_d = H.T @ W @ (y - H @ ref)
    dx_bar = x_bar - ref
    P_0 = np.linalg.inv(N_d + np.linalg.inv(P_bar))
    dx_0 = P_0 @ (b_d + np.linalg.solve(P_bar, dx_bar))
    filt = types.SimpleNamespace(
        flag_sequence=False,
        n=ref.size,
        trajectory=types.SimpleNamespace(state_definition=state_def),
        propagator=types.SimpleNamespace(
            full_state_vector=types.SimpleNamespace(state=state_def)),
        apriori_covariance_est=P_bar,
        _apriori_deviation=lambda leg=0: dx_bar.reshape(-1, 1),
    )
    return filt, (dx_0, P_0)


def multi_of(filters, **kwargs):
    """MultiFilterOD whose arc rows are the stubs' posteriors."""
    multi = scb.MultiFilterOD(filters, ["gm"], **kwargs)
    multi._extract_dx_P_at_t0 = lambda filt, solution: solution
    return multi


class TestGetPartition:

    def test_global_entries_in_sorted_name_order(self):
        """The global vector holds the names sorted, whatever the arc's state order."""
        s = stub(["zeta", "alpha"])
        multi = scb.MultiFilterOD([s], ["zeta", "alpha"])
        local_est, global_est, local_full, global_full = multi._get_partition(s)
        assert local_est == list(range(6))
        assert global_est == [7, 6]
        assert global_full == [7, 6]


class TestContinuityInput:

    def test_one_pair_for_every_consecutive_pair(self):
        pair = (scb.ArrayWUnits(1.0, km), scb.ArrayWUnits(1e-3, km / sec))
        assert scb.MultiFilterOD._continuity_pairs(pair, 3) == [pair, pair]
        assert scb.MultiFilterOD._continuity_pairs(None, 3) == [None, None]

    def test_one_entry_per_pair(self):
        pair = (0.1, 1e-4)
        assert scb.MultiFilterOD._continuity_pairs([pair, None], 3) == [pair, None]

    def test_malformed_pair_raises(self):
        with pytest.raises(scb.MultiFilterOD.ContinuityError, match="pair"):
            scb.MultiFilterOD._continuity_pairs((0.1, 0.2, 0.3), 2)

    def test_epochs_one_per_pair(self):
        epochs = scb.MultiFilterOD._continuity_epoch_list([10.0, None], 3)
        assert epochs == [10.0, None]
        with pytest.raises(scb.MultiFilterOD.ContinuityError, match="one per"):
            scb.MultiFilterOD._continuity_epoch_list([10.0], 3)

    def test_tied_arc_needs_no_global_parameter(self):
        """A continuity constraint links an arc that estimates no global parameter."""
        multi = scb.MultiFilterOD([stub([]), stub([])], ["gm"],
                                  continuity_sigma=(0.1, 1e-4))
        assert multi.continuity_sigma == [(0.1, 1e-4)]


class TestArcNormalEquations:
    """The arc's normal equations are its data plus its prior on the local states."""

    layout = [("a", 2), ("gm", 1)]

    def arc(self, P_bar):
        rng = np.random.default_rng(1)
        H = rng.normal(size=(8, 3))
        y = rng.normal(size=8)
        ref = np.array([1.0, -2.0, 5.0])
        x_bar = np.array([1.5, -1.0, 4.0])
        return linear_arc(self.layout, ref, H, y, np.eye(8), P_bar, x_bar), H, y, ref, x_bar

    def test_prior_on_global_parameters_removed_from_both_sides(self):
        """N = H^T W H + local prior, b = H^T W (y - H ref) + local prior pull."""
        (filt, sol), H, y, ref, x_bar = self.arc(np.diag([4.0, 9.0, 25.0]))
        d = multi_of([filt])._arc_normal_equations(filt, sol)
        J_local = np.diag([1 / 4.0, 1 / 9.0, 0.0])
        np.testing.assert_allclose(d["N"], H.T @ H + J_local, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(d["b"], H.T @ (y - H @ ref) + J_local @ (x_bar - ref),
                                   rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(d["g_apriori"], [4.0], rtol=1e-12)

    def test_kept_prior_with_subtract_arc_priors_false(self):
        (filt, sol), *_ = self.arc(np.diag([4.0, 9.0, 25.0]))
        d = multi_of([filt], subtract_arc_priors=False)._arc_normal_equations(filt, sol)
        np.testing.assert_allclose(d["N"], np.linalg.inv(sol[1]), rtol=1e-10)


class TestSolveJoint:
    """
    The joint solution is the batch least-squares solution of every arc's data,
    each arc's prior on its local states, and one prior on the global ones.
    """

    @staticmethod
    def problem(correlated=False):
        """Two arcs (local states ``a1``, ``a2``, shared ``gm``), linear, with
        different references of ``gm``; arc 1 lists ``gm`` first."""
        rng = np.random.default_rng(7)
        truth = {"a1": np.array([1.0, 2.0]), "a2": np.array([-1.0, 0.5]), "gm": 3.0}
        P1 = np.diag([0.5, 0.8, 2.0])
        P2 = np.diag([2.0, 0.7, 0.6])
        if correlated:
            P1[0, 2] = P1[2, 0] = 0.4
        # Arc 1 state [gm, a1], arc 2 state [a2, gm]
        x1 = np.concatenate([[truth["gm"]], truth["a1"]])
        x2 = np.concatenate([truth["a2"], [truth["gm"]]])
        H1, H2 = rng.normal(size=(6, 3)), rng.normal(size=(5, 3))
        y1 = H1 @ x1 + 0.1 * rng.normal(size=6)
        y2 = H2 @ x2 + 0.1 * rng.normal(size=5)
        R1, R2 = 0.01 * np.eye(6), 0.01 * np.eye(5)
        xbar1 = np.array([2.5, 0.8, 2.4])
        xbar2 = np.array([-0.7, 0.2, 2.5])
        ref1 = np.array([2.9, 1.1, 1.8])
        ref2 = np.array([-0.9, 0.6, 3.2])
        f1, s1 = linear_arc([("gm", 1), ("a1", 2)], ref1, H1, y1, R1, P1, xbar1)
        f2, s2 = linear_arc([("a2", 2), ("gm", 1)], ref2, H2, y2, R2, P2, xbar2)
        return dict(f=(f1, f2), s=(s1, s2), H=(H1, H2), y=(y1, y2), R=(R1, R2),
                    P=(P1, P2), xbar=(xbar1, xbar2))

    @staticmethod
    def batch(p, P_g, g0, constraint=None):
        """Batch solution in z = [a1, a2, gm] (absolute)."""
        # Arc state = E z
        E1 = np.zeros((3, 5)); E1[0, 4] = 1; E1[1, 0] = 1; E1[2, 1] = 1
        E2 = np.zeros((3, 5)); E2[0, 2] = 1; E2[1, 3] = 1; E2[2, 4] = 1
        N = np.zeros((5, 5)); rhs = np.zeros(5)
        for E, H, y, R, P, xbar, g in zip((E1, E2), p["H"], p["y"], p["R"], p["P"],
                                          p["xbar"], (0, 2)):
            W = np.linalg.inv(R)
            # Prior on the local states given gm: full prior minus gm's marginal
            J = np.linalg.inv(P)
            J[g, g] -= 1.0 / P[g, g]
            N += E.T @ (H.T @ W @ H + J) @ E
            rhs += E.T @ (H.T @ W @ y + J @ xbar)
        N[4, 4] += 1.0 / P_g
        rhs[4] += g0 / P_g
        if constraint is not None:
            C1, C2, w = constraint
            K = C1 @ E1 - C2 @ E2
            N += K.T @ np.diag(w) @ K
        P = np.linalg.inv(N)
        return P @ rhs, P

    @pytest.mark.parametrize("correlated", [False, True])
    def test_equals_batch_solution(self, correlated):
        p = self.problem(correlated)
        multi = multi_of(list(p["f"]), global_apriori_cov=np.array([[1.5]]),
                         global_apriori_state=np.array([2.7]))
        arcs = [multi._arc_normal_equations(f, s) for f, s in zip(p["f"], p["s"])]
        joint = multi._solve_joint(arcs, [], multi._global_prior(arcs))

        z, P = self.batch(p, 1.5, 2.7)
        np.testing.assert_allclose(joint["x_G"], z[4:], rtol=1e-10)
        np.testing.assert_allclose(joint["P_G"], P[4:, 4:], rtol=1e-10)
        a1 = p["f"][0].trajectory.state_definition
        ref_a1 = np.concatenate([e[5].quantity.values for e in a1[1:]])
        ref_a2 = p["f"][1].trajectory.state_definition[0][5].quantity.values
        np.testing.assert_allclose(ref_a1 + joint["delta_a"][0], z[0:2], rtol=1e-10)
        np.testing.assert_allclose(ref_a2 + joint["delta_a"][1], z[2:4], rtol=1e-10)
        np.testing.assert_allclose(joint["P_a"][0], P[0:2, 0:2], rtol=1e-10)
        np.testing.assert_allclose(joint["P_a"][1], P[2:4, 2:4], rtol=1e-10)
        # Each arc's global correction is about its own reference
        np.testing.assert_allclose(joint["delta_G"][0], z[4:] - 2.9, rtol=1e-10)
        np.testing.assert_allclose(joint["delta_G"][1], z[4:] - 3.2, rtol=1e-10)

    def test_global_parameter_in_other_units_in_one_arc(self):
        """
        An arc holding the global parameter in other units (m for km, the
        stub's stand-in) gives the joint solution of the problem in arc 0's
        units: its normal equations and values are converted, and its
        correction goes back in its own units. The global prior may be given
        in any units too.
        """
        m = scb.Units.get_units("m")
        p = self.problem()
        # The same problem with each arc's gm in units: arc 0 in km, arc 1 in m
        def with_units(filt, units, factor):
            entries = []
            for name, dim, est, dyn, owner, val in filt.trajectory.state_definition:
                if name == "gm":
                    val = value(val.quantity.values * factor, units)
                entries.append((name, dim, est, dyn, owner, val))
            filt.trajectory.state_definition = entries
            filt.propagator.full_state_vector.state = entries
            return filt
        f1 = with_units(p["f"][0], km, 1.0)
        f2 = with_units(p["f"][1], m, 1e3)
        # Arc 1's posterior in its units: gm (index 2) scaled by 1e3
        S = np.diag([1.0, 1.0, 1e3])
        dx_0, P_0 = p["s"][1]
        s2 = (S @ dx_0, S @ P_0 @ S)
        P_bar = np.asarray(f2.apriori_covariance_est, dtype=float)
        f2.apriori_covariance_est = S @ P_bar @ S
        dx_bar = f2._apriori_deviation()
        f2._apriori_deviation = lambda leg=0: S @ dx_bar

        prior_cov = scb.CovarianceMatrix([scb.ArrayWUnits(np.sqrt(1.5) * 1e3, m)],
                                         scb.EpochArray(0.0, sys="TDB"), from_list=True)
        multi = multi_of([f1, f2], global_apriori_cov=prior_cov,
                         global_apriori_state=[scb.ArrayWUnits(2.7e3, m)])
        arcs = [multi._arc_normal_equations(f, sol) for f, sol in ((f1, p["s"][0]), (f2, s2))]
        joint = multi._solve_joint(arcs, [], multi._global_prior(arcs))

        z, P = self.batch(p, 1.5, 2.7)
        np.testing.assert_allclose(joint["x_G"], z[4:], rtol=1e-10)
        np.testing.assert_allclose(joint["P_G"], P[4:, 4:], rtol=1e-10)
        np.testing.assert_allclose(joint["delta_G"][1], z[4:] - 3.2, rtol=1e-10)
        assert multi._global_units() == [km]

        # Back to arc 1's metres for its reference
        calls = []
        filt = types.SimpleNamespace(_reinitialize=lambda **kwargs: calls.append(kwargs))
        multi._reinitialize_arc(filt, arcs[1], joint["delta_a"][1], joint["delta_G"][1])
        np.testing.assert_allclose(calls[0]["state_deviation"].ravel()[2],
                                   1e3 * (z[4] - 3.2), rtol=1e-10)

    def test_continuity_constraint_equals_batch_pseudo_observation(self):
        """A constraint C1 x1 = C2 x2 is a weighted pseudo-observation."""
        p = self.problem()
        multi = multi_of(list(p["f"]), global_apriori_cov=np.array([[1.5]]),
                         global_apriori_state=np.array([2.7]))
        arcs = [multi._arc_normal_equations(f, s) for f, s in zip(p["f"], p["s"])]
        # Arc 1 local a1[0] plus 0.5 gm must equal arc 2's a2[1]
        C1 = np.array([[0.5, 1.0, 0.0]])
        C2 = np.array([[0.0, 1.0, 0.0]])
        w = np.array([1e4])
        ref1 = np.array([2.9, 1.1, 1.8])
        ref2 = np.array([-0.9, 0.6, 3.2])
        constraint = {"arcs": (0, 1), "A_i": C1, "A_j": C2,
                      "z": -(C1 @ ref1 - C2 @ ref2), "w": w}
        joint = multi._solve_joint(arcs, [constraint], multi._global_prior(arcs))

        z, P = self.batch(p, 1.5, 2.7, constraint=(C1, C2, w))
        np.testing.assert_allclose(joint["x_G"], z[4:], rtol=1e-10)
        np.testing.assert_allclose(joint["P_G"], P[4:, 4:], rtol=1e-9)
        x1 = np.array([z[4], z[0], z[1]])
        x2 = np.array([z[2], z[3], z[4]])
        np.testing.assert_allclose(joint["mismatch"][0], C1 @ x1 - C2 @ x2,
                                   rtol=1e-8, atol=1e-12)

    def test_each_arc_shifted_about_its_reference(self):
        """No local states: the information-weighted mean of the arcs' estimates,
        each arc's correction counted once (about its reference, not its estimate)."""
        arcs = [
            {"N": np.array([[2.0]]), "b": np.array([1.0]), "local_idx": [],
             "global_idx": [0], "g_ref": np.array([5.0])},
            {"N": np.array([[3.0]]), "b": np.array([0.0]), "local_idx": [],
             "global_idx": [0], "g_ref": np.array([6.0])},
        ]
        joint = scb.MultiFilterOD._solve_joint(arcs)
        # Arc estimates 5.5 and 6.0, weights 2 and 3
        np.testing.assert_allclose(joint["x_G"], [(2 * 5.5 + 3 * 6.0) / 5], rtol=1e-12)
        np.testing.assert_allclose(joint["P_G"], [[0.2]], rtol=1e-12)


class TestGlobalPrior:

    def arcs(self, P_g=(4.0, 4.0), g_apriori=(1.0, 1.0)):
        return [{"global_idx": [0], "P_apriori_g": np.array([[P]]),
                 "g_apriori": np.array([g])} for P, g in zip(P_g, g_apriori)]

    def test_arcs_own_prior_counted_once(self):
        Lambda, g0 = scb.MultiFilterOD([stub()], ["gm"])._global_prior(self.arcs())
        np.testing.assert_allclose(Lambda, [[0.25]])
        np.testing.assert_allclose(g0, [1.0])

    @pytest.mark.parametrize("P_g, g_apriori, match", [
        ((4.0, 9.0), (1.0, 1.0), "covariances"),
        ((4.0, 4.0), (1.0, 2.0), "values"),
    ])
    def test_arcs_disagreeing_on_the_prior_raise(self, P_g, g_apriori, match):
        with pytest.raises(scb.MultiFilterOD.GlobalAprioriError, match=match):
            scb.MultiFilterOD([stub()], ["gm"])._global_prior(self.arcs(P_g, g_apriori))

    def test_given_mean_and_covariance(self):
        multi = scb.MultiFilterOD([stub()], ["gm"], global_apriori_cov=np.array([[2.0]]),
                                  global_apriori_state=np.array([3.0]))
        Lambda, g0 = multi._global_prior(self.arcs(g_apriori=(1.0, 2.0)))
        np.testing.assert_allclose(Lambda, [[0.5]])
        np.testing.assert_allclose(g0, [3.0])

    def test_wrong_shape_raises(self):
        multi = scb.MultiFilterOD([stub()], ["gm"], global_apriori_cov=np.eye(2))
        with pytest.raises(scb.MultiFilterOD.GlobalAprioriError, match="shape"):
            multi._global_prior(self.arcs())

    def test_each_arc_keeps_its_own_without_subtraction(self):
        multi = scb.MultiFilterOD([stub()], ["gm"], subtract_arc_priors=False)
        assert multi._global_prior(self.arcs()) is None


class TestContinuityState:
    """Position and velocity of an arc's body at the constraint epoch, and their partials."""

    @staticmethod
    def arc(t0=0.0, spice_id=-5, frame="J2000"):
        body = types.SimpleNamespace(spice_id=spice_id, name="SC")
        ets = t0 + np.array([0.0, 10.0, 20.0])

        def Phi(epoch, idx=None):
            P = np.eye(7)
            P[0:3, 3:6] = (epoch - t0) * np.eye(3)
            P[0:3, 6] = 0.01 * (epoch - t0)
            return P

        state_def = [
            ("position", 3, "estimated", "dynamic", body, value(np.zeros(3), km)),
            ("velocity", 3, "estimated", "dynamic", body, value(np.zeros(3), km / sec)),
            ("gm", 1, "estimated", "static", None, value(1.0)),
        ]
        traj = types.SimpleNamespace(
            epoch=types.SimpleNamespace(et=ets),
            position=scb.ArrayWUnits(np.arange(9.0).reshape(3, 3), km),
            velocity=scb.ArrayWUnits(np.ones((3, 3)), km / sec),
            body=body, state_definition=state_def, get_STM=Phi,
            ref_frame=frame, origin="SUN",
        )
        return types.SimpleNamespace(
            flag_sequence=False, trajectory=traj,
            propagator=types.SimpleNamespace(full_state_vector=types.SimpleNamespace(
                epoch=types.SimpleNamespace(et=np.array([t0])))),
        )

    def test_state_and_partials_at_a_propagation_epoch(self):
        multi = scb.MultiFilterOD([self.arc(), self.arc(10.0)], ["gm"],
                                  continuity_sigma=(0.1, 1e-3))
        X, A, frame, origin = multi._continuity_state(0, 10.0)
        np.testing.assert_allclose(X, [3.0, 4.0, 5.0, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(A[0:3, 3:6], 10.0 * np.eye(3))
        np.testing.assert_allclose(A[0:3, 6], [0.1] * 3)

    def test_epoch_outside_the_propagation_raises(self):
        multi = scb.MultiFilterOD([self.arc(), self.arc(10.0)], ["gm"],
                                  continuity_sigma=(0.1, 1e-3))
        with pytest.raises(scb.MultiFilterOD.ContinuityError, match="tspan"):
            multi._continuity_state(0, 15.0)

    def test_rows_default_to_the_later_arc_initial_epoch(self):
        multi = scb.MultiFilterOD(
            [self.arc(), self.arc(10.0)], ["gm"],
            continuity_sigma=(scb.ArrayWUnits(100.0, scb.Units.get_units("m")), 1e-3))
        (row,) = multi._continuity_rows()
        assert row["epoch"] == 10.0
        # Arc 1 at 10 s minus arc 2 at its start
        np.testing.assert_allclose(row["z"], -([3.0, 4.0, 5.0, 1.0, 1.0, 1.0]
                                               - np.array([0.0, 1.0, 2.0, 1.0, 1.0, 1.0])))
        np.testing.assert_allclose(row["A_j"][:, :6], np.eye(6))
        np.testing.assert_allclose(row["w"], [100.0] * 3 + [1e6] * 3)

    def test_arcs_in_different_frames_compared_in_the_earlier_one(self):
        """The later arc's state and partials go to the earlier arc's frame
        through the SPICE state transformation at the constraint epoch."""
        multi = scb.MultiFilterOD([self.arc(), self.arc(10.0, frame="ECLIPJ2000")], ["gm"],
                                  continuity_sigma=(0.1, 1e-3))
        row, = multi._continuity_rows()
        X_i, A_i, _, _ = multi._continuity_state(0, 10.0)
        X_j, A_j, _, _ = multi._continuity_state(1, 10.0)
        T = np.asarray(spice.sxform("ECLIPJ2000", "J2000", 10.0))
        np.testing.assert_allclose(row["z"], -(X_i - T @ X_j), rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(row["A_i"], A_i, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(row["A_j"], T @ A_j, rtol=0.0, atol=1e-12)


class TestReinitializeArc:

    def test_apriori_state_stays_where_it_was(self):
        """The correction is added to the applied total, so the a priori deviation
        (minus the applied total) moves with the reference."""
        calls = []
        filt = types.SimpleNamespace(
            _reinitialize=lambda **kwargs: calls.append(kwargs),
            _delta0_total=np.array([[1.0], [2.0], [0.0]]),
        )
        arc_d = {"n_full": 3, "local_full_idx": [0, 1], "global_full_idx": [2]}

        scb.MultiFilterOD._reinitialize_arc(filt, arc_d, np.array([0.5, -1.0]),
                                            np.array([3.0]))

        np.testing.assert_allclose(calls[0]["state_deviation"].ravel(), [0.5, -1.0, 3.0])
        np.testing.assert_allclose(filt._delta0_total.ravel(), [1.5, 1.0, 3.0])


class TestFitCallback:
    """
    fit(callback=...) runs once per outer iteration, after its convergence test
    and before the arcs are reinitialised, so that what it changes is picked up
    when the arcs rebuild their datasets.
    """

    @staticmethod
    def _multi(log):
        """Two arcs whose numerics are stubbed: the joint solution moves the
        arcs in the first outer iteration only."""
        def arc(i):
            f = stub(["gm"])
            f.n = 7
            f.solution = types.SimpleNamespace(arc=i)
            f.prefit_residuals = {}

            def fit(**kwargs):
                log.append(("fit", i, kwargs["max_iterations"]))
                return f.solution, 1, True

            f.fit = fit
            f._cost_function = lambda residuals=None: (1.0, 10)
            return f

        multi = scb.MultiFilterOD([arc(0), arc(1)], ["gm"])
        calls = {"n": 0}

        def solve(arcs, constraints, prior):
            calls["n"] += 1
            step = 1.0 if calls["n"] == 1 else 0.0
            return {"x_G": np.array([1.0]), "P_G": np.eye(1),
                    "delta_a": [np.full(6, step)] * 2, "delta_G": [np.zeros(1)] * 2,
                    "P_a": [np.eye(6)] * 2, "mismatch": []}

        multi._arc_normal_equations = lambda filt, sol: {"g_abs": np.array([1.0])}
        multi._check_global_layout = lambda arcs: None
        multi._global_prior = lambda arcs: None
        multi._continuity_rows = lambda: []
        multi._solve_joint = solve
        multi._reinitialize_arc = (
            lambda filt, d, da, dG, traj_name=None, rebuild=False:
            log.append(("reinit", filt.solution.arc, rebuild))
        )
        return multi

    def test_runs_between_the_test_and_the_reinitialisation(self):
        log = []
        multi = self._multi(log)

        def callback(m, outer, arc_solutions):
            assert m is multi
            assert [sol.arc for sol in arc_solutions] == [0, 1]
            log.append(("callback", outer))

        multi.fit(max_outer_iters=3, max_inner_iters=4, convergence_criterion="deviation",
                  verbose=False, callback=callback)

        assert log == [
            ("fit", 0, 4), ("fit", 1, 4), ("callback", 1),
            ("reinit", 0, True), ("reinit", 1, True),
            ("fit", 0, 1), ("fit", 1, 1), ("callback", 2),
        ]

    def test_converges_when_the_joint_correction_vanishes(self):
        log = []
        multi = self._multi(log)

        solutions = multi.fit(max_outer_iters=3, convergence_criterion="deviation",
                              verbose=False)

        assert ("reinit", 0, False) in log
        assert solutions[0].multi_arc_global["converged"]
        assert solutions[0].multi_arc_global["n_outer"] == 2

    @pytest.mark.parametrize("rebuild, rebuilt", [(False, False), (True, True)])
    def test_rebuild_reinitialises_a_zero_correction(self, rebuild, rebuilt):
        calls = []
        filt = types.SimpleNamespace(
            _reinitialize=lambda **kwargs: calls.append(kwargs))
        arc_d = {"n_full": 7, "local_full_idx": list(range(6)),
                 "global_full_idx": [6]}
        multi = scb.MultiFilterOD([stub(["gm"])], ["gm"])

        multi._reinitialize_arc(filt, arc_d, np.zeros(6), np.zeros(1),
                                traj_name="arc.bsp", rebuild=rebuild)

        assert bool(calls) is rebuilt

# endregion Tests #
