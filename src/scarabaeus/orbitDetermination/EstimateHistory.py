# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np

from scarabaeus.units.ArrayWUnits import ArrayWUnits
from scarabaeus.timeAndFrame.ArrayWFrame import ArrayWFrame
from scarabaeus.timeAndFrame.EpochArray import EpochArray
from scarabaeus.environment.ParameterHistory import ParameterHistory


class EstimateHistory:
    """
    What a filter estimated after each update, and how well it knew it.

    One row per row of the filter's deviation history (its timeline:
    measurement epochs, plus event nodes for a sequence). Row ``k`` holds the
    estimate of every state component, the reference nominal plus the
    deviation, and its one-sigma uncertainty from the covariance of that row.
    Components are keyed by ``(name, owner)``, as in
    :class:`~scarabaeus.ParameterHistory`.

    This is not a trajectory. A static parameter's estimate changes from row
    to row as measurements come in, and a Gauss–Markov estimate at row ``k``
    is of the value at ``t_k``. What a row means depends on the filter:

    * sequential filters (LKF, SRIF): the estimate after processing the
      measurements at ``t_k`` (or, smoothed, given all of them);
    * batch filters (LSB, SRIFB): the one estimate, mapped to ``t_k``, so
      every row agrees on the static parameters.

    For the post-fit trajectory use
    :meth:`~scarabaeus.SolutionOD.trajectory`.

    In a sequence a component exists only on the legs that carry it (a
    maneuver from its burn on); rows of other legs hold NaN for it.

    Parameters
    ----------
    epochs : :class:`~scarabaeus.EpochArray`
        Epoch of each row, TDB.
    entries : iterable of tuple
        ``(name, owner, estimation, value, sigma)`` per component, in state
        order: ``estimation`` is ``"estimated"`` or ``"considered"``,
        ``value`` an :class:`~scarabaeus.ArrayWUnits` or
        :class:`~scarabaeus.ArrayWFrame` of shape ``(N, size)``, and
        ``sigma`` an :class:`~scarabaeus.ArrayWUnits` of the same shape and
        units, or ``None`` without a covariance history. A sixth element,
        optional, gives the component's dynamics, ``"static"`` or
        ``"dynamic"`` (:meth:`dynamics`).
    legs : array_like of int, optional
        The leg of each row, for a sequence. Defaults to ``None``.
    smoothed : bool, optional
        Whether the rows are smoothed estimates. Defaults to ``False``.
    covariance : numpy.ndarray, optional
        ``(N, n, n)`` covariance of each row over every component, in the
        order and units of ``entries`` (``n`` the sum of their sizes); NaN
        where a row does not carry a component. Defaults to ``None``.

    Raises
    ------
    ValueError
        If a component appears twice, a ``value`` does not have one row per
        epoch, a ``sigma`` does not match its ``value``, or ``covariance``
        is not ``(N, n, n)``.

    See Also
    --------
    scarabaeus.SolutionOD.estimate_history : Builds one from a solution.
    scarabaeus.ParameterHistory : Parameter values along a trajectory.

    Examples
    --------
    >>> hist = solution.estimate_history()
    >>> hist["eta_srp"]                      # (N, 1) estimates
    >>> hist.sigma("eta_srp")                # (N, 1) one-sigma
    >>> hist["range_bias", "DSS-14"]
    >>> hist.parameters()                    # keys other than position and velocity
    >>> hist.covariance("position", "velocity")  # (N, 3, 3) cross-covariance
    """

    AmbiguousParameterError = ParameterHistory.AmbiguousParameterError

    _KINEMATICS = ("position", "velocity")

    # --------------------#
    # region Constructor #
    # --------------------#

    def __init__(self, epochs: EpochArray, entries, legs=None, smoothed: bool = False,
                 covariance: np.ndarray = None):
        self._epochs = epochs
        self._legs = None if legs is None else np.asarray(legs)
        self._smoothed = bool(smoothed)
        self._covariance = None if covariance is None else np.asarray(covariance, dtype=float)
        self._entries = []
        n = len(epochs)
        for name, owner, estimation, value, sigma, *dynamics in entries:
            if any(e[0] == name and ParameterHistory._same_owner(e[1], owner) for e in self._entries):
                raise ValueError(f"Component '{name}' of {ParameterHistory._owner_label(owner)} is already present.")
            if value.shape[0] != n:
                raise ValueError(
                    f"'{name}' of {ParameterHistory._owner_label(owner)} has {value.shape[0]} rows, "
                    f"but there are {n} epochs."
                )
            if sigma is not None and sigma.shape != value.shape:
                raise ValueError(f"'{name}': sigma shape {sigma.shape} != value shape {value.shape}.")
            self._entries.append((str(name), owner, estimation, value, sigma, dynamics[0] if dynamics else None))
        n_tab = sum(e[3].shape[1] for e in self._entries)
        if self._covariance is not None and self._covariance.shape != (n, n_tab, n_tab):
            raise ValueError(
                f"covariance shape {self._covariance.shape} != {(n, n_tab, n_tab)} "
                "(rows, and the components' total size twice)."
            )

    # endregion Constructor #
    # -----------------------#

    # --------------#
    # region Access #
    # --------------#

    @property
    def epochs(self) -> EpochArray:
        """Epoch of each row."""
        return self._epochs

    @property
    def legs(self) -> np.ndarray | None:
        """The leg of each row (a sequence), or ``None``."""
        return self._legs

    @property
    def smoothed(self) -> bool:
        """Whether the rows are smoothed estimates."""
        return self._smoothed

    def keys(self) -> list:
        """``(name, owner)`` of every component, in state order."""
        return [(e[0], e[1]) for e in self._entries]

    def names(self) -> list:
        """The name of every component, in state order."""
        return [e[0] for e in self._entries]

    def parameters(self) -> list:
        """The keys other than position and velocity."""
        return [(e[0], e[1]) for e in self._entries if e[0] not in self._KINEMATICS]

    def owner(self, key):
        """The owner object of a component (see :meth:`__getitem__` for ``key``)."""
        return self._entry(key)[1]

    def estimation(self, key) -> str:
        """``"estimated"`` or ``"considered"``."""
        return self._entry(key)[2]

    def dynamics(self, key) -> str | None:
        """
        ``"static"`` (one value, which the updates refine) or ``"dynamic"``
        (a value that evolves in time, a Gauss–Markov parameter, say), as the
        state defines the component; ``None`` when the history was built
        without it.
        """
        return self._entry(key)[5]

    def __getitem__(self, key) -> ArrayWUnits | ArrayWFrame:
        """
        The estimates of a component, ``(N, size)``.

        ``key`` is the name, or ``(name, owner)`` with the owner as the
        object, its name or its SPICE id. A bare name held by more than one
        owner raises :attr:`AmbiguousParameterError`; an unknown key raises
        ``KeyError``.
        """
        return self._entry(key)[3]

    def sigma(self, key) -> ArrayWUnits:
        """
        The one-sigma uncertainty of a component, ``(N, size)``, in its units.

        Raises
        ------
        ValueError
            If no covariance history was stored.
        """
        sigma = self._entry(key)[4]
        if sigma is None:
            raise ValueError(
                "No covariance history was stored (OutputSettings.save_covariance_history)."
            )
        return sigma

    def covariance(self, key, other=None) -> np.ndarray:
        """
        The covariance block of two components at every row.

        A plain array, since the units of the two components differ in
        general; each is in its component's units.

        Parameters
        ----------
        key : str or tuple
            The row component, as for :meth:`__getitem__`.
        other : str or tuple, optional
            The column component. Defaults to ``None``, which is ``key``.

        Returns
        -------
        numpy.ndarray
            ``(N, size, size_other)``; NaN on rows that do not carry both
            components.

        Raises
        ------
        ValueError
            If no covariance history was stored.
        """
        if self._covariance is None:
            raise ValueError(
                "No covariance history was stored (OutputSettings.save_covariance_history)."
            )
        rows = self._slice(key)
        cols = rows if other is None else self._slice(other)
        return self._covariance[:, rows, cols]

    def _slice(self, key) -> slice:
        """Columns of a component in the covariance."""
        target = self._entry(key)
        start = 0
        for e in self._entries:
            size = e[3].shape[1]
            if e is target:
                return slice(start, start + size)
            start += size
        raise KeyError(key)

    def __contains__(self, key) -> bool:
        try:
            self._entry(key)
        except KeyError:
            return False
        return True

    def __iter__(self):
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self._entries)

    def __repr__(self) -> str:
        kind = "smoothed" if self._smoothed else "filtered"
        rows = [
            f"  {name} ({ParameterHistory._owner_label(owner)}): {est}, shape {value.shape}"
            for name, owner, est, value, *_ in self._entries
        ]
        head = f"EstimateHistory ({kind}) over {len(self._epochs)} epochs, {len(self)} components"
        return "\n".join([head] + rows)

    def keys_labels(self) -> list:
        """``(name, owner label)`` of every component, in state order."""
        return [(name, ParameterHistory._owner_label(owner)) for name, owner in self.keys()]

    def _entry(self, key):
        """The stored entry of a component; see :meth:`__getitem__`."""
        if isinstance(key, tuple):
            if len(key) != 2:
                raise KeyError(f"Expected a name or (name, owner), got {key!r}.")
            name, owner = key
            matches = [e for e in self._entries if e[0] == name and ParameterHistory._owner_matches(e[1], owner)]
            if len(matches) > 1:
                # A SPICE id two owners share: a station with a body's id
                owners = ", ".join(ParameterHistory._owner_label(e[1]) for e in matches)
                raise self.AmbiguousParameterError(
                    f"{owner!r} names more than one owner of a component '{name}' ({owners}); "
                    "look it up with the owner object."
                )
        else:
            name = key
            matches = [e for e in self._entries if e[0] == name]
            if len(matches) > 1:
                owners = ", ".join(ParameterHistory._owner_label(e[1]) for e in matches)
                raise self.AmbiguousParameterError(
                    f"More than one owner has a component '{name}' ({owners}); "
                    f"look it up as ('{name}', owner)."
                )
        if not matches:
            raise KeyError(f"No component {key!r}. Present: {self.keys_labels()}")
        return matches[0]

    # endregion Access #
    # -----------------#

    # --------------------#
    # region Selection #
    # --------------------#

    def rows(self, epochs, tol: float = 1.0) -> np.ndarray:
        """
        Row indices of ``epochs``.

        Each epoch is matched to the nearest row within ``tol``. At an epoch
        held by two rows (a sequence node) the later row is taken.

        Parameters
        ----------
        epochs : :class:`~scarabaeus.EpochArray` or array_like of float
            The epochs, or TDB seconds past J2000.
        tol : float, optional
            Matching tolerance, seconds. Defaults to ``1.0``.

        Returns
        -------
        numpy.ndarray
            One row index per epoch.

        Raises
        ------
        ValueError
            If an epoch matches no row.
        """
        t_rows = np.asarray(self._epochs.to(sys="TDB").et, dtype=float).ravel()
        if isinstance(epochs, EpochArray):
            epochs = epochs.to(sys="TDB").et
        t_req = np.atleast_1d(np.asarray(epochs, dtype=float)).ravel()
        # The nearest row on either side, then the last row at that epoch
        after = np.clip(np.searchsorted(t_rows, t_req, side="left"), 0, len(t_rows) - 1)
        before = np.clip(after - 1, 0, len(t_rows) - 1)
        idx = np.where(np.abs(t_rows[before] - t_req) < np.abs(t_rows[after] - t_req), before, after)
        idx = np.searchsorted(t_rows, t_rows[idx], side="right") - 1
        bad = np.flatnonzero(np.abs(t_rows[idx] - t_req) > tol)
        if bad.size:
            raise ValueError(
                f"{bad.size} epoch(s) match no estimate (first at {t_req[bad[0]]:.3f} s TDB). "
                "The estimate history has rows only at the filter's update epochs."
            )
        return idx

    def select(self, rows) -> "EstimateHistory":
        """
        The history restricted to some rows.

        Parameters
        ----------
        rows : array_like of int or bool
            Row indices, for example from :meth:`rows`, or a boolean mask.

        Returns
        -------
        EstimateHistory
            The selected rows, with their legs and covariance.
        """
        rows = np.asarray(rows)
        epochs = EpochArray(np.asarray(self._epochs.et, dtype=float).ravel()[rows], sys="TDB")
        entries = []
        for name, owner, est, value, sigma, dynamics in self._entries:
            entries.append((
                name, owner, est, EstimateHistory._take(value, rows),
                None if sigma is None else EstimateHistory._take(sigma, rows), dynamics,
            ))
        legs = None if self._legs is None else self._legs[rows]
        cov = None if self._covariance is None else self._covariance[rows]
        return EstimateHistory(epochs, entries, legs=legs, smoothed=self._smoothed, covariance=cov)

    def epoch_record(self, epoch) -> dict:
        """
        The estimate and covariance of one update, laid out as a saved
        solution's epoch solution.

        The layout :meth:`SolutionOD.save <scarabaeus.SolutionOD.save>` writes
        (``metadata``: ``apriori`` and ``state_components``; ``final``:
        ``epoch_solution``), so what reads a saved solution reads an update
        too (:meth:`SolutionOD.solution_at_epoch
        <scarabaeus.SolutionOD.solution_at_epoch>`).

        Parameters
        ----------
        epoch : EpochArray or float
            An update epoch (TDB seconds past J2000), matched as :meth:`rows`
            matches it.

        Returns
        -------
        dict
            Position and velocity in km and km/s, the other components in
            their own units. Components the update does not carry (another
            leg's) are left out. There is no a priori at an update: its state
            and covariance are NaN.

        Raises
        ------
        ValueError
            If ``epoch`` matches no row.
        """
        from scarabaeus import SpiceManager

        ets = getattr(epoch, "et", epoch)
        # The row of that update
        row = int(np.ravel(self.rows(np.atleast_1d(np.asarray(ets, dtype=float))))[0])
        to_units = {"position": SpiceManager._spc_pos_units, "velocity": SpiceManager._spc_vel_units}
        # Each component carried at that row, laid out as a saved solution's state
        keys, components, x, factors, cursor = [], [], [], [], 0
        for key in self.keys():
            value = self[key]
            q = getattr(value, "quantity", value)
            units = getattr(q, "units", None)
            values = np.asarray(q.values, dtype=float)
            values = (values.reshape(values.shape[0], -1) if values.ndim else values.reshape(1, 1))[row]
            if not np.all(np.isfinite(values)):
                continue  # not carried at this update
            # Position and velocity in km and km/s; the factor also scales their covariance
            factor, shown_units = 1.0, units
            if key[0] in to_units and units is not None:
                factor = float(np.ravel(ArrayWUnits(1.0, units).convert_to(to_units[key[0]]).values)[0])
                shown_units = to_units[key[0]]
            dim = values.size
            components.append({"name": key[0], "owner": ParameterHistory._owner_label(key[1]),
                               "spice_id": getattr(key[1], "spice_id", None),
                               "estimation": self.estimation(key), "dim": dim,
                               "units": {"name": str(shown_units)} if shown_units is not None else None,
                               "index_start": cursor, "index_end": cursor + dim})
            keys.append(key)
            x.append(values * factor)
            factors += [factor] * dim
            cursor += dim
        # Covariance over those components, scaled by the same unit factors
        f = np.asarray(factors)
        P = np.block([[np.asarray(self.covariance(a, b), dtype=float)[row] for b in keys] for a in keys]) * np.outer(f, f)
        # No a priori at an update: NaN
        n = cursor
        return {"metadata": {"apriori": {"state": np.full(n, np.nan), "covariance": np.full((n, n), np.nan)},
                             "state_components": components},
                "final": {"epoch_solution": {"state": np.concatenate(x), "covariance": P,
                                             "epoch": float(np.ravel(self.epochs.et)[row])}}}

    # endregion Selection #
    # ---------------------#

    # region Helpers
    @staticmethod
    def _take(value, rows):
        """Rows of an ArrayWUnits or ArrayWFrame, same type."""
        if isinstance(value, ArrayWFrame):
            return ArrayWFrame(ArrayWUnits(value.quantity.values[rows], value.quantity.units), value.frame)
        return ArrayWUnits(np.asarray(value.values)[rows], value.units)
    # endregion Helpers

