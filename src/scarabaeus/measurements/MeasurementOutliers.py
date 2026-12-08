# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numbers

import scarabaeus.utils.NumpyWrapper as np


class MeasurementOutliers:
    r"""One population of outliers to inject into a measurement file.

    A population is a kind of corruption, the share of the usable rows of a
    file it touches, and the size of its offsets in multiples of the
    measurement sigma :math:`\sigma`. Populations are handed to
    :meth:`~scarabaeus.Measurement.add_outliers`, which works for every
    measurement model, and several of them can go into one call to mix kinds:

    .. code-block:: python

        model.add_outliers(
            "data/measurements/radiometric/dss14_range.json",
            [
                MeasurementOutliers("spike", fraction=0.02, n_sigma=(5, 10)),
                MeasurementOutliers("step", fraction=0.05, n_sigma=4, length=10),
            ],
            units=km,
            seed=1,
        )

    Parameters
    ----------
    kind : str
        One of :attr:`KINDS`; see the Notes.
    fraction : float
        Share of the usable rows to corrupt, in :math:`(0, 1]`. The rows
        hit number about ``fraction`` times the usable rows, in events of
        ``length`` rows each, and at least one event is always placed.
    n_sigma : float or tuple of float
        Size of the offsets in multiples of :math:`\sigma`: a pair
        ``(lo, hi)`` draws each size uniformly in :math:`[lo, hi]`, a single
        number fixes it. Both must be positive, with ``lo <= hi``.
    length : int, optional
        Rows per event. Required, at least 2, for the run kinds
        (``"burst"``, ``"step"``, ``"ramp"``); ``None`` or 1 for the
        others. Defaults to ``None``.

    Attributes
    ----------
    kind : str
        The kind of corruption.
    fraction : float
        Share of the usable rows to corrupt.
    n_sigma : tuple of float
        The ``(lo, hi)`` size range in multiples of :math:`\sigma`.
    length : int
        Rows per event, 1 for ``"spike"`` and ``"gaussian"``.

    Raises
    ------
    MeasurementOutliers.InvalidOutliersError
        If any argument is out of range, or ``length`` does not suit the
        kind.

    Notes
    -----
    Every size :math:`k` is drawn in :math:`[lo, hi]`, every sign :math:`s`
    is :math:`\pm 1` with equal odds, and the offset added to a component is
    a multiple of that component's :math:`\sigma`:

    * ``"spike"``: isolated rows, offset :math:`s k \sigma`. The classic
      blunder.
    * ``"burst"``: ``length`` consecutive rows, each with its own sign and
      size. A short stretch of bad data, such as a lock loss.
    * ``"step"``: ``length`` consecutive rows sharing one offset
      :math:`s k \sigma`. A level shift, such as a calibration jump.
    * ``"ramp"``: ``length`` consecutive rows whose offset grows linearly to
      :math:`s k \sigma`, :math:`s k \sigma \, j / L` on the :math:`j`-th of
      :math:`L` rows. A drift that a per-point gate sees late.
    * ``"gaussian"``: isolated rows, offset :math:`k z \sigma` with
      :math:`z \sim \mathcal{N}(0, 1)`. The contaminated normal: the rows
      are noisier rather than displaced, and some land inside any gate, so
      it exercises the distribution-shape tests of the editors.

    "Consecutive" is in time order over the usable rows, the ones the
    editors see. A multi-component row (OpNav ``[c1, c2]``) is hit on one of
    its components or on all of them, each with equal odds, and a run keeps
    the same components on all its rows.
    """

    # region   Errors  #
    # ------------------#
    class InvalidOutliersError(ValueError):
        """A population, or the data it is injected into, is not valid.

        Raised by the constructor, by :meth:`coerce` and by
        :meth:`~scarabaeus.Measurement.add_outliers` when the sigma does not
        match the components of the measurement.
        """

    class NotEnoughRowsError(ValueError):
        """The file has too few usable rows left to place a population.

        Raised by :meth:`inject` when the events of a population do not fit
        on the rows the earlier populations left free: a smaller
        ``fraction``, a shorter ``length`` or fewer populations fixes it.
        """

    class AliasedOffsetError(ValueError):
        """An offset reaches half the ambiguity of a phase measurement.

        Raised by :meth:`~scarabaeus.Measurement.add_outliers` on a
        :class:`~scarabaeus.SequentialRangingReal` file: the residual of a
        sequential range is wrapped into
        :math:`[-M/2, M/2)`, so an offset of :math:`M/2` or more would come
        back as a different, smaller one.
        """

    # endregion Errors #

    # region  Constants  #
    # --------------------#
    #: Kinds of outliers a population can hold.
    KINDS = ("spike", "burst", "step", "ramp", "gaussian")
    #: Kinds whose events are runs of ``length`` consecutive rows.
    RUN_KINDS = ("burst", "step", "ramp")
    # endregion Constants #

    # region Constructor #
    # --------------------#
    def __init__(self, kind: str, fraction: float, n_sigma, length: int = None):
        if kind not in MeasurementOutliers.KINDS:
            raise MeasurementOutliers.InvalidOutliersError(
                f"Unknown outlier kind {kind!r}; use one of "
                f"{list(MeasurementOutliers.KINDS)}."
            )
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, numbers.Real)
            or not 0.0 < float(fraction) <= 1.0
        ):
            raise MeasurementOutliers.InvalidOutliersError(
                f"{kind!r} outliers: fraction must be a number in (0, 1], "
                f"got {fraction!r}."
            )

        bounds = np.ravel(np.asarray(n_sigma, dtype=float))
        if bounds.size == 1:
            bounds = np.array([bounds[0], bounds[0]])
        if (
            bounds.size != 2
            or not np.all(np.isfinite(bounds))
            or not 0.0 < bounds[0] <= bounds[1]
        ):
            raise MeasurementOutliers.InvalidOutliersError(
                f"{kind!r} outliers: n_sigma must be a positive number or a "
                f"pair (lo, hi) with 0 < lo <= hi, got {n_sigma!r}."
            )

        if kind in MeasurementOutliers.RUN_KINDS:
            if (
                isinstance(length, bool)
                or not isinstance(length, numbers.Integral)
                or length < 2
            ):
                raise MeasurementOutliers.InvalidOutliersError(
                    f"{kind!r} outliers are runs of consecutive rows: give their "
                    f"length as an integer of at least 2 (e.g. length=5), got "
                    f"{length!r}."
                )
        elif length not in (None, 1):
            raise MeasurementOutliers.InvalidOutliersError(
                f"{kind!r} outliers hit isolated rows, so length must be None "
                f"or 1, got {length!r}. Use 'burst', 'step' or 'ramp' for runs."
            )

        self.kind = kind
        self.fraction = float(fraction)
        self.n_sigma = (float(bounds[0]), float(bounds[1]))
        self.length = 1 if length is None else int(length)

    # endregion Constructor #

    # region Methods #
    # ----------------#
    def __repr__(self) -> str:
        length = f", length={self.length}" if self.kind in self.RUN_KINDS else ""
        return (
            f"MeasurementOutliers({self.kind!r}, fraction={self.fraction:g}, "
            f"n_sigma=({self.n_sigma[0]:g}, {self.n_sigma[1]:g}){length})"
        )

    def to_dict(self) -> dict:
        """The population as a dict that :meth:`coerce` turns back into it.

        Returns
        -------
        dict
            ``kind``, ``fraction``, ``n_sigma`` as ``[lo, hi]`` and
            ``length``.
        """
        return {
            "kind": self.kind,
            "fraction": self.fraction,
            "n_sigma": list(self.n_sigma),
            "length": self.length,
        }

    @staticmethod
    def coerce(outliers) -> list:
        """A list of populations from what a caller may pass for one or more.

        Parameters
        ----------
        outliers : MeasurementOutliers, dict or iterable of them
            A population, the keyword dict of one (as :meth:`to_dict`
            writes it), or several of either.

        Returns
        -------
        list of MeasurementOutliers

        Raises
        ------
        MeasurementOutliers.InvalidOutliersError
            If nothing is given, or an entry is neither a population nor a
            dict.
        """
        if isinstance(outliers, (MeasurementOutliers, dict)):
            outliers = [outliers]
        populations = []
        for entry in outliers:
            if isinstance(entry, MeasurementOutliers):
                populations.append(entry)
            elif isinstance(entry, dict):
                populations.append(MeasurementOutliers(**entry))
            else:
                raise MeasurementOutliers.InvalidOutliersError(
                    "Outliers are given as MeasurementOutliers or their keyword "
                    f"dicts, got {type(entry).__name__}."
                )
        if not populations:
            raise MeasurementOutliers.InvalidOutliersError(
                "No outlier population given."
            )
        return populations

    def n_events(self, n_usable: int) -> int:
        """Number of events this population places among ``n_usable`` rows.

        Parameters
        ----------
        n_usable : int
            Usable rows of the file.

        Returns
        -------
        int
            ``fraction * n_usable / length`` rounded, and at least 1.
        """
        return max(1, int(round(self.fraction * n_usable / self.length)))

    @staticmethod
    def inject(populations, sigma, usable, order, rng) -> tuple:
        """Draw the offsets of several populations over one file.

        The populations are placed in turn on rows no earlier one took, so
        every corrupted row belongs to exactly one population.

        Parameters
        ----------
        populations : list of MeasurementOutliers
            The populations, placed in this order.
        sigma : numpy.ndarray
            Measurement sigma of each component, shape ``(n_comp,)``, in the
            units of the values to be offset.
        usable : numpy.ndarray
            Boolean mask over the rows of the file, True where a row may be
            corrupted, shape ``(n_rows,)``.
        order : numpy.ndarray
            Row indices in time order, shape ``(n_rows,)``.
        rng : numpy.random.Generator
            Source of every random draw.

        Returns
        -------
        offsets : numpy.ndarray
            Offset to add to each value, zero on untouched rows, shape
            ``(n_rows, n_comp)``.
        records : list of dict
            One entry per corrupted row, in row order: ``row``,
            ``population`` (index into ``populations``), ``kind``, ``event``
            (a number shared by the rows of one event, counted across
            populations), ``components`` (indices hit), ``offset`` and
            ``n_sigma`` (its size in sigmas), both of shape ``(n_comp,)``.

        Raises
        ------
        MeasurementOutliers.NotEnoughRowsError
            If a population does not fit on the rows left free.
        """
        sigma = np.ravel(np.asarray(sigma, dtype=float))
        usable = np.asarray(usable, dtype=bool)
        order = np.asarray(order)
        n_comp = sigma.size

        rows_in_time = order[usable[order]]
        n_usable = rows_in_time.size
        free = np.ones(n_usable, dtype=bool)

        offsets = np.zeros((usable.size, n_comp))
        records = []
        event = 0
        for p_idx, population in enumerate(populations):
            needed = population.n_events(n_usable)
            left = int(free.sum())
            starts = MeasurementOutliers._place(free, population.length, needed, rng)
            if len(starts) < needed:
                what = (
                    f"{needed} runs of {population.length} consecutive usable rows"
                    if population.length > 1
                    else f"{needed} usable rows"
                )
                raise MeasurementOutliers.NotEnoughRowsError(
                    f"Outlier population {p_idx} ({population!r}) needs {what}, "
                    f"but only {len(starts)} fit on the {left} of {n_usable} usable "
                    "rows the earlier populations left free. "
                    "Lower its fraction or length."
                )
            for start in starts:
                rows = rows_in_time[start:start + population.length]
                components = population._draw_components(n_comp, rng)
                multiples = population._draw_multiples(components, n_comp, rng)
                offsets[rows] = multiples * sigma
                for j, row in enumerate(rows):
                    records.append({
                        "row": int(row),
                        "population": p_idx,
                        "kind": population.kind,
                        "event": event,
                        "components": components.tolist(),
                        "offset": offsets[row].copy(),
                        "n_sigma": np.abs(multiples[j]),
                    })
                event += 1

        records.sort(key=lambda record: record["row"])
        return offsets, records

    @staticmethod
    def _place(free, length: int, n_events: int, rng):
        """Pick the first position of up to ``n_events`` disjoint runs.

        Parameters
        ----------
        free : numpy.ndarray
            Boolean mask over the time-ordered usable rows, True where a row
            is still free. The rows taken are set to False in place.
        length : int
            Rows per run.
        n_events : int
            Runs wanted.
        rng : numpy.random.Generator
            Source of the draws.

        Returns
        -------
        numpy.ndarray
            Positions in ``free`` where the runs start, ascending; fewer than
            ``n_events`` when no more runs fit.
        """
        if free.size < length:
            return np.zeros(0, dtype=int)
        # fits[i]: rows i .. i + length - 1 are all free
        fits = np.convolve(free.astype(int), np.ones(length, dtype=int), mode="valid") == length

        if length == 1:
            candidates = np.flatnonzero(fits)
            starts = np.sort(
                rng.choice(candidates, size=min(n_events, candidates.size), replace=False)
            )
            free[starts] = False
            return starts

        starts = []
        for _ in range(n_events):
            candidates = np.flatnonzero(fits)
            if candidates.size == 0:
                break
            start = int(candidates[rng.integers(candidates.size)])
            starts.append(start)
            free[start:start + length] = False
            # Runs overlapping the one just taken no longer fit
            fits[max(0, start - length + 1):start + length] = False
        return np.sort(np.array(starts, dtype=int))

    @staticmethod
    def _draw_components(n_comp: int, rng):
        """The components one event hits.

        Parameters
        ----------
        n_comp : int
            Components of a row.
        rng : numpy.random.Generator
            Source of the draw.

        Returns
        -------
        numpy.ndarray
            ``[0]`` for a single-component row; otherwise one component or
            all of them, each of the ``n_comp + 1`` choices with equal odds.
        """
        if n_comp == 1:
            return np.array([0])
        choice = int(rng.integers(n_comp + 1))
        return np.arange(n_comp) if choice == n_comp else np.array([choice])

    def _draw_multiples(self, components, n_comp: int, rng):
        """Signed offsets of one event in multiples of sigma.

        Parameters
        ----------
        components : numpy.ndarray
            Components the event hits.
        n_comp : int
            Components of a row.
        rng : numpy.random.Generator
            Source of the draws.

        Returns
        -------
        numpy.ndarray
            Shape ``(length, n_comp)``, zero on the components not hit; see
            the class Notes for each kind.
        """
        lo, hi = self.n_sigma
        shape = (self.length, components.size)
        if self.kind in ("spike", "burst"):
            hit = rng.choice([-1.0, 1.0], size=shape) * rng.uniform(lo, hi, size=shape)
        elif self.kind == "step":
            level = rng.choice([-1.0, 1.0], size=shape[1]) * rng.uniform(lo, hi, size=shape[1])
            hit = np.tile(level, (self.length, 1))
        elif self.kind == "ramp":
            level = rng.choice([-1.0, 1.0], size=shape[1]) * rng.uniform(lo, hi, size=shape[1])
            hit = np.outer(np.arange(1, self.length + 1) / self.length, level)
        else:  # gaussian
            hit = rng.uniform(lo, hi, size=shape) * rng.standard_normal(shape)

        multiples = np.zeros((self.length, n_comp))
        multiples[:, components] = hit
        return multiples

    # endregion Methods #
