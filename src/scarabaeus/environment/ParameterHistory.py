# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np

from scarabaeus.units.ArrayWUnits import ArrayWUnits
from scarabaeus.timeAndFrame.ArrayWFrame import ArrayWFrame
from scarabaeus.timeAndFrame.EpochArray import EpochArray
from scarabaeus.utils.Serialization import SCBJSONEncoder


class ParameterHistory:
    """
    The parameters a trajectory carries over one arc (one leg).

    Each parameter is keyed by its name and its owner, the object the state
    component belongs to (a spacecraft for ``eta_srp``, a body for ``gm``, a
    ground station for ``range_bias``). :class:`StateDefinition` refuses a
    second component with the same name and owner, so the pair is unique.
    Owners are compared by SPICE id (by name when they have none), because a
    propagator works on copies of the objects it was given.

    How a parameter is stored follows from its dynamics:

    * **static**: one value for the arc, shape ``(size,)``. It is not
      repeated over the epochs, because it does not change over them.
    * **dynamic**: one value per epoch, shape ``(N, size)``, row ``k`` at
      ``epochs[k]``. A Gauss–Markov parameter is the usual case.

    A value is an :class:`~scarabaeus.ArrayWFrame` when its components are
    defined in a frame (a delta-v, say), and an
    :class:`~scarabaeus.ArrayWUnits` when they are not (a scalar such as
    ``eta_srp`` or ``gm``).

    This is a history of the *trajectory*: what the parameters were over the
    arc. It is not the history of a filter's estimates, in which a static
    parameter's estimate changes with every measurement.

    Parameters
    ----------
    epochs : :class:`~scarabaeus.EpochArray`
        The epochs of the arc. Rows of dynamic parameters are at these epochs.
    entries : iterable of tuple, optional
        ``(name, owner, dynamics, value)`` per parameter, with ``dynamics``
        ``"static"`` or ``"dynamic"`` and ``value`` an
        :class:`~scarabaeus.ArrayWUnits` or :class:`~scarabaeus.ArrayWFrame`
        (one with no frame is stored as its ArrayWUnits; a plain array is
        stored without units). Defaults to ``()``.

    Raises
    ------
    ValueError
        If a dynamics is neither ``"static"`` nor ``"dynamic"``, a
        ``(name, owner)`` pair repeats, or a dynamic value does not have one
        row per epoch.
    ParameterHistory.AmbiguousParameterError
        On lookup by name alone, when more than one owner has a parameter of
        that name. A :class:`KeyError`.

    See Also
    --------
    scarabaeus.Trajectory.parameter_history : The history a trajectory carries.

    Notes
    -----
    :meth:`write` stores one history per arc in a file (``format``
    ``"scarabaeus.ParameterHistory"``, ``version`` 2): per arc the
    ``body_ID``, ``origin_ID``, ``reference_frame`` and ``epochsTDB``, and per
    parameter its ``name``, ``owner`` and ``owner_id``, ``dynamics``,
    ``frame``, ``units`` and ``values``. :meth:`Trajectory.write_to_spk`
    writes it as the ``<stem>_parameters.json`` sidecar.

    Examples
    --------
    >>> hist = traj.parameter_history()
    >>> hist["eta_srp"]                     # the one parameter of that name
    >>> hist["range_bias", "DSS-14"]        # name and owner, when the name repeats
    >>> hist.is_static("eta_srp")
    True
    """

    class AmbiguousParameterError(KeyError):
        """A parameter name that more than one owner has, looked up by name alone."""

    _DYNAMICS = ("static", "dynamic")

    def __init__(self, epochs: EpochArray, entries=()):
        self._epochs = epochs
        self._entries = []
        for name, owner, dynamics, value in entries:
            self._add(name, owner, dynamics, value)

    # ----------------#
    # region Builders #
    # ----------------#

    @classmethod
    def from_state(
        cls, state: list, epochs: EpochArray, body_ID: int | None = None, host_ID: int | None = None
    ) -> "ParameterHistory":
        """
        The parameters held in a propagated state.

        Position and velocity components are left out.

        Parameters
        ----------
        state : list
            ``(name, size, estimation, dynamics, owner, value)`` tuples, as in
            :attr:`StateArray.state`, with a dynamic value holding one row per
            epoch.
        epochs : :class:`~scarabaeus.EpochArray`
            The epochs of those rows.
        body_ID : int, optional
            Keep only the parameters that body's trajectory carries: the
            selection of :meth:`StateDefinition.parameter_entries`. Defaults
            to ``None``, which keeps every parameter in the state.
        host_ID : int, optional
            The body whose trajectory carries the parameters of owners that
            are not propagated (:meth:`StateDefinition.parameter_entries`).
            Defaults to ``None``, the first propagated body.

        Returns
        -------
        ParameterHistory
            The parameters, in state order.
        """
        from scarabaeus.environment.StateDefinition import StateDefinition

        return cls(
            epochs,
            (
                (entry[0], entry[4], entry[3], entry[5])
                for entry in StateDefinition.parameter_entries(state, body_ID, host_ID)
            ),
        )

    def _add(self, name, owner, dynamics, value) -> None:
        """Validate one parameter, shape its value as static or dynamic, and append it."""
        name = str(name)
        # Reject an unknown dynamics and a repeated (name, owner) pair
        if dynamics not in self._DYNAMICS:
            raise ValueError(
                f"Parameter '{name}' has dynamics {dynamics!r}; expected 'static' or 'dynamic'."
            )
        if any(n == name and ParameterHistory._same_owner(o, owner) for n, o, _, _ in self._entries):
            raise ValueError(f"Parameter '{name}' of {ParameterHistory._owner_label(owner)} is already present.")

        # Split off the frame, if any, and work on the bare ArrayWUnits
        frame = None
        if isinstance(value, ArrayWFrame):
            frame = value.frame
            value = value.quantity
        if not isinstance(value, ArrayWUnits):
            value = ArrayWUnits(np.asarray(value, dtype=float), None)

        # Static: flatten to (size,). Dynamic: one row per epoch, (N, size)
        vals = np.asarray(value.values, dtype=float)
        if dynamics == "static":
            vals = vals.reshape(-1)
        else:
            n = len(self._epochs)
            if vals.ndim < 2:
                # One value per epoch; a lone epoch may hold a whole vector
                vals = vals.reshape(1, -1) if n == 1 else vals.reshape(-1, 1)
            if vals.shape[0] != n:
                raise ValueError(
                    f"Dynamic parameter '{name}' of {ParameterHistory._owner_label(owner)} has "
                    f"{vals.shape[0]} rows, but the arc has {n} epochs."
                )

        # Rewrap the shaped values with their units, and their frame if they had one
        value = ArrayWUnits(vals, value.units)
        if frame is not None:
            value = ArrayWFrame(value, frame)
        self._entries.append((name, owner, dynamics, value))

    # endregion Builders #
    # -------------------#

    # ----------------#
    # region Access   #
    # ----------------#

    @property
    def epochs(self) -> EpochArray:
        """The epochs of the arc; dynamic parameters have one row per epoch."""
        return self._epochs

    def keys(self) -> list:
        """``(name, owner)`` for every parameter, in state order."""
        return [(name, owner) for name, owner, _, _ in self._entries]

    def names(self) -> list:
        """Every parameter name, in state order (repeated when owners share one)."""
        return [name for name, _, _, _ in self._entries]

    def owner(self, key):
        """The owner of the parameter ``key``."""
        return self._entry(key)[1]

    def dynamics(self, key) -> str:
        """``"static"`` or ``"dynamic"`` for the parameter ``key``."""
        return self._entry(key)[2]

    def is_static(self, key) -> bool:
        """Whether the parameter ``key`` has one value for the arc."""
        return self.dynamics(key) == "static"

    def __getitem__(self, key):
        """
        The value of a parameter: ``(size,)`` if static, ``(N, size)`` if dynamic.

        ``key`` is the name, or ``(name, owner)`` with the owner given as the
        object, its name or its SPICE id. The name alone is enough unless more
        than one owner has a parameter of that name.
        """
        return self._entry(key)[3]

    def __contains__(self, key) -> bool:
        """Whether ``key`` (a name, or ``(name, owner)``) names one parameter."""
        try:
            self._entry(key)
        except KeyError:
            return False
        return True

    def __iter__(self):
        """Iterate over :meth:`keys`."""
        return iter(self.keys())

    def __len__(self) -> int:
        """The number of parameters."""
        return len(self._entries)

    def __repr__(self) -> str:
        rows = [
            f"  {name} ({ParameterHistory._owner_label(owner)}): {dynamics}, shape {value.shape}"
            for name, owner, dynamics, value in self._entries
        ]
        head = f"ParameterHistory over {len(self._epochs)} epochs, {len(self)} parameters"
        return "\n".join([head] + rows)

    def _entry(self, key) -> tuple:
        """The ``(name, owner, dynamics, value)`` entry for ``key``; see :meth:`__getitem__`."""
        # (name, owner): the owner may be given as the object, its name or its SPICE id
        if isinstance(key, tuple):
            if len(key) != 2:
                raise KeyError(f"Expected a name or (name, owner), got {key!r}.")
            name, owner = key
            matches = [
                e for e in self._entries if e[0] == name and ParameterHistory._owner_matches(e[1], owner)
            ]
            if len(matches) > 1:
                # A SPICE id two owners share: a station with a body's id
                owners = ", ".join(ParameterHistory._owner_label(e[1]) for e in matches)
                raise self.AmbiguousParameterError(
                    f"{owner!r} names more than one owner of a parameter '{name}' ({owners}); "
                    "look it up with the owner object."
                )
        else:
            # Name alone: it must belong to exactly one owner
            name = key
            matches = [e for e in self._entries if e[0] == name]
            if len(matches) > 1:
                owners = ", ".join(ParameterHistory._owner_label(e[1]) for e in matches)
                raise self.AmbiguousParameterError(
                    f"More than one owner has a parameter '{name}' ({owners}); "
                    f"look it up as ('{name}', owner)."
                )
        if not matches:
            raise KeyError(f"No parameter {key!r}. Present: {self.keys_labels()}")
        return matches[0]

    # endregion Access #
    # -----------------#

    # ---------------------#
    # region Interpolation #
    # ---------------------#

    def at(self, epochs, degree: int = 3) -> "ParameterHistory":
        """
        The parameters at other epochs within the arc.

        A static parameter is returned unchanged: it has one value for the arc.
        A dynamic parameter is interpolated between its samples with a
        Lagrange polynomial of ``degree`` through the ``degree + 1`` nearest
        samples (fewer when the arc has fewer), the way SPICE interpolates an
        SPK of type 9. A trajectory is interpolated by SPICE with Hermite
        polynomials (type 13), which need the derivative at each sample; a
        parameter's derivative is not stored, so the Lagrange form of the
        same degree stands in for it. The result is exact at the samples.

        An epoch that appears twice in :attr:`epochs` is a break, a
        discontinuity such as a piecewise Gauss–Markov batch boundary: no
        polynomial spans it, and the epoch itself takes the later value.

        Parameters
        ----------
        epochs : EpochArray or float or array of float
            TDB epochs (seconds past J2000) within the arc.
        degree : int, optional
            Polynomial degree. Defaults to ``3``, the degree of the trajectory's
            own interpolation (:attr:`Trajectory.poly_deg`).

        Returns
        -------
        ParameterHistory
            The same parameters over ``epochs``: static ones unchanged,
            dynamic ones with one row per new epoch.

        Raises
        ------
        ValueError
            If the history has a dynamic parameter and an epoch is outside the
            arc: the history is not extrapolated.
        """
        # Work in TDB seconds; the result starts with the new epochs and no parameters
        t_new = ParameterHistory._ets(epochs)
        t_src = ParameterHistory._ets(self._epochs)
        out = ParameterHistory(EpochArray(t_new, sys="TDB"))
        # Refuse to extrapolate, but only when there is something to interpolate
        if any(e[2] == "dynamic" for e in self._entries) and t_new.size:
            span = (t_src.min(), t_src.max())
            tol = 1e-6  # seconds, as Trajectory's in-memory sample matching
            outside = (t_new < span[0] - tol) | (t_new > span[1] + tol)
            if outside.any():
                raise ValueError(
                    f"Epoch {t_new[outside][0]!r} is outside the arc "
                    f"[{span[0]!r}, {span[1]!r}]; parameter histories are not extrapolated."
                )
        # Static values carry over as they are; dynamic ones are interpolated on the
        # bare values, then given back their units and frame
        for name, owner, dynamics, value in self._entries:
            if dynamics == "dynamic":
                q = value.quantity if isinstance(value, ArrayWFrame) else value
                vals = ParameterHistory._lagrange(t_src, np.asarray(q.values, dtype=float), t_new, degree)
                new = ArrayWUnits(vals, q.units)
                if isinstance(value, ArrayWFrame):
                    new = ArrayWFrame(new, value.frame)
                value = new
            out._entries.append((name, owner, dynamics, value))
        return out

    def stacked(self) -> np.ndarray:
        """
        Every parameter's values side by side, shape ``(N, P)``, in state order.

        Plain numbers, no units: for arithmetic against a state vector or
        covariance laid out in the same order. A static parameter is
        repeated on every row.
        """
        n = len(self._epochs)
        cols = []
        # One block of columns per parameter; a static value is tiled down all N rows
        for _, _, dynamics, value in self._entries:
            q = value.quantity if isinstance(value, ArrayWFrame) else value
            vals = np.asarray(q.values, dtype=float)
            cols.append(np.tile(vals.reshape(1, -1), (n, 1)) if dynamics == "static" else vals.reshape(n, -1))
        # np.hstack fails on an empty list, so an empty history gives (N, 0)
        return np.hstack(cols) if cols else np.zeros((n, 0))

    # endregion Interpolation #
    # ------------------------#

    # ---------------------#
    # region Serialization #
    # ---------------------#

    FORMAT = "scarabaeus.ParameterHistory"
    VERSION = 2

    def to_dict(self) -> dict:
        """
        A JSON-ready description: ``epochsTDB`` and ``parameters``, one dict
        per parameter with its name, owner (name and SPICE id), dynamics,
        frame, units and values. One arc of the :meth:`write` file.
        """
        entries = []
        # Split each value into frame, units and plain numbers, all JSON-serializable
        for name, owner, dynamics, value in self._entries:
            frame = value.frame if isinstance(value, ArrayWFrame) else None
            q = value.quantity if isinstance(value, ArrayWFrame) else value
            units = getattr(q, "units", None)
            entries.append({
                "name": name,
                # Owners are stored by name and SPICE id; the objects themselves are not
                "owner": None if owner is None else getattr(owner, "name", None),
                "owner_id": None if owner is None else getattr(owner, "spice_id", None),
                "dynamics": dynamics,
                "frame": None if frame is None else frame.name,
                "units": None if units is None else units.to_dict(),
                "values": np.asarray(q.values, dtype=float).tolist(),
            })
        return {"epochsTDB": ParameterHistory._ets(self._epochs).tolist(), "parameters": entries}

    @classmethod
    def from_dict(cls, data: dict) -> "ParameterHistory":
        """
        Rebuild a history from :meth:`to_dict`.

        Owners come back as :class:`ParameterHistory.Owner` records (name and
        SPICE id), which match the original objects in lookups.

        Parameters
        ----------
        data : dict
            The output of :meth:`to_dict`, or one arc of a :meth:`write` file.

        Returns
        -------
        ParameterHistory
            The rebuilt history.
        """
        from scarabaeus.timeAndFrame.Frame import Frame
        from scarabaeus.units.Units import Units

        # Epochs were stored as TDB seconds past J2000
        hist = cls(EpochArray(np.asarray(data["epochsTDB"], dtype=float), sys="TDB"))
        for d in data.get("parameters", []):
            # A stand-in owner record; None only when the file had neither name nor id
            owner = (
                None if d.get("owner") is None and d.get("owner_id") is None
                else cls.Owner(d.get("owner"), d.get("owner_id"))
            )
            # Restore the units, then the frame when the parameter had one
            units = None if d.get("units") is None else Units.from_dict(d["units"])
            value = ArrayWUnits(np.asarray(d["values"], dtype=float), units)
            if d.get("frame") is not None:
                value = ArrayWFrame(value, Frame(d["frame"]))
            # _add re-validates and reshapes, as for a freshly built history
            hist._add(d["name"], owner, d["dynamics"], value)
        return hist

    @classmethod
    def write(cls, path: str, arcs: list, sidecar_format: str = "json") -> str:
        """
        Write parameter histories to a file (format version 2; see Notes in
        the class docstring).

        Parameters
        ----------
        path : str
            The file to write. Its extension is set from ``sidecar_format``.
        arcs : list of tuple
            ``(body_ID, origin_ID, reference_frame, history)`` per arc (one
            per leg of a multi-leg trajectory), with ``reference_frame`` a
            :class:`~scarabaeus.Frame` or its name.
        sidecar_format : str, optional
            ``"json"`` or ``"pickle"`` (``"pkl"``); the content is the same.
            Defaults to ``"json"``.

        Returns
        -------
        str
            The path written.
        """
        import json
        import os
        import pickle

        # One dict per arc: its body, origin and frame, then the history's own dict
        payload = {
            "format": cls.FORMAT,
            "version": cls.VERSION,
            "arcs": [
                {
                    "body_ID": None if body_ID is None else int(body_ID),
                    "origin_ID": None if origin_ID is None else int(origin_ID),
                    # A Frame object or already its name; the name is stored
                    "reference_frame": getattr(frame, "name", frame),
                    **history.to_dict(),
                }
                for body_ID, origin_ID, frame, history in arcs
            ],
        }
        # The payload is the same either way; the extension records the format so
        # that read() can tell them apart
        pickled = str(sidecar_format).lower() in ("pickle", "pkl")
        path = os.path.splitext(str(path))[0] + (".pkl" if pickled else ".json")
        if pickled:
            with open(path, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            with open(path, "w") as f:
                json.dump(payload, f, indent=2, cls=SCBJSONEncoder)
        return path

    @classmethod
    def read(cls, path) -> list:
        """
        Read a file written by :meth:`write`.

        Parameters
        ----------
        path : str or os.PathLike
            The file; a ``.pkl`` extension is read as a pickle, anything else
            as JSON.

        Returns
        -------
        list of dict
            One per arc, with ``body_ID``, ``origin_ID``, ``reference_frame``
            and ``history`` (a :class:`ParameterHistory`).

        Raises
        ------
        ValueError
            If the file is not a ``scarabaeus.ParameterHistory`` file (e.g. a
            parameter sidecar written before version 2).
        """
        import json
        import pickle

        # The extension picks the reader, matching what write() chose
        path = str(path)
        if path.endswith(".pkl"):
            with open(path, "rb") as f:
                payload = pickle.load(f)
        else:
            with open(path) as f:
                payload = json.load(f)
        # Refuse anything else, such as the fitted-parameter sidecars from before version 2
        if payload.get("format") != cls.FORMAT:
            raise ValueError(
                f"{path} is not a {cls.FORMAT} file. Files written before version "
                f"{cls.VERSION} (fitted parameter sidecars) are not read."
            )
        # Unpack each arc into its metadata and the rebuilt history
        return [
            {
                "body_ID": arc.get("body_ID"),
                "origin_ID": arc.get("origin_ID"),
                "reference_frame": arc.get("reference_frame"),
                "history": cls.from_dict(arc),
            }
            for arc in payload["arcs"]
        ]

    class Owner:
        """The owner of a parameter read back from a file: its name and SPICE id."""

        def __init__(self, name=None, spice_id=None):
            self.name = name
            self.spice_id = None if spice_id is None else int(spice_id)

        def __repr__(self):
            return f"Owner({self.name!r}, {self.spice_id!r})"

    # endregion Serialization #
    # ------------------------#

    def keys_labels(self) -> list:
        """``(name, owner name)`` for every parameter, for display."""
        return [(name, ParameterHistory._owner_label(owner)) for name, owner, _, _ in self._entries]

    # region Helpers
    @staticmethod
    def _ets(epochs) -> np.ndarray:
        """TDB seconds past J2000 as a 1-D float array."""
        # An EpochArray is converted to TDB first; anything else is taken as TDB seconds
        if isinstance(epochs, EpochArray):
            if epochs.system != "TDB":
                epochs = epochs.to(sys="TDB")
            return np.atleast_1d(np.asarray(epochs.et, dtype=float)).ravel()
        return np.atleast_1d(np.asarray(epochs, dtype=float)).ravel()

    @staticmethod
    def _lagrange(t, values, t_new, degree) -> np.ndarray:
        """ Interpolate rows of ``values`` (one per sample time ``t``) to ``t_new``.

            Within each run of strictly increasing sample times, a Lagrange
            polynomial through the ``degree + 1`` samples nearest the query. A
            repeated sample time starts a new run, and a query at that time
            takes the later run.

            Parameters
            ----------
            t : numpy.ndarray
                The sample times, shape ``(N,)``, non-decreasing. A repeated
                time marks a leg boundary.
            values : numpy.ndarray
                The samples, ``N`` rows of any shape (flattened per row).
            t_new : numpy.ndarray
                The query times, shape ``(M,)``.
            degree : int
                The polynomial degree. Lowered to fit a run with fewer than
                ``degree + 1`` samples.

            Returns
            -------
            interpolated : numpy.ndarray
                The interpolated rows, shape ``(M, K)`` with ``K`` the size of
                one flattened row of ``values``.
        """
        # Split the samples into runs at each repeated time (a break); run r is
        # t[starts[r]:ends[r]]
        values = values.reshape(t.size, -1)
        starts = np.concatenate([[0], np.flatnonzero(np.diff(t) == 0) + 1])
        ends = np.concatenate([starts[1:], [t.size]])
        out = np.empty((t_new.size, values.shape[1]))
        for i, tq in enumerate(t_new):
            # The run holding tq is the last one starting at or before it, so a query at
            # a break epoch takes the later run
            run = max(int(np.searchsorted(t[starts], tq, side="right")) - 1, 0)
            ts, vs = t[starts[run]:ends[run]], values[starts[run]:ends[run]]
            # Exactly on a sample: take it as is
            hit = np.flatnonzero(ts == tq)
            if hit.size:
                out[i] = vs[hit[0]]
                continue
            # A window of m samples around tq, shifted inward near the ends of the run
            m = min(int(degree) + 1, ts.size)
            k = int(np.searchsorted(ts, tq))
            lo = int(np.clip(k - m // 2, 0, ts.size - m))
            tw, vw = ts[lo:lo + m], vs[lo:lo + m]
            # Lagrange basis weights at tq; the interpolant is their weighted sum of the window rows
            weights = np.array([
                np.prod([(tq - tw[b]) / (tw[a] - tw[b]) for b in range(m) if b != a])
                for a in range(m)
            ])
            out[i] = weights @ vw
        return out

    @staticmethod
    def _owner_label(owner) -> str:
        """An owner's name for messages: its name, else its SPICE id."""
        if owner is None:
            return "no owner"
        name = getattr(owner, "name", None)
        if name is not None:
            return str(name)
        sid = getattr(owner, "spice_id", None)
        return str(sid) if sid is not None else repr(owner)

    @staticmethod
    def _same_owner(a, b) -> bool:
        """Whether two owner objects are the same body, station or spacecraft.

        SPICE ids decide when either has one (copies of an object share it),
        names otherwise. A ground station is never the same owner as a body,
        even with the body's id (a station at the geocentre given the Earth's
        399).
        """
        if a is b:
            return True
        if a is None or b is None:
            return False
        if ParameterHistory._is_station(a) != ParameterHistory._is_station(b):
            return False
        sid_a, sid_b = getattr(a, "spice_id", None), getattr(b, "spice_id", None)
        if sid_a is not None or sid_b is not None:
            return sid_a == sid_b
        name_a, name_b = getattr(a, "name", None), getattr(b, "name", None)
        return name_a is not None and name_a == name_b

    @staticmethod
    def _is_station(owner) -> bool:
        """Whether an owner is a ground station."""
        from scarabaeus.body.GroundStation import GroundStation

        return isinstance(owner, GroundStation)

    @staticmethod
    def _owner_matches(owner, query) -> bool:
        """Whether ``query`` (an object, a name or a SPICE id) names ``owner``."""
        if query is owner:
            return True
        if owner is None or query is None:
            return False
        # A string is a name (case-insensitive), an int a SPICE id, anything else an owner object
        if isinstance(query, str):
            name = getattr(owner, "name", None)
            return name is not None and str(name).lower() == query.lower()
        if isinstance(query, (int, np.integer)):
            return getattr(owner, "spice_id", None) == int(query)
        return ParameterHistory._same_owner(owner, query)
    # endregion Helpers

