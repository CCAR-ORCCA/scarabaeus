# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
"""
Shared JSON serialization helpers.

Scarabaeus persists most artifacts as JSON (trajectory sidecars, propagator
settings, STMs, filter datasets, OD solutions). These helpers give every save
path one numpy-aware encoder and a single ``dump_json`` / ``load_json`` entry
point so the on-disk convention stays consistent.

Indented JSON keeps a list of numbers on one line (see
:class:`SCBJSONEncoder`), so a measurement file reads one array per key and an
STM one matrix row per line, instead of one number per line.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Union

import numpy as np


class UnknownSerializationFormatError(ValueError):
    pass


class SCBJSONEncoder(json.JSONEncoder):
    """JSON encoder that understands the numpy types Scarabaeus produces.

    With an ``indent`` the layout is readable rather than one value per line:
    objects get one key per line, a list of scalars stays on one line, and a
    list holding lists or objects puts one item per line, so a matrix reads one
    row per line. Without an ``indent`` the output is the standard compact
    one. The values, the key handling and the ``skipkeys``, ``sort_keys``,
    ``allow_nan``, ``ensure_ascii`` and ``default`` options are those of
    :class:`json.JSONEncoder`, so the layout never changes what is decoded.

    Examples
    --------
    >>> print(json.dumps({"epoch": [1.0, 2.0], "stm": [[1, 0], [0, 1]]},
    ...                  cls=SCBJSONEncoder, indent=2))
    {
      "epoch": [1.0, 2.0],
      "stm": [
        [1, 0],
        [0, 1]
      ]
    }
    """

    # Values the standard encoder writes as they are, and those it writes as
    # an object or an array; anything else goes through default() first
    _SCALARS = (str, int, float, type(None))
    _CONTAINERS = (dict, list, tuple)
    # The exact types of those scalars, bool included (an int subclass)
    _SCALAR_TYPES = frozenset((str, int, float, bool, type(None)))

    def iterencode(self, o: Any, _one_shot: bool = False):
        """
        Encode ``o``, chunk by chunk, in the layout of the class docstring.

        The chunks are produced as ``o`` is walked, and ``default`` converts a
        value only when it is reached, so a large payload of arrays (an STM
        history) is never held as Python lists all at once.

        Parameters
        ----------
        o : Any
            Object to encode.
        _one_shot : bool, optional
            Passed on to :meth:`json.JSONEncoder.iterencode` for the compact
            output. Defaults to ``False``.

        Returns
        -------
        Iterator[str]
            The JSON text in chunks.
        """
        if self.indent is None:
            return super().iterencode(o, _one_shot)
        unit = " " * self.indent if isinstance(self.indent, int) else self.indent
        flat = json.JSONEncoder(
            skipkeys=self.skipkeys,
            ensure_ascii=self.ensure_ascii,
            check_circular=self.check_circular,
            allow_nan=self.allow_nan,
            separators=(", ", self.key_separator),
            default=self.default,
        )
        return self._layout(o, flat, unit, 0, {} if self.check_circular else None)

    def _is_container(self, o: Any) -> bool:
        """
        Whether ``o`` is written as an object or an array.

        Parameters
        ----------
        o : Any
            Value, before ``default`` converts it.

        Returns
        -------
        bool
            ``True`` for a dict, list or tuple, or for a value that ``default``
            does not turn into a string, a number, a bool or ``None``.
        """
        if isinstance(o, self._CONTAINERS):
            return True
        return not isinstance(o, self._SCALARS) and not isinstance(
            self.default(o), self._SCALARS
        )

    def _holds_containers(self, items) -> bool:
        """
        Whether a list or a tuple holds an item written as an object or an
        array.

        The types of its items are gathered first, in one pass done by the
        interpreter: an array row is a list of floats, and asking
        :meth:`_is_container` of each of its numbers in turn was most of the
        time taken to write a covariance or STM history. A list holding items
        of any other type is asked item by item.

        Parameters
        ----------
        items : list or tuple
            The items.

        Returns
        -------
        bool
        """
        if set(map(type, items)) <= self._SCALAR_TYPES:
            return False
        return any(self._is_container(item) for item in items)

    def _layout(self, o: Any, flat: json.JSONEncoder, unit: str, level: int, markers):
        """
        JSON text of a value at an indentation level, in chunks.

        Parameters
        ----------
        o : Any
            Value.
        flat : json.JSONEncoder
            Encoder of the one-line parts, with this encoder's options.
        unit : str
            One level of indentation.
        level : int
            Indentation level of ``o``.
        markers : dict or None
            Ids of the values being written around ``o``, to refuse a circular
            reference as the standard encoder does; ``None`` when
            ``check_circular`` is off.

        Yields
        ------
        str
            The JSON text of ``o``.

        Raises
        ------
        ValueError
            If ``o`` holds itself, or a NaN or an infinity while ``allow_nan``
            is off.
        TypeError
            If a key is not a string, a number, a bool or ``None`` while
            ``skipkeys`` is off, or ``default`` cannot convert a value.
        """
        if isinstance(o, dict):
            items = sorted(o.items()) if self.sort_keys else o.items()
        elif isinstance(o, (list, tuple)) and self._holds_containers(o):
            items = o
        elif isinstance(o, self._SCALARS + self._CONTAINERS):
            # A scalar, or an array of scalars: one line
            yield flat.encode(o)
            return
        else:
            items = None
        if markers is not None:
            if id(o) in markers:
                raise ValueError("Circular reference detected")
            markers[id(o)] = o
        if items is None:
            # Laid out as what default() makes of it
            yield from self._layout(self.default(o), flat, unit, level, markers)
        else:
            yield from self._items(o, items, flat, unit, level, markers)
        if markers is not None:
            del markers[id(o)]

    def _items(self, o, items, flat: json.JSONEncoder, unit: str, level: int, markers):
        """
        JSON text of an object or an array, one item per line, in chunks.

        Parameters
        ----------
        o : dict, list or tuple
            The object or the array.
        items : Iterable
            Its ``(key, value)`` pairs, in the order to write them, or its
            items.
        flat, unit, level, markers
            As in :meth:`_layout`.

        Yields
        ------
        str
            The JSON text of ``o``.

        Raises
        ------
        TypeError
            If a key is not a string, a number, a bool or ``None`` while
            ``skipkeys`` is off.
        """
        is_object = isinstance(o, dict)
        inner = "\n" + unit * (level + 1)
        separator = "{" + inner if is_object else "[" + inner
        written = False
        for item in items:
            if is_object:
                key, item = item
                if not isinstance(key, str):
                    if not isinstance(key, self._SCALARS):
                        if self.skipkeys:
                            continue
                        raise TypeError(
                            "keys must be str, int, float, bool or None, "
                            f"not {key.__class__.__name__}"
                        )
                    # The standard key text: 1.5 -> "1.5", True -> "true"
                    key = flat.encode(key)
                yield separator + flat.encode(key) + self.key_separator
            else:
                yield separator
            yield from self._layout(item, flat, unit, level + 1, markers)
            separator = "," + inner
            written = True
        if not written:
            # Every key skipped
            yield "{}"
            return
        yield "\n" + unit * level + ("}" if is_object else "]")

    def default(self, o: Any):
        """
        Encode the non-native types Scarabaeus emits into JSON values.

        Converts numpy arrays/scalars, ``set``/``tuple``, and ``pathlib.Path`` to
        JSON-native types; defers anything else to :meth:`json.JSONEncoder.default`.

        Parameters
        ----------
        o : Any
            Object the base encoder could not serialize.

        Returns
        -------
        Any
            A JSON-native representation of ``o``.
        """
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, (set, tuple)):
            return list(o)
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def to_jsonable(obj: Any) -> Any:
    """
    Return a deep, JSON-serializable copy of ``obj``.

    Round-trips ``obj`` through the numpy-aware :class:`SCBJSONEncoder` so that
    numpy scalars/arrays, sets, tuples and ``Path`` objects are converted to
    native Python types.

    Parameters
    ----------
    obj : Any
        Object to convert. May contain numpy types nested arbitrarily.

    Returns
    -------
    Any
        A new object containing only JSON-native types (``dict``, ``list``,
        ``str``, ``int``, ``float``, ``bool``, ``None``).
    """
    return json.loads(json.dumps(obj, cls=SCBJSONEncoder))


def dump_json(obj: Any, path: Union[str, Path], indent: int = 2) -> Path:
    """
    Write ``obj`` to ``path`` as JSON using the numpy-aware encoder.

    Parent directories are created automatically.

    Parameters
    ----------
    obj : Any
        Object to serialize; numpy types are handled by :class:`SCBJSONEncoder`.
    path : str or pathlib.Path
        Destination file path.
    indent : int, optional
        Indentation of the readable layout of :class:`SCBJSONEncoder`;
        ``None`` writes one compact line. Defaults to ``2``.

    Returns
    -------
    pathlib.Path
        The resolved destination path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, cls=SCBJSONEncoder)
    return path


def load_json(path: Union[str, Path]) -> Any:
    """
    Read and return the JSON object stored at ``path``.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a JSON file written by :func:`dump_json`.

    Returns
    -------
    Any
        The decoded JSON object.
    """
    path = Path(path)
    with open(path, "r") as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Pickle helpers + format-agnostic dispatch
# ----------------------------------------------------------------------------
# Every JSON save path in Scarabaeus is built on a ``to_dict`` / ``from_dict``
# pair. ``dump_pickle`` / ``load_pickle`` mirror ``dump_json`` / ``load_json`` so
# the *same* dict can be persisted as binary pickle instead of text JSON, and
# ``dump`` / ``load`` pick the format from an explicit ``fmt`` or the file
# extension. This gives every artifact a uniform "write/read as JSON or pickle"
# option without each class re-implementing it.

# File extensions recognised as pickle for format auto-detection.
PICKLE_SUFFIXES = (".pkl", ".pickle", ".pck", ".pcl")


def dump_pickle(
    obj: Any, path: Union[str, Path], protocol: int = pickle.HIGHEST_PROTOCOL
) -> Path:
    """
    Write ``obj`` to ``path`` as a pickle. Parent directories are created.

    Parameters
    ----------
    obj : Any
        Object to serialize (typically a ``to_dict`` result, but any picklable
        object is accepted).
    path : str or pathlib.Path
        Destination file path.
    protocol : int, optional
        Pickle protocol. Defaults to ``pickle.HIGHEST_PROTOCOL``.

    Returns
    -------
    pathlib.Path
        The resolved destination path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=protocol)
    return path


def load_pickle(path: Union[str, Path]) -> Any:
    """
    Read and return the object stored at ``path`` by :func:`dump_pickle`.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a pickle file.

    Returns
    -------
    Any
        The unpickled object.
    """
    path = Path(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def resolve_format(path: Union[str, Path], fmt: str = None) -> str:
    """
    Resolve the serialization format, returning ``"json"`` or ``"pickle"``.

    Uses ``fmt`` when given (case-insensitive; accepts ``"json"``, ``"pickle"``,
    ``"pkl"``); otherwise infers it from the file extension (``.pkl`` /
    ``.pickle`` gives pickle, anything else json).

    Raises
    ------
    UnknownSerializationFormatError
        If ``fmt`` is given and is none of ``"json"``, ``"pickle"`` and
        ``"pkl"``.
    """
    if fmt is not None:
        f = fmt.lower()
        if f in ("pickle", "pkl"):
            return "pickle"
        if f == "json":
            return "json"
        raise UnknownSerializationFormatError(f"Unknown serialization format {fmt!r}; use 'json' or 'pickle'.")
    return "pickle" if Path(path).suffix.lower() in PICKLE_SUFFIXES else "json"


def format_suffix(fmt: str = None) -> str:
    """Return the file extension (``".json"`` or ``".pkl"``) for ``fmt``.

    ``fmt`` of ``None`` defaults to ``".json"``. Useful for save paths that build
    their own file names and need the extension to follow the chosen format.
    """
    return ".pkl" if resolve_format(".json", fmt) == "pickle" else ".json"


def with_format_suffix(path: Union[str, Path], fmt: str = None) -> Path:
    """Return ``path`` with its extension switched to match ``fmt``.

    When ``fmt`` is ``None`` the path is returned unchanged (the caller's
    extension already selects the format); otherwise the suffix becomes
    ``.json`` or ``.pkl`` so the on-disk name matches the bytes written.
    """
    path = Path(path)
    if fmt is None:
        return path
    return path.with_suffix(format_suffix(fmt))


def dump(obj: Any, path: Union[str, Path], fmt: str = None, indent: int = 2) -> Path:
    """
    Serialize ``obj`` to ``path`` as JSON or pickle (one entry point for both).

    Parameters
    ----------
    obj : Any
        Object to serialize (typically a ``to_dict`` result).
    path : str or pathlib.Path
        Destination file path.
    fmt : {"json", "pickle"}, optional
        Output format. When ``None`` (default), inferred from the file extension.
    indent : int, optional
        Indentation for the JSON format. Ignored for pickle. Defaults to ``2``.

    Returns
    -------
    pathlib.Path
        The resolved destination path.
    """
    if resolve_format(path, fmt) == "pickle":
        return dump_pickle(obj, path)
    return dump_json(obj, path, indent=indent)


def load(path: Union[str, Path], fmt: str = None) -> Any:
    """
    Read a JSON or pickle file written by :func:`dump`.

    Parameters
    ----------
    path : str or pathlib.Path
        Source file path.
    fmt : {"json", "pickle"}, optional
        Input format. When ``None`` (default), inferred from the file extension.

    Returns
    -------
    Any
        The decoded object.
    """
    if resolve_format(path, fmt) == "pickle":
        return load_pickle(path)
    return load_json(path)


# ----------------------------------------------------------------------------
# Shared domain primitives
# ----------------------------------------------------------------------------
# These convert the recurring Scarabaeus value types (``ArrayWUnits`` and the
# state-component owners) to/from plain dicts. They live here — rather than in
# any one domain module — so that every per-class ``to_dict`` / ``from_dict``
# (StateArray, Propagator, …) builds on the same on-disk convention.
#
# The ``scarabaeus`` imports are intentionally deferred to call time: this
# module is imported by core domain modules during package initialization, so a
# top-level domain import here would create a circular import.


def awu_to_dict(awu) -> Union[dict, None]:
    """
    Serialize an ``ArrayWUnits`` to a plain dict.

    Parameters
    ----------
    awu : ArrayWUnits or None
        Quantity to serialize.

    Returns
    -------
    dict or None
        ``{"values": <list>, "units": <units dict>}``, or ``None`` when *awu*
        is ``None``.
    """
    if awu is None:
        return None
    return {
        "values": np.asarray(awu.values).tolist(),
        "units": awu.units.to_dict(),
    }


def awu_from_dict(d):
    """
    Reconstruct an ``ArrayWUnits`` from a dict produced by :func:`awu_to_dict`.

    Parameters
    ----------
    d : dict or None
        Serialized quantity (``{"values", "units"}``).

    Returns
    -------
    ArrayWUnits or None
        The reconstructed quantity, or ``None`` when *d* is ``None``.
    """
    if d is None:
        return None
    from scarabaeus import ArrayWUnits
    from scarabaeus.units.Units import Units

    return ArrayWUnits(np.array(d["values"]), Units.from_dict(d["units"]))


def safe_initial_mass(owner):
    """
    Return the spacecraft's initial mass as an ``ArrayWUnits``.

    Robust to the mass having been converted to a time-varying polynomial during
    a prior propagation: prefers a constant current ``mass_profile``, then
    evaluates the mass at the start of the *first* span of ``mass_history``,
    then falls back to a plain ``mass()`` query.

    The first span is the one that matters: profiles accumulate one per
    propagated leg, so the most recent span starts wherever the last leg did,
    by which point a burn may already have spent propellant.

    Parameters
    ----------
    owner : Spacecraft
        Body whose initial mass is requested.

    Returns
    -------
    ArrayWUnits or None
        The initial mass, or ``None`` if it cannot be determined.
    """
    from scarabaeus import ArrayWUnits

    mp = getattr(owner, "mass_profile", None)
    if isinstance(mp, ArrayWUnits):
        return mp
    history = getattr(owner, "mass_history", None)
    if history:
        (t0, _), _ = history[0]
        if np.isfinite(t0):
            try:
                return owner.mass(t0)
            except Exception:
                pass
    try:
        return owner.mass()
    except Exception:
        return None


def scalar_to_dict(value) -> Any:
    """
    Serialize a value that may be a bare number or an ``ArrayWUnits``.

    Several spacecraft properties (``ref_coeff`` above all) are documented as
    plain floats but are just as often built as unitful quantities, so the
    on-disk form has to carry both cases. An ``ArrayWUnits`` becomes the tagged
    dict :func:`awu_to_dict` produces, plus a ``"__awu__"`` marker so
    :func:`scalar_from_dict` knows to rebuild the quantity; anything else is
    written through unchanged.

    Parameters
    ----------
    value : ArrayWUnits, float, int or None
        Value to serialize.

    Returns
    -------
    Any
        A JSON-native representation of *value*.
    """
    from scarabaeus import ArrayWUnits

    if isinstance(value, ArrayWUnits):
        return {"__awu__": True, **awu_to_dict(value)}
    return value


def scalar_from_dict(d):
    """
    Reconstruct a value written by :func:`scalar_to_dict`.

    Parameters
    ----------
    d : dict, float, int or None
        Serialized value.

    Returns
    -------
    ArrayWUnits, float, int or None
        The ``ArrayWUnits`` when *d* carries the ``"__awu__"`` marker, else *d*
        unchanged.
    """
    if isinstance(d, dict) and d.get("__awu__"):
        return awu_from_dict(d)
    return d


def owner_to_dict(owner) -> dict:
    """
    Serialize a state-component owner to a plain dict.

    Captures the type, name and SPICE id of any owner; for a ``Spacecraft`` it
    also records the initial mass, the default mass polynomial degree, area,
    reflectivity coefficient, n-plate model and attitude configuration so the
    object can be rebuilt by
    :func:`owner_from_dict`.

    Parameters
    ----------
    owner : Spacecraft, CelestialBody, GroundStation or Body
        State-component owner to serialize.

    Returns
    -------
    dict
        Serialized owner (always has ``type``, ``name``, ``spice_id``).
    """
    from scarabaeus import Spacecraft

    info = {
        "type": owner.__class__.__name__,
        "name": owner.name,
        "spice_id": getattr(owner, "spice_id", None),
    }
    if isinstance(owner, Spacecraft):
        info["tot_mass"] = awu_to_dict(safe_initial_mass(owner))
        info["mass_poly_deg"] = getattr(owner, "mass_poly_deg", None)
        info["area"] = awu_to_dict(getattr(owner, "area", None))
        info["ref_coeff"] = scalar_to_dict(getattr(owner, "ref_coeff", None))
        # The n-plate model and the attitude settings are what nPlateSRP reads
        # off the spacecraft, so a reloaded body has to carry them or an
        # n-plate run comes back a cannonball.
        npm = getattr(owner, "n_plate_model", None)
        info["n_plate_model"] = npm.to_dict() if npm is not None else None
        info["body_fixed_frame_id"] = getattr(owner, "body_fixed_frame_id", None)
        info["attitudeMode"] = getattr(owner, "attitudeMode", None)
        info["fixedInertialAttitude"] = _attitude_to_dict(
            getattr(owner, "fixedInertialAttitude", None)
        )
        info["nadirPointingAxis"] = _attitude_to_dict(
            getattr(owner, "nadirPointingAxis", None)
        )
    return info


def _attitude_to_dict(value):
    """Serialize an attitude vector/matrix, which may be a numpy array or ``None``."""
    if value is None:
        return None
    return np.asarray(value).tolist()


def owner_from_dict(d):
    """
    Reconstruct a state-component owner from :func:`owner_to_dict`.

    Parameters
    ----------
    d : dict
        Serialized owner (as produced by :func:`owner_to_dict`).

    Returns
    -------
    Spacecraft, GroundStation, CelestialBody or Body
        The reconstructed owner. Unknown ``type`` values fall back to a generic
        ``Body``.
    """
    from scarabaeus import Spacecraft, GroundStation, Body, nPlateModel

    t = d.get("type")
    if t == "Spacecraft":
        npm = d.get("n_plate_model")
        nadir_axis = d.get("nadirPointingAxis")
        fixed_attitude = d.get("fixedInertialAttitude")
        return Spacecraft(
            d["name"],
            d["spice_id"],
            tot_mass=awu_from_dict(d.get("tot_mass")),
            area=awu_from_dict(d.get("area")),
            ref_coeff=scalar_from_dict(d.get("ref_coeff")),
            n_plate_model=nPlateModel.from_dict(npm) if npm is not None else None,
            body_fixed_frame_id=d.get("body_fixed_frame_id"),
            attitudeMode=d.get("attitudeMode"),
            fixedInertialAttitude=(
                np.array(fixed_attitude) if fixed_attitude is not None else None
            ),
            nadirPointingAxis=(
                np.array(nadir_axis) if nadir_axis is not None else None
            ),
            mass_poly_deg=d.get("mass_poly_deg"),
        )
    if t == "GroundStation":
        return GroundStation(d["name"], d.get("spice_id"))
    if t == "CelestialBody":
        from scarabaeus.body.CelestialBody import CelestialBody

        # A system barycenter is not in the constants library under its own
        # name ("Mars Barycenter"): rebuild its planet, then take the barycenter.
        name = d["name"]
        suffix = " barycenter"
        if name.lower().endswith(suffix):
            return CelestialBody.from_constants(name[: -len(suffix)].strip()).barycenter()
        return CelestialBody.from_constants(name)
    # Generic Body fallback
    return Body(d["name"], d.get("spice_id"))
