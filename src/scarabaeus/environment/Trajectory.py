# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    Frame,
    ArrayWUnits,
    Body,
    EpochArray,
    MissionSequence,
    SpiceManager,
    CelestialBody,
    Spacecraft,
    ArrayWFrame,
    StateDefinition,
)
from scarabaeus.environment.ParameterHistory import ParameterHistory
import os
import hashlib
import scarabaeus.utils.NumpyWrapper as np
import numpy as _np
import copy
from typing import List
import warnings
import bisect
from pathlib import Path


# -----------------------#
#    Class Definition   #
# -----------------------#
class Trajectory:
    """Represents a spacecraft or celestial object's trajectory in a defined reference frame and origin.

    This class encapsulates trajectory data, including position, velocity, estimated parameters,
    and state transition matrices (STMs). It supports both single-phase trajectories and multi-leg
    mission sequences.

    The trajectory stores the discrete time history
    :math:`\\{(t_i,\\,\\mathbf{r}_i,\\,\\dot{\\mathbf{r}}_i)\\}_{i=0}^{N}` and
    writes it into a SPICE SPK kernel so that the state at any epoch
    :math:`t \\in [t_0, t_N]` can be retrieved via Hermite interpolation, which
    constrains the position curve with the sampled velocities:

    .. math::

        \\mathbf{r}(t) \\approx \\sum_{k=0}^{d} c_k\\,t^k, \\qquad
        \\mathbf{r}(t_i) = \\mathbf{r}_i, \\quad
        \\dot{\\mathbf{r}}(t_i) = \\dot{\\mathbf{r}}_i

    where :math:`d` is ``degree_poly`` (default 3). The degree is always odd: each
    node supplies both a position and a velocity, so a window of :math:`(d+1)/2`
    nodes fixes all :math:`d+1` coefficients.

    The trajectory can be initialized using:

    * A ``StateArray`` directly from a propagator (``state_array``).
    * A propagated mission sequence (``leg_array``).
    * One ``StateArray`` per leg (:meth:`from_leg_states`).
    * Only ``body``, ``origin`` and ``ref_frame``: a bare trajectory over a
      body already in the SPICE pool, with no samples of its own.

    A trajectory with samples but no SPK (before :meth:`write_to_spk`) is
    held in memory: :meth:`get_states` answers it only at its own sample
    epochs.

    Parameters
    ----------
    ref_frame : Frame or str, optional
        The reference frame of a bare trajectory (e.g., ``"J2000"``). Only its
        axes are kept; the origin is held apart, in ``origin``. Ignored when
        ``state_array`` or ``leg_array`` is given, which carry their own frame.
        Defaults to ``None``.

    origin : str, optional
        The origin of the trajectory (e.g., ``"SUN"``). Defaults to ``None``.

    body : CelestialBody, Spacecraft, int or str, optional
        The celestial body or spacecraft associated with this trajectory. With
        ``state_array``, the body among those the state propagates that the
        trajectory is about (its own body; the others are read with
        ``get_states(body=...)``), as an object, a SPICE id or a name: a
        filter's reference trajectory is its propagator's primary body's.
        Defaults to ``None``: the first propagated body in the state, or no
        body for a bare trajectory.

    degree_poly : int, optional
        The degree of the Hermite polynomial used for SPICE interpolation. Must be
        odd; the interpolation window spans ``(degree_poly + 1) // 2`` states.
        Defaults to ``3``, the two-node cubic, which is the only degree whose
        interpolant is continuous across every node.

    parameters : list of ArrayWUnits, optional
        Additional estimated parameters related to the trajectory (e.g., range biases,
        solar radiation pressure coefficients). Defaults to ``None``.

    offset : ArrayWUnits, optional
        A fixed position offset for coordinate transformations. Defaults to ``None``.

    STMs : list, optional
        The state transition matrices (STMs) associated with the trajectory. Defaults to ``None``.

    STMs_timestamp : list, optional
        The epochs at which each STM in ``STMs`` was generated, one per STM.
        Defaults to ``None``.

    propagator_settings_dict : dict, optional
        A dictionary of propagator settings for numerical integration. Defaults to ``None``.

    state_array : StateArray, optional
        If provided, initializes the trajectory from a propagated `StateArray`, extracting
        position, velocity, epoch, reference frame, and parameters. Defaults to ``None``.

    leg_array : ScenarioSetup, optional
        If provided, initializes a multi-leg trajectory from a propagated mission
        sequence: one leg per non-impulsive event, each with its own body, origin
        and frame. Cannot be combined with ``state_array``. Defaults to ``None``.

    mass_profile : SCBPolynomial, optional
        The spacecraft mass as a polynomial in time, written to the
        ``_mass_profile`` sidecar by :meth:`write_to_spk`. Defaults to ``None``.

    use_saved_stms : bool, optional
        When ``True``, :meth:`get_STMs` reads the STMs from the saved sidecar
        instead of the in-memory ``STMs`` list. See :attr:`use_saved_stms`.
        Defaults to ``False``.

    per_body_spk : bool, optional
        When the trajectory holds several bodies, write one SPK per body rather
        than a single file with a segment per body. See :attr:`per_body_spk`.
        Defaults to ``False``.

    max_interp_error : float or None, optional
        Relative tolerance applied when an STM lookup falls between two stored
        epochs and has to interpolate. See :attr:`max_interp_error`, which also
        sets it after construction. ``None`` skips the check. Defaults to ``1e-3``.

    Raises
    ------
    ValueError
        * If both ``state_array`` and ``leg_array`` are provided.
        * If ``state_array`` has no body with both position and velocity.
        * If ``leg_array`` has no non-impulsive legs.

    See Also
    --------
    scarabaeus.MissionSequence : Multi-leg trajectory container.
    scarabaeus.Propagator : Numerical propagator that produces trajectory data.
    scarabaeus.StateArray : State vector passed to the propagator.

    Notes
    -----
    * Built from ``state_array``, the trajectory is a single continuous arc.
    * Built from ``leg_array``, it consists of multiple legs (e.g., before and after a maneuver).
    * The trajectory is stored in a SPICE kernel format for interpolation and retrieval.

    **Saving to disk — SPK and JSON sidecars**

    Calling :meth:`write_to_spk` writes two kinds of files that always live next to each other:

    1. **SPK binary** (``<name>.bsp``) — the position/velocity time-series in SPICE
       type-13 (unequally spaced Hermite) format.  State at any epoch inside the
       covered arc is retrieved via SPICE polynomial interpolation, with the stored
       velocities constraining the position curve so that the velocity SPICE returns
       is the exact derivative of the position it returns.

    2. **JSON sidecars** — plain-text files written alongside the ``.bsp`` with the
       same base name and the suffixes listed below.  They carry metadata that cannot
       be embedded in a standard SPK segment:

       * ``<name>_parameters.json`` — the parameters the trajectory carries (e.g. range
         biases, SRP coefficients, empirical accelerations), one arc per leg, each
         with its name, owner, dynamics, units and frame. Written and read by
         :class:`~scarabaeus.ParameterHistory` (file format version 2).
       * ``<name>_STMs.json`` — state transition matrices and their timestamps
         (written only when STMs are attached via :meth:`add_STMs`).
       * ``<name>_settings.json`` — serialised ``propagator_settings_dict`` (force
         model, integrator tolerances, etc.) so the trajectory can be reproduced.
       * ``<name>_mass_profile.json`` — polynomial coefficients of the spacecraft mass
         as a function of time (written only when a ``mass_profile`` is provided).

    Each sidecar is **optional**: the file is created only when the corresponding data
    is not ``None``.  All four sidecars share the same path prefix as the ``.bsp`` so
    that loading the kernel and its associated metadata is unambiguous.

    Examples
    --------
    **From a propagated StateArray:**

    .. code-block:: python

        import numpy as np
        import scarabaeus as scb

        km, sec, kg = scb.Units.get_units(["km", "sec", "kg"])
        J2000 = scb.Frame("J2000")
        earth = scb.CelestialBody.from_constants("Earth")
        sc = scb.Spacecraft(
            "my_sc", -1001, scb.ArrayWUnits(2000.0, kg),
            scb.ArrayWUnits(1e-6, km**2), scb.ArrayWUnits(1.5, None),
        )

        # Epochs and initial state about the Earth
        epochs = scb.EpochArray.interval(
            "2028 Feb 8 00:00:00", "2028 Feb 8 02:00:00",
            scb.ArrayWUnits(600, sec), sys="TDB",
        )
        x0 = scb.StateArray(
            epochs[0], earth,
            state=scb.StateDefinition()
            .position(sc, scb.ArrayWFrame([7000.0, 0.0, 0.0], km, J2000))
            .velocity(sc, scb.ArrayWFrame([0.0, 7.5, 0.0], km / sec, J2000)),
        )

        # Propagate, then build the trajectory from the result
        prop = scb.Propagator(
            primary_body=sc, state_vector=x0, tspan=epochs,
            force_models=scb.ForceModelTranslation(primary_body=sc),
        )
        prop.propagate()
        traj = scb.Trajectory(state_array=prop.propagated_state_array)

        # Write the SPK, then read the state back at any epoch in the arc
        traj.write_to_spk("my_sc_traj.bsp")
        state = traj.get_state(epochs[0])
        state["position"]  # ArrayWUnits, km

    **From a propagated mission sequence:**

    .. code-block:: python

        traj = scb.Trajectory(leg_array=scenario)  # scenario: a propagated ScenarioSetup
    """

    class STMEpochOutOfRangeError(ValueError):
        """Raised when an STM is asked for at an epoch outside the stored span,
        which would need extrapolation."""

    class STMInterpolationError(ValueError):
        """Raised when interpolating an STM between two stored epochs would
        exceed the allowed relative error (see :attr:`max_interp_error`)."""

    class STMIndexError(IndexError):
        """Raised when a stored STM is asked for by an index past the history."""

    class BodyNotPropagatedError(ValueError):
        """Raised when the states of a body the trajectory does not propagate
        (on the legs asked for) are asked for."""

    def __init__(
        self,
        ref_frame=None,
        origin=None,
        body=None,
        degree_poly: int = 3,
        parameters=None,
        offset=None,
        STMs=None,
        STMs_timestamp=None,
        propagator_settings_dict=None,
        state_array=None,
        leg_array=None,
        mass_profile=None,
        use_saved_stms: bool = False,
        max_interp_error: float | None = 1e-3,
        per_body_spk: bool = False,
    ):
        # ------------------------------------------------------------------
        # Safety checks / store basics
        # ------------------------------------------------------------------
        if state_array is not None and leg_array is not None:
            raise ValueError("Provide either `state_array` or `leg_array`.")

        self._degree_poly = degree_poly
        self._offset = offset
        self._mass_profile = mass_profile
        self._propagator_settings_dict = propagator_settings_dict
        # When True, STMs are sourced from the saved ``_stms.json`` sidecar
        # (via :meth:`get_STMs`) instead of the in-memory ``_STMs`` list —
        # mirroring how state/parameters are read back from the SPK + JSON.
        self._use_saved_stms = use_saved_stms
        self._spk_path = None  # intialize as empty
        # Relative tolerance applied when a STM lookup lands between two stored
        # epochs and has to interpolate; see the ``max_interp_error`` property.
        self._max_interp_error = max_interp_error
        # Whether a multi-body trajectory writes one SPK per body; see the
        # ``per_body_spk`` property.
        self._per_body_spk = bool(per_body_spk)
        # Leg records of the bodies a sequence propagates besides each leg's
        # primary body (same layout as ``_legs``); written to the SPK only
        self._secondary_legs = []

        # ==================================================================
        # 1) Initialization from StateArray (supports multi-body)
        # ==================================================================
        if state_array is not None:
            # note how initialized
            self._from_state_array = True
            self._state_array = state_array

            # save the rest
            self._state_definition = state_array.state
            self._sequence_definition = None

            # Epoch & origin from StateArray
            self._epoch = state_array.epoch
            self._origin = state_array.origin.name

            # Build body_map: spice_id -> {body, pos:(vals,units), vel:(vals,units)}
            body_map = {}
            for entry in state_array.state:
                pname, _, _, _, owner, _ = entry
                if pname not in ("position", "velocity"):
                    continue
                if not isinstance(owner, (CelestialBody, Spacecraft)):
                    continue

                sid = owner.spice_id
                body_map.setdefault(sid, {"body": owner, "pos": None, "vel": None})

                key = (pname, sid)
                if key not in state_array.values_array:
                    continue

                vals, unts = state_array.values_array[key]
                if pname == "position":
                    body_map[sid]["pos"] = (vals, unts)
                else:
                    body_map[sid]["vel"] = (vals, unts)

            # Keep only complete (pos,vel) pairs
            body_map = {
                sid: info
                for sid, info in body_map.items()
                if info["pos"] is not None and info["vel"] is not None
            }

            if not body_map:
                raise ValueError(
                    "StateArray must contain at least one "
                    "(position, velocity) pair for a body."
                )

            # The trajectory's own body first: the one asked for, else the
            # first propagated one
            if body is not None:
                key = self._body_key(body)
                own = next((sid for sid, info in body_map.items() if self._is_body(info["body"], key)), None)
                if own is None:
                    raise Trajectory.BodyNotPropagatedError(
                        f"The state propagates no body {body!r}; it propagates "
                        f"{', '.join(str(info['body'].name) for info in body_map.values())}."
                    )
                body_map = {own: body_map[own], **{sid: info for sid, info in body_map.items() if sid != own}}

            self._body_map = body_map

            # Reference frame
            # Axes only: a Trajectory keeps its origin apart, in ``origin``
            self._ref_frame = state_array.state[0][5].frame.with_origin(None)

            # Store STM info (caller-provided)
            self._STMs = STMs
            self._STMs_timestamp = STMs_timestamp

            # The trajectory's own body anchors this Trajectory object
            primary_sid, primary_info = next(iter(body_map.items()))
            primary_body = primary_info["body"]
            (p_pos_vals, p_pos_u), (p_vel_vals, p_vel_u) = (
                primary_info["pos"],
                primary_info["vel"],
            )

            self._body = primary_body
            self._position = ArrayWUnits(p_pos_vals, p_pos_u)
            self._velocity = ArrayWUnits(p_vel_vals, p_vel_u)

            # Keep legacy `_parameters` field as primary body's params
            (
                self._parameters,
                self._parameter_units,
            ) = self._extract_body_parameters_from_state(state_array, self._body)

        # ==================================================================
        # 2) Initialization from leg_array (multi-leg)
        # ==================================================================
        else:
            if leg_array is None:
                # Bare trajectory over a body already in the SPICE pool: no
                # state or sequence of its own, so get_state reads SPICE only
                self._from_state_array = False
                self._state_array = None
                self._state_definition = None
                self._sequence_definition = None
                self._epoch = None
                self._ref_frame = ref_frame
                self._origin = origin.name if hasattr(origin, "name") else origin
                self._body = body
                self._parameters = parameters
                self._parameter_units = None
                self._STMs = STMs
                self._STMs_timestamp = STMs_timestamp
                return

            # note how initialized
            self._from_state_array = False
            self._state_array = state_array

            # save everything else
            seq = leg_array
            self._seq = seq
            self._sequence_definition = seq.mission_sequence
            self._state_definition = None

            # Global time span from sequence
            self._epoch = seq.total_epochsTDB
            self._mass_profile = mass_profile
            self._offset = offset
            self._propagator_settings_dict = propagator_settings_dict

            # Store parameters / STMs. A sequence whose legs estimate nothing
            # still yields one None per leg — a truthy list — so collapse the
            # all-empty case to None and keep `parameters` honest.
            leg_parameters = [
                p.quantity if isinstance(p, ArrayWFrame) else p
                for p in (seq.total_parameters or [])
            ]
            self._parameters = (
                leg_parameters if any(p for p in leg_parameters) else None
            )
            # Sequence legs carry their own per-leg units already.
            self._parameter_units = None
            # Same for the STMs: a sequence propagated with propagate_STM=False
            # yields one None per leg, again a truthy list.
            seq_stms = getattr(seq, "STM", None)
            self._STMs = (
                [
                    stm if self.is_structured_stm(stm) else stm.quantity.values
                    for stm in seq_stms
                ]
                if seq_stms and all(stm is not None for stm in seq_stms)
                else STMs
            )
            self._STMs_timestamp = STMs_timestamp

            # Collect NON-impulsive legs with their SEQUENCE INDEX: one record
            # per leg for its primary body, and one per leg for every other
            # body that leg propagates
            legs, secondary_legs = [], []
            for i in range(seq.len_sequence):
                ev_type = seq.mission_sequence.types[i]
                if ev_type == "Impulsive Burn" or ev_type == "Node":
                    continue

                key = seq.mission_sequence.names[i]
                body_i = seq.mission_sequence.props[i].primary_body
                origin_i = seq.mission_sequence.origins[i]
                epoch_leg = EpochArray(
                    seq.segment_epochsTDB[key],
                    seq.total_epochsTDB.system,
                )

                # Each propagated body's own position and velocity. Without a
                # stored state, the leg's first position and velocity.
                bodies = self._propagated_bodies(seq.segment_states.get(key))
                primary_sid = getattr(body_i, "spice_id", None)
                if primary_sid not in bodies:
                    bodies = {
                        primary_sid: (
                            body_i,
                            seq.segment_positions[key],
                            seq.segment_velocities[key],
                        ),
                        **bodies,
                    }

                for sid, (body, pos_awf, vel_awf) in bodies.items():
                    # The primary is the leg propagator's own body; the state
                    # may own a copy of it.
                    is_primary = sid == primary_sid
                    (legs if is_primary else secondary_legs).append(
                        dict(
                            seq_idx=i,
                            key=key,
                            pos_awf=pos_awf,
                            vel_awf=vel_awf,
                            body=body_i if is_primary else body,
                            origin=origin_i,
                            frame=pos_awf.frame.with_origin(None),
                            epoch_leg=epoch_leg,
                        )
                    )

            if not legs:
                raise ValueError("leg_array contains no non-impulsive legs to write.")

            # Expose kinematics
            self._legs = legs
            self._secondary_legs = secondary_legs
            body_id_blocks, origin_id_blocks, frame_blocks = [], [], []
            for k, leg in enumerate(legs):
                ep = leg["epoch_leg"]
                # drop duplicate boundary sample
                if k > 0:
                    t_vals = ep.times.values[1:]
                else:
                    t_vals = ep.times.values
                n = len(t_vals)
                # Concatenate labels (per-sample)
                body_id_blocks.append(np.full(n, leg["body"], dtype=object))
                origin_id_blocks.append(np.full(n, leg["origin"], dtype=object))
                frame_blocks.append(np.full(n, leg["frame"], dtype=object))

            # Keep old scalars for backwards compatibility (anchor)
            self._body = np.concatenate(body_id_blocks)
            self._origin = np.concatenate(origin_id_blocks)
            self._ref_frame = np.concatenate(frame_blocks)
            self._epoch = seq.total_epochsTDB
            self._position = (
                seq.total_position.quantity
            )  # or .quantity.values etc depending on type
            self._velocity = seq.total_velocity.quantity

    @classmethod
    def from_leg_states(cls, leg_states: list, degree_poly: int = 3, bodies=None) -> "Trajectory":
        """
        A multi-leg trajectory from one state history per leg.

        Each leg is a :class:`~scarabaeus.StateArray` over that leg's epochs,
        laid out as a propagator's output (a static component holds one value,
        every other one a row per epoch). Consecutive legs share their node
        epoch, as legs of a mission sequence do.
        :meth:`SolutionOD.trajectory` uses this for a sequence's post-fit
        trajectory.

        Every body a leg holds a position and a velocity of is kept, as
        :class:`Trajectory` keeps every body a mission sequence propagates:
        the leg's own body and the others, read with ``get_states(body=...)``
        (:meth:`bodies`), each with its own parameters.

        Parameters
        ----------
        leg_states : list of :class:`~scarabaeus.StateArray`
            One per leg, in order.
        degree_poly : int, optional
            Polynomial degree used to interpolate dynamic parameters
            (:meth:`ParameterHistory.at`). Defaults to ``3``.
        bodies : Body, int, str or list, optional
            Each leg's own body (an object, a SPICE id or a name): one for
            every leg, or a list with one per leg. A leg that does not hold
            the body keeps its first. Defaults to ``None``: each leg's first
            body with a position and a velocity.

        Returns
        -------
        Trajectory
            Held in memory: :meth:`get_states` (at its own sample epochs
            only), :meth:`parameter_history`, :meth:`to` and subtraction work
            on it. It has no mission sequence, so it cannot be written to an
            SPK.

        Raises
        ------
        ValueError
            If ``leg_states`` is empty, a leg has no body with both a position
            and a velocity, or ``bodies`` is a list of another length.
        """
        if not leg_states:
            raise ValueError("Need at least one leg.")
        if isinstance(bodies, (list, tuple)):
            if len(bodies) != len(leg_states):
                raise ValueError(f"bodies has {len(bodies)} entries for {len(leg_states)} legs.")
            wanted = list(bodies)
        else:
            wanted = [bodies] * len(leg_states)
        # An empty trajectory: no mission sequence or SPK behind it, so the
        # sequence-only attributes are cleared and everything below is set by hand
        new = cls(degree_poly=degree_poly)
        new._seq = None
        new._sequence_definition = None
        new._parameters = None
        new._parameter_units = None

        # One leg record per state array and body, in the same layout as a
        # sequence's legs (the own body's in _legs, the others' in
        # _secondary_legs), plus their parameter histories (cached so they
        # never have to be looked for in a sequence)
        legs, secondary, cache = [], [], {}
        for k, state in enumerate(leg_states):
            # Each body's first position and velocity, in state order
            held = {}
            for name, _, _, _, owner, value in state.state:
                if name in ("position", "velocity"):
                    held.setdefault(getattr(owner, "spice_id", None), {"body": owner}).setdefault(name, value)
            held = {sid: h for sid, h in held.items() if "position" in h and "velocity" in h}
            if not held:
                raise ValueError(f"Leg {k} has no position and velocity.")
            # The leg's own body: the one asked for when the leg holds it, else its first
            key = None if wanted[k] is None else cls._body_key(wanted[k])
            own = next((sid for sid, h in held.items() if key is not None and cls._is_body(h["body"], key)),
                       next(iter(held)))
            origin = state.origin
            for sid, h in held.items():
                pos, vel = h["position"], h["velocity"]
                # The frame is kept origin-free; the origin is stored separately per leg
                frame = pos.frame.with_origin(None)
                # seq_idx counts as a sequence would, with a node between legs
                (legs if sid == own else secondary).append(dict(
                    seq_idx=2 * k,
                    key=f"leg {k}",
                    pos_awf=ArrayWFrame(pos.quantity, frame, origin=origin),
                    vel_awf=ArrayWFrame(vel.quantity, frame, origin=origin),
                    body=h["body"],
                    origin=origin,
                    frame=frame,
                    epoch_leg=state.epoch,
                ))
                # The own body also carries the parameters of owners that are not propagated
                history = ParameterHistory.from_state(state.state, state.epoch, sid, own)
                cache[k if sid == own else ("body", None if sid is None else int(sid), k)] = history

        new._legs = legs
        new._secondary_legs = secondary
        new._parameter_history_cache = cache
        # Stored samples: each later leg's first (node) sample dropped
        n = [_np.asarray(leg["epoch_leg"].et).size - (k > 0) for k, leg in enumerate(legs)]
        new._body = _np.concatenate([_np.full(m, leg["body"], dtype=object) for m, leg in zip(n, legs)])
        new._origin = _np.concatenate([_np.full(m, leg["origin"], dtype=object) for m, leg in zip(n, legs)])
        new._ref_frame = _np.concatenate([_np.full(m, leg["frame"], dtype=object) for m, leg in zip(n, legs)])
        new._epoch = EpochArray(
            _np.concatenate([
                _np.asarray(leg["epoch_leg"].et, dtype=float).ravel()[k > 0:]
                for k, leg in enumerate(legs)
            ]),
            sys="TDB",
        )
        # Stack positions and velocities in the first leg's units
        units = (legs[0]["pos_awf"].quantity.units, legs[0]["vel_awf"].quantity.units)
        new._position = ArrayWUnits(
            _np.vstack([
                _np.asarray(leg["pos_awf"].quantity.convert_to(units[0]).values, dtype=float)[k > 0:]
                for k, leg in enumerate(legs)
            ]),
            units[0],
        )
        new._velocity = ArrayWUnits(
            _np.vstack([
                _np.asarray(leg["vel_awf"].quantity.convert_to(units[1]).values, dtype=float)[k > 0:]
                for k, leg in enumerate(legs)
            ]),
            units[1],
        )
        return new

    # ----------------------#
    # region    Properties #
    # ----------------------#
    @property
    def per_body_spk(self) -> bool:
        """
        Whether a multi-body trajectory is written as one SPK per body.

        ``False`` (the default) writes a single ``.bsp`` carrying one segment
        per body — compact, and what SPICE is designed for. ``True`` writes
        ``mission_ORBITER.bsp``, ``mission_EARTH.bsp`` and so on, each with its
        own sidecars, for a downstream tool that expects one body per kernel.

        Either way the bodies' parameter sidecars are kept apart: they are
        named per body whenever there is more than one, since every body writes
        ``_parameters.json`` and a shared name would leave only the last.

        Ignored for a single-body trajectory, which always writes one file.
        """
        return self._per_body_spk

    @per_body_spk.setter
    def per_body_spk(self, value: bool) -> None:
        """Choose one SPK per body, or one file with a segment per body."""
        self._per_body_spk = bool(value)

    @property
    def max_interp_error(self) -> float | None:
        """
        Relative tolerance on linear interpolation of the STM.

        Every ``get_STM`` / ``get_STM_sequence`` lookup that falls between two
        stored epochs interpolates, and rejects the result when the estimated
        **relative** error exceeds this value. The estimate is curvature-based
        and scales as :math:`dt^2`, so halving the STM grid step cuts it by
        four.

        The default, ``1e-3``, admits a grid step of roughly a minute on a low
        Earth orbit. Raise it to accept a looser fit on a coarser grid, or set
        it to ``None`` to skip the check entirely.

        Notes
        -----
        This replaces an absolute threshold on the first difference
        ``alpha (1 - alpha) ||Phi_1 - Phi_0||``, which measured
        :math:`\\|\\Phi\\|` rather than the interpolation error and so failed
        on a long arc at any grid step. Values carried over from that scheme
        are not comparable.
        """
        return self._max_interp_error

    @max_interp_error.setter
    def max_interp_error(self, value):
        """Set the relative STM interpolation tolerance for this trajectory."""
        if value is not None:
            value = float(value)
            if value <= 0.0:
                raise ValueError(
                    "max_interp_error must be a positive relative tolerance, "
                    f"got {value!r}. Use None to disable the check."
                )
        self._max_interp_error = value

    @property
    def position(self) -> ArrayWUnits:
        """
        The position history of the trajectory in the specified reference frame.
        """
        return self._position

    @property
    def velocity(self) -> ArrayWUnits:
        """
        The velocity history of the trajectory in the specified reference frame.
        """
        return self._velocity

    @property
    def epoch(self) -> EpochArray:
        """
        The epochs associated with the trajectory.
        """
        return self._epoch

    @property
    def start_epoch(self) -> EpochArray:
        """
        The start epoch of the trajectory.
        """
        return self._epoch[0]

    @property
    def end_epoch(self) -> EpochArray:
        """
        The end epoch of the trajectory.
        """
        return self._epoch[-1]

    @property
    def ref_frame(self) -> Frame:
        """
        The reference frame of the trajectory.
        """
        return self._ref_frame

    @property
    def origin(self) -> str:
        """
        The origin of the trajectory.
        """
        return self._origin

    @property
    def body(self) -> Body:
        """
        The celestial body or spacecraft associated with the trajectory.
        """
        return self._body

    @property
    def poly_deg(self) -> int:
        """
        The degree of the polynomial used for interpolation.
        """
        return self._degree_poly

    @property
    def parameters(self) -> list:
        """
        Additional estimated parameters associated with the trajectory. These parameters
        include mission-specific estimated values, such as:

        * Ground station range biases (e.g., clock offsets, tropospheric delays).
        * Additional environmental parameters (e.g., solar radiation pressure coefficients).
        * Model calibration parameters (e.g., empirical accelerations).

        If no additional parameters exist, returns ``None``.
        """
        return self._parameters

    @property
    def parameter_units(self) -> list | None:
        """
        Per-parameter units backing :attr:`parameters`, in column order.

        A list of ``(name, dim, units)``, one entry per estimated parameter of
        the primary body. Parameters of one body need not share units — a
        spacecraft solving for a delta-v (km/s) and a maneuver-epoch
        correction (sec) is ordinary — and when they differ, :attr:`parameters`
        is deliberately unitless because no single label describes the stacked
        block. This is then the only faithful record of the units. (The
        parameters sidecar is written from :meth:`parameter_history`, which
        keeps each parameter's own units.)

        ``None`` for sequence trajectories, whose legs carry their own units,
        and for trajectories with no estimated parameters.
        """
        return getattr(self, "_parameter_units", None)

    def parameter_history(self, idx_leg: int | None = None) -> "ParameterHistory | None":
        """
        The parameters this trajectory carries over one arc.

        A static parameter has one value for the arc and a dynamic one (a
        Gauss–Markov parameter, say) a value at each of the arc's epochs; see
        :class:`~scarabaeus.ParameterHistory`. The parameters are the ones
        :meth:`write_to_spk` writes to the parameter sidecar: the primary
        body's own and, for the first propagated body, those whose owner is
        not propagated (:meth:`StateDefinition.parameter_entries`). The
        result is cached.

        Parameters
        ----------
        idx_leg : int, optional
            The leg, counting propagated legs only (as in :meth:`get_states`).
            Required for a multi-leg trajectory, where each leg has its own
            values. A single-arc trajectory has one arc, ``0``. Defaults to
            ``None``.

        Returns
        -------
        ParameterHistory or None
            ``None`` when the trajectory has no propagated state to take the
            parameters from (a bare trajectory over the SPICE pool, say).

        Raises
        ------
        ValueError
            If the trajectory has several legs and ``idx_leg`` is ``None``.
        IndexError
            If ``idx_leg`` is out of range.
        """
        from scarabaeus.environment.ParameterHistory import ParameterHistory

        cache = self.__dict__.setdefault("_parameter_history_cache", {})
        # A single arc is leg 0 as well as idx_leg=None: one cache entry for both
        key = None if idx_leg == 0 and not self._is_multi_leg() else idx_leg
        if key in cache:
            return cache[key]
        cache[key] = self._build_parameter_history(idx_leg)
        return cache[key]

    def _body_parameter_history(self, sid: int, idx_leg: int | None = None) -> "ParameterHistory | None":
        """
        The parameters the trajectory of body ``sid`` carries.

        Single arc: from the state array when the trajectory still holds it.
        A copy made by :meth:`to` does not; it keeps the primary body's
        :meth:`parameter_history`, so the other bodies' parameters are not
        written. Multi-leg: leg ``idx_leg``'s, the leg's own
        :meth:`parameter_history` for its body, and for another body it
        propagates the parameters of that body's record of the leg. As in
        :meth:`parameter_history`, the trajectory's own body (each leg's) also
        carries the parameters whose owner is not propagated; any other body
        only its own.

        Parameters
        ----------
        sid : int
            SPICE ID of the body.
        idx_leg : int, optional
            The leg, for a multi-leg trajectory. Defaults to ``None``.

        Returns
        -------
        ParameterHistory or None
            The body's parameters, or ``None`` when they are not available
            (the body is not propagated on that leg, or its state is not kept).
        """
        from scarabaeus.environment.ParameterHistory import ParameterHistory

        if self._is_multi_leg():
            record = self._leg_records(sid)[idx_leg]
            if record is self._legs[idx_leg]:
                return self.parameter_history(idx_leg)
            if record is None:
                return None
            # Another body of the leg: from the leg's propagated state, cached as parameter_history is
            cache = self.__dict__.setdefault("_parameter_history_cache", {})
            key = ("body", int(sid), idx_leg)
            if key not in cache:
                seq = getattr(self, "_seq", None)
                state = None if seq is None else seq.segment_states.get(record["key"])
                cache[key] = None if state is None else ParameterHistory.from_state(
                    state, record["epoch_leg"], int(sid), getattr(self._legs[idx_leg]["body"], "spice_id", None)
                )
            return cache[key]
        if sid == getattr(self._body, "spice_id", None):
            return self.parameter_history()
        if self._state_array is not None:
            cache = self.__dict__.setdefault("_parameter_history_cache", {})
            key = ("body", int(sid), None)
            if key not in cache:
                cache[key] = ParameterHistory.from_state(
                    self._state_array.state, self._state_array.epoch, sid, getattr(self._body, "spice_id", None)
                )
            return cache[key]
        return None

    def _build_parameter_history(self, idx_leg):
        """Build :meth:`parameter_history` for ``idx_leg`` from the propagated state."""
        from scarabaeus.environment.ParameterHistory import ParameterHistory

        # Multi-leg: each leg's parameters come from that leg's propagated state
        # in the mission sequence
        if self._is_multi_leg():
            n_legs = len(self._legs)
            if idx_leg is None:
                raise ValueError(
                    f"This trajectory has {n_legs} legs, each with its own parameter "
                    f"values; pass idx_leg (0 to {n_legs - 1})."
                )
            if not 0 <= idx_leg < n_legs:
                raise IndexError(f"idx_leg {idx_leg} is out of range for {n_legs} legs.")
            leg = self._legs[idx_leg]
            # No sequence (or no stored state for this leg): nothing to read from
            seq = getattr(self, "_seq", None)
            state = None if seq is None else seq.segment_states.get(leg.get("key"))
            if state is None:
                return None
            own = getattr(leg["body"], "spice_id", None)
            return ParameterHistory.from_state(state, leg["epoch_leg"], own, own)

        # Single arc: only available when built from (and still holding) a state array
        if idx_leg not in (None, 0):
            raise IndexError(f"idx_leg {idx_leg} is out of range for a single-arc trajectory.")
        if self._state_array is None or not self._from_state_array:
            return None
        own = getattr(self._body, "spice_id", None)
        return ParameterHistory.from_state(self._state_array.state, self._state_array.epoch, own, own)

    @property
    def state_definition(self) -> dict:
        """
        The definition of the trajectory's state vector. This describes the structure
        of the estimated state, specifying:

        * Which variables are included in the state (e.g., position, velocity, parameters).
        * Whether they are dynamic or static.
        * Their associated reference objects (e.g., spacecraft, ground stations).
        """
        return self._state_definition

    @property
    def sequence_definition(self) -> MissionSequence:
        """
        The mission sequence definition governing the trajectory's structure. This property is used when
        the trajectory consists of multiple segments (legs), where different state definitions or
        models are required for each segment.
        It is typically used for:

        * Handling maneuvers (e.g., impulsive burns).
        * Multi-phase missions with different dynamical regimes.
        * Modeling spacecraft transitions between different reference frames.
        """
        return self._sequence_definition

    @property
    def offset(self) -> ArrayWUnits:
        """
        A fixed position offset for coordinate transformations.
        """
        return self._offset

    @property
    def STMs(self) -> list | None:
        """
        The state transition matrices (STMs) associated with the trajectory.
        """
        return self._STMs

    @property
    def use_saved_stms(self) -> bool:
        """
        When ``True``, :meth:`get_STMs` reads STMs from the saved ``_stms.json``
        sidecar instead of the in-memory ``STMs`` list.
        """
        return self._use_saved_stms

    @use_saved_stms.setter
    def use_saved_stms(self, value: bool) -> None:
        self._use_saved_stms = bool(value)

    @property
    def propagator_settings_dict(self) -> dict | None:
        """
        The dictionary of propagator settings for numerical integration.
        """
        return self._propagator_settings_dict

    @property
    def STMs_timestamp(self) -> List | None:
        """
        The epochs at which each STM was generated. Must correspond
        one-to-one with the `STMs` list.
        """
        return self._STMs_timestamp

    @property
    def spk_path(self) -> str | None:
        """
        The filepath for the Trajectory's associated SPK file.
        Returns ``None`` if no file exists.
        """
        return self._spk_path

    # endregion Properties #
    # ----------------------#

    # ----------------#
    # region Methods  #
    # ----------------#
    @staticmethod
    def _normalize_stms(stms):
        """
        Normalize attached STMs into a list of ``(n, n)`` ``numpy`` arrays so the
        STM JSON sidecar can be written (``SpiceManager._prepare_stm_data``).

        Accepts: an ``(N, n, n)`` array, an ``(N, n*n)`` flattened time series,
        a single ``(n, n)`` matrix, a list of ``ArrayWFrame`` / ``ndarray`` /
        flattened vectors, or one ``ArrayWFrame`` / ``ArrayWUnits`` holding
        the whole series (``Propagator.STM``). A structured history
        (``Propagator.structured_STM``) is rebuilt in full, n*n numbers per
        epoch; in a list, one leg's structured history is kept whole, as a
        leg's block of matrices is. Returns ``None`` if no STMs are present.
        """
        if stms is None:
            return None

        # A structured history (Propagator.structured_STM) is rebuilt, one
        # matrix per epoch
        if Trajectory.is_structured_stm(stms):
            stms = Trajectory.structured_stm_history(stms)

        # A whole-series container (Propagator.STM) has no __iter__, so Python
        # would iterate it through __getitem__ until its (n, n) unit grid runs
        # out, keeping only the first n epochs. Read its values instead.
        if hasattr(stms, "quantity"):
            stms = stms.quantity
        if hasattr(stms, "values") and hasattr(stms, "units"):
            stms = stms.values

        # Try a homogeneous numeric array first.
        try:
            arr = _np.asarray(stms, dtype=float)
        except Exception:
            arr = None

        if arr is not None and arr.dtype != object:
            if arr.ndim == 3:
                return [arr[i] for i in range(arr.shape[0])]
            if arr.ndim == 2:
                rows, cols = arr.shape
                n = int(round(cols**0.5))
                # (N, n*n) flattened series vs a single (n, n) matrix
                if rows != cols and n * n == cols:
                    return [arr[i].reshape(n, n) for i in range(rows)]
                return [arr]
            if arr.ndim == 1:
                n = int(round(arr.size**0.5))
                return [arr.reshape(n, n)]

        # Heterogeneous: iterate element-wise (e.g. list of ArrayWFrame).
        out = []
        for M in stms:
            # A leg's structured history stays whole, as a leg's block does:
            # the sidecar writer stores it factored
            if Trajectory.is_structured_stm(M):
                out.append(M)
                continue
            v = _np.asarray(
                M.quantity.values if hasattr(M, "quantity") else M, dtype=float
            )
            if v.ndim == 1:
                n = int(round(v.size**0.5))
                v = v.reshape(n, n)
            out.append(v)
        return out or None

    def _stm_units_dict(self):
        """
        Best-effort extraction of the STM units as a serializable dict
        (``Units.to_dict()``), or ``None`` when the attached STMs carry no unit
        information.

        Prefers units captured by :meth:`add_STMs`, then falls back to
        inspecting an ``ArrayWFrame`` STM container supplied at construction.
        The STM frame is written separately (as the trajectory ``reference_frame``)
        by :meth:`SpiceManager._prepare_stm_data`.

        Returns
        -------
        dict or None
            The STM units serialized via ``Units.to_dict()``, or ``None`` when no
            unit information is available.
        """
        units = getattr(self, "_STM_units", None)
        if units is None:
            stms = self._STMs
            if isinstance(stms, list) and stms and self.is_structured_stm(stms[0]):
                stms = stms[0]
            if self.is_structured_stm(stms):
                units = stms["units"]
            elif hasattr(stms, "quantity"):
                units = getattr(stms.quantity, "units", None)
            elif isinstance(stms, list) and stms and hasattr(stms[0], "quantity"):
                units = getattr(stms[0].quantity, "units", None)
        if isinstance(units, list):
            units = units[0] if units else None
        return units.to_dict() if hasattr(units, "to_dict") else None

    def write_to_spk(
        self,
        spk_path: str,
        stm_format: str = "json",
        sidecar_format: str = "json",
        append_if_exists: bool = True,
        write_stms: bool = True,
        per_body_spk: bool = None,
    ) -> None:
        """
        Write the trajectory to disk as a SPICE SPK file plus JSON sidecars.

        The ``.bsp`` file contains the position/velocity time-series (SPICE type-13
        Hermite segments). See Notes section for information on additional data
        that cannot be embedded in an SPK.

        Parameters
        ----------
        spk_path : str
            Destination file path.  Must end with ``.bsp``.
        stm_format : {"json", "pickle"}, optional
            On-disk format for the STM sidecar. ``"json"`` (default) writes a
            human-readable ``_stms.json``; ``"pickle"`` writes a compact binary
            ``_stms.pkl`` (lighter on disk for large STM histories). Either is
            read back transparently by :meth:`get_STMs`.
        sidecar_format : {"json", "pickle"}, optional
            On-disk format for the parameters / settings / mass-profile sidecars.
            ``"json"`` (default) writes ``*_parameters.json`` etc.; ``"pickle"``
            writes ``*_parameters.pkl`` etc. (same content, binary). The
            parameters file is read back by :meth:`ParameterHistory.read`, the
            others by the ``SpiceManager`` getters.
        append_if_exists : bool, optional
            If the given spk_path already exists:
                - ``True``: append the trajectory segment to that file.
                - ``False``: delete the existing file and write a new one in its place.

            Defaults to ``True``.
        write_stms : bool, optional
            Whether to write the STM sidecar at all. It is by far the largest
            artifact a trajectory produces — one matrix per output epoch,
            growing with the square of the state size — so a run that only
            wants the state history can skip it entirely. Defaults to ``True``.
            The STMs held in memory are unaffected; only the file is skipped,
            so anything reading them back later (``use_saved_stms``) needs it.
        per_body_spk : bool, optional
            When the trajectory holds several bodies, write **one SPK per body**
            — ``mission_EARTH.bsp``, ``mission_ORBITER.bsp`` — instead of a
            single file carrying one segment per body. Each file then owns its
            sidecars, which is what a downstream tool expecting one body per
            kernel wants. Defaults to :attr:`per_body_spk`, i.e. ``False``:
            one file with a segment per body. Ignored for a single body.

        Raises
        ------
        ValueError
            If ``spk_path`` does not end with ``.bsp``.
        UserWarning
            If this ``Trajectory`` already has an associated SPK at a different path.

        Notes
        -----
        The written SPK is furnished. SPICE resolves each epoch from the
        last-loaded kernel that covers it, so within its time span this file
        shadows any SPK loaded earlier for the same body (a reconstructed
        mission ephemeris, for instance). Unload it, or write it to a path you
        can unload, if those earlier kernels must stay in effect.

        Additional data that cannot be embedded in an SPK
        segment is written as plain-text JSON files with the same base path:

        * ``<spk_path base>_parameters.json`` — the trajectory's parameters,
          one arc per leg (:meth:`parameter_history`), written by
          :meth:`ParameterHistory.write` (file format version 2). Written when
          at least one arc has a parameter. With several bodies in one file
          each body's file is named after it (see :attr:`per_body_spk`).
        * ``<spk_path base>_settings.json``   — propagator settings dictionary
          (written when :attr:`propagator_settings_dict` is not ``None``).
        * ``<spk_path base>_mass_profile.json`` — spacecraft mass polynomial
          (written when a ``mass_profile`` was passed at construction time).
        * ``<spk_path base>_stms.json``        — state transition matrices
          (written when STMs are attached and ``write_stms`` is ``True``).

        Each sidecar is created only when the corresponding data is present.
        All files share the same directory and path prefix as the ``.bsp``.

        Examples
        --------
        .. code-block:: python

            traj.write_to_spk("/output/mission.bsp")
            # Produces: mission.bsp,
            #           mission_parameters.json  (if it has parameters)
            #           mission_settings.json    (if propagator settings exist)
        """
        # ensure path ends with .bsp
        if not spk_path.endswith(".bsp"):
            raise ValueError("SPK path must end with .bsp extension.")

        # save path to trajectory
        if append_if_exists:
            if self._spk_path is None:
                # no associated SPK -> save to trajectory
                self._spk_path = spk_path
            else:
                # previously existing SPK path -> warn that it's being lost
                raise UserWarning(
                    f"An associated SPK file for this Trajectory already exists at:\n"
                    f"{self._spk_path}\nThe file will not be overwritten, but it "
                    f"will no longer be associated with this Trajectory. Now using:\n"
                    f"{spk_path}"
                )
        else:  # append_if_exists = False
            self._spk_path = spk_path
            # delete existing file on disk if it exists
            existing = Path(spk_path)
            if existing.exists():
                existing.unlink()

        if per_body_spk is None:
            per_body_spk = self.per_body_spk

        # write to SPK depending on construction
        if self._from_state_array:
            # constructed from a state array
            is_single_body = len(self._body_map) == 1

            for sid, info in self._body_map.items():
                b = info["body"]
                (bpos_vals, _), (bvel_vals, _) = info["pos"], info["vel"]

                # One body per file, or one file with a segment per body. Either
                # way each body needs its own sidecar stem: they all write
                # ``_parameters.json``, so a shared stem loses every body but
                # the last.
                if is_single_body:
                    body_spk_path = spk_path
                    body_sidecar_name = None
                elif per_body_spk:
                    body_spk_path = self._body_tagged_path(spk_path, b)
                    body_sidecar_name = None
                else:
                    body_spk_path = spk_path
                    body_sidecar_name = self._body_tagged_path(spk_path, b)

                spk_segid = self._seg_id(body_spk_path)
                state_spice = self._state_spice_from_pv(bpos_vals, bvel_vals)

                # This body's parameters, written by ParameterHistory, not SPICE
                self._write_parameter_file(
                    body_sidecar_name or body_spk_path,
                    [(
                        sid,
                        SpiceManager.name_to_ID(self._origin),
                        self._ref_frame,
                        self._body_parameter_history(sid),
                    )],
                    sidecar_format,
                )

                # Metadata only once (primary)
                # TDB epochs once
                epochs_TDB_list = self._epochs_tdb_list(self._epoch)

                primary_sid, primary_info = next(iter(self._body_map.items()))

                is_primary = sid == primary_sid
                # A structured history is written factored
                stms_json = (
                    (
                        self._STMs
                        if self.is_structured_stm(self._STMs)
                        else self._normalize_stms(self._STMs)
                    )
                    if (is_primary and write_stms)
                    else None
                )
                prop_settings = self._propagator_settings_dict if is_primary else None
                mass_prof = self._mass_profile if is_primary else None

                SpiceManager.write_spk_segment_type13(
                    SPK_name=body_spk_path,
                    SPK_SEG_ID=spk_segid,
                    body=b,
                    origin_ID=SpiceManager.name_to_ID(self._origin),
                    ref_frame=self._ref_frame,
                    epochs_TDB=epochs_TDB_list,
                    degree_poly=self._degree_poly,
                    state_SPICE=state_spice,
                    state_definition=self._state_definition,
                    sequence_definition=self._sequence_definition,
                    leg_data=None,
                    STMs_JSON=stms_json,
                    STM_units=self._stm_units_dict() if is_primary else None,
                    propagator_settings=prop_settings,
                    mass_profile=mass_prof,
                    stm_format=stm_format,
                    sidecar_format=sidecar_format,
                )

        else:
            # constructed from a scenario: every propagated body's legs, the
            # primary bodies' first
            all_legs = self._legs + self._secondary_legs
            body_ids = {leg["body"].spice_id for leg in all_legs}
            is_single_body = len(body_ids) == 1

            # write files depending on how many bodies
            match is_single_body:
                case True:
                    # Single-body sequence: one SPK
                    spk_segid = self._seg_id(spk_path)

                    self._write_segments_only(spk_path, spk_segid, self._legs)

                    self._write_leg_parameter_file(spk_path, self._legs, sidecar_format)

                    # Write JSON once (all metadata)
                    self._write_metadata_only_json(
                        spk_name=spk_path,
                        body_legs=self._legs,
                        stms_json=self._STMs if write_stms else None,
                        settings_json=self._propagator_settings_dict,
                        mass_prof=self._mass_profile,
                        seq=self._seq,
                        stm_format=stm_format,
                        sidecar_format=sidecar_format,
                    )
                case False:
                    # Multi-body sequence: group the legs by body
                    legs_by_body = {}
                    for leg in all_legs:
                        sid = leg["body"].spice_id
                        legs_by_body.setdefault(sid, []).append(leg)

                    for sid, body_legs in legs_by_body.items():
                        b = body_legs[0]["body"]

                        # As for a state array: one file per body, or one file
                        # with a segment per body. Either way each body gets
                        # its own parameters sidecar stem, so they don't
                        # overwrite each other.
                        if per_body_spk:
                            body_spk_path = self._body_tagged_path(spk_path, b)
                            body_sidecar_name = None
                        else:
                            body_spk_path = spk_path
                            body_sidecar_name = self._body_tagged_path(spk_path, b)

                        spk_segid = self._seg_id(body_spk_path)
                        self._write_segments_only(body_spk_path, spk_segid, body_legs)

                        # This body's parameters, one arc per leg
                        self._write_leg_parameter_file(
                            body_sidecar_name or body_spk_path, body_legs, sidecar_format
                        )

                        # STMs, settings and mass profile go with the primary
                        # body only (the body of the first leg)
                        is_primary = sid == self._legs[0]["body"].spice_id
                        stms_json = self._STMs if (is_primary and write_stms) else None
                        settings_json = (
                            self._propagator_settings_dict if is_primary else None
                        )
                        mass_prof = self._mass_profile if is_primary else None

                        if any(
                            v is not None
                            for v in (stms_json, settings_json, mass_prof)
                        ):
                            self._write_metadata_only_json(
                                spk_name=body_spk_path,
                                body_legs=body_legs,
                                stms_json=stms_json,
                                settings_json=settings_json,
                                mass_prof=mass_prof,
                                seq=self._seq,
                                stm_format=stm_format,
                                sidecar_format=sidecar_format,
                            )

    @staticmethod
    def _write_parameter_file(stem, arcs: list, sidecar_format: str = "json") -> str | None:
        """
        Write ``<stem>_parameters.json`` (or ``.pkl``) beside the SPK.

        Parameters
        ----------
        stem : str
            The SPK path, or the path without extension; a ``.bsp`` extension
            is dropped.
        arcs : list of tuple
            ``(body_ID, origin_ID, frame, ParameterHistory)`` per arc. Arcs
            with no parameters are left out.
        sidecar_format : str, optional
            ``"json"`` or ``"pickle"``. Defaults to ``"json"``.

        Returns
        -------
        str or None
            The path written, or ``None`` when no arc has a parameter (nothing
            is written).
        """
        arcs = [arc for arc in arcs if arc[3] is not None and len(arc[3])]
        if not arcs:
            return None
        base = os.path.splitext(str(stem))[0] if str(stem).endswith(".bsp") else str(stem)
        return ParameterHistory.write(base + "_parameters", arcs, sidecar_format)

    def _write_leg_parameter_file(
        self, stem, body_legs: list, sidecar_format: str = "json"
    ) -> str | None:
        """
        Write the parameter file of a multi-leg trajectory, one arc per leg in
        ``body_legs`` (see :meth:`_write_parameter_file`).

        A primary body's leg reads :meth:`parameter_history`; another
        propagated body's leg reads its parameters from that leg's propagated
        state.
        """
        arcs = []
        for leg in body_legs:
            k = next((i for i, l in enumerate(self._legs) if l is leg), None)
            if k is not None:
                history = self.parameter_history(k)
            else:
                # Another body of the leg: the leg is the primary record's with its sequence index
                k = next((i for i, l in enumerate(self._legs) if l["seq_idx"] == leg["seq_idx"]), None)
                history = None if k is None else self._body_parameter_history(leg["body"].spice_id, k)
            arcs.append((
                leg["body"].spice_id, leg["origin"].spice_id, leg["frame"], history,
            ))
        return self._write_parameter_file(stem, arcs, sidecar_format)

    def _write_segments_only(self, spk_name, spk_segid, body_legs):
        SpiceManager.unload_kernel_from_pool(spk_name)
        # Append all segments
        for leg in body_legs:
            epochs_tdb = self._ensure_tdb_list(leg["epoch_leg"])
            state_spice = self._state_spice_from_awf(leg["pos_awf"], leg["vel_awf"])

            # No JSON here (parameters/STM/settings/mass profile deferred)
            SpiceManager.write_spk_segment_type13(
                SPK_name=spk_name,
                SPK_SEG_ID=spk_segid,
                body=leg["body"],
                origin_ID=leg["origin"].spice_id,
                ref_frame=leg["frame"],
                epochs_TDB=epochs_tdb,
                degree_poly=self._degree_poly,
                state_SPICE=state_spice,
                # STMs_JSON=None,
                state_definition=self._state_definition,
                sequence_definition=self._sequence_definition,
                leg_data=None,
                propagator_settings=None,
                mass_profile=None,
            )

    def _write_metadata_only_json(
        self,
        spk_name: str,
        body_legs: list,
        stms_json: dict,
        settings_json: dict,
        mass_prof: dict,
        seq,
        stm_format: str = "json",
        sidecar_format: str = "json",
    ):
        """
        Write SPK metadata to a JSON file for the given spacecraft legs.

        This method constructs leg-specific data and writes comprehensive metadata about
        the trajectory, including epochs, reference frames, propagation settings, and
        mass profiles, to a JSON file via the SpiceManager.

        Parameters
        ----------
        spk_name : str
            The name of the SPK (Spacecraft and Planet Kernel) file.
        body_legs : list
            A list of dictionaries containing leg information, where each
            dictionary includes 'body', 'origin', and 'frame' keys. If empty, the method
            returns early without writing metadata.
        stms_json : dict
            JSON-formatted State Transition Matrices (STMs).
        settings_json : dict
            JSON-formatted propagator settings.
        mass_prof : dict
            Mass profile data for the spacecraft.
        seq : ScenarioSetup
            The propagated sequence; its global epoch span is written.
        stm_format : str, optional
            ``"json"`` or ``"pickle"`` for the STM sidecar. Defaults to ``"json"``.
        sidecar_format : str, optional
            ``"json"`` or ``"pickle"`` for the other sidecars. Defaults to ``"json"``.

        Returns
        -------
        None
            Returns early without writing if body_legs is empty.

        Notes
        -----
        - Uses the first leg's frame, origin, and body as top-level metadata.
        - Leg-specific frame, origin, and body information is stored separately in leg_data.
        - Epochs are derived from the global sequence span (already in TDB format).
        """
        if not body_legs:
            return

        leg_data = self._build_leg_data_map(body_legs)

        # For JSON, we just need a time reference. Use the global sequence span (already TDB).
        epochs_tdb_global = seq.total_epochsTDB.times.values.tolist()

        # Use the first leg's frame/origin/body for top-level metadata.
        # (Leg-specific frame/origin/body live in leg_data["by_seq_idx"].)
        first = body_legs[0]

        SpiceManager.write_spk_metadata_json(
            SPK_name=spk_name,
            body=first["body"],
            origin_ID=first["origin"].spice_id,
            ref_frame=first["frame"],
            epochs_TDB=epochs_tdb_global,
            degree_poly=self._degree_poly,
            STMs_JSON=self._normalize_stms(stms_json),
            STM_units=self._stm_units_dict(),
            state_definition=self._state_definition,
            sequence_definition=self._sequence_definition,
            leg_data=leg_data,
            propagator_settings=settings_json,
            mass_profile=mass_prof,
            stm_format=stm_format,
            sidecar_format=sidecar_format,
        )

    def _ensure_tdb_list(self, epoch_array):
        if epoch_array.system != "TDB":
            epoch_array = copy.deepcopy(epoch_array).to(sys="TDB")
        return epoch_array.times.values.tolist()

    def _seg_id(self, spk_name: str) -> str:
        return f"SEGID_{hashlib.sha1(spk_name.encode()).hexdigest()[:10]}"

    def _epochs_tdb_list(self, epoch_array):
        """Return epochs as a python list in TDB."""
        if epoch_array.system != "TDB":
            epoch_array = copy.deepcopy(epoch_array).to(sys="TDB")
        return epoch_array.times.values.tolist()

    def _state_spice_from_pv(self, pos_vals, vel_vals) -> list:
        """pos_vals, vel_vals assumed (N,3) arrays -> list of N 6-vectors."""
        return np.concatenate((pos_vals, vel_vals), axis=1).tolist()

    def _state_spice_from_awf(self, pos_awf, vel_awf) -> list:
        pos_awu = pos_awf.quantity
        vel_awu = vel_awf.quantity
        return np.concatenate((pos_awu.values, vel_awu.values), axis=1).tolist()

    # Build leg_data as mapping keyed by sequence index
    def _build_leg_data_map(self, legs_subset):
        """
        Return leg_data in a robust form:
        leg_data["by_seq_idx"][seq_idx] = {body_ID, origin_ID, reference_frame}
        """
        by_seq = {}
        for leg in legs_subset:
            by_seq[leg["seq_idx"]] = dict(
                body_ID=leg["body"].spice_id,
                origin_ID=leg["origin"].spice_id,
                reference_frame=leg["frame"].name,
            )
        return {"by_seq_idx": by_seq}

    @staticmethod
    def _propagated_bodies(state) -> dict:
        """
        The bodies a propagated leg state holds a trajectory for.

        Parameters
        ----------
        state : list or None
            ``(name, size, estimation, dynamics, owner, value)`` tuples, as in
            :attr:`StateArray.state`, or ``None``.

        Returns
        -------
        dict
            SPICE ID to ``(body, position, velocity)`` for each spacecraft or
            celestial body with both a position and a velocity, in state
            order; its first of each is taken. Empty for ``None``.
        """
        found = {}
        for name, _, _, _, owner, value in state or ():
            if name not in ("position", "velocity"):
                continue
            if not isinstance(owner, (CelestialBody, Spacecraft)):
                continue
            entry = found.setdefault(owner.spice_id, {"body": owner})
            entry.setdefault(name, value)
        return {
            sid: (entry["body"], entry["position"], entry["velocity"])
            for sid, entry in found.items()
            if "position" in entry and "velocity" in entry
        }

    def _extract_body_parameters_from_state(self, state_array, target_body):
        """
        Collect the parameters from `state_array` that `target_body`'s
        trajectory carries: its own and, when it is the trajectory's own body,
        those whose owner is not propagated (a ground station's range bias,
        say). The selection is :meth:`StateDefinition.parameter_entries`, the
        same one :meth:`parameter_history` and the parameter sidecar use, so
        columns and names cannot drift.

        Parameters of a single body need not share units. A spacecraft solving
        for both a delta-v (km/s) and a maneuver-epoch correction (sec) is
        ordinary, as is FiniteBurn's dimensionless ``k_thrust`` alongside the
        angular ``dRA``/``dDEC``. The values are still returned stacked, so
        every existing consumer keeps its shape, and the per-parameter units
        are reported separately for the sidecar to record.

        Returns
        -------
        tuple
            ``(stacked, blocks)`` where ``stacked`` is an
            :class:`ArrayWUnits` of shape ``(n_epochs, total_dim)`` and
            ``blocks`` is a list of ``(name, dim, units)`` describing each
            parameter in column order. ``stacked`` carries the shared units
            when every parameter agrees, and is left dimensionless when they
            do not — mislabelling the whole block with whichever unit came
            first would be worse. In that case ``blocks`` is the only faithful
            record of units; it backs :attr:`parameter_units`.

            ``(None, None)`` when the body has no parameters.
        """
        if state_array is None or target_body is None:
            return None, None

        epoch_size = state_array.epoch.size
        if epoch_size <= 0:
            return None, None

        values_map = state_array.values_array
        param_blocks = []
        param_meta = []
        target_sid = getattr(target_body, "spice_id", None)

        for name, size, _, dyn_type, owner in StateDefinition.parameter_entries(
            state_array.state_definition, target_sid, getattr(getattr(self, "_body", None), "spice_id", None)
        ):
            key = (name, getattr(owner, "spice_id", None))
            if key not in values_map:
                continue

            vals, units = values_map[key]
            vals = np.atleast_1d(vals)

            if dyn_type == "static":
                if vals.size != size:
                    raise ValueError(
                        f"Static parameter '{name}' for body {owner} must have size {size}, got {vals.size}."
                    )
                vals = np.tile(vals, (epoch_size, 1))
            elif dyn_type == "dynamic":
                if vals.shape[0] != epoch_size:
                    raise ValueError(
                        f"Dynamic parameter '{name}' for body {owner} has length {vals.shape[0]}, "
                        f"but epoch size is {epoch_size}."
                    )
                if vals.ndim == 1:
                    vals = vals.reshape(epoch_size, 1)
            else:
                raise ValueError(
                    f"Unknown dynamics type '{dyn_type}' for parameter '{name}'."
                )

            param_blocks.append(vals)
            param_meta.append((name, int(vals.shape[1]), units))

        if not param_blocks:
            return None, None

        stacked = np.hstack(param_blocks)

        # Shared units let the stacked array stay fully self-describing, which
        # is the common case and what the legacy sidecar fields encode. When
        # they differ there is no single honest label for the whole block, so
        # the stacked array is left unitless and `param_meta` carries the truth.
        first_units = param_meta[0][2]
        uniform = all(u == first_units for _, _, u in param_meta)

        return ArrayWUnits(stacked, first_units if uniform else None), param_meta

    def get_STMs(
        self,
        epoch_input: EpochArray,
        origin_input=None,
        ref_frame_input=None,
        folder_path_override=None,
    ):
        """
        Retrieve the State Transition Matrix at a given epoch.

        Mirrors :meth:`get_state`'s disk-vs-memory behaviour for STMs. When
        :attr:`use_saved_stms` is ``True`` and an associated SPK exists, the STM
        is read (and interpolated if needed) from the saved ``_stms.json``
        sidecar via :meth:`SpiceManager.get_STMs`. Otherwise the in-memory STM
        nearest the requested epoch is returned.

        Parameters
        ----------
        epoch_input : EpochArray
            Scalar epoch at which to retrieve the STM.
        origin_input, ref_frame_input : optional
            Override origin / reference frame; default to the trajectory's own.
        folder_path_override : str or os.PathLike or iterable, optional
            Where to look for the STM sidecar: an SPK, a file, a folder, or an
            iterable of those — see :meth:`SpiceManager.sidecar_files`.
            Defaults to this trajectory's own SPK.

        Returns
        -------
        numpy.ndarray
            The ``(n, n)`` State Transition Matrix at the requested epoch.
        """
        origin = origin_input if origin_input else self.origin
        ref_frame = ref_frame_input if ref_frame_input else self.ref_frame
        body = self.body

        if epoch_input.system != "TDB":
            epoch_input = epoch_input.to(sys="TDB")
        epoch_et = epoch_input.times.values
        epoch_et = float(np.atleast_1d(epoch_et)[0])

        # Disk source: read from the saved _stms.json sidecar.
        if self._use_saved_stms:
            if folder_path_override is None and self._spk_path is not None:
                folder_path_override = os.path.abspath(self._spk_path)
            return SpiceManager.get_STMs(
                body,
                epoch_et,
                ref_frame,
                origin,
                folder_path_override=folder_path_override,
            )

        # Memory source: nearest stored STM to the requested epoch.
        if self._STMs is None:
            raise ValueError("No STMs are attached to this Trajectory.")
        if self.is_structured_stm(self._STMs):
            # Nearest stored epoch
            idx = int(np.argmin(np.abs(self._STMs["epochs"] - epoch_et)))
            return self.stm_at(self._STMs, idx)
        stms = self._normalize_stms(self._STMs)
        timestamps = self._STMs_timestamp
        if timestamps is None:
            # No timestamps: fall back to the first STM.
            return stms[0]
        ts = np.asarray([float(np.atleast_1d(t)[0]) for t in timestamps], dtype=float)
        idx = int(np.argmin(np.abs(ts - epoch_et)))
        return stms[idx]

    def get_state(
        self,
        epoch_input: EpochArray,
        origin_input=None,
        ref_frame_input=None,
        idx_leg_input=None,
        folder_path_override=None,
    ):
        """
        Retrieves the trajectory state at a specified epoch.

        Position and velocity are read from SPICE (the trajectory's SPK, or the
        SPICE pool for a bare trajectory), optionally in another frame and
        about another origin. A trajectory held in memory (samples, no SPK)
        answers only at its own sample epochs, as :meth:`get_states` does. The parameters come from the trajectory itself
        (:meth:`parameter_history`), and the propagator settings from the
        settings sidecar. For a multi-leg trajectory the leg covering the
        epoch answers, the later one at a node. :meth:`get_states` is the
        many-epoch form.

        Parameters
        ----------
        epoch_input : EpochArray
            The epoch at which to compute the state.

        origin_input : str, optional
            Custom origin for the state computation. Defaults to the trajectory's origin.

        ref_frame_input : str, optional
            Custom reference frame for the state computation. Defaults to the trajectory's
            reference frame.

        idx_leg_input : int, optional
            The index of the trajectory leg to retrieve if the trajectory is sequence-based.
            Defaults to ``None``, the leg covering the epoch.

        folder_path_override : str or os.PathLike or iterable, optional
            Where to look for the propagator-settings sidecar:
            an SPK, a file, a folder, or an iterable of those — see
            :meth:`SpiceManager.sidecar_files`. Defaults to ``None``, which
            uses this trajectory's own SPK.

        Returns
        -------
        state : dict
            The queried state, containing:

            * ``"position"`` : ArrayWUnits = The position vector. Expressed in units of kilometers.
            * ``"velocity"`` : ArrayWUnits = The velocity vector. Expressed in units of :math:`\\frac{km}{s}`
            * ``"epoch"`` : EpochArray = The requested epoch.
            * ``"ref_frame"``, ``"origin"`` = The frame and origin of the state.
            * ``"body"`` : str = The name of the body.
            * ``"parameters"`` : ParameterHistory = The trajectory's parameters
              at this epoch (:meth:`parameter_history` evaluated there), or
              ``None`` when it has none. Read from the trajectory itself, not
              from a file.
            * ``"state_definition"`` : dict = The state definition used.
            * ``"propagator_settings"`` : dict =  The settings used for propagation, if available.

        Raises
        ------
        ValueError
            If the trajectory is held in memory (no SPK) and the epoch is not
            one of its samples, or a leg is given for it.
        """
        # Resolve the settings sidecar: explicit override → this trajectory's
        # own SPK, which stands for the sidecars written beside it and then for
        # its folder → global fallback
        if folder_path_override is None and self._spk_path is not None:
            folder_path_override = os.path.abspath(self._spk_path)

        if epoch_input.system != "TDB":
            epoch_input = epoch_input.to(sys="TDB")
        epoch_to_spcmngr = float(np.atleast_1d(np.asarray(epoch_input.et, dtype=float))[0])

        # A sequence-built trajectory answers with the leg covering the epoch
        # (the later one at a node), unless a leg is given.
        leg_given = idx_leg_input
        body, origin, ref_frame = self.body, self.origin, self.ref_frame
        if self._is_multi_leg():
            if idx_leg_input is None:
                idx_leg_input = self._leg_index(epoch_to_spcmngr)
            leg = self._legs[idx_leg_input]
            body, origin, ref_frame = leg["body"], leg["origin"], leg["frame"]
        elif idx_leg_input is not None and getattr(self, "_legs", None) is not None:
            leg = self._legs[idx_leg_input]
            body = leg.get("body", body)
            origin = leg.get("origin", origin)
            ref_frame = leg.get("frame", ref_frame)
        # The settings sidecar is keyed by the trajectory's own origin and
        # frame; only the state is answered in the requested ones.
        native_origin, native_frame = origin, ref_frame
        origin = origin_input if origin_input else origin
        ref_frame = ref_frame_input if ref_frame_input else ref_frame

        state = self._reference_posvel(
            np.array([epoch_to_spcmngr]), ref_frame, origin, idx_leg_input, leg_given
        )[0]

        # Parameters from the trajectory's own state, at this epoch
        parameters_output = None
        if self._is_multi_leg() or idx_leg_input in (None, 0):
            history = self.parameter_history(idx_leg_input)
            if history is not None and len(history):
                parameters_output = history.at(
                    np.array([epoch_to_spcmngr]), degree=self._degree_poly
                )

        # Get settings if available
        settings_output = None
        if self._propagator_settings_dict is not None:
            if idx_leg_input is None:
                # Case: No specific leg input, retrieve general settings
                settings_output = SpiceManager.get_propagator_settings(
                    body.name,
                    native_frame,
                    native_origin,
                    folder_path_override=folder_path_override,
                )
            elif (
                idx_leg_input in self._propagator_settings_dict
                and self._propagator_settings_dict[idx_leg_input] is not None
            ):
                # Case: Specific leg input with valid settings
                settings_output = SpiceManager.get_propagator_settings(
                    body.name,
                    native_frame,
                    native_origin,
                    folder_path_override=folder_path_override,
                )

        position_output = ArrayWUnits(state[0:3], SpiceManager._spc_pos_units)
        velocity_output = ArrayWUnits(state[3:6], SpiceManager._spc_vel_units)

        # Extract state definition
        if idx_leg_input is None:
            state_def_output = self.state_definition
        else:
            idx_leg = 0 if idx_leg_input == 0 else 2 * idx_leg_input
            state_def_output = self.sequence_definition.models[idx_leg].state_definition

        # Return state as a dictionary
        return {
            "position": position_output,
            "velocity": velocity_output,
            "epoch": epoch_input,
            "ref_frame": ref_frame,
            "origin": origin,
            "body": body.name,
            "parameters": parameters_output,
            "state_definition": state_def_output,
            "propagator_settings": settings_output,
        }

    def _reference_posvel(self, ets, ref_frame, origin, idx_leg=None, leg_given=None, body=None) -> _np.ndarray:
        """
        Position and velocity of this trajectory's body, as :meth:`get_state`
        answers them, at many epochs: (N, 6), km and km/s.

        With ``body``, the same for another body the trajectory propagates (a
        second body of an estimated state), read the same way.

        A trajectory held in memory (no SPK) answers only at its own samples,
        as :meth:`get_states` does, not from the SPICE pool, which may hold
        another kernel for this body; any other reads SPICE
        (:meth:`_spk_states`). Each epoch is answered on its own, so one call
        for many epochs gives the numbers one call per epoch gives.

        Parameters
        ----------
        ets : array_like
            TDB seconds past J2000, shape (N,).
        ref_frame, origin
            Frame and origin of the states.
        idx_leg : int, optional
            The leg answering every epoch for SPICE; ``None``, each epoch's leg.
        leg_given : int, optional
            The leg the caller asked for, passed on to an in-memory trajectory
            (which refuses one).
        body : Body or int, optional
            The body, or its SPICE id. Defaults to ``None``, the trajectory's
            own (each leg's).

        Raises
        ------
        BodyNotPropagatedError
            If the trajectory does not propagate ``body`` (on an epoch's leg).
        """
        ets = _np.atleast_1d(_np.asarray(ets, dtype=float))
        # In memory: only its own samples, never the SPICE pool
        if self.spk_path is None and self._epoch is not None:
            _, pos, vel = self.get_states(
                EpochArray(ets, sys="TDB"), frame=ref_frame, origin=origin, idx_leg=leg_given, body=body,
            )
            return _np.hstack([
                _np.asarray(pos.quantity.values, dtype=float).reshape(-1, 3),
                _np.asarray(vel.quantity.values, dtype=float).reshape(-1, 3),
            ])
        # Otherwise from SPICE, all epochs at once
        return self._spk_states(ets, ref_frame, origin, idx_leg, body)

    @staticmethod
    def _body_key(body):
        """A body as it is matched: its SPICE id, or its name in lower case when given as text."""
        if isinstance(body, str):
            return body.lower()
        sid = getattr(body, "spice_id", body)
        return None if sid is None else int(sid)

    @staticmethod
    def _propagated_body(state_array, body):
        """
        ``body`` when ``state_array`` propagates it (holds its position and
        velocity), else ``None``.

        The body to build a trajectory of the state for: a propagator's
        primary body need not be propagated (a state of parameters only, or of
        other bodies), and a trajectory built for ``None`` takes the first
        body the state propagates.
        """
        if body is None:
            return None
        key = Trajectory._body_key(body)
        held = {entry[0] for entry in state_array.state if Trajectory._is_body(entry[4], key)}
        return body if {"position", "velocity"} <= held else None

    @staticmethod
    def _is_body(candidate, key) -> bool:
        """Whether ``candidate`` (a Body) is the body ``key`` (:meth:`_body_key`) names."""
        if isinstance(key, str):
            return str(getattr(candidate, "name", "")).lower() == key
        return getattr(candidate, "spice_id", None) == key

    def _leg_records(self, body=None) -> list:
        """
        Each leg's record of ``body``, multi-leg trajectories: the leg's own
        record when ``body`` is ``None`` or the leg's body; the leg's record in
        ``_secondary_legs`` for another body the leg propagates; ``None`` on a
        leg that does not propagate it.
        """
        if body is None:
            return list(self._legs)
        key = self._body_key(body)
        secondary = getattr(self, "_secondary_legs", None) or []
        records = []
        for leg in self._legs:
            if self._is_body(leg["body"], key):
                records.append(leg)
                continue
            records.append(next(
                (other for other in secondary
                 if other["seq_idx"] == leg["seq_idx"] and self._is_body(other["body"], key)),
                None,
            ))
        return records

    def _arc_body(self, body=None) -> tuple:
        """
        A single-arc trajectory's ``(body, position, velocity)`` for ``body``:
        its own (``None`` or its body) or another body of its state, with that
        body's stored samples as (N, 3) ArrayWUnits (``None`` for a bare
        trajectory, which has none).

        Raises
        ------
        BodyNotPropagatedError
            If the trajectory does not propagate ``body``.
        """
        if body is None or self._is_body(self._body, self._body_key(body)):
            return self._body, getattr(self, "_position", None), getattr(self, "_velocity", None)
        key = self._body_key(body)
        for info in (getattr(self, "_body_map", None) or {}).values():
            if self._is_body(info["body"], key):
                return info["body"], ArrayWUnits(*info["pos"]), ArrayWUnits(*info["vel"])
        raise Trajectory.BodyNotPropagatedError(
            f"This trajectory does not propagate {getattr(body, 'name', body)!r}; it holds "
            f"{[getattr(b, 'name', b) for b in self.bodies()]}."
        )

    def bodies(self) -> list:
        """
        The bodies this trajectory propagates, its own first.

        A trajectory built from a state array holds every body of the state
        with a position and a velocity; one built from a mission sequence
        every body any leg propagates, each leg's own body first. A bare
        trajectory holds its body.

        Returns
        -------
        list of Body
            One per body, in that order.
        """
        if self._is_multi_leg():
            found = {}
            for leg in self._legs + (getattr(self, "_secondary_legs", None) or []):
                found.setdefault(leg["body"].spice_id, leg["body"])
            return list(found.values())
        body_map = getattr(self, "_body_map", None) or {}
        others = [info["body"] for sid, info in body_map.items()
                  if sid != getattr(self._body, "spice_id", None)]
        return ([] if self._body is None else [self._body]) + others

    def propagates(self, body) -> bool:
        """
        Whether this trajectory propagates ``body`` (on at least one leg).

        Parameters
        ----------
        body : Body, int or str
            The body, its SPICE id or its name.

        Returns
        -------
        bool
        """
        key = self._body_key(body)
        return any(self._is_body(b, key) for b in self.bodies())

    def _is_multi_leg(self) -> bool:
        """True for a trajectory built from a mission sequence."""
        return getattr(self, "_legs", None) is not None and isinstance(self._body, _np.ndarray)

    def _leg_index(self, t: float) -> int:
        """
        The leg covering epoch ``t`` (TDB seconds).

        A node shared by two legs belongs to the later one: the state after
        the event, as in :class:`~scarabaeus.SolutionOD`. An epoch outside
        every leg goes to the leg with the nearest end.
        """
        bounds = [
            (float(et[0]), float(et[-1]))
            for et in (_np.asarray(leg["epoch_leg"].et, dtype=float) for leg in self._legs)
        ]
        for i in reversed(range(len(bounds))):
            if bounds[i][0] - 1e-6 <= t <= bounds[i][1] + 1e-6:
                return i
        return int(_np.argmin([min(abs(t0 - t), abs(t1 - t)) for t0, t1 in bounds]))

    def _spk_states(self, ets, frame, origin, idx_leg=None, body=None) -> _np.ndarray:
        """
        States at ``ets`` from SPICE, (N, 6) in km and km/s.

        SPICE answers from whatever kernels are loaded: the trajectory's SPK,
        or the SPICE pool for a bare trajectory. For a multi-leg trajectory
        each epoch is answered by its leg (:meth:`_leg_index`, or ``idx_leg``
        for all of them). At a node two segments cover the same epoch and
        SPICE alone would pick one, so a leg's own end epochs come from that
        leg's stored samples. ``body`` reads another body the trajectory
        propagates (each leg's record of it) instead of its own.
        """
        ets = _np.atleast_1d(_np.asarray(ets, dtype=float))
        # One segment set per body: SPICE answers every epoch directly
        if not self._is_multi_leg():
            return SpiceManager.get_states(self._arc_body(body)[0], ets, frame, origin).values

        # Assign each epoch to a leg, then query SPICE once per leg for its body
        legs = _np.array(
            [idx_leg if idx_leg is not None else self._leg_index(t) for t in ets]
        )
        records = self._leg_records(body)
        out = _np.empty((ets.size, 6))
        for i in _np.unique(legs):
            leg = records[int(i)]
            if leg is None:
                raise Trajectory.BodyNotPropagatedError(
                    f"Leg {int(i)} does not propagate {getattr(body, 'name', body)!r}."
                )
            rows = _np.flatnonzero(legs == i)
            out[rows] = SpiceManager.get_states(leg["body"], ets[rows], frame, origin).values

            # Overwrite this leg's first and last epochs with its own stored
            # sample, moved to the requested frame and origin, so a node gives
            # this leg's state rather than whichever segment SPICE picked
            leg_ets = _np.asarray(leg["epoch_leg"].et, dtype=float)
            for k in (0, leg_ets.size - 1):
                ends = rows[_np.abs(ets[rows] - leg_ets[k]) <= 1e-6]
                if ends.size == 0:
                    continue
                sample = _np.concatenate([
                    leg["pos_awf"].quantity.convert_to(SpiceManager._spc_pos_units).values[k],
                    leg["vel_awf"].quantity.convert_to(SpiceManager._spc_vel_units).values[k],
                ])
                out[ends] = SpiceManager.transform_states(
                    ets[ends], _np.tile(sample, (ends.size, 1)),
                    leg["origin"], leg["frame"], origin, frame,
                )
        return out

    def get_states(
        self, epochs: EpochArray = None, frame=None, origin=None, idx_leg=None, body=None
    ):
        """
        Position and velocity history in one frame and about one origin.

        Position and velocity are transformed together
        (:meth:`SpiceManager.transform_states`), so velocities in rotating
        frames include the frame rotation. :meth:`get_state` is the
        single-epoch form, with the parameters and propagator settings added.

        Where the states come from depends on the trajectory:

        * with an SPK (after :meth:`write_to_spk`), the SPK is queried;
        * a bare trajectory (no samples of its own) reads its body from the
          SPICE pool;
        * an in-memory trajectory (samples, no SPK) answers only at its own
          sample epochs, within 1e-6 s, and raises otherwise.

        Parameters
        ----------
        epochs : EpochArray or float or array of float, optional
            Epochs to evaluate; floats are TDB seconds past J2000. Defaults to
            ``None``, the stored samples.
        frame : Frame or str, optional
            Frame of the result. Defaults to the trajectory's frame (the first
            leg's for a multi-leg trajectory).
        origin : Body, str or int, optional
            Origin of the result. Defaults to the origin of ``frame`` when it
            has one, otherwise the trajectory's origin (the first leg's for a
            multi-leg trajectory).
        idx_leg : int, optional
            Multi-leg trajectories, with ``epochs``: answer every epoch from
            this leg. By default each epoch is answered by the leg covering it,
            and a node shared by two legs by the later one (the state after
            the event); with ``epochs=None`` the samples follow the same rule.
            (The :attr:`position` and :attr:`velocity` properties keep the
            samples as stored, which hold the earlier leg's state at a node.)
            Not accepted by an in-memory trajectory. Defaults to ``None``.
        body : Body, int or str, optional
            Another body the trajectory propagates (:meth:`bodies`: a second
            body of the state it was built from, or of a sequence's legs), or
            its SPICE id or name. Defaults to ``None``, the trajectory's own
            body (each leg's). With ``epochs=None``, a multi-leg trajectory
            gives that body's samples on the legs that propagate it.

        Returns
        -------
        epochs : EpochArray
            The epochs, shape (N,), TDB.
        position : ArrayWFrame
            Shape (N, 3), km, with ``frame`` and ``origin`` set.
        velocity : ArrayWFrame
            Shape (N, 3), km/s, with ``frame`` and ``origin`` set.

        Raises
        ------
        ValueError
            For an in-memory trajectory, if an epoch is not one of its sample
            epochs or ``idx_leg`` is given.
        BodyNotPropagatedError
            If the trajectory does not propagate ``body`` (at an epoch's leg).
        """
        src_frames = self.ref_frame
        src_origins = self.origin

        # Resolve the target frame and origin: explicit arguments first, then
        # the frame's own origin, then the trajectory's (first leg's) defaults
        if frame is None:
            frame = src_frames[0] if isinstance(src_frames, _np.ndarray) else src_frames
        if not isinstance(frame, Frame):
            frame = Frame(frame)
        if origin is None:
            origin = frame.origin
        if origin is None:
            origin = src_origins[0] if isinstance(src_origins, _np.ndarray) else src_origins
        if isinstance(origin, _np.integer):
            origin = int(origin)
        frame = frame.with_origin(None)  # the axes; the origin is set on the result

        km = SpiceManager._spc_pos_units
        kms = SpiceManager._spc_vel_units

        # No epochs: transform the stored samples, each from its own origin and
        # frame (these can differ per leg)
        if epochs is None:
            if self._is_multi_leg():
                ets, samples, src_origins, src_frames = self._leg_samples(body)
            else:
                _, position, velocity = self._arc_body(body)
                ets = _np.asarray(self.epoch.et, dtype=float).ravel()
                pos = _np.asarray(position.convert_to(km).values, dtype=float).reshape(-1, 3)
                vel = _np.asarray(velocity.convert_to(kms).values, dtype=float).reshape(-1, 3)
                samples = _np.hstack([pos, vel])
            states = SpiceManager.transform_states(
                ets, samples, src_origins, src_frames, origin, frame
            )
        elif self.spk_path is None and self._epoch is not None:
            # An in-memory trajectory answers only at its own samples; anywhere
            # else it would need an SPK (write_to_spk) to interpolate
            ets = SpiceManager._epochs_to_ets(epochs)
            all_ets, position, velocity = self.get_states(None, frame=frame, origin=origin, body=body)
            all_ets = _np.asarray(all_ets.et, dtype=float).ravel()
            # Nearest sample to each requested epoch (checking both neighbours
            # of the insertion point); anything farther than 1e-6 s is missing
            idx = _np.clip(_np.searchsorted(all_ets, ets), 0, all_ets.size - 1)
            prev = _np.clip(idx - 1, 0, all_ets.size - 1)
            idx = _np.where(_np.abs(all_ets[prev] - ets) < _np.abs(all_ets[idx] - ets), prev, idx)
            missing = _np.abs(all_ets[idx] - ets) > 1e-6
            if idx_leg is not None or _np.any(missing):
                raise ValueError(
                    "This trajectory has no SPK, so it answers only at its own sample "
                    "epochs (and without idx_leg): call write_to_spk(...) first, or use "
                    f"epochs=None. {int(_np.sum(missing))} of {ets.size} epochs are not samples."
                )
            states = _np.hstack([
                _np.asarray(position.quantity.values, dtype=float)[idx],
                _np.asarray(velocity.quantity.values, dtype=float)[idx],
            ])
        else:
            # A trajectory with an SPK reads it; a bare one (no samples) reads
            # its body from the SPICE pool
            ets = SpiceManager._epochs_to_ets(epochs)
            states = self._spk_states(ets, frame, origin, idx_leg, body)

        epoch_array = EpochArray(ets, sys="TDB")
        position = ArrayWFrame(ArrayWUnits(states[:, :3], km), frame, origin=origin)
        velocity = ArrayWFrame(ArrayWUnits(states[:, 3:], kms), frame, origin=origin)
        return epoch_array, position, velocity

    def _leg_samples(self, body=None) -> tuple:
        """
        Every leg's samples: ``(ets, states, origins, frames)``, with
        ``states`` of shape (N, 6) in km and km/s and one origin and frame
        per sample.

        A node shared by two legs appears once, as the later leg's sample
        (the state after the event), as in :meth:`_leg_index`. ``body``: that
        body's samples (:meth:`_leg_records`), on the legs that propagate it.
        """
        records = self._leg_records(body)
        if all(leg is None for leg in records):
            raise Trajectory.BodyNotPropagatedError(
                f"No leg propagates {getattr(body, 'name', body)!r}."
            )
        ets, states, origins, frames = [], [], [], []
        for k, leg in enumerate(records):
            if leg is None:
                continue
            leg_ets = _np.asarray(leg["epoch_leg"].et, dtype=float)
            # Drop each leg's last sample when the next leg has the body; that
            # leg's first sample stands in for the shared node
            last = k == len(records) - 1 or records[k + 1] is None
            keep = slice(None) if last else slice(None, -1)
            pos = _np.asarray(
                leg["pos_awf"].quantity.convert_to(SpiceManager._spc_pos_units).values, dtype=float
            )
            vel = _np.asarray(
                leg["vel_awf"].quantity.convert_to(SpiceManager._spc_vel_units).values, dtype=float
            )
            ets.append(leg_ets[keep])
            states.append(_np.hstack([pos, vel])[keep])
            n = leg_ets[keep].size
            origins += [leg["origin"]] * n
            frames += [leg["frame"]] * n
        return _np.concatenate(ets), _np.vstack(states), origins, frames

    def to(self, frame=None, origin=None) -> "Trajectory":
        """
        This trajectory in another frame and/or about another origin.

        Returns a new Trajectory; this one is unchanged. The epochs are this
        trajectory's own samples. Each sample's position and velocity are
        converted together (:meth:`SpiceManager.transform_states`), so a
        velocity in a frame that rotates relative to the old one includes the
        term from its position. Parameters are carried over as they are.

        Parameters
        ----------
        frame : Frame or str, optional
            The new frame. Defaults to the current one (the first leg's for a
            multi-leg trajectory).
        origin : Body, str or int, optional
            The new origin. Defaults to the origin of ``frame`` when it has
            one, otherwise the current one (the first leg's).

        Returns
        -------
        Trajectory
            The same samples in ``frame`` about ``origin``. For a multi-leg
            trajectory every leg is converted and kept, nodes included. It has
            no SPK until :meth:`write_to_spk` is called, and no STMs: those
            were computed in the old frame.

        Raises
        ------
        ValueError
            If the trajectory has no samples (a bare trajectory over the SPICE
            pool): query it with :meth:`get_states` instead.
        """
        if self._epoch is None:
            raise ValueError(
                "This trajectory has no samples of its own; use get_states(epochs, "
                "frame=, origin=) to read it from SPICE."
            )
        # Resolve the target frame and origin as get_states does
        src_frames, src_origins = self.ref_frame, self.origin
        if frame is None:
            frame = src_frames[0] if isinstance(src_frames, _np.ndarray) else src_frames
        frame = frame if isinstance(frame, Frame) else Frame(frame)
        if origin is None:
            origin = frame.origin
        if origin is None:
            origin = src_origins[0] if isinstance(src_origins, _np.ndarray) else src_origins
        origin_body = Trajectory._as_origin_body(origin)
        frame = frame.with_origin(None)  # a Trajectory keeps axes and origin apart

        if not self._is_multi_leg():
            # The parameters are carried over; the copy drops the state they come from
            self.parameter_history()
        # Shallow copy with its own parameter cache; the SPK and STMs belong to
        # the old frame, so they are not carried over
        new = copy.copy(self)
        new._parameter_history_cache = dict(self.__dict__.get("_parameter_history_cache", {}))
        new._spk_path = None
        new._STMs = None
        new._STMs_timestamp = None
        new._use_saved_stms = False

        # Multi-leg: convert every leg's full samples (nodes included), then
        # rebuild the stored sample arrays from the converted legs
        if self._is_multi_leg():
            converted = []
            for leg in self._legs + self._secondary_legs:
                ets = _np.asarray(leg["epoch_leg"].et, dtype=float)
                pos, vel = self._convert_samples(
                    ets, leg["pos_awf"].quantity, leg["vel_awf"].quantity,
                    leg["origin"], leg["frame"], origin_body, frame,
                )
                converted.append({
                    **leg,
                    "pos_awf": ArrayWFrame(pos, frame, origin=origin_body),
                    "vel_awf": ArrayWFrame(vel, frame, origin=origin_body),
                    "origin": origin_body,
                    "frame": frame,
                })
            new._legs = converted[:len(self._legs)]
            new._secondary_legs = converted[len(self._legs):]
            # Stored samples keep their layout: each later leg's first sample dropped
            n = [_np.asarray(leg["epoch_leg"].et).size - (k > 0) for k, leg in enumerate(self._legs)]
            new._origin = _np.full(sum(n), origin_body, dtype=object)
            new._ref_frame = _np.full(sum(n), frame, dtype=object)
            pos_blocks = [leg["pos_awf"].quantity.values[k > 0:] for k, leg in enumerate(new._legs)]
            vel_blocks = [leg["vel_awf"].quantity.values[k > 0:] for k, leg in enumerate(new._legs)]
            new._position = ArrayWUnits(_np.vstack(pos_blocks), new._legs[0]["pos_awf"].quantity.units)
            new._velocity = ArrayWUnits(_np.vstack(vel_blocks), new._legs[0]["vel_awf"].quantity.units)
            return new

        # Single arc: convert every body in the body map (the primary body's
        # samples are taken from it), or just the primary body when there is none
        ets = _np.asarray(self._epoch.et, dtype=float).ravel()
        if getattr(self, "_body_map", None):
            new._body_map = {}
            for sid, info in self._body_map.items():
                pos, vel = self._convert_samples(
                    ets, ArrayWUnits(*info["pos"]), ArrayWUnits(*info["vel"]),
                    src_origins, src_frames, origin_body, frame,
                )
                new._body_map[sid] = {
                    "body": info["body"],
                    "pos": (pos.values, pos.units),
                    "vel": (vel.values, vel.units),
                }
            primary = new._body_map[self._body.spice_id]
            new._position = ArrayWUnits(*primary["pos"])
            new._velocity = ArrayWUnits(*primary["vel"])
        else:
            new._position, new._velocity = self._convert_samples(
                ets, self._position, self._velocity, src_origins, src_frames, origin_body, frame,
            )
        new._origin = origin_body.name
        new._ref_frame = frame
        new._state_array = None
        return new

    @staticmethod
    def _convert_samples(
        ets, position, velocity, from_origin, from_frame, to_origin, to_frame
    ) -> tuple:
        """
        Position and velocity samples (:class:`~scarabaeus.ArrayWUnits`, (N, 3))
        converted together to ``to_frame`` about ``to_origin``; returned as
        ``(position, velocity)`` in their own units.
        """
        km, kms = SpiceManager._spc_pos_units, SpiceManager._spc_vel_units
        states = _np.hstack([
            _np.asarray(position.convert_to(km).values, dtype=float).reshape(-1, 3),
            _np.asarray(velocity.convert_to(kms).values, dtype=float).reshape(-1, 3),
        ])
        out = SpiceManager.transform_states(ets, states, from_origin, from_frame, to_origin, to_frame)
        return (
            ArrayWUnits(out[:, :3], km).convert_to(position.units),
            ArrayWUnits(out[:, 3:], kms).convert_to(velocity.units),
        )

    def __sub__(self, other: "Trajectory") -> "Trajectory":
        """
        This trajectory relative to another: ``a - b`` is the motion of
        ``a``'s body about ``b``'s, e.g. estimate minus truth for a state error.

        At this trajectory's samples, ``b`` is expressed in ``a``'s frame and
        about ``a``'s origin, and the two states are differenced, position
        and velocity together. ``b`` is read from its own samples when they
        are at the same epochs, otherwise with :meth:`get_states` at ``a``'s
        epochs (its SPK, or the SPICE pool for a bare trajectory). At a node
        of a multi-leg trajectory, both sides take the later leg's state.
        The result carries no parameters.

        Parameters
        ----------
        other : Trajectory
            The trajectory ``b`` to subtract.

        Returns
        -------
        Trajectory
            At ``a``'s epochs, in ``a``'s frame (the first leg's for a
            multi-leg trajectory), with ``b``'s body as the origin.

        Raises
        ------
        ValueError
            If ``b`` is held in memory (no SPK) and ``a``'s epochs are not
            among its samples, or either trajectory changes body between legs.
        """
        if not isinstance(other, Trajectory):
            return NotImplemented
        body_a, body_b = self._single_body(), other._single_body()

        ep, pos_a, vel_a = self.get_states()
        frame, origin = pos_a.frame, pos_a.origin
        ets_b = None if other.epoch is None else _np.asarray(other.epoch.et, dtype=float).ravel()
        if ets_b is not None and ets_b.shape == ep.et.shape and _np.allclose(ets_b, ep.et, rtol=0, atol=1e-6):
            _, pos_b, vel_b = other.get_states(frame=frame, origin=origin)
        else:
            _, pos_b, vel_b = other.get_states(ep, frame=frame, origin=origin)

        rel = Trajectory._relative_state_array(
            ep, body_b, body_a, frame.with_origin(None),
            pos_a.quantity.values - pos_b.quantity.values,
            vel_a.quantity.values - vel_b.quantity.values,
        )
        return Trajectory(state_array=rel, degree_poly=self._degree_poly)

    def _single_body(self) -> Body:
        """The body this trajectory follows; a multi-leg one must keep one body."""
        if not self._is_multi_leg():
            return self._body
        ids = {leg["body"].spice_id for leg in self._legs}
        if len(ids) > 1:
            raise ValueError(f"This trajectory changes body between legs ({sorted(ids)}).")
        return self._legs[0]["body"]

    def get_STM_JSON(
        self,
        epoch_input,
        origin_input=None,
        ref_frame_input=None,
        idx_leg_input=None,
        folder_path_override=None,
    ) -> dict:
        """
        Retrieves the state transition matrix (STM) at a specified epoch from JSON file.

        Queries SpiceManager to obtain the STM corresponding to a given epoch, considering
        optional reference frame and origin transformations.

        Parameters
        ----------
        epoch_input : EpochArray
            The epoch at which to retrieve the STM.

        origin_input : str, optional
            Custom origin for the STM retrieval. Defaults to the trajectory's origin.

        ref_frame_input : str, optional
            Custom reference frame for the STM retrieval. Default is the trajectory's reference frame.

        idx_leg_input : int, optional
            The index of the trajectory leg to retrieve if the trajectory is sequence-based.
            Defaults to ``None``.

        folder_path_override : str or os.PathLike or iterable, optional
            Where to look for the STM and propagator-settings sidecars: an SPK,
            a file, a folder, or an iterable of those — see
            :meth:`SpiceManager.sidecar_files`. Defaults to ``None``, which
            uses this trajectory's own SPK.

        Returns
        -------
        stm : dict
            The queried STM, containing:

            * ``"STM"`` : numpy.ndarray = The state transition matrix.
            * ``"epoch"`` : EpochArray = The requested epoch.
            * ``"state_definition"`` : dict = The state definition used.
            * ``"propagator_settings"`` : dict = The settings used for propagation, if available.
        """
        # Determine the origin and reference frame to use
        origin = origin_input if origin_input else self.origin
        ref_frame = ref_frame_input if ref_frame_input else self.ref_frame

        # Resolve the sidecars: explicit override → this trajectory's own SPK,
        # which stands for the sidecars written beside it and then for its
        # folder → global fallback
        if folder_path_override is None and self._spk_path is not None:
            folder_path_override = os.path.abspath(self._spk_path)

        # Get state transition matrices if available
        stm_output = None
        if self.STMs is not None:
            # SpiceManager.get_STMs takes a scalar TDB epoch, not a list.
            epoch_et = float(np.atleast_1d(epoch_input.times.values)[0])
            if idx_leg_input is None:
                # Case: No specific leg input, retrieve general STM
                stm_output = SpiceManager.get_STMs(
                    self.body.name, epoch_et, ref_frame, origin,
                    folder_path_override=folder_path_override,
                )
            elif idx_leg_input in self.STMs and self.STMs[idx_leg_input] is not None:
                # Case: Specific leg input with valid STM
                stm_output = SpiceManager.get_STMs(
                    self.body.name, epoch_et, ref_frame, origin,
                    folder_path_override=folder_path_override,
                )

        # Get settings if available
        settings_output = None
        if self._propagator_settings_dict is not None:
            if idx_leg_input is None:
                # Case: No specific leg input, retrieve general settings
                settings_output = SpiceManager.get_propagator_settings(
                    self.body.name,
                    ref_frame,
                    origin,
                    folder_path_override=folder_path_override,
                )
            elif (
                idx_leg_input in self._propagator_settings_dict
                and self._propagator_settings_dict[idx_leg_input] is not None
            ):
                # Case: Specific leg input with valid settings
                settings_output = SpiceManager.get_propagator_settings(
                    self.body.name,
                    ref_frame,
                    origin,
                    folder_path_override=folder_path_override,
                )

        # Extract state definition
        if idx_leg_input is None:
            state_def_output = self.state_definition
        else:
            idx_leg = 0 if idx_leg_input == 0 else 2 * idx_leg_input
            state_def_output = self.sequence_definition.models[idx_leg].state_definition

        # Return state as a dictionary
        return {
            "STM": stm_output,
            "epoch": epoch_input,
            "ref_frame": ref_frame,
            "origin": origin,
            "body": self.body.name,
            "state_definition": state_def_output,
            "propagator_settings": settings_output,
        }

    @staticmethod
    def _body_tagged_path(path: str, body) -> str:
        """
        ``<base>_<body>.bsp`` — a path or sidecar stem unique to one body.

        Used both to split a multi-body trajectory into one SPK per body and,
        when they do share a file, to keep their parameters sidecars apart:
        every body writes ``_parameters.json``, so a shared stem means the last
        body silently overwrites the others. Readers match a sidecar on the
        body id it records, not on the file name, so the tag is free.

        Parameters
        ----------
        path : str
            The base path, ending in ``.bsp``.
        body : Body
            The body to tag with.

        Returns
        -------
        str
            The tagged path.
        """
        base, ext = os.path.splitext(path)
        tag = str(getattr(body, "name", body) or "body")
        tag = "".join(c if (c.isalnum() or c in "-_") else "_" for c in tag)
        return f"{base}_{tag}{ext}"

    # ------------------------------------------------------------------#
    # Structured STM histories                                          #
    # ------------------------------------------------------------------#
    # A propagation with batch-grid parameters (piecewise Gauss-Markov,
    # piecewise polynomial) or static parameters stores its STM history
    # factored instead of as one n x n matrix per epoch (see
    # Propagator.structured_STM). The state splits into a core C, one group of
    # columns per batch (per node for a first-order polynomial), and the static
    # parameters no force reads, whose rows and columns are those of the
    # identity throughout and are not stored. A group's columns are zero in
    # the core rows before its window, integrated during it, and
    # Phi_CC(t) G_g after it, with G_g = Phi_CC(tau)^-1 Phi[C, g](tau) fixed
    # at the window's end tau; the group's own rows hold F_g = Phi[g, g](tau)
    # from then on. Each arc between batch boundaries therefore stores only
    # the square block W of the core and the groups active on it, and the
    # full matrix is rebuilt on demand by the helpers below; get_STM,
    # get_STM_sequence and get_stored_STM read either kind of history. The
    # record is a plain dict:
    #
    #   "structured_stm" : format version
    #   "n"              : full state size
    #   "epochs"         : (N,) output epochs, ascending
    #   "core"           : core indices into the full state
    #   "groups"         : the batch groups' index arrays, in window order
    #   "G", "G_cols"    : (n_core, c) exit gains, and the full-state columns
    #                      they fill, in the order the windows closed
    #   "F_rows", "F_cols", "F_vals" : entries of the frozen group blocks, in
    #                      the same order
    #   "arcs"           : per arc, "times" (M,) ascending node epochs, "W"
    #                      (M, m, m), "cols" (m,) full-state indices (the core
    #                      first), "G_done"/"F_done" (how much of the exit data
    #                      applies), "n_identity" (how many states are
    #                      neither integrated on the arc nor frozen), "out"
    #                      (i0, i1) output-index range and "out_nodes"
    #                      (i1 - i0,) the node of each output
    #   "W0"             : None, or the (n, n) initial matrix multiplied on the
    #                      right (an STM0 other than the identity)
    #   "centers"        : ((rows), (center rows)) index pairs of the bodies
    #                      integrated relative to a center; W, G, F and W0
    #                      are in those integrated coordinates
    #   "units", "frame" : the STM units ((n, n) object array) and frame
    #
    # Rebuilt at the stored nodes, the matrices equal the ones a dense
    # integration stores, and interpolating W between two nodes of an arc
    # equals interpolating the full matrices, since the rebuild is linear in W.

    STRUCTURED_STM_VERSION = 1

    # Column weights of the last structured history checked, see
    # _structured_stm_weights
    _structured_stm_weights_cache = None

    @staticmethod
    def is_structured_stm(stms) -> bool:
        """
        Whether ``stms`` is a structured STM history (see
        :attr:`scarabaeus.Propagator.structured_STM`).

        Parameters
        ----------
        stms : object
            An STM history of any kind.

        Returns
        -------
        bool
        """
        return isinstance(stms, dict) and "structured_stm" in stms

    @staticmethod
    def _uncenter_stm(X, centers):
        """
        :math:`T^{-1} X T` in place for an ``(n, n)`` ``X`` in integrated
        coordinates, with ``centers`` the ``((r0, r1), (c0, c1))`` pairs of
        the bodies integrated relative to a center, centers first.
        """
        # T^-1 X: add the center's rows
        for (r0, r1), (c0, c1) in centers:
            X[r0:r1] += X[c0:c1]
        # Then times T, on the center's columns
        for (r0, r1), (c0, c1) in centers:
            X[:, c0:c1] -= X[:, r0:r1]
        return X

    @staticmethod
    def _structured_stm_expand(record, arc, W, integrated=False):
        """
        The full ``(n, n)`` STM from one arc's block ``W``.

        Parameters
        ----------
        record : dict
            Structured STM history.
        arc : dict
            The arc ``W`` belongs to.
        W : numpy.ndarray
            ``(m, m)`` block of the arc's columns, at one epoch.
        integrated : bool, optional
            Keep the integrated coordinates instead of referring the matrix
            to the propagation origin. Default False.

        Returns
        -------
        numpy.ndarray
        """
        # Identity outside the arc's block
        X = _np.identity(record["n"])
        cols = arc["cols"]
        X[_np.ix_(cols, cols)] = W
        # Closed windows: columns W_CC G
        g = arc["G_done"]
        if g:
            core = record["core"]
            nc = core.size
            X[_np.ix_(core, record["G_cols"][:g])] = W[:nc, :nc] @ record["G"][:, :g]
        # Closed windows: frozen rows F
        f = arc["F_done"]
        if f:
            X[record["F_rows"][:f], record["F_cols"][:f]] = record["F_vals"][:f]
        # Initial STM on the right
        if record["W0"] is not None:
            X = X @ record["W0"]
        # Back to the origin
        if not integrated and record["centers"]:
            Trajectory._uncenter_stm(X, record["centers"])
        return X

    @staticmethod
    def _structured_stm_locate(record, k):
        """``(arc, node)`` holding output ``k`` of a structured history."""
        n_out = record["epochs"].size
        # Negative counts from the end
        kk = k + n_out if k < 0 else k
        if kk < 0 or kk >= n_out:
            raise Trajectory.STMIndexError(
                f"STM index {k} is outside a history of {n_out} epochs."
            )
        # The arc whose output range holds kk
        ends = [arc["out"][1] for arc in record["arcs"]]
        a = bisect.bisect_right(ends, kk)
        arc = record["arcs"][a]
        return arc, int(arc["out_nodes"][kk - arc["out"][0]])

    @staticmethod
    def stm_count(stms) -> int:
        """
        Number of epochs in an STM history.

        Parameters
        ----------
        stms : dict, ArrayWFrame, ArrayWUnits or array_like
            A structured history, or one matrix per epoch: ``(N, n*n)`` or
            ``(N, n, n)``.

        Returns
        -------
        int
        """
        if Trajectory.is_structured_stm(stms):
            return int(stms["epochs"].size)
        # Unwrap ArrayWFrame / ArrayWUnits
        if hasattr(stms, "quantity"):
            stms = stms.quantity
        if hasattr(stms, "values") and hasattr(stms, "units"):
            stms = stms.values
        return len(stms)

    @staticmethod
    def stm_at(stms, k: int, integrated: bool = False) -> _np.ndarray:
        """
        The STM stored at index ``k`` of a history, as an ``(n, n)`` matrix.

        Parameters
        ----------
        stms : dict, ArrayWFrame, ArrayWUnits or array_like
            A structured history (rebuilt at that epoch), or one matrix per
            epoch: ``(N, n*n)`` or ``(N, n, n)``.
        k : int
            Index into the history; negative counts from the end.
        integrated : bool, optional
            For a structured history, the matrix in the integrated
            coordinates (see :attr:`scarabaeus.Propagator.integrated_STM`).
            Default False.

        Returns
        -------
        numpy.ndarray

        Raises
        ------
        STMIndexError
            If ``k`` is past the history.
        """
        if Trajectory.is_structured_stm(stms):
            arc, node = Trajectory._structured_stm_locate(stms, int(k))
            return Trajectory._structured_stm_expand(stms, arc, arc["W"][node], integrated)
        # Unwrap ArrayWFrame / ArrayWUnits
        if hasattr(stms, "quantity"):
            stms = stms.quantity
        if hasattr(stms, "values") and hasattr(stms, "units"):
            stms = stms.values
        row = _np.asarray(stms[k], dtype=float)
        # A flattened matrix
        if row.ndim == 1:
            n = int(round(row.size**0.5))
            row = row.reshape(n, n)
        return row

    @staticmethod
    def structured_stm_history(record, integrated: bool = False) -> _np.ndarray:
        """
        Every stored STM of a structured history, rebuilt: ``(N, n*n)``.

        This undoes the saving of the structured form, n*n numbers per epoch,
        so it is meant for short histories and checks.

        Parameters
        ----------
        record : dict
            Structured STM history.
        integrated : bool, optional
            In the integrated coordinates. Default False.

        Returns
        -------
        numpy.ndarray
        """
        n = record["n"]
        out = _np.empty((record["epochs"].size, n * n))
        for arc in record["arcs"]:
            i0, i1 = arc["out"]
            for i, node in zip(range(i0, i1), arc["out_nodes"]):
                out[i] = Trajectory._structured_stm_expand(
                    record, arc, arc["W"][node], integrated
                ).ravel()
        return out

    @staticmethod
    def _structured_stm_weights(record) -> _np.ndarray:
        """
        Column weights of a structured history: :meth:`_stm_column_weights`
        of its last STM, in the integrated coordinates.

        Every interpolation check reads them, and rebuilding the last STM for
        each check cost more than the check. They are kept for the last
        history checked, with the record, its entries and its arcs they were
        found from, and found again when any of these is another object.

        Parameters
        ----------
        record : dict
            Structured STM history.

        Returns
        -------
        numpy.ndarray
            ``(n,)``, read-only.
        """
        parts = (record, *record.values(), *record["arcs"])
        cached = Trajectory._structured_stm_weights_cache
        if (
            cached is not None
            and len(cached[0]) == len(parts)
            and all(a is b for a, b in zip(cached[0], parts))
        ):
            return cached[1]
        weights = Trajectory._stm_column_weights(
            Trajectory.stm_at(record, -1, integrated=True)
        )
        weights.flags.writeable = False
        Trajectory._structured_stm_weights_cache = (parts, weights)
        return weights

    @staticmethod
    def _structured_stm_rel_error(record, arc, i, alpha):
        """
        Relative error of linearly interpolating a structured history inside
        bracket ``[i - 1, i]`` of ``arc``.

        The estimate is the one :meth:`get_STM` makes on
        the full matrices (second divided difference over the bracket and one
        neighbouring node, relative to the interpolated matrix, its columns
        weighted as in :meth:`_stm_column_weights`), taken before the right
        factor ``W0`` and without referring to the origin, and evaluated from
        the arc's blocks: the rebuilt columns of closed windows are
        ``W_CC G``, and the identity and frozen entries have no curvature.

        Returns
        -------
        float or None
            ``None`` when the arc holds no third node.
        """
        times, Ws = arc["times"], arc["W"]
        n_nodes = times.size
        # Three nodes: the bracket and a neighbour
        if i - 2 >= 0:
            a, b, c = i - 2, i - 1, i
        elif i + 1 < n_nodes:
            a, b, c = i - 1, i, i + 1
        else:
            return None
        ta, tb, tc = float(times[a]), float(times[b]), float(times[c])
        if tb == ta or tc == tb or tc == ta:
            return None
        # Second divided difference of the block
        curvature = ((Ws[c] - Ws[b]) / (tc - tb) - (Ws[b] - Ws[a]) / (tb - ta)) / (tc - ta)
        # Interpolated block
        W = (1.0 - alpha) * Ws[i - 1] + alpha * Ws[i]

        nc = record["core"].size
        g, f = arc["G_done"], arc["F_done"]
        weights = Trajectory._structured_stm_weights(record)
        # The block's own entries
        w = weights[arc["cols"]]
        curv2 = float(_np.sum((curvature * w) ** 2))
        norm2 = float(_np.sum((W * w) ** 2))
        closed_cols = record["G_cols"][:g]
        # Closed windows' columns, W_CC G
        if g:
            G = record["G"][:, :g]
            w = weights[closed_cols]
            curv2 += float(_np.sum((curvature[:nc, :nc] @ G * w) ** 2))
            norm2 += float(_np.sum((W[:nc, :nc] @ G * w) ** 2))
        # Frozen entries: size only, no curvature
        if f:
            norm2 += float(_np.sum((record["F_vals"][:f] * weights[record["F_cols"][:f]]) ** 2))
        # Identity entries: the states neither integrated on this arc nor
        # closed before it
        identity = _np.ones(record["n"], dtype=bool)
        identity[arc["cols"]] = False
        identity[closed_cols] = False
        norm2 += float(_np.sum(weights[identity] ** 2))

        # Error of linear interpolation over the bracket
        h = float(times[i]) - float(times[i - 1])
        absolute = abs(alpha * (1.0 - alpha)) * h * h * curv2**0.5
        scale = norm2**0.5
        return absolute if scale <= 0.0 else absolute / scale

    @staticmethod
    def _structured_stm_block_at_epoch(
        record, epoch: float, max_interp_error: float | None = None, tol_time: float = 0.0
    ):
        """
        The arc holding ``epoch`` and its block ``W`` there: the stored one at
        a node, interpolated linearly between two nodes otherwise. See
        :meth:`structured_stm_at_epoch` for the parameters and errors.

        Returns
        -------
        tuple
            ``(a, arc, W)``: the arc's index in ``record["arcs"]``, the arc
            and the ``(m, m)`` block.
        """
        t = float(epoch)
        arcs = record["arcs"]
        starts = [float(arc["times"][0]) for arc in arcs]
        # The last arc starting at or before t
        a = max(0, bisect.bisect_right(starts, t) - 1)
        arc = arcs[a]
        times = arc["times"]
        if t < times[0] - tol_time or t > times[-1] + tol_time:
            raise Trajectory.STMEpochOutOfRangeError(
                f"Epoch {t} is outside the STM history "
                f"[{arcs[0]['times'][0]}, {arcs[-1]['times'][-1]}]; STMs are "
                "not extrapolated."
            )
        # A stored node within tol_time is taken as is
        i = int(_np.searchsorted(times, t))
        if i < times.size and abs(times[i] - t) <= tol_time:
            return a, arc, arc["W"][i]
        if i > 0 and abs(times[i - 1] - t) <= tol_time:
            return a, arc, arc["W"][i - 1]
        # Bracket [i - 1, i] inside the arc
        i = min(max(i, 1), times.size - 1)

        t0, t1 = float(times[i - 1]), float(times[i])
        alpha = (t - t0) / (t1 - t0)
        if max_interp_error is not None:
            err = Trajectory._structured_stm_rel_error(record, arc, i, alpha)
            if err is not None and err > max_interp_error:
                raise Trajectory.STMInterpolationError(
                    f"Estimated relative interpolation error {err:.3e} exceeds "
                    f"threshold {max_interp_error:.3e} at epoch {t}. Brackets: "
                    f"[{t0}, {t1}] (dt={t1 - t0:.6e}), alpha={alpha:.6f}. The "
                    "error scales as dt^2: halving the STM grid step cuts it by "
                    "four. Set Trajectory.max_interp_error to accept a looser "
                    "fit, or None to skip the check."
                )
        # Linear in the block
        return a, arc, (1.0 - alpha) * arc["W"][i - 1] + alpha * arc["W"][i]

    @staticmethod
    def structured_stm_at_epoch(
        record,
        epoch: float,
        max_interp_error: float | None = None,
        integrated: bool = False,
        tol_time: float = 0.0,
    ) -> _np.ndarray:
        """
        The STM of a structured history at ``epoch``, interpolated if needed.

        The epoch's arc is found first, so a bracket never straddles a batch
        boundary: each arc holds a node at either end. Between two nodes the
        arc's block is interpolated linearly and the full matrix rebuilt from
        it.

        Parameters
        ----------
        record : dict
            Structured STM history.
        epoch : float
            TDB seconds past J2000.
        max_interp_error : float or None, optional
            Largest estimated relative interpolation error accepted (see
            :meth:`_structured_stm_rel_error`); ``None`` skips the check.
        integrated : bool, optional
            In the integrated coordinates. Default False.
        tol_time : float, optional
            Distance in seconds within which a stored node is taken as is.

        Returns
        -------
        numpy.ndarray
            ``(n, n)``.

        Raises
        ------
        STMEpochOutOfRangeError
            If ``epoch`` lies outside the history.
        STMInterpolationError
            If the interpolation error exceeds ``max_interp_error``.
        """
        _, arc, W = Trajectory._structured_stm_block_at_epoch(
            record, epoch, max_interp_error, tol_time
        )
        return Trajectory._structured_stm_expand(record, arc, W, integrated)

    @staticmethod
    def _structured_stm_restricted(record, arc, W, where):
        """
        Rows and columns ``idx`` of the matrix one arc's block ``W`` rebuilds,
        in the integrated coordinates and before the right factor ``W0``;
        ``where`` gives each full-state index its position in ``idx``, or -1.
        ``idx`` must hold the arc's columns.
        """
        m = int(_np.count_nonzero(where >= 0))
        # Identity, with the arc's block in place
        X = _np.identity(m)
        p = where[arc["cols"]]
        X[_np.ix_(p, p)] = W
        # Closed windows' columns held in idx
        g = arc["G_done"]
        if g:
            pg = where[record["G_cols"][:g]]
            keep = pg >= 0
            if keep.any():
                nc = record["core"].size
                X[_np.ix_(where[record["core"]], pg[keep])] = (
                    W[:nc, :nc] @ record["G"][:, :g][:, keep]
                )
        # Frozen entries held in idx
        f = arc["F_done"]
        if f:
            pr, pc = where[record["F_rows"][:f]], where[record["F_cols"][:f]]
            keep = (pr >= 0) & (pc >= 0)
            X[pr[keep], pc[keep]] = record["F_vals"][:f][keep]
        return X

    @staticmethod
    def _structured_stm_where(record, idx):
        """Position of each full-state index in ``idx``, -1 when not in it."""
        where = _np.full(record["n"], -1, dtype=int)
        where[idx] = _np.arange(idx.size)
        return where

    @staticmethod
    def structured_stm_step(
        record,
        epoch_from: float,
        epoch_to: float,
        max_interp_error: float | None = None,
        tol_time: float = 0.0,
    ):
        """
        The transition :math:`\\Phi(t_2) \\Phi(t_1)^{-1}` between two epochs
        of a structured history, formed on the one square block it changes.

        Between two epochs the STM changes only in the core and the groups
        integrated on the arcs from one epoch to the other: every other row
        and column of the transition is the identity's, whether its group has
        not started yet, is closed on both sides (its columns are
        :math:`\\Phi_{CC} G` at both epochs) or is a dormant parameter. With
        ``idx`` those states, :math:`X_2 = \\Phi X_1` gives the block from
        the ``idx`` rows and columns of the two matrices alone,
        :math:`B = X_2[idx, idx]\\, X_1[idx, idx]^{-1}`. The right factor
        ``W0`` cancels, and the centers make the block a similarity, which
        stays in it (a body and its center are both in the core).

        Parameters
        ----------
        record : dict
            Structured STM history.
        epoch_from, epoch_to : float
            TDB seconds past J2000, :math:`t_1` and :math:`t_2`, in either
            order.
        max_interp_error : float or None, optional
            As for :meth:`structured_stm_at_epoch`, at either epoch.
        tol_time : float, optional
            As for :meth:`structured_stm_at_epoch`.

        Returns
        -------
        numpy.ndarray
            ``(n, n)``: the identity with ``B`` in rows and columns ``idx``.

        Raises
        ------
        STMEpochOutOfRangeError
            If an epoch lies outside the history.
        STMInterpolationError
            If an interpolation error exceeds ``max_interp_error``.
        """
        a1, arc1, W1 = Trajectory._structured_stm_block_at_epoch(
            record, epoch_from, max_interp_error, tol_time
        )
        a2, arc2, W2 = Trajectory._structured_stm_block_at_epoch(
            record, epoch_to, max_interp_error, tol_time
        )
        arcs = record["arcs"]
        # The states the step changes: core and arcs between
        parts = [record["core"]] + [
            arcs[a]["cols"] for a in range(min(a1, a2), max(a1, a2) + 1)
        ]
        # Bodies and their centers
        for (r0, r1), (c0, c1) in record["centers"]:
            parts += [_np.arange(r0, r1), _np.arange(c0, c1)]
        idx = _np.unique(_np.concatenate(parts))
        where = Trajectory._structured_stm_where(record, idx)
        X1 = Trajectory._structured_stm_restricted(record, arc1, W1, where)
        X2 = Trajectory._structured_stm_restricted(record, arc2, W2, where)
        # Block B = X2 X1^-1
        B = _np.linalg.solve(X1.T, X2.T).T
        # Back to the origin, within the block
        if record["centers"]:
            Trajectory._uncenter_stm(
                B,
                [
                    ((where[r0], where[r0] + r1 - r0), (where[c0], where[c0] + c1 - c0))
                    for (r0, r1), (c0, c1) in record["centers"]
                ],
            )
        # Identity elsewhere
        step = _np.identity(record["n"])
        step[_np.ix_(idx, idx)] = B
        return step

    @staticmethod
    def _stm_column_weights(last) -> _np.ndarray:
        """
        Weight of each column of an STM history in its interpolation error
        estimate: the inverse of the column's size in ``last``, the history's
        final matrix, and zero for a column that is zero there.

        The columns carry the units of the states they map (a position's
        column is unitless, a velocity's in seconds, an acceleration
        parameter's in seconds squared), and a parameter whose effect starts
        on the arc has a column that starts from zero. Unweighted, the largest
        units decide the estimate: a piecewise acceleration's column, linear
        interpolation of its :math:`t^2/2` start, made the first seconds of an
        arc fail the gate while the position and velocity blocks were good to
        1e-5. Weighted, every column counts as much as its size at the end
        of the history, whatever the units of its state; the rows are the
        position, velocity and parameter rates the columns map into, as
        before.

        Parameters
        ----------
        last : numpy.ndarray
            ``(n, n)``.

        Returns
        -------
        numpy.ndarray
            ``(n,)``.
        """
        size = _np.linalg.norm(_np.asarray(last, dtype=float), axis=0)
        return _np.divide(1.0, size, out=_np.zeros_like(size), where=size > 0.0)

    @staticmethod
    def _stm_interp_rel_error(times, flats, i, alpha):
        """
        Relative error of linearly interpolating the STM inside bracket ``i``.

        The error of linear interpolation is set by **curvature**, not slope:

        .. math::

            e(t) = -\\frac{\\alpha(1-\\alpha)}{2}\\,h^{2}\\,\\Phi''(\\xi),
            \\qquad t = t_{i-1} + \\alpha h,

        so the estimate is built from the second divided difference over the
        bracket and one neighbouring node, which is
        :math:`\\Phi[t_a,t_b,t_c] = \\Phi''(\\xi)/2`, giving

        .. math::

            \\|e\\| \\le \\alpha(1-\\alpha)\\,h^{2}\\,
                      \\|\\Phi[t_a,t_b,t_c]\\|.

        The result is reported **relative** to the matrix being interpolated. An
        STM mixes units across its blocks and grows with the arc, so the absolute
        Frobenius norm of a first difference reports the size of the matrix rather
        than the quality of the interpolation. Both norms weight each column by
        the inverse of its size at the end of the history
        (:meth:`_stm_column_weights`), so that the units of the states the
        columns map do not decide the estimate.

        Parameters
        ----------
        times : array_like
            Sorted STM epochs.
        flats : sequence
            Flattened STMs, one per epoch.
        i : int
            Index of the right-hand bracket node, so the bracket is
            ``[times[i-1], times[i]]``.
        alpha : float
            Interpolation weight in ``[0, 1]``, zero at ``times[i-1]``.

        Returns
        -------
        float or None
            Estimated relative error, or ``None`` when the grid holds no third
            node to take a curvature from — with two points, linear interpolation
            is all the data supports and there is nothing to check it against.
        """
        n = len(times)

        # Third node for the curvature: prefer the one before the bracket, so a
        # lookup near the end of the grid is still covered.
        if i - 2 >= 0:
            a, b, c = i - 2, i - 1, i
        elif i + 1 < n:
            a, b, c = i - 1, i, i + 1
        else:
            return None

        ta, tb, tc = float(times[a]), float(times[b]), float(times[c])
        if tb == ta or tc == tb or tc == ta:
            return None

        fa = _np.asarray(flats[a], dtype=float).ravel()
        fb = _np.asarray(flats[b], dtype=float).ravel()
        fc = _np.asarray(flats[c], dtype=float).ravel()

        # Newton second divided difference: Phi[ta, tb, tc] = Phi''(xi) / 2.
        curvature = ((fc - fb) / (tc - tb) - (fb - fa) / (tb - ta)) / (tc - ta)

        f0 = _np.asarray(flats[i - 1], dtype=float).ravel()
        f1 = _np.asarray(flats[i], dtype=float).ravel()
        interpolated = (1.0 - alpha) * f0 + alpha * f1

        # Each column weighted by the inverse of its size at the end of the
        # history (a history of square matrices of one size)
        m = int(round(fa.size**0.5))
        last = _np.asarray(flats[-1], dtype=float).ravel()
        if m * m == fa.size and last.size == fa.size:
            weights = Trajectory._stm_column_weights(last.reshape(m, m))
            curvature = (curvature.reshape(m, m) * weights).ravel()
            interpolated = (interpolated.reshape(m, m) * weights).ravel()

        h = float(times[i]) - float(times[i - 1])
        absolute = alpha * (1.0 - alpha) * h * h * float(_np.linalg.norm(curvature))
        scale = float(_np.linalg.norm(interpolated))
        if scale <= 0.0:
            return absolute
        return absolute / scale

    def get_STM_sequence(
        self,
        epoch: float,
        idx: int = None,
        idx_leg: int = None,
        tol_time: float = 1e-9,
    ) -> np.ndarray:
        """
        Retrieve/interpolate the STM at epoch for BOTH:

        - non-sequence: ``self._STMs`` is (N, n^2) and ``self._STMs_timestamp`` is (N,)
        - sequence: ``self._STMs`` is a list of arrays, one per leg (or per segment block)

        Behavior (sequence):

        - if idx_leg is given: interpolate within that leg
        - else: auto-detect leg from ``self._legs[*]["epoch_leg"]`` if available,
          otherwise fall back to using global timestamps if provided.

        Notes
        -----
        - Works with flat STMs stored as length n^2 vectors, and with
          structured histories (``Propagator.structured_STM``), interpolated
          inside the arc holding the epoch.
        - Uses linear interpolation in coefficient space.
        - Handles exact hits within tol_time.
        - Interpolated results are checked against
          :attr:`max_interp_error`, this trajectory's relative tolerance.
        """
        max_interp_error = self.max_interp_error

        def _reshape_stm(flat_stm):
            arr = _np.asarray(flat_stm, dtype=float).ravel()
            dim = int(_np.sqrt(arr.size))
            if dim * dim != arr.size:
                raise ValueError(f"STM size {arr.size} is not a perfect square")
            return arr.reshape(dim, dim)

        def _interp_flat(times, flats, t):
            times = _np.asarray(times, dtype=float).ravel()
            if times.size < 1:
                raise ValueError("Empty STM time grid.")
            # enforce monotonic nondecreasing
            if _np.any(_np.diff(times) < 0):
                raise ValueError(
                    "STM timestamps are not sorted (must be nondecreasing)."
                )

            i = bisect.bisect_left(times.tolist(), float(t))

            # clamp / boundary handling
            if i <= 0:
                if abs(times[0] - t) <= tol_time:
                    return _np.asarray(flats[0], dtype=float).ravel()
                raise ValueError(
                    f"Epoch {t} before first STM timestamp {times[0]} (no extrapolation)."
                )
            if i >= times.size:
                if abs(times[-1] - t) <= tol_time:
                    return _np.asarray(flats[-1], dtype=float).ravel()
                raise ValueError(
                    f"Epoch {t} beyond last STM timestamp {times[-1]} (no extrapolation)."
                )

            # exact hit within tol
            if abs(times[i] - t) <= tol_time:
                return _np.asarray(flats[i], dtype=float).ravel()
            if abs(times[i - 1] - t) <= tol_time:
                return _np.asarray(flats[i - 1], dtype=float).ravel()

            t0, t1 = times[i - 1], times[i]
            f0 = _np.asarray(flats[i - 1], dtype=float).ravel()
            f1 = _np.asarray(flats[i], dtype=float).ravel()

            dt = t1 - t0
            if dt == 0.0:
                raise ValueError(
                    f"Duplicate STM timestamps at {t0}; cannot interpolate."
                )
            a = (t - t0) / dt
            f = (1.0 - a) * f0 + a * f1

            if max_interp_error is not None:
                err_est = self._stm_interp_rel_error(times, flats, i, a)
                if err_est is not None and err_est > max_interp_error:
                    raise ValueError(
                        f"Estimated relative interpolation error {err_est:.3e} "
                        f"exceeds threshold {max_interp_error:.3e} at epoch {t}. "
                        f"Brackets: [{t0}, {t1}] (dt={dt:.6e}), alpha={a:.6f}. "
                        "The error scales as dt^2: halving the STM grid step "
                        "cuts it by four. Set Trajectory.max_interp_error to "
                        "accept a looser fit, or None to skip the check."
                    )
            return f

        # -------------------------
        # Case A: non-sequence (single block)
        # -------------------------
        if not isinstance(self._STMs, list):
            if self.is_structured_stm(self._STMs):
                if epoch is None:
                    return self.stm_at(self._STMs, idx)
                return self.structured_stm_at_epoch(
                    self._STMs, epoch, max_interp_error, tol_time=tol_time
                )
            if self._STMs_timestamp is None:
                if idx is None:
                    raise ValueError(
                        "No STM timestamps available and idx not provided."
                    )
                return _reshape_stm(self._STMs[idx])
            flat = _interp_flat(self._STMs_timestamp, self._STMs, epoch)
            return _reshape_stm(flat)

        # -------------------------
        # Case B: sequence (list of blocks)
        # -------------------------
        stms_blocks = self._STMs

        # Helper: get per-leg time grid
        def _leg_time_grid(j):
            # Prefer explicit per-leg timestamps if you store them as list-of-arrays
            if isinstance(self._STMs_timestamp, list):
                return _np.asarray(self._STMs_timestamp[j], dtype=float).ravel()
            # Else: derive from epoch_leg if available
            if (
                hasattr(self, "_legs")
                and self._legs is not None
                and j < len(self._legs)
            ):
                ep = self._legs[j].get("epoch_leg", None)
                if ep is not None:
                    return _np.asarray(ep.times.values, dtype=float).ravel()
            # Else: no per-leg grid; cannot safely interpolate
            return None

        # Helper: auto-detect leg from epoch using epoch_leg spans, or the
        # epochs a structured leg history carries
        def _detect_leg_from_epoch(t):
            for j, blk in enumerate(stms_blocks):
                if self.is_structured_stm(blk):
                    tt = blk["epochs"]
                    if tt.size and tt[0] - tol_time <= t <= tt[-1] + tol_time:
                        return j
            if hasattr(self, "_legs") and self._legs is not None:
                for j, leg in enumerate(self._legs):
                    ep = leg.get("epoch_leg", None)
                    if ep is None:
                        continue
                    tt = _np.asarray(ep.times.values, dtype=float).ravel()
                    if tt.size == 0:
                        continue
                    if (t >= tt[0] - tol_time) and (t <= tt[-1] + tol_time):
                        return j
            return None

        # pick leg
        if idx_leg is None:
            idx_leg = _detect_leg_from_epoch(epoch)

        # If we still don't know the leg:
        # - if you DO have a global timestamp vector for the whole sequence, use it (rare in your current impl)
        if idx_leg is None:
            if self._STMs_timestamp is not None and not isinstance(
                self._STMs_timestamp, list
            ):
                # flatten blocks into one list
                flats = []
                for blk in stms_blocks:
                    flats.extend(
                        self.structured_stm_history(blk)
                        if self.is_structured_stm(blk)
                        else list(blk)
                    )
                flat = _interp_flat(self._STMs_timestamp, flats, epoch)
                return _reshape_stm(flat)
            raise ValueError(
                "Sequence STM interpolation needs idx_leg OR leg epoch spans (self._legs[*]['epoch_leg']) "
                "OR per-leg timestamps (self._STMs_timestamp as list)."
            )

        if idx_leg < 0 or idx_leg >= len(stms_blocks):
            raise IndexError(
                f"idx_leg={idx_leg} out of range for {len(stms_blocks)} STM blocks."
            )

        # A structured leg history carries its own epochs
        block = stms_blocks[idx_leg]
        if self.is_structured_stm(block):
            if epoch is None or (idx is not None and self._STMs_timestamp is None):
                return self.stm_at(block, idx)
            return self.structured_stm_at_epoch(
                block, epoch, max_interp_error, tol_time=tol_time
            )

        # If caller wants direct indexing within leg:
        if idx is not None and (self._STMs_timestamp is None):
            return _reshape_stm(stms_blocks[idx_leg][idx])

        times_leg = _leg_time_grid(idx_leg)
        if times_leg is None:
            # as a last resort, if idx was provided
            if idx is not None:
                return _reshape_stm(stms_blocks[idx_leg][idx])
            raise ValueError(
                f"No timestamps/epoch grid for leg {idx_leg}. Provide timestamps per leg or pass idx."
            )

        flat = _interp_flat(times_leg, stms_blocks[idx_leg], epoch)
        return _reshape_stm(flat)

    def get_STM(
        self,
        epoch: float,
        idx: int = None,
    ) -> np.ndarray:
        """
        Retrieve the State Transition Matrix (STM) at a given epoch or by index.

        Uses binary search for efficient lookup and linear interpolation between
        stored STMs. An interpolated result is checked against
        :attr:`max_interp_error`, this trajectory's relative tolerance. A
        structured history (``Propagator.structured_STM``) is interpolated in
        its factored form and the full matrix rebuilt at ``epoch``.

        Parameters
        ----------
        epoch : float
            The time at which to retrieve/interpolate the STM
        idx : int, optional
            Direct index into the STM array (used when timestamps unavailable)

        Returns
        -------
        np.ndarray
            The STM reshaped as a square matrix

        Raises
        ------
        ValueError
            If neither timestamps nor index provided, epoch not found, or
            interpolation error exceeds threshold
        """

        max_interp_error = self.max_interp_error

        # A structured history carries its own epochs; the bracket is taken
        # inside the arc holding the epoch, so it never straddles a batch
        # boundary
        if self.is_structured_stm(self._STMs):
            if epoch is None:
                return self.stm_at(self._STMs, idx)
            return self.structured_stm_at_epoch(self._STMs, epoch, max_interp_error)

        # Helper function: Reshape flat STM array into square matrix
        def reshape_stm(flat_stm):
            """Convert 1D STM array to 2D square matrix."""
            arr = np.asarray(flat_stm)
            dim = int(np.sqrt(arr.size))

            # Validate that array size is a perfect square
            if dim * dim != arr.size:
                raise ValueError(f"STM size {arr.size} is not a perfect square")

            return arr.reshape(dim, dim)

        # Case 1: No timestamps available - use direct indexing
        if self._STMs_timestamp is None:
            if idx is None:
                raise ValueError("Neither STM timestamps nor idx provided.")
            return reshape_stm(self._STMs[idx])

        # Case 2: Timestamps available - find/interpolate STM at requested epoch
        # Convert timestamps to numpy array for efficient searching
        times = np.asarray(self._STMs_timestamp).ravel()

        # Find insertion point: times[i-1] < epoch <= times[i]
        i = bisect.bisect_left(times, epoch)

        # Handle edge cases
        if i == 0:
            # Epoch is before first timestamp - check if it's an exact match
            if times[0] == epoch:
                return reshape_stm(self._STMs[0])
            else:
                raise ValueError(
                    f"Epoch {epoch} is before the earliest STM timestamp {times[0]}. "
                    "Cannot extrapolate backwards."
                )
        if i >= len(times):
            raise ValueError(
                f"Epoch {epoch} is beyond the latest STM timestamp {times[-1]}. "
                "Cannot extrapolate forwards."
            )

        # Check for exact match at the found position
        if times[i] == epoch:
            return reshape_stm(self._STMs[i])

        # Linear interpolation between two surrounding STMs
        # Get bracketing times and STMs
        t0, t1 = times[i - 1], times[i]
        STM0, STM1 = self._STMs[i - 1], self._STMs[i]
        # Calculate interpolation weight (0 at t0, 1 at t1)
        dt = t1 - t0
        alpha = (epoch - t0) / dt

        # Linearly interpolate between the two STMs
        interp_STM_flat = (1.0 - alpha) * STM0 + alpha * STM1

        # Interpolation error estimation and validation
        if max_interp_error is not None:
            err_est = self._stm_interp_rel_error(times, self._STMs, i, alpha)

            # Check if error exceeds threshold
            if err_est is not None and err_est > max_interp_error:
                raise ValueError(
                    f"Estimated relative interpolation error {err_est:.3e} "
                    f"exceeds threshold {max_interp_error:.3e} at epoch {epoch}.\n"
                    f"Bracketing times: [{t0}, {t1}] (dt={dt:.6e})\n"
                    f"Interpolation weight alpha={alpha:.6f}\n"
                    "The error scales as dt^2, so halving the STM grid step "
                    "cuts it by four. Set Trajectory.max_interp_error to accept "
                    "a looser fit, or None to skip the check."
                )

        # Reshape and return the interpolated STM
        interp_STM = reshape_stm(interp_STM_flat)

        return interp_STM

    def _stm_history_of(self, idx_leg: int | None = None):
        """
        The STM history ``get_STM`` (single history) or ``get_STM_sequence``
        (leg ``idx_leg`` of a sequence) reads, and the time tolerance it
        takes a stored node with.
        """
        if isinstance(self._STMs, list):
            if idx_leg is None:
                raise self.STMIndexError(
                    "A sequence keeps one STM history per leg: give idx_leg."
                )
            # A sequence: one history per leg
            return self._STMs[idx_leg], 1e-9
        return self._STMs, 0.0

    def batch_groups(self, idx_leg: int | None = None):
        """
        The batch groups of a structured STM history: each batch's states
        (a node's, for a first-order polynomial), whether or not the
        propagation reaches its window.

        Parameters
        ----------
        idx_leg : int, optional
            Leg of a sequence; ``None`` for a single history.

        Returns
        -------
        list of numpy.ndarray or None
            Full-state indices of each group; ``None`` when the history holds
            one matrix per epoch.
        """
        stms, _ = self._stm_history_of(idx_leg)
        if not self.is_structured_stm(stms):
            return None
        return [np.asarray(g, dtype=int) for g in stms.get("groups", ())]

    def batch_windows(self, idx_leg: int | None = None):
        """
        When each batch group of a structured STM history acts on the state.

        Parameters
        ----------
        idx_leg : int, optional
            Leg of a sequence; ``None`` for a single history.

        Returns
        -------
        list of tuple or None
            One ``(t_start, t_end, indices)`` per arc of the history, in time
            order: the arc's span in TDB seconds past J2000 and the full-state
            indices of the batch groups integrated on it. ``None`` when the
            history holds one matrix per epoch.
        """
        stms, _ = self._stm_history_of(idx_leg)
        if not self.is_structured_stm(stms):
            return None
        # An arc's columns after the core are its groups
        n_core = stms["core"].size
        return [
            (float(arc["times"][0]), float(arc["times"][-1]), np.asarray(arc["cols"][n_core:]))
            for arc in stms["arcs"]
        ]

    def get_STM_step(
        self, epoch_from: float, epoch_to: float | None = None, idx_leg: int | None = None
    ):
        """
        The transition :math:`\\Phi(t_2)\\Phi(t_1)^{-1}` between two epochs of
        a structured STM history, formed on the block it changes (see
        :meth:`structured_stm_step`) instead of from two full matrices and an
        inverse.

        Parameters
        ----------
        epoch_from : float
            :math:`t_1`, TDB seconds past J2000.
        epoch_to : float, optional
            :math:`t_2`; ``None`` for the history's last stored epoch (the
            end of a sequence leg).
        idx_leg : int, optional
            Leg of a sequence; ``None`` for a single history.

        Returns
        -------
        numpy.ndarray or None
            ``(n, n)``; ``None`` when the history holds one matrix per epoch,
            whose transition the caller forms from :meth:`get_STM` or
            :meth:`get_STM_sequence`.
        """
        stms, tol_time = self._stm_history_of(idx_leg)
        if not self.is_structured_stm(stms):
            return None
        # Default: the last stored epoch
        if epoch_to is None:
            epoch_to = float(stms["epochs"][-1])
        return self.structured_stm_step(
            stms, epoch_from, epoch_to, self.max_interp_error, tol_time
        )

    def get_stored_STM(self, k: int = 0, idx_leg: int | None = None) -> np.ndarray:
        """
        The ``k``-th stored STM, as an ``(n, n)`` matrix, without
        interpolation.

        Works on one matrix per epoch and on a structured history alike
        (rebuilt at that epoch).

        Parameters
        ----------
        k : int, optional
            Index into the history; negative counts from the end. Default 0.
        idx_leg : int, optional
            Leg of a sequence; ``None`` for a single history.

        Returns
        -------
        numpy.ndarray

        Raises
        ------
        STMIndexError
            If ``k`` is past a structured history.
        """
        stms = self._STMs if idx_leg is None else self._STMs[idx_leg]
        return self.stm_at(stms, k)

    def get_offset_position(
        self, epoch_input, origin_input=None, ref_frame_input=None
    ) -> ArrayWUnits:
        """
        Computes the trajectory position with an applied constant offset.

        If a reference frame transformation is required, the offset is rotated accordingly.
        The method also accounts for origin shifts when necessary.

        Parameters
        ----------
        epoch_input : EpochArray
            The epoch at which to compute the offset position.

        origin_input : str, optional
            Custom origin for position computation. Defaults to the trajectory's origin.

        ref_frame_input : str, optional
            Custom reference frame for position computation. Defaults to the trajectory's reference frame.

        Returns
        -------
        offset_pos : ArrayWUnits
            The computed position including the constant offset. Expressed in
            units of kilometers.
        """
        # Use default reference frame and origin if not specified
        origin = origin_input or self.origin
        ref_frame = ref_frame_input or self.ref_frame

        # Return the constant offset directly if no transformation is needed
        if not ref_frame_input and not origin_input:
            return self._offset

        # Apply rotation if the reference frame is different
        if ref_frame_input:
            # get_xfrm/get_pos take a scalar TDB epoch, not an EpochArray.
            epoch_et = float(np.atleast_1d(epoch_input.to(sys="TDB").times.values)[0])
            # get_xfrm needs plain frame-name strings, not Frame objects.
            ref_frame_from = self.ref_frame.name if isinstance(self.ref_frame, Frame) else self.ref_frame
            ref_frame_to = ref_frame_input.name if isinstance(ref_frame_input, Frame) else ref_frame_input

            dcm = SpiceManager.get_xfrm(
                ref_frame_from, ref_frame_to, epoch_et
            )
            offset_rotated = self._offset.rotate_dcm(ArrayWUnits(dcm, None))

            # Return rotated offset if no origin transformation is required
            if not origin_input:
                return offset_rotated

            # Compute the position of the origin relative to the query origin
            pos_origin = SpiceManager.get_pos(
                self.origin,
                epoch_et,
                ref_frame_input,
                origin,
                ab_correct="None",
            )
            return pos_origin + offset_rotated

    def set_offset(self, offset: ArrayWUnits) -> None:
        """
        Sets the constant position offset for the trajectory.

        Parameters
        ----------
        offset : ArrayWUnits
            The constant offset in position. Expressed in units of kilometers.

        Returns
        -------
        None
        """
        if offset.units.dimensions.name != "Length":
            raise Exception(
                "The physical type of the offset ArrayWUnits must be 'Length'."
            )
        self._offset = offset

    def add_STMs(self, STMs: list, timestamps: List = None):
        """
        Associates state transition matrices (STMs) with the trajectory.

        Parameters
        ----------
        STMs : list, ArrayWFrame or dict
            A list of state transition matrices, a single ArrayWFrame object,
            or a structured history (``Propagator.structured_STM``), which is
            kept factored; a list may hold structured histories too, one per
            leg.
        timestamps : EpochArray, optional
            Epoch of each STM. Defaults to ``None``: a single ArrayWFrame is
            aligned 1:1 with :attr:`epoch`, with a warning; a structured
            history uses its own epochs.
        """
        if self.is_structured_stm(STMs):
            self._STMs = STMs
            self._STM_units = STMs["units"]
            self._STM_frames = STMs["frame"]
        elif isinstance(STMs, list):
            self._STMs = [
                stm if self.is_structured_stm(stm) else stm.quantity.values
                for stm in STMs
            ]
            self._STM_units = [
                stm["units"] if self.is_structured_stm(stm) else stm.quantity.units
                for stm in STMs
            ]
            self._STM_frames = [
                stm["frame"] if self.is_structured_stm(stm) else stm.frame
                for stm in STMs
            ]
        else:
            self._STMs = STMs.quantity.values
            self._STM_units = STMs.quantity.units
            self._STM_frames = STMs.frame

        if isinstance(self._STMs, list):
            n_stms = sum(self.stm_count(block) for block in self._STMs)
        else:
            n_stms = self.stm_count(self._STMs)

        # Timestamps handling
        if timestamps is not None:
            n_times = len(timestamps.times.values)
            if n_times != n_stms:
                raise ValueError(
                    f"Number of STM timestamps ({n_times}) does not match number of STMs ({n_stms})."
                )
            self._STMs_timestamp = timestamps.times.values

        elif self.is_structured_stm(self._STMs):
            self._STMs_timestamp = self._STMs["epochs"]

        elif not isinstance(self._STMs, list):  # NOTE: means no sequence!
            # fallback to trajectory epochs
            n_epochs = len(self._epoch.times.values)
            if n_epochs != n_stms:
                raise ValueError(
                    f"No STM timestamps provided and trajectory has {n_epochs} epochs "
                    f"but {n_stms} STMs were given: cannot align."
                )
            warnings.warn(
                "No STM timestamps provided: falling back to trajectory epochs. "
                "Ensure STMs are aligned 1:1 with `self.epoch`.",
                UserWarning,
            )
            self._STMs_timestamp = self._epoch.times.values

    # region Helpers
    @staticmethod
    def _as_origin_body(origin) -> Body:
        """
        An origin as a :class:`~scarabaeus.Body`.

        A Body is returned as it is. A SPICE name or ID becomes a
        :class:`~scarabaeus.CelestialBody`: built from its constants when it has
        them (e.g. ``"EARTH"``), otherwise named by SPICE (e.g.
        ``"MARS BARYCENTER"``).

        Parameters
        ----------
        origin : Body, str or int
            The origin.

        Returns
        -------
        Body
            The origin as a body.
        """
        if isinstance(origin, Body):
            return origin
        import spiceypy as spice

        # An ID is named by SPICE; a name gets the body's constants when Scarabaeus
        # has them, otherwise a constants-free body with the SPICE ID
        if isinstance(origin, (int, _np.integer)):
            spice_id, name = int(origin), spice.bodc2n(int(origin))
        else:
            name = str(origin)
            try:
                return CelestialBody.from_constants(name)
            except ValueError:
                spice_id = spice.bods2c(name)
        return CelestialBody(name, spice_id=spice_id)

    @staticmethod
    def _relative_state_array(
        epochs, origin, body, frame, position_km, velocity_kms
    ) -> "StateArray":
        """
        A position and velocity history of ``body`` about ``origin``.

        Parameters
        ----------
        epochs : EpochArray
            The epochs, shape (N,).
        origin : Body
            The origin of the state.
        body : Body
            The owner of the position and velocity.
        frame : Frame
            The frame (axes only) of the position and velocity.
        position_km : numpy.ndarray
            Positions, shape (N, 3), km.
        velocity_kms : numpy.ndarray
            Velocities, shape (N, 3), km/s.

        Returns
        -------
        StateArray
            A state with only the position and velocity of ``body``.
        """
        from scarabaeus import StateArray, StateDefinition

        # A minimal state: just the body's position and velocity, in SPICE units
        km, kms = SpiceManager._spc_pos_units, SpiceManager._spc_vel_units
        return StateArray(
            epoch=epochs,
            origin=origin,
            state=StateDefinition()
            .position(body, ArrayWFrame(ArrayWUnits(position_km, km), frame))
            .velocity(body, ArrayWFrame(ArrayWUnits(velocity_kms, kms), frame)),
        )
    # endregion Helpers
