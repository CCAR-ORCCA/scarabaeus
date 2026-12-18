# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    Units,
    ArrayWUnits,
    EpochArray,
    MissionSequence,
    StateArray,
    Propagator,
    ArrayWFrame,
    Body,
    StateDefinition,
    ImpulsiveBurn,
    SpiceManager,
    Trajectory,
)

import copy
import time
import scarabaeus.utils.NumpyWrapper as np
import warnings
from scarabaeus.utils.Utils import Utils
from scarabaeus.utils.Verbosity import Verbosity

# ------------------#
#  Generate Units  #
# ------------------#
km, sec = Units.get_units(["km", "sec"])


# --------------------#
#  Class Definition  #
# --------------------#
class ScenarioSetup:
    """Executes a :class:`~scarabaeus.MissionSequence` leg by leg and assembles the full
    propagated trajectory.

    :class:`~scarabaeus.ScenarioSetup` drives the numerical propagation of a
    :class:`~scarabaeus.MissionSequence`: it iterates over every leg and node in order,
    propagates each leg with its own :class:`~scarabaeus.Propagator` (which may carry a
    different force model or origin than adjacent legs, but not a different
    base frame), applies any impulsive burn at node boundaries, and
    concatenates the per-leg outputs into a unified state and STM history.

    Every segment's state is held in the base frame and the units the legs
    integrate in, whatever frame and units it was given in: the segment
    states of the :class:`~scarabaeus.MissionSequence` are replaced by
    converted copies when the scenario is built, and the outputs are in that
    frame and those units.

    For a sequence of :math:`L` legs each leg :math:`\\ell` produces a local
    STM :math:`\\boldsymbol{\\Phi}_\\ell(t_\\ell^f, t_\\ell^0)`.
    When ``map_STM_to_t0=True`` the STM is accumulated across nodes:

    .. math::

        \\boldsymbol{\\Phi}(t_L, t_0)
        = \\boldsymbol{\\Phi}_L \\cdots \\boldsymbol{\\Phi}_2 \\boldsymbol{\\Phi}_1

    so that it always represents sensitivity with respect to the global
    initial state :math:`\\mathbf{x}(t_0)`.  When ``map_STM_to_t0=False``
    (default) the STM is reset to the identity at each node.

    Parameters
    ----------
    mission_sequence : MissionSequence
        The mission sequence containing legs, burns, and associated state vectors.

    map_STM_to_t0 : bool, optional
        Whether to map the STM (State Transition Matrix) to the initial state.
        Defaults to ``False``.

    See Also
    --------
    scarabaeus.Propagator : the propagator that ScenarioSetup interacts with.

    Notes
    -----
    The ``ScenarioSetup`` class is designed to be compatible with the ``Propagator`` class.
    Any updates to propagation functionality should be reflected here.

    Enforces mission constraints such as maximum numbers of legs and impulsive burns.
    """

    # ------------------#
    # region Exceptions #
    # ------------------#
    class DuplicateUVecNameError(ValueError):
        """Raised when two finite burn legs carry a ``u_vec`` state with the
        same name, size, owner and frame. Those components share one slot of
        the scenario state, so the second burn would fly the first one's
        direction; each burn leg needs its own name (``u_vec``, ``u_vec1``,
        ``u_vec2``, ...)."""

    class MixedBaseFramesError(ValueError):
        """Raised when the propagated legs integrate in different base
        frames. The scenario state, the STM carried from leg to leg and the
        filters' corrections are all in one frame, the one the legs integrate
        in, so every leg's propagator needs the same ``base_frame``."""

    # endregion Exceptions #
    # ------------------#

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        mission_sequence: MissionSequence,
        map_STM_to_t0: bool = False,
    ):
        self._mission_sequence = mission_sequence
        # One frame and one set of units for the scenario state, the legs and
        # the filters. Before the carry, which copies components between
        # segments and finds its own states again by identity.
        self._models_in_base_frame_and_units()
        # Static parameters carried through the segments that do not declare
        # them, e.g. a thrust group resumed after a coast. Runs before the
        # rest: it can grow the per-segment states everything below is built
        # from.
        self._dormant_parameters = mission_sequence.carry_static_parameters()
        self._len_sequence = len(self.mission_sequence.names)
        self._map_STM_to_t0 = map_STM_to_t0
        self._propagator = self.mission_sequence.props[0]
        self._origin = self.mission_sequence.origins[0]
        self._atol = 2.220446049250313e-11
        self._rtol = 2.220446049250313e-11
        self._reset_chain()
        self._primary_body = self.mission_sequence.primary_body

        # Each burn leg needs its own u_vec state (u_vec, u_vec1, ...).
        self._check_burn_u_vec_states()

        # Create the full scenario state definition and index mapping based on the mission sequence
        self._scenario_full_state_def = self._build_scenario_state_def()
        self._scenario_index_map = self._build_global_offsets(
            self._scenario_full_state_def
        )
        self._leg_to_global_maps = {}
        self._global_state_value = self._init_global_state_value()
        self._global_state_meta = self._build_global_state_meta()
        self._x_ref0 = (
            np.asarray(self._global_state_value, dtype=float).reshape(-1).copy()
        )
        self._x_ic = self._x_ref0.copy()

        # Per-segment and concatenated outputs of propagate()
        self._reset_outputs()

    # ----------------------#
    # region    Properties #
    # ----------------------#
    @property
    def mission_sequence(self) -> MissionSequence:
        """
        The mission sequence associated with this scenario.
        """
        return self._mission_sequence

    @property
    def len_sequence(self) -> int:
        """
        The total number of elements (legs + burns) in the mission sequence.
        """
        return self._len_sequence

    @property
    def map_STM_to_t0(self) -> bool:
        """
        Indicates whether the STM should be mapped to the initial time.
        ``True`` if the STM is mapped to the initial state, otherwise ``False``.
        """
        return self._map_STM_to_t0

    @property
    def propagator(self) -> Propagator:
        """
        Internal propagator for the current segment. Not intended for external use —
        its value changes at each segment during ``propagate()``.
        """
        return self._propagator

    @propagator.setter
    def propagator(self, input_val):

        self._propagator = input_val

    @property
    def origin(self) -> Body:
        """
        The origin body for the scenario.
        """
        return self._origin

    @property
    def primary_body(self) -> Body:
        """
        The primary body for the scenario.
        """
        return self._primary_body

    @origin.setter
    def origin(self, input_val):
        """
        Sets the origin body for the scenario.
        """
        self._origin = input_val

    @property
    def atol(self) -> float:
        """
        The absolute tolerance for numerical integration.
        """
        return self._atol

    @property
    def rtol(self) -> float:
        """
        The relative tolerance for numerical integration.
        """
        return self._rtol

    @property
    def delta_v(self) -> ArrayWUnits | None:
        """
        The last computed impulsive delta-v, if applicable.
        """
        return self._delta_v

    @property
    def propagated_state_array(self) -> StateArray:
        """
        State array covering the full propagated mission (all legs combined).

        After calling ``propagate()``, this returns a :class:`StateArray` whose
        epoch spans from the start of the first leg to the end of the last leg,
        with the full time-history of position, velocity, and any other dynamic
        state components accumulated across all legs.

        If ``propagate()`` has not been called yet, falls back to the last-leg
        only result with a warning.
        """
        if self._full_propagated_state_array is not None:
            return self._full_propagated_state_array
        if self._propagated_state_array is None:
            raise RuntimeError(
                "No propagated state found. Call scenario.propagate() before "
                "accessing propagated_state_array."
            )
        warnings.warn(
            "propagated_state_array only contains the last propagated leg. "
            "To write a full multi-leg SPK use Trajectory(leg_array=scenario) instead.",
            UserWarning,
            stacklevel=2,
        )
        return self._propagated_state_array

    @property
    def segment_positions(self) -> dict:
        """
        Maps segment names to position arrays.
        """
        return self._segment_positions

    @property
    def segment_velocities(self) -> dict:
        """
        Maps segment names to velocity arrays.
        """
        return self._segment_velocities

    @property
    def segment_parameters(self) -> dict:
        """
        Maps segment names to parameter arrays.
        """
        return self._segment_parameters

    @property
    def segment_states(self) -> dict:
        """
        Maps leg names to the propagated state of that leg: the
        ``(name, size, estimation, dynamics, owner, value)`` tuples of its
        :class:`~scarabaeus.StateArray`, with a dynamic value holding one row
        per epoch. ``None`` for events that are not propagated legs, and
        before propagation. :meth:`Trajectory.parameter_history` reads the
        leg parameters from here.
        """
        return getattr(self, "_segment_states", {})

    @property
    def segment_STMs(self) -> dict:
        """
        Maps segment names to STM arrays: one flattened matrix per epoch, or
        the leg's structured history (``Propagator.structured_STM``) when its
        state has batch-grid or static parameters; read either with
        :meth:`Trajectory.stm_at`.
        """
        return self._segment_STMs

    @property
    def segment_integrated_STMs(self) -> dict:
        """
        Maps segment names to STM arrays in each leg's integrated coordinates.

        Each entry is the leg propagator's
        :attr:`~scarabaeus.Propagator.integrated_STM` (its structured history,
        read with ``integrated=True``, when it has one): the same matrix as the
        :attr:`segment_STMs` entry when the leg has no ``integration_centers``,
        and otherwise :math:`W = T \\Phi T^{-1}`, with each centered body
        referred to its center. ``None`` where the STM was not propagated.

        With ``map_STM_to_t0``, a later leg starts from the previous leg's
        final matrix here, mapped across the node in these coordinates (see
        :meth:`_update_integrated_stm`), not from the :attr:`segment_STMs`
        matrix centered again: its coupling blocks keep the digits of one
        uninterrupted centered integration.
        """
        return self._segment_integrated_STMs

    @property
    def segment_epochsTDB(self) -> dict:
        """
        Maps segment names to epoch arrays.
        """
        return self._segment_epochsTDB

    @property
    def total_parameters(self) -> list[ArrayWUnits]:
        """
        The total set of propagated parameters.
        """
        return self._total_parameters

    @property
    def STM(self) -> list[np.ndarray]:
        """
        The STM history, one entry per propagated leg, as in
        :attr:`segment_STMs`.
        """
        return self._STM

    @property
    def total_position(self) -> ArrayWFrame | None:
        """
        Position history of the primary body over the full mission (all legs combined).
        """
        awf, _ = self._pick_primary("position")
        return awf

    @property
    def total_velocity(self) -> ArrayWFrame | None:
        """
        Velocity history of the primary body over the full mission (all legs combined).
        """
        awf, _ = self._pick_primary("velocity")
        return awf

    @property
    def total_epochsTDB(self) -> EpochArray | None:
        """
        Epoch array covering the full propagated mission in TDB seconds.
        """
        _, e = self._pick_primary("position")
        return e

    @property
    def total_components(self) -> dict:
        """
        Get the total components dictionary.
        """
        return self._total_components

    @property
    def full_state_vector(self) -> StateArray:
        """
        Full scenario state vector, spanning the union of all legs.
        """
        return StateArray(
            epoch=self.mission_sequence.epochs_vec[0][0],
            origin=self._origin,
            state=StateDefinition.from_components(self._scenario_full_state_def),
        )

    # endregion Properties #
    # ----------------------#

    # ----------------#
    # region Methods #
    # ----------------#

    def _build_global_state_meta(self) -> dict:
        """
        Build persistent metadata for the scenario-global state vector.

        Returns
        -------
        dict
            Keyed by ``(name, size, sid, frame_name, occ)``; each value is a
            meta dict with:

            - name, size, sid, frame_name, occ
            - gs, ge (global slice)
            - units (from template awf)
            - body (object ref), frame (object ref)
            - segments: list of segment names where this key appears (StateArray legs/burns)
            - seg_types: list of corresponding mission_sequence.types entries
        """
        # 1) template map: key -> (body, frame, units) from scenario_full_state_def
        templ = {}
        occ_counter = {}
        for name, size, est_type, dyn_type, body, awf in self._scenario_full_state_def:
            base = (
                name,
                int(size),
                getattr(body, "spice_id", None),
                getattr(getattr(awf, "frame", None), "name", None),
            )
            occ = occ_counter.get(base, 0)
            occ_counter[base] = occ + 1
            key = (*base, int(occ))

            units = getattr(getattr(awf, "quantity", None), "units", None)
            templ[key] = {
                "body": body,
                "frame": getattr(awf, "frame", None),
                "units": units,
            }

        # 2) membership: which segments contain each key
        membership = {}
        for i, model in enumerate(self.mission_sequence.models):
            if not hasattr(model, "state"):
                continue
            seg_name = self.mission_sequence.names[i]
            seg_type = self.mission_sequence.types[i]
            leg_offsets = self._build_global_offsets(
                model.state
            )  # produces same key schema

            for key in leg_offsets.keys():
                entry = membership.setdefault(key, {"segments": [], "seg_types": []})
                entry["segments"].append(seg_name)
                entry["seg_types"].append(seg_type)

        # 3) assemble final meta dict in scenario order
        meta = {}
        for key, (gs, ge) in self._scenario_index_map.items():
            name, size, sid, frame_name, occ = key
            t = templ.get(key, {})
            m = membership.get(key, {"segments": [], "seg_types": []})

            meta[key] = {
                "name": name,
                "size": int(size),
                "sid": sid,
                "frame_name": frame_name,
                "occ": int(occ),
                "gs": int(gs),
                "ge": int(ge),
                "body": t.get("body", None),
                "frame": t.get("frame", None),
                "units": t.get("units", None),
                "segments": list(m["segments"]),
                "seg_types": list(m["seg_types"]),
            }

        return meta

    def _init_global_state_value(self):
        """
        Initialize the global state vector from the scenario definition and mission sequence models.

        This method constructs a global state vector by extracting initial state values from
        all models in the mission sequence. It handles the mapping between local model state
        definitions and a unified global state space.

        The process:

        1. Calculates the total size N of the global state vector from the scenario definition
        2. Iterates through each model in the mission sequence that has a 'state' attribute
        3. Builds a mapping of state keys (name, size, body SPICE ID, frame name, occurrence count)
           to their corresponding state objects (awf - attitude/widget/frame objects)
        4. For each mapped state, retrieves its initial values from the model and places them
           in the appropriate position within the global state vector
        5. Tracks which states have been filled to avoid duplicates

        Returns
        -------
        np.ndarray
            A 1D numpy array of dtype float containing the initial global state values,
            with size equal to the sum of all state sizes in the scenario definition.

        Raises
        ------
        KeyError
            If a state key from a model is not found in the scenario index map.
        """
        N = sum(int(t[1]) for t in self._scenario_full_state_def)
        xg = np.zeros((N,), dtype=float)

        # Fill from first time we see each key in models
        filled = set()
        for model in self.mission_sequence.models:
            if not hasattr(model, "state"):
                continue
            # offsets within this model
            local_off = self._build_global_offsets(model.state)
            for key, (ls, le) in local_off.items():
                if key in filled:
                    continue
                gs, ge = self._scenario_index_map[key]

                # grab the model's initial value template
                # model.state tuples are (..., awf)
                # need the matching awf: easiest is rebuild a dict from model.state using the same keying
                # build once per model:
            # build per-model dict
            occ_counter = {}
            model_map = {}
            for name, size, est_type, dyn_type, body, awf in model.state:
                base = (
                    name,
                    int(size),
                    getattr(body, "spice_id", None),
                    getattr(getattr(awf, "frame", None), "name", None),
                )
                occ = occ_counter.get(base, 0)
                occ_counter[base] = occ + 1
                k = (*base, int(occ))
                model_map[k] = awf

            for k, awf in model_map.items():
                if k in filled:
                    continue
                gs, ge = self._scenario_index_map[k]
                v = np.asarray(awf.quantity.values)
                v = v.reshape(-1)  # 1D
                xg[gs:ge] = v[: (ge - gs)]
                filled.add(k)

        return xg

    def _extract_leg_state_from_global(self, leg_state_def, seg_name):
        """
        Extract leg state values from the global state vector.

        This method retrieves state values for a specific leg segment from the global
        state vector and restructures them into the original leg state definition format.

        Parameters
        ----------
        leg_state_def : list
            List of tuples defining leg state structure.
            Each tuple contains: (name, size, est_type, dyn_type, body, ArrayWFrame)
            - name (str): State variable name
            - size (int or str): Number of elements for this state variable
            - est_type: Estimation type
            - dyn_type: Dynamics type
            - body: Body reference
            - ArrayWFrame: Template array with frame and units information
        seg_name : str
            Segment/leg name key to look up in leg-to-global mappings.

        Returns
        -------
        list
            List of tuples matching leg_state_def structure where values are
            extracted from the global state vector and wrapped with proper units
            and frame information. Each tuple contains:
            (name, size, est_type, dyn_type, body, ArrayWFrame)

        Raises
        ------
        KeyError
            If seg_name is not found in _leg_to_global_maps.
        IndexError
            If block indices exceed bounds of _global_state_value.
        """
        # returns list of tuples like leg_state_def but values taken from global vector
        blocks = self._leg_to_global_maps[seg_name]
        leg_values = np.zeros((sum(int(t[1]) for t in leg_state_def),), dtype=float)

        for ls, le, gs, ge in blocks:
            leg_values[ls:le] = self._global_state_value[gs:ge]

        # now wrap back into (name,size,est_type,dyn_type,body,ArrayWFrame)
        out = []
        cursor = 0
        for name, size, est_type, dyn_type, body, templ_awf in leg_state_def:
            vals = leg_values[cursor : cursor + int(size)]
            out.append(
                (
                    name,
                    size,
                    est_type,
                    dyn_type,
                    body,
                    ArrayWFrame(
                        ArrayWUnits(vals, templ_awf.quantity.units), templ_awf.frame
                    ),
                )
            )
            cursor += int(size)
        return out

    def _update_global_from_leg_terminal(
        self, leg_state_def, seg_name, terminal_state_list
    ):
        """
        Update the global state vector with terminal values from a leg segment.

        This method extracts the final state values from a leg segment and maps them
        to the corresponding positions in the global state vector using pre-computed
        index mappings.

        Parameters
        ----------
        leg_state_def :
            Definition of the leg state structure (not used in method body).
        seg_name : str
            The name of the segment/leg to update from.
        terminal_state_list : list
            A list of tuples containing terminal state data,
            where each tuple is (name, size, ..., awf) where awf is an object with
            a .quantity.values attribute containing the final state values.

        Returns
        -------
        None
            Modifies self._global_state_value in place.

        Notes
        -----
        - Extracts the last sample (-1 index) from multi-epoch values in awf.quantity.values
        - Handles both 1D and multi-dimensional state arrays
        - Uses pre-computed block mappings in self._leg_to_global_maps[seg_name]
          to transfer data from leg indices [ls:le] to global indices [gs:ge]
        """
        blocks = self._leg_to_global_maps[seg_name]

        leg_terminal = []
        for name, size, *_, awf in terminal_state_list:
            v = np.asarray(awf.quantity.values, dtype=float)
            # sa.state awf has shape (Nt, dim) — always take last time step
            if v.ndim >= 2:
                v = v[-1, :]  # shape (dim,)
            v = np.atleast_1d(v).reshape(-1)
            leg_terminal.append(v)
        leg_terminal = np.concatenate(leg_terminal)

        for ls, le, gs, ge in blocks:
            self._global_state_value[gs:ge] = leg_terminal[ls:le]

    def _build_global_offsets(self, state_def):
        """
        Build a dictionary mapping state variable identifiers to their memory offsets.

        This method creates a mapping of state variables to their corresponding positions
        in a flattened state array. Each variable is assigned a tuple representing its
        start and end indices (cursor positions) in the global state buffer.

        Parameters
        ----------
        state_def : list
            A list of tuples, each containing:
            - name (str): The name of the state variable
            - size (int): The size of the state variable
            - est_type: The estimation type
            - dyn_type: The dynamics type
            - body: An object with optional 'spice_id' attribute
            - awf: An object with optional 'frame' attribute containing 'name'

        Returns
        -------
        dict
            A dictionary where keys are tuples of (name, size, spice_id, frame_name, occurrence_index)
            and values are tuples of (start_offset, end_offset) representing the memory location
            of each state variable in the global state array.

        Examples
        --------
        If three variables are added with sizes [2, 3, 2], the returned offsets would be:
        {(var1_key, 0): (0, 2), (var2_key, 0): (2, 5), (var3_key, 0): (5, 7)}
        """
        return {
            key: (start, start + size)
            for key, start, size, _entry in Utils.enumerate_state_blocks(state_def)
        }

    def _build_scenario_state_def(self):
        """
        Build a unified state definition from all models in the mission sequence.
        This method aggregates state definitions across all models in the mission sequence,
        ensuring that each state component appears only once while preserving a deterministic
        order based on first appearance.
        The method handles duplicate components by comparing their base attributes (name, size,
        body spice_id, and frame name) and occurrence count. Components are deduplicated to
        prevent redundant state entries while maintaining the order in which they are first
        encountered across models.

        Returns
        -------
        StateDefinition
            A unified StateDefinition object constructed from the deduplicated union of all
            state components across all models in the mission sequence.

        Notes
        -----
        - Only models with a "state" attribute are considered.
        - Deduplication is based on component name, size, body spice_id, frame name, and
          occurrence count within each state list.
        - The deterministic order is preserved by iterating through models in sequence and
          adding unseen components as they appear, then stably moving static components
          after dynamic ones (and, within each, considered after estimated).
        """

        # Gather all components across all segments that have a "state"
        all_defs = []
        for model in self.mission_sequence.models:
            if hasattr(model, "state"):
                all_defs.append(list(model.state))  # list of tuples

        # Union preserving deterministic order:
        # Start from the first model's order, then append unseen components as they appear.
        union = []
        seen = set()

        for state_list in all_defs:
            occ_counter = {}
            for name, size, est_type, dyn_type, body, awf in state_list:
                base = (
                    name,
                    int(size),
                    getattr(body, "spice_id", None),
                    getattr(getattr(awf, "frame", None), "name", None),
                )
                occ = occ_counter.get(base, 0)
                occ_counter[base] = occ + 1
                key = (*base, int(occ))
                if key in seen:
                    continue
                seen.add(key)
                union.append((name, size, est_type, dyn_type, body, awf))

        return StateDefinition.from_components(self._ordered_components(union))

    @staticmethod
    def _ordered_components(components):
        """
        Stably move static components after dynamic ones and, within each,
        considered components after estimated ones.

        A later leg can add dynamic components after an earlier leg's static
        ones, which StateDefinition rejects. An already ordered list is
        returned unchanged; scenario components are located by key, not
        position.

        Parameters
        ----------
        components : list of tuple
            ``(name, size, est_type, dyn_type, body, awf)`` components.

        Returns
        -------
        list of tuple
            The same components, dynamic before static and, within each,
            estimated before considered.
        """
        return sorted(components, key=lambda c: (c[3] == "static", c[2] == "considered"))

    def _sid(self, body):
        return getattr(body, "spice_id", None)

    def _frame_name(self, awf):
        return getattr(getattr(awf, "frame", None), "name", None)

    def _comp_key(self, name, size, body, awf, occ=0):
        return (name, int(size), self._sid(body), self._frame_name(awf), int(occ))

    def _pick_primary(self, name: str):
        """
        Return (awf, epochs) for the 'primary' component history.

        Strategy:
        1) Match by primary_body.spice_id (if available) and occ==0
        2) Match by body object identity (meta['body'] == primary_body) and occ==0
        3) Fallback: first component with occ==0 regardless of body
        4) Fallback: first component with matching name
        """
        if not self._total_components:
            raise RuntimeError(
                "No propagated totals found. Call scenario.propagate() before accessing total_* properties."
            )

        pb = self.primary_body
        pb_sid = getattr(pb, "spice_id", None)

        # 1) strict match by spice_id if defined
        if pb_sid is not None:
            for key, item in self._total_components.items():
                kname, _, ksid, _, kocc = key
                if kname == name and ksid == pb_sid and kocc == 0:
                    return item["awf"], item["epochs"]

        # 2) match by body object identity (uses what you already store in meta)
        for key, item in self._total_components.items():
            meta = item.get("meta", {})
            if (
                meta.get("name") == name
                and meta.get("occ") == 0
                and meta.get("body") is pb
            ):
                return item["awf"], item["epochs"]

        # 3) first occurrence (occ==0) regardless of body
        for key, item in self._total_components.items():
            kname, _, _, _, kocc = key
            if kname == name and kocc == 0:
                return item["awf"], item["epochs"]

        # 4) any match
        for key, item in self._total_components.items():
            if key[0] == name:
                return item["awf"], item["epochs"]

        return None, None

    def _append_total_from_state(self, state_list, epochs: EpochArray, drop_last: bool):
        """
        Accumulate total histories per component key:
        key = (name, size, spice_id, frame_name, occurrence)

        state_list: list of (name,size,est_type,dyn_type,body,awf) from StateArray.state
        epochs: EpochArray for that segment
        drop_last: drop endpoint to avoid duplication at nodes
        """
        # Slice epochs. A one-sample slice yields a scalar, so keep it 1-D:
        # short segments (a two-epoch leg with its endpoint dropped at a node)
        # must accumulate like any other.
        e = epochs[:-1] if drop_last else epochs
        e_vals = np.atleast_1d(e.times.values)
        e_units = e.times.units
        e_frame = e.system

        # occurrence counting *within this state_list*
        occ_counter = {}
        for name, size, _, _, body, awf in state_list:
            base = (name, int(size), self._sid(body), self._frame_name(awf))
            occ = occ_counter.get(base, 0)
            occ_counter[base] = occ + 1

            key = (name, int(size), self._sid(body), self._frame_name(awf), int(occ))

            # Slice / expand data
            q = awf.quantity
            raw_vals = np.asarray(q.values)

            # Number of time samples retained for this segment
            n_keep = len(e_vals)

            if raw_vals.ndim == 0:
                # scalar parameter -> repeat over segment
                vals = np.full((n_keep, 1), float(raw_vals))
                end = np.full((1, 1), float(raw_vals))
            elif raw_vals.ndim == 1:
                if raw_vals.size == int(size):
                    # component vector template (e.g. static 3-vector or scalar packed as len=size)
                    vals = np.tile(raw_vals.reshape(1, -1), (n_keep, 1))
                    end = raw_vals.reshape(1, -1)
                else:
                    # already a 1D time history for scalar quantity
                    vals = raw_vals[:-1] if drop_last else raw_vals
                    vals = np.asarray(vals).reshape(-1, 1)
                    end = raw_vals[-1:].reshape(1, 1)
            else:
                # assume first dimension is time
                vals = raw_vals[:-1] if drop_last else raw_vals
                end = raw_vals[-1:]

            new_awf = ArrayWFrame(ArrayWUnits(vals, q.units), awf.frame)
            new_epochs = EpochArray(ArrayWUnits(e_vals, e_units).values, sys=e_frame)
            # Segment endpoint, kept even when dropped: a component the next
            # segment does not declare ends on it.
            seg_end = (np.atleast_1d(epochs.times.values)[-1], end)

            if key not in self._total_components:
                self._total_components[key] = {
                    "awf": new_awf,
                    "epochs": new_epochs,
                    "end": seg_end,
                    "meta": {
                        "name": name,
                        "size": int(size),
                        "body": body,
                        "frame": awf.frame,
                        "occ": int(occ),
                    },
                }
            else:
                prev_awf = self._total_components[key]["awf"]
                prev_ep = self._total_components[key]["epochs"]

                stacked_vals = np.vstack(
                    (prev_awf.quantity.values, new_awf.quantity.values)
                )
                stacked_time = np.hstack(
                    (prev_ep.times.values, new_epochs.times.values)
                )

                self._total_components[key]["awf"] = ArrayWFrame(
                    ArrayWUnits(stacked_vals, prev_awf.quantity.units), prev_awf.frame
                )
                self._total_components[key]["epochs"] = EpochArray(
                    ArrayWUnits(stacked_time, prev_ep.times.units).values,
                    sys=prev_ep.system,
                )
                self._total_components[key]["end"] = seg_end

    def _build_full_propagated_state_array(self) -> StateArray:
        """
        Build a StateArray covering the full propagated mission from _total_components.

        Uses the accumulated per-component time histories to construct a single
        StateArray whose epoch spans from the start of the first propagated leg to
        the end of the last.  Static parameters are represented by their first
        time-step value; dynamic parameters retain the full time history.  A
        dynamic parameter absent from some legs holds its value over them: the
        value it enters with before its first leg, the last one it had after.

        Returns the last-leg StateArray as a fallback if _total_components is empty.
        """
        if not self._total_components:
            return self._propagated_state_array

        _, full_epochs = self._pick_primary("position")
        if full_epochs is None:
            return self._propagated_state_array

        # Build lookup: key -> (name, size, est_type, dyn_type, body, template_awf)
        scen_def_map = {}
        occ_counter = {}
        for name, size, est_type, dyn_type, body, awf in self._scenario_full_state_def:
            base = (name, int(size), self._sid(body), self._frame_name(awf))
            occ = occ_counter.get(base, 0)
            occ_counter[base] = occ + 1
            key = (*base, int(occ))
            scen_def_map[key] = (name, size, est_type, dyn_type, body, awf)

        # Build state component list with full time-history values
        components = []
        for key, item in self._total_components.items():
            if key not in scen_def_map:
                continue
            name, size, est_type, dyn_type, body, templ_awf = scen_def_map[key]
            full_awf = item["awf"]  # ArrayWFrame with shape (N_total, dim)

            if dyn_type == "static":
                # Use only the representative single value for static parameters
                vals = np.asarray(full_awf.quantity.values)
                if vals.ndim > 1:
                    vals = vals[0]
                use_awf = ArrayWFrame(
                    ArrayWUnits(vals, full_awf.quantity.units), full_awf.frame
                )
            else:
                use_awf = full_awf
                vals = np.asarray(full_awf.quantity.values)
                t_full = np.atleast_1d(full_epochs.times.values)
                if vals.shape[0] != t_full.size:
                    t_have = np.atleast_1d(item["epochs"].times.values)
                    t_end, end = item["end"]
                    if t_end > t_have[-1]:
                        t_have = np.append(t_have, t_end)
                        vals = np.vstack((vals, end))
                    idx = np.searchsorted(t_have, t_full, side="right") - 1
                    use_awf = ArrayWFrame(
                        ArrayWUnits(
                            vals[np.clip(idx, 0, t_have.size - 1)],
                            full_awf.quantity.units,
                        ),
                        full_awf.frame,
                    )

            components.append((name, size, est_type, dyn_type, body, use_awf))

        if not components:
            return self._propagated_state_array

        # One origin for the whole array: legs after an origin switch were
        # propagated about their own
        components = self._components_about_origin(components, full_epochs)

        sd = StateDefinition.from_components(self._ordered_components(components))
        return StateArray(
            epoch=full_epochs,
            origin=self._origin,
            state=sd,
        )

    def _components_about_origin(self, components: list, epochs: EpochArray) -> list:
        """
        Re-express stacked positions and velocities about the scenario origin.

        Each leg is propagated about its own origin, so after an origin switch
        (Sun to Earth, say) the stacked samples are about the new one, while
        the full-mission :class:`StateArray` has the single origin
        :attr:`origin`. Each body's position and velocity are moved to that
        origin sample by sample (:meth:`SpiceManager.transform_states`); the
        frame is unchanged.

        Parameters
        ----------
        components : list
            ``(name, size, estimation, dynamics, owner, value)`` tuples, a
            dynamic value holding one row per epoch.
        epochs : EpochArray
            The epochs of those rows.

        Returns
        -------
        list
            The same tuples, with positions and velocities about
            :attr:`origin`. Returned as given when every leg shares it.
        """
        # Origin of each sample: that of the leg it comes from. A node shared
        # by two legs belongs to the later one, whose sample the totals keep.
        times = np.atleast_1d(np.asarray(epochs.times.values, dtype=float))
        sample_origins = np.full(times.size, self._origin, dtype=object)
        for i, ev_type in enumerate(self.mission_sequence.types):
            if ev_type not in ("Leg", "Finite Burn"):
                continue
            leg_times = self._segment_epochsTDB.get(self.mission_sequence.names[i])
            if leg_times is None:
                continue
            leg_times = np.atleast_1d(np.asarray(leg_times, dtype=float))
            in_leg = (times >= leg_times.min()) & (times <= leg_times.max())
            sample_origins[in_leg] = self.mission_sequence.props[i].prop_origin
        if all(o.name == self._origin.name for o in sample_origins):
            return components

        # Each body's position and velocity rows, moved together
        rows = {}
        for k, (name, _, _, dyn_type, body, _) in enumerate(components):
            if name in ("position", "velocity") and dyn_type != "static":
                rows.setdefault(self._sid(body), {}).setdefault(name, k)
        moved = list(components)
        for body_rows in rows.values():
            if "position" not in body_rows:
                continue
            parts = [components[body_rows["position"]]]
            if "velocity" in body_rows:
                parts.append(components[body_rows["velocity"]])
            frame = parts[0][5].frame
            columns = [
                np.asarray(part[5].quantity.convert_to(unit).values, dtype=float)
                for part, unit in zip(parts, (km, km / sec))
            ]
            states = SpiceManager.transform_states(
                epochs, np.hstack(columns), list(sample_origins), frame,
                self._origin, frame,
            )
            for j, (part, unit) in enumerate(zip(parts, (km, km / sec))):
                name, size, est_type, dyn_type, body, awf = part
                value = ArrayWUnits(states[:, 3 * j:3 * j + 3], unit)
                moved[body_rows[name]] = (
                    name, size, est_type, dyn_type, body,
                    ArrayWFrame(value.convert_to(awf.quantity.units), awf.frame),
                )
        return moved

    def propagate(self, verbose: int | bool | None = None, start_from: int = 0) -> None:
        """
        Executes the propagation of the mission sequence through all defined legs and impulsive burns.

        This version uses a SCENARIO-GLOBAL state vector (union of all components across all legs)
        as the single source of truth for initial conditions and continuity across segments.

        Key behaviors:

        - A full run (``start_from=0``) starts from the scenario initial
          condition, the one set at construction or by the last
          reinitialization, and replaces the outputs of the previous run;
          calling it twice gives the same result.

        - For each Leg/Finite Burn:

          * build the leg-to-global mapping
          * extract leg IC from global vector
          * apply any pending impulsive burn to BOTH (global and leg IC) consistently
          * hand the previous leg's final state over in the integrated
            coordinates (see :meth:`_update_integrated_state`), and with
            ``map_STM_to_t0`` its final STM (:meth:`_update_integrated_stm`),
            so that a relative orbit keeps the digits the global vector,
            referred to the origin, rounds away
          * propagate
          * update global vector from terminal propagated state

        - For each Impulsive Burn:

          * snapshot segment outputs
          * store pending dv to be applied at next leg
          * (global velocity is updated at the next leg, using that leg's velocity key)

        Parameters
        ----------
        verbose : int, bool or None, optional
            Verbosity, as in :class:`~scarabaeus.Verbosity`: 0 prints nothing,
            1 one line for the scenario, 2 each segment's progress, initial
            condition, propagation and the global state after it. ``False`` is
            0 and ``True`` 2. Defaults to ``None``, the library default.
        start_from : int, optional
            Index into the mission sequence to start propagating from. Segments
            before it are not re-propagated and keep their cached results.
            Default is 0, which propagates the whole sequence.

        Notes
        -----
        - ``start_from == 0`` rewinds the global state to the initial
          condition, clears any pending impulsive dv, the outputs of the
          previous run and the leg-to-leg chain (:meth:`_reset_chain`), and
          resets each body's mass history. ``start_from > 0`` does none of this
          and continues from the state already in place, with the final STM of
          the last propagated segment before ``start_from``
          (:meth:`_restore_chain`).
        - ``start_from > 0`` is therefore meant to follow
          :meth:`modify_maneuver`, which restores the global state to the
          terminal of the last segment before the index it returns and clears
          every cache from that index onward. Pass that index as
          ``start_from``.
        """

        # ----------------------------
        # Local helpers
        # ----------------------------
        def _get_component_awf(state_list, comp_name: str):
            for name, *_, awf in state_list:
                if name == comp_name:
                    return awf
            raise StopIteration(
                f"Component '{comp_name}' not found in propagated StateArray.state"
            )

        def _first_velocity_key(leg_offsets: dict):
            # leg_offsets keys are (name, size, sid, frame_name, occ)
            vel_keys = [k for k in leg_offsets.keys() if k[0] == "velocity"]
            if len(vel_keys) == 0:
                return None
            # Deterministic choice: smallest occ then smallest sid then frame_name
            vel_keys.sort(
                key=lambda k: (k[4], k[2] if k[2] is not None else -1, str(k[3]))
            )
            return vel_keys[0]

        level = Verbosity.resolve(verbose)
        # The legs' propagations are stages of the scenario
        inner = Verbosity.inner(level)
        started = time.perf_counter()
        if level >= Verbosity.FULL:
            Verbosity.banner(
                f"ScenarioSetup: propagating '{self.mission_sequence.name}', segments "
                f"{start_from + 1}-{self.len_sequence} of {self.len_sequence}"
            )

        # ----------------------------
        # Leg-to-leg bookkeeping
        # ----------------------------
        # A burn's dv is applied to global at the NEXT leg, once we know the
        # leg's velocity key mapping.
        if start_from == 0:
            # A repeated run (every filter iteration) must not inherit the
            # last run's final STM or a trailing burn.
            self._reset_chain()

            # Every full run starts from the scenario initial condition. The
            # loop below overwrites the global vector with each leg's terminal
            # state, so a second propagate() without a reinitialization in
            # between continued from the last run's end state, and stacked its
            # totals onto that run's.
            self._global_state_value = self._x_ic.copy()
            self._reset_outputs()
        else:
            # The segments before start_from keep their outputs, and the first
            # one propagated again continues from the last of them, not from
            # the last segment of the previous run.
            self._restore_chain(start_from)

        # ---------------------------------
        # Initialize "previous" leg context (for burn snapshots)
        # ---------------------------------
        last_r = None
        last_v = None
        last_par = None
        last_stms = None
        last_integrated_stms = None
        last_epochs = None
        last_leg_offsets = (
            None  # store offsets from last propagated leg (useful for dv routing)
        )

        # Each leg starts from the mass profile the previous leg fitted onto the
        # spacecraft, so a repeated propagation of this sequence (every filter
        # iteration) must first rewind the spacecraft to its initial mass.
        # Otherwise the first leg inherits the previous run's final mass.
        # A partial propagation (start_from > 0) must not rewind: the segments
        # before start_from are not re-propagated, and modify_maneuver has
        # already truncated the mass history to exactly the profiles they fitted.
        if start_from == 0:
            reset_bodies = set()
            for sequence in range(self.len_sequence):
                if self.mission_sequence.types[sequence] not in ("Leg", "Finite Burn"):
                    continue
                body = self.mission_sequence.props[sequence].primary_body
                if id(body) not in reset_bodies:
                    reset_bodies.add(id(body))
                    body.reset_mass_history()

        # Loop through mission sequence
        for sequence in range(start_from, self.len_sequence):

            seg_type = self.mission_sequence.types[sequence]
            seg_name = self.mission_sequence.names[sequence]
            if level >= Verbosity.FULL:
                Verbosity.heading(
                    f"ScenarioSetup: segment {sequence + 1} of {self.len_sequence}, "
                    f"'{seg_name}' ({seg_type})"
                )

            # ============================================================
            # 1) Legs / Finite burns (propagated arcs)
            # ============================================================
            if seg_type in ("Leg", "Finite Burn"):

                epochs = self.mission_sequence.epochs_vec[sequence]
                self.propagator = self.mission_sequence.props[sequence]
                atol = self.propagator.atol
                rtol = self.propagator.rtol
                leg_model = self.mission_sequence.models[sequence]

                # -------------------------
                # Build / refresh leg->global mapping for this segment
                # -------------------------
                leg_state = leg_model.state  # list of tuples
                leg_offsets = self._build_global_offsets(leg_state)

                map_blocks = []
                for leg_key, (ls, le) in leg_offsets.items():
                    if leg_key not in self._scenario_index_map:
                        raise KeyError(
                            f"Leg component key {leg_key} not found in scenario index map. "
                            "Scenario union state_def is missing a component present in this leg."
                        )
                    gs, ge = self._scenario_index_map[leg_key]
                    map_blocks.append((ls, le, gs, ge))
                self._leg_to_global_maps[seg_name] = map_blocks

                # -------------------------
                # If there is a pending impulsive burn, apply it to the GLOBAL state now
                # (so scenario-global state is correct at the burn node)
                # -------------------------
                # ((leg start, leg end) of the velocity it went to, dv), for
                # the integrated initial state of this leg
                node_dv = None
                if self._pending_dv_vals is not None:
                    vel_key = _first_velocity_key(leg_offsets)
                    if vel_key is None:
                        raise RuntimeError(
                            "Pending delta-v exists but this leg has no 'velocity' component."
                        )
                    gs, ge = self._scenario_index_map[vel_key]
                    if (ge - gs) != 3:
                        raise RuntimeError(
                            f"Velocity block is not 3D (size={ge-gs}); cannot apply delta-v safely."
                        )
                    # Units/frame checks are already enforced at burn time; we just apply numeric dv here
                    self._global_state_value[gs:ge] = (
                        self._global_state_value[gs:ge] + self._pending_dv_vals
                    )
                    node_dv = (leg_offsets[vel_key], self._pending_dv_vals)

                    # clear pending dv
                    self._pending_dv_vals = None
                    self._pending_dv_units = None
                    self._pending_dv_frame_name = None

                # -------------------------
                # Extract leg IC from scenario-global vector
                # -------------------------
                leg_state_list = self._extract_leg_state_from_global(
                    leg_state, seg_name
                )

                # -------------------------
                # Convert position/velocity if origin changed between legs.
                # Find the last real propagated leg's origin to compare against.
                # -------------------------
                leg_origin = self.mission_sequence.props[sequence].prop_origin
                prev_origin = None
                for k in range(sequence - 1, -1, -1):
                    if self.mission_sequence.types[k] in ("Leg", "Finite Burn"):
                        prev_origin = self.mission_sequence.props[k].prop_origin
                        break
                if prev_origin is None:
                    prev_origin = leg_origin  # first leg, no conversion needed

                origins_differ = (
                    leg_origin is not None
                    and prev_origin is not None
                    and getattr(leg_origin, "name", None)
                    != getattr(prev_origin, "name", None)
                )

                if origins_differ:
                    t_boundary = float(epochs[0].times.values)
                    frame_name = getattr(leg_state_list[0][5].frame, "name", "J2000")
                    # get_state(new_origin w.r.t. prev_origin) then subtract
                    # works in both directions:
                    #   Sun->Mars: subtract pos(Mars w.r.t. Sun)
                    #   Mars->Sun: subtract pos(Sun w.r.t. Mars) = add pos(Mars w.r.t. Sun)
                    offset_state = SpiceManager.get_state(
                        leg_origin.name,
                        t_boundary,
                        frame_name,
                        prev_origin.name,
                    )
                    offset_pos = np.asarray(offset_state.values[0:3])
                    offset_vel = np.asarray(offset_state.values[3:6])

                    converted = []
                    for name, size, est_type, dyn_type, body, awf in leg_state_list:
                        if name == "position":
                            vals = np.asarray(awf.quantity.values) - offset_pos
                            new_awf = ArrayWFrame(
                                ArrayWUnits(vals, awf.quantity.units), awf.frame
                            )
                            converted.append(
                                (name, size, est_type, dyn_type, body, new_awf)
                            )
                        elif name == "velocity":
                            vals = np.asarray(awf.quantity.values) - offset_vel
                            new_awf = ArrayWFrame(
                                ArrayWUnits(vals, awf.quantity.units), awf.frame
                            )
                            converted.append(
                                (name, size, est_type, dyn_type, body, new_awf)
                            )
                        else:
                            converted.append(
                                (name, size, est_type, dyn_type, body, awf)
                            )
                    leg_state_list = converted

                # -------------------------
                # STM sized/mapped to this leg definition. Mapped before the
                # leg IC is built: _state_vector_old must still hold the
                # previous leg's layout, the one _STM_old is expressed in.
                # -------------------------
                new_STM = self._update_stm(leg_state)

                # Create fresh StateArray for this leg
                leg_ic = StateArray(
                    epoch=epochs[0],
                    origin=self.mission_sequence.props[sequence].prop_origin,
                    state=StateDefinition.from_components(leg_state_list),
                )

                # -------------------------
                # Initialize and propagate
                # -------------------------
                if level >= Verbosity.FULL:
                    print(f"  initial state at {epochs[0]}:")
                    for (
                        name,
                        size,
                        est_type,
                        dyn_type,
                        body,
                        awf,
                    ) in leg_ic.state:
                        sid = getattr(body, "spice_id", None)
                        frame = getattr(getattr(awf, "frame", None), "name", None)
                        vals = np.asarray(awf.quantity.values).reshape(-1)
                        head = vals[: min(vals.size, 6)]
                        print(
                            f"    {name:<12s} n={int(size):2d} sid={sid} frame={frame} vals[:6]={head}"
                        )

                # A deferred segment declares only its bounds: integrate between
                # them and let the integrator choose the samples in between.
                deferred = bool(self.mission_sequence.deferred_grids[sequence])
                tspan_leg = (epochs[0], epochs[-1]) if deferred else epochs

                self.propagator.reinitialize(
                    state_vector=leg_ic,
                    tspan=tspan_leg,
                    STM0=new_STM,
                    atol=atol,
                    rtol=rtol,
                    dormant_parameters=self._dormant_parameters[sequence],
                )
                if (
                    self.map_STM_to_t0
                    and self._integrated_STM_old is not None
                    and self.propagator.propagate_STM
                ):
                    # The same initial STM, mapped in the integrated
                    # coordinates: STM0 alone lacks the coupling digits
                    self.propagator.integrated_STM0 = self._update_integrated_stm(
                        leg_state
                    )
                # The initial state too: leg_ic, referred to the origin, lacks
                # the digits of a relative orbit. None leaves the leg to center
                # leg_ic itself, as across an origin change, where the state
                # takes a SPICE offset instead.
                self.propagator.integrated_state0 = (
                    None
                    if origins_differ
                    else self._update_integrated_state(leg_state, seg_name, node_dv)
                )

                # The burn now sits in this leg's initial STM; the global state
                # took its dv above.
                self._delta_v = None

                # The leg prints at most at the scenario's stage level, for
                # this run only: it keeps its own display_progress setting
                with Verbosity.scope(inner):
                    self.propagator.propagate()
                sa = self.propagator.propagated_state_array
                self._propagated_state_array = sa

                # Adopt the grid the integrator produced, so that everything
                # downstream (SPK segments, measurements, filters) sees the
                # epochs the states actually sit on.
                if deferred:
                    epochs = sa.epoch
                    self.mission_sequence.adopt_propagated_grid(sequence, epochs)
                    if level >= Verbosity.FULL:
                        print(f"  grid: {len(epochs)} integrator-chosen epochs adopted")

                # -------------------------
                # Update scenario-global vector from terminal propagated state
                # -------------------------
                self._update_global_from_leg_terminal(leg_state, seg_name, sa.state)

                # useful printout to know what the global state vector looks like at each node,
                # and to verify the leg->global mapping is correct
                if level >= Verbosity.FULL:
                    print("  global state at the end of the segment:")
                    for key, (gs, ge) in self._scenario_index_map.items():
                        print(
                            f"    key={key} -> global[{gs}:{ge}] = {self._global_state_value[gs:ge]}"
                        )

                # -------------------------
                # Update legacy tracking variable
                # -------------------------
                self._state_size_old = sum(int(t[1]) for t in leg_state)
                # DEAD CODE (unused, verified via vulture + repo-wide search): no callers found
                # self._et_old = epochs[-1]

                # Update state_vector_old to terminal state (needed by _update_stm and _merge_state_list_with_old)
                terminal_state_list = self._extract_leg_state_from_global(
                    leg_state, seg_name
                )
                self._state_vector_old = StateArray(
                    epoch=epochs[-1],
                    origin=self.mission_sequence.props[sequence].prop_origin,
                    state=StateDefinition.from_components(terminal_state_list),
                )

                # -------------------------
                # Extract core components
                # -------------------------
                r = _get_component_awf(sa.state, "position")
                v = _get_component_awf(sa.state, "velocity")

                # "parameters" (optional legacy output): keep as list of components, not flattened
                # to avoid object stacking issues.
                other_components = [
                    (name, awf)
                    for name, *_, awf in sa.state
                    if name not in ("position", "velocity")
                ]
                par = other_components if len(other_components) > 0 else None

                if not self.propagator.propagate_STM:
                    stms = integrated_stms = None
                elif self.propagator.structured_STM is not None:
                    # Kept factored: one record gives the STM both referred to
                    # the origin and in the integrated coordinates, and the
                    # full matrices are rebuilt only where they are read
                    stms = integrated_stms = self.propagator.structured_STM
                else:
                    stms = self.propagator.STM
                    integrated_stms = self.propagator.integrated_STM

                # Update STM_old from last propagated STM (needed by _update_stm at next node)
                if stms is not None:
                    self._STM_old = self._final_stm(stms)
                    self._integrated_STM_old = Trajectory.stm_at(
                        integrated_stms, -1, integrated=True
                    )
                else:
                    self._STM_old = None
                    self._integrated_STM_old = None

                # The final state in the integrated coordinates, for the next
                # leg's initial one (see _update_integrated_state)
                self._integration_transform_old = (
                    self.propagator.integration_transform(),
                    self.propagator.integration_transform(inverse=True),
                )
                self._integrated_state_old = (
                    np.asarray(
                        self.propagator.integrated_state.quantity.values,
                        dtype=float,
                    )[-1, :].copy(),
                    self._leg_to_global_maps[seg_name],
                )

                # -------------------------
                # Store per-segment outputs
                # -------------------------
                self.segment_positions[seg_name] = r
                self.segment_velocities[seg_name] = v
                self.segment_parameters[seg_name] = par
                self._segment_states[seg_name] = sa.state
                self.segment_STMs[seg_name] = stms
                self._segment_integrated_STMs[seg_name] = integrated_stms
                self.segment_epochsTDB[seg_name] = epochs.times.values

                # -------------------------
                # Store concatenated totals
                # -------------------------
                drop_last = sequence != self.len_sequence - 1
                self._append_total_from_state(sa.state, epochs, drop_last=drop_last)

                # Legacy histories
                self._STM.append(stms)
                self._total_parameters.append(par if par is not None else None)

                # Update last-context for subsequent impulsive burn snapshot
                last_r, last_v, last_par, last_stms, last_epochs = (
                    r,
                    v,
                    par,
                    stms,
                    epochs,
                )
                last_integrated_stms = integrated_stms
                last_leg_offsets = leg_offsets

            # ============================================================
            # 2) Impulsive Burn event (no propagation)
            # ============================================================
            if seg_type == "Impulsive Burn":

                if last_r is None or last_v is None or last_epochs is None:
                    raise RuntimeError(
                        f"Encountered Impulsive Burn '{seg_name}' before any propagated leg. "
                        "Burn events must follow a Leg/Finite Burn."
                    )

                model = self.mission_sequence.models[sequence]
                if level >= Verbosity.FULL:
                    print(f"  {model}")

                # Store delta_v model to be applied at the next leg initialization
                self._delta_v = model

                # Snapshot pre-burn r/v
                r_last_vals = np.asarray(last_r.quantity.values)[-1, :].reshape(
                    3,
                )
                v_last_vals = np.asarray(last_v.quantity.values)[-1, :].reshape(
                    3,
                )

                r_last_awf = ArrayWFrame(
                    ArrayWUnits(r_last_vals, last_r.quantity.units), last_r.frame
                )
                v_last_awf = ArrayWFrame(
                    ArrayWUnits(v_last_vals, last_v.quantity.units), last_v.frame
                )

                self._segment_positions[seg_name] = r_last_awf
                self._segment_velocities[seg_name] = v_last_awf  # pre-burn snapshot

                # Extract delta-v as 3-vector
                dv = model.delta_v

                if hasattr(dv, "quantity"):
                    dv_vals = np.asarray(dv.quantity.values).reshape(
                        3,
                    )
                    dv_units = dv.quantity.units
                    dv_frame = getattr(dv, "frame", None)
                else:
                    dv_vals = np.asarray(dv.values).reshape(
                        3,
                    )
                    dv_units = dv.units
                    dv_frame = None

                # Frame + units checks
                if dv_frame is not None:
                    if getattr(dv_frame, "name", None) != getattr(
                        last_v.frame, "name", None
                    ):
                        raise TypeError(
                            "delta_v frame must match velocity frame. "
                            f"Got dv.frame={getattr(dv_frame, 'name', None)} and v.frame={getattr(last_v.frame, 'name', None)}."
                        )

                if getattr(model, "base_frame", None) is not None:
                    if getattr(model.base_frame, "name", None) != getattr(
                        last_v.frame, "name", None
                    ):
                        raise TypeError(
                            "The base frame of delta_v and the velocity must be the same. "
                            f"Got dv base_frame={getattr(model.base_frame, 'name', None)} "
                            f"and v.frame={getattr(last_v.frame, 'name', None)}."
                        )

                if dv_units != last_v.quantity.units:
                    raise TypeError(
                        "delta_v units must match velocity units. "
                        f"Got dv.units={dv_units} and v.units={last_v.quantity.units}."
                    )

                # Post-burn velocity snapshot (for logs)
                v_post_vals = v_last_vals + dv_vals
                v_post_awf = ArrayWFrame(
                    ArrayWUnits(v_post_vals, last_v.quantity.units), last_v.frame
                )
                self._segment_velocities[seg_name] = v_post_awf

                # Store pending dv numerically; apply to global at next leg
                self._pending_dv_vals = dv_vals
                self._pending_dv_units = dv_units
                self._pending_dv_frame_name = (
                    getattr(dv_frame, "name", None)
                    if dv_frame is not None
                    else getattr(last_v.frame, "name", None)
                )

                # Parameters at burn time (legacy): keep as already stored from last leg
                self._segment_parameters[seg_name] = (
                    last_par if last_par is not None else None
                )

                # STM snapshots at burn time, origin-referred and integrated
                for store, last, integrated in (
                    (self._segment_STMs, last_stms, False),
                    (self._segment_integrated_STMs, last_integrated_stms, True),
                ):
                    if last is not None and (
                        hasattr(last, "quantity") or Trajectory.is_structured_stm(last)
                    ):
                        final = self._final_stm(last, integrated)
                        store[seg_name] = ArrayWFrame(
                            ArrayWUnits(
                                np.asarray(final.quantity.values).ravel(),
                                final.quantity.units,
                            ),
                            final.frame,
                        )
                    else:
                        store[seg_name] = None

                # Epoch at burn time: keep consistent type (array)
                self._segment_epochsTDB[seg_name] = np.atleast_1d(
                    last_epochs.times.values[-1]
                )

        # Build and cache the full-mission StateArray from all accumulated legs
        self._full_propagated_state_array = self._build_full_propagated_state_array()

        if level >= Verbosity.SUMMARY:
            print(
                f"ScenarioSetup: '{self.mission_sequence.name}' propagated, segments "
                f"{start_from + 1}-{self.len_sequence} of {self.len_sequence}, "
                f"{time.perf_counter() - started:.1f} s"
            )

    def _merge_state_list_with_old(self, new_list: list) -> list:
        """
        Merge a new state list with the previous state vector, inheriting values from old parameters.
        This method matches parameters in the new list with those from the previous state vector
        using a composite key of (parameter name, spice_id, size). For matched parameters, the
        previous quantity values are inherited; for new parameters, their initial condition values
        are used. All parameters are wrapped in new ArrayWFrame objects.

        Parameters
        ----------
        new_list : list
            A list of tuples, each containing:

            - cname (str): Parameter name
            - csize: Parameter size
            - cest: Parameter estimate
            - cdyn: Parameter dynamics
            - cbody: Body object (may have spice_id attribute)
            - cawf (ArrayWFrame): Parameter with quantity and frame information

        Returns
        -------
        list
            A list of updated tuples with the same structure as new_list, where each
            tuple contains (cname, csize, cest, cdyn, cbody, new_awf) with new_awf
            containing inherited or initial quantity values.
        """

        def _sid(body):
            return getattr(body, "spice_id", None)

        # Build lookup map from previous state
        prev_map = {}
        for pname, psize, _, _, pbody, pawf in self._state_vector_old.state:
            key = (pname, _sid(pbody), int(psize))
            prev_map[key] = pawf

        updated = []

        for cname, csize, cest, cdyn, cbody, cawf in new_list:

            key = (cname, _sid(cbody), int(csize))

            if key in prev_map:
                # Inherit previous value
                prev_awf = prev_map[key]
                values = prev_awf.quantity.values
            else:
                # Truly new parameter → use its own initial condition
                values = cawf.quantity.values

            new_awf = ArrayWFrame(
                ArrayWUnits(values, cawf.quantity.units),
                cawf.frame,
            )

            updated.append((cname, csize, cest, cdyn, cbody, new_awf))

        return updated

    def _update_stm(self, new_list: list):
        """
        Updates the State Transition Matrix (STM) to match a new state vector layout.

        This method constructs a new STM matrix based on the provided `new_list` layout,
        copying matching blocks and cross-partials from the previous STM if available.
        It also handles injection of maneuver delta-v blocks if specified.

        Parameters
        ----------
        new_list : list
            The new state vector layout, where each element is a tuple
            containing (name, size, ..., body, ...). The layout determines the block
            structure of the STM.

        Returns
        -------
        np.ndarray
            The updated STM matrix, sized according to the new state vector layout.

        Raises
        ------
        ValueError
            If the previous STM matrix (`STM_old`) is not square.

        Notes
        -----
        - If no previous STM exists or mapping is disabled, returns an identity matrix,
          with optional delta-v maneuver injection.
        - Matching blocks are copied by (name, spice_id) and occurrence index.
        - Cross-partials between matching blocks are also copied.
        - Delta-v maneuver blocks ("dv_man", "dv_man1", "dv_man2") are injected into
          corresponding velocity blocks if `self.delta_v` is set.
        """

        new_state_size = sum(int(t[1]) for t in new_list)

        if self._STM_old is None or not self.map_STM_to_t0:
            # First leg, or no mapping: identity (+ dv_man tweak below)
            new_STM = np.eye(new_state_size)
        else:
            # Build old layout maps using the *existing* state_vector_old.state (previous definition)
            old_list = list(self._state_vector_old.state)

            # Old STM numeric matrix (support ArrayWFrame/ArrayWUnits or ndarray)
            try:
                STM_old_mat = np.asarray(self._STM_old.quantity.values, dtype=float)
            except Exception:
                STM_old_mat = np.asarray(self._STM_old, dtype=float)

            # Safety: ensure square
            if STM_old_mat.ndim != 2 or STM_old_mat.shape[0] != STM_old_mat.shape[1]:
                raise ValueError(
                    f"STM_old must be square, got shape {STM_old_mat.shape}."
                )

            # Reorder/select the old STM into the new layout: Phi' = Q Phi Q^T, with
            # an identity block for any newly augmented states. The Q operator matches
            # blocks on (name, spice_id, occurrence) — same convention as before.
            Q, _q_n, q_new_blocks = Utils.build_reorder_operator(old_list, new_list)
            new_STM = Utils.reorder_stm(Q, STM_old_mat, q_new_blocks)

        # dv_man -> MTM injection
        for v, dv in self._dv_injections(new_list):
            new_STM[v, dv] = np.eye(min(v.stop - v.start, dv.stop - dv.start))

        return new_STM

    def _update_integrated_stm(self, new_list: list) -> np.ndarray:
        """
        The initial STM of the leg laid out as ``new_list`` in its integrated
        coordinates, mapped from the previous leg's final one.

        :meth:`_update_stm` gives :math:`\\Phi_0 = Q \\Phi_1 Q^T + E`, from the
        previous leg's final origin-referred :math:`\\Phi_1`, with ``E`` the
        identity on states new to this leg. With the two legs integrating
        :math:`W = T \\Phi T^{-1}` (see
        :meth:`~scarabaeus.Propagator.integration_transform`), the same
        matrix in this leg's coordinates follows from the previous leg's
        final :math:`W_1` directly:

        .. math::

            W_0 = T_2 \\Phi_0 T_2^{-1}
                = M W_1 N + T_2 E T_2^{-1}, \\quad
            M = T_2 Q T_1^{-1}, \\quad N = T_1 Q^T T_2^{-1}.

        ``M`` and ``N`` are formed first, from the 0 and :math:`\\pm 1`
        entries of ``Q`` and the ``T``, so they are exact; when both legs
        center the same bodies they are ``Q`` and :math:`Q^T`, and the blocks
        of :math:`W_1` are carried over unchanged. Going through
        :math:`\\Phi_1` instead loses the coupling of a body to its center,
        which :math:`\\Phi_1` holds only as the difference of two nearly
        equal sensitivities. Each burn block of :meth:`_dv_injections`,
        :math:`\\Phi_0[v, \\Delta v] = I`, is then set through
        :math:`W_0 \\mathrel{+}= T_2[:, v]\\, D\\, T_2^{-1}[\\Delta v, :]` with
        :math:`D = I - \\Phi_0[v, \\Delta v]`.

        Parameters
        ----------
        new_list : list
            The new leg's state layout, as for :meth:`_update_stm`.

        Returns
        -------
        np.ndarray
            ``(n, n)`` matrix for :attr:`~scarabaeus.Propagator.integrated_STM0`
            of the leg propagator, already reinitialized for this leg.
        """
        old_list = list(self._state_vector_old.state)
        T1, T1_inv = self._integration_transform_old
        T2 = self.propagator.integration_transform()
        T2_inv = self.propagator.integration_transform(inverse=True)

        Q, _, new_blocks = Utils.build_reorder_operator(old_list, new_list)
        n_old = Q.shape[1]
        E = Utils.reorder_stm(Q, np.zeros((n_old, n_old)), new_blocks)
        M = T2 @ Q @ T1_inv
        N = T1 @ Q.T @ T2_inv
        W0 = M @ self._integrated_STM_old @ N + T2 @ E @ T2_inv

        # dv_man -> MTM injection, in this leg's coordinates
        for v, dv in self._dv_injections(new_list):
            k = min(v.stop - v.start, dv.stop - dv.start)
            D = np.eye(k) - T2_inv[v, :] @ W0 @ T2[:, dv]
            W0 += T2[:, v] @ D @ T2_inv[dv, :]

        return W0

    def _update_integrated_state(
        self, new_list: list, seg_name: str, node_dv: tuple | None
    ) -> np.ndarray | None:
        """
        The initial state of leg ``seg_name`` in its integrated coordinates,
        mapped from the previous leg's final one.

        The leg's initial state :math:`y_0` is read from the scenario-global
        vector: the previous leg's final :math:`y_1` where that leg wrote it,
        plus a burn's :math:`\\Delta v` on its velocity, and values set
        before that leg elsewhere. So :math:`y_0 = S y_1 + f`, with ``S``
        selecting the entries handed over and ``f`` holding the others and
        the burn. With the two legs integrating :math:`z = T y` (see
        :meth:`~scarabaeus.Propagator.integration_transform`), the same
        state in this leg's coordinates follows from the previous leg's final
        :math:`z_1` directly:

        .. math::

            z_0 = T_2 y_0 = M z_1 + T_2 f, \\quad M = T_2 S T_1^{-1}.

        ``M`` is formed first, from the 0 and :math:`\\pm 1` entries of
        ``S`` and the ``T``, so it is exact; when both legs center the same
        bodies it is ``S``, and the entries of :math:`z_1` are carried over
        unchanged. Going through :math:`y_1` instead rounds a relative orbit
        to the precision of its center's distance from the origin (see
        :attr:`~scarabaeus.Propagator.integrated_state`).

        Parameters
        ----------
        new_list : list
            The new leg's state layout, as for :meth:`_update_stm`.
        seg_name : str
            The new leg's segment name, its key in ``_leg_to_global_maps``.
        node_dv : tuple or None
            ``((start, end), dv)``: the burn applied at this node and the
            leg's velocity entries it went to; None without a burn.

        Returns
        -------
        np.ndarray or None
            Full-layout vector for
            :attr:`~scarabaeus.Propagator.integrated_state0` of the leg
            propagator, already reinitialized for this leg. None on the first
            leg. The scenario-global vector holds the legs' states in the
            frame they integrate in (see
            :meth:`_models_in_base_frame_and_units`), so it and the
            integrated coordinates agree entry by entry.
        """
        if self._integrated_state_old is None:
            return None
        z1, maps_old = self._integrated_state_old
        T1_inv = self._integration_transform_old[1]
        T2 = self.propagator.integration_transform()

        # The leg's own initial state supplies the entries not handed over
        f = np.asarray(
            self.propagator.full_state_vector.values0.values, dtype=float
        ).reshape(-1).copy()
        S = np.zeros((f.size, z1.size))
        handed_over = {(gs, ge): ls for ls, _, gs, ge in maps_old}
        carried = np.zeros(f.size, dtype=bool)
        for ls, le, gs, ge in self._leg_to_global_maps[seg_name]:
            if (gs, ge) in handed_over:
                ls_old = handed_over[(gs, ge)]
                S[ls:le, ls_old : ls_old + le - ls] = np.eye(le - ls)
                carried[ls:le] = True
        f[carried] = 0.0

        # A burn on a velocity handed over is added here; on any other, the
        # leg's initial state already holds it, from the global vector
        if node_dv is not None:
            (ls, le), dv = node_dv
            if carried[ls:le].all():
                f[ls:le] = dv

        return (T2 @ S @ T1_inv) @ z1 + T2 @ f

    def _dv_injections(self, new_list: list) -> list:
        """
        Where the pending impulsive burn enters the initial STM of the leg laid
        out as ``new_list``.

        Each dv parameter (``dv_man``, ``dv_man1``, ``dv_man2``) pairs with the
        velocity of its own body, else with the first velocity of the layout;
        the leg's initial :math:`\\partial v / \\partial \\Delta v` there is
        the identity.

        Parameters
        ----------
        new_list : list
            The new leg's state layout, as for :meth:`_update_stm`.

        Returns
        -------
        list of (slice, slice)
            ``(velocity rows, dv columns)`` per pair, in order; empty without a
            pending burn.
        """
        if self.delta_v is None:
            return []

        # (name, spice_id) -> (start, size) of its first occurrence
        blocks = {}
        cursor = 0
        for name, size, _, _, body, _ in new_list:
            blocks.setdefault((name, getattr(body, "spice_id", None)), (cursor, int(size)))
            cursor += int(size)

        velocities = [key for key in blocks if key[0] == "velocity"]
        pairs = []
        if not velocities:
            return pairs
        for dv_name in ("dv_man", "dv_man1", "dv_man2"):
            for key in [key for key in blocks if key[0] == dv_name]:
                velocity = (
                    ("velocity", key[1])
                    if ("velocity", key[1]) in blocks
                    else velocities[0]
                )
                v0, v_size = blocks[velocity]
                d0, d_size = blocks[key]
                pairs.append((slice(v0, v0 + v_size), slice(d0, d0 + d_size)))
        return pairs

    def _reset_chain(self) -> None:
        """
        Forget what one leg hands the next: the previous leg's layout, final
        STMs and final integrated state, and a burn not yet applied.

        :meth:`propagate` starts from here, so that a repeated run (every
        filter iteration) maps its first leg from the identity, not from the
        last run's final STM, and does not apply a trailing burn of that run.
        """
        self._state_size_old = self.mission_sequence.states_n[0]
        self._state_vector_old = self.mission_sequence.models[0]
        self._STM_old = None
        self._integrated_STM_old = None
        self._integrated_state_old = None
        self._integration_transform_old = None
        self._delta_v = None
        self._pending_dv_vals = None
        self._pending_dv_units = None
        self._pending_dv_frame_name = None

    def _restore_chain(self, start_from: int) -> None:
        """
        Set what one leg hands the next to what the last propagated segment
        before ``start_from`` handed over, for ``propagate(start_from)``.

        Without it the first leg propagated again would continue from the
        previous run's last leg: its layout, its final STM and its final
        integrated state, not those of the segment it follows.

        Parameters
        ----------
        start_from : int
            Sequence index :meth:`propagate` restarts from.

        Notes
        -----
        - The layout and the final STM are read from that segment's model and
          cached outputs. With no propagated segment before ``start_from``, or
          none cached, the chain is reset (:meth:`_reset_chain`).
        - The final state in the integrated coordinates is not cached, so the
          leg starts from the global vector, which :meth:`modify_maneuver`
          restores to that segment's terminal, and its initial STM in the
          integrated coordinates follows from the origin-referred one.
        - A burn not yet applied is dropped, as :meth:`_reset_chain` does.
        """
        self._reset_chain()
        previous_idx = next(
            (
                idx
                for idx in range(start_from - 1, -1, -1)
                if self.mission_sequence.types[idx] in ("Leg", "Finite Burn")
            ),
            None,
        )
        if previous_idx is None:
            return
        previous_name = self.mission_sequence.names[previous_idx]
        if previous_name not in self._leg_to_global_maps:
            return

        previous_state = self.mission_sequence.models[previous_idx].state
        self._state_size_old = sum(int(t[1]) for t in previous_state)
        self._state_vector_old = StateArray(
            epoch=self.mission_sequence.epochs_vec[previous_idx][-1],
            origin=self.mission_sequence.props[previous_idx].prop_origin,
            state=StateDefinition.from_components(
                self._extract_leg_state_from_global(previous_state, previous_name)
            ),
        )

        stms = self._segment_STMs.get(previous_name)
        if stms is not None:
            self._STM_old = self._final_stm(stms)

    @staticmethod
    def _final_stm(stms, integrated: bool = False) -> ArrayWFrame:
        """
        The last matrix of a leg's STM history, with its units and frame.

        Parameters
        ----------
        stms : ArrayWFrame or dict
            One flattened matrix per epoch (``Propagator.STM``), or a
            structured history (``Propagator.structured_STM``).
        integrated : bool, optional
            For a structured history, the matrix in the integrated
            coordinates. Default False.

        Returns
        -------
        ArrayWFrame
            ``(n, n)`` matrix.
        """
        if Trajectory.is_structured_stm(stms):
            units, frame = stms["units"], stms["frame"]
        else:
            units, frame = stms.quantity.units, stms.frame
        return ArrayWFrame(
            ArrayWUnits(Trajectory.stm_at(stms, -1, integrated=integrated), units),
            frame,
        )

    def _reset_outputs(self) -> None:
        """
        Empty what :meth:`propagate` fills: the per-segment outputs, the
        concatenated totals and the STM history.

        The totals are stacked leg by leg onto what they already hold, so a
        run must start from empty ones or it doubles the previous run's.
        """
        names = self.mission_sequence.names
        self._segment_positions = {segment: None for segment in names}
        self._segment_velocities = {segment: None for segment in names}
        self._segment_parameters = {segment: None for segment in names}
        # Full propagated state per leg: names, owners, dynamics and values
        self._segment_states = {segment: None for segment in names}
        self._segment_STMs = {segment: None for segment in names}
        self._segment_integrated_STMs = {segment: None for segment in names}
        self._segment_epochsTDB = {segment: None for segment in names}
        self._total_components = {}
        self._total_parameters = []
        self._STM = []
        self._full_propagated_state_array = None
        self._propagated_state_array = None

    def _reinitialize_scenario_state_def(
        self,
        new_state_def: StateDefinition,
        *,
        refill_from_models: bool = True,
        update_models: bool = True,
        update_states_n: bool = False,
    ) -> None:
        """
        Reinitialize the scenario state definition and propagate changes throughout the mission sequence.
        This method performs a comprehensive state schema migration that:

        1. Snapshots the current global state vector
        2. Installs the new state definition and associated index mapping
        3. Projects values from the old global state to the new one, preserving overlapping keys
        4. Optionally refills new state variables from the first model that provides them
        5. Updates all StateArray models with new values from the global state vector
        6. Reinitializes ImpulsiveBurn models from their corresponding DV parameter blocks
        7. Resets cached state tracking variables (STM, state vector, state size)

        Parameters
        ----------
        new_state_def : StateDefinition
            The new state definition schema to install. Contains all state variable specifications.
        refill_from_models : bool, optional
            If True, fill new state variables (not present in the old state) from initial model
            state values. The first model in the mission sequence that contains a matching state
            variable will seed the value. Default is True.
        update_models : bool, optional
            If True, propagate the updated global state values back into all StateArray model
            instances in the mission sequence. Default is True.
        update_states_n : bool, optional
            If True, update the states_n tracking array with the new state dimensions for each
            rebuilt model. Default is False.

        Notes
        -----
        - State key matching is based on (name, size, spice_id, frame_name, occurrence_index)
        - Only overlapping state variables are copied from old to new; missing variables either
          remain zero-initialized or are filled from models if refill_from_models is True.
        - ImpulsiveBurn models are matched to DV parameters by their burn occurrence order.
        - The method assumes DV parameters follow the naming convention "dv_man", "dv_man1", etc.
        - The leg-to-leg caches (_state_vector_old, _STM_old, _delta_v, ...) are left alone:
          :meth:`propagate` resets them first (:meth:`_reset_chain`).
        """

        def _flatten_vec(x) -> np.ndarray:
            """Return a contiguous 1D float vector from any array-like."""
            if x is None:
                return None
            a = np.asarray(x, dtype=float)
            return a.reshape(-1)

        def _awf_template_to_1d(awf) -> np.ndarray:
            """
            Extract a 1D template vector from an ArrayWFrame quantity.
            If quantity.values is (Nt,dim), use the first row as the template.
            """
            v = np.asarray(awf.quantity.values, dtype=float)
            if v.ndim == 0:
                return v.reshape(1)
            if v.ndim == 1:
                return v.reshape(-1)
            # v.ndim >= 2: treat as time-history -> take first sample as template
            return v[0, :].reshape(-1)

        def _model_key_map(state_list):
            """key=(name,size,sid,frame,occ) -> (name,size,est_type,dyn_type,body,awf)"""
            return {
                key: entry
                for key, _start, _size, entry in Utils.enumerate_state_blocks(state_list)
            }

        # -------------------------
        # 1) Snapshot old global state/map (flattened!)
        # -------------------------
        old_def = getattr(self, "_scenario_full_state_def", None)
        old_map = getattr(self, "_scenario_index_map", None)
        old_xg = _flatten_vec(getattr(self, "_global_state_value", None))

        # -------------------------
        # 2) Install new schema + new index map
        # -------------------------
        self._scenario_full_state_def = new_state_def
        self._scenario_index_map = self._build_global_offsets(
            self._scenario_full_state_def
        )

        N_new = sum(int(t[1]) for t in self._scenario_full_state_def)
        xg_new = np.zeros((N_new,), dtype=float)

        # -------------------------
        # 3) Project old global -> new global where keys overlap (safe sizes)
        # -------------------------
        if old_def is not None and old_map is not None and old_xg is not None:
            for key_old, (os, oe) in old_map.items():
                if key_old not in self._scenario_index_map:
                    continue
                ns, ne = self._scenario_index_map[key_old]
                kcopy = min(int(oe - os), int(ne - ns))
                if kcopy <= 0:
                    continue
                xg_new[ns : ns + kcopy] = old_xg[os : os + kcopy]

        # -------------------------
        # 4) Optionally fill NEW keys (not present in old_map) from first model appearance
        # -------------------------
        if refill_from_models:
            old_keys = set(old_map.keys()) if old_map is not None else set()

            for model in self.mission_sequence.models:
                # Only models with a "state" attribute can seed values
                if not hasattr(model, "state"):
                    continue

                # StateArray.state is iterable; other models might have .state too (rare)
                try:
                    m_map = _model_key_map(model.state)
                except Exception:
                    continue

                for k_new, (ns, ne) in self._scenario_index_map.items():
                    if k_new in old_keys:
                        continue
                    if k_new not in m_map:
                        continue

                    *_, awf = m_map[k_new]
                    v = _awf_template_to_1d(awf)
                    xg_new[ns:ne] = v[: (ne - ns)]
                    old_keys.add(k_new)  # first model wins

        # Commit global numeric IC
        self._global_state_value = xg_new

        # -------------------------
        # 5) Push global values back into each StateArray model (values-only)
        #    NOTE: ImpulsiveBurn etc. are handled elsewhere (DV reinit pass).
        # -------------------------
        if update_models:
            for i, model in enumerate(self.mission_sequence.models):

                # Only re-seed StateArray segments here
                if not isinstance(model, StateArray):
                    continue

                # Build rebuilt component list with updated awf values
                occ_counter = {}
                rebuilt = []

                for name, size, est_type, dyn_type, body, awf in model.state:
                    base = (
                        name,
                        int(size),
                        getattr(body, "spice_id", None),
                        getattr(getattr(awf, "frame", None), "name", None),
                    )
                    occ = occ_counter.get(base, 0)
                    occ_counter[base] = occ + 1
                    key = (*base, int(occ))

                    if key in self._scenario_index_map:
                        gs, ge = self._scenario_index_map[key]
                        vals = np.asarray(
                            self._global_state_value[gs:ge], dtype=float
                        ).reshape(-1)

                        new_awf = ArrayWFrame(
                            ArrayWUnits(vals, awf.quantity.units),
                            awf.frame,
                        )
                        rebuilt.append((name, size, est_type, dyn_type, body, new_awf))
                    else:
                        rebuilt.append((name, size, est_type, dyn_type, body, awf))

                new_sd = StateDefinition.from_components(rebuilt)
                self.mission_sequence.models[i] = StateArray(
                    epoch=model.epoch,
                    origin=model.origin,
                    state=new_sd,
                )

                if update_states_n:
                    try:
                        self.mission_sequence.states_n[i] = sum(
                            int(t[1]) for t in rebuilt
                        )
                    except Exception:
                        pass

        # ---------------------------------------------------------
        # 6) Reinitialize ImpulsiveBurn models from global DV blocks
        # ---------------------------------------------------------
        for i, model in enumerate(self.mission_sequence.models):

            # Only care about ImpulsiveBurn segments
            if model.__class__.__name__ != "ImpulsiveBurn":
                continue

            # Convention: DV parameters must exist in global state as
            # "dv_man", "dv_man1", "dv_man2" etc.
            # We match by occurrence index in mission sequence.

            # Build matching DV key candidates
            dv_keys = [
                key
                for key in self._scenario_index_map.keys()
                if key[0].startswith("dv_man")
            ]

            if not dv_keys:
                continue

            # Choose DV key based on order of burn occurrence
            # (burn index among ImpulsiveBurn segments)
            burn_count = (
                sum(
                    1
                    for j in range(i + 1)
                    if self.mission_sequence.types[j] == "Impulsive Burn"
                )
                - 1
            )

            if burn_count >= len(dv_keys):
                continue

            dv_key = sorted(dv_keys)[burn_count]

            gs, ge = self._scenario_index_map[dv_key]
            dv_vals = np.asarray(self._global_state_value[gs:ge], dtype=float).reshape(
                3,
            )

            # Units & frame taken from existing burn model
            base_frame = model.base_frame
            units = model.delta_v.units

            dv_awunits = ArrayWUnits(dv_vals, units)
            dv_awf = ArrayWFrame(dv_awunits, base_frame)
            new_burn = ImpulsiveBurn(delta_v=dv_awf)

            self.mission_sequence.models[i] = new_burn

    def _deviation_history_to_global_dx(
        self,
        deviation_history: list,
        *,
        as_column: bool = True,
        strict: bool = True,
    ) -> np.ndarray:
        """
        Convert a deviation history list to a global state deviation vector.

        This method maps per-segment (Leg/Finite Burn) deviation vectors from a
        deviation_history list to their corresponding positions in the global scenario
        state vector.

        Parameters
        ----------
        deviation_history : list
            A list of deviation vectors, one per active segment (Leg or Finite Burn).
            Each entry should be array-like and will be converted to a 1D numpy array.
            Length must equal the number of active segments in the mission sequence.

        as_column : bool, optional
            If True (default), return the global deviation vector as a column vector
            with shape (N_global, 1). If False, return as a 1D array with shape (N_global,).

        strict : bool, optional
            If True (default), enforce strict size matching. Raises ValueError if any
            deviation entry does not match its expected local dimension or is too short.
            If False, truncates or pads vectors as needed without raising errors.

        Returns
        -------
        np.ndarray
            Global state deviation vector of shape (N_global, 1) if as_column=True,
            or (N_global,) if as_column=False, where N_global is the total dimension
            of the global scenario state.

        Raises
        ------
        ValueError
            If length of deviation_history does not match the number of active segments.
            If strict=True and any deviation entry has mismatched dimensions.

        KeyError
            If a leg component key is not found in the scenario-global index map,
            indicating the scenario union state_def is incomplete.

        Notes
        -----
        - Only "Leg" and "Finite Burn" segments are considered active.
        - The scenario index map is built on-demand if not already present.
        - Leg-to-global mappings are cached in _leg_to_global_maps for reuse.
        """
        # Active segments (only these must be covered by deviation_history)
        active_idx = [
            i
            for i, t in enumerate(self.mission_sequence.types)
            if t in ("Leg", "Finite Burn")
        ]
        if len(deviation_history) != len(active_idx):
            raise ValueError(
                "deviation_history must have one entry per 'Leg'/'Finite Burn' segment.\n"
                f"Expected {len(active_idx)} entries, got {len(deviation_history)}."
            )

        # Ensure global schema/map exist
        if not hasattr(self, "_scenario_index_map") or self._scenario_index_map is None:
            self._scenario_full_state_def = self._build_scenario_state_def()
            self._scenario_index_map = self._build_global_offsets(
                self._scenario_full_state_def
            )

        N_global = (
            int(self._global_state_value.size)
            if hasattr(self, "_global_state_value")
            and self._global_state_value is not None
            else sum(int(t[1]) for t in self._scenario_full_state_def)
        )

        dxg = np.zeros((N_global,), dtype=float)
        # First-write-wins: shared state components (e.g. pos/vel present in multiple legs)
        # must only receive the correction from the FIRST leg that claims them.
        # Later legs' per-leg corrections for shared slots are already encoded (via the STM)
        # in the first leg's correction, so overwriting would double-apply the STM mapping.
        written_mask = np.zeros(N_global, dtype=bool)

        # Build/update leg->global mapping on the fly (does not require propagate())
        hist_cursor = 0
        for seq_i in active_idx:
            seg_name = self.mission_sequence.names[seq_i]
            model = self.mission_sequence.models[seq_i]
            leg_state = model.state  # local definition list of tuples

            # build local offsets and blocks to global
            leg_offsets = self._build_global_offsets(leg_state)

            blocks = []
            local_dim = 0
            for leg_key, (ls, le) in leg_offsets.items():
                local_dim = max(local_dim, int(le))
                if leg_key not in self._scenario_index_map:
                    raise KeyError(
                        f"Leg component key {leg_key} not found in scenario-global map. "
                        "Your scenario union state_def is missing something present in this leg."
                    )
                gs, ge = self._scenario_index_map[leg_key]
                blocks.append((int(ls), int(le), int(gs), int(ge)))

            # store mapping for later use (optional)
            self._leg_to_global_maps[seg_name] = blocks

            # local deviation vector
            v = np.asarray(deviation_history[hist_cursor], dtype=float)
            v = v.reshape(-1)  # 1D
            if strict and v.size != local_dim:
                raise ValueError(
                    f"Deviation entry {hist_cursor} (segment '{seg_name}') has size {v.size}, "
                    f"but local_dim inferred from model.state is {local_dim}."
                )

            # place into global (first-write-wins for shared slots)
            for ls, le, gs, ge in blocks:
                n = min(le - ls, ge - gs)
                if n <= 0:
                    continue

                # if v is shorter and strict=False, truncate safely
                if v.size < le:
                    if strict:
                        raise ValueError(
                            f"Deviation entry {hist_cursor} (segment '{seg_name}') shorter than required. "
                            f"Need at least {le} elems, got {v.size}."
                        )
                    n = max(0, v.size - ls)
                    if n <= 0:
                        continue

                # Skip slots already claimed by an earlier leg.
                # Shared components (pos/vel) appear in multiple legs: their back-mapped
                # correction is already consistent in the first leg's entry; applying the
                # later leg's value (which is forward-propagated via the STM) would
                # over-correct by a factor of Phi, causing divergence.
                if np.any(written_mask[gs : gs + n]):
                    continue

                dxg[gs : gs + n] = v[ls : ls + n]
                written_mask[gs : gs + n] = True

            hist_cursor += 1

        if as_column:
            return dxg.reshape(-1, 1)
        return dxg

    def _reinitialize_from_deviation_global(
        self,
        deviation_global: list,
        *,
        commit: bool = True,
        relative_to_ref: bool = True,
    ) -> None:
        """
        Apply a global state deviation and invalidate every cached result.

        Parameters
        ----------
        deviation_global : list
            Deviation to apply, one entry per component of the global state
            vector. Any array-like is accepted and flattened before use.
        commit : bool, optional
            If True (default), the new initial condition also becomes the
            reference that later deviations are measured from, so successive
            calls accumulate. If False, the reference is left alone and the next
            call with ``relative_to_ref=True`` measures from the same place again.
        relative_to_ref : bool, optional
            If True (default), the deviation is applied to the stored reference
            state ``_x_ref0``. If False, it is applied to the current initial
            condition ``_x_ic``.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the deviation's length does not match the global state vector.

        Notes
        -----
        - Two states are tracked: ``_x_ref0`` is what deviations are measured
          from, and ``_x_ic`` is the initial condition currently in force. A
          caller sweeping deviations about one point keeps them apart
          (``commit=False``); a caller walking a trajectory forward lets each
          deviation build on the last (``commit=True``).
        - Both are initialized lazily from the global state vector on first use.
        - The new state is pushed into every segment model, then every cached
          result is cleared, because all of them describe a trajectory that
          started from the previous initial condition.
        """
        dx = np.asarray(deviation_global, dtype=float).reshape(-1)

        # Lazily initialize the reference state on first use (backward compatible).
        if not hasattr(self, "_x_ref0") or self._x_ref0 is None:
            if (
                not hasattr(self, "_global_state_value")
                or self._global_state_value is None
            ):
                self._global_state_value = self._init_global_state_value()
            self._x_ref0 = (
                np.asarray(self._global_state_value, dtype=float).reshape(-1).copy()
            )
            self._x_ic = self._x_ref0.copy()

        if dx.size != self._x_ref0.size:
            raise ValueError(f"dx has size {dx.size}, expected {self._x_ref0.size}.")

        base = self._x_ref0 if relative_to_ref else self._x_ic
        new_ic = base + dx

        # Set the current initial condition and global state.
        self._x_ic = new_ic.copy()
        self._global_state_value = self._x_ic.copy()

        # Committing moves the reference too, so successive calls accumulate.
        if commit:
            self._x_ref0 = self._x_ic.copy()

        # Push the new state into the segment models.
        self._reinitialize_scenario_state_def(
            new_state_def=self._scenario_full_state_def,
            refill_from_models=False,
            update_models=True,
            update_states_n=True,
        )

        # clear the outputs of the previous propagation
        self._reset_outputs()
        self._reset_chain()

    def _restore_global_to_previous_terminal(self, min_idx: int) -> None:
        """
        Restore the global state to the terminal of the segment before an index.

        Parameters
        ----------
        min_idx : int
            Sequence index the caller is about to re-propagate from. The segment
            restored from is the last Leg or Finite Burn strictly before it.

        Returns
        -------
        None

        Notes
        -----
        - :meth:`modify_maneuver` calls this to put the global state into the
          condition ``propagate(start_from=min_idx)`` expects as its initial
          condition. Without it the propagation would start from whatever the
          previous full run left behind: the terminal of the *last* segment,
          not of the one preceding the change.
        - Only position and velocity are restored, because those are the only
          components cached per segment. Everything else in the global vector
          is left untouched.
        - No-ops when no propagated segment precedes ``min_idx`` (the change is
          at the very start of the sequence) or when that segment has no cached
          state (the sequence has not been propagated yet).
        """
        # Last propagated segment before min_idx; nodes carry no state.
        previous_segment_idx = next(
            (
                idx
                for idx in range(min_idx - 1, -1, -1)
                if self.mission_sequence.types[idx] in ("Leg", "Finite Burn")
            ),
            None,
        )
        if previous_segment_idx is None:
            return

        previous_segment_name = self.mission_sequence.names[previous_segment_idx]
        position_awf = self._segment_positions.get(previous_segment_name)
        velocity_awf = self._segment_velocities.get(previous_segment_name)
        if position_awf is None or velocity_awf is None:
            return

        # Component layout of the preceding segment's own state vector.
        previous_leg_state = self.mission_sequence.models[previous_segment_idx].state
        leg_offsets = self._build_global_offsets(previous_leg_state)

        for key in leg_offsets:
            name = key[0]

            # Only position and velocity are cached per segment, and a component
            # absent from the global map has nowhere to be written.
            if name not in ("position", "velocity"):
                continue
            if key not in self._scenario_index_map:
                continue

            global_start, global_end = self._scenario_index_map[key]
            awf = position_awf if name == "position" else velocity_awf
            values = np.asarray(awf.quantity.values, dtype=float)

            # A propagated segment stores every sampled epoch; the terminal is
            # the last row.
            if values.ndim >= 2:
                values = values[-1, :]
            values = np.atleast_1d(values).reshape(-1)

            self._global_state_value[global_start:global_end] = values

    def _models_in_base_frame_and_units(self) -> None:
        """
        Express every segment's state in the frame and units it is integrated
        in.

        Position and velocity go to the base frame of the leg's propagator,
        each body's pair together
        (:meth:`~scarabaeus.StateArray.convert_components_frames`), at the
        leg's first epoch, where the leg starts from them. Each component with
        model units (those its leg's propagator converts it to,
        :meth:`Propagator._model_units`: the
        :attr:`~scarabaeus.StateDefinition.MODEL_UNITS`, or a custom
        parameter's units) is converted to them, and the others are kept. The
        scenario state, the states each leg is propagated from and to, and the
        filters' deviations and covariances, which are in the frame and units
        the legs integrate in, then agree, whatever frame and units each
        segment was given in.

        Raises
        ------
        MixedBaseFramesError
            If the propagated legs have different base frames.
        Propagator.ParameterUnitsError
            If a component cannot be converted to the units it is read in.
        """
        legs = [
            i for i, model in enumerate(self.mission_sequence.models)
            if isinstance(model, StateArray)
        ]
        frames = {
            self.mission_sequence.names[i]: self.mission_sequence.props[i].base_frame
            for i in legs
        }
        if len({frame.name for frame in frames.values()}) > 1:
            listed = ", ".join(f"{name}: {frame.name}" for name, frame in frames.items())
            raise self.MixedBaseFramesError(
                f"The legs integrate in different base frames ({listed}). The "
                "scenario state and the STM carried between legs are in one "
                "frame; give every leg's propagator the same base_frame."
            )

        for i in legs:
            model = self.mission_sequence.models[i]
            prop = self.mission_sequence.props[i]
            components = StateArray.convert_components_frames(
                model.state,
                [prop.base_frame] * len(model.state),
                self.mission_sequence.epochs_vec[i][0],
                model.origin,
            )
            model_units = getattr(prop, "_model_units", StateDefinition.model_units)
            components = Propagator._components_in_units(
                components, lambda _, name: model_units(name)
            )
            # Already in them
            if all(new is old for new, old in zip(components, model.state)):
                continue
            self.mission_sequence.models[i] = StateArray(
                epoch=model.epoch,
                origin=model.origin,
                state=StateDefinition.from_components(components),
            )

    def _check_burn_u_vec_states(self) -> None:
        """
        Check the burn legs' ``u_vec`` states before the scenario is built.

        A burn is pointed along its leg's ``u_vec`` state, and components with
        the same name, size, owner and frame share one slot of the scenario
        state. Two burn legs with the same ``u_vec`` name would therefore fly
        the first one's direction, so that raises; each burn needs its own name
        (``u_vec``, ``u_vec1``, ``u_vec2``, ...), as ``k_thrust`` does.

        A leg that also carries ``dRA`` / ``dDEC`` is pointed along the
        maneuver's ra/dec plus those biases, and its ``u_vec`` state does not
        move the burn (see :meth:`~scarabaeus.FiniteBurn._pointing_u_vec`).
        The guidance may still use that ``u_vec`` (its partials are the
        sensitivity to the maneuver's direction), so it is allowed here; the
        OD filters refuse it (``FilterOD.UnusedBurnDirectionError``).

        Raises
        ------
        ScenarioSetup.DuplicateUVecNameError
            If two Finite Burn segments carry a ``u_vec`` state with the same
            name, size, owner and frame.
        """
        seen = {}
        for seq_idx, model in enumerate(self.mission_sequence.models):
            if self.mission_sequence.types[seq_idx] != "Finite Burn" or not hasattr(model, "state"):
                continue
            segment = self.mission_sequence.names[seq_idx]
            for name, size, _est, _dyn, body, awf in model.state:
                if not self._is_u_vec_name(name):
                    continue
                base = (
                    name,
                    int(size),
                    getattr(body, "spice_id", None),
                    getattr(getattr(awf, "frame", None), "name", None),
                )
                if base in seen:
                    raise self.DuplicateUVecNameError(
                        f"Finite burn segments '{seen[base]}' and '{segment}' both carry a "
                        f"'{name}' state. Each burn is pointed along its own u_vec state, so "
                        "give each burn leg its own name (u_vec, u_vec1, u_vec2, ...)."
                    )
                seen[base] = segment

    @staticmethod
    def _is_u_vec_name(name) -> bool:
        """True for a burn direction state name: ``u_vec`` or ``u_vec<N>``."""
        name = str(name)
        return name == "u_vec" or (name.startswith("u_vec") and name[5:].isdigit())

    def _set_burn_u_vec(self, seq_idx: int, maneuver) -> None:
        """
        Set a burn leg's ``u_vec`` initial value to a maneuver's direction.

        The burn is pointed along its leg's ``u_vec`` state (see
        :meth:`~scarabaeus.FiniteBurn._pointing_ra_dec`), so when
        :meth:`modify_maneuver` swaps in a new maneuver, the direction it starts
        from is written into the global state, the initial condition and the
        reference state. Without it the leg would keep pointing along the old
        maneuver's direction.

        Parameters
        ----------
        seq_idx : int
            Sequence index of the Finite Burn segment.
        maneuver : Maneuver
            The maneuver now flown on that segment.
        """
        model = self.mission_sequence.models[seq_idx]
        if not hasattr(model, "state"):
            return
        keys = [k for k in self._build_global_offsets(model.state) if self._is_u_vec_name(k[0])]
        if not keys:
            return
        start = float(np.asarray(maneuver.start_time.times.values).reshape(-1)[0])
        direction = np.asarray(maneuver.get_u_vec(start).values, dtype=float).reshape(-1)
        for key in keys:
            if key not in self._scenario_index_map:
                continue
            gs, ge = self._scenario_index_map[key]
            for name in ("_global_state_value", "_x_ic", "_x_ref0"):
                vec = getattr(self, name, None)
                if vec is not None:
                    vec[gs:ge] = direction[: ge - gs]

    @staticmethod
    def _finite_burn_maneuver(prop: Propagator):
        """
        Return the maneuver a finite-burn propagator integrates.

        Parameters
        ----------
        prop : Propagator
            Propagator of a Finite Burn segment.

        Returns
        -------
        Maneuver or None
            The maneuver held by the ``FiniteBurn`` entry of the propagator's
            force-model container, or ``prop._maneuver`` if no such entry
            exists. ``None`` if the propagator carries neither.

        Notes
        -----
        - The force-model entry is read first because it is what the
          propagation actually uses. ``prop._maneuver`` is only set by
          ``Propagator.reinitialize(maneuver=...)`` and by
          :meth:`modify_maneuver`, not by the constructor.
        """
        for fm in getattr(prop, "_force_models", []):
            if hasattr(fm, "force_models") and "FiniteBurn" in fm.force_models:
                return fm.force_models["FiniteBurn"].maneuver
        return getattr(prop, "_maneuver", None)

    def modify_maneuver(self, idx_list: list, new_man_list: list, body: Body) -> int:
        """
        Swap maneuvers into the sequence and rebuild the epoch chain after them.

        Parameters
        ----------
        idx_list : list of int
            Sequence indices of the segments being replaced. These point into
            the mission sequence, which interleaves burns, coasts and nodes, not
            into a maneuver list.
        new_man_list : list of Maneuver
            Replacement maneuvers, index-aligned with ``idx_list``.
        body : Body
            The propagated spacecraft, whose mass profiles are truncated from
            the first modified segment onward.

        Returns
        -------
        int
            The sequence index to re-propagate from: the earliest modified
            segment, or the coast before it when that burn's start moved.

        Raises
        ------
        ValueError
            If a segment's point count cannot be determined, which means the
            sequence was assembled without a usable ``dts`` or ``num_steps``
            entry for it.

        Notes
        -----
        The sequence is modified in place and left ready for
        ``propagate(start_from=<the returned index>)``. That is the earliest
        modified segment, unless the earliest modified burn's start moved: then
        the coast before it must end at the new start, so it is re-propagated
        too and the returned index is that coast's. Everything from the
        returned index onward is invalidated (cached states, mass profiles,
        flat parameter array and the epoch chain itself); everything before it
        is untouched, which is what makes a partial re-propagation possible.
        The steps, numbered as in the code:

        1. Restore the global state to the terminal of the last propagated
           segment before the change (:meth:`_restore_global_to_previous_terminal`).
        2. Point each replaced burn's force models and propagator at its new
           maneuver, and set its stored period to the new duration. Both the
           force-model container and its ``FiniteBurn`` entry are updated,
           because the Jacobian matches maneuvers by identity.
        3. Truncate the body's mass profiles from the change onward and re-sync
           its current mass profile. The profile index counts propagated
           segments, not sequence entries, since nodes carry no mass history.
        4. Clear the per-segment caches and the total-components accumulator.
        5. Trim the flat parameter array to the epochs that survive.
        6. Truncate the epoch chain; step 9 rebuilds it.
        7. Record the durations of downstream burns that are not replaced.
           They keep their length but not their epochs, because an upstream
           change moves them in time.
        8. Snapshot the first and terminal epoch of every downstream segment.
        9. Rebuild the epoch chain and each propagator's span from the change
           onward. Nodes sit on the previous terminal epoch, replaced burns take
           their new maneuver's epochs, and unmodified burns keep their recorded
           duration from wherever the chain now puts them. A coast that feeds
           directly into a replaced burn (skipping the ``Start Node`` sentinel
           between them) is anchored to that burn's start; one with a replaced
           burn further ahead keeps its stored period; one with nothing
           replaced ahead keeps its snapshotted terminal epoch. The mission's
           first segment, having nothing before it, keeps its own start.
        """
        # Earliest modified segment; everything from here on is invalidated.
        min_idx = int(np.min(idx_list))
        man_seq_indices = idx_list
        seq_to_man = {seq: idx for idx, seq in enumerate(man_seq_indices)}

        # A burn whose start moved also moves the end of the coast before it,
        # so that coast is re-propagated too: start from it. (Coasts between
        # two modified burns are already at or after min_idx.)
        previous_real_idx = next(
            (
                idx
                for idx in range(min_idx - 1, -1, -1)
                if self.mission_sequence.types[idx] != "Node"
            ),
            None,
        )
        if (
            previous_real_idx is not None
            and self.mission_sequence.types[previous_real_idx] == "Leg"
            and min_idx in seq_to_man
        ):
            new_start = float(
                np.asarray(
                    new_man_list[seq_to_man[min_idx]].start_time.times.values
                ).reshape(-1)[0]
            )
            coast_end = float(
                np.asarray(
                    self.mission_sequence.props[previous_real_idx].tspan[-1].times.values
                ).reshape(-1)[-1]
            )
            if abs(new_start - coast_end) > 1e-6:
                min_idx = previous_real_idx

        # Step 1: restore the initial condition propagate(start_from=min_idx) expects.
        self._restore_global_to_previous_terminal(min_idx)

        # Step 2: swap the new maneuver onto each modified burn segment.
        for seq_idx in idx_list:
            if self.mission_sequence.types[seq_idx] != "Finite Burn":
                continue

            new_man = new_man_list[seq_to_man[seq_idx]]
            prop = self.mission_sequence.props[seq_idx]

            # The force model list mixes containers and bare force models.
            for fm in prop._force_models:
                if hasattr(fm, "force_models") and "FiniteBurn" in fm.force_models:
                    fm.force_models["FiniteBurn"].maneuver = new_man
                    fm.maneuver = new_man
            prop._maneuver = new_man

            # The burn is pointed along its leg's u_vec state, so that state's
            # initial value must follow the new maneuver's direction.
            self._set_burn_u_vec(seq_idx, new_man)

            duration = float(
                np.asarray(new_man.end_time.times.values).reshape(-1)[0]
            ) - float(np.asarray(new_man.start_time.times.values).reshape(-1)[0])
            self.mission_sequence.periods[seq_idx] = ArrayWUnits(duration, sec)

        # Step 3: truncate the mass profiles from the change onward.
        mass_profile_idx = sum(
            1
            for idx in range(min_idx)
            if self.mission_sequence.types[idx] in ("Leg", "Finite Burn")
        )
        # The current mass follows: the last surviving profile, or the original
        # mass if the truncation emptied the history.
        body.truncate_mass_history(mass_profile_idx)

        # Step 4: clear the per-segment caches from min_idx onward.
        names_to_delete = self.mission_sequence.names[min_idx:]
        for name in names_to_delete:
            self._segment_positions.pop(name, None)
            self._segment_velocities.pop(name, None)
            self._segment_parameters.pop(name, None)
            self._segment_states.pop(name, None)
            self._segment_STMs.pop(name, None)
            self._segment_integrated_STMs.pop(name, None)
            self._segment_epochsTDB.pop(name, None)

        # Otherwise the next propagation adds to the previous run's totals.
        self._total_components = {}

        # Step 5: trim the flat parameter array to the epochs that survive.
        epoch_vectors = self.mission_sequence.epochs_vec[:min_idx]
        start = sum(arr.size for arr in epoch_vectors)
        self._total_parameters = self._total_parameters[:start]

        # Step 6: truncate the epoch chain; step 9 rebuilds it.
        self.mission_sequence.epochs_vec = self.mission_sequence.epochs_vec[:min_idx]
        n_seq = len(self.mission_sequence.props)

        # Step 7: record the durations of downstream burns that are not replaced.
        fixed_burn_durations = {}
        for seq in range(min_idx, n_seq):
            if (
                self.mission_sequence.types[seq] == "Finite Burn"
                and seq not in man_seq_indices
            ):
                maneuver = self._finite_burn_maneuver(self.mission_sequence.props[seq])
                fixed_burn_durations[seq] = float(
                    np.asarray(maneuver.end_time.times.values).reshape(-1)[0]
                ) - float(np.asarray(maneuver.start_time.times.values).reshape(-1)[0])

        # Step 8: snapshot the first and terminal epoch of every downstream segment.
        start_epochs = {}
        terminal_epochs = {}
        for seq in range(min_idx, n_seq):
            prop = self.mission_sequence.props[seq]
            start_epochs[seq] = float(
                np.asarray(prop.tspan[0].times.values).reshape(-1)[0]
            )
            terminal_epochs[seq] = float(
                np.asarray(prop.tspan[-1].times.values).reshape(-1)[-1]
            )

        # Step 9: rebuild the epoch chain from min_idx onward.
        for seq in range(min_idx, n_seq):
            seg_type = self.mission_sequence.types[seq]
            dt = self.mission_sequence.dts[seq]

            # A node is a zero-length sentinel on the previous terminal epoch.
            if seg_type == "Node":
                previous_times = np.asarray(
                    self.mission_sequence.epochs_vec[seq - 1].times.values
                ).reshape(-1)
                boundary = previous_times[-1]
                epoch_vec = EpochArray(np.array([boundary]), sys="TDB")
                self.mission_sequence.epochs_vec.insert(seq, epoch_vec)
                continue

            # A replaced burn takes both epochs from its new maneuver.
            if seq in man_seq_indices:
                man_idx = seq_to_man[seq]
                start_epoch = float(
                    np.asarray(new_man_list[man_idx].start_time.times.values).reshape(
                        -1
                    )[0]
                )
                tf = float(
                    np.asarray(new_man_list[man_idx].end_time.times.values).reshape(-1)[
                        0
                    ]
                )

            # An unmodified burn keeps its duration but chains from wherever the
            # rebuilt sequence now puts it; its maneuver must carry the new epochs
            # too, or the force model thrusts over the old span.
            elif seq in fixed_burn_durations:
                start_epoch = float(
                    np.asarray(
                        self.mission_sequence.epochs_vec[seq - 1].times.values
                    ).reshape(-1)[-1]
                )
                tf = start_epoch + fixed_burn_durations[seq]

                updated_man = copy.deepcopy(
                    self._finite_burn_maneuver(self.mission_sequence.props[seq])
                )
                updated_man.start_time = EpochArray(start_epoch, "TDB")
                updated_man.end_time = EpochArray(tf, "TDB")

                prop = self.mission_sequence.props[seq]
                prop._maneuver = updated_man
                for fm in prop._force_models:
                    if hasattr(fm, "force_models") and "FiniteBurn" in fm.force_models:
                        fm.force_models["FiniteBurn"].maneuver = updated_man
                        fm.maneuver = updated_man

            # A coast chains from the previous segment; where it ends depends on
            # what follows it (see step 9 in the docstring). The mission's first
            # segment has no previous one and keeps its own start.
            else:
                start_epoch = (
                    float(
                        np.asarray(
                            self.mission_sequence.epochs_vec[seq - 1].times.values
                        ).reshape(-1)[-1]
                    )
                    if seq > 0
                    else start_epochs[seq]
                )

                next_maneuvers = [s for s in man_seq_indices if s > seq]
                next_man_seq = next_maneuvers[0] if next_maneuvers else None

                # Next segment that is not a sentinel node.
                next_real_seq = None
                for s in range(seq + 1, n_seq):
                    if self.mission_sequence.types[s] != "Node":
                        next_real_seq = s
                        break

                if next_man_seq is not None and next_man_seq == next_real_seq:
                    tf = float(
                        np.asarray(
                            new_man_list[
                                seq_to_man[next_man_seq]
                            ].start_time.times.values
                        ).reshape(-1)[0]
                    )
                elif next_man_seq is not None:
                    tf = start_epoch + float(self.mission_sequence.periods[seq].values)
                else:
                    tf = terminal_epochs[seq]

            # Point count from the stated step size, else the segment's own count.
            if dt is not None:
                n_points = round((tf - start_epoch) / float(dt.values)) + 1
            elif seq < len(self.mission_sequence.num_steps):
                n_points = self.mission_sequence.num_steps[seq]
            else:
                n_points = None

            # Substituting a default here would silently change the segment's
            # resolution, so a missing point count is an error.
            if n_points is None or not hasattr(n_points, "__index__"):
                raise ValueError(
                    f"Segment {seq} ('{self.mission_sequence.names[seq]}') has "
                    f"no usable point count: dts[{seq}] is None and "
                    f"num_steps[{seq}] is {n_points!r}. The sequence was "
                    f"assembled without a step size or a step count for this "
                    f"segment."
                )

            times = np.linspace(start_epoch, tf, n_points)
            epoch_vec = EpochArray(times, sys="TDB")
            self.mission_sequence.epochs_vec.insert(seq, epoch_vec)

            # The propagator integrates over its own span, so it must follow.
            prop = self.mission_sequence.props[seq]
            prop._tspan = epoch_vec
            prop._tspan_original_frame = epoch_vec

        return min_idx

    @staticmethod
    def mission_sequence_data(mission):
        """
        Print every propagated segment's epochs, boundary states and maneuver.

        Parameters
        ----------
        mission : ScenarioSetup
            A propagated mission. Segments with no cached state are skipped.

        Returns
        -------
        None

        Notes
        -----
        - Called on an instance as ``mission.mission_sequence_data(mission)``:
          it is a static method, so the mission is passed explicitly.
        - ``Start Node`` sentinels are skipped, since they are zero-length
          boundaries carrying no state of their own.
        - A segment absent from the caches is skipped rather than reported. That
          happens when the mission has not been propagated, or when
          :meth:`modify_maneuver` cleared the caches and nothing has
          re-propagated yet.
        - The maneuver epochs are read from either an ``EpochArray`` or an
          ``ArrayWUnits``, because both reach this point depending on how the
          maneuver was constructed.
        """
        names = list(mission.mission_sequence.names)

        print("\n" + "=" * 140)
        print(
            f"{'Segment':<30} {'N':>8}    "
            f"{'Start TDB':<28} {'End TDB':<28}    "
            f"{'Start ET':>14} {'End ET':>14} {'Dur (s)':>14}"
        )
        print("=" * 140)

        for idx, seg in enumerate(names):
            if "Start Node" in seg:
                continue

            epochs_cached = mission.segment_epochsTDB.get(seg)
            positions_cached = mission.segment_positions.get(seg)
            velocities_cached = mission.segment_velocities.get(seg)
            if (
                epochs_cached is None
                or positions_cached is None
                or velocities_cached is None
            ):
                continue

            epochs = np.asarray(epochs_cached).reshape(-1)
            positions = np.asarray(positions_cached.quantity.values)
            velocities = np.asarray(velocities_cached.quantity.values)

            n_samples = len(epochs)
            start_et = float(epochs[0])
            end_et = float(epochs[-1])
            duration = end_et - start_et
            # Calendar dates in TDB, the time system the epochs are in.
            start_tdb = EpochArray(start_et, sys="TDB", rep="ISOC", prec=6, disp_len=30).times
            end_tdb = EpochArray(end_et, sys="TDB", rep="ISOC", prec=6, disp_len=30).times

            print(
                f"{seg:<30} {n_samples:>8d}    "
                f"{start_tdb:<28} {end_tdb:<28}    "
                f"{start_et:>14.3f} {end_et:>14.3f} {duration:>14.3f}"
            )

            # Boundary states.
            r0, v0 = positions[0], velocities[0]
            rf, vf = positions[-1], velocities[-1]

            print()
            print("    Initial State")
            print("    -------------")
            print(f"        r0 : [{r0[0]:>14.6f}, {r0[1]:>14.6f}, {r0[2]:>14.6f}]")
            print(f"        v0 : [{v0[0]:>14.6f}, {v0[1]:>14.6f}, {v0[2]:>14.6f}]")
            print()
            print("    Final State")
            print("    -----------")
            print(f"        rf : [{rf[0]:>14.6f}, {rf[1]:>14.6f}, {rf[2]:>14.6f}]")
            print(f"        vf : [{vf[0]:>14.6f}, {vf[1]:>14.6f}, {vf[2]:>14.6f}]")

            # The burn, if any: a force-model container holding a FiniteBurn, or
            # a maneuver held directly by a propagator built without one.
            prop = mission.mission_sequence.props[idx]
            maneuver = None
            if hasattr(prop, "_force_models"):
                for fm in prop._force_models:
                    if hasattr(fm, "force_models") and "FiniteBurn" in fm.force_models:
                        maneuver = fm.force_models["FiniteBurn"].maneuver
                        break
            elif hasattr(prop, "_maneuver"):
                maneuver = prop._maneuver

            if maneuver is not None:
                start_time = maneuver.start_time
                end_time = maneuver.end_time
                start_value = (
                    start_time.times.values
                    if hasattr(start_time, "times")
                    else start_time.values
                )
                end_value = (
                    end_time.times.values
                    if hasattr(end_time, "times")
                    else end_time.values
                )

                print()
                print("    Maneuver")
                print("    --------")
                print(f"        Start ET : {start_value}")
                print(f"        End ET   : {end_value}")
                print()
                print("        Control Vector")
                print("        --------------")
                print(f"        ux       : {maneuver.ux}")
                print(f"        uy       : {maneuver.uy}")
                print(f"        uz       : {maneuver.uz}")
                print()

            print("-" * 140)
