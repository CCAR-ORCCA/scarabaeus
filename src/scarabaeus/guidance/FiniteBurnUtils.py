# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC

import re

import numpy as np
from collections import OrderedDict

from scarabaeus import (
    Units,
    ArrayWUnits,
    SpiceManager,
    Maneuver,
    Trajectory,
    EpochArray
)


# ------------------#
#   Generate Units  #
# ------------------#

kg, km, sec, N = Units.get_units(["kg", "km", "sec", "N"])


# ==========================#
#   CLASS: FiniteBurnUtils  #
# ==========================#

class FiniteBurnUtils:
    """
    A stateless utility class for handling finite-duration spacecraft burns (maneuvers).

    This class provides static methods to:
    - Load SPICE kernels for time conversions.
    - Parse maneuver specifications from CSV-like files.
    - Update an existing maneuver entry in a list based on start time.

    Designed for use with the Scarabaeus framework, this class avoids internal state
    and requires all inputs (e.g., burn lists) to be passed explicitly.

    Notes
    -----
    - Requires the `scarabaeus` library with `Maneuver`, `Units`, `ArrayWUnits`, and `SpiceManager`.
    - SPICE time strings are converted to ET using `SpiceManager.str2et`.
    - Each maneuver is assumed to be defined by 13 CSV tokens per entry.

    Examples
    --------
    Load kernels and parse a burn file:

    >>> FiniteBurnUtils.load_kernels("path/to/kernels.tm")
    >>> with open("maneuvers.csv", "r") as f:
    ...     burns = FiniteBurnUtils.parse_maneuver_spec(f)

    Update a maneuver in a burn list:

    >>> updated = Maneuver(...)  # same start_time as an existing one
    >>> new_burns, index = FiniteBurnUtils.update_burn_by_start_time(updated, burns)
    """

    @staticmethod
    def _as_tdb(epoch: str) -> str:
        """
        A spec's EPOCH(ET) date string, with " TDB" added unless it already names a time system.

        The EPOCH(ET) column is an ET (TDB) calendar date -- EMTG writes it that way,
        and so does SolutionMV.write_maneuver_spec. SPICE reads a date with no time
        system as UTC (~66 s off in 2009), so TDB is added unless the date names one.
        """
        epoch = epoch.strip()
        if epoch.split()[-1].upper() in ("TDB", "TDT", "TT", "UTC", "UT", "ET"):
            return epoch
        return epoch + " TDB"

    @staticmethod
    def load_kernels(meta_kernel_path=None):
        """Load SPICE meta-kernel for time conversions (optional)."""
        SpiceManager.clear_kernels()
        if meta_kernel_path is not None:
            SpiceManager.load_kernel_from_mkfile(meta_kernel_path)

    @staticmethod
    def parse_maneuver_spec(handle):
        """
        Parse maneuver specification from a CSV-like file handle.
        Returns a list of Maneuver objects.
        """
        burns = []
        for idx, line in enumerate(handle.readlines()[1:]):
            tokens = line.strip().split(",")
            num_maneuvers = int(tokens[1])
            for n in range(num_maneuvers):
                offset = 13 * n
                start_et = SpiceManager.str2et(FiniteBurnUtils._as_tdb(tokens[3 + offset]))
                start_time = EpochArray(start_et, "TDB")
                duration = float(tokens[13 + offset])
                end_time = EpochArray(start_time.times.values + duration, "TDB")
                burn = Maneuver(
                    thrust=ArrayWUnits(float(tokens[7 + offset]), N),
                    mass_flow=ArrayWUnits(float(tokens[9 + offset]), kg / sec),
                    start_time=start_time,
                    end_time=end_time,
                    ux=ArrayWUnits(float(tokens[4 + offset]), None),
                    uy=ArrayWUnits(float(tokens[5 + offset]), None),
                    uz=ArrayWUnits(float(tokens[6 + offset]), None),
                )
                burns.append(burn)
        return burns

    @staticmethod
    def update_burn_by_start_time(updated_burn, burn_list):
        """
        Replace a maneuver in the list by matching start_time.

        Parameters
        ----------
        updated_burn : Maneuver
        burn_list : list of Maneuver

        Returns
        -------
        (updated_list, index)
        """
        if not isinstance(updated_burn, Maneuver):
            raise TypeError("Expected a Maneuver object.")

        for idx, man in enumerate(burn_list):
            if abs(man.start_time.values - updated_burn.start_time.values) < 1e-6:
                burn_list[idx] = updated_burn
                return burn_list, idx

        raise ValueError(
            f"No burn found with start_time == {updated_burn.start_time.values}"
        )

    @staticmethod
    def compute_finite_burn_partials(mission,
                                     control_keys=None,
                                     time_keys=("t_start", "t_end"),
                                     output_projection="final_cartesian",
                                     chain_map=None,
                                     finite_burn_models=None,
                                     epoch_dict=None,
                                     segment_level=None,
                                     partial_burn=None):
        """
        Partials of the state with respect to finite burn controls and timing.

        Parameters
        ----------
        mission : ScenarioSetup
            Propagated mission. The per segment STMs are read from
            ``mission.segment_STMs``.
        control_keys : tuple of str or None
            Control variable names to keep. Filters the set discovered on each
            burn leg's state array. Default ``None`` keeps every ``u_vec`` /
            ``u_vec<N>`` state, whatever its index.
        time_keys : tuple of str
            Timing parameter labels. Default ``("t_start", "t_end")``.
        output_projection : {"final_cartesian", "custom"}
            ``"final_cartesian"`` returns the position and velocity
            components; ``"custom"`` applies ``chain_map`` to each. Default
            ``"final_cartesian"``.
        chain_map : callable | None
            Projection applied when ``output_projection`` is ``"custom"``.
            Default ``None``.
        finite_burn_models : dict | None
            ``{segment_name: FiniteBurn}``, exposing ``compute_acceleration``.
            A segment is treated as control capable only if its name appears
            here, and every finite burn leg of the mission should be, since a
            burn's mass term enters the timing partials of the burns before
            it. Each burn leg's state must carry one ``k_thrust*`` component
            (see Notes). Default ``None``.
        epoch_dict : dict | None
            ``{"segment.t_start": epoch, "segment.t_end": epoch}`` for the
            timing sensitivities, for every burn in ``finite_burn_models``.
            Default ``None``.
        segment_level : bool | None
            If falsy, only the final segment's partials are stored; otherwise
            every downstream segment's are. Default ``None``.
        partial_burn : bool | None
            If truthy, partials are computed at every sampled epoch within a
            segment; otherwise only at its final epoch. Default ``None``.

        Returns
        -------
        OrderedDict
            Keyed by ``(eval_segment, owner_segment, name)``, where ``name`` is
            a control key or one of ``time_keys``. Control entries are
            ``(n_steps, 6, 3)``; timing entries are ``(n_steps, 6)``.

        Raises
        ------
        ValueError
            If ``output_projection`` is ``"custom"`` without a ``chain_map``,
            if a burn leg carries no state array index map, if a burn leg's
            state composition fails validation (including a missing
            ``k_thrust*``), if a burn leg's STM size does not match its state,
            or if ``epoch_dict`` lacks a burn's ``t_start``/``t_end``.

        Notes
        -----
        The STMs in ``mission.segment_STMs`` are cumulative: each entry is
        ``Phi(t_k, t_0)`` for its leg rather than a per step increment. A
        sensitivity is carried from a leg's end through the downstream legs
        with their terminal Cartesian blocks, and to an epoch ``k`` inside a
        downstream leg with that leg's ``Phi(t_k, t_0)``. Downstream
        propagation uses only the 6x6 Cartesian block, since that is the part
        every segment shares.

        Each burn leg's state composition is validated strictly (see
        :meth:`_validate_leg_states`), because a state array this routine does
        not understand would otherwise produce partials against the wrong
        components.

        The two timing parameters inject at different boundaries. A ``t_end``
        perturbation is seeded at the leg's end as ``+a_thrust`` in the
        velocity slot and propagates downstream only. A ``t_start``
        perturbation is seeded as ``-a_thrust``, carried across the burn by
        ``Phi(t_end, t_start)``, then downstream. Gravity does not appear in
        either seed: extending a burn by ``dt`` replaces ``dt`` of coast with
        ``dt`` of burn at the same point on the trajectory, so the gravity term
        cancels, and position is continuous across the shift.

        A timing change also moves the spacecraft mass. Starting a burn ``dt``
        later leaves ``mdot(t_start) * dt`` more propellant on board for the
        rest of that burn and every later one; ending it ``dt`` later leaves
        ``mdot(t_end) * dt`` less for every later burn. The mass profile is
        fixed before propagation, so the STM does not see this. A mass offset
        ``dm`` scales burn ``j``'s acceleration ``k T / m_j`` by
        ``-dm / m_j``, so its effect is ``-dm / m_j * k`` times the burn's
        ``k_thrust`` STM column, which is added to the perturbation leg by leg
        (``m_j`` is taken at the burn's mid epoch, ``k`` is the leg's
        ``k_thrust`` value, ``1`` unless set). This is why every burn leg must
        carry a ``k_thrust*`` component. The
        legs' STMs restart at the identity, so a ``k_thrust`` shared by a
        group of burns still gives each burn its own column.

        The seed has been verified against central finite differences on a
        4-burn mission with all six Cartesian constraints and a free
        ``end_time``: agreement was 0.018 percent on position rows and 1.3
        percent on velocity rows at ``h = 1e-4``, degrading monotonically
        toward ``h = 1e-8``, the signature of a correct derivative. Anyone
        re-testing it should leave substantial coast between the burn boundary
        and the constraint epoch; with little downstream coast the true
        sensitivity falls to about 1e-8 and relative-error checks become
        meaningless.
        """
        if output_projection == "custom" and chain_map is None:
            raise ValueError("output_projection='custom' requires chain_map callable.")

        def project(mapped):
            return chain_map(mapped) if output_projection == "custom" else mapped

        def steps(n_steps):
            return range(n_steps) if partial_burn else [-1]

        stm_dict      = mission.segment_STMs
        segment_order = list(stm_dict.keys())
        last_segment  = len(segment_order) - 1
        partials_out  = OrderedDict()

        # (name, per step STMs, terminal STM, state dimension) per segment; the
        # terminal STM is the last entry, since the values are cumulative. A
        # segment with no STM keeps a placeholder so indices match segment_order.
        leg_info = []
        for seg in segment_order:
            entry = stm_dict[seg]
            if Trajectory.is_structured_stm(entry):
                # Every step is read below, so a structured history is
                # rebuilt in full
                vals = Trajectory.structured_stm_history(entry)
                sd = entry["n"]
                leg_info.append((seg, vals, vals[-1].reshape(sd, sd), sd))
                continue
            if entry is None or getattr(entry, "quantity", None) is None:
                leg_info.append((seg, None, None, 0))
                continue
            vals = entry.quantity.values
            sd = int(np.sqrt(vals.shape[1]))
            leg_info.append((seg, vals, vals[-1].reshape(sd, sd), sd))

        # A burn segment is one the caller named and that actually propagated.
        burn_segments, seg_index_rep, seg_ctrl_names, seg_k_slice = [], {}, {}, {}
        if finite_burn_models:
            burn_segments = [seg for (seg, vals, _, _) in leg_info
                             if vals is not None and seg in finite_burn_models]
            for seg in burn_segments:
                idxmap = FiniteBurnUtils._get_index_rep(finite_burn_models.get(seg))
                if not idxmap:
                    raise ValueError(f"[{seg}] Missing StateArray index map for maneuver leg.")
                _, _, seg_ctrl_names[seg], seg_k_slice[seg] = FiniteBurnUtils._validate_leg_states(
                    seg, idxmap, control_keys)
                seg_index_rep[seg] = idxmap

                # The slices come from the leg's own state; a parameter carried
                # in from another leg would make the STM larger and shift them.
                declared = max(s.stop for s in idxmap.values()
                               if isinstance(s, slice) and s.stop is not None)
                sd = leg_info[segment_order.index(seg)][3]
                if sd != declared:
                    raise ValueError(
                        f"[{seg}] The leg's STM is {sd}x{sd} but its state declares "
                        f"{declared} components, so the state slices would not line "
                        f"up with the STM columns."
                    )

        # Control sensitivities: the STM columns inside the burn, then the
        # burn's terminal sensitivity chained downstream.
        for seg_name in burn_segments:
            # A burn leg without a u_vec state has no control columns in its
            # STM, so there is nothing to chain downstream. Its timing
            # partials are still computed below.
            if not seg_ctrl_names.get(seg_name):
                continue
            idx_leg = segment_order.index(seg_name)
            _, phi_seq, _, sd = leg_info[idx_leg]
            downstream_cart = np.eye(6)
            for j in range(idx_leg, len(segment_order)):
                _, phi_seq_j, Phi_current, sd_j = leg_info[j]
                if Phi_current is None:
                    continue
                if j > idx_leg:
                    downstream_to_seg_start = downstream_cart.copy()
                    downstream_cart = FiniteBurnUtils._cartesian_block(Phi_current) @ downstream_cart
                if j != last_segment and not segment_level:
                    continue

                for u_key in seg_ctrl_names.get(seg_name, []):
                    ctrl_slice = seg_index_rep[seg_name][u_key]
                    if j > idx_leg:
                        dX_burn_end = phi_seq[-1].reshape(sd, sd)[:6, ctrl_slice]
                        projections = [project(FiniteBurnUtils._cartesian_block(phi_seq_j[k].reshape(sd_j, sd_j))
                                               @ downstream_to_seg_start @ dX_burn_end)
                                       for k in steps(phi_seq_j.shape[0])]
                    else:
                        projections = [project(phi_seq[k].reshape(sd, sd)[:6, ctrl_slice])
                                       for k in steps(phi_seq.shape[0])]
                    partials_out[(segment_order[j], seg_name, u_key)] = np.stack(projections)

        if not (finite_burn_models and epoch_dict):
            return partials_out

        # Mass term (see Notes): per burn, its k_thrust STM column at every
        # step, its mass and its mass flow.
        burn_info = {}
        for seg in burn_segments:
            fb = finite_burn_models[seg]
            t0_b, t1_b = epoch_dict.get(f"{seg}.t_start"), epoch_dict.get(f"{seg}.t_end")
            if t0_b is None or t1_b is None:
                raise ValueError(
                    f"[{seg}] epoch_dict needs '{seg}.t_start' and '{seg}.t_end': every "
                    f"burn's mass term enters the timing partials of the burns before it."
                )
            _, phi_seq_b, _, sd_b = leg_info[segment_order.index(seg)]
            k_cols = np.stack([phi_seq_b[k].reshape(sd_b, sd_b)[:6, seg_k_slice[seg]].ravel()
                               for k in range(phi_seq_b.shape[0])])  # (n_steps, 6)
            # The column is d(state)/dk; a mass offset scales the whole k*T/m,
            # so a burn propagated at k != 1 needs that k on its column.
            mass = float(np.asarray(fb._spacecraft.mass(0.5 * (t0_b + t1_b)).values).ravel()[0])
            burn_info[seg] = (fb, FiniteBurnUtils._k_thrust_value(fb) * k_cols, mass)

        def mass_flow(fb, epoch):
            rate = fb.maneuver.evaluate_polynomial(fb.maneuver.mass_flow, epoch)
            return float(np.asarray(rate.values).ravel()[0])

        def stored(j):
            return j == last_segment or segment_level

        # Timing sensitivities: a thrust acceleration seed injected at the
        # relevant boundary plus the mass term of every burn the change leaves
        # heavier or lighter (see Notes), carried leg by leg to the end.
        for seg_name in burn_segments:
            idx_leg = segment_order.index(seg_name)
            fb_model, k_cols, mass = burn_info[seg_name]
            _, phi_seq_burn, _, sd = leg_info[idx_leg]
            n_burn = phi_seq_burn.shape[0]

            for which in time_keys:
                epoch = epoch_dict.get(f"{seg_name}.{which}")
                if epoch is None:
                    continue
                # The thrust acceleration the burn is propagated with, its own
                # k_thrust/dRA/dDEC included.
                a_vec = np.asarray(fb_model.compute_acceleration(
                    None, FiniteBurnUtils._burn_parameters(fb_model), epoch,
                    fb_model._spacecraft)).reshape(3)
                seed = np.zeros(6)
                if which == "t_start":
                    # Starting later applies less thrust, and leaves mdot more
                    # propellant for the rest of this burn and every later one.
                    seed[3:6] = -a_vec
                    dm = mass_flow(fb_model, epoch)
                else:
                    # Ending later applies more thrust, and leaves mdot less
                    # propellant for every later burn.
                    seed[3:6] = a_vec
                    dm = -mass_flow(fb_model, epoch)

                # Through the burn itself. A t_start seed enters at the burn's
                # start and is carried by Phi(t_k, t_start), plus this burn's
                # own mass term; a t_end seed enters at the burn's last epoch.
                def in_burn(k):
                    if which == "t_start":
                        return (FiniteBurnUtils._cartesian_block(phi_seq_burn[k].reshape(sd, sd)) @ seed
                                - dm / mass * k_cols[k])
                    return seed if k in (-1, n_burn - 1) else np.zeros(6)

                if stored(idx_leg):
                    partials_out[(seg_name, seg_name, which)] = np.stack(
                        [project(in_burn(k)) for k in steps(n_burn)])

                # Through every later leg; a later burn adds its own mass term,
                # -dm/m_j times its k_thrust column.
                dX_start = in_burn(-1)
                for j in range(idx_leg + 1, len(segment_order)):
                    seg_j, phi_seq_j, Phi_current, sd_j = leg_info[j]
                    if Phi_current is None:
                        continue
                    later_burn = burn_info.get(seg_j)

                    def in_leg(k):
                        dX = FiniteBurnUtils._cartesian_block(phi_seq_j[k].reshape(sd_j, sd_j)) @ dX_start
                        if later_burn is not None:
                            _, k_cols_j, mass_j = later_burn
                            dX = dX - dm / mass_j * k_cols_j[k]
                        return dX

                    if stored(j):
                        partials_out[(seg_j, seg_name, which)] = np.stack(
                            [project(in_leg(k)) for k in steps(phi_seq_j.shape[0])])
                    dX_start = in_leg(-1)

        return partials_out

    @staticmethod
    def _cartesian_block(Phi):
        """
        The leading 6x6 position and velocity block of an STM.

        Parameters
        ----------
        Phi : ndarray
            Square STM of at least 6x6.

        Returns
        -------
        ndarray
        """
        return Phi[:6, :6]

    @staticmethod
    def _get_index_rep(maneuver):
        """
        Return a burn leg's state array index map.

        Parameters
        ----------
        maneuver : FiniteBurn or None
            The force model whose state array is read.

        Returns
        -------
        dict
            Component to slice, for example ``{'position': slice(0, 3),
            'u_vec': slice(6, 9)}``, as a copy. Empty when the maneuver or its
            state array is absent.

        Notes
        -----
        The state array is read from ``_state_vector``, which
        ``JacobianBuilder._compute_state_partials`` assigns onto each force model.
        Both the private and public spellings of the index map are accepted,
        because both appear depending on how the state array was built.
        """
        sv = getattr(maneuver, "_state_vector", None) if maneuver is not None else None
        if sv is None:
            return {}
        idx = getattr(sv, "_index_rep", None)
        if idx is None:
            idx = getattr(sv, "index_rep", None)
        return dict(idx) if idx is not None else {}

    @staticmethod
    def _burn_parameters(maneuver):
        """
        The ``k_thrust*`` / ``dRA*`` / ``dDEC*`` values a burn leg is propagated with.

        Parameters
        ----------
        maneuver : FiniteBurn
            The force model whose state array is read (see :meth:`_get_index_rep`).

        Returns
        -------
        dict
            ``{(name, spice_id): value}`` in the form ``FiniteBurn`` reads
            its parameters from; empty when the state array is absent, so
            the force model falls back to ``k_thrust=1``, ``dRA=dDEC=0``.
        """
        sv = getattr(maneuver, "_state_vector", None)
        params = {}
        for component in getattr(sv, "state", None) or []:
            if re.fullmatch(r"(k_thrust|dRA|dDEC)\d*", component[0]):
                value = component[5]
                value = getattr(value, "quantity", value)
                params[(component[0], component[4].spice_id)] = float(np.ravel(getattr(value, "values", value))[0])
        return params

    @staticmethod
    def _k_thrust_value(maneuver):
        """
        The ``k_thrust*`` value a burn leg is propagated with, ``1.0`` when
        the leg has none (see :meth:`_burn_parameters`).
        """
        values = [v for (name, _), v in FiniteBurnUtils._burn_parameters(maneuver).items()
                  if name.startswith("k_thrust")]
        return values[0] if values else 1.0

    @staticmethod
    def _slice_width(slc):
        """
        Width of a slice or index collection, zero when indeterminate.

        Parameters
        ----------
        slc : slice or sequence
            The index entry to measure.

        Returns
        -------
        int
            Number of components the entry covers. Zero means unknown rather
            than empty, and :meth:`_validate_leg_states` accepts it as such.
        """
        if isinstance(slc, slice):
            start = 0 if slc.start is None else slc.start
            stop = start if slc.stop is None else slc.stop
            step = 1 if slc.step is None else slc.step
            if step == 0:
                return 0
            if isinstance(start, int) and isinstance(stop, int):
                return max(0, (stop - start + (1 if step < 0 else 0)) // abs(step))
            return 0
        if hasattr(slc, "__len__"):
            return len(slc)
        return 0

    @staticmethod
    def _validate_leg_states(seg_name, idxmap, allow_ctrl):
        """
        Validate a burn leg's state composition and return its slices.

        Parameters
        ----------
        seg_name : str
            Segment name, used in the error messages.
        idxmap : dict
            Index map from :meth:`_get_index_rep`. Keys are component names,
            or tuples whose first element is the name.
        allow_ctrl : sequence of str or None
            Control names to keep. ``None`` keeps every discovered one.

        Returns
        -------
        pos_slice : slice
            Position components.
        vel_slice : slice
            Velocity components.
        ctrl_keys : list
            Control keys in stable order, plain ``u_vec`` first and then by
            numeric suffix.
        k_slice : slice
            The leg's ``k_thrust*`` component, whose STM column gives the
            mass term of the timing partials.

        Raises
        ------
        ValueError
            If the leg carries a state entry other than ``position``,
            ``velocity``, a kept ``u_vec*`` control, ``k_thrust*``, or an OD
            bias parameter (``dRA*``, ``dDEC*``, ``eta_srp``); does not carry
            exactly one position, one velocity and one ``k_thrust*``; or
            carries a slice of the wrong width.
        """
        def name_of(key):
            return key[0] if isinstance(key, tuple) else key

        keys     = list(idxmap.keys())
        pos_keys = [k for k in keys if name_of(k) == "position"]
        vel_keys = [k for k in keys if name_of(k) == "velocity"]
        k_keys   = [k for k in keys if re.fullmatch(r"k_thrust\d*", name_of(k))]
        ctrl_all = [k for k in keys if name_of(k) == "u_vec" or name_of(k).startswith("u_vec")]
        if allow_ctrl is not None:
            allow = set(allow_ctrl)
            ctrl_keys = [k for k in ctrl_all if name_of(k) in allow]
        else:
            ctrl_keys = ctrl_all

        # OD bias parameters may sit on a burn leg; they are not differentiated
        # against here, and the chaining only reads the 6x6 Cartesian block.
        ignored = [k for k in keys if re.fullmatch(r"(dRA|dDEC)\d*|eta_srp", name_of(k))]
        allowed_now = ({"position", "velocity"} | {name_of(k) for k in ctrl_keys}
                       | {name_of(k) for k in k_keys} | {name_of(k) for k in ignored})
        unknown = [k for k in keys if name_of(k) not in allowed_now]
        if unknown:
            raise ValueError(
                f"[{seg_name}] Unsupported state entries in maneuver leg: "
                f"{unknown}. Only 'position', 'velocity', 'u_vec*', "
                f"'k_thrust*', 'dRA*', 'dDEC*' and 'eta_srp' are allowed."
            )
        if len(pos_keys) != 1 or len(vel_keys) != 1:
            raise ValueError(
                f"[{seg_name}] Expected exactly one 'position' and one "
                f"'velocity', found position={pos_keys}, "
                f"velocity={vel_keys}."
            )
        if len(k_keys) != 1:
            raise ValueError(
                f"[{seg_name}] Expected exactly one 'k_thrust' state on the burn "
                f"leg, found {k_keys}. Its STM column gives the mass term of the "
                f"timing partials (a later or shorter burn leaves the spacecraft "
                f"heavier for every later thrusting epoch), so every burn leg "
                f"must carry one."
            )
        k_slice = idxmap[k_keys[0]]
        if FiniteBurnUtils._slice_width(k_slice) not in (0, 1):
            raise ValueError(
                f"[{seg_name}] 'k_thrust' must have width 1 "
                f"(got {FiniteBurnUtils._slice_width(k_slice)})."
            )

        pos_slice = idxmap[pos_keys[0]]
        vel_slice = idxmap[vel_keys[0]]
        pw, vw = FiniteBurnUtils._slice_width(pos_slice), FiniteBurnUtils._slice_width(vel_slice)
        if pw not in (0, 3) or vw not in (0, 3):
            raise ValueError(
                f"[{seg_name}] 'position'/'velocity' slices must be width 3 "
                f"(got widths pos={pw}, vel={vw})."
            )
        for ck in ctrl_keys:
            sw = FiniteBurnUtils._slice_width(idxmap[ck])
            if sw not in (0, 3):
                raise ValueError(f"[{seg_name}] Control '{ck}' must have width 3 (got {sw}).")

        def suffix_order(key):
            name = name_of(key)
            if name == "u_vec":
                return 0
            suffix = name.replace("u_vec", "")
            return int(suffix) if suffix.isdigit() else 999

        return pos_slice, vel_slice, sorted(ctrl_keys, key=suffix_order), k_slice
