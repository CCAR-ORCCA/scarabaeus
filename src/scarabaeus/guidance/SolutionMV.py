# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import copy
import warnings
from datetime import datetime, timezone
import numpy as np
import spiceypy as spice

from scarabaeus.utils.Verbosity import Verbosity

# -----------------------#
#    Class Definition   #
# -----------------------#


class SolutionMV:
    """ Console reports, record access, and export for a solved finite burn problem.

    Reads a solved ``TrajectoryOptProblem``: prints the improving iterates,
    decision variables, constraint residuals, and mission metrics as plain
    console tables, hands back the best record and its maneuvers, and writes
    the solution as an EMTG ``mission_maneuver_spec``. Every method is a static
    or class method; the class holds no state beyond its unit-label class
    attributes. The ``print_*`` reports print when called, whatever the library
    default (:class:`~scarabaeus.Verbosity`).

    Notes
    -----
    Unit labels are ``<name>_units`` class attributes, one per decision
    variable name and constraint state component, looked up with
    ``getattr(cls, f"{name}_units", "-")`` so an unknown name prints ``-``.

    Examples
    --------
    After a solve:

    .. code-block:: python

        best = SolutionMV.best_record(problem)
        SolutionMV.print_records(problem)
        SolutionMV.print_dvs(problem, best["x"])
        SolutionMV.print_constraints(problem)
        SolutionMV.print_mission_metrics(problem)
    """

    # ------------------------------------------------------------------
    # Unit labels
    # ------------------------------------------------------------------

    # Physical unit label per decision variable name, looked up as
    # getattr(cls, f"{variable_name}_units", "-"); matched to the units used in
    # DecisionVariable's default_<variable_name>_bounds class attributes.
    ux_units         = "-"
    uy_units         = "-"
    uz_units         = "-"
    ra_units         = "deg"
    dec_units        = "deg"
    start_time_units = "s"
    end_time_units   = "s"

    # Physical unit label per constraint state component, including the B-plane
    # and close-approach components Constraint computes from the full state.
    x_units          = "km"
    y_units          = "km"
    z_units          = "km"
    vx_units         = "km/s"
    vy_units         = "km/s"
    vz_units         = "km/s"
    bdott_units      = "km"
    bdotr_units      = "km"
    rdotv_units      = "km^2/s"

    # ------------------------------------------------------------------
    # Headers
    # ------------------------------------------------------------------

    @staticmethod
    def print_section_header(title: str, char: str = "=") -> None:
        """
        Print a section heading bracketed by rule lines, as
        :meth:`Verbosity.banner <scarabaeus.Verbosity.banner>` does.

        Parameters
        ----------
        title : str
            The heading text, ``"<Class>: <what>"`` by the library's convention.
        char : str, optional
            Character used for the rule lines. Defaults to ``"="``.
        """
        print()
        print(char * Verbosity.WIDTH)
        print(title)
        print(char * Verbosity.WIDTH)

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    @classmethod
    def _get_epoch_time(cls, problem, epoch: float) -> str:
        """
        Cached SPICE conversion of an epoch to a TDB calendar string, for
        pretty-printing epochs.

        Parameters
        ----------
        problem : TrajectoryOptProblem
            Holds the cache, as ``problem._epoch_time_lookup``.
        epoch : float
            Ephemeris time (TDB seconds past J2000).

        Returns
        -------
        str
            TDB calendar string with millisecond precision, e.g.
            ``"2008-09-13T00:00:00.000"`` (TDB, the time system the epochs
            are in, so no leap seconds are involved).

        Notes
        -----
        Converts through ``EpochArray`` (a TDB epoch rendered in its own time
        system), imported here rather than at the top: this module is imported
        at the very top of ``scarabaeus/__init__.py``, before ``EpochArray``
        exists.

        A failed conversion is not fatal (for example, no leapseconds kernel
        loaded); the function falls back to returning the epoch as a formatted
        TDB number so the caller still gets something readable.

        The cache lives on ``problem`` so two problems in the same session
        cannot see each other's entries. Keying it on the epoch value is safe;
        see :meth:`_get_maneuver_name` for why maneuver names are not cached.
        """
        if not hasattr(problem, "_epoch_time_lookup"):
            problem._epoch_time_lookup = {}
        epoch_time_lookup = problem._epoch_time_lookup
        if epoch in epoch_time_lookup:
            return epoch_time_lookup[epoch]
        try:
            from scarabaeus import EpochArray
            tdb_time = EpochArray(float(epoch), sys="TDB", rep="ISOC", prec=3).times
            epoch_time_lookup[epoch] = tdb_time
            return tdb_time
        except Exception:
            # SPICE conversion unavailable -> formatted epoch instead.
            formatted = f"{epoch:.6f} TDB"
            epoch_time_lookup[epoch] = formatted
            return formatted

    @staticmethod
    def _get_maneuver_name(problem, maneuver, dv_maneuver_idx: int) -> str:
        """
        Resolve a maneuver object to its finite-burn label.

        Parameters
        ----------
        problem : TrajectoryOptProblem
            Supplies ``_maneuvers`` (the current post-``evaluate_x`` list) and
            ``_finite_burn_names``.
        maneuver : Maneuver
            The maneuver whose name is wanted.
        dv_maneuver_idx : int
            The decision variable's ``maneuver_idx``. Used as the fallback name
            when identity-matching fails.

        Returns
        -------
        str
            Either the matched finite-burn name (e.g. ``"burn3"``) or
            ``"maneuver_<idx>"`` if no match.

        Notes
        -----
        Matches by identity, not equality, because deep-copied maneuvers compare
        equal without being the same object.

        Deliberately not cached. Every ``evaluate_x`` replaces the maneuvers
        with fresh copies and frees the old ones, and Python reuses a freed
        object's ``id``, so a cache keyed on ``id(maneuver)`` handed new
        maneuvers the names of dead ones and labelled burns wrongly in the
        reports. The scan below is a few hundred identity checks at most.
        """
        for j, ref_maneuver in enumerate(problem._maneuvers):
            if maneuver is ref_maneuver:
                return problem._finite_burn_names[j]
        return f"maneuver_{dv_maneuver_idx}"

    @staticmethod
    def _get_variable_max(problem) -> int:
        """
        Length of the longest variable name across the problem's decision
        variables, floored at 10 for a minimum column width.

        Parameters
        ----------
        problem : TrajectoryOptProblem

        Returns
        -------
        int
        """
        variable_max = max((len(dv.variable_name) for dv in problem._decision_variables), default=0)
        return max(variable_max, 10)

    @classmethod
    def _get_maneuver_max(cls, problem) -> int:
        """
        Length of the longest maneuver name across the problem, floored at 10.

        Parameters
        ----------
        problem : TrajectoryOptProblem

        Returns
        -------
        int
        """
        maneuver_max = max((len(cls._get_maneuver_name(problem, dv.maneuver, dv.maneuver_idx))
                            for dv in problem._decision_variables), default=0)
        return max(maneuver_max, 10)

    # ------------------------------------------------------------------
    # Solution records
    # ------------------------------------------------------------------

    @classmethod
    def print_records(cls, problem) -> None:
        """
        Print the list of improving iterates stored on the problem.

        Parameters
        ----------
        problem : TrajectoryOptProblem
            Reads ``problem._solution_records``. If the list is empty a
            placeholder line is printed instead of an empty table.

        Notes
        -----
        This prints only and returns nothing. For the best record itself, use
        :meth:`best_record`.
        """
        Verbosity.banner("SolutionMV: solution records (improving iterates)")

        if not problem._solution_records:
            print("  no improving records were captured")
            return

        best = SolutionMV.best_record(problem)
        print(f"       {'idx':>4}  {'iter':>5}  {'violation':>13}  {'objective':>13}  {'saved for':>9}  "
              f"{'IPOPT inf_pr':>13}  {'inf_du (-)':>13}  {'miss (m)':>13}  {'miss (m/s)':>13}  "
              f"{'rdotv (km2/s)':>13}")
        print(f"       {'-' * 4}  {'-' * 5}  {'-' * 13}  {'-' * 13}  {'-' * 9}  {'-' * 13}  {'-' * 13}  "
              f"{'-' * 13}  {'-' * 13}  {'-' * 13}")
        for i, record in enumerate(problem._solution_records):
            # A dash stands in for a miss this problem does not constrain, and
            # for a value an older record (before 2026-11-13) does not have.
            def num(key, fmt):
                value = record.get(key)
                return f"{value:>13{fmt}}" if value is not None else f"{'-':>13}"
            marker = "  best " if record is best else "       "
            print(f"{marker}{i:>4}  "
                  f"{record['iter_count']:>5}  "
                  f"{num('violation', '.4e')}  "
                  f"{num('objective', '.6e')}  "
                  f"{record.get('saved_for') or '-':>9}  "
                  f"{num('inf_pr', '.4e')}  "
                  f"{num('inf_du', '.4e')}  "
                  f"{num('miss_m', '.3f')}  "
                  f"{num('miss_ms', '.3f')}  "
                  f"{num('miss_rdotv', '.4e')}")

    @staticmethod
    def record_violation(record) -> float:
        """A record's constraint violation: ``"violation"``, or ``"inf_pr"``
        for a record from before 2026-11-13 (which has no ``"violation"``)."""
        return record["violation"] if record.get("violation") is not None else record["inf_pr"]

    @staticmethod
    def best_record(problem, feasibility_tol=None):
        """
        Return the best improving iterate.

        Parameters
        ----------
        problem : TrajectoryOptProblem
            Reads ``problem._solution_records``.
        feasibility_tol : float, optional
            Largest violation that counts as feasible. Default:
            ``problem.record_feasibility_tol`` (None: rank by violation only).

        Returns
        -------
        dict or None
            ``None`` if no improving iterate was captured; otherwise

            - among the feasible records (``violation <= feasibility_tol``),
              the one with the lowest ``"objective"`` -- the targets are met,
              so the one using the least propellant;
            - with no feasible record, the one with the lowest violation.

            See ``TrajectoryOptProblem.intermediate`` for the record keys.

        Notes
        -----
        ``intermediate()`` records an iterate when it lowers the violation, or
        when it is feasible and lowers the objective, so the last record is not
        always the best; the records are compared here.
        """
        records = problem._solution_records
        if not records:
            return None

        tol = feasibility_tol if feasibility_tol is not None else getattr(problem, "record_feasibility_tol", None)
        violation = SolutionMV.record_violation
        if tol is not None:
            feasible = [r for r in records if violation(r) <= tol and r.get("objective") is not None]
            if feasible:
                return min(feasible, key=lambda r: r["objective"])
        return min(records, key=violation)

    @classmethod
    def unpack_records(cls, problem) -> list:
        """
        Turn each solution record into a self-contained snapshot of the
        problem at that iterate.

        Parameters
        ----------
        problem : TrajectoryOptProblem

        Returns
        -------
        list of dict
            One dict per record. Each dict holds:
            ``iter_count``, ``violation``, ``objective``, ``saved_for``,
            ``inf_pr``, ``inf_du``, ``obj_value``, ``miss_m``, ``miss_ms``,
            ``miss_rdotv``, ``x`` (scaled vector, copied), ``maneuvers`` (post-unpack list),
            ``dvs`` (list of per-DV dicts with scaled/physical values and
            absolute physical bounds), and ``residuals`` (unscaled constraint
            vector at this x).

        Notes
        -----
        ``apply_and_propagate`` is called on every record's ``x`` to rebuild the
        trajectory; the problem's cached ``_current_x`` is left pointing at the
        last record's ``x`` when the function returns. Callers that need the
        problem back at some other point must call ``evaluate_x(...)`` afterwards.
        """
        unpacked_records = []

        for record in problem._solution_records:
            # Rebuild the trajectory and maneuvers at this record's x.
            problem.evaluate_x(record["x"])
            maneuvers_at_record = list(problem._maneuvers)

            dvs_snapshot = []
            for i, dv in enumerate(problem._decision_variables):
                x_scaled = record["x"][i]
                physical_value = dv.unscale(x_scaled)
                dvs_snapshot.append({
                    "idx":            i,
                    "variable_name":  dv.variable_name,
                    "maneuver_idx":   dv.maneuver_idx,
                    "maneuver_name":  cls._get_maneuver_name(problem, dv.maneuver, dv.maneuver_idx),
                    "scaled":         float(x_scaled),
                    "physical":       float(physical_value),
                    "sf":             float(dv._sf),
                    "lb":             float(dv._abs_lb),
                    "ub":             float(dv._abs_ub),
                })

            residuals = problem._constraint_vector.evaluate_unscaled(problem._trajectory)

            unpacked_records.append({
                "iter_count": record["iter_count"],
                "violation":  SolutionMV.record_violation(record),
                "objective":  record.get("objective"),
                "saved_for":  record.get("saved_for"),
                "inf_pr":     record["inf_pr"],
                "inf_du":     record["inf_du"],
                "obj_value":  record["obj_value"],
                "miss_m":     record.get("miss_m"),
                "miss_ms":    record.get("miss_ms"),
                "miss_rdotv": record.get("miss_rdotv"),
                "x":         record["x"].copy(),
                "maneuvers":  maneuvers_at_record,
                "dvs":        dvs_snapshot,
                "residuals":  np.asarray(residuals).copy(),
            })

        return unpacked_records

    @staticmethod
    def maneuvers_from_records(problem) -> list:
        """
        Return the maneuvers corresponding to the best record captured by the
        solve.

        Parameters
        ----------
        problem : TrajectoryOptProblem

        Returns
        -------
        list of Maneuver
            Deep-copied maneuvers with the best iterate's solution values
            applied. Empty list if no records were captured.

        Notes
        -----
        "Best" is :meth:`best_record`: the feasible record with the lowest
        objective, else the record with the lowest violation.

        The problem's cached ``_current_x`` is left pointing at the best
        record's ``x`` after this call.
        """
        if not problem._solution_records:
            return []
        best_record = SolutionMV.best_record(problem)
        # Rebuild the maneuvers at the best iterate and hand back independent copies.
        problem.evaluate_x(best_record["x"])
        return [copy.deepcopy(m) for m in problem._maneuvers]

    @classmethod
    def print_record_maneuvers(cls, problem, x: np.ndarray) -> None:
        """
        Print the best record's maneuvers (``maneuvers_from_records``), one block
        per burn: RA, Dec, start, end, burn duration and thrust.

        ``maneuvers_from_records`` always returns the best record; the solution
        actually exported is ``x``, which is the best record only when it was
        chosen with ``best_record`` (or when IPOPT's final point happens to be it).
        A line under the heading says which, so the table is never mistaken for
        the exported solution when they differ.

        Parameters
        ----------
        problem : TrajectoryOptProblem
        x : np.ndarray
            The scaled decision vector being exported.

        Notes
        -----
        ``maneuvers_from_records`` leaves the problem at the best record's ``x``;
        call ``problem.evaluate_x(x)`` afterwards to put the exported solution back.
        """
        Verbosity.banner("SolutionMV: maneuvers from the records")

        best = cls.best_record(problem)
        maneuvers = cls.maneuvers_from_records(problem)
        if not maneuvers:
            print("  no records were captured")
            return

        # Say whether the best record is the exported solution.
        if np.array_equal(best["x"], x):
            print("  the best record is the exported solution, the one print_dvs "
                  "and the handoff show")
        else:
            print("  not the exported solution: x is not the best record here "
                  "(IPOPT's final point was exported, for example); print_dvs "
                  "shows the exported one")

        # One block per burn, named as in the mission.
        names = getattr(problem, "_finite_burn_names", None) or [f"burn {i}" for i in range(len(maneuvers))]
        for name, m in zip(names, maneuvers):
            t0, t1 = float(np.ravel(m.start_time.et)[0]), float(np.ravel(m.end_time.et)[0])
            if m.ra is None:
                pointing = [("RA / Dec", "time-varying")]
            else:
                pointing = [
                    ("RA", f"{float(np.ravel(m.ra.values)[0]):.6f} deg"),
                    ("Dec", f"{float(np.ravel(m.dec.values)[0]):.6f} deg"),
                ]
            Verbosity.heading(f"SolutionMV: {name}")
            Verbosity.fields(pointing + [
                ("start", f"{t0:.6f} s ET"),
                ("end", f"{t1:.6f} s ET"),
                ("burn duration", f"{t1 - t0:.6f} s"),
                ("thrust", f"{np.ravel(m.thrust.values)[-1] * 1000:.6f} N"),
            ])

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    @classmethod
    def print_dvs(cls, problem, x: np.ndarray) -> None:
        """
        Print each decision variable at a given scaled vector, with bounds and
        scale factors.

        Parameters
        ----------
        problem : TrajectoryOptProblem
        x : np.ndarray
            Scaled decision vector, in decision-vector order.

        Notes
        -----
        Prints both the scaled value and the unscaled physical value. Bounds are
        the absolute physical bounds ``_abs_lb``/``_abs_ub`` the variable is
        actually scaled against: after the epoch offset for time variables, the
        ``end_time`` clamps, and, for an angle, the ``default_<variable_name>_bounds``
        fallback.
        ``lb``/``ub`` would show the raw user input instead, which is an offset
        for time variables and ``None`` when the default was used.
        """
        Verbosity.banner("SolutionMV: decision variables")

        variable_max = cls._get_variable_max(problem)
        maneuver_max = cls._get_maneuver_max(problem)

        print(f"  {'idx':>4}  {'variable':<{variable_max}}  "
              f"{'maneuver':<{maneuver_max}}  {'scaled (-)':>14}  {'physical':>14}  "
              f"{'units':>6}  {'sf':>14}  {'bounds (physical)':>34}")
        print(f"  {'-' * 4}  {'-' * variable_max}  {'-' * maneuver_max}  "
              f"{'-' * 14}  {'-' * 14}  {'-' * 6}  {'-' * 14}  {'-' * 34}")

        for i, dv in enumerate(problem._decision_variables):
            x_scaled = x[i]
            physical_value = dv.unscale(x_scaled)
            maneuver_name = cls._get_maneuver_name(problem, dv.maneuver, dv.maneuver_idx)
            bounds_str = f"[{dv._abs_lb:.4e}, {dv._abs_ub:.4e}]"
            unit = getattr(cls, f"{dv.variable_name}_units", "-")

            print(f"  {i:>4}  "
                  f"{dv.variable_name:<{variable_max}}  "
                  f"{maneuver_name:<{maneuver_max}}  "
                  f"{x_scaled:>+14.6f}  "
                  f"{physical_value:>+14.6e}  "
                  f"{unit:>6}  "
                  f"{dv._sf:>14.4e}  "
                  f"{bounds_str:>34}")

    @classmethod
    def print_constraints(cls, problem) -> None:
        """
        Print the current constraint residuals in physical units.

        Parameters
        ----------
        problem : TrajectoryOptProblem
            Uses ``_constraint_vector.evaluate_unscaled`` on the current
            ``_trajectory`` for the residual.

        Notes
        -----
        Residuals are shown as ``actual - target`` in the state's own physical
        units (km for position, km/s for velocity).
        """
        Verbosity.banner("SolutionMV: constraints (current trajectory)")

        residuals = problem._constraint_vector.evaluate_unscaled(problem._trajectory)

        print(f"  {'idx':>4}  {'component':<11}  {'target':>16}  "
              f"{'units':>6}  {'residual':>16}  {'epoch (TDB)':<26}")
        print(f"  {'-' * 4}  {'-' * 11}  {'-' * 16}  {'-' * 6}  {'-' * 16}  {'-' * 26}")

        for i, constraint in enumerate(problem._constraints):
            epoch_str = cls._get_epoch_time(problem, constraint.epoch)
            unit = getattr(cls, f"{constraint.state_component}_units", "-")
            print(f"  {i:>4}  "
                  f"{constraint.state_component:<11}  "
                  f"{constraint.target:>16.6e}  "
                  f"{unit:>6}  "
                  f"{residuals[i]:>+16.6e}  "
                  f"{epoch_str:<26}")

    @classmethod
    def print_mission_metrics(cls, problem) -> None:
        """
        Print a small header of scalar mission metrics: total burn duration,
        number of maneuvers, and a first look at the current objective.

        Parameters
        ----------
        problem : TrajectoryOptProblem
        """
        Verbosity.banner("SolutionMV: mission metrics")

        total_duration = 0.0
        for maneuver in problem._maneuvers:
            # Unwrap start and end times as ET floats from either shape.
            start_time_et = (float(np.asarray(maneuver.start_time.times.values).reshape(-1)[0])
                             if hasattr(maneuver.start_time, "times")
                             else float(maneuver.start_time.values))
            end_time_et = (float(np.asarray(maneuver.end_time.times.values).reshape(-1)[0])
                           if hasattr(maneuver.end_time, "times")
                           else float(maneuver.end_time.values))
            total_duration += end_time_et - start_time_et

        Verbosity.fields([
            ("total burn duration", f"{total_duration:.6f} s"),
            ("maneuvers", len(problem._maneuvers)),
        ])

    # ------------------------------------------------------------------
    # Solution export
    # ------------------------------------------------------------------

    @classmethod
    def write_maneuver_spec(cls, problem, maneuvers: list, out_path: str, Orbiter) -> None:
        """
        Write a maneuver spec file in EMTG's ``mission_maneuver_spec`` format.

        Parameters
        ----------
        problem : TrajectoryOptProblem
            Provides the ``_finite_burn_names`` for labeling.
        maneuvers : list of Maneuver
            The maneuvers to serialise. Usually from ``maneuvers_from_records``.
        out_path : str
            Path to the output file.
        Orbiter : Spacecraft
            Spacecraft used to read the mass profile at each burn's start and
            end. Passed by the caller so the spec captures the same spacecraft
            that was propagated against.

        Notes
        -----
        Matches the column layout EMTG itself writes: ``<EVENTNAME>,
        <NUMBER_OF_MANEUVERS>,<FRAME>,<EPOCH(ET)>,<THRX>,<THRY>,<THRZ>,
        <THRMAG[N]>,<SMASS[kg]>,<MDOT[kg/s]>,<DUTY>,<FMASS[kg]>,<DV[km/s]>,
        <DUR[s]>,<EPOCH(ET seconds)>``. One maneuver per line
        (``NUMBER_OF_MANEUVERS`` is always ``1``), and ``FRAME`` is always
        ``EME2000`` - this framework always propagates in J2000, which SPICE
        treats as the same frame.

        ``EPOCH(ET)`` and ``EPOCH(ET seconds)`` reproduce EMTG's own
        convention: both are derived from a pure Julian Date continuum
        (``JD = 2451545.0 + et / 86400``) with no leap second correction,
        rather than SPICE's leap-second-aware UTC conversion - confirmed
        against ``PSFB_EMintercept_thrustingfile.mission_maneuver_spec`` to
        sub-microsecond precision. ``EPOCH(ET seconds)`` is that same JD
        converted to Modified Julian Date and then to seconds.

        ``DUTY`` is always ``1.0``: ``DUR[s]`` here is already the maneuver's
        true burn duration, not a padded segment awaiting a duty cycle
        correction.

        ``DV[km/s]`` is not tracked directly on a ``Maneuver``, so it is
        recovered from the rocket equation using this same burn's thrust and
        mass flow: exhaust velocity ``THRMAG[kN] / MDOT[kg/s]`` is already in
        km/s (kN/kg = km/s^2, so dividing by kg/s gives km/s), multiplied by
        ``ln(SMASS / FMASS)``.
        """
        if not maneuvers:
            warnings.warn("SolutionMV: no maneuvers given, spec not written", stacklevel=2)
            return

        # J2000.0 and the Unix epoch, both expressed as Julian Dates - the two
        # fixed points needed to turn `et` into a pure calendar continuum with
        # no leap seconds, matching EMTG's own convention.
        j2000_jd      = 2451545.0
        unix_epoch_jd = 2440587.5

        def et_to_mjd_seconds(et):
            # EMTG's EPOCH(ET seconds) column: MJD expressed in seconds.
            jd = j2000_jd + et / 86400.0
            return (jd - 2400000.5) * 86400.0

        def et_to_calendar_str(et):
            # EMTG's EPOCH(ET) column: a "YYYY Mon DD  HH:MM:SS.ffffff" string.
            jd = j2000_jd + et / 86400.0
            unix_seconds = (jd - unix_epoch_jd) * 86400.0
            dt = datetime.fromtimestamp(unix_seconds, tz=timezone.utc)
            return dt.strftime("%Y %b %d  %H:%M:%S.%f")

        with open(out_path, "w") as fh:
            # EMTG's own column header.
            fh.write("<EVENTNAME>,<NUMBER_OF_MANEUVERS>,<FRAME>,<EPOCH(ET)>,"
                     "<THRX>,<THRY>,<THRZ>,<THRMAG[N]>,<SMASS[kg]>,<MDOT[kg/s]>,"
                     "<DUTY>,<FMASS[kg]>,<DV[km/s]>,<DUR[s]>,<EPOCH(ET seconds)>\n")
            for i, maneuver in enumerate(maneuvers):
                name = problem._finite_burn_names[i] if i < len(problem._finite_burn_names) else f"maneuver_{i}"
                start_time_et = (float(np.asarray(maneuver.start_time.times.values).reshape(-1)[0])
                                 if hasattr(maneuver.start_time, "times")
                                 else float(maneuver.start_time.values))
                end_time_et = (float(np.asarray(maneuver.end_time.times.values).reshape(-1)[0])
                               if hasattr(maneuver.end_time, "times")
                               else float(maneuver.end_time.values))
                burn_dur = end_time_et - start_time_et
                # DUR[s] above is already the true duration, not a padded
                # segment, so the duty cycle it implies is always the full 1.0.
                duty_cycle = 1.0

                # Thrust is a 6th-order polynomial; evaluate it at the burn's
                # start epoch rather than assuming it is constant.
                # evaluate_polynomial returns the raw value in kN - the
                # framework's internal convention.
                thrust_kn = float(np.asarray(
                    maneuver.evaluate_polynomial(maneuver.thrust, start_time_et).values
                ).reshape(-1)[0])
                thrust_n = thrust_kn * 1000.0

                # Mass flow rate, evaluated the same way. Already in kg/s.
                mdot = float(np.asarray(
                    maneuver.evaluate_polynomial(maneuver.mass_flow, start_time_et).values
                ).reshape(-1)[0])

                # Thrust-direction unit vector, rebuilt from ra/dec rather than
                # the ux/uy/uz polynomials - ra/dec are the values the
                # optimizer actually wrote onto this maneuver.
                ux_awu, uy_awu, uz_awu = maneuver.spherical_to_cartesian(
                    ra  = maneuver.ra,
                    dec = maneuver.dec,
                )
                ux = float(np.asarray(ux_awu.values).reshape(-1)[0])
                uy = float(np.asarray(uy_awu.values).reshape(-1)[0])
                uz = float(np.asarray(uz_awu.values).reshape(-1)[0])

                # Spacecraft mass at the burn's start and end.
                smass = float(np.asarray(Orbiter.get_mass(start_time_et).values).reshape(-1)[0])
                fmass = float(np.asarray(Orbiter.get_mass(end_time_et).values).reshape(-1)[0])

                # Delta-v from the rocket equation: exhaust velocity (already
                # km/s, since kN/(kg/s) = km/s) times the log mass ratio.
                exhaust_velocity = thrust_kn / mdot
                delta_v = exhaust_velocity * np.log(smass / fmass)

                epoch_cal         = et_to_calendar_str(start_time_et)
                epoch_et_seconds  = et_to_mjd_seconds(start_time_et)

                fh.write(f"{name}, 1, EME2000, {epoch_cal}, "
                         f"{ux:.14f}, {uy:.14f}, {uz:.14f}, {thrust_n:.10f}, "
                         f"{smass:.10f}, {mdot:.8e}, {duty_cycle:.14f}, {fmass:.10f}, "
                         f"{delta_v:.15f}, {burn_dur:.5f}, {epoch_et_seconds:.10f}\n")

        if Verbosity.resolve() >= Verbosity.SUMMARY:
            print(f"SolutionMV: maneuver spec written to {out_path}")

    @staticmethod
    def create_maneuvers_from_solution(problem, solution):
        """
        Rebuild the maneuver objects for a scaled decision vector.

        Parameters
        ----------
        problem : TrajectoryOptProblem
        solution : np.ndarray
            Scaled decision vector.

        Returns
        -------
        list of Maneuver
            Fresh deep copies with the solution values written on. Only the
            maneuvers that carry decision variables, in first-seen order.

        Notes
        -----
        Does not propagate. Use with the current trajectory only if you want
        just the maneuver values; call ``problem.evaluate_x(solution)`` first
        if you need a propagated trajectory too.
        """
        return problem._decision_vector.unpack_solution(solution)

    @staticmethod
    def create_trajectory_from_solution(problem, solution):
        """
        Rebuild and propagate the trajectory for a scaled decision vector.

        Parameters
        ----------
        problem : TrajectoryOptProblem
            The assembled problem.
        solution : np.ndarray
            Scaled decision vector.

        Returns
        -------
        trajectory : Trajectory
            The propagated trajectory carrying the solution's maneuver values.

        Notes
        -----
        The companion to ``create_maneuvers_from_solution``, which returns the
        maneuver objects without propagating. Use that one when only the maneuver
        values are wanted, and this one when the states are needed too.

        ``evaluate_x`` caches on exact equality of the decision vector, so calling
        this with an ``x`` the problem has already evaluated returns the trajectory
        in hand rather than propagating again.

        It also has side effects the caller inherits: ``problem``'s trajectory,
        maneuver list, and constraint states are all replaced with the ones this
        solution implies. That is the same thing every IPOPT callback does, so it
        is not a surprise, but it means a later call with a different solution
        moves the problem with it.

        See Also
        --------
        scarabaeus.guidance.SolutionMV.create_maneuvers_from_solution : Returns the maneuvers without propagating.
        """
        # evaluate_x rebuilds or cache-hits, and returns the trajectory itself.
        return problem.evaluate_x(solution)
