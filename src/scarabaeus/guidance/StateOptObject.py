# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline

# -----------------------#
#    Class Definition   #
# -----------------------#


class StateOptObject:
    """ A Cartesian state at a single epoch, optionally derived from a trajectory.

    Parameters
    ----------
    trajectory : :class:`~scarabaeus.Trajectory`
        Propagated trajectory carrying ``segment_epochsTDB``,
        ``segment_positions`` and ``segment_velocities``. Retained on the
        object whether or not it is used to derive the state.
    epoch : float
        Epoch of the state, in TDB seconds past J2000.
    x, y, z : float, optional
        Position components. Default to ``None``. If ``x`` is ``None``, all
        six components are interpolated from ``trajectory`` instead and the
        remaining arguments are ignored.
    vx, vy, vz : float, optional
        Velocity components. Default to ``None``. See ``x``.
    tol : float, optional
        Absolute epoch tolerance in seconds. Defaults to ``None``, resolved
        to ``1e-6``. Decides between two ways of answering: an epoch falling
        within ``tol`` of a stored sample gets that sample as-is, anything
        further away is interpolated. See Notes before changing it.

    Notes
    -----
    There are two ways to build one. Pass the six state components explicitly
    and they are stored as given. Or pass only a trajectory and an epoch, and
    the state is interpolated out of the trajectory at construction time.

    The ``tol`` setter exists for symmetry but is a footgun: ``tol`` is only
    read at construction, so post-construction assignments have no effect on
    the stored state. If you need a state with a different tol, build a new
    ``StateOptObject``.
    """

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def epoch(self) -> float:
        """Epoch of the state, in TDB seconds past J2000.

        Read only. The state is derived at construction time, so changing the
        epoch after the fact would leave the object reporting an old position
        at a new time. Build a new ``StateOptObject`` instead."""
        return self._epoch

    @property
    def x(self) -> float:
        """Position component along the frame x axis."""
        return self._x

    @x.setter
    def x(self, value):
        self._x = value

    @property
    def y(self) -> float:
        """Position component along the frame y axis."""
        return self._y

    @y.setter
    def y(self, value):
        self._y = value

    @property
    def z(self) -> float:
        """Position component along the frame z axis."""
        return self._z

    @z.setter
    def z(self, value):
        self._z = value

    @property
    def vx(self) -> float:
        """Velocity component along the frame x axis."""
        return self._vx

    @vx.setter
    def vx(self, value):
        self._vx = value

    @property
    def vy(self) -> float:
        """Velocity component along the frame y axis."""
        return self._vy

    @vy.setter
    def vy(self, value):
        self._vy = value

    @property
    def vz(self) -> float:
        """Velocity component along the frame z axis."""
        return self._vz

    @vz.setter
    def vz(self, value):
        self._vz = value

    @property
    def trajectory(self):
        """Trajectory the state was derived from. Read only."""
        return self._trajectory

    @property
    def tol(self) -> float:
        """Absolute epoch tolerance in seconds, as described in the class
        docstring. Applied at construction time only."""
        return self._tol

    @tol.setter
    def tol(self, value):
        self._tol = value

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------

    def __init__(
        self,
        trajectory,
        epoch,
        x=None,
        y=None,
        z=None,
        vx=None,
        vy=None,
        vz=None,
        tol=None,
    ):
        # Resolve None to the default so downstream reads never see None.
        self._tol = 1e-6 if tol is None else tol
        self._epoch = epoch
        self._trajectory = trajectory

        # No explicit state -> interpolate all six components from the trajectory.
        if x is None:
            self.update_state_from_trajectory(trajectory)
        else:
            self._x = x
            self._y = y
            self._z = z
            self._vx = vx
            self._vy = vy
            self._vz = vz

    # ------------------------------------------------------------------
    # Interpolation
    # ------------------------------------------------------------------

    @staticmethod
    def find_covering_segment(trajectory, query_epoch):
        """
        Find the name of the single trajectory segment a query epoch belongs to.

        Parameters
        ----------
        trajectory : :class:`~scarabaeus.Trajectory`
            Propagated trajectory carrying ``segment_epochsTDB`` and
            ``segment_positions``. Segments with no stored positions or no
            stored epochs are skipped.
        query_epoch : float
            Epoch of interest, TDB seconds past J2000.

        Returns
        -------
        str
            Name of the segment the query epoch belongs to.

        Raises
        ------
        KeyError
            If no segment in ``trajectory`` has stored positions and epochs,
            or if no segment's range contains the query epoch and the nearest
            segment's distance from it exceeds the largest inter-segment gap
            in the trajectory. The message names the query epoch, the nearest
            segment, its distance, and the largest gap.
        ValueError
            If more than two segments' ranges contain the query epoch, or if
            exactly two contain it but neither starts at the query epoch. The
            message names every candidate segment and its range.

        Notes
        -----
        Exactly one containing segment is returned as is. Two containing
        segments happens only when they share an exact endpoint epoch, since
        segment continuity is enforced when the mission sequence is built; by
        convention the segment that STARTS at that epoch is returned, not the
        one that ends there, so a shared boundary always resolves to the
        later of the two segments.

        When no segment's own range contains the query epoch, the allowance
        for how far outside a segment's range a match is still accepted is
        derived from the trajectory itself: the largest gap between any two
        chronologically adjacent segments' stored epochs. This replaces a
        fixed tolerance constant with a bound taken from the trajectory's own
        construction (its coast trims), so the check tightens or loosens with
        the trajectory instead of a magic number sized for one case.

        This method resolves segment coverage only; it does not interpolate
        a state or a partial from the chosen segment.
        """
        # Every segment with stored positions and epochs, in order.
        segments = []
        for segment_name in trajectory.segment_epochsTDB:
            if trajectory.segment_positions[segment_name] is None:
                continue

            segment_epochs = trajectory.segment_epochsTDB[segment_name]
            if segment_epochs is None:
                continue

            segments.append((segment_name, segment_epochs[0], segment_epochs[-1]))

        if not segments:
            raise KeyError(f"Query epoch {query_epoch} outside trajectory range (trajectory has no segments with stored positions and epochs).")

        containing = [(name, start, end) for name, start, end in segments if start <= query_epoch <= end]

        if len(containing) == 1:
            return containing[0][0]

        # Two containing segments only happens when they share an exact endpoint.
        if len(containing) == 2:
            # By convention, the segment that starts at the epoch owns it, not the one that ends there.
            starting_here = [name for name, start, end in containing if start == query_epoch]
            if len(starting_here) == 1:
                return starting_here[0]

            ranges = ", ".join(f"{name} [{start}, {end}]" for name, start, end in containing)
            raise ValueError(
                f"Query epoch {query_epoch} is contained by two segments that do not share "
                f"a start epoch with it: {ranges}.")

        if len(containing) > 2:
            ranges = ", ".join(f"{name} [{start}, {end}]" for name, start, end in containing)
            raise ValueError(f"Query epoch {query_epoch} is contained by more than two segments: {ranges}.")

        # No segment's own range contains the query epoch: the largest gap between
        # chronologically adjacent segments bounds how far outside a segment's
        # range a match is still accepted.
        ordered = sorted(segments, key=lambda segment: segment[1])
        gaps = [ordered[index + 1][1] - ordered[index][2] for index in range(len(ordered) - 1)]
        largest_gap = max(gaps) if gaps else 0.0

        # Each segment's distance from the query epoch, zero if the epoch is inside it.
        distances = [(name, max(start - query_epoch, query_epoch - end, 0.0)) for name, start, end in segments]
        nearest_name, nearest_distance = min(distances, key=lambda entry: entry[1])

        if nearest_distance > largest_gap:
            raise KeyError(
                f"Query epoch {query_epoch} is {nearest_distance} seconds from the nearest "
                f"segment {nearest_name}, farther than the largest inter-segment gap "
                f"({largest_gap} seconds) in this trajectory.")

        return nearest_name

    @staticmethod
    def get_partial_at_epoch(owner_epochs, partial_samples, query_epoch, atol=1e-6):
        """
        Return the partial derivative at a given epoch.

        Parameters
        ----------
        owner_epochs : array_like
            Epochs at which the partials were evaluated, TDB seconds past
            J2000.
        partial_samples : array_like
            Partials, indexed consistently with ``owner_epochs`` along the
            first axis.
        query_epoch : float
            Epoch of interest, TDB seconds past J2000.
        atol : float, optional
            Absolute tolerance in seconds for treating the query epoch as an
            exact match to a sampled epoch. Defaults to ``1e-6``.

        Returns
        -------
        ndarray
            ``partial_samples`` at ``query_epoch``: the matching sample if
            one is within ``atol``, otherwise a spline-interpolated value.

        Notes
        -----
        A query epoch that matches a sample to within ``atol`` returns that
        sample directly. Otherwise the partial is evaluated from a cubic
        spline fitted through ``owner_epochs``/``partial_samples``, clamped
        into the sampled range so the spline is never asked to extrapolate.

        This mirrors ``interpolate_at_epoch``'s treatment of the Cartesian
        state: a burn's partials solve the same variational ODE that
        produces position and velocity, so they are exactly as smooth
        between samples and just as safe to interpolate.
        """
        owner_epochs = np.asarray(owner_epochs)
        partial_samples = np.asarray(partial_samples)

        # Nearest sample by absolute epoch difference -> exact-match fast path.
        idx = np.argmin(np.abs(owner_epochs - query_epoch))
        gap = float(np.abs(owner_epochs[idx] - query_epoch))
        if gap <= atol:
            return partial_samples[idx]

        # Clamp the query epoch into the sampled range so we never extrapolate.
        clamped_epoch = min(max(query_epoch, owner_epochs[0]), owner_epochs[-1])

        spline = CubicSpline(owner_epochs, partial_samples, axis=0)

        return spline(clamped_epoch)

    @staticmethod
    def interpolate_at_epoch(trajectory, query_epoch, atol=1e-6):
        """
        Interpolate the Cartesian state at a given epoch.

        Parameters
        ----------
        trajectory : :class:`~scarabaeus.Trajectory`
            Propagated trajectory carrying ``segment_epochsTDB``,
            ``segment_positions`` and ``segment_velocities``. Segments with
            no stored positions are skipped.
        query_epoch : float
            Epoch of interest, TDB seconds past J2000.
        atol : float, optional
            Absolute tolerance in seconds for treating the query epoch as an
            exact match to a sampled epoch. Defaults to ``1e-6``.
            Interpolation is the accurate path, so this should stay small.
            See the class docstring.

        Returns
        -------
        tuple of float
            ``(x, y, z, vx, vy, vz)``.

        Raises
        ------
        KeyError
            If no segment covers the query epoch. See
            :meth:`~scarabaeus.guidance.StateOptObject.StateOptObject.find_covering_segment`.
        ValueError
            If more than one segment covers the query epoch and the tie
            cannot be resolved by the shared-endpoint convention. See
            :meth:`~scarabaeus.guidance.StateOptObject.StateOptObject.find_covering_segment`.

        Notes
        -----
        Which segment owns the query epoch is resolved by
        :meth:`~scarabaeus.guidance.StateOptObject.StateOptObject.find_covering_segment`,
        the same resolver
        :meth:`~scarabaeus.guidance.JacobianBuilder.JacobianBuilder._compute_state_control_derivatives`
        calls, so the constraint value built here and its derivative always
        come from the same segment.

        Within the chosen segment, a query epoch that matches a sample to
        within ``atol`` returns that sample directly. Otherwise the state
        is evaluated from a cubic Hermite spline fitted through the
        segment's positions and velocities.
        """
        segment_name = StateOptObject.find_covering_segment(trajectory, query_epoch)

        segment_epochs = trajectory.segment_epochsTDB[segment_name]
        positions = trajectory.segment_positions[segment_name].quantity.values
        velocities = trajectory.segment_velocities[segment_name].quantity.values

        # Exact-match fast path.
        for sample_idx, sample_epoch in enumerate(segment_epochs):
            if np.abs(query_epoch - sample_epoch) <= atol:
                x, y, z = positions[sample_idx]
                vx, vy, vz = velocities[sample_idx]
                return x, y, z, vx, vy, vz

        # Clamp the query epoch into the sampled range so we never extrapolate.
        clamped_epoch = min(max(query_epoch, segment_epochs[0]), segment_epochs[-1])

        # Hermite spline through positions and velocities; its derivative is the velocity.
        spline = CubicHermiteSpline(segment_epochs, positions, velocities, axis=0)
        interp_pos = spline(clamped_epoch)
        interp_vel = spline(clamped_epoch, 1)

        x, y, z = interp_pos
        vx, vy, vz = interp_vel

        return x, y, z, vx, vy, vz

    def update_state_from_trajectory(self, trajectory):
        """
        Populate the six state components by interpolating the trajectory at
        this object's epoch, using this object's ``tol`` as the exact match
        tolerance.

        Called from ``__init__`` when no explicit state is given, and from
        external callers that want to refresh the state against a
        newly-propagated trajectory.

        Parameters
        ----------
        trajectory : :class:`~scarabaeus.Trajectory`
            Propagated trajectory to interpolate.
        """
        x, y, z, vx, vy, vz = self.interpolate_at_epoch(trajectory, self._epoch, atol=self._tol)

        self._x = x
        self._y = y
        self._z = z
        self._vx = vx
        self._vy = vy
        self._vz = vz
