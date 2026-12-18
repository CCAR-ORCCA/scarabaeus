# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import scarabaeus.utils.NumpyWrapper as np


class DynamicModel:
    """ Abstract base class for all force models in the dynamic simulation.

    Every concrete force model inherits from this class and implements
    :meth:`compute_acceleration`, which returns the non-gravitational or
    gravitational acceleration contribution for a given spacecraft state and
    epoch.  The equation of motion integrated by the propagator is:

    .. math::

        \\ddot{\\mathbf{r}} =
            \\sum_i \\mathbf{a}_i(\\mathbf{r},\\,\\dot{\\mathbf{r}},\\,\\mathbf{p},\\,t)

    where each :math:`\\mathbf{a}_i` is the acceleration contribution from
    force model :math:`i`, :math:`\\mathbf{p}` is the vector of solve-for
    or consider parameters, and :math:`t` is the current epoch.

    Sub-classes also expose ``_compute_partial_by_*`` methods that return
    :math:`\\partial \\mathbf{a}_i / \\partial \\mathbf{p}`, the Jacobian of
    the acceleration with respect to each solve-for parameter.  These partials
    drive the variational equations

    .. math::

        \\dot{\\mathbf{S}} = F\\,\\mathbf{S} +
            \\frac{\\partial \\mathbf{f}}{\\partial \\mathbf{p}}

    whose solution :math:`\\mathbf{S}` maps parameter uncertainty into state
    uncertainty and is required by the orbit-determination filter.

    Parameters
    ----------
    None

    See Also
    --------
    scarabaeus.CannonballSRP : Solar radiation pressure (cannonball model).
    scarabaeus.FiniteBurn : Continuous finite-duration thrust model.
    scarabaeus.ImpulsiveBurn : Instantaneous delta-v model.
    scarabaeus.nPlateSRP : Multi-plate solar radiation pressure model.
    scarabaeus.PointMassGravity : Single-body Newtonian gravity.
    scarabaeus.SphericalHarmonicsGravity : Gravity field expansion model.
    scarabaeus.ThreeBodyGravity : Third-body perturbation model.

    Notes
    -----
    Concrete sub-classes must implement :meth:`compute_acceleration` and
    optionally :meth:`_compute_partial_by_position` and the relevant
    ``_compute_partial_by_*`` methods for any solve-for parameters they
    support.
    """
    #--------------------#
    # region Constructor #
    #--------------------#
    def __init__(self):
        pass

    @staticmethod
    def _scalar_from_state(value):
        """
        Read a scalar parameter out of the propagated state.

        ``float()`` is the right normalisation for a stored ``ArrayWUnits`` or
        a one-element array, but it **raises** on an autograd ``ArrayBox`` — and
        a partial being verified by automatic differentiation is exactly when
        the value is one. Forcing the cast there both breaks the trace and
        fails outright, so a traced value is handed back untouched and the
        derivative survives.

        ``autograd_types`` is an empty tuple whenever the NumPy backend is not
        tracing, so the check costs nothing on the ordinary path.

        Parameters
        ----------
        value : ArrayWUnits or array_like or float or ArrayBox
            The entry read from ``current_state``.

        Returns
        -------
        float or ArrayBox
            The scalar value, or the traced box when autograd is tracing.
        """
        inner = value.values if hasattr(value, "values") else value
        if isinstance(inner, np.autograd_types):
            return inner
        return float(inner)
    @staticmethod
    def _position_residual(current_state, spice_id):
        """
        Read the rounding residual of a propagated body's position, if any.

        A body the :class:`~scarabaeus.Propagator` integrates relative to
        another (its ``integration_centers``) is handed to the force models at
        a position that is the double nearest the exact sum
        ``center + relative``. What rounding dropped is stored under
        ``("position_residual", spice_id)``, so ``position + residual`` is the
        exact position, carried as two doubles.

        Parameters
        ----------
        current_state : dict or None
            The propagated state, keyed by ``(name, spice_id)``.
        spice_id : int or None
            SPICE ID of the body.

        Returns
        -------
        np.ndarray or None
            ``(3,)`` residual in km, or None when the body carries none.
        """
        if current_state is None:
            return None
        value = current_state.get(("position_residual", spice_id))
        if value is None:
            return None
        return value.values if hasattr(value, "values") else value

    @classmethod
    def _relative_position(cls, position, body, other_position, other_spice_id,
                           current_state):
        """
        Position of a body relative to another, to the precision it was
        integrated at.

        Forming ``position - other_position`` from the two doubles alone keeps
        the rounding of the larger of them: an orbiter a thousand km from a
        body a few AU from the propagation origin gets its relative position
        to a few cm, a relative error near 1e-10, far above the integrator
        tolerances. Adding back the residuals recorded by
        :meth:`_position_residual` restores the lost digits. Without
        integration centers there are no residuals and this is the plain
        difference.

        Parameters
        ----------
        position : np.ndarray
            ``(3,)`` position of the body, in km, w.r.t. the propagation origin.
        body : Body or None
            The body at ``position``; its residual is looked up by spice_id.
        other_position : np.ndarray
            ``(3,)`` position of the other body, in km, same origin and frame.
        other_spice_id : int or None
            SPICE ID of the other body.
        current_state : dict or None
            The propagated state, keyed by ``(name, spice_id)``.

        Returns
        -------
        np.ndarray
            ``(3,)`` ``position - other_position``, in km.
        """
        relative = position - other_position
        residual = cls._position_residual(current_state, getattr(body, "spice_id", None))
        if residual is not None:
            relative = relative + residual
        other_residual = cls._position_residual(current_state, other_spice_id)
        if other_residual is not None:
            relative = relative - other_residual
        return relative
