# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import re

import numpy as np
import spiceypy as spice

from scarabaeus import (
    ArrayWUnits,
    Frame,
    SpiceManager,
    StateDefinition,
    Units,
    constants,
)
from scarabaeus.utils.Utils import Utils

km = Units.get_units("km")


# --------------------#
#  Class Definition  #
# --------------------#
class LandmarkCatalogue:
    """Body-fixed surface landmarks of one body, for optical navigation.

    Holds the a priori body-fixed position of every landmark on a body. A
    landmark is estimated (or considered) by putting it in the
    :class:`~scarabaeus.StateDefinition` as a static ``landmark_<id>``
    parameter owned by the body, valued at its body-fixed position (see the
    examples). The optical models (:class:`~scarabaeus.CentroidingIdeal` and
    :class:`~scarabaeus.AngularIdeal` in ``mode="landmark"``) read each
    landmark's current value from the state, so its estimate moves the
    computed measurement, and fall back to the catalogue value for a landmark
    that is not in the state.

    A scale factor :math:`s` common to every landmark of the body enters the
    state the same way, as the static, dimensionless ``landmark_scale``
    parameter owned by the body. It absorbs the scale uncertainty of the
    shape model the landmarks come from, and the catalogue ``scale`` is used
    when it is not in the state. The inertial position of landmark :math:`i`
    is

    .. math::

        \\mathbf{r}_i = \\mathbf{r}_{body} + R_{bf \\to in}(t)\\,s\\,\\boldsymbol{\\ell}_i

    where :math:`\\boldsymbol{\\ell}_i` is its body-fixed position and
    :math:`R_{bf \\to in}` the SPICE rotation from the body-fixed frame.

    The body's IAU orientation can be estimated too: ``pole_ra``,
    ``pole_dec``, ``pole_pm`` and ``pole_w0`` owned by the body replace their
    terms of its secular PCK model (see
    :meth:`BodyOrientation.iau_angles`), and the rotation becomes

    .. math::

        R_{bf \\to in}(t) = M(\\alpha, \\delta, W)\\,
        M(\\alpha_0, \\delta_0, W_0)^T\\,R_{spice}(t)

    with :math:`M` the IAU matrix (:meth:`BodyOrientation.iau_matrix`) of the
    estimated and of the secular angles. The correction is the identity
    whenever the estimate reproduces the secular model, so the SPICE frame
    may come from any kernel.

    Parameters
    ----------
    body : Body
        Body the landmarks sit on. It owns their state entries.
    body_frame : Frame or str
        Body-fixed SPICE frame the positions are expressed in, e.g.
        ``"IAU_EROS"``.
    landmarks : dict
        ``{id: position}``. Each id must be a word (letters, digits and
        underscores) other than ``scale``, since it becomes the suffix of
        ``landmark_<id>``. Each position is a 3-vector in km, or an
        :class:`~scarabaeus.ArrayWUnits` / :class:`~scarabaeus.ArrayWFrame`
        of length.
    scale : float, optional
        A priori common scale factor :math:`s`, used when ``landmark_scale``
        is not in the state. Defaults to ``1.0``.
    normals : dict, optional
        ``{id: normal}``: body-fixed outward surface normal of a landmark,
        a 3-vector of any length. The optical models use it to decide
        whether the landmark faces the camera and the Sun. A landmark without
        one takes its radial direction. Defaults to none.

    Raises
    ------
    ValueError
        If an id is not a word, is ``scale``, or a position or normal is not
        a non-zero 3-vector.
    UnknownLandmarkError
        If a normal is given for a landmark not in ``landmarks``.

    See Also
    --------
    scarabaeus.CelestialCatalogue : Catalogue of the celestial mode.
    scarabaeus.CentroidingIdeal : Pixel centroids of landmarks.
    scarabaeus.AngularIdeal : RA/Dec of landmarks.

    Examples
    --------
    .. code-block:: python

        catalogue = scb.LandmarkCatalogue(
            eros, "IAU_EROS", {"L001": [8.2, 1.1, 2.0], "L002": [-3.0, 4.5, 0.7]}
        )

        # Static parameters go after every dynamic one; estimated and
        # considered ones may interleave. L001 and the common scale are estimated;
        # L002 keeps its catalogue value.
        state_def.param(
            "landmark_L001",
            eros,
            scb.ArrayWFrame(catalogue.position("L001"), km, scb.Frame("IAU_EROS")),
            estimation="estimated",
            dynamics="static",
        )
        state_def.param(
            "landmark_scale",
            eros,
            scb.ArrayWFrame(scb.ArrayWUnits(np.array([1.0]), None), None),
            estimation="estimated",
            dynamics="static",
        )
    """

    #: State-vector name of the common scale factor.
    SCALE_COMPONENT = "landmark_scale"

    # ------------------#
    # region   Errors  #
    # ------------------#
    class UnknownLandmarkError(KeyError):
        """A landmark id is not in the catalogue."""

    # endregion Errors #
    # ------------------#

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        body,
        body_frame: Frame | str,
        landmarks: dict,
        scale: float = 1.0,
        normals: dict | None = None,
    ):
        self._body = body
        self._body_frame = getattr(body_frame, "name", body_frame)
        self._scale = float(scale)
        self._positions = {}
        for landmark_id, position in landmarks.items():
            landmark_id = str(landmark_id)
            if not re.fullmatch(r"\w+", landmark_id):
                raise ValueError(
                    f"Landmark id {landmark_id!r} is not a word; it becomes the "
                    "suffix of the state name landmark_<id>."
                )
            if self.component_name(landmark_id) == self.SCALE_COMPONENT:
                raise ValueError(
                    f"Landmark id {landmark_id!r} is reserved: "
                    f"{self.SCALE_COMPONENT} is the common scale factor."
                )
            values = np.asarray(ArrayWUnits.values_in(position, km), dtype=float).ravel()
            if values.shape != (3,):
                raise ValueError(
                    f"Landmark {landmark_id!r} position has {values.size} "
                    "elements; expected a body-fixed 3-vector."
                )
            self._positions[landmark_id] = values
        self._normals = {}
        for landmark_id, normal in (normals or {}).items():
            landmark_id = str(landmark_id)
            if landmark_id not in self._positions:
                raise LandmarkCatalogue.UnknownLandmarkError(
                    f"Normal given for landmark {landmark_id!r}, which is not in the catalogue."
                )
            values = np.asarray(normal, dtype=float).ravel()
            norm = np.linalg.norm(values)
            if values.shape != (3,) or norm == 0.0:
                raise ValueError(
                    f"Landmark {landmark_id!r} normal must be a non-zero body-fixed 3-vector."
                )
            self._normals[landmark_id] = values / norm

    # endregion Constructor #
    # --------------------#

    # ----------------------#
    # region    Properties #
    # ----------------------#
    @property
    def body(self):
        """Body the landmarks sit on."""
        return self._body

    @property
    def body_frame(self) -> str:
        """Body-fixed SPICE frame of the landmark positions."""
        return self._body_frame

    @property
    def ids(self) -> list:
        """Landmark ids, in catalogue order."""
        return list(self._positions)

    def __len__(self) -> int:
        return len(self._positions)

    def __contains__(self, landmark_id) -> bool:
        return str(landmark_id) in self._positions

    # endregion Properties #
    # ----------------------#

    # ----------------#
    # region Methods #
    # ----------------#
    @staticmethod
    def component_name(landmark_id) -> str:
        """
        State-vector name of a landmark.

        Parameters
        ----------
        landmark_id : str
            Landmark id.

        Returns
        -------
        str
            ``"landmark_<id>"``.
        """
        return f"landmark_{landmark_id}"

    def owns(self, owner) -> bool:
        """
        Whether a state entry's owner is this catalogue's body.

        Parameters
        ----------
        owner : Body or None
            Owner of a state entry.

        Returns
        -------
        bool
            ``True`` for the body itself, or a body with the same SPICE id.
        """
        if owner is None:
            return False
        if owner is self._body:
            return True
        sid = getattr(owner, "spice_id", None)
        return sid is not None and sid == getattr(self._body, "spice_id", None)

    def is_scale(self, component_name: str, owner) -> bool:
        """
        Whether a state component is this body's common landmark scale.

        Parameters
        ----------
        component_name : str
            Name of a state component.
        owner : Body or None
            Its owner.

        Returns
        -------
        bool
            ``True`` for a ``landmark_scale`` component owned by this body.
        """
        return component_name == self.SCALE_COMPONENT and self.owns(owner)

    def scale(self, state_entries=()) -> float:
        """
        Common scale factor of the landmarks.

        Parameters
        ----------
        state_entries : iterable of tuple, optional
            ``(name, dim, flag, type, owner, value)`` state entries. When one
            of them is this body's ``landmark_scale``, its value (the current
            estimate) is used instead of the a priori scale. Defaults to none.

        Returns
        -------
        float
            The scale factor :math:`s`.
        """
        for entry in state_entries:
            if len(entry) > 5 and self.is_scale(entry[0], entry[4]):
                # Dimensionless: ArrayWFrame -> ArrayWUnits -> numbers
                value = getattr(entry[5], "quantity", entry[5])
                return float(np.ravel(getattr(value, "values", value))[0])
        return self._scale

    def landmark_id(self, component_name: str, owner) -> str | None:
        """
        Landmark id of a state component, if it is one of this body's.

        Parameters
        ----------
        component_name : str
            Name of a state component.
        owner : Body or None
            Its owner.

        Returns
        -------
        str or None
            The id for a ``landmark_<id>`` component owned by this body,
            otherwise ``None``.
        """
        pattern = StateDefinition._generate_allowed_state_dictionary()["landmark"][2]
        match = pattern.match(component_name)
        if match is None or not self.owns(owner):
            return None
        return match.group(2)

    def position(self, landmark_id, state_entries=()) -> np.ndarray:
        """
        Body-fixed position of a landmark, in km, before the common scale.

        Parameters
        ----------
        landmark_id : str
            Landmark id.
        state_entries : iterable of tuple, optional
            ``(name, dim, flag, type, owner, value)`` state entries. When one
            of them is this landmark, its value (the current estimate) is
            used instead of the catalogue value. Defaults to none.

        Returns
        -------
        numpy.ndarray
            ``(3,)`` body-fixed position :math:`\\boldsymbol{\\ell}_i` in km;
            the point the models image is :meth:`scale` times it.

        Raises
        ------
        UnknownLandmarkError
            If the id is not in the catalogue.
        """
        landmark_id = str(landmark_id)
        if landmark_id not in self._positions:
            raise LandmarkCatalogue.UnknownLandmarkError(
                f"Landmark {landmark_id!r} is not in the catalogue of "
                f"{getattr(self._body, 'name', self._body)}."
            )
        name = self.component_name(landmark_id)
        for entry in state_entries:
            if entry[0] == name and len(entry) > 5 and self.owns(entry[4]):
                return np.asarray(ArrayWUnits.values_in(entry[5], km), dtype=float).ravel()
        return self._positions[landmark_id].copy()

    def rotation_to(self, frame: Frame | str, epoch) -> np.ndarray:
        """
        Rotation from the body-fixed frame to another frame.

        Parameters
        ----------
        frame : Frame or str
            Target frame.
        epoch : EpochArray or float
            Single epoch, TDB seconds past J2000.

        Returns
        -------
        numpy.ndarray
            ``(3, 3)`` matrix :math:`R` with :math:`v_{frame} = R\\,v_{bf}`.
        """
        et = float(np.ravel(getattr(epoch, "et", epoch))[0])
        return np.asarray(
            SpiceManager.get_xfrm(self._body_frame, getattr(frame, "name", frame), et),
            dtype=float,
        )

    def normal(self, landmark_id, state_entries=()) -> np.ndarray:
        """
        Body-fixed outward unit normal of a landmark.

        Parameters
        ----------
        landmark_id : str
            Landmark id.
        state_entries : iterable of tuple, optional
            State entries, as in :meth:`position`. They set the radial
            direction of a landmark without a catalogue normal.

        Returns
        -------
        numpy.ndarray
            ``(3,)`` unit normal: the catalogue one, or
            :math:`\\boldsymbol{\\ell}_i / |\\boldsymbol{\\ell}_i|`.

        Raises
        ------
        UnknownLandmarkError
            If the id is not in the catalogue.
        """
        position = self.position(landmark_id, state_entries)
        normal = self._normals.get(str(landmark_id))
        if normal is not None:
            return normal.copy()
        return position / np.linalg.norm(position)

    def pole_values(self, state_entries=()) -> tuple:
        """
        Estimated IAU orientation of the body, read from the state.

        Parameters
        ----------
        state_entries : iterable of tuple, optional
            ``(name, dim, flag, type, owner, value)`` state entries. The
            ``pole_ra``, ``pole_dec``, ``pole_pm`` and ``pole_w0`` entries
            owned by this body are read. A dimensionless value is taken in
            rad, or in deg/day for ``pole_pm``.

        Returns
        -------
        pole : dict
            Values replacing their secular term, in rad and deg/day: the
            keyword arguments of :meth:`BodyOrientation.iau_angles`. An entry
            without a value keeps its secular term and is left out.
        scales : dict
            For every pole entry in the state, one of its state units in rad
            (or deg/day): the factor turning a partial per rad (or per
            deg/day) into one per state unit.
        """
        from scarabaeus.timeAndFrame.BodyOrientation import BodyOrientation
        pole, scales = {}, {}
        for entry in state_entries:
            name = entry[0]
            if name not in BodyOrientation.IAU_POLE_PARAMETERS or not self.owns(entry[4]):
                continue
            value = entry[5] if len(entry) > 5 else None
            quantity = getattr(value, "quantity", value)
            scales[name] = 1.0
            if quantity is None:
                continue
            units = getattr(quantity, "units", None)
            if units is None or not np.any(units.dimensions.powers):
                pole[name] = float(np.ravel(getattr(quantity, "values", quantity))[0])
                continue
            unit = BodyOrientation.IAU_POLE_UNITS[name]
            pole[name] = float(np.ravel(quantity.convert_to(unit).values)[0])
            scales[name] = float(
                np.ravel(ArrayWUnits(np.ones(1), quantity.units).convert_to(unit).values)[0]
            )
        return pole, scales

    def orientation(self, epoch, state_entries=(), rate: bool = False) -> tuple:
        """
        Rotation from the body-fixed frame to J2000, under the estimated
        IAU orientation.

        Parameters
        ----------
        epoch : EpochArray or float
            Single epoch, TDB seconds past J2000.
        state_entries : iterable of tuple, optional
            State entries, read by :meth:`pole_values`. Without pole entries
            the rotation is the SPICE one, as :meth:`rotation_to` gives.
        rate : bool, optional
            Also return the time derivative of the rotation. Defaults to
            ``False``.

        Returns
        -------
        rotation : numpy.ndarray
            ``(3, 3)`` matrix :math:`R_{bf \\to in}`.
        rotation_rate : numpy.ndarray or None
            ``(3, 3)`` matrix :math:`\\dot{R}_{bf \\to in}`, or ``None``
            without ``rate``.
        """
        et = float(np.ravel(getattr(epoch, "et", epoch))[0])
        if rate:
            transform = np.asarray(spice.sxform(self._body_frame, "J2000", et), dtype=float)
            rotation, rotation_rate = transform[:3, :3], transform[3:, :3]
        else:
            rotation, rotation_rate = self.rotation_to("J2000", et), None
        pole, scales = self.pole_values(state_entries)
        if not scales:
            return rotation, rotation_rate
        mapping, mapping_rate, _ = self._pole_mapping(et, pole)
        if rate:
            rotation_rate = mapping_rate @ rotation + mapping @ rotation_rate
        return mapping @ rotation, rotation_rate

    def pole_partials(self, epoch, state_entries=()) -> dict:
        """
        Derivatives of :meth:`orientation` with respect to the estimated
        IAU orientation.

        An angle :math:`a_k` of :math:`(\\alpha, \\delta, W)` turns the body
        about the J2000 axis :math:`\\mathbf{e}_k` of :meth:`_iau_axes`, so

        .. math::

            \\frac{\\partial R_{bf \\to in}}{\\partial a_k} =
            [\\mathbf{e}_k \\times]\\,R_{bf \\to in}

        and ``pole_pm`` moves :math:`W` by the days elapsed since J2000.

        Parameters
        ----------
        epoch : EpochArray or float
            Single epoch, TDB seconds past J2000.
        state_entries : iterable of tuple, optional
            State entries, read by :meth:`pole_values`.

        Returns
        -------
        dict
            ``{name: (3, 3) derivative}`` per state unit, for every pole
            entry owned by the body; empty when there is none.
        """
        et = float(np.ravel(getattr(epoch, "et", epoch))[0])
        pole, scales = self.pole_values(state_entries)
        if not scales:
            return {}
        mapping, _, angles = self._pole_mapping(et, pole)
        rotation = mapping @ self.rotation_to("J2000", et)
        axes = self._iau_axes(angles)
        days = et / constants.day_to_sec
        # (axis, angle per parameter) for each pole parameter.
        columns = {
            "pole_ra": (0, 1.0),
            "pole_dec": (1, 1.0),
            "pole_pm": (2, np.deg2rad(days)),
            "pole_w0": (2, 1.0),
        }
        partials = {}
        for name, scale in scales.items():
            axis, gain = columns[name]
            partials[name] = gain * scale * Utils.skew(axes[:, axis]) @ rotation
        return partials

    def _pole_mapping(self, et: float, pole: dict) -> tuple:
        """
        Rotation carrying the secular IAU orientation onto the estimated one.

        Parameters
        ----------
        et : float
            TDB seconds past J2000.
        pole : dict
            Estimated angles, as :meth:`pole_values` returns them.

        Returns
        -------
        mapping, mapping_rate : numpy.ndarray
            ``(3, 3)`` :math:`M(\\alpha, \\delta, W)\\,M(\\alpha_0, \\delta_0, W_0)^T`
            and its time derivative.
        angles : numpy.ndarray
            ``(3,)`` estimated :math:`(\\alpha, \\delta, W)`, rad.
        """
        from scarabaeus.timeAndFrame.BodyOrientation import BodyOrientation
        centre = getattr(self._body, "spice_id", self._body)
        coefficients = BodyOrientation.iau_pole_coefficients(centre)
        angles, rates = BodyOrientation.iau_angles(et, None, coefficients, **pole)
        secular, secular_rates = BodyOrientation.iau_angles(et, None, coefficients)
        mapping = BodyOrientation.iau_matrix(angles) @ BodyOrientation.iau_matrix(secular).T
        mapping_rate = Utils.skew(self._iau_axes(angles) @ rates) @ mapping - mapping @ Utils.skew(
            self._iau_axes(secular) @ secular_rates
        )
        return mapping, mapping_rate, np.asarray(angles, dtype=float)

    @staticmethod
    def _iau_axes(angles) -> np.ndarray:
        """
        J2000 axes the IAU angles turn the body about.

        Parameters
        ----------
        angles : array_like
            ``(3,)`` :math:`(\\alpha, \\delta, W)`, rad.

        Returns
        -------
        numpy.ndarray
            ``(3, 3)``. Columns are :math:`\\hat{z}`, :math:`-\\hat{n}` and
            :math:`\\hat{p}`, with :math:`\\hat{n} = (-\\sin\\alpha, \\cos\\alpha, 0)`
            the node and :math:`\\hat{p}` the pole, so that
            :math:`\\partial M / \\partial a_k = [\\mathbf{e}_k \\times] M` for
            the IAU matrix :math:`M`, and the body's angular velocity is this
            matrix times the angle rates.
        """
        alpha, delta = float(angles[0]), float(angles[1])
        return np.array(
            [
                [0.0, np.sin(alpha), np.cos(delta) * np.cos(alpha)],
                [0.0, -np.cos(alpha), np.cos(delta) * np.sin(alpha)],
                [1.0, 0.0, np.sin(delta)],
            ]
        )

    # endregion Methods #
    # ----------------#
