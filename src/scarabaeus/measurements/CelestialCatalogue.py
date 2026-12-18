# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np

from scarabaeus import ArrayWUnits, Body, Frame, SpiceManager, Units, constants

km, sec, rad, AU = Units.get_units(["km", "sec", "rad", "AU"])


# --------------------#
#  Class Definition  #
# --------------------#
class CelestialCatalogue:
    """Celestial objects an optical navigation camera images: stars, planets,
    moons, asteroids and other ephemeris bodies.

    The optical models (:class:`~scarabaeus.CentroidingIdeal` and
    :class:`~scarabaeus.AngularIdeal` in ``mode="celestial"``) image one
    catalogue entry per measurement row. An entry is one of two kinds:

    - **Star**: a direction from its right ascension and declination in the
      catalogue frame,

      .. math::

          \\hat{\\mathbf{u}}_0 = \\left[\\cos\\delta\\cos\\alpha,\\;
          \\cos\\delta\\sin\\alpha,\\; \\sin\\delta\\right]^T

      moved, when the star has ``astrometry``, by its proper motion, radial
      velocity and parallax to the direction from the observer (see
      :meth:`astrometric_direction`). The models then bend it by the
      gravitational deflection of the bodies they are given and apply the
      observer's stellar aberration (see :meth:`OpNavManager.aberrate`).

    - **Body**: a planet, moon, asteroid or spacecraft whose position comes
      from its SPICE ephemeris. The models image its centre as in
      ``mode="body"``, light-time corrected and deflected when they are set
      to. Its ``position`` and ``velocity`` state entries are co-estimated:
      the forward model reads the body from SPICE, so the current iterate
      must be written there (e.g. with :meth:`Trajectory.write_to_spk`), and
      the partials go to those entries' columns, mapped from the emission
      epoch to the state epoch with the trajectory's STM.

    Several bodies in one catalogue let a single model image, for example,
    Jupiter and its moons against the star field, one row per object.

    Parameters
    ----------
    stars : dict, optional
        ``{id: (ra, dec)}``, in rad as floats or
        :class:`~scarabaeus.ArrayWUnits` of angle.
    bodies : dict, optional
        ``{id: body}``, where ``body`` is a :class:`~scarabaeus.Body`, a SPICE
        name or a SPICE id.
    frame : Frame or str, optional
        Frame of the star coordinates. Defaults to ``"J2000"``.
    astrometry : dict, optional
        ``{star_id: {key: value}}``, the space motion of a star, with keys

        - ``"pm_ra"``: proper motion in right ascension times
          :math:`\\cos\\delta`, :math:`\\mu_{\\alpha*}`, as catalogues give it;
        - ``"pm_dec"``: proper motion in declination, :math:`\\mu_\\delta`;
        - ``"parallax"``: annual parallax :math:`\\varpi`;
        - ``"radial_velocity"``: radial velocity, positive receding;
        - ``"epoch"``: catalogue epoch, TDB seconds past J2000 or an
          :class:`~scarabaeus.EpochArray`.

        Floats are in rad/s, rad and km/s; an
        :class:`~scarabaeus.ArrayWUnits` is converted. A missing key is
        zero. Defaults to none: every star at its catalogue direction.

    Raises
    ------
    ValueError
        If the catalogue is empty, an id appears twice, a star does not have
        exactly two coordinates, ``astrometry`` names a body or an unknown
        key, or a star with proper motion or radial velocity has no epoch.
    UnknownObjectError
        If ``astrometry`` names an id that is not in the catalogue.

    Notes
    -----
    A star without ``astrometry`` is at infinite distance and fixed: give its
    direction at the measurement epoch, as seen from the solar-system
    barycentre. Body centres take the light time, deflection and occultation
    settings of the model that images them, like ``mode="body"``, and no
    aberration.

    See Also
    --------
    scarabaeus.LandmarkCatalogue : Catalogue of the landmark mode.
    scarabaeus.OpNavManager.aberrate : Stellar aberration of a direction.

    Examples
    --------
    .. code-block:: python

        sky = scb.CelestialCatalogue(
            stars={"HIP32349": (1.7677, -0.2917)},
            bodies={"Mars": "MARS BARYCENTER", "Ceres": 2000001, "Psyche": psyche},
        )
        sky.direction("HIP32349")  # catalogue unit vector of a star
        sky.body("Ceres")  # Body of an ephemeris entry
    """

    # ------------------#
    # region   Errors  #
    # ------------------#
    class UnknownObjectError(KeyError):
        """An object id is not in the catalogue."""

    # endregion Errors #
    # ------------------#

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        stars: dict | None = None,
        bodies: dict | None = None,
        frame: Frame | str = "J2000",
        astrometry: dict | None = None,
    ):
        self._frame = getattr(frame, "name", frame)
        self._directions = {}
        self._bodies = {}
        self._astrometry = {}
        astrometry = {str(star_id): motion for star_id, motion in (astrometry or {}).items()}
        for star_id, coordinates in (stars or {}).items():
            if isinstance(coordinates, ArrayWUnits):
                angles = np.asarray(ArrayWUnits.values_in(coordinates, rad), dtype=float).ravel()
            else:
                angles = np.array(
                    [float(ArrayWUnits.values_in(angle, rad)) for angle in coordinates]
                )
            if angles.shape != (2,):
                raise ValueError(
                    f"Star {star_id!r} has {angles.size} coordinates; expected (ra, dec)."
                )
            ra, dec = angles
            self._directions[str(star_id)] = np.array(
                [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
            )
            if str(star_id) in astrometry:
                self._astrometry[str(star_id)] = self._space_motion(
                    star_id, ra, dec, astrometry[str(star_id)]
                )
        for body_id, body in (bodies or {}).items():
            body_id = str(body_id)
            if body_id in self._directions or body_id in self._bodies:
                raise ValueError(
                    f"Object id {body_id!r} appears twice; ids must be unique "
                    "across stars and bodies."
                )
            if isinstance(body, str):
                body = Body(body)
            elif isinstance(body, (int, np.integer)):
                body = Body(str(body), spice_id=int(body))
            self._bodies[body_id] = body
        if not self._directions and not self._bodies:
            raise ValueError("A CelestialCatalogue needs at least one star or body.")
        for star_id in astrometry:
            if self._check_id(star_id) in self._bodies:
                raise ValueError(
                    f"Object {str(star_id)!r} is a body; astrometry applies to stars only."
                )

    # endregion Constructor #
    # --------------------#

    # ----------------------#
    # region    Properties #
    # ----------------------#
    @property
    def frame(self) -> str:
        """Frame of the star directions."""
        return self._frame

    @property
    def ids(self) -> list:
        """Object ids: stars, then bodies, each in catalogue order."""
        return self.star_ids + self.body_ids

    @property
    def star_ids(self) -> list:
        """Star ids, in catalogue order."""
        return list(self._directions)

    @property
    def body_ids(self) -> list:
        """Body ids, in catalogue order."""
        return list(self._bodies)

    def __len__(self) -> int:
        return len(self._directions) + len(self._bodies)

    def __contains__(self, object_id) -> bool:
        return str(object_id) in self._directions or str(object_id) in self._bodies

    # endregion Properties #
    # ----------------------#

    # ----------------#
    # region Methods #
    # ----------------#
    def _check_id(self, object_id) -> str:
        """Return the id as a string, or raise if it is not in the catalogue."""
        object_id = str(object_id)
        if object_id not in self:
            raise CelestialCatalogue.UnknownObjectError(
                f"Object {object_id!r} is not in the catalogue."
            )
        return object_id

    def is_star(self, object_id) -> bool:
        """
        Whether an entry is a star.

        Parameters
        ----------
        object_id : str
            Object id.

        Returns
        -------
        bool
            ``True`` for a star, ``False`` for a body.

        Raises
        ------
        UnknownObjectError
            If the id is not in the catalogue.
        """
        return self._check_id(object_id) in self._directions

    def body(self, object_id):
        """
        Body of an ephemeris entry.

        Parameters
        ----------
        object_id : str
            Id of a body entry.

        Returns
        -------
        Body
            The entry's body.

        Raises
        ------
        UnknownObjectError
            If the id is not in the catalogue.
        ValueError
            If the entry is a star.
        """
        object_id = self._check_id(object_id)
        if object_id in self._directions:
            raise ValueError(f"Object {object_id!r} is a star, not a body.")
        return self._bodies[object_id]

    def owns(self, object_id, owner) -> bool:
        """
        Whether a state entry's owner is the body of a catalogue entry.

        Parameters
        ----------
        object_id : str
            Object id.
        owner : Body or None
            Owner of a state entry.

        Returns
        -------
        bool
            ``True`` when the entry is a body and ``owner`` is that body, or
            a body with the same SPICE id (or, when either has none, the same
            name). Always ``False`` for a star.

        Raises
        ------
        UnknownObjectError
            If the id is not in the catalogue.
        """
        if owner is None or self.is_star(object_id):
            return False
        body = self._bodies[str(object_id)]
        if owner is body:
            return True
        sid, body_sid = getattr(owner, "spice_id", None), getattr(body, "spice_id", None)
        if sid is not None and body_sid is not None:
            return sid == body_sid
        name = getattr(owner, "name", None)
        return name is not None and name == getattr(body, "name", None)

    def direction(self, star_id, frame: Frame | str | None = None, epoch=None) -> np.ndarray:
        """
        Catalogue unit vector of a star.

        Parameters
        ----------
        star_id : str
            Star id.
        frame : Frame or str, optional
            Frame to express it in. Defaults to the catalogue frame.
        epoch : EpochArray or float, optional
            Epoch of the rotation, TDB seconds past J2000. Needed only when
            ``frame`` differs from the catalogue frame.

        Returns
        -------
        numpy.ndarray
            ``(3,)`` unit vector.

        Raises
        ------
        UnknownObjectError
            If the id is not in the catalogue.
        ValueError
            If the entry is a body, whose direction depends on the observer,
            or a rotation is needed and no epoch is given.
        """
        star_id = self._check_id(star_id)
        if star_id in self._bodies:
            raise ValueError(
                f"Object {star_id!r} is a body; its direction depends on the "
                "observer and comes from its ephemeris."
            )
        u_hat = self._directions[star_id].copy()
        frame_name = self._frame if frame is None else getattr(frame, "name", frame)
        if frame_name == self._frame:
            return u_hat
        if epoch is None:
            raise ValueError(
                f"Rotating star {star_id!r} from {self._frame} to {frame_name} needs an epoch."
            )
        et = float(np.ravel(getattr(epoch, "et", epoch))[0])
        return np.asarray(SpiceManager.get_xfrm(self._frame, frame_name, et), dtype=float) @ u_hat

    def astrometric_direction(self, star_id, epoch, observer) -> tuple:
        """
        J2000 direction of a star from an observer, and its Jacobian with
        respect to the observer's position.

        A star with ``astrometry`` moves from its catalogue direction
        :math:`\\hat{\\mathbf{u}}_0` as in ERFA's ``eraPmpx`` [1]_,

        .. math::

            \\mathbf{p} = \\hat{\\mathbf{u}}_0
                + \\Delta t\\,(\\boldsymbol{\\mu} + w\\,\\hat{\\mathbf{u}}_0)
                - \\frac{\\varpi}{A}\\,\\mathbf{r}_o, \\qquad
            \\Delta t = t - t_{cat}
                + \\frac{\\hat{\\mathbf{u}}_0\\cdot\\mathbf{r}_o}{c}, \\qquad
            w = \\frac{v_r\\,\\varpi}{A}

        with :math:`\\boldsymbol{\\mu} = \\mu_{\\alpha*}\\,(-\\sin\\alpha,
        \\cos\\alpha, 0) + \\mu_\\delta\\,(-\\sin\\delta\\cos\\alpha,
        -\\sin\\delta\\sin\\alpha, \\cos\\delta)`, :math:`\\mathbf{r}_o` the
        observer's barycentric position, :math:`A` the astronomical unit and
        :math:`v_r` the radial velocity, so the direction carries proper
        motion, perspective acceleration, the Roemer delay across the solar
        system and parallax. The direction is
        :math:`\\hat{\\mathbf{u}} = \\mathbf{p}/|\\mathbf{p}|`, with

        .. math::

            \\frac{\\partial\\hat{\\mathbf{u}}}{\\partial\\mathbf{r}_o} =
            \\frac{\\mathbf{I} - \\hat{\\mathbf{u}}\\hat{\\mathbf{u}}^T}{|\\mathbf{p}|}
            \\left(\\frac{(\\boldsymbol{\\mu} + w\\,\\hat{\\mathbf{u}}_0)\\,
            \\hat{\\mathbf{u}}_0^T}{c} - \\frac{\\varpi}{A}\\,\\mathbf{I}\\right)

        A star without ``astrometry`` returns its catalogue direction and a
        zero Jacobian.

        Parameters
        ----------
        star_id : str
            Star id.
        epoch : EpochArray or float
            Single epoch, TDB seconds past J2000.
        observer : numpy.ndarray
            ``(3,)`` barycentric J2000 position of the observer, km.

        Returns
        -------
        direction : numpy.ndarray
            ``(3,)`` J2000 unit vector :math:`\\hat{\\mathbf{u}}`.
        jacobian : numpy.ndarray
            ``(3, 3)`` derivative of ``direction`` with respect to
            ``observer``.

        Raises
        ------
        UnknownObjectError
            If the id is not in the catalogue.
        ValueError
            If the entry is a body.

        References
        ----------
        .. [1] IAU SOFA Board, "SOFA Tools for Earth Attitude", routine
           ``iauPmpx``, 2021.
        """
        u_hat = self.direction(star_id)
        motion = self._astrometry.get(str(star_id))
        to_j2000 = (
            np.eye(3)
            if self._frame == "J2000"
            else np.asarray(SpiceManager.get_xfrm(self._frame, "J2000", float(
                np.ravel(getattr(epoch, "et", epoch))[0])), dtype=float)
        )
        if motion is None:
            return to_j2000 @ u_hat, np.zeros((3, 3))
        et = float(np.ravel(getattr(epoch, "et", epoch))[0])
        c = float(np.ravel(ArrayWUnits.values_in(constants.c, km / sec))[0])
        au = float(np.ravel(ArrayWUnits.values_in(ArrayWUnits(1.0, AU), km))[0])
        r_o = to_j2000.T @ np.asarray(observer, dtype=float).ravel()
        velocity = motion["proper_motion"] + motion["expansion"] * u_hat
        dt = et - motion["epoch"] + u_hat @ r_o / c
        p = u_hat + dt * velocity - motion["parallax"] / au * r_o
        norm = np.linalg.norm(p)
        u = p / norm
        dp_dr = np.outer(velocity, u_hat) / c - motion["parallax"] / au * np.eye(3)
        jacobian = (np.eye(3) - np.outer(u, u)) / norm @ dp_dr
        return to_j2000 @ u, to_j2000 @ jacobian @ to_j2000.T

    def _space_motion(self, star_id, ra: float, dec: float, astrometry: dict) -> dict:
        """
        Canonical space motion of one star, from its ``astrometry`` entry.

        Parameters
        ----------
        star_id : str
            Star id, for the error messages.
        ra, dec : float
            Catalogue right ascension and declination, rad.
        astrometry : dict
            The star's ``astrometry`` entry.

        Returns
        -------
        dict
            ``"proper_motion"``: ``(3,)`` rate of the catalogue direction,
            rad/s; ``"expansion"``: :math:`w`, 1/s; ``"parallax"``: rad;
            ``"epoch"``: TDB seconds past J2000.

        Raises
        ------
        ValueError
            If a key is unknown, or proper motion or radial velocity comes
            without an epoch.
        """
        keys = {"pm_ra", "pm_dec", "parallax", "radial_velocity", "epoch"}
        unknown = sorted(set(astrometry) - keys)
        if unknown:
            raise ValueError(
                f"Star {star_id!r} astrometry has unknown keys {unknown}; expected {sorted(keys)}."
            )
        pm_ra, pm_dec, parallax, radial_velocity = (
            float(np.ravel(ArrayWUnits.values_in(astrometry.get(key, 0.0), unit))[0])
            for key, unit in (
                ("pm_ra", rad / sec),
                ("pm_dec", rad / sec),
                ("parallax", rad),
                ("radial_velocity", km / sec),
            )
        )
        epoch = astrometry.get("epoch")
        if epoch is None and (pm_ra or pm_dec or radial_velocity):
            raise ValueError(
                f"Star {star_id!r} has proper motion or radial velocity but no catalogue epoch."
            )
        au = float(np.ravel(ArrayWUnits.values_in(ArrayWUnits(1.0, AU), km))[0])
        return {
            "proper_motion": pm_ra * np.array([-np.sin(ra), np.cos(ra), 0.0])
            + pm_dec
            * np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)]),
            "expansion": radial_velocity * parallax / au,
            "parallax": parallax,
            "epoch": 0.0 if epoch is None else float(np.ravel(getattr(epoch, "et", epoch))[0]),
        }

    # endregion Methods #
    # ----------------#
