# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np


# --------------------#
#  Class Definition  #
# --------------------#
class OpNavManager:
    """Pinhole camera projection shared by the optical measurement models.

    A stateless collection of the calibration matrix, the pinhole projection
    and its Jacobian, so the projection and its derivative have exactly one
    implementation and stay in step. It also holds the exact stellar
    aberration, the gravitational light deflection by a body and the
    line-of-sight occultation test, each with the Jacobians the partials
    need, and the measurement-mode checks shared by the optical models.

    All methods are class or static methods; the class is never instantiated.

    See Also
    --------
    scarabaeus.OpticalMeasurement : Shared base of the optical models.
    scarabaeus.CentroidingIdeal : Centroid model built on this projection.
    scarabaeus.AngularIdeal : Line-of-sight angle model.
    """

    # -----------------------------#
    # region  Camera projection    #
    # -----------------------------#
    @staticmethod
    def calibration_matrix(camera) -> np.ndarray:
        """
        Return the pinhole calibration matrix K of a camera.

        ``Camera.calibration_matrix`` is stored as the ``(2, 3)`` projection block
        ``[[fx, 0, cx], [0, fy, cy]]``; the homogeneous row is appended here.

        Parameters
        ----------
        camera : Camera
            The camera whose intrinsics are wanted.

        Returns
        -------
        numpy.ndarray
            ``(3, 3)`` calibration matrix.
        """
        K2 = np.asarray(camera.calibration_matrix, dtype=float)
        return np.vstack((K2, np.array([0.0, 0.0, 1.0])))

    @classmethod
    def project(cls, camera, points_camera: np.ndarray) -> np.ndarray:
        """
        Pinhole-project ``(N, 3)`` camera-frame vectors to ``(N, 2)`` pixels.

        Parameters
        ----------
        camera : Camera
            The camera supplying the calibration matrix.
        points_camera : numpy.ndarray
            ``(N, 3)`` vectors from the camera to the points, in the camera
            frame.

        Returns
        -------
        numpy.ndarray
            ``(N, 2)`` pixel coordinates.
        """
        K = cls.calibration_matrix(camera)
        points_camera = np.asarray(points_camera, dtype=float).reshape(-1, 3)
        return (points_camera @ K[0:2].T) / points_camera[:, 2][:, None]

    @classmethod
    def project_jacobian(cls, camera, point_camera: np.ndarray) -> np.ndarray:
        """
        Return ``d(u, v) / d r_cam`` — the pinhole projection Jacobian.

        Differentiates :meth:`project` for a single point:
        :math:`u = f_x x/z + c_x` and :math:`v = f_y y/z + c_y`, so

        .. math::

            \\frac{\\partial(u, v)}{\\partial\\mathbf{r}_{\\text{cam}}} =
            \\begin{pmatrix}
              f_x/z & 0 & -f_x x/z^2 \\\\
              0 & f_y/z & -f_y y/z^2
            \\end{pmatrix}

        Parameters
        ----------
        camera : Camera
            The camera supplying the calibration matrix.
        point_camera : numpy.ndarray
            ``(3,)`` vector from the camera to the point, in the camera frame.

        Returns
        -------
        numpy.ndarray
            ``(2, 3)`` Jacobian, or zeros when the point lies in the focal
            plane (``z == 0``) and the projection is undefined.
        """
        K = cls.calibration_matrix(camera)
        x, y, z = np.asarray(point_camera, dtype=float).ravel()

        if z == 0:
            return np.zeros((2, 3))

        return np.array(
            [
                [K[0, 0] / z, 0.0, -K[0, 0] * x / z**2],
                [0.0, K[1, 1] / z, -K[1, 1] * y / z**2],
            ],
            dtype=float,
        )

    @classmethod
    def in_fov(cls, camera, point_camera: np.ndarray) -> bool:
        """
        Return whether a camera-frame vector projects onto the sensor.

        Applies the test of ``Camera.target_in_fov`` to a vector that is
        already in the camera frame: the point must lie in front of the
        camera (``z > 0``) and its projection must fall inside
        ``camera.max_sample_line``.

        Parameters
        ----------
        camera : Camera
            The camera supplying the calibration matrix and sensor bounds.
        point_camera : numpy.ndarray
            ``(3,)`` vector from the camera to the point, in the camera frame.

        Returns
        -------
        bool
            ``True`` when the point projects inside the sensor bounds.
        """
        point_camera = np.asarray(point_camera, dtype=float).ravel()
        if point_camera[2] <= 0:
            return False

        pix = cls.project(camera, point_camera)[0]
        max_sample_line = np.asarray(camera.max_sample_line.values, dtype=float)
        return bool(
            abs(pix[0]) < max_sample_line[0] and abs(pix[1]) < max_sample_line[1]
        )

    # endregion Camera projection #
    # -----------------------------#

    # -----------------------------#
    # region  Stellar aberration   #
    # -----------------------------#
    @staticmethod
    def aberrate(direction: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """
        Apply exact special-relativistic aberration to a unit direction.

        A source seen along the unit vector :math:`\\hat{\\mathbf{u}}` by an
        observer at rest in the barycentric frame is seen along

        .. math::

            \\hat{\\mathbf{u}}' =
            \\frac{g\\,\\hat{\\mathbf{u}}
                  + \\left(1 + \\frac{s}{1 + g}\\right)\\boldsymbol{\\beta}}
                 {1 + s},
            \\qquad
            g = \\sqrt{1 - \\boldsymbol{\\beta}\\cdot\\boldsymbol{\\beta}},
            \\quad
            s = \\hat{\\mathbf{u}}\\cdot\\boldsymbol{\\beta}

        by an observer moving with velocity :math:`c\\,\\boldsymbol{\\beta}`
        in that frame. The result is a unit vector whenever the input is.

        Parameters
        ----------
        direction : numpy.ndarray
            ``(3,)`` unit vector towards the source, in the barycentric frame.
        beta : numpy.ndarray
            ``(3,)`` observer barycentric velocity divided by the speed of
            light, in the same frame.

        Returns
        -------
        numpy.ndarray
            ``(3,)`` aberrated unit vector, in the same frame.

        References
        ----------
        .. [1] Kaplan, G. H., "The IAU Resolutions on Astronomical Reference
           Systems, Time Scales, and Earth Rotation Models", USNO Circular
           179, 2005.
        """
        u = np.asarray(direction, dtype=float).ravel()
        beta = np.asarray(beta, dtype=float).ravel()
        g = np.sqrt(1.0 - beta @ beta)
        s = u @ beta
        return (g * u + (1.0 + s / (1.0 + g)) * beta) / (1.0 + s)

    @staticmethod
    def aberration_jacobian(direction: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """
        Return ``d u' / d beta`` — the Jacobian of :meth:`aberrate`.

        Writing :meth:`aberrate` as :math:`\\hat{\\mathbf{u}}' = \\mathbf{N}/D`
        with :math:`\\mathbf{N} = g\\,\\hat{\\mathbf{u}} + k\\,\\boldsymbol{\\beta}`,
        :math:`k = 1 + s/(1 + g)` and :math:`D = 1 + s`,

        .. math::

            \\frac{\\partial g}{\\partial\\boldsymbol{\\beta}} =
                -\\frac{\\boldsymbol{\\beta}}{g}, \\qquad
            \\frac{\\partial k}{\\partial\\boldsymbol{\\beta}} =
                \\frac{\\hat{\\mathbf{u}}}{1 + g}
                + \\frac{s\\,\\boldsymbol{\\beta}}{g\\,(1 + g)^2}

        .. math::

            \\frac{\\partial\\hat{\\mathbf{u}}'}{\\partial\\boldsymbol{\\beta}} =
            \\frac{1}{D}\\left(
                \\hat{\\mathbf{u}}\\,\\frac{\\partial g}{\\partial\\boldsymbol{\\beta}}^{T}
                + \\boldsymbol{\\beta}\\,\\frac{\\partial k}{\\partial\\boldsymbol{\\beta}}^{T}
                + k\\,\\mathbf{I}
            \\right)
            - \\frac{\\mathbf{N}\\,\\hat{\\mathbf{u}}^{T}}{D^2}

        The source direction is held fixed.

        Parameters
        ----------
        direction : numpy.ndarray
            ``(3,)`` unit vector towards the source, in the barycentric frame.
        beta : numpy.ndarray
            ``(3,)`` observer barycentric velocity divided by the speed of
            light, in the same frame.

        Returns
        -------
        numpy.ndarray
            ``(3, 3)`` Jacobian of the aberrated direction with respect to
            ``beta``.
        """
        u = np.asarray(direction, dtype=float).ravel()
        beta = np.asarray(beta, dtype=float).ravel()
        g = np.sqrt(1.0 - beta @ beta)
        s = u @ beta
        k = 1.0 + s / (1.0 + g)
        D = 1.0 + s
        N = g * u + k * beta

        dg = -beta / g
        dk = u / (1.0 + g) + s * beta / (g * (1.0 + g) ** 2)
        dN = np.outer(u, dg) + np.outer(beta, dk) + k * np.eye(3)
        return dN / D - np.outer(N, u) / D**2

    @staticmethod
    def aberration_direction_jacobian(direction: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """
        Return ``d u' / d u`` — the Jacobian of :meth:`aberrate` with respect
        to the source direction.

        With :math:`\\mathbf{N}`, :math:`k` and :math:`D` as in
        :meth:`aberration_jacobian`,

        .. math::

            \\frac{\\partial\\hat{\\mathbf{u}}'}{\\partial\\hat{\\mathbf{u}}} =
            \\frac{1}{D}\\left(g\\,\\mathbf{I}
                + \\frac{\\boldsymbol{\\beta}\\boldsymbol{\\beta}^{T}}{1 + g}\\right)
            - \\frac{\\mathbf{N}\\,\\boldsymbol{\\beta}^{T}}{D^2}

        The observer velocity is held fixed.

        Parameters
        ----------
        direction : numpy.ndarray
            ``(3,)`` unit vector towards the source, in the barycentric frame.
        beta : numpy.ndarray
            ``(3,)`` observer barycentric velocity divided by the speed of
            light, in the same frame.

        Returns
        -------
        numpy.ndarray
            ``(3, 3)`` Jacobian of the aberrated direction with respect to
            ``direction``.
        """
        u = np.asarray(direction, dtype=float).ravel()
        beta = np.asarray(beta, dtype=float).ravel()
        g = np.sqrt(1.0 - beta @ beta)
        s = u @ beta
        k = 1.0 + s / (1.0 + g)
        D = 1.0 + s
        N = g * u + k * beta
        dN = g * np.eye(3) + np.outer(beta, beta) / (1.0 + g)
        return dN / D - np.outer(N, beta) / D**2

    # endregion Stellar aberration #
    # -----------------------------#

    # -----------------------------#
    # region  Light deflection     #
    # -----------------------------#
    @staticmethod
    def deflect(
        direction: np.ndarray,
        source: np.ndarray,
        observer: np.ndarray,
        distance: float,
        K: float,
    ) -> tuple:
        """
        Deflect a direction by the gravity of one body, with its Jacobians.

        The post-Newtonian bending of a light ray passing a body of
        gravitational parameter :math:`\\mu` is, to first order,

        .. math::

            \\mathbf{p}_1 = \\mathbf{p} + w\\,\\mathbf{v}, \\qquad
            \\mathbf{v} = \\hat{\\mathbf{e}}\\,(\\mathbf{p}\\cdot\\hat{\\mathbf{q}})
                - \\hat{\\mathbf{q}}\\,(\\mathbf{p}\\cdot\\hat{\\mathbf{e}}), \\qquad
            w = \\frac{K}{E\\,(1 + \\hat{\\mathbf{q}}\\cdot\\hat{\\mathbf{e}})}, \\qquad
            K = \\frac{(1 + \\gamma)\\,\\mu}{c^2}

        where :math:`\\mathbf{p}` is the direction from the observer to the
        source, :math:`\\hat{\\mathbf{q}}` the unit vector from the body to the
        source, :math:`\\hat{\\mathbf{e}}` the unit vector from the body to the
        observer, :math:`E` the body-observer distance and :math:`\\gamma` the
        PPN parameter (``eraLd`` of ERFA [1]_, with no limiter near the
        body). For a source at infinity, pass the direction itself as
        ``source``. The Jacobians are

        .. math::

            \\frac{\\partial\\mathbf{p}_1}{\\partial\\mathbf{p}} =
                \\mathbf{I} + w\\,(\\hat{\\mathbf{e}}\\hat{\\mathbf{q}}^T
                - \\hat{\\mathbf{q}}\\hat{\\mathbf{e}}^T), \\qquad
            \\frac{\\partial\\mathbf{p}_1}{\\partial\\hat{\\mathbf{q}}} =
                w\\,(\\hat{\\mathbf{e}}\\mathbf{p}^T
                - (\\mathbf{p}\\cdot\\hat{\\mathbf{e}})\\,\\mathbf{I})
                - \\frac{w\\,\\mathbf{v}\\hat{\\mathbf{e}}^T}
                       {1 + \\hat{\\mathbf{q}}\\cdot\\hat{\\mathbf{e}}}

        .. math::

            \\frac{\\partial\\mathbf{p}_1}{\\partial\\hat{\\mathbf{e}}} =
                w\\,((\\mathbf{p}\\cdot\\hat{\\mathbf{q}})\\,\\mathbf{I}
                - \\hat{\\mathbf{q}}\\mathbf{p}^T)
                - \\frac{w\\,\\mathbf{v}\\hat{\\mathbf{q}}^T}
                       {1 + \\hat{\\mathbf{q}}\\cdot\\hat{\\mathbf{e}}}, \\qquad
            \\frac{\\partial\\mathbf{p}_1}{\\partial E} = -\\frac{w\\,\\mathbf{v}}{E},
            \\qquad
            \\frac{\\partial\\mathbf{p}_1}{\\partial K} = \\frac{w\\,\\mathbf{v}}{K}

        with :math:`\\hat{\\mathbf{q}}` and :math:`\\hat{\\mathbf{e}}` taken as
        free vectors; the caller chains them through their normalisation.

        Parameters
        ----------
        direction : numpy.ndarray
            ``(3,)`` direction :math:`\\mathbf{p}` from the observer to the
            source; a unit vector up to earlier deflections.
        source : numpy.ndarray
            ``(3,)`` unit vector :math:`\\hat{\\mathbf{q}}` from the body to
            the source.
        observer : numpy.ndarray
            ``(3,)`` unit vector :math:`\\hat{\\mathbf{e}}` from the body to
            the observer.
        distance : float
            Body-observer distance :math:`E`, in the length unit of ``K``.
        K : float
            :math:`(1 + \\gamma)\\,\\mu / c^2`, a length.

        Returns
        -------
        deflected : numpy.ndarray
            ``(3,)`` deflected direction :math:`\\mathbf{p}_1`.
        jacobians : dict
            ``"p"``, ``"q"``, ``"e"``: ``(3, 3)`` Jacobians with respect to
            ``direction``, ``source`` and ``observer``; ``"E"`` and ``"K"``:
            ``(3,)`` derivatives with respect to ``distance`` and ``K``.

        References
        ----------
        .. [1] IAU SOFA Board, "SOFA Tools for Earth Attitude", routine
           ``iauLd``, 2021.
        """
        p = np.asarray(direction, dtype=float).ravel()
        q = np.asarray(source, dtype=float).ravel()
        e = np.asarray(observer, dtype=float).ravel()
        qe = 1.0 + q @ e
        pq, pe = p @ q, p @ e
        v = e * pq - q * pe
        w = K / (distance * qe)
        jacobians = {
            "p": np.eye(3) + w * (np.outer(e, q) - np.outer(q, e)),
            "q": w * (np.outer(e, p) - pe * np.eye(3)) - w * np.outer(v, e) / qe,
            "e": w * (pq * np.eye(3) - np.outer(q, p)) - w * np.outer(v, q) / qe,
            "E": -w * v / distance,
            "K": v / (distance * qe),
        }
        return p + w * v, jacobians

    # endregion Light deflection #
    # -----------------------------#

    # -----------------------------#
    # region  Occultation          #
    # -----------------------------#
    @staticmethod
    def clears_sphere(
        origin: np.ndarray,
        offset: np.ndarray,
        centre: np.ndarray,
        radius: float,
        ray: bool = False,
    ) -> bool:
        """
        Whether a line of sight misses a sphere.

        The line of sight is the segment
        :math:`\\mathbf{o} + \\lambda\\,\\mathbf{d}`,
        :math:`0 \\le \\lambda \\le 1`, or with ``ray`` the half-line
        :math:`\\lambda \\ge 0`. It clears the sphere when its closest point
        to the centre lies outside it.

        Parameters
        ----------
        origin : numpy.ndarray
            ``(3,)`` start :math:`\\mathbf{o}` of the line of sight.
        offset : numpy.ndarray
            ``(3,)`` vector :math:`\\mathbf{d}` from the start to the end, or
            the direction of a ray.
        centre : numpy.ndarray
            ``(3,)`` centre of the sphere, in the frame of ``origin``.
        radius : float
            Radius of the sphere, in the length unit of ``origin``.
        ray : bool, optional
            ``True`` for a half-line, e.g. towards a star. Defaults to
            ``False``.

        Returns
        -------
        bool
            ``True`` when the line of sight misses the sphere.
        """
        o = np.asarray(origin, dtype=float).ravel()
        d = np.asarray(offset, dtype=float).ravel()
        to_centre = np.asarray(centre, dtype=float).ravel() - o
        reach = max(0.0, to_centre @ d / (d @ d))
        if not ray:
            reach = min(1.0, reach)
        return bool(np.linalg.norm(to_centre - reach * d) > radius)

    # endregion Occultation #
    # -----------------------------#

    # -----------------------------#
    # region  Measurement modes    #
    # -----------------------------#
    #: What an optical measurement row observes: the centre of a body or
    #: spacecraft, a surface landmark from a ``LandmarkCatalogue``, or a star
    #: or ephemeris body from a ``CelestialCatalogue``.
    MODES = ("body", "landmark", "celestial")

    @classmethod
    def validate_mode(
        cls, mode: str, landmark_catalogue=None, celestial_catalogue=None
    ) -> str:
        """
        Check a measurement mode and the catalogue it needs.

        Parameters
        ----------
        mode : str
            One of :attr:`MODES`.
        landmark_catalogue : LandmarkCatalogue, optional
            Required when ``mode == "landmark"``.
        celestial_catalogue : CelestialCatalogue, optional
            Required when ``mode == "celestial"``.

        Returns
        -------
        str
            The validated mode.

        Raises
        ------
        ValueError
            If the mode is unknown or its catalogue is missing.
        """
        if mode not in cls.MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {cls.MODES}.")
        if mode == "landmark" and landmark_catalogue is None:
            raise ValueError("mode='landmark' requires a landmark_catalogue.")
        if mode == "celestial" and celestial_catalogue is None:
            raise ValueError("mode='celestial' requires a celestial_catalogue.")
        return mode

    @staticmethod
    def resolve_object_ids(model_name: str, mode: str, object_ids, n_rows: int):
        """
        Return the per-row object ids a multi-object mode needs.

        In ``"landmark"`` and ``"celestial"`` modes every measurement row observes
        one catalogue entry, so the ids must line up one-to-one with the
        epochs being evaluated.

        Parameters
        ----------
        model_name : str
            Name of the measurement model, for the error message.
        mode : str
            One of :attr:`MODES`.
        object_ids : sequence of str or None
            One catalogue id per measurement row.
        n_rows : int
            Number of epochs being evaluated.

        Returns
        -------
        list of str or None
            ``None`` in ``"body"`` mode, otherwise the ids as strings.

        Raises
        ------
        ValueError
            If a multi-object mode has no ids, or their count is not
            ``n_rows``.
        """
        if mode == "body":
            return None
        if object_ids is None:
            raise ValueError(
                f"{model_name}: mode={mode!r} needs one object id per measurement "
                "row. Build the epochs with expand_image_epochs, call "
                "set_object_ids, pass object_ids=, or read a file that has an "
                "'object_id' column."
            )
        object_ids = [str(i) for i in object_ids]
        if len(object_ids) != n_rows:
            raise ValueError(
                f"{model_name}: {len(object_ids)} object ids for {n_rows} epochs; "
                "the ids must line up one-to-one with the epochs."
            )
        return object_ids

    @staticmethod
    def check_object_ids(model_name: str, mode: str, object_ids, catalogue):
        """
        Check per-row object ids against the catalogue of a mode.

        Parameters
        ----------
        model_name : str
            Name of the measurement model, for the error message.
        mode : str
            One of :attr:`MODES`.
        object_ids : sequence of str or None
            One catalogue id per measurement row, or ``None`` for none.
        catalogue : LandmarkCatalogue or CelestialCatalogue or None
            Catalogue of ``mode``; unused in ``"body"`` mode.

        Returns
        -------
        list of str or None
            The ids as strings, or ``None`` when none were given.

        Raises
        ------
        ValueError
            If ids are given in ``"body"`` mode, or an id is not in the
            catalogue.
        """
        if object_ids is None:
            return None
        if mode == "body":
            raise ValueError(
                f"{model_name}: mode='body' observes the target itself and "
                "takes no object ids."
            )
        object_ids = [str(i) for i in object_ids]
        unknown = sorted({i for i in object_ids if i not in catalogue})
        if unknown:
            raise ValueError(
                f"{model_name}: object ids {unknown} are not in the {mode} catalogue."
            )
        return object_ids

    @staticmethod
    def read_object_ids(model_name: str, mode: str, trk_data: dict, meas_name: str):
        """
        Read the per-row object ids of a measurement file.

        Parameters
        ----------
        model_name : str
            Name of the measurement model, for the error message.
        mode : str
            One of :attr:`MODES`.
        trk_data : dict
            The loaded measurement file.
        meas_name : str
            Key of the measurement block.

        Returns
        -------
        list of str or None
            The ``object_id`` column, or ``None`` in ``"body"`` mode.

        Raises
        ------
        ValueError
            If a multi-object mode reads a file with no ``object_id`` column,
            or ``"body"`` mode reads a file that has one.
        """
        block = trk_data[meas_name]
        if mode == "body":
            if "object_id" in block:
                raise ValueError(
                    f"{model_name}: the file has an 'object_id' column, so each "
                    "row observes a landmark or a celestial object, but the model is in "
                    "mode='body'. Build the model in the mode that wrote it."
                )
            return None
        if "object_id" not in block:
            raise ValueError(
                f"{model_name}: mode={mode!r} needs an 'object_id' column in "
                f"'{meas_name}' naming the object of each row; the file has none."
            )
        return [str(i) for i in block["object_id"]]

    # endregion Measurement modes #
    # -----------------------------#
