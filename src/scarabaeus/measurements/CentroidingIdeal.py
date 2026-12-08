# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import (
    MissionSequence,
    Units,
    Frame,
    ArrayWUnits,
    EpochArray,
    Body,
    Camera,
    SpiceManager,
)
from scarabaeus.measurements.OpticalMeasurement import OpticalMeasurement
from scarabaeus.measurements.OpNavManager import OpNavManager
from scarabaeus.utils.Utils import Utils

import scarabaeus.utils.NumpyWrapper as np

# Units & frames
km, sec, rad = Units.get_units(["km", "sec", "rad"])
J2000, ITRF93, ECLIPJ2000, IAUEARTH = Frame.generate_common_frames()


# --------------------#
#  Class Definition  #
# --------------------#
class CentroidingIdeal(OpticalMeasurement):
    """ Models the optical ideal centroiding measurement model.

    Simulates centroiding measurements via a line-of-sight unit vector
    towards the target using a pinhole camera model.

    The image-plane coordinates :math:`(u, v)` of a target at inertial
    position :math:`\\mathbf{r}` are

    .. math::

        \\begin{pmatrix}u\\\\v\\end{pmatrix}
        = \\frac{f}{(\\mathbf{R}\\,\\hat{\\boldsymbol{\\ell}})_z}
          \\begin{pmatrix}
            (\\mathbf{R}\\,\\hat{\\boldsymbol{\\ell}})_x \\\\
            (\\mathbf{R}\\,\\hat{\\boldsymbol{\\ell}})_y
          \\end{pmatrix}

    where :math:`f` is the focal length, :math:`\\mathbf{R}` is the camera
    rotation matrix, and :math:`\\hat{\\boldsymbol{\\ell}}` is the unit
    line-of-sight vector. A ``cam_attitude`` entry of the camera in the state
    turns the camera frame from its nominal attitude by the rotation vector
    :math:`\\boldsymbol{\\theta}`, so :math:`\\mathbf{R}` becomes
    :math:`\\exp(-[\\boldsymbol{\\theta}\\times])\\,\\mathbf{R}`.

    What a row images is set by ``mode``:

    * ``"body"`` -- the centre of the target passed to
      :meth:`computed_measurements` (or ``observed_target``): an asteroid, or
      another spacecraft.
    * ``"landmark"`` -- a surface landmark of ``landmark_catalogue``, at
      :math:`\\mathbf{r}_{body} + R_{bf \\to in}\\,s\\,\\boldsymbol{\\ell}_i`.
      The landmark positions and their common scale :math:`s` are read from
      the state when it holds them, as ``landmark_<id>`` and
      ``landmark_scale`` parameters owned by the body (see
      :class:`~scarabaeus.LandmarkCatalogue`), so they can be estimated;
      :math:`R_{bf \\to in}` follows the body's ``pole_ra``, ``pole_dec``,
      ``pole_pm`` and ``pole_w0`` entries when the state holds them.
    * ``"celestial"`` -- an entry of ``celestial_catalogue``: a star along its
      astrometric direction (:meth:`CelestialCatalogue.astrometric_direction`),
      deflected by ``deflecting_bodies`` and aberrated by the barycentric
      velocity of the camera's host (:meth:`OpNavManager.aberrate`), or a
      planet, moon or asteroid centre imaged as in ``"body"`` mode. A body
      entry whose position and velocity are in the state is estimated with
      them.

    A body centre or landmark is imaged where its light left it, aberrated by
    the observer's velocity, when ``light_time`` is set, and
    ``deflecting_bodies`` bend the line of sight and delay the light;
    ``occlusion`` and ``illumination`` drop the rows whose object is hidden
    or in shadow. See :class:`~scarabaeus.OpticalMeasurement`.

    In the two catalogue modes each row observes one catalogue entry, named
    by :attr:`object_ids`, so an image with several landmarks or celestial
    objects is several rows at the same epoch. :meth:`expand_image_epochs`
    builds them from image epochs, and the ids are written to and read from
    the ``object_id`` column of the measurement file.

    Parameters
    ----------
    name : str
        Name of the measurement model.
    camera : Camera
        Camera object from scarabaeus.
    sigma : ArrayWUnits, optional
        Measurement standard deviation for both xy directions in image plane.
        Defaults to ``None``.
    state_definition : list, optional
        StateVector definition list. Defaults to ``None``.
    sequence_definition : MissionSequence, optional
        Mission sequence whose per-leg state definitions replace
        *state_definition*. Defaults to ``None``.
    mode : {"body", "landmark", "celestial"}, optional
        What each row images. Defaults to ``"body"``.
    landmark_catalogue : LandmarkCatalogue, optional
        Landmarks imaged in ``"landmark"`` mode. Defaults to ``None``.
    celestial_catalogue : CelestialCatalogue, optional
        Stars and ephemeris bodies imaged in ``"celestial"`` mode. Defaults to
        ``None``.
    light_time : bool, optional
        Image body centres and landmarks at the light-time-corrected emission
        epoch, aberrated by the observer's velocity. Defaults to ``False``.
    light_time_settings : dict, optional
        ``"tolerance"`` [s] and ``"max_iterations"`` of the light-time
        iteration. Defaults to ``None``.
    deflecting_bodies : sequence of Body, optional
        Bodies whose gravity deflects the line of sight; each needs a
        ``grav_param``. Defaults to ``()``.
    occlusion : bool, optional
        Drop the rows whose object is hidden behind ``occulting_bodies`` or,
        for a landmark, faces away from the camera. Defaults to ``False``.
    illumination : bool, optional
        Drop the rows whose body centre or landmark is in shadow. Defaults to
        ``False``.
    occulting_bodies : sequence of Body, optional
        Bodies tested by ``occlusion`` and ``illumination``, as spheres of
        their ``mean_radius``. Defaults to ``()``.
    observed_target : Body, optional
        Body imaged in ``"body"`` mode, in place of the target passed to every
        call (:meth:`computed_measurements`, :meth:`compute_partials`,
        :meth:`write_observed_measurements`, the filter's
        :meth:`generate_measurement_dataset` and its predictions, which pass
        the estimated spacecraft). Defaults to ``None``, which images the
        target passed.

    Raises
    ------
    RuntimeError
        If the units extracted from the measurements are not consistent.
    ValueError
        If neither an EpochArray nor start/end Epochs are provided, the mode is
        unknown, or its catalogue is missing.
    Measurement.LightTimeSettingsError
        If ``light_time_settings`` has an unknown key or a value out of range.

    Notes
    -----
    The light time is Newtonian plus the Shapiro delay of the deflecting
    bodies, solved in the barycentric J2000 frame, and comes with the
    aberration by the observer's velocity; the deflection is the
    post-Newtonian one of point masses, each deflector taken where it is when
    the light passes it. Light time applies to body centres and landmarks; a
    star is placed by its astrometric direction, deflected and aberrated, at
    the observation epoch. The partials cover the observer's position and,
    through the aberration, velocity, the imaged body and the deflecting
    bodies in the state, the landmarks and their scale, the body pole,
    ``gamma_rel``, the centroid bias and the camera focal length, principal
    point and attitude. A position read at another epoch than the
    observation's -- the imaged body at the emission epoch, a deflector at
    the passage -- is mapped by the trajectory STMs, which then must be
    attached with :meth:`Measurement.set_trajectory`. :meth:`expand_image_epochs` keeps only the rows whose object
    projects inside the sensor and passes the visibility checks, and rows
    whose object lies behind the camera come out NaN and are flagged as
    uncomputable.

    See Also
    --------
    scarabaeus.OpticalMeasurement : Shared base of the optical models.
    scarabaeus.LandmarkCatalogue : Landmarks of the ``"landmark"`` mode.
    scarabaeus.CelestialCatalogue : Objects of the ``"celestial"`` mode.

    References
    ----------
    .. [1] "A Tutorial on Horizon-Based Optical Navigation and Attitude Determination with Space Imaging Systems", John A. Christian, IEEE-Access, Vol. 9, 19819-19853, 2021.

    """

    # ------------------#
    # region   Errors  #
    # ------------------#
    # Custom exceptions: named on the model and raised on the
    # line that detects the failure, so tracebacks point at the real cause
    # rather than a generic Exception/RuntimeError.
    class MissingImageIndexError(OpticalMeasurement.MissingImageIndexError):
        """A stacked per-image centroid bias has no epoch-to-image mapping.

        Raised by the forward model and the partials when the state carries
        a ``centroid_bias`` of dimension ``2 * n_images`` but
        :meth:`set_image_epochs` was never called, so there is no way to know
        which image slot an epoch belongs to.
        """

    # endregion Errors #
    # ------------------#

    # Pixel bias [bu, bv]; pixels carry no units.
    _BIAS_COMPONENT = "centroid_bias"
    _BIAS_PAIR = "(bu, bv)"
    _BIAS_LABEL = "centroid"
    _MEAS_UNITS = None

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        name: str,
        camera: Camera,
        sigma: ArrayWUnits = None,
        state_definition: list = None,
        sequence_definition: MissionSequence = None,
        mode: str = "body",
        landmark_catalogue=None,
        celestial_catalogue=None,
        light_time: bool = False,
        light_time_settings: dict | None = None,
        deflecting_bodies=(),
        occlusion: bool = False,
        illumination: bool = False,
        occulting_bodies=(),
        observed_target: Body = None,
    ):
        super().__init__(
            name,
            camera,
            sigma,
            state_definition,
            sequence_definition,
            mode,
            landmark_catalogue,
            celestial_catalogue,
            light_time=light_time,
            light_time_settings=light_time_settings,
            deflecting_bodies=deflecting_bodies,
            occlusion=occlusion,
            illumination=illumination,
            occulting_bodies=occulting_bodies,
            observed_target=observed_target,
        )

        # Initialize attributes
        self._name = name
        self._camera = camera
        self._measurement_type = "CentroidingIdeal"
        self._component_labels = ("sample", "line")

    # endregion Constructor #
    # --------------------#

    # ----------------------#
    # region    Properties #
    # ----------------------#
    @property
    def camera(self) -> Camera:
        """
        The camera object taking measurements.
        """
        return self._camera

    # endregion Properties #
    # ----------------------#

    # ----------------#
    # region   Hooks #
    # ----------------#
    def _centre_vector(self, body: Body, epoch: EpochArray, frame: Frame) -> np.ndarray:
        """
        Camera-to-centre vector of a body, in the camera frame; ``frame`` is
        unused.
        """
        C = self._attitude_matrix(self._attitude_offset()[0])
        return C @ np.asarray(np.ravel(self._get_rel_cam_pos(body, epoch).values), dtype=float)

    def _inertial_rotation(self, epoch: EpochArray, frame: Frame) -> np.ndarray:
        """
        Rotation :math:`R_{ci}` from J2000 to the camera frame.
        """
        C = self._attitude_matrix(self._attitude_offset()[0])
        return C @ np.asarray(self.camera.get_rotation_to_camera(epoch.times.values), dtype=float)

    def _state_rotation(self, epoch: EpochArray, frame: Frame) -> np.ndarray:
        """
        Rotation :math:`R_{ci} P` from the state's ``frame`` to the camera
        frame, :math:`P` the rotation from ``frame`` to J2000: the pixels are
        formed in J2000 whatever the state's frame, so a state position
        reaches them through :math:`P`.
        """
        rotation = self._inertial_rotation(epoch, frame)
        name = getattr(frame, "name", frame)
        if name == "J2000":
            return rotation
        # P: the state's frame to J2000, where the line of sight is formed
        to_j2000 = SpiceManager.get_xfrm(name, "J2000", float(np.ravel(epoch.times.values)[0]))
        return rotation @ np.asarray(to_j2000, dtype=float)

    def _direction_jacobian(self, p: np.ndarray) -> np.ndarray:
        """
        Pixel partials with respect to the camera-frame vector.
        """
        return self._compute_H_cam(ArrayWUnits(p, km))

    def _observe(self, p: np.ndarray, catalogue_row: bool):
        """
        Pixel coordinates of a camera-frame vector.

        A catalogue object behind the camera has no image point. A target on
        the image plane (``z == 0``) keeps the legacy ``(0, 0)``.
        """
        if catalogue_row:
            return tuple(OpNavManager.project(self.camera, p)[0]) if p[2] > 0 else None
        if p[2] == 0:
            return (0.0, 0.0)
        return tuple(OpNavManager.project(self.camera, p)[0])

    def _measurement_frame(self, frame: Frame):
        """
        Pixels are in the camera frame.
        """
        return self.camera.camera_frame_object

    def _to_camera_axes(self, p: np.ndarray, epoch: EpochArray) -> np.ndarray:
        """
        The observation axes are the camera frame already.
        """
        return p

    def _axes_state_jacobian(self, p: np.ndarray, epoch: EpochArray, frame: Frame):
        r"""
        Derivative of the camera-frame vector by the camera's spacecraft state
        through its pointing.

        :math:`C\,\partial(R_{ci}\mathbf{u})/\partial[\mathbf{r};\ \mathbf{v}]`
        at the J2000 line of sight :math:`\mathbf{u} = (C R_{ci})^T\mathbf{p}`,
        :math:`C` the estimated attitude offset
        (:meth:`Measurement._camera_pointing_jacobian
        <scarabaeus.Measurement._camera_pointing_jacobian>`): shape ``(3, 6)``,
        or None unless the camera has a mounting rotation on a
        ``"nadirPointingSun"`` spacecraft.
        """
        epoch_time = float(np.ravel(epoch.times.values)[0])
        # Back to the J2000 line of sight: p = C R_ci u, both orthonormal
        u = self._inertial_rotation(epoch, frame).T @ np.asarray(p, dtype=float)
        jacobian = self._camera_pointing_jacobian(self.camera, epoch_time, u, frame)
        # The estimated attitude offset turns the camera frame last
        return None if jacobian is None else self._attitude_matrix(self._attitude_offset()[0]) @ jacobian

    def _extra_partial(
        self,
        Hrow: np.ndarray,
        comp_name: str,
        comp_dim: int,
        comp_body,
        start: int,
        comp_def,
        epoch: EpochArray,
        frame: Frame,
        p: np.ndarray,
        H_pos_obs: np.ndarray,
        H_vel_obs: np.ndarray | None,
    ):
        """
        Columns of the camera intrinsics and attitude, for this camera's
        components.

        Notes
        -----
        The camera-frame vector is :math:`\\mathbf{p} =
        \\exp(-[\\boldsymbol{\\theta}\\times])\\,\\mathbf{p}_0`, so
        ``cam_attitude`` gets :math:`H\\,[\\mathbf{p}\\times]\\,
        J_l(-\\boldsymbol{\\theta})`, :math:`J_l` the left Jacobian of
        :meth:`_left_jacobian`, times one state unit in rad.
        """
        if getattr(comp_body, "spice_id", None) != getattr(self._camera, "spice_id", None):
            return
        x_c, y_c, z_c = p

        # Camera focal length [fx, fy] (K[0,0] and K[1,1])
        # u = fx*x_c/z_c + cx,  v = fy*y_c/z_c + cy
        if self._component_matches("cam_focal_length", comp_name):
            if z_c != 0:
                Hrow[0, start] = x_c / z_c  # du/dfx
                Hrow[1, start + 1] = y_c / z_c  # dv/dfy

        # Camera principal point offset [cx, cy] (K[0,2] and K[1,2])
        # u = fx*x_c/z_c + cx → du/dcx = 1, du/dcy = 0
        elif self._component_matches("cam_pp_offset", comp_name):
            Hrow[0, start] = 1.0
            Hrow[1, start + 1] = 1.0

        # Camera attitude θ: p = exp(-[θ×]) p0 → dp/dθ = [p×] J_l(-θ)
        elif self._component_matches("cam_attitude", comp_name):
            theta, scale = self._attitude_offset()
            dp_dtheta = Utils.skew(p) @ self._left_jacobian(-theta)
            Hrow[:, start : start + 3] = (self._direction_jacobian(p) @ dp_dtheta) * scale

    # endregion Hooks #
    # ----------------#

    # ----------------#
    # region Methods #
    # ----------------#
    def _attitude_offset(self) -> tuple:
        """
        Rotation vector of the camera frame from its nominal attitude, read
        from the state.

        Returns
        -------
        theta : numpy.ndarray
            ``(3,)`` rotation vector, rad; zeros when the state holds no
            ``cam_attitude`` entry of this camera or declares it without a
            value.
        scale : numpy.ndarray
            ``(3,)`` one state unit of each element in rad: the factor turning
            a partial per rad into one per state unit.
        """
        camera_sid = getattr(self._camera, "spice_id", None)
        for entry in self._state_entries():
            if not self._component_matches("cam_attitude", entry[0]):
                continue
            if getattr(entry[4], "spice_id", None) != camera_sid:
                continue
            value = entry[5] if len(entry) > 5 else None
            quantity = getattr(value, "quantity", value)
            if quantity is None:
                break
            if getattr(quantity, "units", None) is None:
                theta = np.asarray(np.ravel(getattr(quantity, "values", quantity)), dtype=float)
                return theta, np.ones(3)
            theta = np.ravel(ArrayWUnits.values_in(quantity, rad))
            scale = np.ravel(ArrayWUnits.values_in(ArrayWUnits(np.ones(3), quantity.units), rad))
            return theta, scale
        return np.zeros(3), np.ones(3)

    @staticmethod
    def _attitude_matrix(theta: np.ndarray) -> np.ndarray:
        """
        Rotation :math:`\\exp(-[\\boldsymbol{\\theta}\\times])` taking
        nominal camera-frame coordinates to those of the frame turned by
        :math:`\\boldsymbol{\\theta}`.

        Parameters
        ----------
        theta : numpy.ndarray
            ``(3,)`` rotation vector, rad.

        Returns
        -------
        numpy.ndarray
            ``(3, 3)`` rotation, by Rodrigues' formula
            :math:`I - \\sin\\phi\\,[\\mathbf{k}\\times] + (1 - \\cos\\phi)
            [\\mathbf{k}\\times]^2` with :math:`\\phi = |\\boldsymbol{\\theta}|`
            and :math:`\\mathbf{k} = \\boldsymbol{\\theta} / \\phi`; the
            identity at :math:`\\phi = 0`.
        """
        phi = float(np.linalg.norm(theta))
        if phi == 0.0:
            return np.eye(3)
        K = Utils.skew(theta / phi)
        return np.eye(3) - np.sin(phi) * K + (1.0 - np.cos(phi)) * (K @ K)

    @staticmethod
    def _left_jacobian(phi_vector: np.ndarray) -> np.ndarray:
        """
        Left Jacobian of SO(3), :math:`J_l(\\boldsymbol{\\phi})`, with
        :math:`\\exp([(\\boldsymbol{\\phi} + \\delta\\boldsymbol{\\phi})\\times])
        = \\exp([J_l\\,\\delta\\boldsymbol{\\phi}\\times])\\,
        \\exp([\\boldsymbol{\\phi}\\times])` to first order.

        Parameters
        ----------
        phi_vector : numpy.ndarray
            ``(3,)`` rotation vector, rad.

        Returns
        -------
        numpy.ndarray
            ``(3, 3)`` matrix :math:`I + (2\\sin^2(\\phi/2)/\\phi)
            [\\mathbf{k}\\times] + (1 - \\sin\\phi/\\phi)[\\mathbf{k}\\times]^2`;
            the identity at :math:`\\phi = 0`.
        """
        phi = float(np.linalg.norm(phi_vector))
        if phi == 0.0:
            return np.eye(3)
        K = Utils.skew(phi_vector / phi)
        return (
            np.eye(3)
            + (2.0 * np.sin(phi / 2.0) ** 2 / phi) * K
            + (1.0 - np.sin(phi) / phi) * (K @ K)
        )

    def _get_rel_cam_pos(self, target: Body, epoch: EpochArray) -> ArrayWUnits:
        """
        Return the target position relative to the camera, in the camera frame.

        Parameters
        ----------
        target : Body
            Body being imaged.
        epoch : EpochArray
            Single observation epoch.

        Returns
        -------
        ArrayWUnits
            Position of the target relative to the camera, shape (3,).

        Notes
        -----
        The J2000 position relative to the camera's host body
        (:meth:`Measurement._relative_state`) is rotated with
        :meth:`Camera.get_rotation_to_camera`, the observer and rotation of
        :meth:`_inertial_rotation` and :meth:`_state_rotation`, so the forward
        model and the partials share one geometry.
        """
        rel = np.asarray(
            np.ravel(self._relative_state(target, epoch, "J2000").values), dtype=float
        )[0:3]
        R_ci = np.asarray(self.camera.get_rotation_to_camera(epoch.times.values), dtype=float)
        return ArrayWUnits(R_ci @ rel, km)

    # -----------------------------#
    #   Analytic Partial Derivs    #
    # -----------------------------#
    def _compute_H_cam(self, rel_cam_pos: ArrayWUnits) -> np.ndarray:
        """
        Partials of the pixel coordinates with respect to the camera-frame
        position, :math:`\\partial (u, v) / \\partial \\mathbf{r}_{cam}`.

        A thin wrapper over :meth:`~scarabaeus.OpNavManager.project_jacobian`, so
        the projection and its derivative stay in step.

        Parameters
        ----------
        rel_cam_pos : ArrayWUnits
            Target position relative to the camera, in the camera frame, shape
            (3,).

        Returns
        -------
        np.ndarray
            Shape (2, 3).
        """
        return OpNavManager.project_jacobian(self.camera, rel_cam_pos.values)

    def _compute_H_pos_inertial(
        self,
        rel_cam_pos: ArrayWUnits,
        R_ci: np.ndarray,
    ) -> np.ndarray:
        """
        Partials of the pixel coordinates with respect to the inertial target
        position.

        By the chain rule,

        .. math::

            \\frac{\\partial (u, v)}{\\partial \\mathbf{r}_{inertial}} =
                \\frac{\\partial (u, v)}{\\partial \\mathbf{r}_{cam}}\\, R_{ci}

        where :math:`R_{ci}` rotates vectors from the inertial frame (J2000) to the
        camera frame.

        Parameters
        ----------
        rel_cam_pos : ArrayWUnits
            Target position relative to the camera, in the camera frame, shape
            (3,).
        R_ci : np.ndarray
            Rotation from the inertial frame to the camera frame, shape (3, 3).

        Returns
        -------
        np.ndarray
            Shape (2, 3).
        """
        return self._compute_H_cam(rel_cam_pos) @ R_ci

    def _compute_H_vel_target(self) -> np.ndarray:
        """
        Partials of the pixel coordinates with respect to the target velocity.

        Returns
        -------
        np.ndarray
            Zeros of shape (2, 3); geometric centroiding is instantaneous.
        """
        return np.zeros((2, 3), dtype=float)

    # endregion Methods #
    # ----------------#
