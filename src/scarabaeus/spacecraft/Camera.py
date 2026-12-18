# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import Units, ArrayWUnits, Frame, Instrument

import scarabaeus.utils.NumpyWrapper as np

# ------------------#
#  Generate Units  #
# ------------------#
km = Units.get_units("km")


# --------------------#
#  Class Definition  #
# --------------------#
class Camera(Instrument):
    """ Represents a camera instrument on a spacecraft.

    The pinhole (perspective) camera model maps a 3-D scene point
    :math:`\\mathbf{P} = (X, Y, Z)^T` (expressed in the camera frame) to
    image-plane pixel coordinates :math:`(u, v)`:

    .. math::

        \\begin{pmatrix}u \\\\ v\\end{pmatrix}
        = \\mathbf{K}\\,\\begin{pmatrix}X/Z \\\\ Y/Z\\end{pmatrix},
        \\qquad
        \\mathbf{K} = \\begin{pmatrix}f/\\delta_u & 0 & c_u \\\\
                                     0 & f/\\delta_v & c_v\\end{pmatrix}

    where :math:`f` is the focal length, :math:`(\\delta_u, \\delta_v)` are
    the instantaneous field-of-view (IFOV) dimensions per pixel, and
    :math:`(c_u, c_v)` is the principal-point offset.  This matrix is
    stored in :attr:`calibration_matrix`.

    The mounting offset :math:`\\mathbf{m}_b` is the position of the optical
    center relative to the spacecraft center of mass, in the spacecraft-fixed
    frame. A model observing with this camera
    (:class:`~scarabaeus.CentroidingIdeal`, or :class:`~scarabaeus.AngularIdeal`
    with the camera as observer) places the observer at

    .. math::

        \\mathbf{r}_{cam}(t) = \\mathbf{r}_{CoM}(t) + C(t)\\,\\mathbf{m}_b,

    with :math:`C` the rotation from the spacecraft-fixed frame to J2000 given
    by the attitude of the spacecraft the camera is attached to (see
    :meth:`~scarabaeus.Measurement._antenna_offset_state`). The camera
    pointing (:meth:`get_rotation_to_camera`) turns the line of sight; the
    mounting offset moves its origin. The offset is estimable as
    ``cam_mounting_offset_[tag]``; this value is its nominal when that state
    is not estimated. :meth:`target_in_fov` looks from the optical center
    too, placed with this nominal offset.

    The mounting rotation :math:`R_{cb}` is the camera's fixed orientation on
    the spacecraft, from the spacecraft-fixed frame to the camera frame. When
    it is set the camera turns with its spacecraft,

    .. math::

        R_{ci}(t) = R_{cb}\\,C^T(t),

    with :math:`C` the same attitude that turns the mounting offset, so the
    pointing follows the spacecraft's attitude law (C kernel, fixed, or
    ``"nadirPointingSun"``) rather than a SPICE camera frame. For
    ``"nadirPointingSun"`` the attitude follows the spacecraft position and
    velocity, and :class:`~scarabaeus.CentroidingIdeal` differentiates the
    pointing by them (:meth:`Measurement._camera_pointing_jacobian
    <scarabaeus.Measurement._camera_pointing_jacobian>`).

    Parameters
    ----------
    name : str
        Camera name.

    associated_body_spice_id : int | str
        SPICE ID of the associated body.

    camera_frame : str or Frame
        Reference frame of the camera. Either a SPICE frame name or a
        :class:`~scarabaeus.Frame`; it is normalised to the name and the object
        is available from :attr:`camera_frame_object`.

    measurement_type : str
        Type of measurement (e.g., image, lidar, etc.).

    fov_angular : ArrayWUnits
        Angular field of view of the camera.

    fov_pixels : tuple[int, int]
        Number of pixels along horizontal and vertical axes.

    focal_length : ArrayWUnits
        Focal length of the camera.

    pp_offset : ArrayWUnits, optional
        Principal point offset in the image plane. If ``pp_offset = None``, defaults to
        ``[0, 0] [unitless ... unitless]``.

    mounting_offset : ArrayWUnits or array_like, optional
        Optical-center position relative to the spacecraft center of mass in
        the spacecraft-fixed frame. Bare values are km. Defaults to ``None``,
        the optical center at the center of mass.

    mounting_rotation : array_like, optional
        Rotation :math:`R_{cb}` (3, 3) from the spacecraft-fixed frame to the
        camera frame. When set, :meth:`get_rotation_to_camera` is
        :math:`R_{cb}\\,C^T` with :math:`C` the attitude of the spacecraft the
        camera is attached to. Defaults to ``None``: the pointing comes from
        SPICE or :attr:`attitude_matrix`.

    pos_craft_cntrd : ArrayWFrame, optional
        Defaults to ``None``.

    See Also
    --------
    scarabaeus.Instrument : Parent class providing SPICE ID and measurement-type handling.
    scarabaeus.CentroidingIdeal : Optical measurement model that uses Camera internally.
    """

    MOUNTING_ROTATION_TOLERANCE = 1.0e-9
    r"""Largest entry of :math:`|R^T R - I|`, and largest
    :math:`|\det R - 1|`, that :attr:`mounting_rotation` accepts. A matrix
    off orthonormal by :math:`\epsilon` turns a line of sight by at most
    about :math:`\epsilon` rad: 1e-9 admits a rotation written to about ten
    significant digits, and keeps that error four orders of magnitude below
    a 10 urad pixel."""

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        name: str,
        associated_body_spice_id: int | str,
        camera_frame: str | Frame,
        fov_angular: ArrayWUnits,
        fov_pixels: tuple,
        focal_length: ArrayWUnits,
        ifov_angle: ArrayWUnits,
        pp_offset: ArrayWUnits = None,
        measurement_type: str = "opnav",
        mounting_offset: ArrayWUnits = None,
        mounting_rotation: np.ndarray = None,
    ):
        # Initialize the base Instrument class
        super().__init__(name, associated_body_spice_id, measurement_type)

        # Camera-specific attributes
        self._associated_body_spice_id = associated_body_spice_id
        # Normalise the frame at the boundary: SPICE calls need the name while
        # ArrayWFrame needs the object, so store the name and build the object
        # on demand (see camera_frame_object). Accepting both without
        # normalising previously made get_rotation_to_camera fall through to
        # the identity attitude whenever a Frame was passed.
        self._camera_frame = (
            camera_frame.name if isinstance(camera_frame, Frame) else camera_frame
        )
        self._camera_frame_object = (
            camera_frame if isinstance(camera_frame, Frame) else None
        )
        self._focal_length = focal_length  # Focal length in millimeters
        self._fov_angular = fov_angular
        self._fov_pixels = fov_pixels
        self._ifov_angle = ifov_angle
        self.pp_offset = pp_offset
        # Optical center relative to the spacecraft CoM, body frame [km]
        self.mounting_offset = mounting_offset
        # Spacecraft-fixed to camera rotation; None leaves the pointing to SPICE
        self.mounting_rotation = mounting_rotation

        # Compute the Instantaneous Field of View (IFOV) for each axis
        self._ifov = 2 * focal_length * np.tan(ifov_angle / 2)  # millimeters

        # Compute focal length in pixels
        self._focal_length_pixels = focal_length / self._ifov  # pixels

        # Compute the camera calibration matrix. K holds the focal length in
        # PIXELS, i.e. f/delta — which is exactly _focal_length_pixels. Dividing
        # that by the pixel pitch again would give f/delta^2, off by one factor
        # of the pitch (~1e13 px for a 150 mm / 25 urad camera).
        a = self.focal_length_pixels[0].values
        e = self.focal_length_pixels[1].values
        c, f = self.pp_offset.values[0], self.pp_offset.values[1]
        self._calibration_matrix = np.array([[a, 0, c], [0, e, f]])

        # Compute the maximum sample and line dimensions
        self._max_sample_line = self._compute_max_sample_line()  # pixels

    # ----------------------#
    # region    Properties #
    # ----------------------#
    @property
    def associated_body_spice_id(self) -> int | str:
        """
        SPICE ID of craft or body camera is attached to.
        """
        return self._associated_body_spice_id

    @property
    def camera_frame(self) -> str:
        """
        Name of the SPICE-defined camera frame.

        Always the frame *name*, whether the camera was built from a string or
        from a :class:`~scarabaeus.Frame`. This is what the SPICE calls
        (``pxform``, ``spkezr``) expect; use :attr:`camera_frame_object` where
        a :class:`~scarabaeus.Frame` is needed.
        """
        return self._camera_frame

    @property
    def camera_frame_object(self) -> Frame:
        """
        The camera frame as a :class:`~scarabaeus.Frame` object.

        Built lazily from :attr:`camera_frame` and cached, so cameras whose
        frame is not known to SPICE only fail if this is actually used.
        """
        if self._camera_frame_object is None:
            self._camera_frame_object = Frame(self._camera_frame)
        return self._camera_frame_object

    @property
    def fov_angular(self) -> ArrayWUnits:
        """
        Angular field-of-view of the camera (horizontal, vertical) in radians.
        """
        return self._fov_angular

    @property
    def fov_pixels(self) -> tuple[float, float]:
        """
        Sensor resolution (horizontal, vertical).
        """
        return self._fov_pixels

    @property
    def ifov(self) -> ArrayWUnits:
        """
        Instantaneous field-of-view of the sensor.
        """
        return self._ifov

    @ifov.setter
    def ifov(self, input_val):
        if input_val is None:
            self._ifov = self._fov_angular[0] / self._fov_pixels[0]
        else:
            self._ifov = input_val

    @property
    def focal_length(self) -> float:
        """
        The focal length of the camera. Expressed in units of kilometers.
        """
        return self._focal_length

    @property
    def focal_length_pixels(self) -> tuple[int, int]:
        """
        The focal length of the camera. Expressed in pixels
        """
        return self._focal_length_pixels

    @property
    def pp_offset(self) -> ArrayWUnits:
        """
        Offset of the principal point. Expressed in units of kilometers.
        """
        return self._pp_offset

    @pp_offset.setter
    def pp_offset(self, input_val):
        # -----------------------------------#
        # input validation and conditioning #
        # -----------------------------------#
        if isinstance(input_val, ArrayWUnits):
            # given AWU -> validate
            if input_val.homogeneous_units:
                if input_val.units != km:
                    # expected units in kilometers
                    bad_units_err = (
                        "Principal point offset must be expressed in "
                        f"units of kilometers. Received {input_val.units}."
                    )
                    raise ValueError(bad_units_err)

            else:
                # expected the same units
                non_hom_err = (
                    "Principal point offset must be given in matching units. "
                    f"Received {input_val.units}."
                )
                raise ValueError(non_hom_err)

        elif input_val is None:
            # defaulted to None -> create AWU
            input_val = ArrayWUnits(np.array([0, 0]), km)

        else:
            # given an invalid input type
            bad_type_err = (
                "Principal point offset must be given as an ArrayWUnits. "
                f"Received {type(input_val)}."
            )
            raise TypeError(bad_type_err)

        # -----------------#
        # assign property #
        # -----------------#
        self._pp_offset = input_val

    @property
    def mounting_offset(self) -> ArrayWUnits | None:
        """Optical-center offset from the center of mass in the spacecraft-fixed frame [km], or None.

        Returns a copy. Assign three finite lengths (ArrayWUnits or km values),
        or None to place the optical center at the center of mass.
        """
        if self._mounting_offset is None:
            return None
        return ArrayWUnits(self._mounting_offset.copy(), km)

    @mounting_offset.setter
    def mounting_offset(self, value):
        if value is None:
            self._mounting_offset = None
            return
        # Strip units: stored in km
        if hasattr(value, "convert_to"):
            value = value.convert_to(km).values
        value = np.asarray(value, dtype=float)
        # Exactly three finite body-frame components
        if value.shape != (3,) or not np.all(np.isfinite(value)):
            raise ValueError("mounting_offset must contain three finite Cartesian lengths")
        # Own copy, so the caller's array cannot change it afterwards
        self._mounting_offset = value.copy()

    @property
    def mounting_rotation(self) -> np.ndarray | None:
        """Rotation from the spacecraft-fixed frame to the camera frame, (3, 3), or None.

        Returns a copy. Assign a proper rotation (orthonormal, determinant +1,
        to :attr:`MOUNTING_ROTATION_TOLERANCE`), or None to take the pointing
        from SPICE or :attr:`attitude_matrix` instead of the spacecraft
        attitude.
        """
        if self._mounting_rotation is None:
            return None
        return self._mounting_rotation.copy()

    @mounting_rotation.setter
    def mounting_rotation(self, value):
        if value is None:
            self._mounting_rotation = None
            return
        value = np.asarray(value, dtype=float)
        # A finite 3 x 3 matrix ...
        if value.shape != (3, 3) or not np.all(np.isfinite(value)):
            raise ValueError("mounting_rotation must be a finite 3 x 3 matrix")
        # ... that is a rotation: orthonormal, and without a reflection
        tolerance = self.MOUNTING_ROTATION_TOLERANCE
        if (np.max(np.abs(value.T @ value - np.eye(3))) > tolerance
                or abs(np.linalg.det(value) - 1.0) > tolerance):
            raise ValueError(
                "mounting_rotation must be a proper rotation, orthonormal with "
                f"determinant +1 to {tolerance:g} (Camera.MOUNTING_ROTATION_TOLERANCE)")
        # Own copy, so the caller's array cannot change it afterwards
        self._mounting_rotation = value.copy()

    @property
    def calibration_matrix(self) -> np.ndarray:
        """
        Camera calibration matrix.
        """
        return self._calibration_matrix

    @property
    def max_sample_line(self) -> ArrayWUnits:
        """
        Maximum sampling line. Unitless.
        """
        return self._max_sample_line

    # endregion Properties #
    # ----------------------#

    # ----------------#
    # region Methods #
    # ----------------#
    def get_rotation_to_camera(self, epoch_time: float) -> np.ndarray:
        """
        Return the (3, 3) rotation matrix that maps vectors from J2000 to camera frame.

        The first source that applies gives it:

        1. the :attr:`mounting_rotation` :math:`R_{cb}`, when set:
           :math:`R_{cb}\\,C^T(t)`, with :math:`C` the spacecraft-fixed to
           J2000 attitude of :attr:`host` (:meth:`_host_attitude`), so the
           camera turns with its spacecraft's attitude law;
        2. SPICE, J2000 to :attr:`camera_frame` (needs a camera-frame kernel);
        3. the manually set :attr:`attitude_matrix`, or the identity.

        Parameters
        ----------
        epoch_time : float or array_like
            Epoch, TDB seconds past J2000; a single one with a
            :attr:`mounting_rotation`.

        Returns
        -------
        numpy.ndarray
            :math:`R_{ci}`, shape (3, 3).

        Raises
        ------
        ValueError
            With a :attr:`mounting_rotation`, if ``epoch_time`` holds more
            than one epoch.
        Measurement.CameraOffsetError
            With a :attr:`mounting_rotation`, see :meth:`_host_attitude`.
        """
        from scarabaeus import SpiceManager

        if self._mounting_rotation is not None:
            # Mounted on the spacecraft: J2000 to spacecraft-fixed (C^T), then
            # spacecraft-fixed to camera (R_cb). The host check is not in a
            # try, so a camera attached to no spacecraft is reported
            epochs = np.ravel(np.asarray(epoch_time, dtype=float))
            if epochs.size != 1:
                raise ValueError(
                    f"camera {self.name!r}: a mounting rotation gives the pointing "
                    f"at one epoch, not {epochs.size}")
            C = self._host_attitude(float(epochs[0]), "a mounting rotation")
            return self._mounting_rotation @ C.T

        try:
            return np.asarray(
                SpiceManager.get_xfrm(
                    frame_from="J2000",
                    frame_to=self._camera_frame,
                    epoch=epoch_time,
                ),
                dtype=float,
            )
        except Exception:
            return getattr(self, "_attitude_matrix", np.eye(3))

    @property
    def attitude_matrix(self) -> np.ndarray:
        """
        Fallback (3, 3) rotation matrix (J2000 to camera frame) used when SPICE
        does not have the camera frame defined. Identity by default. Not read
        when a :attr:`mounting_rotation` is set.
        """
        return getattr(self, "_attitude_matrix", np.eye(3))

    @attitude_matrix.setter
    def attitude_matrix(self, R: np.ndarray):
        self._attitude_matrix = np.asarray(R, dtype=float)

    def target_in_fov(
        self,
        target,
        epoch: "EpochArray",
    ) -> "bool | np.ndarray":
        """
        Determines whether a target body is within the camera FOV for a single
        epoch or a sequence of epochs.

        Uses pinhole projection in the camera frame: the target is considered
        visible when its z-component (along the boresight) is positive and the
        projected pixel coordinates fall within the sensor bounds defined by
        ``max_sample_line``. The line of sight starts at the optical center,
        the center of mass moved by the nominal :attr:`mounting_offset`
        (:meth:`_mounting_lever_arm`). With a :attr:`mounting_rotation` the
        camera turns with its spacecraft, which a SPICE camera frame does not
        know, so the J2000 line of sight is rotated by
        :meth:`get_rotation_to_camera`.

        Parameters
        ----------
        target : Body or Spacecraft
            The target body.  Its SPICE name is used to query its state.

        epoch : EpochArray
            The epoch or sequence of epochs at which to evaluate visibility.

        Returns
        -------
        in_fov : bool or np.ndarray of bool
            ``True`` if the target projects into the camera sensor bounds.
            Returns a scalar for a single epoch or an array for multiple epochs.

        Raises
        ------
        Measurement.CameraOffsetError
            See :meth:`_mounting_lever_arm` and :meth:`get_rotation_to_camera`.
        """
        from scarabaeus import SpiceManager

        epoch_vals = np.atleast_1d(epoch.times.values)
        scalar_input = epoch_vals.size == 1
        K = np.asarray(self._calibration_matrix)

        in_fov_list = []
        for t in epoch_vals:
            # Optical center from the center of mass in J2000, None when they
            # coincide; outside the try, so a missing host is not swallowed
            lever = self._mounting_lever_arm(float(t))
            r_cam = None
            # A SPICE camera frame, unless the camera turns with its
            # spacecraft's modeled attitude, which that frame does not follow
            if self._mounting_rotation is None:
                try:
                    rel_state = SpiceManager.get_state(
                        trgt_bdy=target.name,
                        epoch_time=t,
                        reference_frame=self._camera_frame,
                        obsvr_bdy=self.name,
                    )
                    r_cam = np.asarray(rel_state.values[0:3])
                    # SPICE looks from the center of mass: step to the optical
                    # center, the lever arm rotated into the camera frame
                    if lever is not None:
                        r_cam = r_cam - self.get_rotation_to_camera(t) @ lever
                except Exception:
                    r_cam = None
            if r_cam is None:
                # J2000 line of sight from the center of mass, rotated by
                # get_rotation_to_camera (the mounting, SPICE, or the fallback)
                rel_inertial = SpiceManager.get_state(
                    trgt_bdy=target.name,
                    epoch_time=t,
                    reference_frame="J2000",
                    obsvr_bdy=str(self._associated_body_spice_id),
                )
                R_ci = self.get_rotation_to_camera(t)
                rel = np.asarray(rel_inertial.values[0:3])
                # Target from the optical center rather than the center of mass
                if lever is not None:
                    rel = rel - lever
                r_cam = R_ci @ rel

            z = r_cam[2]
            if z <= 0:
                in_fov_list.append(False)
                continue

            pix = (K @ r_cam) / z
            in_fov_list.append(
                abs(pix[0]) < self._max_sample_line.values[0]
                and abs(pix[1]) < self._max_sample_line.values[1]
            )

        return in_fov_list[0] if scalar_input else np.array(in_fov_list)

    def _mounting_lever_arm(self, epoch_time: float):
        """
        Optical center from the center of mass in J2000 [km], or None.

        Parameters
        ----------
        epoch_time : float
            TDB seconds past J2000.

        Returns
        -------
        numpy.ndarray or None
            :math:`C\\,\\mathbf{m}_b`, shape (3,), with :math:`C` the
            spacecraft-fixed to J2000 rotation of :attr:`host`. None without
            a :attr:`mounting_offset`, or with a zero one.

        Raises
        ------
        Measurement.CameraOffsetError
            If the camera has a mounting offset but is attached to no
            spacecraft, or to one whose SPICE ID is not the camera's
            (:meth:`_host_attitude`).

        Notes
        -----
        The offset is the nominal one: an estimated
        ``cam_mounting_offset_[tag]`` lives in the filter state, which a
        visibility screen does not read.
        """
        # No offset: the optical center is the center of mass
        if self._mounting_offset is None or not np.any(self._mounting_offset):
            return None
        # Body-frame offset turned to J2000 by the host's attitude
        return self._host_attitude(epoch_time, "a mounting offset") @ self._mounting_offset

    def _host_attitude(self, epoch_time: float, mounting: str) -> np.ndarray:
        """
        Spacecraft-fixed to J2000 rotation of the spacecraft the camera rides on.

        Parameters
        ----------
        epoch_time : float
            TDB seconds past J2000.
        mounting : str
            What ties the camera to the spacecraft's axes, for the error
            message: ``"a mounting offset"`` or ``"a mounting rotation"``.

        Returns
        -------
        numpy.ndarray
            :math:`C`, shape (3, 3), the attitude of :attr:`host`.

        Raises
        ------
        Measurement.CameraOffsetError
            If the camera is attached to no spacecraft, or to one whose SPICE
            ID is not the camera's.

        Notes
        -----
        The attitude is the host's, read as
        :meth:`Measurement._antenna_offset_state
        <scarabaeus.Measurement._antenna_offset_state>` reads it: the C-kernel
        pointing (``"CK"``), the fixed rotation
        (``"inertialFixedAttitude"``), or the axes built from the host's
        Sun-relative state (``"nadirPointingSun"``).
        """
        import scarabaeus as scb
        from scarabaeus import SpiceManager

        host = self.host
        # The camera turns with the host's attitude, and the center of mass
        # is read at the camera's SPICE ID, so the host must be that body
        if host is None or scb.Measurement._spice_id(host) != scb.Measurement._spice_id(self):
            raise scb.Measurement.CameraOffsetError(
                f"camera {self.name!r} has {mounting} but is attached to "
                + ("no spacecraft" if host is None else
                   f"{host.name!r}, whose SPICE ID is not the camera's")
                + ": give it to Spacecraft.add_instrument (or instrument_list) of the "
                "spacecraft it rides on")
        mode = scb.DynamicalUtils.attitude_mode(host)
        if mode == "CK":
            # C-kernel pointing, as the force models read it
            C = scb.DynamicalUtils.ck_dcm(host, epoch_time)
        elif mode == "inertialFixedAttitude":
            # One constant spacecraft-fixed to J2000 rotation
            C = scb.DynamicalUtils.fixed_dcm(host)
        else:
            # nadirPointingSun: axes from the host's Sun-relative state
            sun_state = np.asarray(SpiceManager.get_state(
                trgt_bdy=str(host.spice_id), epoch_time=epoch_time,
                reference_frame="J2000", obsvr_bdy="10").values, dtype=float).reshape(-1)
            C = np.asarray(scb.DynamicalUtils.nadirPointingSun(
                sun_state[:3], sun_state[3:6])[0], dtype=float)
        return C

    def _compute_max_sample_line(self):
        """
        Compute the maximum sample and line half-extents relative to the focal centre.

        Uses the FOV pixel count and the principal-point offset to determine the
        pixel-coordinate bounds of the image plane.

        Returns
        -------
        max_sample_line : ArrayWUnits
            2-element array ``[max_sample, max_line]`` in pixel coordinates.
        """

        # Compute the maximum sample and line dimensions relative to the focal center
        max_sample = self.fov_pixels[0] / 2 + self.pp_offset[0].values
        max_line = self.fov_pixels[1] / 2 + self.pp_offset[1].values

        # Store the max sample and line in pixel coordinates
        # NOTE: Computed in pixels!
        self._max_sample_line = ArrayWUnits(np.array([max_sample, max_line]), None)

        return self._max_sample_line
