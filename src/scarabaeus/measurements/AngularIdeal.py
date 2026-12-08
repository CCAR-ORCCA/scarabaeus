# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import numpy as np

from scarabaeus import (
    ArrayWUnits,
    EpochArray,
    Frame,
    SpiceManager,
    Units,
)
from scarabaeus.body.Body import Body
from scarabaeus.measurements.OpNavManager import OpNavManager
from scarabaeus.measurements.OpticalMeasurement import OpticalMeasurement
from scarabaeus.spacecraft.Instrument import Instrument

# ------------------#
#  Generate Units  #
# ------------------#
km, sec, rad = Units.get_units(["km", "sec", "rad"])

# Generate common units and frames
spc_pos_units = km
spc_time_units = sec
J2000, ITRF93, ECLIPJ2000, IAUEARTH = Frame.generate_common_frames()


# --------------------#
#  Class Definition  #
# --------------------#
class AngularIdeal(OpticalMeasurement):
    """ Models the ideal angular measurement model.

    Generates angular observables (right ascension and declination) between
    an observer and a target, expressed in radians.

    Given the line-of-sight unit vector
    :math:`\\hat{\\boldsymbol{\\ell}} = (\\ell_x, \\ell_y, \\ell_z)`, the
    observables are

    .. math::

        \\alpha = \\mathrm{atan2}(\\ell_y,\\,\\ell_x),
        \\qquad
        \\delta = \\arcsin(\\ell_z)

    With ``light_time`` a body centre or landmark is observed where its light
    left it, aberrated by the observer's velocity, and ``deflecting_bodies``
    bend the line of sight by their gravity and delay the light; ``occlusion``
    and ``illumination`` drop the rows whose object is
    hidden or in shadow (see :class:`~scarabaeus.OpticalMeasurement`).
    Atmospheric refraction is not modelled.

    What a row observes is set by ``mode``:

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
      deflected by ``deflecting_bodies`` and aberrated by the observer's
      barycentric velocity (:meth:`OpNavManager.aberrate`), or a planet, moon
      or asteroid centre observed as in ``"body"`` mode. A body entry whose
      position and velocity are in the state is estimated with them.

    In the two catalogue modes each row observes one catalogue entry, named
    by :attr:`object_ids`, so an image with several landmarks or celestial
    objects is several rows at the same epoch. :meth:`expand_image_epochs`
    builds them from image epochs, and the ids are written to and read from
    the ``object_id`` column of the measurement file.

    Parameters
    ----------
    name : str
        Name of the measurement model.
    observer : Body
        Body object from scarabaeus. This is the "observer" in the angular measurement.
    sigma : ArrayWUnits, optional
        Measurement standard deviation. Defaults to ``None``.
    meas_bias : array_like | ArrayWUnits | ArrayWFrame, optional
        Angular bias ``(b_ra, b_dec)``; plain numbers are taken in rad. An
        ``angular_bias`` entry for this observer in the reference state
        overrides it.
        Defaults to ``None``.
    state_definition : list, optional
        StateVector definition list. Defaults to ``None``.
    sequence_definition : MissionSequence, optional
        Mission sequence whose per-leg state definitions replace
        *state_definition*. Defaults to ``None``.
    observed_target : Body, optional
        Body imaged in ``"body"`` mode, in place of the target passed to every
        call (:meth:`computed_measurements`, :meth:`compute_partials`,
        :meth:`write_observed_measurements`, the filter's
        :meth:`generate_measurement_dataset`). Defaults to ``None``, which
        images the target passed.
    mode : {"body", "landmark", "celestial"}, optional
        What each row observes. Defaults to ``"body"``.
    landmark_catalogue : LandmarkCatalogue, optional
        Landmarks observed in ``"landmark"`` mode. Defaults to ``None``.
    celestial_catalogue : CelestialCatalogue, optional
        Stars and ephemeris bodies observed in ``"celestial"`` mode. Defaults
        to ``None``.
    light_time : bool, optional
        Observe body centres and landmarks at the light-time-corrected
        emission epoch, aberrated by the observer's velocity. Defaults to
        ``False``.
    light_time_settings : dict, optional
        ``"tolerance"`` [s] and ``"max_iterations"`` of the light-time
        iteration. Defaults to ``None``.
    deflecting_bodies : sequence of Body, optional
        Bodies whose gravity deflects the line of sight; each needs a
        ``grav_param``. Defaults to ``()``.
    occlusion : bool, optional
        Drop the rows whose object is hidden behind ``occulting_bodies`` or,
        for a landmark, faces away from the observer. Defaults to ``False``.
    illumination : bool, optional
        Drop the rows whose body centre or landmark is in shadow. Defaults to
        ``False``.
    occulting_bodies : sequence of Body, optional
        Bodies tested by ``occlusion`` and ``illumination``, as spheres of
        their ``mean_radius``. Defaults to ``()``.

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
    the observation epoch. The partials cover the observer, the imaged body
    and the deflecting bodies in the state, the landmarks and their scale,
    the body pole, ``gamma_rel``, the angular bias and the station parameters
    of a ground-station observer. A position read at another epoch than the
    observation's -- the imaged body at the emission epoch, a deflector at
    the passage -- is mapped by the trajectory STMs, which then must be
    attached with :meth:`Measurement.set_trajectory`. The aberration of a
    star, or of a body centre or landmark with ``light_time``, uses the
    observer's J2000 velocity, so the velocity partial assumes the state
    velocity is expressed in a non-rotating ``frame``.

    See Also
    --------
    scarabaeus.OpticalMeasurement : Shared base of the optical models.
    scarabaeus.LandmarkCatalogue : Landmarks of the ``"landmark"`` mode.
    scarabaeus.CelestialCatalogue : Objects of the ``"celestial"`` mode.

    Examples
    --------
    .. code-block:: python

        import numpy as np

        import scarabaeus as scb

        ...

        # Initialize the body object for the orbiter
        Orbiter_mass = scb.ArrayWUnits(1200.0, kg)
        Orbiter_area = scb.ArrayWUnits(1.2e-05, km**2)
        Orbiter_cr_srp = scb.ArrayWUnits(0, None)
        Orbiter = scb.Spacecraft(
            "Orbiter",
            -64,
            Orbiter_mass,
            Orbiter_area,
            Orbiter_cr_srp,
        )

        frame = ECLIPJ2000

        # (1) Initialize Beacon Bodies
        earth_beacon = scb.Body("Earth", spice_id=399)

        # (2) Initialize Measurement Model
        celnav_beacon_ideal = scb.AngularIdeal(
            "CelNav Beacon Model",
            Orbiter,
        )


        # define measurement epochs
        start_epoch = 1000000000.0
        stop_epoch = start_epoch + 1 * 86400
        measurement_epochs = scb.EpochArray(np.linspace(start_epoch, stop_epoch, 100))

        # take measurements of Earth beacon from orbiter
        meas = celnav_beacon_ideal.computed_measurements(
            earth_beacon, epoch_array=measurement_epochs, frame=frame
        )
        _partials = celnav_beacon_ideal.compute_partials(earth_beacon, measurement_epochs, frame)
        celnav_beacon_ideal.write_observed_measurements(
            target=earth_beacon,
            epoch_array=measurement_epochs,
            frame=frame,
            noisy=False,
            file_name="earth_beacon",
        )

    """

    # ------------------#
    # region   Errors  #
    # ------------------#
    # Custom exceptions: named on the model and raised on the
    # line that detects the failure, so tracebacks point at the real cause
    # rather than a generic Exception/RuntimeError.
    class MissingImageIndexError(OpticalMeasurement.MissingImageIndexError):
        """A stacked per-image angular bias has no epoch-to-image mapping.

        Raised by the forward model and the partials when the bias, from
        ``meas_bias`` or an ``angular_bias`` state entry, has dimension
        ``2 * n_images`` but :meth:`set_image_epochs` was never called, so
        there is no way to know which image slot an epoch belongs to.
        """

    # endregion Errors #
    # ------------------#

    # Angular bias [b_ra, b_dec], in rad.
    _BIAS_COMPONENT = "angular_bias"
    _BIAS_PAIR = "(b_ra, b_dec)"
    _BIAS_LABEL = "angular"
    _MEAS_UNITS = rad

    # -------------#
    # Constructor #
    # -------------#
    def __init__(
        self,
        name: str,
        observer: Body | Instrument,
        sigma: ArrayWUnits = None,
        meas_bias=None,
        state_definition=None,
        sequence_definition=None,
        observed_target: Body = None,
        mode: str = "body",
        landmark_catalogue=None,
        celestial_catalogue=None,
        light_time: bool = False,
        light_time_settings: dict | None = None,
        deflecting_bodies=(),
        occlusion: bool = False,
        illumination: bool = False,
        occulting_bodies=(),
    ):
        super().__init__(
            name,
            observer,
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
        self._meas_bias = meas_bias
        self._measurement_type = "AngularIdeal"
        self._component_labels = ("ra", "dec")

    # ----------------------#
    # region    Properties #
    # ----------------------#
    @property
    def _observer_designator(self) -> str:
        """
        SPICE designator for the observer.

        The observer may be given as the spacecraft itself or as one of its
        cameras — this model is :class:`~scarabaeus.CentroidingIdeal` with the
        attitude taken out of the loop, so the same instrument should be
        acceptable. A ``Camera``'s ``name`` is the instrument's and means
        nothing to SPICE, but its ``spice_id`` is the body it rides on, so the
        id is preferred wherever there is one. A ``Spacecraft`` observer
        resolves identically either way.
        """
        return self._spice_designator(self.instrument)

    # endregion Properties #
    # ----------------------#

    # ----------------#
    # region   Hooks #
    # ----------------#
    def _centre_vector(self, body: Body, epoch: EpochArray, frame: Frame) -> np.ndarray:
        """
        Observer-to-centre position of a body, in ``frame``.
        """
        return np.asarray(
            np.ravel(self._relative_state(body, epoch, frame).values)[0:3], dtype=float
        )

    def _inertial_rotation(self, epoch: EpochArray, frame: Frame) -> np.ndarray:
        """
        Rotation from J2000 to ``frame``.
        """
        return np.asarray(
            SpiceManager.get_xfrm(
                "J2000",
                getattr(frame, "name", frame),
                float(np.ravel(epoch.times.values)[0]),
            ),
            dtype=float,
        )

    def _state_rotation(self, epoch: EpochArray, frame: Frame) -> np.ndarray:
        """
        Identity: the angles are formed in the state's ``frame``.
        """
        return np.eye(3)

    def _direction_jacobian(self, p: np.ndarray) -> np.ndarray:
        """
        Right ascension and declination partials with respect to the vector.
        """
        return self._compute_h_tilde_pos(ArrayWUnits(p, km))

    def _observe(self, p: np.ndarray, catalogue_row: bool):
        """
        Right ascension and declination of a vector, rad.
        """
        return (np.arctan2(p[1], p[0]), np.arctan(p[2] / np.sqrt(p[0] ** 2 + p[1] ** 2)))

    def _measurement_frame(self, frame: Frame):
        """
        The angles are in ``frame``.
        """
        return frame

    def _to_camera_axes(self, p: np.ndarray, epoch: EpochArray) -> np.ndarray:
        """
        A J2000 vector rotated to the frame of the camera observer.
        """
        R_ci = np.asarray(
            self._observer_camera().get_rotation_to_camera(epoch.times.values), dtype=float
        )
        return R_ci @ p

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
        Columns of the station geometry, for a ground-station observer.
        """
        #  Station geometry, when this model observes from a surface
        #  station: RA/DEC is a topocentric direction, so moving the
        #  station moves it. The helper negates its inputs for the
        #  station, so the observer's partials go in negated.
        if self._is_station_parameter(comp_name):
            Hrow[:, start : start + comp_dim] = self._compute_h_tilde_station(
                comp_def,
                epoch.times.values,
                frame,
                -H_pos_obs,
                self._compute_h_tilde_vel() if H_vel_obs is None else -H_vel_obs,
            )

    # endregion Hooks #
    # ----------------#

    # ----------------#
    # region Methods #
    # ----------------#

    ## Partial math by StateVector components

    def _compute_h_tilde_pos(self, relative_state: ArrayWUnits) -> np.ndarray:
        """
        Partials of the ideal right ascension and declination with respect to
        position.

        The derivatives are taken with respect to the relative position
        :math:`[x, y, z] = \\mathbf{r}_{target} - \\mathbf{r}_{observer}`, so they
        are also the partials with respect to the target position\\; the observer
        position enters with the opposite sign (see
        :meth:`_compute_h_tilde_pos_secondary`). With
        :math:`\\alpha = \\operatorname{atan2}(y, x)`,
        :math:`\\delta = \\arctan(z / \\rho)`, :math:`\\rho^2 = x^2 + y^2` and
        :math:`r^2 = \\rho^2 + z^2`, eq. 4.2.6 of [1]_ gives

        .. math::

            \\frac{\\partial \\alpha}{\\partial [x, y, z]} =
                \\left[ -\\frac{y}{\\rho^2},\\quad \\frac{x}{\\rho^2},\\quad 0 \\right]

            \\frac{\\partial \\delta}{\\partial [x, y, z]} =
                \\left[ -\\frac{x z}{r^2 \\rho},\\quad -\\frac{y z}{r^2 \\rho},\\quad
                \\frac{\\rho}{r^2} \\right]

        Parameters
        ----------
        relative_state : ArrayWUnits
            Position of the target relative to the observer, shape (3,), with
            components :math:`[x, y, z]`.

        Returns
        -------
        np.ndarray
            Shape (2, 3): row 0 is :math:`\\partial \\alpha / \\partial [x, y, z]`
            and row 1 is :math:`\\partial \\delta / \\partial [x, y, z]`.

        References
        ----------
        .. [1] Tapley, B. D., Schutz, B. E., & Born, G. H. (2004). *Statistical
           Orbit Determination*. Elsevier Academic Press. ISBN
           978-0-12-683630-1, p. 161, eq. 4.2.6.
        """

        x = float(relative_state[0].values)
        y = float(relative_state[1].values)
        z = float(relative_state[2].values)

        rho2 = x * x + y * y
        r2 = rho2 + z * z

        eps = np.finfo(float).eps
        rho2_safe = rho2 if rho2 > eps else eps
        rho_safe = np.sqrt(rho2_safe)
        r2_safe = r2 if r2 > eps else eps

        # d(RA)/dr and d(DEC)/dr with respect to the TARGET position, with
        # r = r_target - r_observer. RA = atan2(y, x) gives dRA/dx = -y/rho^2,
        # and DEC = atan(z/rho) gives dDEC/dz = +rho/r^2. The observer partial
        # is the negation, supplied by _compute_h_tilde_pos_secondary.
        h_tilde_ra = [
            -y / rho2_safe,
            x / rho2_safe,
            0.0,
        ]
        h_tilde_dec = [
            -(x * z) / (r2_safe * rho_safe),
            -(y * z) / (r2_safe * rho_safe),
            rho_safe / r2_safe,
        ]

        return np.array([h_tilde_ra, h_tilde_dec], dtype=float)

    def _compute_h_tilde_vel(self) -> np.ndarray:
        """
        Partials of right ascension and declination with respect to the target
        velocity.

        Returns
        -------
        np.ndarray
            Zeros of shape (2, 3); the ideal angles are instantaneous and depend on
            position only.
        """
        return np.zeros((2, 3), dtype=float)

    def _compute_h_tilde_pos_secondary(self, relative_state: ArrayWUnits) -> np.ndarray:
        """
        Partials of right ascension and declination with respect to the observer
        position.

        Parameters
        ----------
        relative_state : ArrayWUnits
            Position of the target relative to the observer, shape (3,).

        Returns
        -------
        np.ndarray
            Shape (2, 3), the negative of :meth:`_compute_h_tilde_pos`, because the
            observer position enters the relative position with a minus sign.
        """
        return -self._compute_h_tilde_pos(relative_state)

    def _compute_h_tilde_vel_secondary(self) -> np.ndarray:
        """
        Partials of right ascension and declination with respect to the observer
        velocity.

        Returns
        -------
        np.ndarray
            Zeros of shape (2, 3)\\; the ideal angles depend on position only.
        """
        return np.zeros((2, 3), dtype=float)

    def _compute_h_tilde_angular_bias(self) -> np.ndarray:
        """
        Partials of right ascension and declination with respect to a global
        ``[b_ra, b_dec]`` bias.

        Returns
        -------
        np.ndarray
            The (2, 2) identity, since each bias adds directly to its angle.
        """
        return np.eye(2, dtype=float)

    # endregion Methods #
    # ----------------#
