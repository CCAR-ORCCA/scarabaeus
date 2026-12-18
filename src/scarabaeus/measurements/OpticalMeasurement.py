# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from typing import NamedTuple

from scarabaeus import (
    ArrayWFrame,
    ArrayWUnits,
    Body,
    EpochArray,
    Frame,
    Measurement,
    MissionSequence,
    SpiceManager,
    StateDefinition,
    Units,
    constants,
)
from scarabaeus.measurements.OpNavManager import OpNavManager

import scarabaeus.utils.NumpyWrapper as np

# Units & frames
km, sec = Units.get_units(["km", "sec"])
J2000, ITRF93, ECLIPJ2000, IAUEARTH = Frame.generate_common_frames()


# --------------------#
#  Class Definition  #
# --------------------#
class OpticalMeasurement(Measurement):
    """ Base class of the optical measurement models.

    :class:`~scarabaeus.CentroidingIdeal` and :class:`~scarabaeus.AngularIdeal`
    observe the same geometry and differ only in how a direction becomes an
    observable: a pinhole projection to pixels, or a right ascension and
    declination. This class holds what they share -- the modes, the catalogue
    rows, the forward model loop, the per-image biases and the partials -- and
    a subclass supplies the observable through a few hooks.

    Each row points from the observer to what it images along a vector
    :math:`\\mathbf{p}` expressed in the *observation axes*: the camera frame
    for a centroid, ``frame`` for the angles. With :math:`\\mathbf{Q}` the
    rotation from J2000 to those axes and :math:`\\mathbf{S} = \\partial
    \\mathbf{p} / \\partial \\mathbf{r}` the derivative with respect to a state
    position, the imaged body's position gets :math:`+H\\mathbf{S}` and the
    observer's :math:`-H\\mathbf{S}`, where :math:`H = \\partial(\\mathrm{obs})
    / \\partial \\mathbf{p}`. These are the geometric partials; light time and
    deflection replace them as :meth:`_partials` describes.

    What a row images is set by ``mode``:

    * ``"body"`` -- the centre of the target passed to
      :meth:`computed_measurements`, or of ``observed_target`` when one is
      set: an asteroid, or another spacecraft (:meth:`_imaged_body`; never
      the observer itself).
    * ``"landmark"`` -- a surface landmark of ``landmark_catalogue``, at
      :math:`\\mathbf{p} = \\mathbf{p}_{body} + \\mathbf{Q}\\,R_{bf \\to
      J2000}\\,s\\,\\boldsymbol{\\ell}_i`. The landmark positions and their
      common scale :math:`s` are read from the state when it holds them, as
      ``landmark_<id>`` and ``landmark_scale`` parameters owned by the body
      (see :class:`~scarabaeus.LandmarkCatalogue`), so they can be estimated;
      :math:`R_{bf \\to J2000}` follows the body's ``pole_ra``, ``pole_dec``,
      ``pole_pm`` and ``pole_w0`` entries when the state holds them.
    * ``"celestial"`` -- an entry of ``celestial_catalogue``: a star along its
      astrometric direction (:meth:`CelestialCatalogue.astrometric_direction`),
      deflected by ``deflecting_bodies`` and aberrated by the observer's
      barycentric velocity (:meth:`OpNavManager.aberrate`), or a planet, moon
      or asteroid centre imaged as in ``"body"`` mode. A body entry whose
      position and velocity are in the state is estimated with them.

    A body centre or landmark is imaged where its light left it. With
    ``light_time`` the source is read at :math:`t - \\tau`, :math:`\\tau` the
    one-way light time to the observer solved in the barycentric J2000 frame,
    Newtonian plus the Shapiro delay of ``deflecting_bodies``, and the
    direction is aberrated by the observer's barycentric velocity -- the two
    corrections of SPICE's ``"LT+S"``. ``deflecting_bodies`` bend the line of
    sight by their gravity (:meth:`OpNavManager.deflect`, with the PPN
    :math:`\\gamma` of :meth:`Measurement._gamma_rel`), each where it is when
    the light passes it (:meth:`_trace_light`). Without either the vector is
    the geometric one at the observation epoch. ``occlusion`` and
    ``illumination`` drop the rows whose object is hidden or in shadow, the
    occulting bodies taken when the light passes them; see
    :meth:`_unobstructed`. A state position read at another epoch than the
    observation's -- the source over the light time, a deflector at the
    passage -- reaches the observation epoch through the trajectory STMs, so
    the model then needs :meth:`Measurement.set_trajectory`.

    In the two catalogue modes each row observes one catalogue entry, named
    by :attr:`object_ids`, so an image with several landmarks or celestial
    objects is several rows at the same epoch. :meth:`expand_image_epochs`
    builds them from image epochs, and the ids are written to and read from
    the ``object_id`` column of the measurement file.

    A subclass implements :meth:`_centre_vector`, :meth:`_inertial_rotation`,
    :meth:`_state_rotation`, :meth:`_direction_jacobian`, :meth:`_observe`,
    :meth:`_measurement_frame` and :meth:`_to_camera_axes`, may add the
    columns of its own state components in :meth:`_extra_partial`, and sets
    the class attributes naming its bias.

    Parameters
    ----------
    name : str
        Name of the measurement model.
    instrument : Body or Instrument
        Observer: a camera, a spacecraft or a ground station.
    sigma : ArrayWUnits, optional
        Measurement standard deviation, one value for both components or one
        per component. Defaults to ``None``.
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
        iteration; missing keys take :attr:`Measurement.LIGHT_TIME_SETTINGS`.
        Defaults to ``None``.
    deflecting_bodies : sequence of Body, optional
        Bodies whose gravity deflects the line of sight; each needs a
        ``grav_param``. A body does not deflect the rows that image it.
        Defaults to ``()``.
    occlusion : bool, optional
        Drop the rows whose object is hidden behind ``occulting_bodies`` or,
        for a landmark, faces away from the observer. Defaults to ``False``.
    illumination : bool, optional
        Drop the rows whose body centre or landmark is in shadow: a landmark
        facing away from the Sun, or a Sun line blocked by
        ``occulting_bodies``. Defaults to ``False``.
    occulting_bodies : sequence of Body, optional
        Bodies tested by ``occlusion`` and ``illumination``, as spheres of
        their ``mean_radius``. Defaults to ``()``.
    observed_target : Body, optional
        Body imaged in ``"body"`` mode, in place of the target passed to every
        call (:meth:`computed_measurements`, :meth:`compute_partials`,
        :meth:`write_observed_measurements`, the filter's
        :meth:`generate_measurement_dataset` and its predictions). Defaults to
        ``None``, which images the target passed.

    Raises
    ------
    ValueError
        If the mode is unknown, or its catalogue is missing.
    Measurement.LightTimeSettingsError
        If ``light_time_settings`` has an unknown key or a value out of range.

    See Also
    --------
    scarabaeus.CentroidingIdeal : Pixel centroids of a pinhole camera.
    scarabaeus.AngularIdeal : Right ascension and declination.
    scarabaeus.LandmarkCatalogue : Landmarks of the ``"landmark"`` mode.
    scarabaeus.CelestialCatalogue : Objects of the ``"celestial"`` mode.
    """

    # ------------------#
    # region   Errors  #
    # ------------------#
    # Custom exceptions: named on the model and raised on the
    # line that detects the failure, so tracebacks point at the real cause
    # rather than a generic Exception/RuntimeError.
    class MissingImageIndexError(Exception):
        """A stacked per-image bias has no epoch-to-image mapping.

        Each model subclasses it with its own bias; see
        :class:`CentroidingIdeal.MissingImageIndexError` and
        :class:`AngularIdeal.MissingImageIndexError`.
        """

    class SelfImagingError(ValueError):
        """The body imaged in ``"body"`` mode is the observer itself.

        The line of sight from a body to itself has no direction, so every
        row would be NaN. Raised by :meth:`OpticalMeasurement._imaged_body`,
        typically when the estimated spacecraft -- the observer of an optical
        model -- is passed as the target: give the imaged body as the target,
        or once, as the model's ``observed_target``.
        """

    # endregion Errors #
    # ------------------#

    class _RowGeometry(NamedTuple):
        """Geometry of one measurement row.

        Attributes
        ----------
        p : numpy.ndarray
            ``(3,)`` observer-to-object vector in the observation axes; km,
            or a unit vector for a star.
        S : numpy.ndarray
            ``(3, 3)`` derivative :math:`\\mathbf{S}` of a geometric
            observation-axes vector with respect to a state position.
        target : Body or None
            Body whose position moves the row; ``None`` for a star.
        dp_dtarget : numpy.ndarray or None
            ``(3, 3)`` derivative of ``p`` with respect to the state position
            of ``target`` at the emission epoch; ``None`` for a star.
        dp_dobserver : numpy.ndarray or None
            ``(3, 3)`` derivative of ``p`` with respect to the observer's
            state position.
        dp_dsource : numpy.ndarray or None
            ``(3, 3)`` derivative of ``p`` with respect to the J2000 offset
            :math:`R_{bf}\\,s\\,\\boldsymbol{\\ell}` of the landmark from the
            body centre, in ``"landmark"`` mode.
        dp_dv : numpy.ndarray or None
            ``(3, 3)`` derivative of ``p`` with respect to the observer's
            state velocity, s/km, through the aberration: for a star, or a
            body centre or landmark with ``light_time``.
        R : numpy.ndarray or None
            ``(3, 3)`` rotation :math:`R_{bf \\to J2000}` at the emission
            epoch, in ``"landmark"`` mode.
        scale : float or None
            Common landmark scale :math:`s`, in ``"landmark"`` mode.
        ell : numpy.ndarray or None
            ``(3,)`` body-fixed landmark position before the scale, km, in
            ``"landmark"`` mode.
        pole : dict or None
            ``{name: (3, 3)}`` derivatives of ``R`` per state unit of the
            body's pole entries, in ``"landmark"`` mode.
        dp_dgamma : numpy.ndarray or None
            ``(3,)`` derivative of ``p`` with respect to the PPN
            :math:`\\gamma`, when a body deflects the row.
        tau : float
            Light time from the object to the observer, s; zero without
            ``light_time``.
        rho : numpy.ndarray or None
            ``(3,)`` J2000 observer-to-object vector at the emission epoch,
            undeflected, km; the deflected J2000 unit direction for a star.
        deflections : tuple
            ``(body, et_k, now, passage)`` per deflecting body: the epoch the
            light passes it, TDB seconds past J2000, and the ``(3, 3)``
            derivatives of ``p`` with respect to its state position at the
            observation epoch and at ``et_k``.
        """

        p: np.ndarray
        S: np.ndarray
        target: Body | None = None
        dp_dtarget: np.ndarray | None = None
        dp_dobserver: np.ndarray | None = None
        dp_dsource: np.ndarray | None = None
        dp_dv: np.ndarray | None = None
        R: np.ndarray | None = None
        scale: float | None = None
        ell: np.ndarray | None = None
        pole: dict | None = None
        dp_dgamma: np.ndarray | None = None
        tau: float = 0.0
        rho: np.ndarray | None = None
        deflections: tuple = ()

    # Speed of light, km/s, for the light time, deflection and aberration.
    _C_KMPS = float(ArrayWUnits.get_value_in_target_units(constants.c, km / sec))

    # Columns of the variables :meth:`_trace_light` differentiates by: the
    # light time, the J2000 source and observer positions and the PPN gamma,
    # then six per deflector, its J2000 position at the observation epoch and
    # at the light's passage.
    _COL_TAU = 0
    _COL_SOURCE = slice(1, 4)
    _COL_OBSERVER = slice(4, 7)
    _COL_GAMMA = 7
    _COL_DEFLECTORS = 8

    class _LightPath(NamedTuple):
        """Line of sight traced by :meth:`OpticalMeasurement._trace_light`.

        The Jacobians are with respect to the variables of the ``_COL_*``
        columns, ``m = 8 + 6 n`` of them for ``n`` deflectors.

        Attributes
        ----------
        d : numpy.ndarray
            ``(3,)`` deflected J2000 direction at the observer, of unit length
            to first order in the deflection.
        J_d : numpy.ndarray
            ``(3, m)`` Jacobian of ``d``.
        dist : float or None
            Distance :math:`|\\boldsymbol{\\rho}|` from the observer to the
            source, km; ``None`` for a star.
        J_dist : numpy.ndarray or None
            ``(m,)`` Jacobian of ``dist``.
        G : float or None
            Light-time residual, km, zero at the light time; ``None`` for a
            star.
        J_G : numpy.ndarray or None
            ``(m,)`` Jacobian of ``G``.
        passages : tuple
            ``(body, et_k, now, passage)`` per deflector: the epoch the light
            passes it, TDB seconds past J2000, and the column slices of its
            position at the observation epoch and at ``et_k``.
        """

        d: np.ndarray
        J_d: np.ndarray
        dist: float | None
        J_dist: np.ndarray | None
        G: float | None
        J_G: np.ndarray | None
        passages: tuple

    # Bias of the subclass: state-dictionary key, the pair it holds (for the
    # error messages), its label, and the units of the observable.
    _BIAS_COMPONENT: str = None
    _BIAS_PAIR: str = None
    _BIAS_LABEL: str = None
    _MEAS_UNITS = None

    # --------------------#
    # region Constructor #
    # --------------------#
    def __init__(
        self,
        name: str,
        instrument,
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
        super().__init__(name, instrument)

        # Initialize attributes
        self._sigma = sigma
        self._state_definition = state_definition
        self._sequence_definition = sequence_definition
        self._epoch_to_image_index: dict | None = None
        self._mode = OpNavManager.validate_mode(mode, landmark_catalogue, celestial_catalogue)
        self._landmark_catalogue = landmark_catalogue
        self._celestial_catalogue = celestial_catalogue
        self._light_time = bool(light_time)
        self._light_time_settings = Measurement._resolve_light_time_settings(
            light_time_settings
        )
        self._deflecting_bodies = tuple(deflecting_bodies)
        self._occlusion = bool(occlusion)
        self._illumination = bool(illumination)
        self._occulting_bodies = tuple(occulting_bodies)
        self._object_ids: list | None = None
        # Imaged in "body" mode in place of the target of every call
        # (_imaged_body)
        self._observed_target = observed_target

    # endregion Constructor #
    # --------------------#

    # ----------------------#
    # region    Properties #
    # ----------------------#
    @property
    def state_definition(self) -> list:
        """
        The state vector definition.
        """
        return self._state_definition

    @property
    def sequence_definition(self) -> MissionSequence:
        """
        The sequence definition
        """
        return self._sequence_definition

    @property
    def mode(self) -> str:
        """
        What each row images: ``"body"``, ``"landmark"`` or ``"celestial"``.
        """
        return self._mode

    @property
    def landmark_catalogue(self):
        """
        Landmarks imaged in ``"landmark"`` mode, or ``None``.
        """
        return self._landmark_catalogue

    @property
    def celestial_catalogue(self):
        """
        Stars and ephemeris bodies imaged in ``"celestial"`` mode, or ``None``.
        """
        return self._celestial_catalogue

    @property
    def observed_target(self) -> Body:
        """
        Body imaged in ``"body"`` mode in place of the target passed, or
        ``None`` to image the target passed.
        """
        return self._observed_target

    @property
    def object_ids(self) -> list | None:
        """
        Catalogue id imaged by each measurement row, or ``None``.
        """
        return self._object_ids

    # endregion Properties #
    # ----------------------#

    # ----------------#
    # region   Hooks #
    # ----------------#
    def _centre_vector(self, body: Body, epoch: EpochArray, frame: Frame) -> np.ndarray:
        """
        Observer-to-centre vector of a body, in the observation axes.

        Parameters
        ----------
        body : Body
            Body imaged.
        epoch : EpochArray
            Single observation epoch.
        frame : Frame
            Reference frame of the state.

        Returns
        -------
        numpy.ndarray
            ``(3,)`` vector, km.
        """
        raise NotImplementedError

    def _inertial_rotation(self, epoch: EpochArray, frame: Frame) -> np.ndarray:
        """
        Rotation :math:`\\mathbf{Q}` from J2000 to the observation axes.

        Parameters
        ----------
        epoch : EpochArray
            Single observation epoch.
        frame : Frame
            Reference frame of the state.

        Returns
        -------
        numpy.ndarray
            ``(3, 3)`` rotation.
        """
        raise NotImplementedError

    def _state_rotation(self, epoch: EpochArray, frame: Frame) -> np.ndarray:
        """
        Derivative :math:`\\mathbf{S}` of the observation-axes vector with
        respect to a state position.

        Parameters
        ----------
        epoch : EpochArray
            Single observation epoch.
        frame : Frame
            Reference frame of the state.

        Returns
        -------
        numpy.ndarray
            ``(3, 3)`` matrix.
        """
        raise NotImplementedError

    def _direction_jacobian(self, p: np.ndarray) -> np.ndarray:
        """
        Partials :math:`H` of the two observables with respect to
        :math:`\\mathbf{p}`.

        Parameters
        ----------
        p : numpy.ndarray
            ``(3,)`` observation-axes vector.

        Returns
        -------
        numpy.ndarray
            ``(2, 3)`` Jacobian.
        """
        raise NotImplementedError

    def _observe(self, p: np.ndarray, catalogue_row: bool):
        """
        The two observables of an observation-axes vector.

        Parameters
        ----------
        p : numpy.ndarray
            ``(3,)`` observation-axes vector.
        catalogue_row : bool
            Whether the row images a catalogue object rather than the target.

        Returns
        -------
        tuple of float or None
            The two observables, or ``None`` when the object has no image
            point; the row is then NaN and flagged as uncomputable.
        """
        raise NotImplementedError

    def _measurement_frame(self, frame: Frame):
        """
        Frame of the returned measurements.

        Parameters
        ----------
        frame : Frame
            Reference frame passed to :meth:`computed_measurements`.

        Returns
        -------
        Frame
            Frame of the :class:`~scarabaeus.ArrayWFrame` of measurements.
        """
        raise NotImplementedError

    def _to_camera_axes(self, p: np.ndarray, epoch: EpochArray) -> np.ndarray:
        """
        An observation-axes vector expressed in the camera frame, for the
        field-of-view check.

        Parameters
        ----------
        p : numpy.ndarray
            ``(3,)`` vector in the observation axes of ``frame=J2000``.
        epoch : EpochArray
            Single observation epoch.

        Returns
        -------
        numpy.ndarray
            ``(3,)`` vector in the camera frame.
        """
        raise NotImplementedError

    def _axes_state_jacobian(
        self, p: np.ndarray, epoch: EpochArray, frame: Frame
    ) -> np.ndarray | None:
        r"""
        Derivative of the observation-axes vector by the observer's spacecraft
        state through the axes alone.

        The base class's axes do not move with the state: it returns None.

        Parameters
        ----------
        p : numpy.ndarray
            ``(3,)`` observation-axes vector of the row.
        epoch : EpochArray
            Single observation epoch.
        frame : Frame
            Reference frame of the state.

        Returns
        -------
        numpy.ndarray or None
            :math:`\partial\mathbf{p}/\partial[\mathbf{r};\ \mathbf{v}]` at a
            fixed J2000 line of sight, shape ``(3, 6)``, or None when the axes
            do not depend on the state.
        """
        return None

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
        Fill the columns of a state component this class does not handle.

        The base class leaves them at zero.

        Parameters
        ----------
        Hrow : numpy.ndarray
            ``(2, n_state)`` rows being assembled, updated in place.
        comp_name : str
            State component name.
        comp_dim : int
            Its dimension.
        comp_body : Body or None
            Its owner.
        start : int
            Its first column.
        comp_def : list
            Its state-definition entry.
        epoch : EpochArray
            Single observation epoch.
        frame : Frame
            Reference frame of the state.
        p : numpy.ndarray
            ``(3,)`` observation-axes vector of the row.
        H_pos_obs : numpy.ndarray
            ``(2, 3)`` partials with respect to the observer's position.
        H_vel_obs : numpy.ndarray or None
            ``(2, 3)`` partials with respect to the observer's velocity, for a
            star.
        """

    def _imaged_body(self, target: Body) -> Body:
        """
        Body imaged in ``"body"`` mode: ``observed_target`` when one is set,
        else ``target``.

        A filter passes the estimated spacecraft as the target
        (``propagator.primary_body``), which for an optical model is the
        observer, and so does a :class:`~scarabaeus.MeasurementScheduler`
        whose default target is the spacecraft. The configured
        ``observed_target`` takes its place in every call, so the forward
        model, the partials and the visibility all image the same body
        whatever target the caller holds. The partials still map to the
        estimated spacecraft through its observer columns.

        Parameters
        ----------
        target : Body
            Target passed to the call.

        Returns
        -------
        Body
            ``observed_target``, or ``target`` when there is none.

        Raises
        ------
        OpticalMeasurement.SelfImagingError
            If the body is the observer, whose line of sight to itself has no
            direction.
        """
        body = target if self._observed_target is None else self._observed_target
        if self._spice_designator(body) == self._spice_designator(self.instrument):
            raise OpticalMeasurement.SelfImagingError(
                f"'{self.name}' images {getattr(body, 'name', body)!r}, "
                "which is its own observer: the line of sight has no direction "
                "and every row would be NaN. Pass the imaged body (an asteroid, "
                "a beacon) as the target, or once, as the model's "
                "observed_target."
            )
        return body

    # endregion Hooks #
    # ----------------#

    # ----------------#
    # region Methods #
    # ----------------#

    # image-index helpers ---

    def set_image_epochs(self, image_epochs: list | None):
        """
        Enable per-image biases.

        Parameters
        ----------
        image_epochs : list[float or EpochArray] | None
            Ordered list of observation epochs, one per image: TDB seconds
            past J2000, or single epochs in any time system.
            Image index equals the position in the list.
            Pass ``None`` to revert to global-bias mode.
        """
        if image_epochs is None:
            self._epoch_to_image_index = None
        else:
            # Keyed on TDB seconds past J2000, as the epochs looked up (.et)
            self._epoch_to_image_index = {
                float(np.ravel(getattr(t, "et", t))[0]): i for i, t in enumerate(image_epochs)
            }

    def set_image_index(self, mapping: dict | None):
        """Set the epoch-to-image mapping directly.

        Parameters
        ----------
        mapping : dict or None
            ``{epoch_value: image_index}`` mapping used to pick the per-image slot
            of a stacked bias, or ``None`` to clear it. Use
            :meth:`set_image_epochs` to build it from an ordered list of epochs.
        """
        self._epoch_to_image_index = mapping

    # object-id helpers ---

    def _mode_catalogue(self):
        """
        Catalogue of the current mode, or ``None`` in ``"body"`` mode.
        """
        return {
            "landmark": self._landmark_catalogue,
            "celestial": self._celestial_catalogue,
        }.get(self._mode)

    def _observer_camera(self):
        """
        The observer when it is a camera, else ``None``.
        """
        observer = self.instrument
        return observer if hasattr(observer, "get_rotation_to_camera") else None

    def set_object_ids(self, object_ids: list | None):
        """
        Set the catalogue id imaged by each measurement row.

        Parameters
        ----------
        object_ids : list of str or None
            One landmark or celestial object id per row, in epoch order, or
            ``None`` to clear them.

        Raises
        ------
        ValueError
            If ids are given in ``"body"`` mode, or an id is not in the
            catalogue.
        """
        object_ids = OpNavManager.check_object_ids(
            self.name, self._mode, object_ids, self._mode_catalogue()
        )
        self._object_ids = object_ids

    def expand_image_epochs(
        self,
        image_epochs,
        object_ids: list | None = None,
        fov_only: bool | None = None,
    ) -> EpochArray:
        """
        Build one measurement row per imaged object of each image.

        Every image epoch is paired with every candidate object, and a pair
        is dropped when its object is outside the sensor (``fov_only``), or
        hidden or unlit under ``occlusion`` or ``illumination``
        (:meth:`_unobstructed`). The ids of the kept rows are set with
        :meth:`set_object_ids`, so the returned
        epochs can be passed straight to :meth:`computed_measurements`,
        :meth:`write_observed_measurements` or
        :meth:`generate_measurement_dataset`.

        Parameters
        ----------
        image_epochs : EpochArray or sequence of float
            Image epochs; floats are TDB seconds past J2000.
        object_ids : list of str, optional
            Candidate objects. Defaults to the whole catalogue.
        fov_only : bool, optional
            Keep only the objects that project inside the sensor, which needs
            a camera observer. Defaults to ``None``, which keeps them when the
            observer is a camera and every pair otherwise.

        Returns
        -------
        EpochArray
            One TDB epoch per kept (image, object) row, image by image.

        Raises
        ------
        ValueError
            In ``"body"`` mode, when ``fov_only`` is set without a camera
            observer, when no row is kept, or when an occulting body has no
            ``mean_radius``.
        """
        catalogue = self._mode_catalogue()
        if catalogue is None:
            raise ValueError(
                f"{self.name}: expand_image_epochs needs mode='landmark' or "
                "mode='celestial'; in mode='body' each image is one row."
            )
        camera = self._observer_camera()
        if fov_only is None:
            fov_only = camera is not None
        if fov_only and camera is None:
            raise ValueError(
                f"{self.name}: fov_only=True needs a Camera observer to know the "
                "sensor bounds."
            )
        candidates = catalogue.ids if object_ids is None else [str(i) for i in object_ids]
        et_values = np.asarray(
            np.ravel(getattr(image_epochs, "et", image_epochs)), dtype=float
        )

        screened = self._occlusion or self._illumination

        rows_et, rows_ids = [], []
        for epoch in EpochArray(et_values, sys="TDB"):
            for object_id in candidates:
                if fov_only or screened:
                    g = self._row_geometry(None, epoch, J2000, object_id)
                if fov_only and not OpNavManager.in_fov(
                    camera, self._to_camera_axes(g.p, epoch)
                ):
                    continue
                if screened and not self._unobstructed(g, epoch, object_id):
                    continue
                rows_et.append(float(np.ravel(epoch.et)[0]))
                rows_ids.append(object_id)

        if not rows_et:
            raise ValueError(
                f"{self.name}: no {self._mode} object of the candidates is kept "
                "by the visibility checks at any of the image epochs."
            )
        self.set_object_ids(rows_ids)
        return EpochArray(np.array(rows_et), sys="TDB")

    # geometry ---

    @staticmethod
    def _body_keys(body) -> set:
        """
        Identifiers a body is matched by.

        Parameters
        ----------
        body : Body, str or int
            A body, or its SPICE name or id.

        Returns
        -------
        set of str
            The upper-case SPICE id and name of the body, those that are set.
        """
        values = (
            (body,)
            if isinstance(body, (str, int, np.integer))
            else (getattr(body, "spice_id", None), getattr(body, "name", None))
        )
        return {str(value).strip().upper() for value in values if value is not None}

    @staticmethod
    def _grav_parameter(body) -> float:
        """
        Gravitational parameter of a deflecting body.

        Parameters
        ----------
        body : Body
            Deflecting body.

        Returns
        -------
        float
            :math:`\\mu`, km^3/s^2.

        Raises
        ------
        ValueError
            If the body has no ``grav_param``.
        """
        gm = getattr(body, "grav_param", None)
        if gm is None:
            raise ValueError(
                f"Deflecting body {getattr(body, 'name', body)!r} has no grav_param."
            )
        return float(np.ravel(ArrayWUnits.values_in(gm, km**3 / sec**2))[0])

    @staticmethod
    def _mean_radius(body) -> float:
        """
        Radius of an occulting body.

        Parameters
        ----------
        body : Body
            Occulting body.

        Returns
        -------
        float
            Mean radius, km.

        Raises
        ------
        ValueError
            If the body has no ``mean_radius``.
        """
        radius = getattr(body, "mean_radius", None)
        if radius is None:
            raise ValueError(
                f"Occulting body {getattr(body, 'name', body)!r} has no mean_radius."
            )
        return float(np.ravel(ArrayWUnits.values_in(radius, km))[0])

    def _position_of(self, body, epoch: EpochArray) -> np.ndarray:
        """
        J2000 vector from the observer to a body.

        Parameters
        ----------
        body : Body or str
            Body, or its SPICE name.
        epoch : EpochArray
            Single epoch.

        Returns
        -------
        numpy.ndarray
            ``(3,)`` vector, km.
        """
        state = self._relative_state(body, epoch, "J2000").values
        return np.asarray(np.ravel(state), dtype=float)[0:3]

    def _active_deflectors(self, target) -> list:
        """
        Bodies deflecting the light of a row.

        Parameters
        ----------
        target : Body or None
            Body the row images, which does not deflect its own light;
            ``None`` for a star.

        Returns
        -------
        list of tuple
            ``(body, mu)`` for each of ``deflecting_bodies`` other than
            ``target``, :math:`\\mu` in km^3/s^2.

        Raises
        ------
        ValueError
            If a deflecting body has no ``grav_param``.
        """
        keys = set() if target is None else self._body_keys(target)
        return [
            (body, self._grav_parameter(body))
            for body in self._deflecting_bodies
            if not self._body_keys(body) & keys
        ]

    def _source_state(self, body, et: float, offset=None) -> tuple:
        """
        Barycentric J2000 state of the source of a row.

        Parameters
        ----------
        body : Body
            Body imaged, or the body carrying the landmark.
        et : float
            Emission epoch, TDB seconds past J2000.
        offset : numpy.ndarray, optional
            ``(3,)`` body-fixed landmark position :math:`s\\,\\boldsymbol{\\ell}`,
            km. Defaults to ``None``, the body centre.

        Returns
        -------
        state : numpy.ndarray
            ``(6,)`` position and velocity, km and km/s. With ``light_time``
            a landmark's velocity includes the body's rotation.
        rotation : numpy.ndarray or None
            ``(3, 3)`` :math:`R_{bf \\to J2000}` at ``et`` for a landmark, from
            :meth:`LandmarkCatalogue.orientation`; ``None`` for a centre.
        """
        state = np.array(
            np.ravel(
                SpiceManager.get_state(
                    trgt_bdy=getattr(body, "name", body),
                    epoch_time=et,
                    reference_frame="J2000",
                    obsvr_bdy="0",
                ).values
            ),
            dtype=float,
        )
        if offset is None:
            return state, None
        rotation, rotation_rate = self._landmark_catalogue.orientation(
            et, self._state_entries(), rate=self._light_time
        )
        rotation = np.asarray(rotation, dtype=float)
        state[0:3] += rotation @ offset
        if rotation_rate is not None:
            state[3:6] += np.asarray(rotation_rate, dtype=float) @ offset
        return state, rotation

    def _trace_light(
        self,
        et: float,
        tau: float,
        r_o: np.ndarray,
        deflectors: list,
        gamma: float | None,
        x: np.ndarray | None = None,
        u: np.ndarray | None = None,
        J_u: np.ndarray | None = None,
    ) -> "OpticalMeasurement._LightPath":
        """
        Line of sight from a source to the observer, bent by the deflectors.

        Parameters
        ----------
        et : float
            Observation epoch, TDB seconds past J2000.
        tau : float
            Light time, s; zero for a star.
        r_o : numpy.ndarray
            ``(3,)`` barycentric J2000 position of the observer, km.
        deflectors : list of tuple
            ``(body, mu)`` pairs of :meth:`_active_deflectors`.
        gamma : float or None
            PPN :math:`\\gamma`; unused without deflectors.
        x : numpy.ndarray, optional
            ``(6,)`` barycentric J2000 state of a body centre or landmark at
            the emission epoch :math:`t - \\tau`, km and km/s. Defaults to
            ``None``, a star.
        u : numpy.ndarray, optional
            ``(3,)`` astrometric unit direction of a star, given instead of
            ``x``. Defaults to ``None``.
        J_u : numpy.ndarray, optional
            ``(3, 3)`` derivative of ``u`` with respect to the observer's
            position. Defaults to ``None``.

        Returns
        -------
        _LightPath
            The deflected direction, the distance and the light-time
            residual, with their Jacobians.

        Notes
        -----
        The line of sight starts along :math:`\\hat{\\boldsymbol{\\rho}}`,
        :math:`\\boldsymbol{\\rho} = \\mathbf{x}(t - \\tau) -
        \\mathbf{r}_o(t)`, or along :math:`\\hat{\\mathbf{u}}` for a star.
        Deflector :math:`k` is taken at the epoch the light passes it. With
        :math:`\\lambda_k = \\hat{\\boldsymbol{\\rho}} \\cdot
        (\\mathbf{b}_k(t) - \\mathbf{r}_o)` the reach along the line of sight
        of its position at the observation epoch, the light passes the closest
        point of the segment at

        .. math::

            t_k = t - \\tau\\,\\min\\!\\left(\\max\\!\\left(
                \\lambda_k / |\\boldsymbol{\\rho}|, 0\\right), 1\\right)

        and a star's light, with :math:`\\hat{\\mathbf{u}}` in place of
        :math:`\\hat{\\boldsymbol{\\rho}}`, at :math:`t_k = t -
        \\max(\\lambda_k, 0) / c`, the closest approach time of the IERS
        Conventions (2010), Chapter 11, and of SOFA's ``iauLdn``. The
        direction is bent by each deflector in turn
        (:meth:`OpNavManager.deflect`), with :math:`K_k = (1 + \\gamma)\\,
        \\mu_k / c^2`, the observer at :math:`E_k = |\\mathbf{b}_k(t_k) -
        \\mathbf{r}_o|` from it, and the source along :math:`\\mathbf{x} -
        \\mathbf{b}_k(t_k)`, at :math:`R_k`, or along the current direction
        for a star. The light-time residual of a body centre or landmark
        holds the Shapiro delay of every deflector,

        .. math::

            G = |\\boldsymbol{\\rho}| + \\sum_k K_k \\ln\\frac{E_k + R_k +
                |\\boldsymbol{\\rho}|}{E_k + R_k - |\\boldsymbol{\\rho}|}
                - c\\,\\tau

        Every Jacobian is carried forward with respect to the ``_COL_*``
        variables: :math:`\\tau` moves the source along its velocity and the
        passage epochs with it, the deflectors' positions at the observation
        epoch move the passage epochs, and their positions at the passage are
        variables of their own.
        """
        c = self._C_KMPS
        eye = np.eye(3)
        m = self._COL_DEFLECTORS + 6 * len(deflectors)
        J_ro = np.zeros((3, m))
        J_ro[:, self._COL_OBSERVER] = eye
        star = x is None
        if star:
            d = np.asarray(u, dtype=float)
            J_d = np.zeros((3, m))
            J_d[:, self._COL_OBSERVER] = J_u
            dist = J_dist = None
        else:
            # The source moves along its velocity over the light time.
            J_x = np.zeros((3, m))
            J_x[:, self._COL_TAU] = -x[3:6]
            J_x[:, self._COL_SOURCE] = eye
            rho = x[0:3] - r_o
            J_rho = J_x - J_ro
            dist = np.linalg.norm(rho)
            d = rho / dist
            J_dist = d @ J_rho
            J_d = (eye - np.outer(d, d)) / dist @ J_rho
            delay = 0.0
            J_delay = np.zeros(m)
        # The undeflected line of sight places the passages.
        line, J_line = d, J_d

        passages = []
        for k, (deflector, gm) in enumerate(deflectors):
            first = self._COL_DEFLECTORS + 6 * k
            now, passage = slice(first, first + 3), slice(first + 3, first + 6)

            # Passage epoch, from the deflector at the observation epoch.
            Lam = self._source_state(deflector, et)[0][0:3] - r_o
            J_Lam = -J_ro
            J_Lam[:, now] = eye
            lam = line @ Lam
            J_lam = Lam @ J_line + line @ J_Lam
            if star:
                et_k = et - max(lam, 0.0) / c
                J_tk = -J_lam / c if lam > 0.0 else np.zeros(m)
            else:
                f = lam / dist
                if 0.0 < f < 1.0:
                    J_f = (J_lam - f * J_dist) / dist
                else:
                    f = min(max(f, 0.0), 1.0)
                    J_f = np.zeros(m)
                et_k = et - tau * f
                J_tk = -tau * J_f
                J_tk[self._COL_TAU] -= f

            # The deflector at the passage, seen from the observer.
            state_k = self._source_state(deflector, et_k)[0]
            J_b = np.outer(state_k[3:6], J_tk)
            J_b[:, passage] += eye
            rho_d = state_k[0:3] - r_o
            J_rho_d = J_b - J_ro
            E = np.linalg.norm(rho_d)
            e = -rho_d / E
            J_E = -e @ J_rho_d
            J_e = -(eye - np.outer(e, e)) / E @ J_rho_d

            # Source direction from the deflector.
            if star:
                q, J_q = d, J_d
            else:
                to_source = x[0:3] - state_k[0:3]
                J_to_source = J_x - J_b
                R = np.linalg.norm(to_source)
                q = to_source / R
                J_R = q @ J_to_source
                J_q = (eye - np.outer(q, q)) / R @ J_to_source

            K = (1.0 + gamma) * gm / c**2
            d_new, J = OpNavManager.deflect(d, q, e, E, K)
            J_d = J["p"] @ J_d + J["q"] @ J_q + J["e"] @ J_e + np.outer(J["E"], J_E)
            J_d[:, self._COL_GAMMA] += J["K"] * gm / c**2
            d = d_new

            # Shapiro delay, as a path length.
            if not star:
                a = E + R
                den = a**2 - dist**2
                L = np.log((a + dist) / (a - dist))
                J_L = (-2.0 * dist / den) * (J_E + J_R) + (2.0 * a / den) * J_dist
                delay += K * L
                J_delay = J_delay + K * J_L
                J_delay[self._COL_GAMMA] += gm / c**2 * L

            passages.append((deflector, et_k, now, passage))

        if star:
            return self._LightPath(d, J_d, None, None, None, None, tuple(passages))
        J_G = J_dist + J_delay
        J_G[self._COL_TAU] -= c
        return self._LightPath(
            d, J_d, dist, J_dist, dist + delay - c * tau, J_G, tuple(passages)
        )

    def _apparent_row(
        self,
        body: Body,
        epoch: EpochArray,
        frame: Frame,
        object_id,
        Q: np.ndarray,
        S: np.ndarray,
        deflectors: list,
    ) -> "OpticalMeasurement._RowGeometry":
        """
        Geometry of a body centre or landmark under light time, aberration
        and deflection.

        Parameters
        ----------
        body : Body
            Body imaged, or the body carrying the landmark.
        epoch : EpochArray
            Single observation epoch.
        frame : Frame
            Reference frame of the state.
        object_id : str or None
            Landmark id in ``"landmark"`` mode; unused otherwise.
        Q : numpy.ndarray
            ``(3, 3)`` rotation :math:`\\mathbf{Q}` from J2000 to the
            observation axes.
        S : numpy.ndarray
            ``(3, 3)`` derivative :math:`\\mathbf{S}` of a geometric
            observation-axes vector with respect to a state position.
        deflectors : list of tuple
            ``(body, mu)`` pairs of :meth:`_active_deflectors`.

        Returns
        -------
        _RowGeometry
            The row's vector :math:`\\mathbf{p}` and its derivatives.

        Notes
        -----
        With ``light_time`` the light time is the root of the residual
        :math:`G` of :meth:`_trace_light`,

        .. math::

            c\\,\\tau = |\\mathbf{x}(t - \\tau) - \\mathbf{r}_o(t)| + \\sum_k
                K_k \\ln\\frac{E_k + R_k + |\\boldsymbol{\\rho}|}{E_k + R_k -
                |\\boldsymbol{\\rho}|}

        the Newtonian light time and the Shapiro delay of the deflectors,
        solved by Newton's method in the barycentric J2000 frame, from
        :math:`\\tau = 0`, until a step is within the ``"tolerance"`` of
        ``light_time_settings`` or ``"max_iterations"`` steps are taken;
        :math:`\\mathbf{x}` is the source and :math:`\\mathbf{r}_o` the
        observer. Without it :math:`\\tau = 0`, which puts the deflectors at
        the observation epoch too. With :math:`\\boldsymbol{\\rho} =
        \\mathbf{x} - \\mathbf{r}_o` and :math:`\\hat{\\mathbf{n}} =
        \\mathbf{d}/|\\mathbf{d}|` the deflected direction,

        .. math::

            \\mathbf{p} = |\\boldsymbol{\\rho}|\\,\\mathbf{Q}\\,
                \\mathrm{aberrate}(\\hat{\\mathbf{n}}, \\mathbf{v}_o / c)

        with :math:`\\mathbf{v}_o` the observer's barycentric velocity
        (:meth:`OpNavManager.aberrate`), when ``light_time`` is on -- the two
        corrections of SPICE's ``"LT+S"`` -- and :math:`\\mathbf{p} =
        |\\boldsymbol{\\rho}|\\,\\mathbf{Q}\\,\\hat{\\mathbf{n}}` when it is off.

        The derivatives come forward from :meth:`_trace_light`, and
        :math:`\\tau` is eliminated through :math:`\\mathrm{d}\\tau =
        -\\mathrm{d}G / (\\partial G / \\partial \\tau)`. Those with respect
        to the source and observer positions, times
        :math:`\\mathbf{Q}^T\\mathbf{S}`, are ``dp_dtarget`` and
        ``dp_dobserver``, the J2000 source one ``dp_dsource`` of a landmark,
        and those of each deflector's positions fill ``deflections``. With
        ``light_time`` the observer's velocity gets ``dp_dv`` :math:`=
        |\\boldsymbol{\\rho}|\\,\\mathbf{Q} J \\mathbf{Q}^T \\mathbf{S} / c`,
        :math:`J` from :meth:`OpNavManager.aberration_jacobian`.
        """
        c = self._C_KMPS
        settings = self._light_time_settings
        et = float(np.ravel(epoch.et)[0])
        eye = np.eye(3)
        landmarks = self._landmark_catalogue if self._mode == "landmark" else None
        entries = self._state_entries()
        if landmarks is None:
            scale = ell = offset = None
        else:
            scale = landmarks.scale(entries)
            ell = landmarks.position(object_id, entries)
            offset = scale * ell
        gamma = self._gamma_rel() if deflectors else None

        # The observer is minus the solar-system barycentre relative to it.
        ssb = np.asarray(np.ravel(self._relative_state("0", epoch, "J2000").values), dtype=float)
        r_o = -ssb[0:3]

        # Newton light time
        tau = 0.0
        x, R = self._source_state(body, et, offset)
        path = self._trace_light(et, tau, r_o, deflectors, gamma, x=x)
        if self._light_time:
            for _ in range(int(settings["max_iterations"])):
                step = -path.G / path.J_G[self._COL_TAU]
                tau += step
                x, R = self._source_state(body, et - tau, offset)
                path = self._trace_light(et, tau, r_o, deflectors, gamma, x=x)
                if abs(step) <= settings["tolerance"]:
                    break

        # Aberration by the observer's velocity, with the light time.
        norm_d = np.linalg.norm(path.d)
        n = path.d / norm_d
        N_d = (eye - np.outer(n, n)) / norm_d
        QtS = Q.T @ S
        if self._light_time:
            beta = -ssb[3:6] / c
            a_dir = OpNavManager.aberrate(n, beta)
            A_n = OpNavManager.aberration_direction_jacobian(n, beta)
            dp_dv = path.dist * Q @ OpNavManager.aberration_jacobian(n, beta) @ QtS / c
        else:
            a_dir, A_n, dp_dv = n, eye, None
        p = path.dist * (Q @ a_dir)
        J_p = Q @ (np.outer(a_dir, path.J_dist) + path.dist * A_n @ N_d @ path.J_d)
        if self._light_time:
            # G = 0 ties tau to the other variables.
            J_p = J_p - np.outer(J_p[:, self._COL_TAU], path.J_G / path.J_G[self._COL_TAU])

        return self._RowGeometry(
            p,
            S,
            body,
            dp_dtarget=J_p[:, self._COL_SOURCE] @ QtS,
            dp_dobserver=J_p[:, self._COL_OBSERVER] @ QtS,
            dp_dsource=None if landmarks is None else J_p[:, self._COL_SOURCE],
            dp_dv=dp_dv,
            R=R,
            scale=scale,
            ell=ell,
            pole=None if landmarks is None else landmarks.pole_partials(et - tau, entries),
            dp_dgamma=J_p[:, self._COL_GAMMA] if deflectors else None,
            tau=tau,
            rho=x[0:3] - r_o,
            deflections=tuple(
                (deflector, et_k, J_p[:, now] @ QtS, J_p[:, passage] @ QtS)
                for deflector, et_k, now, passage in path.passages
            ),
        )

    def _star_geometry(
        self, object_id, epoch: EpochArray, Q: np.ndarray, S: np.ndarray
    ) -> "OpticalMeasurement._RowGeometry":
        """
        Geometry of a star row.

        Parameters
        ----------
        object_id : str
            Star id in the celestial catalogue.
        epoch : EpochArray
            Single observation epoch.
        Q : numpy.ndarray
            ``(3, 3)`` rotation :math:`\\mathbf{Q}` from J2000 to the
            observation axes.
        S : numpy.ndarray
            ``(3, 3)`` derivative :math:`\\mathbf{S}` of a geometric
            observation-axes vector with respect to a state position.

        Returns
        -------
        _RowGeometry
            The row's unit vector :math:`\\mathbf{p}` and its derivatives.

        Raises
        ------
        ValueError
            If a deflecting body has no ``grav_param``.

        Notes
        -----
        The astrometric direction :math:`\\hat{\\mathbf{u}}` from the
        observer's barycentric position
        (:meth:`CelestialCatalogue.astrometric_direction`) is bent by each
        deflector in turn to :math:`\\mathbf{d}`, the deflector taken at the
        epoch the star's light passes it (:meth:`_trace_light`), and
        aberrated:

        .. math::

            \\mathbf{p} = \\mathbf{Q}\\,\\mathrm{aberrate}(\\hat{\\mathbf{n}},
                \\mathbf{v}/c), \\qquad \\hat{\\mathbf{n}} =
                \\mathbf{d}/|\\mathbf{d}|

        so :math:`\\partial\\mathbf{p}/\\partial\\mathbf{v} = \\mathbf{Q} J
        \\mathbf{Q}^T \\mathbf{S} / c`: :math:`J` from
        :meth:`OpNavManager.aberration_jacobian` acts on the J2000 velocity,
        and :math:`\\mathbf{Q}^T \\mathbf{S}` takes a state vector to J2000.
        The observer's position moves the parallax and the deflection, and
        each deflector's positions the deflection, through
        :meth:`OpNavManager.aberration_direction_jacobian`.
        """
        c = self._C_KMPS
        eye = np.eye(3)
        et = float(np.ravel(epoch.et)[0])
        # The observer state is minus the solar-system barycentre relative to
        # it.
        ssb = np.asarray(np.ravel(self._relative_state("0", epoch, "J2000").values), dtype=float)
        r_o = -ssb[0:3]
        beta = -ssb[3:6] / c
        u_hat, J_u = self._celestial_catalogue.astrometric_direction(object_id, epoch, r_o)
        deflectors = self._active_deflectors(None)
        gamma = self._gamma_rel() if deflectors else None
        path = self._trace_light(et, 0.0, r_o, deflectors, gamma, u=u_hat, J_u=J_u)

        norm_d = np.linalg.norm(path.d)
        n = path.d / norm_d
        N_d = (eye - np.outer(n, n)) / norm_d
        QtS = Q.T @ S
        p = Q @ OpNavManager.aberrate(n, beta)
        J_p = Q @ OpNavManager.aberration_direction_jacobian(n, beta) @ N_d @ path.J_d
        return self._RowGeometry(
            p,
            S,
            dp_dobserver=J_p[:, self._COL_OBSERVER] @ QtS,
            dp_dv=Q @ OpNavManager.aberration_jacobian(n, beta) @ QtS / c,
            dp_dgamma=J_p[:, self._COL_GAMMA] if deflectors else None,
            rho=n,
            deflections=tuple(
                (deflector, et_k, J_p[:, now] @ QtS, J_p[:, passage] @ QtS)
                for deflector, et_k, now, passage in path.passages
            ),
        )

    def _row_geometry(
        self, target: Body, epoch: EpochArray, frame: Frame, object_id=None
    ) -> "OpticalMeasurement._RowGeometry":
        """
        Geometry of one row, in the current mode.

        Parameters
        ----------
        target : Body
            Body imaged in ``"body"`` mode, through :meth:`_imaged_body`;
            unused otherwise.
        epoch : EpochArray
            Single observation epoch.
        frame : Frame
            Reference frame of the state.
        object_id : str, optional
            Landmark or celestial object id in the catalogue modes.

        Returns
        -------
        _RowGeometry
            The row's vector :math:`\\mathbf{p}` and its derivatives.

        Raises
        ------
        ValueError
            If a deflecting body has no ``grav_param``.
        OpticalMeasurement.SelfImagingError
            If the body imaged in ``"body"`` mode is the observer.

        Notes
        -----
        Geometrically a body centre is at :meth:`_centre_vector`, and a
        landmark at :math:`\\mathbf{p} = \\mathbf{p}_{body} + \\mathbf{Q}
        R_{bf}\\, s\\,\\boldsymbol{\\ell}`, with the landmark, scale and pole
        from the current state when it holds them
        (:meth:`LandmarkCatalogue.orientation`). With ``light_time``, or a
        deflecting body other than the one imaged, the row comes from
        :meth:`_apparent_row` instead, which also aberrates it with
        ``light_time``; a star always comes from :meth:`_star_geometry`.
        """
        S = self._state_rotation(epoch, frame)
        landmarks = self._landmark_catalogue
        celestial = self._celestial_catalogue
        if self._mode == "celestial" and celestial.is_star(object_id):
            return self._star_geometry(object_id, epoch, self._inertial_rotation(epoch, frame), S)
        if self._mode == "body":
            body = self._imaged_body(target)
        elif self._mode == "landmark":
            body = landmarks.body
        else:
            body = celestial.body(object_id)

        deflectors = self._active_deflectors(body)
        if self._light_time or deflectors:
            return self._apparent_row(
                body, epoch, frame, object_id, self._inertial_rotation(epoch, frame), S, deflectors
            )

        if self._mode != "landmark":
            p = self._centre_vector(body, epoch, frame)
            return self._RowGeometry(p, S, body, dp_dtarget=S, dp_dobserver=-S)

        Q = self._inertial_rotation(epoch, frame)
        entries = self._state_entries()
        R = np.asarray(landmarks.orientation(epoch, entries)[0], dtype=float)
        QR = Q @ R
        scale = landmarks.scale(entries)
        ell = landmarks.position(object_id, entries)
        p = self._centre_vector(body, epoch, frame) + QR @ (scale * ell)
        return self._RowGeometry(
            p,
            S,
            body,
            dp_dtarget=S,
            dp_dobserver=-S,
            dp_dsource=Q,
            R=R,
            scale=scale,
            ell=ell,
            pole=landmarks.pole_partials(epoch, entries),
            rho=Q.T @ p,
        )

    def _line_clears(
        self,
        origin: np.ndarray,
        offset: np.ndarray,
        et: float,
        tau: float,
        skip_keys: set,
        ray: bool = False,
    ) -> bool:
        """
        Whether a line of sight clears every occulting body.

        Parameters
        ----------
        origin : numpy.ndarray
            ``(3,)`` barycentric J2000 end of the line the light reaches at
            ``et``, km.
        offset : numpy.ndarray
            ``(3,)`` vector from ``origin`` to the light's source, or the
            direction a ray comes from, km.
        et : float
            Epoch the light reaches ``origin``, TDB seconds past J2000.
        tau : float
            Light time along the segment, s; unused for a ray.
        skip_keys : set of str
            Identifiers (:meth:`_body_keys`) of the bodies not tested.
        ray : bool, optional
            Test a half-line rather than a segment. Defaults to ``False``.

        Returns
        -------
        bool
            ``True`` when no tested body blocks the line.

        Raises
        ------
        ValueError
            If an occulting body has no ``mean_radius``.

        Notes
        -----
        Each body is taken at the epoch the light passes it, as a deflector is
        in :meth:`_trace_light`: with :math:`\\lambda` the reach along the
        line of its position at ``et``, at :math:`t - \\tau\\,\\min(\\max(
        \\lambda / |\\mathrm{offset}|, 0), 1)` on a segment and at :math:`t -
        \\max(\\lambda, 0) / c` on a ray.
        """
        c = self._C_KMPS
        length = np.linalg.norm(offset)
        direction = offset / length
        for body in self._occulting_bodies:
            if self._body_keys(body) & skip_keys:
                continue
            now = self._source_state(body, et)[0][0:3]
            lam = direction @ (now - origin)
            if ray:
                et_k = et - max(lam, 0.0) / c
            else:
                et_k = et - tau * min(max(lam / length, 0.0), 1.0)
            centre = now if et_k == et else self._source_state(body, et_k)[0][0:3]
            if not OpNavManager.clears_sphere(
                origin, offset, centre, self._mean_radius(body), ray
            ):
                return False
        return True

    def _sun_light_time(self, point: np.ndarray, et: float) -> float:
        """
        Newtonian light time from the Sun to a point.

        Parameters
        ----------
        point : numpy.ndarray
            ``(3,)`` barycentric J2000 position, km.
        et : float
            Epoch the light reaches ``point``, TDB seconds past J2000.

        Returns
        -------
        float
            Light time :math:`\\tau_\\odot`, s.

        Notes
        -----
        Newton's method on :math:`c\\,\\tau_\\odot = |\\mathbf{x} -
        \\mathbf{r}_\\odot(t - \\tau_\\odot)|` from :math:`\\tau_\\odot = 0`,
        with the ``light_time_settings`` of the row's light time.
        """
        c = self._C_KMPS
        settings = self._light_time_settings
        tau = 0.0
        for _ in range(int(settings["max_iterations"])):
            sun = self._source_state("SUN", et - tau)[0]
            D = point - sun[0:3]
            dist = np.linalg.norm(D)
            step = (dist - c * tau) / (c - (D / dist) @ sun[3:6])
            tau += step
            if abs(step) <= settings["tolerance"]:
                break
        return tau

    def _unobstructed(
        self, g: "OpticalMeasurement._RowGeometry", epoch: EpochArray, object_id=None
    ) -> bool:
        """
        Whether a row's object is in view and lit, as far as ``occlusion``
        and ``illumination`` check.

        Parameters
        ----------
        g : _RowGeometry
            The row's geometry, from :meth:`_row_geometry` with
            ``frame=J2000``.
        epoch : EpochArray
            Single observation epoch.
        object_id : str, optional
            Landmark or celestial object id in the catalogue modes.

        Returns
        -------
        bool
            ``False`` when a check that is on fails.

        Raises
        ------
        ValueError
            If an occulting body has no ``mean_radius``.

        Notes
        -----
        With ``occlusion`` a landmark must face the observer,
        :math:`\\hat{\\mathbf{n}}\\cdot\\boldsymbol{\\rho} < 0` with
        :math:`\\hat{\\mathbf{n}}` its normal
        (:meth:`LandmarkCatalogue.normal`), and the line of sight -- the
        segment to a body or landmark, the ray to a star -- must clear every
        occulting body other than the one imaged. With ``illumination`` a
        landmark must face the Sun, and the segment from the object to the
        Sun must clear every occulting body other than the one imaged and the
        Sun; a star and the Sun are always lit. :math:`\\boldsymbol{\\rho}`
        is the J2000 vector of the row, at the emission epoch :math:`t_e = t
        - \\tau` with ``light_time``. The Sun is taken at :math:`t_e -
        \\tau_\\odot`, with :math:`\\tau_\\odot` its Newtonian light time to
        the object (:meth:`_sun_light_time`) with ``light_time`` and zero
        without, and each occulting body when the light passes it
        (:meth:`_line_clears`), as a sphere of its ``mean_radius``
        (:meth:`OpNavManager.clears_sphere`).
        """
        star = g.target is None
        keys = set() if star else self._body_keys(g.target)
        et = float(np.ravel(epoch.et)[0])
        # The observer is minus the solar-system barycentre relative to it.
        r_o = -np.asarray(
            np.ravel(self._relative_state("0", epoch, "J2000").values), dtype=float
        )[0:3]
        # A geometric body centre carries no J2000 vector of its own.
        rho = self._position_of(g.target, epoch) if g.rho is None else g.rho
        normal = None
        if self._mode == "landmark":
            normal = g.R @ self._landmark_catalogue.normal(object_id, self._state_entries())

        if self._occlusion:
            if normal is not None and normal @ rho >= 0.0:
                return False
            if not self._line_clears(r_o, rho, et, g.tau, keys, ray=star):
                return False

        sun_keys = {"SUN", "10"}
        if self._illumination and not star and not keys & sun_keys:
            source = r_o + rho
            et_e = et - g.tau
            tau_sun = self._sun_light_time(source, et_e) if self._light_time else 0.0
            to_sun = self._source_state("SUN", et_e - tau_sun)[0][0:3] - source
            if normal is not None and normal @ to_sun <= 0.0:
                return False
            if not self._line_clears(source, to_sun, et_e, tau_sun, keys | sun_keys):
                return False
        return True

    # measurement file and visibility ---

    def observed_measurements(
        self,
        file_name,
        meas_name: str = "meas_sim",
        units=None,
        frame: Frame = J2000,
        image_epochs: list | None = None,
    ):
        """
        Load optical measurements from a .json file.

        Parameters
        ----------
        file_name : str
            Name of the .json file holding the measurements.
        meas_name : str, optional
            Key of the measurement block to read. Defaults to ``'meas_sim'``.
        units : Units, optional
            Units to interpret the stored values in. Defaults to ``None``.
        frame : Frame, optional
            Reference frame the loaded measurements are expressed in. Defaults
            to ``J2000``.
        image_epochs : list of float, optional
            Ordered list of observation epoch values, one per image. Must be
            provided when the state vector contains a stacked bias entry
            (dimension > 2). Defaults to ``None``.

        Returns
        -------
        ObsData
            The observation tuple returned by
            :meth:`Measurement.observed_measurements`.
        """
        result = super().observed_measurements(file_name, meas_name, units, frame)
        if image_epochs is not None:
            self.set_image_epochs(image_epochs)
        return result

    def _read_aux(self, trk_data, meas_name, **read_kwargs):
        """
        Read the ``object_id`` column of a catalogue-mode file.

        The ids are installed as the model's :attr:`object_ids` here: they
        are not tracking auxiliary data (:attr:`Measurement.aux`), so nothing
        is returned for :meth:`Measurement.observed_measurements` to install.

        Parameters
        ----------
        trk_data : dict
            The loaded measurement file.
        meas_name : str
            Key of the measurement block.
        **read_kwargs
            Ignored.

        Returns
        -------
        None
            Optical models carry no tracking auxiliary data.

        Raises
        ------
        ValueError
            If the column does not match the mode, or an id is not in the
            catalogue.
        """
        object_ids = OpNavManager.check_object_ids(
            self.name,
            self._mode,
            OpNavManager.read_object_ids(self.name, self._mode, trk_data, meas_name),
            self._mode_catalogue(),
        )
        # Kept on None, as a file of a type that carries no ids leaves the
        # ones set on the model alone.
        if object_ids is not None:
            self._object_ids = object_ids
        return None

    def _write_aux_data(self, dict_DB, dict_meas, rows=None):
        """
        Write the ``object_id`` column in the catalogue modes.

        Parameters
        ----------
        dict_DB : dict
            The whole file being written; unused.
        dict_meas : dict
            Its measurement block, updated in place.
        rows : numpy.ndarray of int, optional
            Which of the epochs the model was evaluated at the block holds,
            when it holds only some (one pass of a file per pass): the ids of
            those rows are written. None for all of them. Ids that do not
            cover the rows are written whole, and the caller's length check
            reports the mismatch.
        """
        if self._mode != "body":
            ids = list(self.object_ids or [])
            if rows is not None and len(ids) > max(rows, default=-1):
                ids = [ids[i] for i in rows]
            dict_meas["object_id"] = ids

    def _compute_visibility_mask(self, target: Body, epoch_array: EpochArray, elevation_mask=10.0):
        """
        Mark the rows whose object the observer can see.

        In ``"body"`` mode this is :meth:`Measurement._compute_visibility_mask`
        of the body :meth:`_imaged_body` returns.
        In the catalogue modes a camera observer checks each row for its own
        object. Any other observer checks the body of each row as the base
        class does -- the landmark body, or a celestial body entry -- and
        takes a star as always visible. With ``occlusion`` or
        ``illumination`` a row is also dropped when its object is hidden or
        unlit (:meth:`_unobstructed`), in every mode. In the catalogue modes
        :attr:`object_ids` is trimmed to the visible rows, as
        :meth:`write_observed_measurements` keeps only those epochs.

        Parameters
        ----------
        target : Body
            Body imaged in ``"body"`` mode; unused otherwise.
        epoch_array : EpochArray
            Epochs to check, one per row.
        elevation_mask : ArrayWUnits or float, optional
            Minimum elevation for a ground-station observer. Defaults to
            ``10.0``.

        Returns
        -------
        numpy.ndarray of bool or None
            True at each visible row, or None when there is no check.

        Raises
        ------
        ValueError
            If an occulting body has no ``mean_radius``.
        OpticalMeasurement.SelfImagingError
            If the body imaged in ``"body"`` mode is the observer.
        """
        if self._mode == "body":
            ids = None
            mask = super()._compute_visibility_mask(
                self._imaged_body(target), epoch_array, elevation_mask
            )
        else:
            ids = OpNavManager.resolve_object_ids(
                self.name, self._mode, self.object_ids, epoch_array.size
            )
            mask = self._catalogue_visibility_mask(target, epoch_array, ids, elevation_mask)

        if self._occlusion or self._illumination:
            clear = np.array(
                [
                    self._unobstructed(
                        self._row_geometry(target, epoch, J2000, None if ids is None else ids[i]),
                        epoch,
                        None if ids is None else ids[i],
                    )
                    for i, epoch in enumerate(epoch_array)
                ],
                dtype=bool,
            )
            mask = clear if mask is None else np.asarray(mask, dtype=bool) & clear
        if ids is not None and mask is not None:
            self.set_object_ids([oid for oid, keep in zip(ids, mask) if keep])
        return mask

    def _catalogue_visibility_mask(
        self, target: Body, epoch_array: EpochArray, ids: list, elevation_mask
    ):
        """
        Field-of-view or base-class visibility of the catalogue-mode rows.

        Parameters
        ----------
        target : Body
            Unused in the catalogue modes.
        epoch_array : EpochArray
            Epochs to check, one per row.
        ids : list of str
            Object id of each row.
        elevation_mask : ArrayWUnits or float
            Minimum elevation for a ground-station observer.

        Returns
        -------
        numpy.ndarray of bool or None
            True at each visible row, or None when there is no check.
        """
        camera = self._observer_camera()
        if camera is not None:
            mask = np.array(
                [
                    OpNavManager.in_fov(
                        camera,
                        self._to_camera_axes(
                            self._row_geometry(target, epoch, J2000, ids[i]).p, epoch
                        ),
                    )
                    for i, epoch in enumerate(epoch_array)
                ],
                dtype=bool,
            )
        else:
            # Group the rows by the body they image, so each body is checked
            # once over its own epochs.
            groups = {}
            for i, object_id in enumerate(ids):
                if self._mode == "landmark":
                    body = self._landmark_catalogue.body
                elif self._celestial_catalogue.is_star(object_id):
                    continue
                else:
                    body = self._celestial_catalogue.body(object_id)
                groups.setdefault(id(body), (body, []))[1].append(i)

            et_values = np.asarray(np.ravel(epoch_array.et), dtype=float)
            mask = np.ones(len(ids), dtype=bool)
            checked = False
            for body, rows in groups.values():
                body_mask = super()._compute_visibility_mask(
                    body, EpochArray(et_values[rows], sys="TDB"), elevation_mask
                )
                if body_mask is not None:
                    mask[rows] = np.asarray(body_mask, dtype=bool)
                    checked = True
            if not checked:
                mask = None
        return mask

    # forward model ---

    def computed_measurements(
        self,
        target: Body,
        epoch_array: EpochArray = None,
        epoch_start: EpochArray = None,
        epoch_end: EpochArray = None,
        tstep: float = 1.0,
        frame: Frame = J2000,
        noisy: bool = False,
        image_epochs: list | None = None,
        object_ids: list | None = None,
    ) -> ArrayWFrame:
        """
        Compute the two observables of each row.

        Parameters
        ----------
        target : Body
            The target body imaged in ``"body"`` mode (see
            :meth:`_imaged_body`). Unused in the catalogue modes, where the
            imaged object comes from the catalogue.
        epoch_array : EpochArray, optional
            Epochs at which the measurements are computed. Overrides
            *epoch_start*, *epoch_end* and *tstep* when given. Defaults to
            ``None``.
        epoch_start : EpochArray, optional
            Start epoch when building the array internally. Defaults to ``None``.
        epoch_end : EpochArray, optional
            End epoch when building the array internally. Defaults to ``None``.
        tstep : float, optional
            Time step [s] when building the array internally. Defaults to ``1``.
        frame : Frame, optional
            Reference frame for the computation. Defaults to ``J2000``.
        noisy : bool, optional
            When ``True``, adds Gaussian noise scaled by ``sigma``. Defaults to
            ``False``.
        image_epochs : list of float, optional
            Ordered list of observation epoch values, one per image, passed to
            :meth:`set_image_epochs` first. Needed when the bias is stacked per
            image. Defaults to ``None``.
        object_ids : list of str, optional
            Landmark or celestial object id of each row, passed to
            :meth:`set_object_ids` first. Defaults to ``None``, which keeps the
            ids already set.

        Returns
        -------
        t1, t2, t3, meas : tuple
            Four values, per the contract in
            :meth:`~scarabaeus.Measurement.computed_measurements`.

            ``t2`` and ``t3`` are the observation epoch. ``t1`` is the epoch
            the imaged light left its object: the observation epoch minus the
            row's light time with ``light_time``, otherwise the observation
            epoch itself (and for a star, which has no light time). The
            estimator reads ``t1`` when detrending residuals and matches
            measurements on ``t2``.

            ``meas`` is the computed observable as an ``ArrayWFrame``.

        Raises
        ------
        ValueError
            If neither *epoch_array* nor both *epoch_start* and *epoch_end* are
            provided, or, in a catalogue mode, if there is not one object id
            per epoch.
        RuntimeError
            If the per-epoch measurements do not share one unit.
        MissingImageIndexError
            If the bias holds one pair per image (more than two elements) and
            no epoch-to-image mapping is set.
        ValueError
            If a deflecting body has no ``grav_param``.
        OpticalMeasurement.SelfImagingError
            If the body imaged in ``"body"`` mode is the observer.
        """
        if image_epochs is not None:
            self.set_image_epochs(image_epochs)
        if object_ids is not None:
            self.set_object_ids(object_ids)

        ## Input check
        epoch_array = Measurement._resolve_epoch_array(
            epoch_array, epoch_start, epoch_end, tstep
        )
        ids = OpNavManager.resolve_object_ids(
            self.name, self._mode, self.object_ids, epoch_array.size
        )

        # Extract full bias vector once (dim=2 global, dim=2*n_images stacked per-image).
        _bias_full = self._extract_bias(self._BIAS_COMPONENT, self._MEAS_UNITS)
        if (
            _bias_full is not None
            and _bias_full.values.size > 2
            and self._epoch_to_image_index is None
        ):
            raise type(self).MissingImageIndexError(
                f"The {self._BIAS_LABEL} bias has {_bias_full.values.size} elements, "
                f"so it holds one {self._BIAS_PAIR} bias per image, but no "
                "epoch-to-image mapping is set and the bias of each epoch is "
                "undefined. Call set_image_epochs() (or pass image_epochs=) first."
            )

        meas_list = []
        taus = []
        for i, epoch in enumerate(epoch_array):
            # A single bias pair is global: it applies to every image.
            if (
                self._epoch_to_image_index is not None
                and _bias_full is not None
                and _bias_full.values.size > 2
            ):
                _iidx = self._epoch_to_image_index.get(float(epoch.et))
                _bvals = _bias_full.values.ravel()
                if _iidx is not None and 2 * _iidx + 1 < len(_bvals):
                    bias_awu = ArrayWUnits(
                        _bvals[2 * _iidx : 2 * (_iidx + 1)], _bias_full.units
                    )
                else:
                    bias_awu = None
            else:
                bias_awu = _bias_full

            g = self._row_geometry(target, epoch, frame, None if ids is None else ids[i])
            taus.append(g.tau)
            observed = self._observe(g.p, ids is not None)
            if observed is None:
                # Behind the camera: the object has no image point.
                if not hasattr(self, "_uncomputable_indices"):
                    self._uncomputable_indices = []
                self._uncomputable_indices.append(i)
                observed = (np.nan, np.nan)
            first, second = observed

            # Apply the bias pair
            if bias_awu is not None:
                if self._MEAS_UNITS is None:
                    b = bias_awu.values.ravel()
                else:
                    b = np.ravel(ArrayWUnits.values_in(bias_awu, self._MEAS_UNITS))
                first = first + b[0]
                second = second + b[1]

            first_meas = ArrayWUnits(first, self._MEAS_UNITS)
            second_meas = ArrayWUnits(second, self._MEAS_UNITS)

            # Noise (independent on the two components)
            if noisy:
                noise = self._measurement_noise(self._MEAS_UNITS, 2)
                first_meas += ArrayWUnits(noise[:1], self._MEAS_UNITS)
                second_meas += ArrayWUnits(noise[1:], self._MEAS_UNITS)

            meas_list.append((first_meas, second_meas))

        ## Pack output measurement as an AWF.
        # Ravel each epoch's two components to a flat (n_components,) row so the
        # stack is exactly (n_epochs, n_components). Without this, when SpiceManager
        # returns length-1-array components the per-epoch values come out (2, 1)
        # and the stack becomes 3-D (n_epochs, 2, 1); generate_measurement_dataset
        # then splits it into datasets whose `computed` stays 2-D while `observed`
        # is scalar, which later blows up the combined block.
        values_array = np.array(
            [
                np.concatenate((np.ravel(first.values), np.ravel(second.values)))
                for first, second in meas_list
            ]
        )
        units_names = {
            getattr(component.units, "name", component.units)
            for pair in meas_list
            for component in pair
        }
        if len(units_names) != 1:
            raise RuntimeError("multiple units are extracted from the measurements.")

        meas_AWF = ArrayWFrame(
            values_array, meas_list[0][0].units, self._measurement_frame(frame)
        )

        # One-way observable: the light leaves the object at t1 and reaches
        # the observer at t2 = t3, the observation epoch. See
        # Measurement.computed_measurements for the contract.
        if self._light_time:
            t1 = EpochArray(
                np.asarray(np.ravel(epoch_array.et), dtype=float) - np.array(taus), sys="TDB"
            )
        else:
            t1 = epoch_array
        t2 = epoch_array
        t3 = epoch_array

        return t1, t2, t3, meas_AWF

    # partials ---

    @staticmethod
    def _component_matches(key: str, comp_name: str) -> bool:
        """
        Whether a state component name is of a state-dictionary kind.

        Parameters
        ----------
        key : str
            Kind in :meth:`StateDefinition._generate_allowed_state_dictionary`,
            e.g. ``"cam_focal_length"``.
        comp_name : str
            State component name.

        Returns
        -------
        bool
            True when ``comp_name`` matches the pattern of ``key``.
        """
        state_allowed = StateDefinition._generate_allowed_state_dictionary()
        return key in state_allowed and bool(state_allowed[key][2].match(comp_name))

    def compute_partials(
        self,
        target: Body,
        epoch_array: EpochArray,
        frame: Frame = J2000,
    ) -> list:
        """
        Stack the partials of every row.

        In the catalogue modes each row is evaluated for its own object id.

        Parameters
        ----------
        target : Body
            The body imaged in ``"body"`` mode.
        epoch_array : EpochArray
            The epochs, one per row.
        frame : Frame, optional
            Reference frame of the state. Defaults to ``J2000``.

        Returns
        -------
        list
            One pair of rows per epoch.

        Raises
        ------
        ValueError
            In a catalogue mode, if there is not one object id per epoch.
        """
        ids = OpNavManager.resolve_object_ids(
            self.name, self._mode, self.object_ids, epoch_array.size
        )
        _partials = []
        update, close = Measurement._progress_monitor(
            num_total=epoch_array.size, desc="Partials"
        )
        for i, epoch in enumerate(epoch_array):
            self._use_leg_state_definition(epoch)
            _partials.append(
                self._partials(
                    target, epoch, frame, object_id=None if ids is None else ids[i]
                )
            )
            update(i)
        close()
        return _partials

    def _partials(
        self,
        target: Body,
        epoch: EpochArray,
        frame: Frame = J2000,
        object_id: str | None = None,
    ) -> list:
        """
        Assemble the two rows of the global H-tilde.

        Parameters
        ----------
        target : Body
            The body imaged in ``"body"`` mode.
        epoch : EpochArray
            Single epoch at which the partials are evaluated.
        frame : Frame, optional
            Reference frame of the state. Defaults to ``J2000``.
        object_id : str, optional
            Landmark or celestial object imaged by the row, in the catalogue
            modes.

        Returns
        -------
        list
            Two rows, each a list of floats as long as the state. Without a
            ``state_definition`` each row holds the target position and
            velocity partials only.

        Raises
        ------
        MissingImageIndexError
            If the state holds a stacked per-image bias (dimension > 2) and no
            epoch-to-image mapping is set.
        ValueError
            For a star without a ``state_definition``, or if a deflecting body
            has no ``grav_param``.
        Measurement.MissingTrajectoryError
            If a state position is read at another epoch than the
            observation's and no trajectory is attached.

        Notes
        -----
        Geometrically the vector is :math:`\\mathbf{p} =
        \\mathbf{S}(\\mathbf{r}_{target} - \\mathbf{r}_{observer})`, so the
        imaged body's position enters with :math:`+H\\mathbf{S}` and the
        observer's with :math:`-H\\mathbf{S}`. With ``light_time`` or
        ``deflecting_bodies`` they get :math:`H` times the derivatives of
        :meth:`_apparent_row` instead. Each state body among the row's
        deflectors gets those of its position at the observation epoch, which
        sets the passage epoch, and at the passage. A position read at another
        epoch than the observation's -- the imaged body's at the emission
        epoch, a deflector's at the passage -- is carried to the observation
        epoch by the trajectory STMs (:meth:`_map_position_partial`), which
        fill the velocity columns too; there is no free-flight fallback. The
        observer's velocity gets :math:`H\\,\\partial\\mathbf{p}/
        \\partial\\mathbf{v}`, the derivative of the aberrated direction, for
        a star and, with ``light_time``, for a body centre or landmark; every
        other velocity column is zero but for the STMs. A star row moves with
        the observer's position only through the parallax and the deflection
        (:meth:`_star_geometry`). The observer's bias gets the identity when
        it is global, or ones in the two columns of the current image when it
        is stacked.

        A camera mounted off the center of mass of a ``"nadirPointingSun"``
        spacecraft sits at :math:`\\mathbf{r}_{cam} = \\mathbf{r} +
        C(\\mathbf{r}, \\mathbf{v})\\,\\mathbf{m}_b`, whose attitude follows the
        state, so with :math:`[J_r\\ J_v]`
        (:meth:`Measurement._camera_lever_arm_jacobian`) the observer's
        position gets :math:`H_r\\,(I + J_r)` and its velocity gains
        :math:`H_r\\,J_v`, :math:`H_r` the derivative by the optical center.
        The state dependence of the lever-arm velocity
        :math:`\\dot{C}\\,\\mathbf{m}_b` inside the aberration is not
        differentiated: that velocity bends the line of sight by only
        :math:`|\\dot{C}\\,\\mathbf{m}_b|/c` rad.

        Axes that turn with the observer's state move the measurement at a
        fixed line of sight, :math:`\\mathbf{p} = \\mathbf{S}(\\mathbf{q})\\,
        \\mathbf{u}`: a camera with a :attr:`Camera.mounting_rotation
        <scarabaeus.Camera.mounting_rotation>` on a ``"nadirPointingSun"``
        spacecraft points along :math:`R_{cb}\\,C^T(\\mathbf{r}, \\mathbf{v})`.
        The observer's position and velocity then gain :math:`H\\,
        (\\partial\\mathbf{S}/\\partial\\mathbf{q})\\,\\mathbf{u}`
        (:meth:`_axes_state_jacobian`), with :math:`\\mathbf{u}` the J2000
        line of sight the row was built from.

        In ``"landmark"`` mode the imaged body is the catalogue's body. With
        :math:`\\mathbf{T}` the derivative of :math:`\\mathbf{p}` with respect
        to the J2000 source position -- :math:`\\mathbf{Q}` geometrically --
        the row's ``landmark_<id>`` gets :math:`s\\,H \\mathbf{T} R_{bf}`,
        ``landmark_scale`` gets :math:`H \\mathbf{T} R_{bf}\\,
        \\boldsymbol{\\ell}`, and each ``pole_*`` entry of the body gets
        :math:`H \\mathbf{T}\\,(\\partial R_{bf} / \\partial a)\\,s\\,
        \\boldsymbol{\\ell}` (:meth:`LandmarkCatalogue.pole_partials`), at
        the emission epoch; other landmarks get zeros. In ``"celestial"`` mode
        a body entry is imaged as in ``"body"`` mode, its position and
        velocity being those of the state entries the catalogue body owns.
        ``gamma_rel`` gets :math:`H\\,\\partial\\mathbf{p}/\\partial\\gamma`
        when a body deflects the row, else zero. The subclass fills its own
        components in :meth:`_extra_partial`; every other component gets
        zeros.
        """
        g = self._row_geometry(target, epoch, frame, object_id)
        H = self._direction_jacobian(g.p)  # (2, 3)
        H_target = np.zeros((2, 3), dtype=float) if g.dp_dtarget is None else H @ g.dp_dtarget
        H_pos_obs = H @ g.dp_dobserver
        H_vel_obs = None if g.dp_dv is None else H @ g.dp_dv
        et = float(np.ravel(epoch.et)[0])

        # Observer columns by the spacecraft state. A camera mounted off the
        # center of mass of a nadirPointingSun spacecraft turns with that
        # state, r_cam = r + C(r, v) m_b, so dp/dr = H_r (I + J_r) and
        # dp/dv = H_v + H_r J_v. The mounting partial and _extra_partial keep
        # H_r, the derivative by the optical center itself.
        H_pos_sc, H_vel_sc = H_pos_obs, H_vel_obs
        lever_jacobian = self._camera_lever_arm_jacobian(self.instrument, et, frame)
        if lever_jacobian is not None:
            H_pos_sc = H_pos_obs + H_pos_obs @ lever_jacobian[:, 0:3]
            H_vel_sc = (np.zeros((2, 3)) if H_vel_obs is None else H_vel_obs) \
                + H_pos_obs @ lever_jacobian[:, 3:6]
        # Axes that turn with the spacecraft: a camera with a mounting rotation
        # on a nadirPointingSun spacecraft points along R_cb C^T(r, v), so at
        # the fixed line of sight the vector moves by (dS/dq) u and both
        # observer blocks gain H (dS/dq) u.
        axes_jacobian = self._axes_state_jacobian(g.p, epoch, frame)
        if axes_jacobian is not None:
            H_pos_sc = H_pos_sc + H @ axes_jacobian[:, 0:3]
            H_vel_sc = (np.zeros((2, 3)) if H_vel_sc is None else H_vel_sc) \
                + H @ axes_jacobian[:, 3:6]

        # Legacy: no state_definition  -> assume target pos + vel only
        if self._state_definition is None:
            if g.target is None:
                raise ValueError(
                    f"{self.name}: mode='celestial' entry '{object_id}' is a star, "
                    "which depends on the observer state only, which the legacy "
                    "target position/velocity row cannot hold; pass a "
                    "state_definition."
                )
            Hrow = np.zeros((2, 6))
            self._map_position_partial(Hrow, H_target, et - g.tau, 0, et)
            return [Hrow[0].tolist(), Hrow[1].tolist()]

        state_allowed = StateDefinition._generate_allowed_state_dictionary()
        observer_sid = getattr(self.instrument, "spice_id", None)
        target_sid = getattr(g.target, "spice_id", None)
        landmarks = self._landmark_catalogue if self._mode == "landmark" else None
        celestial = self._celestial_catalogue if self._mode == "celestial" else None

        # Column layout of the estimated state, so each component writes into
        # its own slice instead of the row being assembled by appending.
        n_state, components = self._state_layout()
        Hrow = np.zeros((2, n_state))
        # First position column of the imaged body, and (et_k, start, H) of
        # each deflector's position at the passage, mapped by
        # _map_position_partial once the row is assembled.
        target_pos = None
        deflector_maps = []

        for (comp_name, comp_dim, comp_body, start), comp_def in zip(
            components, self._state_definition
        ):
            comp_body_sid = getattr(comp_body, "spice_id", None)
            if celestial is not None:
                owned = celestial.owns(object_id, comp_body)
            else:
                owned = comp_body_sid == target_sid

            # Position (state frame) ---
            # Geometrically p = S (r_target − r_observer), so
            # imaged body (target):        dmeas/dr_target = +H S
            # spacecraft  (camera body):   dmeas/dr_sc     = −H S
            # Both may be estimated at once, so every position block is visited
            # rather than resolving a single one.
            if state_allowed["position"][2].match(comp_name):
                if owned:
                    target_pos = start
                elif comp_body_sid == observer_sid:
                    Hrow[:, start : start + 3] = H_pos_sc
                else:
                    # A deflector: its position now places the passage, its
                    # position at the passage bends the light.
                    comp_keys = self._body_keys(comp_body)
                    for body_k, et_k, now, passage in g.deflections:
                        if self._body_keys(body_k) & comp_keys:
                            Hrow[:, start : start + 3] += H @ now
                            deflector_maps.append((et_k, start, H @ passage))

            # Velocity: the imaged body's and the deflectors' enter through
            # the STM mapping of their positions; the observer's moves the
            # aberration and, on a nadirPointingSun spacecraft, the camera
            # mounting offset and pointing. Every other velocity is left at zero.
            elif state_allowed["velocity"][2].match(comp_name):
                if not owned and H_vel_sc is not None and comp_body_sid == observer_sid:
                    Hrow[:, start : start + 3] = H_vel_sc

            # Landmarks ---
            # d p / d ℓ = s T R_bf and d p / d s = T R_bf ℓ, so only the row's
            # own landmark and the common scale are non-zero.
            elif state_allowed["landmark_scale"][2].match(comp_name):
                if landmarks is not None and landmarks.is_scale(comp_name, comp_body):
                    Hrow[:, start] = H @ (g.dp_dsource @ g.R) @ g.ell

            elif state_allowed["landmark"][2].match(comp_name):
                if (
                    landmarks is not None
                    and landmarks.landmark_id(comp_name, comp_body) == str(object_id)
                ):
                    Hrow[:, start : start + 3] = g.scale * (H @ (g.dp_dsource @ g.R))

            # Bias of the observer ---
            # Global (dim=2): d(obs)/d(bias) = identity, per observable unit.
            # Stacked per-image (dim=2*N): indicator at slot [2*img, 2*img+1].
            elif self._BIAS_COMPONENT in state_allowed and state_allowed[
                self._BIAS_COMPONENT
            ][2].match(comp_name):
                if comp_body_sid != observer_sid:
                    continue
                # Per unit the bias is given in: the observable moves by one
                # of its units per unit of bias in them
                scale = self._bias_unit_scale(
                    self._state_component_units(comp_name, comp_body),
                    self._MEAS_UNITS, comp_name)
                if self._epoch_to_image_index is not None and comp_dim > 2:
                    _cur = self._epoch_to_image_index.get(float(epoch.et))
                    if _cur is not None and 2 * _cur + 1 < comp_dim:
                        Hrow[0, start + 2 * _cur] = scale
                        Hrow[1, start + 2 * _cur + 1] = scale
                elif comp_dim > 2:
                    raise type(self).MissingImageIndexError(
                        f"State component '{comp_name}' has dimension {comp_dim}, so it "
                        f"holds one {self._BIAS_PAIR} bias per image, but no "
                        "epoch-to-image mapping is set and the partial for this epoch "
                        "is undefined. Call set_image_epochs() (or pass image_epochs= "
                        "to observed_measurements/computed_measurements) before "
                        "computing partials."
                    )
                else:
                    Hrow[0, start] = scale  # global mode (dim=2)
                    Hrow[1, start + 1] = scale

            # Pole of the landmark body ---
            # d p / d a = T (d R_bf / d a) s ℓ.
            elif (
                g.pole
                and comp_name in g.pole
                and landmarks is not None
                and landmarks.owns(comp_body)
            ):
                Hrow[:, start] = H @ g.dp_dsource @ g.pole[comp_name] @ (g.scale * g.ell)

            # PPN gamma of the deflection ---
            elif "gamma_rel" in state_allowed and state_allowed["gamma_rel"][2].match(comp_name):
                if g.dp_dgamma is not None:
                    Hrow[:, start] = H @ g.dp_dgamma

            # Camera mounting offset ---
            # r_cam = r_CoM + C m_b, so d p / d m_b = (d p / d r_observer) C;
            # only the entry of this camera, owned by the observing spacecraft.
            elif "cam_mounting_offset" in state_allowed and state_allowed[
                "cam_mounting_offset"
            ][2].match(comp_name):
                camera = self._observer_camera()
                mounting = None if camera is None else self._camera_mounting_offset(camera)
                if mounting is not None and mounting[0] == comp_name and comp_body_sid == observer_sid:
                    C = self._antenna_offset_state(self._camera_host(camera), et, frame)
                    Hrow[:, start : start + 3] = (H_pos_obs @ C) * mounting[2]

            else:
                self._extra_partial(
                    Hrow,
                    comp_name,
                    comp_dim,
                    comp_body,
                    start,
                    comp_def,
                    epoch,
                    frame,
                    g.p,
                    H_pos_obs,
                    H_vel_obs,
                )

        if target_pos is not None:
            self._map_position_partial(Hrow, H_target, et - g.tau, target_pos, et, frame)
        for et_k, start, H_passage in deflector_maps:
            self._map_position_partial(Hrow, H_passage, et_k, start, et, frame)
        return [Hrow[0].tolist(), Hrow[1].tolist()]

    def _map_position_partial(
        self,
        Hrow: np.ndarray,
        H_part: np.ndarray,
        et_from: float,
        pos_start: int,
        et: float,
        frame=None,
    ):
        """
        Add the partials of a position read at another epoch to the row.

        Parameters
        ----------
        Hrow : numpy.ndarray
            ``(2, n_state)`` rows being assembled, updated in place.
        H_part : numpy.ndarray
            ``(2, 3)`` partials with respect to the body's position at
            ``et_from``.
        et_from : float
            Epoch the position is read at, TDB seconds past J2000, at most
            ``et``.
        pos_start : int
            First column of the body's position.
        et : float
            Observation epoch, TDB seconds past J2000.
        frame : Frame or str, optional
            Frame ``H_part`` is taken in, that the STM is expressed in
            (:meth:`Measurement._stm_pair_mapping`).

        Raises
        ------
        Measurement.MissingTrajectoryError
            If ``et_from`` differs from ``et`` and no trajectory is attached.

        Notes
        -----
        The state is at the observation epoch :math:`t`. At :math:`t` the
        partial goes to the position columns as it is. Otherwise the position
        at :math:`t'` is :math:`\\Phi(t', t)\\,\\delta\\mathbf{x}(t)`
        (:meth:`Measurement._stm_pair_mapping`), so the partial times the
        position rows of that matrix goes to the dynamic columns. Only the
        trajectory carries that mapping; there is no free-flight fallback.
        """
        if et_from == et:
            Hrow[:, pos_start : pos_start + 3] += H_part
            return
        phi = self._stm_pair_mapping(et_from, et, frame)
        Hrow[:, : phi.shape[1]] += H_part @ phi[pos_start : pos_start + 3, :]

    # endregion Methods #
    # ----------------#
