# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import Units, ArrayWUnits, EpochArray
import scarabaeus as scb

from typing import Tuple

import scarabaeus.utils.NumpyWrapper as np
import spiceypy as spice
import sys
import copy
from functools import lru_cache

if sys.version_info >= (3, 11):
    from typing import Self

# define units
unitless = Units.get_units("unitless")

# class definition
class Frame:
    """ A coordinate frame: SPICE-defined axes and, optionally, an origin.

        ``Frame("J2000", origin=earth)`` is a full coordinate frame: J2000 axes
        with their origin at Earth, a different frame from J2000 about Mars.
        ``Frame("J2000")`` has no origin: axes only, the frame for free
        vectors (directions, forces, accelerations, displacements, a delta-v),
        which have no point of application.

        A position expressed in a frame is measured from its origin. A velocity
        is relative to the origin, as seen in the axes: in a rotating frame such
        as ``IAU_EARTH`` it includes the frame-rotation term (SPICE's
        convention). Any axes can take any origin, e.g. IAU_EARTH axes about the
        Moon.

        SPICE describes the same thing as a pair, a frame name (the axes) and
        an observer (the origin), and gives every frame a centre of its own
        (``frinfo``) that it uses internally. That centre is not this frame's
        origin; it is kept private (``_spice_center``), and only
        :class:`~scarabaeus.SpiceManager` translates between the two
        conventions.

        Parameters
        ----------
        name : str
            SPICE recognised frame name for the axes (e.g. ``'J2000'``,
            ``'ITRF93'``, ``'ECLIPJ2000'``).
        origin : Body, str or int, optional
            The frame's origin, as a Body, SPICE name or NAIF id. Defaults to
            ``None``: axes only.

        See Also
        --------
        scarabaeus.ArrayWFrame : an array expressed in a Frame.

        Notes
        -----
        ``==`` compares axes and origin (a body given by name or by NAIF id
        compares equal); :meth:`same_axes` compares orientation only.

        If SPICE has no record of ``name``, the constructor raises
        ``ValueError``.

        References
        ----------
        .. [1] NAIF Frames Kernel Tutorial,
          https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/Tutorials/pdf/individual_docs/21_fk.pdf

        Examples
        --------
        J2000 axes, and J2000 about Earth:

        >>> import scarabaeus as scb
        >>> J2000 = scb.Frame('J2000')
        >>> J2000_EARTH = J2000.with_origin('EARTH')
        >>> J2000_EARTH
        J2000 @ EARTH
        >>> J2000_EARTH == J2000, J2000_EARTH.same_axes(J2000)
        (False, True)
    """

    _common_frames_cache = None

    # region Constructor
    def __init__(self, name: str, origin: "scb.Body | str | int | None" = None):
        self._name = name
        self._origin = origin

        # Generate additional properties of the frame
        try:
            self._frame_id = scb.SpiceManager.frame_name_to_frame_id(self.name)
            spice_center, frame_class, class_id = spice.frinfo(self.frame_id)
        except Exception as e:
            spice_center = None
            frame_class = None
            class_id = None
            print(f"Error retrieving frame information: {e}")
            raise ValueError(
                f"'{name}' is not in the list of regonized frames. Please create a new frame"
            )

        # SPICE's own centre for the frame; SpiceManager's business, not the origin
        self._spice_center = spice_center
        self._frame_class = frame_class
        self._class_id = class_id

    # region Properties
    @property
    def name(self) -> str:
        """ The name of the frame. """
        return self._name

    @property
    def frame_id(self) -> int:
        """ The frame ID (SPICE compatible). """
        return self._frame_id

    @property
    def origin(self):
        """ The frame's origin (Body, SPICE name or NAIF id), or None for axes only. """
        return self._origin

    @property
    def frame_class(self) -> int:
        """ The class of the SPICE frame (SPICE compatible). """
        return self._frame_class

    @property
    def class_id(self) -> int:
        """ The class ID the SPICE frame (SPICE compatible). """
        return self._class_id

    # endregion Properties

    # region Methods
    def __repr__(self):
        if self._origin is None:
            return self._name
        return f"{self._name} @ {Frame._origin_label(self._origin)}"

    def __eq__(self, other):
        """ Same axes and same origin (names and ids of one body are equal), so
            separately built ``Frame('J2000')`` objects are equal and combine in
            :class:`~scarabaeus.ArrayWFrame` arithmetic. """
        if not isinstance(other, Frame):
            return NotImplemented
        return self.same_axes(other) and Frame._origin_key(self._origin) == Frame._origin_key(other._origin)

    def __hash__(self):
        return hash((self._frame_id, Frame._origin_key(self._origin)))

    def __setstate__(self, state):
        # Frames pickled before the origin was ours kept SPICE's centre in
        # ``_origin`` (beside ``_origin_name``): that was never an origin.
        if "_origin_name" in state:
            state = dict(state)
            state["_spice_center"] = state.pop("_origin")
            state.pop("_origin_name")
            state["_origin"] = None
        self.__dict__.update(state)

    def same_axes(self, other: "Frame") -> bool:
        """ Whether ``other`` has the same axes (orientation), whatever the origins. """
        return isinstance(other, Frame) and self._frame_id == other._frame_id

    def with_origin(self, origin: "scb.Body | str | int | None") -> Self:
        """ These axes with another origin (``None`` for axes only).

            Returns ``self`` when ``origin`` is the very object already held,
            otherwise a shallow copy with the new origin.
        """
        if Frame._origin_key(origin) == Frame._origin_key(self._origin) and origin is self._origin:
            return self
        new = copy.copy(self)
        new._origin = origin
        return new

    def disp_properties(self) -> None:
        """ Displays the frame object properties. """
        print("=" * 40)
        print(f"Frame Properties")
        print("=" * 40)
        print(f"Frame Name:     {self._name}")
        print(f"Frame ID:       {self._frame_id}")
        print(f"Origin:         {Frame._origin_label(self._origin)}")
        print(f"Frame Class:    {self._frame_class}")
        print(f"Class ID:       {self._class_id}")
        print("=" * 40)

    @staticmethod
    def get_DCM(
        source_frame: Self, target_frame: Self, epoch: EpochArray
    ) -> np.ndarray:
        """ Gets the Direction Cosine Matrix (DCM) given the source 
            and target frames at a given epoch.

            Parameters
            ----------
            source_frame : Frame
                The source frame which the DCM performs a transformation from.

            target_frame : Frame
                The target frame which the DCM performs a transformation to.

            epoch : EpochArray
                The ephemeris time at which the transformation holds.

            Returns
            -------
            DCM : numpy.ndarray
                The requested DCM.
        """
        ## input validation
        # epoch must be TDB
        if epoch.system != "TDB":
            epoch = epoch.to(sys = "TDB")

        # convert given epoch to ephemeris times for SPICE
        epoch_et = epoch.times.values

        # get DCM from spices
        dcm: np.array = scb.SpiceManager.get_xfrm(
            source_frame.name, target_frame.name, epoch_et
        )

        # ensure DCM is valid
        if not dcm.shape[0] == dcm.shape[1]:
            # must be square
            raise ValueError("DCM Rotation Matrix should be a square Matrix")

        if not (
            round(np.linalg.det(dcm)) == 1
            and np.allclose(np.dot(dcm.T, dcm), np.identity(3))
        ):
            # and othonormal
            raise ValueError("DCM Rotation Matrix should be an Orthonormal Matrix.")

        # valid DCM
        return dcm

    @staticmethod
    def _origins_of(source_frame: "Frame", target_frame: "Frame") -> Tuple[str, str]:
        """ The two frames' origins, as SPICE names; both must have one. """
        for frame in (source_frame, target_frame):
            if frame.origin is None:
                raise ValueError(
                    f"Frame {frame.name} has no origin: give it one, e.g. "
                    f"Frame('{frame.name}', origin='EARTH') or frame.with_origin(...)."
                )
        return (
            scb.SpiceManager._naif_name(source_frame.origin),
            scb.SpiceManager._naif_name(target_frame.origin),
        )

    @staticmethod
    def get_relative_pos(
        source_frame: Self, target_frame: Self, epoch: EpochArray
    ) -> "scb.ArrayWFrame":
        """ The target frame's origin relative to the source frame's origin,
            in the target frame's axes, at a given epoch: labelled with the
            target axes about the source origin. Both frames need an origin.

            Parameters
            ----------
            source_frame : Frame
                Frame whose origin the vector is measured from.
            target_frame : Frame
                Frame whose origin the vector points to, and whose axes it is
                expressed in.
            epoch : EpochArray
                The epoch(s), in TDB.

            Returns
            -------
            vec : ArrayWFrame
                The position of the target origin, in ``target_frame``'s
                axes about ``source_frame.origin``.

            Raises
            ------
            ValueError
                If the epoch is not TDB, or either frame has no origin.
        """
        if epoch.system != "TDB":
            raise ValueError("Epoch array must be in TDB (ephemeris time)")
        source_origin, target_origin = Frame._origins_of(source_frame, target_frame)
        target_orientation = target_frame.name
        epoch_et = epoch.times.values
        t_AWU = scb.SpiceManager.get_pos(
            trgt_bdy=target_origin,
            epoch_time=epoch_et,
            reference_frame=target_orientation,
            obsvr_bdy=source_origin,
            ab_correct="None",
        )
        # The target origin as seen from the source origin, in the target axes
        t_AWF = scb.ArrayWFrame(t_AWU, target_frame.with_origin(source_frame.origin))
        return t_AWF

    @staticmethod
    def get_relative_vel(
        source_frame: Self, target_frame: Self, epoch: EpochArray
    ) -> "scb.ArrayWFrame":
        """ The velocity of the target frame's origin relative to the source
            frame's origin, in the target frame's axes, at a given epoch:
            labelled with the target axes about the source origin. Both frames
            need an origin.

            Parameters
            ----------
            source_frame : Frame
                Frame whose origin the vector is measured from.
            target_frame : Frame
                Frame whose origin the vector points to, and whose axes it is
                expressed in.
            epoch : EpochArray
                The epoch(s), in TDB.

            Returns
            -------
            vec : ArrayWFrame
                The velocity of the target origin, in ``target_frame``'s
                axes about ``source_frame.origin``.

            Raises
            ------
            ValueError
                If the epoch is not TDB, or either frame has no origin.
        """
        if epoch.system != "TDB":
            raise ValueError("Epoch array must be in TDB (ephemeris time)")
        source_origin, target_origin = Frame._origins_of(source_frame, target_frame)
        target_orientation = target_frame.name
        epoch_et = epoch.times.values
        t_AWU = scb.SpiceManager.get_vel(
            trgt_bdy=target_origin,
            epoch_time=epoch_et,
            reference_frame=target_orientation,
            obsvr_bdy=source_origin,
            ab_correct="None",
        )
        # The target origin as seen from the source origin, in the target axes
        t_AWF = scb.ArrayWFrame(t_AWU, target_frame.with_origin(source_frame.origin))
        return t_AWF

    @staticmethod
    def get_transformation(
        source_frame: Self, target_frame: Self, epoch: EpochArray
    ) -> ArrayWUnits:
        """Get the (4, 4) transformation matrix that combines rotation and
        translation between the source and target frames at a given epoch.
        Both frames need an origin (see :meth:`get_relative_pos`).

        Parameters
        ----------
        source_frame : Frame
            The source frame which the transformation matrix needs to be computed from.
        target_frame : Frame
            The target frame which the transformation matrix needs to be computed to.
        epoch : EpochArray
            The ephemeris time at which the transformation holds.

        Returns
        -------
        T : list of ArrayWUnits
            One (4, 4) matrix ``[[R, -t], [0, 1]]`` per epoch, with ``R`` from
            :meth:`get_DCM` and ``t`` from :meth:`get_relative_pos` (the target
            origin seen from the source origin, in target axes). ``T @ [p, 1]``
            takes a point ``p`` about the source origin in source axes to the
            same point about the target origin in target axes.

        Raises
        ------
        ValueError
            If the epoch is not TDB, or either frame has no origin.
        """
        if epoch.system != "TDB":
            raise ValueError("Epoch array must be in TDB (ephemeris time)")

        n_elements = epoch.size
        # Get rotation matrix and translation vector
        T = []
        for ii in range(0, n_elements):
            if epoch.size > 1:
                R = Frame.get_DCM(source_frame, target_frame, epoch[ii])
                t = Frame.get_relative_pos(source_frame, target_frame, epoch[ii])
            else:
                R = Frame.get_DCM(source_frame, target_frame, epoch)
                t = Frame.get_relative_pos(source_frame, target_frame, epoch)

            # Construct the 4x4 transformation matrix
            # T = [[R|t],[0|1]] of size 4x4 = [[3x3|3x1],[1x3|1x1]]
            # Generate the values
            T_values = np.zeros((4, 4))  # Initialize a 4x4 matrix with zeros
            T_values[:3, :3] = R  # Top-left 3x3 is the rotation matrix
            # A point p about the source origin is R p - t about the target
            # origin, t being the target origin seen from the source one
            T_values[:3, 3] = -np.asarray(t.quantity.values, dtype=float).ravel()
            T_values[3, 3] = 1  # Bottom-right is 1 for homogeneous coordinates

            # create AWU
            t_units = t.quantity.units
            T_units = np.array(
                [
                    [unitless, unitless, unitless, t_units],
                    [unitless, unitless, unitless, t_units],
                    [unitless, unitless, unitless, t_units],
                    [unitless, unitless, unitless, unitless],
                ]
            )

            T.append(ArrayWUnits(T_values, T_units))

        return T

    @staticmethod
    def generate_common_frames() -> Tuple[Self]:
        """ Gets a set of common frames. Generates four widely used frames:

            * J2000
            * ITRF93
            * ECLIPJ2000
            * IAUEARTH

            Returns
            -------
            commmon_frames : tuple[Frame]
                A tuple of common frames.

            Examples
            --------
            >>> import scarabaeus as scb
            >>> J2000, ITRF93, ECLIPJ2000, IAUEARTH = scb.Frame.generate_common_frames()
        """
        if Frame._common_frames_cache is None:
            J2000 = Frame("J2000")
            ITRF93 = Frame("ITRF93")
            ECLIPJ2000 = Frame("ECLIPJ2000")
            IAUEARTH = Frame("IAU_EARTH")
            Frame._common_frames_cache = (J2000, ITRF93, ECLIPJ2000, IAUEARTH)

        return Frame._common_frames_cache

    @staticmethod
    def write_pck_frame(
        file_name: str, frame_name: str, frame_class: int, frame_id: int
    ) -> None:
        """ Generate a PCK SPICE frame [[1]_].
        
            These frames are used to describe the orientation of natural celestial 
            bodies (e.g., planets, moons, asteroids) in space.

            Parameters
            ----------
            file_name : str
                The name of the output file (e.g., 'EROS_EXAMPLE_FRAME.pck').

            frame_name : str
                The name of the frame (e.g., 'EROS_FIXED').

            frame_class : int
                The frame class (e.g., 2).

            frame_id : int
                The frame ID (e.g., 2000433).

            Returns
            -------
            None

            References
            ----------
            .. [1] Spice Reference Frames Required Reading,
              https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/frames.html

            Examples
            --------
            Create a PCK frame for Eros:

            >>> import scarabaeus as scb
            >>> from pathlib import Path
            >>> mk_path = Path('path/to/example_mk.tm')
            >>> scb.SpiceManager.load_kernel_from_mkfile(str(mk_path))  # furnish metakernel
            >>> scb.Frame.write_pck_frame(
            ...     file_name   = 'EROS_EXAMPLE_FRAME.pck',
            ...     frame_name  = 'EROS_FIXED',
            ...     frame_class = 2,
            ...     frame_id    = 2000433,
            ... )
        """
        scb.SpiceManager._write_pck_frame(file_name, frame_name, frame_class, frame_id)

    @staticmethod
    def write_ck_frame(
        file_name: str,
        frame_name: str,
        frame_id: int,
        center_id: int,
        sclk_id: int,
        spk_id: int,
    ) -> None:
        """ Generate a CK SPICE frame [[1]_]. 
        
            Time-dependent frames that represent the orientation of a spacecraft or a 
            part of it (e.g., an instrument, a solar panel) as a function of time.

            Parameters
            ----------
            file_name : str
                The output file name (e.g., 'MGS_EXAMPLE_FRAME.tf').

            frame_name : str
                The name of the frame (e.g., 'MGS_SPACECRAFT').

            frame_id : int
                The unique frame ID (e.g., -94000).

            center_id : int
                The body ID at the center of the frame (e.g., -94).

            sclk_id : int
                The spacecraft clock ID associated with the frame (e.g., -94).

            spk_id : int
                The SPK ID associated with the frame (e.g., -94).

            Returns
            -------
            None

            References
            ----------
            .. [1] Spice Reference Frames Required Reading,
              https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/frames.html

            Examples
            --------
            Create a CK for the mars global surveyor:

            >>> import scarabaeus as scb
            >>> from pathlib import Path
            >>> mk_path = Path('path/to/example_mk.tm')
            >>> scb.SpiceManager.load_kernel_from_mkfile(str(mk_path))  # furnish metakernel
            >>> scb.Frame.write_ck_frame(
            ...     file_name  = 'MGS_EXAMPLE_FRAME.tf',
            ...     frame_name = 'MGS_SPACECRAFT',
            ...     frame_id   = -94000,
            ...     center_id  = -94,
            ...     sclk_id    = -94,
            ...     spk_id     = -94,
            ... )
        """
        scb.SpiceManager._write_ck_frame(
            file_name, frame_name, frame_id, center_id, sclk_id, spk_id
        )

    @staticmethod
    def write_tk_frame(
        file_name: str,
        frame_name: str,
        frame_id: int,
        center_id: int,
        relative_frame: int,
        matrix: list = None,
    ) -> None:
        """ Generate a TK SPICE frame [[1]_]. 
        
            TK frames are user-defined or mission-specific frames that are statically 
            defined. They are often used to define spacecraft-specific or 
            instrument-specific frames.

            Parameters
            ----------
            file_name : str
                The output file name (e.g., 'MARS_EXAMPLE_FRAME.tf').

            frame_name : str
                The name of the frame (e.g., 'MARS_FIXED').

            frame_id : int
                The unique frame ID (e.g., 1400499).

            center_id : int
                The body ID at the center of the frame (e.g., 499).

            relative_frame : int
                The relative reference frame (e.g., 'IAU_MARS').

            matrix : list, optional
                3x3 transformation matrix. Defaults to the identity matrix. 
                Defaults to ``None``.

            Returns
            -------
            None

            References
            ----------
            .. [1] Spice Reference Frames Required Reading,
              https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/frames.html

            Examples
            --------
            Create a CK for the mars global surveyor:

            >>> import scarabaeus as scb
            >>> from pathlib import Path
            >>> mk_path = Path('path/to/example_mk.tm')
            >>> scb.SpiceManager.load_kernel_from_mkfile(str(mk_path))  # furnish metakernel
            >>> scb.Frame.write_tk_frame(
            ...     file_name      = 'MARS_EXAMPLE_FRAME.tf',
            ...     frame_name     = 'MARS_FIXED',
            ...     frame_id       = 1400499,
            ...     center_id      = 499,
            ...     relative_frame = 'IAU_MARS,
            ...     matrix         = [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            ... )
        """
        scb.SpiceManager._write_tk_frame(
            file_name, frame_name, frame_id, center_id, relative_frame, matrix
        )

    # region Helpers
    @staticmethod
    @lru_cache(maxsize=256)
    def _origin_name_key(name: str):
        """NAIF id for a body name or numeric string, else the upper-cased name."""
        try:
            return int(spice.bods2c(name))
        except Exception:
            return name.strip().upper()

    @staticmethod
    def _origin_key(origin):
        """Comparable key for an origin given as a Body, NAIF id or name."""
        if origin is None:
            return None
        spice_id = getattr(origin, "spice_id", None)
        if spice_id is not None:
            return Frame._origin_name_key(str(spice_id))
        name = getattr(origin, "name", origin)
        if isinstance(name, (int, np.integer)):
            return int(name)
        return Frame._origin_name_key(str(name))

    @staticmethod
    def _origin_label(origin):
        """A readable name for an origin given as a Body, NAIF id or name."""
        return getattr(origin, "name", origin)
    # endregion Helpers
