# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import Units, ArrayWUnits, Frame, EpochArray

import scarabaeus.utils.NumpyWrapper as np

import copy
import sys
import warnings
if sys.version_info >= (3, 11):
    from typing import Self


# class definition
class ArrayWFrame():
    """ A value or values with associated units and reference frame.

        An ArrayWFrame states what its numbers are: components, units, and the
        coordinate frame they are expressed in. The :class:`~scarabaeus.Frame`
        holds the axes and, for a position (and its velocity), the origin it is
        measured from; :attr:`origin` reads ``frame.origin``. It carries no
        epoch. A station location in ``IAU_EARTH`` is complete without one;
        time only enters when one frame is related to another, so conversions
        (:meth:`to`) take epochs as an argument. The epochs of a history are
        held by the container that owns it:
        :class:`~scarabaeus.Trajectory` for dynamic states,
        :class:`~scarabaeus.ParameterHistory` for parameters, ``ObsData`` and
        the residual records for measurements.

        **Combining two values** (arithmetic, comparisons, cross products,
        assignment, append) follows one rule. Every case either computes a
        correct result or raises:

        * Axes: the same, or fixed relative to each other (e.g. ``J2000`` and
          ``ECLIPJ2000``). In the second case the right operand is rotated
          into the left one's axes; the result is in the **left operand's
          frame**, which records the choice (convert it with :meth:`to`).
          Axes that rotate relative to each other (``J2000`` and
          ``IAU_EARTH``) need the epochs: :class:`ArrayWFrame.RotatingAxesError`. If SPICE
          cannot tell: :class:`ArrayWFrame.AxesRelationUnknownError`.
        * Origins: the same, or at most one operand has one (a position plus
          a free vector stays a position about its origin; two positions about
          the same origin differ by a displacement, which has none). Different
          origins move relative to each other, so they need the epochs too:
          :class:`ArrayWFrame.OriginMismatchError`.
        * A value with a frame and one without cannot be combined.

        Accepts two calling conventions:

        * ``ArrayWFrame(awu, frame)`` — wrap an existing ArrayWUnits in a frame.
        * ``ArrayWFrame(array, units, frame)`` — wrap a raw array with units and frame.

        Parameters
        ----------
        array : ArrayWUnits, numpy.ndarray or float
            Value or values to be expressed in the given frame. An ArrayWUnits
            in the first calling convention, raw values in the second.
        units_or_frame : Units or Frame
            The Frame (first convention) or the Units (second convention).
        frame : Frame, optional
            The Frame, in the second calling convention. Defaults to ``None``.
        origin : Body, str or int, optional
            Shorthand for ``frame.with_origin(origin)``: the point positions
            are measured from (a Body, SPICE name or NAIF id). By default the
            frame's own origin is kept; ``None`` means axes only, as for free
            vectors and parameters. Keyword-only. An origin needs a frame,
            and must not contradict an origin the frame already has.

        Raises
        ------
        ArrayWFrame.FrameMismatchError
            From operations combining two values (see above); subclasses
            :class:`ArrayWFrame.RotatingAxesError`, :class:`ArrayWFrame.AxesRelationUnknownError` and
            :class:`ArrayWFrame.OriginMismatchError` say why.

        See Also
        --------
        scarabaeus.Frame : a coordinate frame, SPICE-defined axes with an optional origin
        scarabaeus.Units : define Units to be attached to numpy arrays
        scarabaeus.ArrayWUnits : define an ArrayWUnits that carry information about numpy arrays and units linked to their content

        Examples
        --------
        Create an ArrayWFrame by assigning a Frame to an ArrayWUnits:

        >>> import scarabaeus as scb
        >>> from pathlib import Path
        >>> mk_path = Path('path/to/example_mk.tm')
        >>> scb.SpiceManager.load_kernel_from_mkfile(str(mk_path))  # furnish metakernel
        >>> km = scb.Units.get_units('km')  # define units
        >>> J2000 = scb.Frame('J2000')  # define reference frame
        >>> pos_vec = scb.ArrayWUnits([1, 2, 3], km)    # define position
        >>> pos_J2000 = scb.ArrayWFrame(pos_vec, J2000) # define position in J2000
    """

    # region Errors
    class FrameMismatchError(ValueError):
        """Two ArrayWFrame values cannot be combined as they are.

        The subclasses say why. Each message names the conversion that makes the
        operation possible, usually :meth:`ArrayWFrame.to` with the epochs.
        """

    class RotatingAxesError(FrameMismatchError):
        """The operands' axes rotate relative to each other: combining them needs epochs."""

    class AxesRelationUnknownError(FrameMismatchError):
        """SPICE cannot tell whether the operands' axes are fixed relative to each other."""

    class OriginMismatchError(FrameMismatchError):
        """The operands are measured from different origins, which move relative to each other."""
    # endregion Errors

    # Default of ArrayWFrame(origin=...): keep the frame's own origin
    _FRAME_ORIGIN = object()

    # region Constructor
    def __init__(self, array : ArrayWUnits | np.ndarray | float, units_or_frame : Units | Frame, frame : Frame = None,
                 *, origin=_FRAME_ORIGIN):
        from scarabaeus import SpiceManager

        # Validate a single frame name in O(1) via SPICE (name -> id, 0 == unknown)
        # rather than scanning every frame ID — this constructor is on a hot path.
        def _is_recognized_frame(frame_name: str) -> bool:
            """Return True if SPICE recognizes ``frame_name`` (O(1) id lookup)."""
            return SpiceManager.frame_name_to_frame_id(frame_name) != 0

        # Check if frame is None
        if frame is None:
            if not isinstance(array, (ArrayWUnits, np.ndarray, float)):
                raise TypeError(
                    "array must be an ArrayWUnits or a numpy array when frame is not specified."
                )

            if isinstance(units_or_frame, Frame):
                if not _is_recognized_frame(units_or_frame.name):
                    raise ValueError(
                        f"'{units_or_frame.name}' is not in the list of recognized frames. "
                        "Please create a new frame."
                    )
                self._quantity = array  # array is expected to be an ArrayWUnits
                self._frame = units_or_frame
            else:  # units_or_frame is an ArrayWUnits
                if isinstance(array, ArrayWUnits):
                    self._quantity = array
                else:
                    self._quantity = ArrayWUnits(
                        array, units_or_frame
                    )  # It's always a scalar!
                self._frame = None  # Explicitly assign None to _frame
        else:
            if not isinstance(frame, Frame):
                raise TypeError("frame must be a Frame object.")
            if not isinstance(units_or_frame, Units):
                raise TypeError(
                    "units_or_frame must be a Units object when frame is specified."
                )
            if not _is_recognized_frame(frame.name):
                raise ValueError(
                    f"'{frame.name}' is not in the list of recognized frames. "
                    "Please create a new frame."
                )
            self._quantity = ArrayWUnits(array, units_or_frame)
            self._frame = frame

        # Get the shape of the quantity
        self._shape = self.quantity.shape
        if origin is not ArrayWFrame._FRAME_ORIGIN:
            self._frame = self._frame_with_origin(self._frame, origin)

    @staticmethod
    def _frame_with_origin(frame, origin):
        """ ``frame`` with ``origin`` set, checking the two agree. """
        if frame is None:
            if origin is not None:
                raise ValueError("An origin needs axes: give the value a frame.")
            return None
        if (
            origin is not None
            and frame.origin is not None
            and Frame._origin_key(origin) != Frame._origin_key(frame.origin)
        ):
            raise ValueError(
                f"origin {Frame._origin_label(origin)} contradicts the frame's origin "
                f"{Frame._origin_label(frame.origin)} ({frame!r})."
            )
        return frame.with_origin(origin)

    def with_origin(self, origin: "Body | str | int | None") -> Self:
        """ A copy whose frame has ``origin`` (``None``: axes only); values are shared.

            Unlike the constructor's ``origin``, this replaces an origin the
            frame already has rather than refusing a different one.
        """
        out = copy.copy(self)
        if self._frame is None:
            out._frame = self._frame_with_origin(None, origin)
        else:
            out._frame = self._frame.with_origin(origin)
        out.__dict__.pop("_origin", None)
        return out

    # region Properties
    @property
    def quantity(self) -> ArrayWUnits:
        """ The quantity or quantities linked to the Frame. """
        return self._quantity

    @property
    def frame(self) -> Frame:
        """ The associated frame of the ArrayWFrame. """
        return self._frame

    @property
    def shape(self) -> np.ndarray:
        """ The shape of the ArrayWFrame. """
        return self._shape

    @property
    def origin(self):
        """ The frame's origin: the point positions are measured from, or ``None``. """
        return self._origin

    @property
    def _origin(self):
        # Instances pickled before the origin moved into Frame kept it here
        if self._frame is not None and self._frame.origin is not None:
            return self._frame.origin
        return self.__dict__.get("_origin")

    # endregion Properties

    # region Operators
    def __repr__(self):
        return "{0} ({1})".format(self._quantity, self._frame)

    def _wrap(self, array, origin=None):
        """ New ArrayWFrame in this frame with the given origin. """
        return ArrayWFrame(array, self.frame, origin=origin)

    def _aligned(self, other, operation) -> ArrayWUnits:
        """ ``other``'s quantity in this value's axes, if the two can be combined.

            Applies the combination rule of the class docstring: raises a
            :class:`ArrayWFrame.FrameMismatchError` subclass naming the problem otherwise.
        """
        from scarabaeus import SpiceManager

        a, b = self.frame, other.frame
        if (a is None) != (b is None):
            raise ArrayWFrame.FrameMismatchError(
                f"Cannot {operation} a value in {a or b!r} and one with no frame."
            )
        if (
            self._origin is not None and other._origin is not None
            and Frame._origin_key(self._origin) != Frame._origin_key(other._origin)
        ):
            raise ArrayWFrame.OriginMismatchError(
                f"Cannot {operation} values about origin {Frame._origin_label(self._origin)} "
                f"and origin {Frame._origin_label(other._origin)}: the origins move relative "
                "to each other, so this needs the epoch of each value. Express both "
                "about one origin first with .to(origin=..., epochs=...). (Chaining "
                "positions, r_sc/Earth + r_Earth/Sun, needs each vector's target as "
                "well as its origin; to do it by hand, drop the origins with "
                ".with_origin(None) and set the result's.)"
            )
        if a is None or a.same_axes(b):
            return other.quantity

        fixed = SpiceManager.frames_fixed_relative(b, a)
        if fixed is None:
            raise ArrayWFrame.AxesRelationUnknownError(
                f"Cannot {operation} values in {b.name} and {a.name} axes: SPICE "
                "cannot tell whether they are fixed relative to each other (no "
                "kernel data at the sample epochs). Convert one first with "
                ".to(frame=..., epochs=...)."
            )
        if not fixed:
            raise ArrayWFrame.RotatingAxesError(
                f"Cannot {operation} values in {b.name} and {a.name} axes: they "
                "rotate relative to each other, so this needs the epoch of each "
                "value. Convert one first with .to(frame=..., epochs=...)."
            )
        values = np.asarray(other.quantity.values, dtype=float)
        if values.shape[-1] != 3:
            raise ArrayWFrame.FrameMismatchError(
                f"Cannot {operation}: only 3-vectors, (3,) or (N, 3), can be "
                f"re-expressed from {b.name} into {a.name} axes; got shape {values.shape}."
            )
        # Fixed axes: the rotation is the same at any epoch
        ets = np.zeros(values.shape[0] if values.ndim == 2 else 1)
        rotated = SpiceManager.transform_states(
            ets if values.ndim == 2 else ets[0], values, 0, b, 0, a
        )
        return ArrayWUnits(rotated, other.quantity.units)

    def _sum_origin(self, other):
        """ Origin of a sum or product: one-sided, or the shared one. """
        return self._origin if self._origin is not None else other._origin

    @staticmethod
    def _same_axes(a, b) -> bool:
        """ Same axes, or both without a frame; origins are handled separately. """
        if a is None or b is None:
            return a is None and b is None
        return a.same_axes(b)

    def __setitem__(self, index, item):
        """ Set a sub-array in the ArrayWFrame object. """
        # make sure given item can be set
        if isinstance(item, ArrayWFrame):
            value = self._aligned(item, "assign")
        else:
            # can't set non-AWF
            not_awf_err = (f'Cannot assign object of type {type(item)} to index within '
                            'ArrayWFrame.')
            raise TypeError(not_awf_err)

        # set the item in the given index
        self._quantity[index] = value
        
    def __getitem__(self, index):
          return self._wrap(self.quantity[index], self._origin)

    def __add__(self, other : Self):
        # can only add AWF with AWF
        if not isinstance(other, ArrayWFrame):
            not_awf_err = ('Cannot add ArrayWFrame with object of type '
                           f'{type(other)}.')
            raise TypeError(not_awf_err)

        # perform operations on AWUs, other in this value's axes
        array = self.quantity + self._aligned(other, "add")

        # return as an AWF
        return self._wrap(array, self._sum_origin(other))

    def __neg__(self) -> Self:
        # -r_A/O is r_O/A: its origin is not known here
        return self._wrap(-self.quantity)

    def __pow__(self, other) -> Self:
        # can only raise power for integers or floats
        if not isinstance(other, int): 
            if not isinstance(other, float):
                cant_exp_err = (f'Cannot raise ArrayWFrame to an object of type {type(other)}. '
                                'Exponentiation is only valid for integers or floats.')
                raise TypeError(cant_exp_err)

        # exponentiate the AWU and return as AWF
        return self._wrap(self.quantity**other)

    def __mul__(self, other : int | float | Self):
        # different logic if depending on what the AWF is being multiplied by
        if isinstance(other, ArrayWFrame):
            # multiply the AWUs, other in this value's axes
            array = self.quantity.__mul__(self._aligned(other, "multiply"))
            origin = self._sum_origin(other)
        
        elif isinstance(other, float) or isinstance(other, int):
            # multiply the AWU by the given value
            array = self.quantity.__mul__(other)
            origin = self._origin
        
        else:
            cant_mul_err = (f'Cannot multiply ArrayWFrame by object of type {type(other)}. '
                             'Multiplication is only valid by an integer, float, numpy array '
                             'of equal size, or another ArrayWFrame associated with the same Frame.')
            raise TypeError(cant_mul_err)

        # return the product as an AWF
        return self._wrap(array, origin)

    def __matmul__(self, other : Self):
        if isinstance(other, ArrayWFrame):
            array =  self.quantity @ self._aligned(other, "matrix-multiply")
            origin = self._sum_origin(other)
        
        else:
            cant_mul_err = ( 'Cannot perform matrix multiplication of ArrayWFrame by '
                            f'object of type {type(other)}. Matrix multiplication is '
                             'only valid between another ArrayWFrame associated with the '
                             'same Frame.')
            raise TypeError(cant_mul_err)
        
        # return as an AWF
        return self._wrap(array, origin)

    def __rmul__(self, other):
        return self.__mul__(other)
    
    def __sub__(self, other):
        if not isinstance(other, ArrayWFrame):
            return self + (-other)

        array = self.quantity - self._aligned(other, "subtract")

        # Two positions about the same origin give a displacement, which has none;
        # a position minus a displacement stays a position about its origin.
        origin = None if other._origin is not None else self._origin
        return self._wrap(array, origin)
    
    def __truediv__(self, other):
        return self * (other**-1)
    
    def __rtruediv__(self, other):
        return other * (self**-1)
    
    def __eq__(self, other : Self):
        # can only equate AWF with AWF
        if not isinstance(other, ArrayWFrame):
            not_awf_err = ('Cannot equate ArrayWFrame with object of type '
                           f'{type(other)}.')
            raise TypeError(not_awf_err)

        # perform operations on AWU, other in this value's axes
        return (self.quantity == self._aligned(other, "compare"))
    
    def __ne__(self, other):
        # re-use equality logic
        equality_result = self.__eq__(other)

        # invert
        return np.invert(equality_result)

    def __gt__(self, other):
        # can only compare AWF with AWF
        if not isinstance(other, ArrayWFrame):
            not_awf_err = ('Cannot compare ArrayWFrame with object of type '
                           f'{type(other)}.')
            raise TypeError(not_awf_err)

        # perform operations on AWU, other in this value's axes
        return (self.quantity > self._aligned(other, "compare"))

    def __ge__(self, other):
        # can only compare AWF with AWF
        if not isinstance(other, ArrayWFrame):
            not_awf_err = ('Cannot compare ArrayWFrame with object of type '
                           f'{type(other)}.')
            raise TypeError(not_awf_err)

        # perform operations on AWU, other in this value's axes
        return (self.quantity >= self._aligned(other, "compare"))

    def __lt__(self, other):
        # can only compare AWF with AWF
        if not isinstance(other, ArrayWFrame):
            not_awf_err = ('Cannot compare ArrayWFrame with object of type '
                           f'{type(other)}.')
            raise TypeError(not_awf_err)

        # perform operations on AWU, other in this value's axes
        return (self.quantity < self._aligned(other, "compare"))

    def __le__(self, other):
        # can only compare AWF with AWF
        if not isinstance(other, ArrayWFrame):
            not_awf_err = ('Cannot compare ArrayWFrame with object of type '
                           f'{type(other)}.')
            raise TypeError(not_awf_err)

        # perform operations on AWU, other in this value's axes
        return (self.quantity <= self._aligned(other, "compare"))

    def cross(self, other : Self) -> Self:
        """ Cross product operation between two ArrayWFrame objects. """
        # can only cross with other AWFs
        if not isinstance(other, ArrayWFrame):
            cant_cross_err = ( 'Cannot perform cross product between ArrayWFrame and '
                              f'{type(other)} object. Cross product is only defined '
                               'between two ArrayWFrame objects.')
            raise TypeError(cant_cross_err)

        # preform operation on AWUs, other in this value's axes, and return as AWF
        return self._wrap(self.quantity.cross(self._aligned(other, "cross")))

    def summation(self) -> Self:
        """ Sum all elements in the ArrayWFrame object, if units allow. """
        # perform operation on AWU
        array = self.quantity.summation()

        # return as AWF
        return self._wrap(array)

    def norm(self) -> ArrayWUnits:
        """ Matrix or vector norm operator for ArrayWFrame objects.

            Returns an :class:`~scarabaeus.ArrayWUnits`, not an ``ArrayWFrame``:
            a norm is a magnitude with no direction, so there is no frame for it
            to be expressed in. Rotating the input leaves it unchanged, which is
            precisely what makes a frame label meaningless here — unlike
            :meth:`unitary` or :meth:`transpose`, whose results do live in the
            frame and so keep it.
        """
        # perform operation on AWU; the result is frameless by construction
        return self.quantity.norm()

    def unitary(self) -> Self:
        """ Converts a given ArrayWFrame vector into a unit vector with the same units.

            Only valid for vectorial ArrayWFrame.
        """
        # perform operation on AWU
        array = self.quantity.unitary()

        # return as AWF
        return self._wrap(array)

    def transpose(self) -> Self:
        """ Transpose operator for ArrayWFrame objects. """
        # perform operation on AWU
        array = self.quantity.transpose()

        # return as AWF
        return self._wrap(array, self._origin)

    T = transpose
    """ Same as self.transpose()

        See Also
        --------
        scarabaeus.ArrayWFrame.transpose
    """

    def inverse(self) -> Self:
        """ Inverse operator for ArrayWFrame objects.

            Only valid for square matrices.
        """
        # perform operation on AWU
        array = self.quantity.inverse()

        # return as AWF
        return self._wrap(array)

    def pseudo_inverse(self) -> Self:
        """ Pseudo-inverse operator for ArrayWFrame objects. """
        # perform operation on AWU
        array = self.quantity.pseudo_inverse()

        # return as AWF
        return self._wrap(array)

    def exp(self) -> Self:
        """ Exponential operator for ArrayWFrame objects. """
        # perform operation on AWU
        array = self.quantity.exp()

        # return as AWF
        return self._wrap(array)

    # Trascendental Exponential2
    def exp2(self) -> Self:
        """ Exponential base 2 operator for ArrayWFrame objects. """
        # perform operation on AWU
        array = self.quantity.exp2()

        # return as AWF
        return self._wrap(array)

    # Trascendental Logarithm10
    def log10(self) -> Self:
        """ Log base 10 operator for ArrayWFrame objects. """
        # perform operation on AWU
        array = self.quantity.log10()

        # return as AWF
        return self._wrap(array)

    # Trascendental Logarithm2
    def log2(self) -> Self:
        """ Log base 2 operator for ArrayWFrame objects. """
        # perform operation on AWU
        array = self.quantity.log2()

        # return as AWF
        return self._wrap(array)

    # Trascendental Logarithm
    def log(self) -> Self:
        """ Natural log operator for ArrayWFrame objects. """
        # perform operation on AWU
        array = self.quantity.log()

        # return as AWF
        return self._wrap(array)
    
    def sin(self) -> Self:
        """ Trigonometric sine operator for ArrayWFrame objects. """
        # perform operation on AWU
        array = self.quantity.sin()

        # return as AWF
        return self._wrap(array)

    def cos(self) -> Self:
        """  Trigonometric cosine operator for ArrayWFrame objects. """
        # perform operation on AWU
        array = self.quantity.cos()

        # return as AWF
        return self._wrap(array)

    def tan(self) -> Self:
        """ Trigonometric tangent operator for ArrayWFrame objects. """
        # perform operation on AWU
        array = self.quantity.tan()

        # return as AWF
        return self._wrap(array)
    
    # endregion Operators 

    # region Methods
    def append(self, other : Self, axis : int = None) -> Self:
        """  Append another ArrayWFrame to this one along the given axis.

            Parameters
            ----------
            other : ArrayWFrame
                The ArrayWFrame to append, in the same axes or ones fixed
                relative to them (it is rotated into these), about the same
                origin or none.
            axis : int, optional
                Axis along which to append. Passed directly to
                :meth:`ArrayWUnits.append`. Defaults to ``None`` (flatten).

            Returns
            -------
            out : ArrayWFrame
                A new ArrayWFrame containing the concatenated values in this frame.
        """
        # can only append AWF; other is expressed in this value's axes
        if isinstance(other, ArrayWFrame):
            value = self._aligned(other, "append")
        else:
            not_awf_err = (f'Cannot append object of type {type(other)} to ArrayWFrame.')
            raise TypeError(not_awf_err)
        
        # append given AWF and return
        return self._wrap(self.quantity.append(value, axis), self._sum_origin(other))

    def _dimension_name(self):
        """Physical dimension of the units ("Length", "Velocity", ...), or None."""
        units = np.atleast_1d(np.asarray(self.quantity.units, dtype=object)).ravel()
        names = {getattr(getattr(u, "dimensions", None), "name", None) for u in units}
        return names.pop() if len(names) == 1 else None

    def to(self, frame: Frame | str = None, origin: "Body | str | int" = None,
           epochs: "EpochArray | float | np.ndarray" = None) -> Self:
        """ This vector (or vectors) in another frame and/or about another origin.

            Returns a new ArrayWFrame; this one is unchanged. Rotation uses SPICE,
            vectorized over epochs, which are given here because an ArrayWFrame
            carries none.

            What can be converted alone:

            * **Positions** (length, with ``origin`` set): rotated and/or
              shifted to another origin.
            * **Free vectors** (``origin`` None: directions, displacements,
              forces): rotated only.
            * **Velocities:** rotated only between frames fixed relative to each
              other (e.g. ``J2000`` and ``ECLIPJ2000``). Between frames that
              rotate relative to each other (e.g. ``J2000`` and ``IAU_EARTH``) a
              velocity in the new frame picks up a term from its position, and
              its origin follows its position too, so both are refused: convert
              the state instead, with :meth:`Trajectory.to`,
              :meth:`Trajectory.get_states` or
              :meth:`SpiceManager.transform_states`.

            Parameters
            ----------
            frame : Frame or str, optional
                Frame to express the values in. Defaults to the current frame.
                A Frame with an origin also sets the target origin.
            origin : Body, str or int, optional
                Origin to measure positions from. Defaults to the target
                frame's origin, then to the current one.
            epochs : EpochArray, float or array of float, optional
                Epoch of each vector, (N,) for (N, 3) values. Required whenever
                the axes or origin change. Defaults to ``None``.

            Returns
            -------
            ArrayWFrame
                Same shape and units as this one, with the new frame and origin.

            Raises
            ------
            ValueError
                If ``origin`` contradicts the target frame's origin; if epochs
                are missing for a change; if the values are not (3,) or (N, 3);
                if the origin of a vector with none, of a velocity, or of any
                other non-length quantity is changed; if a value with no frame
                is rotated; if a velocity is rotated between frames that rotate
                relative to each other.
        """
        from scarabaeus import SpiceManager

        if self.frame is None and frame is not None:
            raise ValueError("Cannot rotate a value that has no frame.")
        # The target origin: given here, else the target frame's, else this one's
        if frame is not None and not isinstance(frame, Frame):
            frame = Frame(frame)
        frame_origin = None if frame is None else frame.origin
        if (
            origin is not None and frame_origin is not None
            and Frame._origin_key(origin) != Frame._origin_key(frame_origin)
        ):
            raise ValueError(
                f"origin {Frame._origin_label(origin)} contradicts the target frame's origin "
                f"{Frame._origin_label(frame_origin)} ({frame!r})."
            )
        requested = origin if origin is not None else frame_origin
        target_origin = self.origin if requested is None else requested
        target_frame = self.frame if frame is None else frame
        if target_frame is not None:
            target_frame = target_frame.with_origin(target_origin)
        shift = requested is not None and Frame._origin_key(requested) != Frame._origin_key(self.origin)
        rotate = self.frame is not None and not self.frame.same_axes(target_frame)

        if shift and self.origin is None:
            raise ValueError("Cannot change the origin of a vector that has none.")
        if (shift or rotate) and epochs is None:
            raise ValueError("epochs are required to change frame or origin.")
        if not (shift or rotate):
            return ArrayWFrame(self.quantity, target_frame)

        values = np.asarray(self.quantity.values, dtype=float)
        if values.shape[-1] != 3:
            raise ValueError(f"Expected (3,) or (N, 3) values, got shape {values.shape}.")
        units = self.quantity.units

        is_velocity = self._dimension_name() == "Velocity"
        if shift and is_velocity:
            raise ValueError(
                "A velocity's origin follows its position: convert the state "
                "(position and velocity together) with Trajectory.to or "
                "SpiceManager.transform_states."
            )
        if rotate and is_velocity and SpiceManager.frames_rotate_relative(
            self.frame, target_frame, epochs
        ):
            raise ValueError(
                f"{self.frame.name} and {target_frame.name} rotate relative to each "
                "other, so a velocity in the new frame depends on its position: "
                "convert the state (position and velocity together) with "
                "Trajectory.to or SpiceManager.transform_states."
            )

        if shift:
            # Shift in km, then back to this quantity's units
            km = SpiceManager._spc_pos_units
            try:
                values_km = np.asarray(self.quantity.convert_to(km).values, dtype=float)
            except Exception as err:
                raise ValueError("Changing origin needs a length quantity (a position).") from err
            out = SpiceManager.transform_states(
                epochs, values_km, self.origin, self.frame, target_origin, target_frame
            )
            out = ArrayWUnits(out, km).convert_to(units).values
        else:
            # Rotation only: independent of units; any origin names it to SPICE
            out = SpiceManager.transform_states(
                epochs, values, 0, self.frame, 0, target_frame
            )

        return ArrayWFrame(ArrayWUnits(out, units), target_frame)

    def convert_to(self, frame_target: Frame, epoch: EpochArray = None) -> None:
        """ Convert an entire AWF from its current frame to a target frame at given epochs.

            .. deprecated::
                Use :meth:`to`, which returns a new object, handles (N, 3) and
                origin changes, refuses a velocity between rotating frames, and
                is vectorized. ``convert_to`` will be removed.

            Rotation only, in place, for (3,) or (3, N) values, with no check on
            what is rotated: a velocity rotated into a rotating frame this way
            misses the term from its position.

            Parameters
            ----------
            frame_target : Frame
                The target frame to convert to.

            epoch : EpochArray, optional
                Epoch(s) at which the rotation holds: one for a (3,) value, N
                for a (3, N) value. A (3,) value between frames fixed relative
                to each other (``J2000`` and ``ECLIPJ2000``) needs none.
                Defaults to ``None``.

            Raises
            ------
            ValueError
                If the shape is not (3,) or (3, N), the epoch is missing or its
                count does not match, or ``frame_target`` has an origin other
                than this value's (this method does not change origin).

            See Also
            --------
            to : the preferred conversion.
        """
        warnings.warn(
            "ArrayWFrame.convert_to is deprecated and will be removed; use "
            "ArrayWFrame.to(frame=..., epochs=...), which returns a new object.",
            DeprecationWarning, stacklevel=2,
        )
        shape = self.shape  # Get the shape of the quantity

        # Single vector case: (3,)
        if shape == (3,):
            # Ensure epoch is either None or a single value
            if epoch is not None and epoch.size != 1:
                raise ValueError(
                    "Epoch array should have exactly one element for (3,) vector conversion."
                )

            # Compute the rotation matrix. A single epoch reaches here either as
            # a length-1 array or already as the 0-d EpochArray that
            # StateArray.epoch holds; only the former can be indexed.
            if epoch is None:
                from scarabaeus import SpiceManager

                # Any epoch will do between frames fixed relative to each other
                if not SpiceManager.frames_fixed_relative(self.frame, frame_target):
                    raise ValueError(
                        f"Rotating {self.frame.name} to {frame_target.name} needs an "
                        "epoch: the two frames rotate relative to each other."
                    )
                epoch_single = EpochArray(np.array([0.0]), "TDB")[0]
            else:
                epoch_single = epoch if epoch.ndim == 0 else epoch[0]

            R = Frame.get_DCM(self.frame, frame_target, epoch_single)

            # Apply transformation
            transformed_quantity = R @ self.quantity.values

        # Multiple vectors case: (3, N)
        elif shape[0] == 3:
            n_elements = shape[1]

            if epoch is None:
                raise ValueError("Epoch array is required for (3, N) transformations.")

            if epoch.size != n_elements:
                raise ValueError(
                    f"Mismatch: AWF has {n_elements} elements, but {epoch.size} epochs were given."
                )

            # Convert each time step
            transformed_quantity = np.zeros_like(self.quantity.values)
            for ii in range(n_elements):
                R = Frame.get_DCM(self.frame, frame_target, epoch[ii])
                transformed_quantity[:, ii] = R @ self.quantity.values[:, ii]

        else:
            raise ValueError(f"Unsupported AWF shape: {shape}. Must be (3,) or (3, N).")

        # Update frame and quantity
        if frame_target.origin is not None and Frame._origin_key(frame_target.origin) != Frame._origin_key(self.origin):
            raise ValueError(
                "convert_to only rotates; use to(frame=, origin=, epochs=) to change origin."
            )
        self._frame = frame_target.with_origin(self.origin)
        self.__dict__.pop("_origin", None)
        self._quantity = ArrayWUnits(transformed_quantity, self.quantity.units)
