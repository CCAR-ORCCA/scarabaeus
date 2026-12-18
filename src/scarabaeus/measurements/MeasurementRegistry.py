# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import Units

from dataclasses import dataclass
from typing import Any, Optional

# define units
km, sec, rad, Hz = Units.get_units(["km", "sec", "rad", "Hz"])


@dataclass(frozen=True)
class MeasurementType:
    """
    What a measurement type implies.

    One entry of :class:`~scarabaeus.MeasurementRegistry`. It describes one
    measurement model, real or simulated. Its name is the name of the model
    class, so the type a stream asks for, the class that is built and the
    ``measurement_type`` its datasets carry are one string.

    Attributes
    ----------
    model_class : type
        Measurement model to build. Its ``__name__`` is the type name.
    meas_name : str
        Block within the measurement file holding this measurement.
    units : Units or None
        Units the observations are read in. Keeping these with the type is
        what stops a sigma being built in one unit and the observations in
        another, which is easy to do when both are written out by hand.
        ``None`` takes the units the file or the model records.
    label : str
        Human-readable name of the observable, used to name datasets
        (``"<observer> <label>"``) and to title residual plots. Shared by the
        real and the simulated model of one observable, so both give the same
        dataset-name pattern.
    real : bool
        True for real tracking data, False for simulated.
    observer : str, optional
        What takes the measurement: ``"station"`` (a ground station),
        ``"camera"`` or ``"body"`` (the spacecraft or station observing).
        ``None`` accepts any observer.
    """

    model_class: Any
    meas_name: str
    units: Any
    label: str
    real: bool = True
    observer: Optional[str] = None

    # region Methods
    @property
    def name(self) -> str:
        """The type name: the model class name, which is also the
        ``measurement_type`` the datasets of this model carry."""
        return self.model_class.__name__

    @property
    def variant(self) -> str:
        """``"real"`` or ``"ideal"``."""
        return "real" if self.real else "ideal"

    def dataset_base_name(self, observer) -> str:
        """Return the default dataset name of this type for an observer.

        Parameters
        ----------
        observer : object
            The observer, or its name.

        Returns
        -------
        str
            ``"<observer name> <label>"``.
        """
        return f"{getattr(observer, 'name', observer)} {self.label}"

    # endregion Methods


# class definition
class MeasurementRegistry:
    """
    The table of measurement types, the only one in the package.

    Maps the name of a measurement type onto the
    :class:`~scarabaeus.MeasurementType` describing it: model class, data
    block, units, dataset label, and whether it is the real or the simulated
    model. :meth:`~scarabaeus.MeasurementSpec.build`,
    :class:`~scarabaeus.MeasurementScheduler` and the residual plots all read
    this table, so a type name means the same model everywhere.

    A measurement type is named by its model class, and only by it: the name
    a stream gives (``meas_type``), the class that is built and the
    ``measurement_type`` its datasets carry are the same string. Every model
    of the package is registered:

    ===========================  =========  ===========  ========
    name                         variant    label        observer
    ===========================  =========  ===========  ========
    ``RangeIdeal``               ideal      Range        station
    ``RangeRateIdeal``           ideal      Range Rate   station
    ``DopplerIdeal``             ideal      Doppler      station
    ``DopplerReal``              real       Doppler      station
    ``DiffOneWayRangeIdeal``     ideal      DOR          station
    ``SequentialRangingReal``    real       Range        station
    ``CentroidingIdeal``         ideal      OpNav        camera
    ``AngularIdeal``             ideal      Angular      body
    ``CustomMeasurement``        ideal      Custom       any
    ===========================  =========  ===========  ========

    :meth:`resolve` takes the name or the model class.

    Every method is a static method: there is one table per process, not one
    per instance, and :meth:`resolve` and :meth:`register` both work on it.

    See Also
    --------
    scarabaeus.MeasurementConfig : Settings shared across streams.
    scarabaeus.MeasurementStream : One stream, named by type.
    scarabaeus.MeasurementSpec : Consumes the registry to build a filter-ready
        spec.
    scarabaeus.MeasurementScheduler : Consumes the registry to simulate
        observations.

    Notes
    -----
    The table is built on first use rather than at import, because building it
    means importing every model class and this module is imported during
    package initialisation.

    Examples
    --------
    .. code-block:: python

        import scarabaeus as scb

        scb.MeasurementRegistry.resolve("DopplerReal")     # by name
        scb.MeasurementRegistry.resolve(scb.DopplerIdeal)  # by class

        scb.MeasurementRegistry.register(
            scb.MeasurementType(MyRange, "meas_sim", km, "Range", real=False),
        )
        spec = scb.MeasurementSpec.build([(file, "MyRange", station)])
    """

    # region Exceptions
    class UnknownMeasurementTypeError(KeyError, ValueError):
        """Raised when a measurement type is not registered."""

        def __str__(self) -> str:
            # KeyError would print the repr of the message
            return str(self.args[0]) if self.args else ""

    class DuplicateDatasetError(ValueError):
        """Raised when a dataset name given explicitly is already taken."""

    # endregion Exceptions

    # Built on first use by _build(). A class attribute rather than a module
    # global so it is namespaced with what uses it, and so a test that
    # registers a type can put it back (``MeasurementRegistry._cache = None``).
    _cache = None

    # region Methods
    @staticmethod
    def _build() -> dict:
        """
        Construct the default table.

        Returns
        -------
        dict
            ``{name: MeasurementType}`` for the built-in models, keyed by model
            class name.

        Notes
        -----
        The model imports are local because this module is imported during
        package initialisation, and importing the models there would make the
        import circular.
        """
        from scarabaeus.measurements.RangeIdeal import RangeIdeal
        from scarabaeus.measurements.RangeRateIdeal import RangeRateIdeal
        from scarabaeus.measurements.DopplerIdeal import DopplerIdeal
        from scarabaeus.measurements.DopplerReal import DopplerReal
        from scarabaeus.measurements.DiffOneWayRangeIdeal import DiffOneWayRangeIdeal
        from scarabaeus.measurements.SequentialRangingReal import SequentialRangingReal
        from scarabaeus.measurements.CentroidingIdeal import CentroidingIdeal
        from scarabaeus.measurements.AngularIdeal import AngularIdeal
        from scarabaeus.measurements.CustomMeasurement import CustomMeasurement

        entries = (
            MeasurementType(RangeIdeal, "meas_sim", km, "Range", real=False,
                            observer="station"),
            MeasurementType(RangeRateIdeal, "meas_sim", km / sec, "Range Rate", real=False,
                            observer="station"),
            MeasurementType(DopplerIdeal, "meas_sim", Hz, "Doppler", real=False,
                            observer="station"),
            MeasurementType(DopplerReal, "2W_doppler", 1 / sec, "Doppler", real=True,
                            observer="station"),
            MeasurementType(DiffOneWayRangeIdeal, "meas_sim", sec, "DOR", real=False,
                            observer="station"),
            MeasurementType(SequentialRangingReal, "2W_sranging", km / km, "Range", real=True,
                            observer="station"),
            # units None: a centroid is read in the units its file records
            MeasurementType(CentroidingIdeal, "meas_sim", None, "OpNav", real=False,
                            observer="camera"),
            MeasurementType(AngularIdeal, "meas_sim", rad, "Angular", real=False,
                            observer="body"),
            # units None and any observer: both are the user's, set on the model
            MeasurementType(CustomMeasurement, "meas_sim", None, "Custom", real=False),
        )
        return {entry.name: entry for entry in entries}

    @staticmethod
    def all() -> dict:
        """
        The whole table, keyed by type name.

        Returns
        -------
        dict
            The live table, not a copy: mutating it changes what later lookups
            see. Prefer :meth:`register` for that.
        """
        if MeasurementRegistry._cache is None:
            MeasurementRegistry._cache = MeasurementRegistry._build()
        return MeasurementRegistry._cache

    @staticmethod
    def register(spec: MeasurementType) -> None:
        """
        Add a measurement type, or replace the one of the same model.

        Lets a new measurement model be used by
        :meth:`~scarabaeus.MeasurementSpec.build`,
        :class:`~scarabaeus.MeasurementScheduler` and the residual plots
        without editing this module.

        Parameters
        ----------
        spec : MeasurementType
            What the type implies: model class, data block, units, label. It
            is registered under the model class name, which streams then use
            as their ``meas_type``.
        """
        MeasurementRegistry.all()[spec.name] = spec

    @staticmethod
    def resolve(measurement_type) -> MeasurementType:
        """
        Return the registry entry a measurement type names.

        The one resolver of the package: :meth:`get`,
        :meth:`~scarabaeus.MeasurementSpec.build` and
        :meth:`~scarabaeus.MeasurementScheduler.resolve_measurement_type` all
        come here.

        Parameters
        ----------
        measurement_type : str, type or MeasurementType
            The model class name (``"SequentialRangingReal"``), exactly as
            the class is spelled; the model class itself; or an entry,
            returned as is.

        Returns
        -------
        MeasurementType
            The entry.

        Raises
        ------
        MeasurementRegistry.UnknownMeasurementTypeError
            If no model of that name, or no such class, is registered. Also a
            ``KeyError``. The message lists the registered names.
        """
        if isinstance(measurement_type, MeasurementType):
            return measurement_type
        table = MeasurementRegistry.all()
        if isinstance(measurement_type, type):
            entry = table.get(measurement_type.__name__)
            if entry is not None and entry.model_class is measurement_type:
                return entry
            label = measurement_type.__name__
        else:
            entry = table.get(measurement_type) if isinstance(measurement_type, str) else None
            if entry is not None:
                return entry
            label = str(measurement_type)
        raise MeasurementRegistry.UnknownMeasurementTypeError(
            f"Unknown measurement type '{label}'. A measurement type is the "
            f"name of its model class, one of {sorted(table)}; a model of your "
            "own is added with MeasurementRegistry.register()."
        )

    @staticmethod
    def get(name) -> MeasurementType:
        """
        Look up one measurement type. Same as :meth:`resolve`.

        Parameters
        ----------
        name : str, type or MeasurementType
            The model class name, the class, or an entry.

        Returns
        -------
        MeasurementType
            The entry.

        Raises
        ------
        MeasurementRegistry.UnknownMeasurementTypeError
            If *name* is not registered. A ``KeyError`` whose message lists
            the names that are, since a typo here is otherwise reported much
            later as a missing model.
        """
        return MeasurementRegistry.resolve(name)

    @staticmethod
    def describe(type_tag: str) -> str:
        """
        Return the printable name of a dataset's ``measurement_type``.

        What the residual plots group and title by, so they never read a
        dataset name.

        Parameters
        ----------
        type_tag : str
            :attr:`~scarabaeus.MeasurementDataSet.measurement_type`: a model
            class name, followed by a component for a two-component model
            (``"CentroidingIdeal sample"``).

        Returns
        -------
        str
            The label of the registered type with that model, with the
            component kept (``"Range"``, ``"OpNav sample"``). A tag no
            registered model carries is returned unchanged, so a model that
            was never registered is still plotted, under its own tag.
        """
        tag = str(type_tag)
        model, _, component = tag.partition(" ")
        entry = MeasurementRegistry.all().get(model)
        if entry is None:
            return tag
        return f"{entry.label} {component}" if component else entry.label

    @staticmethod
    def dataset_name(base: str, taken=(), name: str = None) -> str:
        """
        Name one dataset. The one naming rule and duplicate policy of the
        package, shared by :meth:`~scarabaeus.MeasurementSpec.build` and
        :meth:`~scarabaeus.MeasurementScheduler.schedule`.

        Parameters
        ----------
        base : str
            Default name, ``"<observer> <label>"`` from
            :meth:`~scarabaeus.MeasurementType.dataset_base_name`. Not read
            when ``name`` is given.
        taken : collection of str, optional
            Names already in use. Defaults to none.
        name : str, optional
            Name asked for explicitly. Defaults to ``None``.

        Returns
        -------
        str
            ``name`` when given. Otherwise ``base``, followed by the first of
            `` 2``, `` 3``, ... that is free when ``base`` is taken (the same
            observer and type scheduled or read again).

        Raises
        ------
        MeasurementRegistry.DuplicateDatasetError
            If ``name`` is given and already taken. Solutions are keyed by
            dataset name, so two datasets cannot share one, and a name written
            by hand is not silently changed.
        """
        if name is not None:
            if name in taken:
                raise MeasurementRegistry.DuplicateDatasetError(
                    f"The dataset name '{name}' is already taken; pick another."
                )
            return name
        candidate, count = base, 1
        while candidate in taken:
            count += 1
            candidate = f"{base} {count}"
        return candidate

    @staticmethod
    def assign_dataset_names(streams) -> list:
        """
        Name every stream, keeping the names unique.

        Applies :meth:`dataset_name` to each stream in turn. Streams that
        share a station and a type would otherwise collide, which matters
        because solutions are keyed by dataset name.

        Parameters
        ----------
        streams : sequence of MeasurementStream
            The streams to name. A stream that carries a ``name`` keeps it;
            generated names step around every explicit one.

        Returns
        -------
        list of str
            One name per stream, in the order given.

        Raises
        ------
        MeasurementRegistry.DuplicateDatasetError
            If two streams carry the same explicit name.
        """
        taken = set()
        for stream in streams:
            if stream.name is not None:
                taken.add(MeasurementRegistry.dataset_name(None, taken, stream.name))

        names = []
        for stream in streams:
            if stream.name is None:
                type_spec = MeasurementRegistry.resolve(stream.meas_type)
                name = MeasurementRegistry.dataset_name(stream.default_name(type_spec), taken)
                taken.add(name)
                names.append(name)
            else:
                names.append(stream.name)
        return names

    # endregion Methods
