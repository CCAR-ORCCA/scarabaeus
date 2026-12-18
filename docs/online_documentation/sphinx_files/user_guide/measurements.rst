.. SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
.. SPDX-License-Identifier: ISC

.. meta::
    :description lang=en:
        The Scarabaeus measurement framework: radiometric and optical models, simulating and reading observations, real DSN data, scheduling and biases.
    :keywords:
        Scarabaeus, measurement model, range, Doppler, optical navigation, DSN, MeasurementSpec, tracking schedule

.. _measurements-framework:

.. create a gold color role
.. raw:: html

    <style> .gold {color:rgb(207 184 124)} </style>

.. role:: gold

=============================
:gold:`Measurement Framework`
=============================
Last revised by G. Fereoli on 2026 OCT 11

A measurement model predicts what an instrument sees from a reference trajectory. The
instrument and the model are separate objects: a :class:`~scarabaeus.GroundStation`,
:class:`~scarabaeus.Camera` or spacecraft observes, and the model carries the physics.
Every model gives the filter the same three things: the observations :math:`O`, the
computed values :math:`C`, and the partials :math:`\tilde{H} = \partial h/\partial X`.

Models
------
All models derive from :class:`~scarabaeus.Measurement`.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Model
     - Instrument
     - Observable
   * - :class:`~scarabaeus.RangeIdeal`, :class:`~scarabaeus.RangeRateIdeal`
     - Ground station
     - Geometric range and range rate
   * - :class:`~scarabaeus.DopplerIdeal`
     - Ground station
     - Doppler shift, two- or three-way (``ground_station_2``)
   * - :class:`~scarabaeus.DiffOneWayRangeIdeal`
     - Two ground stations
     - Difference of the one-way ranges
   * - :class:`~scarabaeus.AngularIdeal`
     - Spacecraft or body
     - Right ascension and declination of a target
   * - :class:`~scarabaeus.SequentialRangingReal`, :class:`~scarabaeus.DopplerReal`
     - Ground station (SPK)
     - DSN tracking data in range units and Hz
   * - :class:`~scarabaeus.CentroidingIdeal`
     - Camera
     - Image centroid of the target (two components)
   * - :class:`~scarabaeus.CustomMeasurement`
     - Any
     - Your own :math:`h(\mathbf r, \mathbf v, p, t)`, with
       :class:`~scarabaeus.CustomParameter` objects

The *ideal* models are instantaneous geometry and are meant for simulation. The *real*
models reproduce the DSN observables (Moyer, 2000): light time solved leg by leg,
ramped frequencies (:class:`~scarabaeus.RampTableManager`), relativistic delay
(``rlt_bodies``), the ET - TAI time transformation (``et_tai_bodies``), solar corona,
electronic delays and media corrections. Both body lists take Jupiter and Saturn at
their system barycentres by default, so the satellite kernels are not needed; pass the
planet centres (``"599"``, ``"699"``) to change that.

Simulate, read, compute
-----------------------
.. code-block:: python

    gs = scb.GroundStation("DSS-14")
    rng = scb.RangeIdeal(name="GS1 Range", instrument=gs, sigma=scb.ArrayWUnits(1e-3, km))

    # simulate on the true trajectory, then read back as observations
    rng.write_observed_measurements(target=truth, epoch_array=epochs, noisy=True,
                                    file_name="meas_range", folder_path_override="data")
    obs = rng.observed_measurements(file_name="data/meas_range.json",
                                    meas_name="meas_ideal", units=km)

    # computed values, partials and residuals on the reference
    _, _, _, comp = rng.computed_measurements(target=ref, epoch_array=epochs, frame=J2000)
    H = np.array(rng.compute_partials(ref, epochs, J2000))
    res = rng.residuals(obs.meas_obs, comp)

A simulated model writes its observations under the block ``"meas_sim"``.
:class:`~scarabaeus.DopplerReal` and :class:`~scarabaeus.SequentialRangingReal` write
``"2W_doppler"`` and ``"2W_sranging"``, the TRK-2-34 names, so a simulated DSN file
reads like a real one; ``observed_measurements`` reads the model's own block when
``meas_name`` is not given. A file these two models wrote before that change is read
with ``meas_name="meas_sim"``.

``do_per_pass=True`` writes one file per pass, as the DSN delivers them. A pass ends
where two consecutive epochs are more than ``pass_gap`` apart (one hour by default),
and each file is named ``<file_name>_<YYDDDHHMM>`` after the UTC time tag of its first
observation. :meth:`~scarabaeus.Measurement.write_tracking_files` puts the Doppler and
the ranging of one station in the same files (``do_combined_files``), one per pass
(``do_per_pass``); both flags default to ``True`` there:

.. code-block:: python

    paths = scb.Measurement.write_tracking_files(
        [(doppler, doppler_epochs), (ranging, ranging_epochs)],
        target=truth, file_name="sim")
    # sim_DSS_35_280391000.json, ...: one per pass, each with a "2W_doppler"
    # and a "2W_sranging" block
    obs = doppler.observed_measurements(paths[0])

A station has one uplink, so its Doppler and ranging share a ramp table: build their
aux data on the same span (``default_doppler_aux``, ``default_seqranging_aux``). Two
simulated models of one station both write ``"meas_sim"`` and cannot share a file;
write them with ``do_combined_files=False``.

``observed_measurements`` returns an :class:`~scarabaeus.ObsData`:
``(meas_time_et, meas_sec, meas_obs, meas_outliers, aux_dict)``. For the real DSN
models ``aux_dict`` (also ``obs.aux``) is a :class:`~scarabaeus.DopplerAux` or
:class:`~scarabaeus.SequentialRangingAux`: the pass's auxiliary data, checked when
read, with one attribute per field (``obs.aux.ul_freq``). Its ``outlier_flag`` is
the same array as ``meas_outliers``, so flags set while editing reach a written
file. The filter never calls these methods directly. It receives a :class:`~scarabaeus.MeasurementSpec`
and rebuilds the :class:`~scarabaeus.MeasurementDataSet` objects on every iteration:

.. code-block:: python

    meas = scb.MeasurementSpec.many(
        scb.MeasurementSpec(model=rng, observed_meas=obs, dataset_name="GS1 Range"),
        scb.MeasurementSpec(model=dop, observed_meas=obs_dop, dataset_name="GS1 Doppler"),
    )

For a covariance analysis, give ``epochs=`` instead of ``observed_meas``.

Tracking schedules
------------------
:class:`~scarabaeus.MeasurementScheduler` builds the models and their simulated
observations from tracking requests, keeping only the epochs where the target is
above the elevation mask:

.. code-block:: python

    scheduler = scb.MeasurementScheduler(target=truth, elevation_mask=15.0, noisy=True)
    range_dss14 = scheduler.schedule(
        "DSS-14", "RangeIdeal", sigma=scb.ArrayWUnits(1e-3, km),
        start="2029 APR 01 00:00:00", end="2029 APR 03 00:00:00",
        cadence=scb.ArrayWUnits(10, minute), hours="02:00-06:00")
    meas = scb.MeasurementSpec.many(range_dss14, doppler_dss63, opnav)

Recurring windows are set with ``weekdays``, ``hours``, ``passes_per_day``,
``pass_cadence`` and ``pass_duration``; ``schedule_many`` takes several requests at
once. Real models cannot be simulated and raise ``RealModelNotSupportedError``.

Real tracking data
------------------
``MeasurementSpec.build`` reads real tracking files directly. Each stream is a
``(file, type, station)`` tuple:

.. code-block:: python

    cfg = scb.MeasurementConfig(
        media_folder="data/media", tropo_seasonal_file_path=tropo_file,
        sigma={"SequentialRangingReal": scb.ArrayWUnits(10.0, km / km),
               "DopplerReal": scb.ArrayWUnits(1e-2, 1 / sec)})
    meas = scb.MeasurementSpec.build([(trk_file, "SequentialRangingReal", dss25),
                                      (trk_file, "DopplerReal", dss25)], config=cfg)

- :class:`~scarabaeus.MeasurementRegistry` is the one table of measurement types,
  shared by ``MeasurementSpec.build`` and :class:`~scarabaeus.MeasurementScheduler`.
  It maps a type name to a model class, a data block, units and a label. Every
  measurement model is in it, and a type is named by its model class only: the
  name (``"SequentialRangingReal"``, ``"DopplerIdeal"``, ``"CustomMeasurement"``)
  or the class itself. Any other spelling raises ``UnknownMeasurementTypeError``,
  which lists the names. ``register`` adds a model of your own under its class
  name.
- A dataset is named ``"<observer> <label>"`` (``"DSS-25 Doppler"``,
  ``"NavCam OpNav"``) whether it is simulated or read from a file; a second one of
  the same observer and type gets a counter (``"DSS-25 Doppler 2"``). A name given
  twice explicitly raises ``DuplicateDatasetError``.
- :class:`~scarabaeus.MeasurementConfig` holds what streams share: sigmas and biases
  per type (model class name) or dataset, media folders, ``sc_transponder_delay_RU``
  and ``extra`` model keywords. A :class:`~scarabaeus.MeasurementStream` overrides any
  of them. A sigma or bias key that names neither a type nor a dataset of the spec
  is reported with a warning, since it has no effect.
- :class:`~scarabaeus.MediaCorrections` (tropospheric and ionospheric delays) is
  attached for each pass date. A correction file that is missing or of the wrong type
  raises instead of being skipped.
- The light time is barycentric by default; ``light_time_frame="geocentric"`` is
  available for spacecraft near the Earth. ``light_time_settings`` sets its tolerance
  and iterations.

Biases and parameters
---------------------
- ``meas_bias`` sets a fixed bias. One value applies to every pass; several give one per
  pass, grouped by ``set_pass_epochs``.
- To estimate a bias, add it to the state instead (``range_bias``, ``range_bias_RU``,
  ``rangerate_bias_Hz``). A state component overrides ``meas_bias``.
- Station, Earth orientation, tide, IAU pole and zenith-delay parameters are covered in
  :ref:`Stations and Body Orientation <orientation-station-estimation>`.

Partials are analytical for every model. ``partials_method="fd"`` switches a model
to finite differences, with steps from ``eps_dict``.

See also
--------
- :ref:`Estimation Framework <estimation-framework>`: how the filters use
  :math:`O - C` and :math:`\tilde{H}`.
- The *Measurement Simulation*, *Ideal MSR* and *Real MSR* tutorials in
  :ref:`Examples <examples>`.
