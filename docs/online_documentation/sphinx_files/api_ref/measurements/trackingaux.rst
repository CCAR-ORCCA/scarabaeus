.. SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
.. SPDX-License-Identifier: ISC

``TrackingAux``
===============

The auxiliary data of a real DSN pass, which :class:`~scarabaeus.DopplerReal`
and :class:`~scarabaeus.SequentialRangingReal` need to reproduce their
observables: uplink frequency, turnaround ratio, delays and calibrations, time
tags, outlier flags and the ramp table. The data are checked when they are
built. :meth:`~scarabaeus.Measurement.observed_measurements` builds them from a
TRK-2-34 file and the ``default_*_aux`` methods of the models build them for
simulation.

.. autoclass:: scarabaeus.TrackingAux
    :members:
    :show-inheritance:

.. autoclass:: scarabaeus.DopplerAux
    :members:
    :show-inheritance:

.. autoclass:: scarabaeus.SequentialRangingAux
    :members:
    :show-inheritance:
