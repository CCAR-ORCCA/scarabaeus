# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
from scarabaeus import Instrument, ArrayWUnits, Units

import scarabaeus.utils.NumpyWrapper as np

#------------------#
#  Generate Units  #
#------------------#
km = Units.get_units("km")

#--------------------#
#  Class Definition  #
#--------------------#
class Antenna(Instrument):
    """ Defines an antenna for receiving and transmitting radiometric data for navigation.

    The turn-around ratio :math:`M_2` is the carrier frequency multiplier
    applied by the spacecraft transponder.  For the Doppler observable the
    transponder receives the uplink at :math:`f_U` and retransmits at
    :math:`f_D = M_2\\,f_U`.  The default X-band value is

    .. math::

        M_2 = \\frac{880}{749} \\approx 1.1749

    The phase-center offset :math:`\\mathbf{p}_b` is the position of the
    antenna phase center relative to the spacecraft center of mass, in the
    spacecraft-fixed frame. The real radiometric models
    (:class:`~scarabaeus.SequentialRangingReal`, :class:`~scarabaeus.DopplerReal`)
    place the light-time endpoint at the phase center rather than at the
    center of mass,

    .. math::

        \\mathbf{r}_{ant}(t_2) = \\mathbf{r}_{CoM}(t_2) + C(t_2)\\,\\mathbf{p}_b,

    with :math:`C` the rotation from the spacecraft-fixed frame to J2000 given
    by the spacecraft attitude, see :meth:`~scarabaeus.Measurement._antenna_offset_state`.
    The phase center moves at :math:`\\dot{\\mathbf{r}}_{CoM} + \\dot{C}\\,\\mathbf{p}_b`
    (:meth:`~scarabaeus.Measurement._offset_kinematics`), and with a
    ``"nadirPointingSun"`` attitude :math:`C` follows the spacecraft state, which
    the partials carry. The offset is estimable as ``antenna_phase_center_offset``; this value is
    its nominal when that state is not estimated. The ideal models are
    geometric and ignore it.

    Parameters
    ----------
    name : str
        The name of the Antenna object.

    turn_ratio : float, optional
        Transponder ratio between received and transmitted frequencies. Defaults to Xband value from Moyer: ``880.0 / 749.0``.

    phase_center_offset : ArrayWUnits or array_like, optional
        Phase-center position relative to the spacecraft center of mass in the
        spacecraft-fixed frame. Bare values are km. Defaults to ``None``, the
        phase center at the center of mass.

    spice_id : int or str, optional
        The NAIF ID code of the object. May be given as an integer ID or as a string. Defaults to ``None``.

    See Also
    --------
    scarabaeus.Instrument : Parent class for all spacecraft instruments.
    scarabaeus.DopplerIdeal : Uses turn_ratio to model the Doppler observable.
    scarabaeus.DopplerReal : Uses turn_ratio in the RTLT Doppler formulation.
    """
    #-------------#
    # Constructor #
    #-------------#
    def __init__(self,
                 name : str,
                 turn_ratio : float = 880.0/749.0,
                 phase_center_offset : ArrayWUnits = None,
                 spice_id : int | str = None):
        # parent class initialization
        super().__init__(name, spice_id, measurement_type = None)

        # rest of the class properties
        self._turn_ratio = turn_ratio
        self.phase_center_offset = phase_center_offset
    
    #----------------------#
    # region    Properties #
    #----------------------#
    @property
    def turn_ratio(self) -> float:
        """Turn-around ratio between transmitted and received frequency at the transponder."""
        return self._turn_ratio

    @property
    def phase_center_offset(self) -> ArrayWUnits | None:
        """Phase-center offset from the center of mass in the spacecraft-fixed frame [km], or None.

        Returns a copy. Assign three finite lengths (ArrayWUnits or km values),
        or None to place the phase center at the center of mass.
        """
        if self._phase_center_offset is None:
            return None
        return ArrayWUnits(self._phase_center_offset.copy(), km)

    @phase_center_offset.setter
    def phase_center_offset(self, value):
        if value is None:
            self._phase_center_offset = None
            return
        # Strip units: stored in km
        if hasattr(value, "convert_to"):
            value = value.convert_to(km).values
        value = np.asarray(value, dtype=float)
        # Exactly three finite body-frame components
        if value.shape != (3,) or not np.all(np.isfinite(value)):
            raise ValueError("phase_center_offset must contain three finite Cartesian lengths")
        # Own copy, so the caller's array cannot change it afterwards
        self._phase_center_offset = value.copy()

    # endregion Properties #
    #----------------------#

    #----------------#
    # region Methods #
    #----------------#