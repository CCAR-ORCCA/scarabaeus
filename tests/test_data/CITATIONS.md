<!-- SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder -->
<!-- SPDX-License-Identifier: ISC -->
# Testing Data Sources

The SPICE kernels below are public NAIF products from the [NAIF generic kernels](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/) (Acton, C.H., "Ancillary Data Services of NASA's Navigation and Ancillary Information Facility," Planetary and Space Science, Vol. 44, No. 1, pp. 65-70, 1996). All of them are loaded through `kernels/testing_mk.tm`.

| File | Contents | Source |
|---|---|---|
| `kernels/lsk/naif0012.tls` | Leap seconds | NAIF `generic_kernels/lsk` |
| `kernels/spk/de440s.bsp` | Planetary ephemeris DE440 (short) | NAIF `generic_kernels/spk/planets` |
| `kernels/spk/mar097_mars_subset.bsp` | Mars (499) and Phobos (401) about the Mars barycenter, for 1999 DEC 01 – 2000 MAR 01, 2028 JAN 01 – 2028 APR 01 and 2031 JUN 01 – 2031 DEC 01 TDB | Cut from NAIF `mar097.bsp` (`generic_kernels/spk/satellites`) with `spkmerge` |
| `kernels/spk/earthstns_itrf93_201023.bsp` | DSN station locations in ITRF93 | NAIF `generic_kernels/spk/stations` |
| `kernels/fk/earth_topo_201023.tf` | DSN station topocentric frames | NAIF `generic_kernels/fk/stations` |
| `kernels/pck/pck00010.tpc` | IAU body orientation and radii | NAIF `generic_kernels/pck` |
| `kernels/pck/earth_000101_270304_261206.bpc` | High-precision Earth orientation (ITRF93), 2000 JAN 01 – 2027 MAR 04 | NAIF `generic_kernels/pck`, downloaded 2026-12-07 |
| `kernels/pck/earth_200101_990628_predict.bpc` | Predicted Earth orientation (ITRF93), 2020 – 2099. Loaded after the file above, so it wins where both cover a date; the expected values in the frame tests come from it | NAIF `generic_kernels/pck` |
| `kernels/sclk/cas00084.tsc` | Cassini (-82) spacecraft clock, used by the SCLK/CK tests | NAIF Cassini kernels |
| `kernels/fk/earth_bplane.tf` | B-plane frame for the targeting tests | Written for this suite |
| `dynamic_setup/sph_coefficients/Earth_100.json` | Earth gravity field, degree and order 100 | Scarabaeus `data/dynamic_setup/sph_coefficients` |
| `dynamic_setup/sph_coefficients/earth_ggm03.json` | Earth gravity field GGM03 | Scarabaeus `data/dynamic_setup/sph_coefficients` |
