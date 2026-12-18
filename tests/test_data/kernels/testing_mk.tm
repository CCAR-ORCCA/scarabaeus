KPL/MK

   Meta-Kernel for Scarabaeus Testing Suite
   ------------------------------------------------------

   Contains the kernels necessary for running the Scarabaeus testing suite.

\begindata

    PATH_VALUES  = ( './tests/test_data/kernels' )
    PATH_SYMBOLS = ( 'KERNELS' )

   KERNELS_TO_LOAD = (
                      '$KERNELS/lsk/naif0012.tls',
                      '$KERNELS/spk/de440s.bsp',
                      '$KERNELS/spk/mar097_mars_subset.bsp',
                      '$KERNELS/pck/pck00010.tpc',
                      '$KERNELS/pck/earth_000101_270304_261206.bpc',
                      '$KERNELS/pck/earth_200101_990628_predict.bpc',
                      '$KERNELS/spk/earthstns_itrf93_201023.bsp',
                      '$KERNELS/fk/earth_topo_201023.tf',
                      '$KERNELS/sclk/cas00084.tsc'
                    )

\begintext

End of meta-kernel file.