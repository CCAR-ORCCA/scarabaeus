KPL/MK

   Meta-Kernel for Scarabaeus Testing Suite
   ------------------------------------------------------

   Contains the kernels necessary for running the Scarabaeus testing suite.

\begindata

    PATH_VALUES  = ( './tests/test_data/kernels' )
    PATH_SYMBOLS = ( 'KERNELS' )

   KERNELS_TO_LOAD = (
                      '$KERNELS/lsk/naif0012.tls',
                      '$KERNELS/spk/de440s.bsp'
                    )

\begintext

End of meta-kernel file.