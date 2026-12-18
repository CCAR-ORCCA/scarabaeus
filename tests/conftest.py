# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
"""
Scarabaeus main testing suite configuration. Performs setup necessary
to run

Setup includes:
    - check for necessary testing data and generate it if missing
    - clear kernel pool and load SPICE metakernel for each module
"""
import scarabaeus as scb

from pathlib import Path
from dataclasses import dataclass

import pytest
# from hypothesis import strategies as st

@pytest.fixture(scope = 'session', autouse = True)
def tests_setup(test_data):
    """ Initialize tests. """
    print(f'\n{"+"*80}\n{" "*27}Starting Scarabaeus Tests\n')

    # clear kernel pool
    scb.SpiceManager.clear_kernels()

    # break if missing files, otherwise load metakernel
    mk_path = test_data / 'kernels/testing_mk.tm'
    if mk_path.exists():
        scb.SpiceManager.load_kernel_from_mkfile(mk_path)
        scb.SpiceManager.print_kernels()
    else:
        pytest.exit('Could not find testing meta kernel.')

    print(f'\n{" "*25}Finished Scarabaeus Test Setup\n{"+"*80}')

@pytest.fixture(scope = 'session')
def test_data() -> Path:
    """ Testing data directory. """
    return Path(__file__).parent / 'test_data'

# region Test Constants
@dataclass(frozen = True)
class TestConstants():
    """ Shared values across tests. """

    epoch_0: int = 0
    """ Basic initial epoch. """

    epoch_f :int = 3600
    """ Basic final epoch. 1 hour after initial epoch. """

@pytest.fixture(scope = 'session')
def test_constants() -> TestConstants:
    """ Shared testing values. Defined in tests/conftest.py """
    return TestConstants()


import spiceypy as spice
@pytest.fixture(autouse=True)
def guard_kernel_pool(request):
    before = {spice.kdata(i, 'ALL')[0] for i in range(spice.ktotal('ALL'))}
    yield
    after = {spice.kdata(i, 'ALL')[0] for i in range(spice.ktotal('ALL'))}
    if after != before:
        pytest.fail(
            f"{request.node.nodeid} changed the kernel pool\n"
            f"  unloaded: {sorted(before - after)}\n"
            f"  loaded:   {sorted(after - before)}",
            pytrace=False,
        )

# endregion

# region Strategies
# @dataclass(frozen = True)
# class TestStrats():
#     def random_upper_lower(self, word: str) -> st.SearchStrategy[str]:
#         """ Random upper/lower case variations of the given word. """
#         return st.lists(st.booleans(), 
#                         min_size = len(word),
#                         max_size = len(word)).map(
#                             lambda flags: ''.join(c.upper() if f 
#                                                   else c.lower() for c, f 
#                                                   in zip(word, flags)))

# @pytest.fixture(scope = 'session')
# def test_strategies() -> TestStrats:
#     """ Shared testing values. Defined in tests/conftest.py """
#     return TestStrats()

# endregion


#             "meas": [-8445848561.5, -8445848522.9, -8445848484.3],
#             "spice_id": [35, 35, 35],
# def trk_data_json(tmp_path_factory):
#     """Generate tracking config used in measurement tests."""
#     data = {
#         "name": "beno",
#         "2W_doppler": {
#             "year": [2018, 2018, 2018],
#             "doy": [102, 102, 102],
#             "sec": [134516, 180000, 225501],
#             "outlier_flag": [0, 0, 0],
#             "scft_transpd_delay": [0.0, 0.0, 0.0],
#             "array_delay": [0.0, 0.0, 0.0],
#             "rcv_time_tag_delay": [0.0, 0.0, 0.0],
#             "transmit_time_tag_delay": [0.0, 0.0, 0.0],
#         },
#         "2W_sranging": {
#             "year": [2018, 2018, 2018],
#             "doy": [102, 102, 102],
#             "sec": [134516, 180000, 225501],
#             "meas": [-1, -1, -1],
#             "spice_id": [35, 35, 35],
#             "outlier_flag": [0, 0, 0],
#         },
#         "aux_SFDU_9": {
#             "year": [2018, 2018, 2018],
#             "doy": [102, 102, 102],
#             "sec": [134516, 180000, 225501],
#             "ramp_freq": [
#                 6184394368.0,
#                 6184394368.0,
#                 76184394368.0,
#             ],
#             "ramp_rate": [0.0, 0.0, 0.0],
#             "ramp_type": [3, 0, 1],
#         },
#         "aux_SFDU_0": {
#             "year": [2018, 2018, 2018],
#             "doy": [102, 102, 102],
#             "sec": [134516, 180000, 225501],
#             "exc_scalar_num": [1, 1, 1],
#             "exc_scalar_den": [16, 16, 16],
#             "rng_modulo": [1, 1, 1],
#             "rng_type": [0, 0, 0],
#         },
#         "aux_SFDU_7": {
#             "year": [2018, 2018, 2018],
#             "doy": [102, 102, 102],
#             "sec": [59320.0, 59444.0, 59568.0],
#             "rng_modulo": [1048576, 1048576, 1048576],
#             "exc_scalar_num": [221, 221, 221],
#             "exc_scalar_den": [23968, 23968, 23968],
#             "ul_stn_cal": [0.0, 0.0, 0.0],
#             "dl_stn_cal": [0.0, 0.0, 0.0],
#             "ul_freq": [0.0, 0.0, 0.0],
#             "rng_type": [1, 1, 1],
#             "outlier_flag": [0, 0, 0],
#         },
#         "aux_SFDU_16": {
#             "year": [2018, 2018, 2018],
#             "doy": [102, 102, 102],
#             "sec": [59320.0, 59444.0, 59568.0],
#             "Tc": [60.0, 60.0, 60.0],
#             "M2_num": [880, 880, 880],
#             "M2_den": [749, 749, 749],
#             "outlier_flag": [0, 0, 0],
#         },
#         "aux_SFDU_2": {
#             "year": [2018, 2018, 2018],
#             "doy": [102, 102, 102],
#             "sec": [59320.0, 59444.0, 59568.0],
#             "ul_zheight_corr": [0.0, 0.0, 0.0],
#             "ul_cal_freq": [0.0, 0.0, 0.0],
#         },
#         "aux_SFDU_3": {
#             "year": [2018, 2018, 2018],
#             "doy": [102, 102, 102],
#             "sec": [59320.0, 59444.0, 59568.0],
#             "dl_zheight_corr": [0.0, 0.0, 0.0],
#         },
#     }

#     # place in temp directory
#     trk_path = tmp_path_factory.mktemp("data") / "trk_data.json"
#     trk_path.write_text(json.dumps(data))

#     # return file path when requested
#     return trk_path

# def earth_config_json(tmp_path_factory):
#     """
#     Creates a temporary JSON config for SHG tests.
#     """
#     data = {
#         "BodyName": "Earth",
#         "ReferenceRadius": 6378.14,
#         "GravitationalParameter": 398600.435436,
#         "Normalized": False,
#         "MaxDegree": 100,
#         "Coefficients": [
#             {"degree": 0, "order": 0, "Cnm": 9.9968e-01, "Snm": 0.0},
#             {"degree": 1, "order": 0, "Cnm": 3.4757e-05, "Snm": 0.0},
#         ],
#     }

#     # place in temp directory
#     config_path = tmp_path_factory.mktemp("data") / "earth_config.json"
#     config_path.write_text(json.dumps(data))

#     # return file path when requested
#     return config_path

# def media_corr_json(tmp_path_factory):
#     """
#     Creates a temporary JSON config for media correction tests.
#     """
#     data = {
#         "aux_name": "1972",
#         "aux_tropo": {
#             "C1": [
#                 31557600.0,
#                 31557600.0,
#                 31557600.0,
#                 31557600.0,
#                 31557600.0,
#                 31557600.0,
#             ],
#             "C2": [0.087, 2.0521, 0.1149, 2.1579, 0.1255, 2.1094],
#         },
#     }

#     # place in temp directory
#     config_path = tmp_path_factory.mktemp("data") / "media_corr_config.json"
#     config_path.write_text(json.dumps(data))

#     # return file path when requested
#     return config_path

# def earth_bplane_(tmp_path_factory):
#     """
#     Creates a temporary SPICE frame kernel defining the Earth B-plane frame for testing.
#     """
#     fk_content = r"""
        # \begindata
        # FRAME_EARTH_BPLANE   = 12345678
        # FRAME_12345678_NAME   = 'EARTH_BPLANE'
        # FRAME_12345678_CLASS   = 5
        # FRAME_12345678_CLASS_ID   = 12345678
        # FRAME_12345678_CENTER   = '3'
        # FRAME_12345678_RELATIVE   = 'J2000'
        # FRAME_12345678_DEF_STYLE   = 'PARAMETERIZED'
        # FRAME_12345678_FAMILY   = 'TWO-VECTOR'

        # FRAME_12345678_PRI_AXIS   = 'Z'
        # FRAME_12345678_PRI_VECTOR_DEF   = 'OBSERVER_TARGET_VELOCITY'
        # FRAME_12345678_PRI_OBSERVER   = '3'
        # FRAME_12345678_PRI_TARGET   = '301'
        # FRAME_12345678_PRI_ABCORR   = 'NONE'
        # FRAME_12345678_PRI_FRAME   = 'J2000'

        # FRAME_12345678_SEC_AXIS   = '-Y'
        # FRAME_12345678_SEC_VECTOR_DEF   = 'CONSTANT'
        # FRAME_12345678_SEC_SPEC   = 'RECTANGULAR'
        # FRAME_12345678_SEC_VECTOR = (0, 0, 1)
        # FRAME_12345678_SEC_FRAME   = 'J2000'
        # FRAME_12345678_FREEZE_EPOCH   = @2029-APR-13/21:48:32.902099

        # \begintext

        # End of FK File.
#         """

#     fk_file = tmp_path_factory.mktemp("data") / "earth_bplane.tf"
#     fk_file.write_text(fk_content)

#     # return file path when requested
#     return fk_file

# def meas_data_json(tmp_path_factory):
#     """Creates a temporary directory for measurement data file."""

    # data = {
    #     "name": "ideal_range",
    #     "meas_ideal": {
    #         "year": [2028, 2028, 2028],
    #         "doy": [39, 39, 39],
    #         "sec": [
    #             19868.24503994,
    #             19928.24503994,
    #             19988.245039821,
    #         ],
    #         "meas": [20000.0, 21000.0, 22000.0],
    #         "spice_id": 399014,
    #         "outlier_flag": [0, 0, 0],
    #     },
    # }
#     meas_path = tmp_path_factory.mktemp("data") / "meas_ideal.json"
#     meas_path.write_text(json.dumps(data))

#     # return file path when requested
#     return meas_path
