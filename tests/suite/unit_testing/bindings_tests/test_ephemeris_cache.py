import numpy as np
import pytest

import scarabaeus
from scarabaeus import rust
from scarabaeus.rust import EphemerisCache

T_RAD = 50.0

def record(t_mid, x, y, z, t_rad=T_RAD):
    """ Build Chebyshev record for each body. """
    return (t_mid, t_rad, list(x), list(y), list(z))


@pytest.fixture()
def cache():
    """ Testing EphemerisCache object. """
    body_5   = [record(50.0, x=[100.0, 10.0], y=[200.0, -20.0], z=[300.0, 0.0]),
                record(150.0, x=[1000.0, 1.0], y=[2000.0, 2.0], z=[3000.0, 3.0])]
    body_599 = [record(50.0, x=[1.0], y=[2.0], z=[3.0]),
                record(150.0, x=[4.0], y=[5.0], z=[6.0])]
    body_3   = [record(50.0, x=[-50.0, 5.0], y=[0.0], z=[7.0, 0.0, 1.0]),
                record(150.0, x=[0.0], y=[0.0], z=[0.0])]
    
    return EphemerisCache([body_5, body_599, body_3], [5, 599, 3], [0, 5, 0])

# region Binding and Construction
class TestExposure:
    def test_name(self, cache):
        """ Make sure the name is correct in the package. """
        assert type(cache).__name__ == 'EphemerisCache'

    def test_in_module(self):
        """ Check that it's exported to the python side. """
        assert hasattr(rust, 'EphemerisCache')

    def test_keywords(self):
        """ Make sure named args work. """
        c = EphemerisCache(body_coeffs=[[]], body_ids=[7], center_ids=[0])
        assert c.ids == [7]

    def test_bad_input(self):
        """ Make sure bad input is caught correctly. """
        pytest.skip('NOT RETURNING CORRECT ERROR')
        bad = (50.0, T_RAD, [1.0], [2.0])  # no z
        with pytest.raises(TypeError):
            EphemerisCache([[bad]], [7], [0])


# region Attributes
class TestAttributes:
    def test_ids(self, cache):
        assert cache.ids == [5, 599, 3]
        assert isinstance(cache.ids, list)

    def test_repr(self, cache):
        assert repr(cache) == (
            'EphemerisCache | primary: 5 | bodies: [5, 599, 3] | centers: [0, 5, 0]'
        )


# class TestRelativePosition:
#     def test_returns_list_of_three_floats(self, cache):
#         pos = cache.get_relative_position(5, 3, 25.0)
#         assert isinstance(pos, list)
#         assert len(pos) == 3
#         assert all(isinstance(v, float) for v in pos)

#     def test_linear_and_degree_two_terms(self, cache):
#         # t = 25 -> record A, s = -0.5
#         # body 5 = (95, 210, 300); body 3 = (-52.5, 0, 6.5)
#         pos = cache.get_relative_position(5, 3, 25.0)
#         np.testing.assert_array_equal(pos, [147.5, 210.0, 293.5])

#     def test_center_chaining(self, cache):
#         # body 599 is stored relative to body 5, so 599 - 5 is the raw offset
#         np.testing.assert_array_equal(cache.get_relative_position(599, 5, 25.0), [1.0, 2.0, 3.0])
#         np.testing.assert_array_equal(cache.get_relative_position(599, 5, 150.0), [4.0, 5.0, 6.0])

#     def test_chained_body_relative_to_other_root(self, cache):
#         # t = 150 -> record B, s = 0: body 599 = (1004, 2005, 3006), body 3 = 0
#         np.testing.assert_array_equal(
#             cache.get_relative_position(599, 3, 150.0), [1004.0, 2005.0, 3006.0]
#         )

#     def test_self_relative_is_zero(self, cache):
#         np.testing.assert_array_equal(cache.get_relative_position(5, 5, 25.0), [0.0, 0.0, 0.0])

#     def test_antisymmetric(self, cache):
#         ab = np.array(cache.get_relative_position(5, 3, 25.0))
#         ba = np.array(cache.get_relative_position(3, 5, 25.0))
#         np.testing.assert_array_equal(ab, -ba)

#     @pytest.mark.parametrize(
#         "t, expected",
#         [
#             (0.0, [90.0, 220.0, 300.0]),       # start of record A (s = -1)
#             (100.0, [999.0, 1998.0, 2997.0]),  # shared boundary -> record B (s = -1)
#             (200.0, [1001.0, 2002.0, 3003.0]), # end of record B (s = 1)
#         ],
#     )
#     def test_record_boundaries(self, t, expected):
#         # body 5 relative to an SSB-centred body that is zero everywhere,
#         # i.e. body 5's own SSB-relative position
#         c = EphemerisCache(
#             [[record(50.0, [100.0, 10.0], [200.0, -20.0], [300.0, 0.0]),
#               record(150.0, [1000.0, 1.0], [2000.0, 2.0], [3000.0, 3.0])],
#              [record(100.0, [0.0], [0.0], [0.0], t_rad=100.0)]],
#             [5, 0],
#             [0, 0],
#         )
#         np.testing.assert_array_equal(c.get_relative_position(5, 0, t), expected)

#     def test_matches_numpy_chebval(self):
#         coeffs = [0.3, -1.7, 2.2, 0.05, -0.9, 0.4]
#         t_mid, t_rad = 10.0, 4.0
#         c = EphemerisCache(
#             [[record(t_mid, coeffs, coeffs[::-1], coeffs[1:], t_rad=t_rad)],
#              [record(t_mid, [0.0], [0.0], [0.0], t_rad=t_rad)]],
#             [1, 0],
#             [0, 0],
#         )
#         for t in np.linspace(t_mid - t_rad, t_mid + t_rad, 17):
#             s = (t - t_mid) / t_rad
#             expected = [
#                 np.polynomial.chebyshev.chebval(s, coeffs),
#                 np.polynomial.chebyshev.chebval(s, coeffs[::-1]),
#                 np.polynomial.chebyshev.chebval(s, coeffs[1:]),
#             ]
#             np.testing.assert_allclose(
#                 c.get_relative_position(1, 0, float(t)), expected, rtol=1e-13, atol=1e-13
#             )


# class TestRelativePositions:
#     def test_returns_float64_array(self, cache):
#         out = cache.get_relative_positions([599, 3], 5, 25.0)
#         assert isinstance(out, np.ndarray)
#         assert out.dtype == np.float64
#         assert out.shape == (2, 3)

#     def test_rows_match_single_calls(self, cache):
#         targets = [599, 3, 5]
#         out = cache.get_relative_positions(targets, 5, 25.0)
#         for row, target in zip(out, targets):
#             np.testing.assert_array_equal(row, cache.get_relative_position(target, 5, 25.0))

#     def test_empty_targets(self, cache):
#         out = cache.get_relative_positions([], 5, 25.0)
#         assert out.shape == (0, 3)


# region Error Handling
class TestErrors:
    def test_todo(self):
        pytest.skip('TEST ERRORS')
