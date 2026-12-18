# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ==========================================#
#  Unit Tests for the Serialization helpers #
# ==========================================#
import scarabaeus as scb
from scarabaeus.units.ArrayWUnits import ArrayWUnits as awu
from scarabaeus.utils.Serialization import (
    safe_initial_mass,
    owner_to_dict,
    owner_from_dict,
    resolve_format,
    UnknownSerializationFormatError,
    SCBJSONEncoder,
    dump_json,
    load_json,
)
import json
import math
import pytest
import numpy as np

pytestmark = pytest.mark.skip(reason = 'NEED SPEED IMPROVEMENTS')

km, kg, sec = scb.Units.get_units(["km", "kg", "sec"])

INITIAL_MASS = 1000.0

# --------------------#
# region    Fixtures #
# --------------------#


@pytest.fixture
def sc():
    """Spacecraft whose mass is depleted leg by leg."""
    return scb.Spacecraft(
        "ORCCA", -1234, awu(INITIAL_MASS, kg), awu(1e-06, km**2), awu(1.5, None)
    )


def burn_leg(spacecraft, t_start, t_end, m_start, m_end):
    """Append a stored mass profile for one burn leg."""
    t_array = np.linspace(t_start, t_end, 60)
    m_array = m_start + (m_end - m_start) * (t_array - t_start) / (t_end - t_start)
    spacecraft.fit_mass_profile_from_data(
        t_array=t_array, m_array=m_array, domain=(t_start, t_end), units=kg
    )


# endregion Fixtures  #
# --------------------#


# --------------------#
# region       Tests #
# --------------------#
class TestSafeInitialMass:
    """Cases where safe_initial_mass must report the mass at t0, not a later leg's."""

    def test_returns_constant_mass_directly(self, sc):
        """A spacecraft that never propagated reports its constant mass."""
        assert float(safe_initial_mass(sc).values) == pytest.approx(INITIAL_MASS)

    def test_survives_a_single_profile(self, sc):
        """One stored profile reports the mass at its start."""
        burn_leg(sc, 0.0, 600.0, INITIAL_MASS, 900.0)

        assert float(safe_initial_mass(sc).values) == pytest.approx(INITIAL_MASS, abs=1e-6)

    def test_survives_several_legs(self, sc):
        """Later legs do not overwrite the initial mass with a partly depleted one."""
        burn_leg(sc, 0.0, 600.0, INITIAL_MASS, 900.0)
        burn_leg(sc, 1000.0, 1600.0, 900.0, 850.0)

        # 900 kg is where the *second* leg starts, which is the trap
        assert float(safe_initial_mass(sc).values) == pytest.approx(INITIAL_MASS, abs=1e-6)

    def test_matches_via_serialization(self, sc):
        """owner_to_dict records the initial mass, not the latest leg's."""
        burn_leg(sc, 0.0, 600.0, INITIAL_MASS, 900.0)
        burn_leg(sc, 1000.0, 1600.0, 900.0, 850.0)

        info = owner_to_dict(sc)

        assert float(np.asarray(info["tot_mass"]["values"]).ravel()[0]) == pytest.approx(
            INITIAL_MASS, abs=1e-6
        )



class TestOwnerRoundTrip:
    """owner_from_dict rebuilds what owner_to_dict wrote."""

    def test_spacecraft_mass_poly_deg(self, sc):
        """A spacecraft keeps its default mass fitting degree through a round trip."""
        sc.mass_poly_deg = 3
        rebuilt = owner_from_dict(json.loads(json.dumps(owner_to_dict(sc))))
        assert rebuilt.mass_poly_deg == 3
        assert float(rebuilt.mass().values) == pytest.approx(INITIAL_MASS)

    @pytest.mark.parametrize("barycenter", [False, True], ids=["planet", "barycenter"])
    def test_celestial_body(self, barycenter):
        body = scb.CelestialBody.from_constants("Mars")
        if barycenter:
            body = body.barycenter()
        rebuilt = owner_from_dict(json.loads(json.dumps(owner_to_dict(body))))
        assert isinstance(rebuilt, scb.CelestialBody)
        assert (rebuilt.name, rebuilt.spice_id) == (body.name, body.spice_id)


class TestResolveFormat:
    """fmt wins over the extension; an unknown fmt raises the custom error."""

    @pytest.mark.parametrize(
        "path, fmt, expected",
        [
            ("a.json", None, "json"),
            ("a.pkl", None, "pickle"),
            ("a.pickle", None, "pickle"),
            ("a.txt", None, "json"),
            ("a.json", "PKL", "pickle"),
            ("a.pkl", "json", "json"),
        ],
    )
    def test_resolves(self, path, fmt, expected):
        assert resolve_format(path, fmt) == expected

    def test_unknown_fmt_raises(self):
        with pytest.raises(UnknownSerializationFormatError):
            resolve_format("a.json", "yaml")


class TestReadableJSON:
    """Indented output: one key per line, lists of scalars on one line, a
    nested list one item per line; the decoded value never changes."""

    def test_layout(self):
        text = json.dumps(
            {"epoch": np.array([1.0, 2.0]), "stm": np.eye(2), "flags": [],
             "meta": {}, "rows": [{"k": 1}, [1, 2]]},
            cls=SCBJSONEncoder, indent=2,
        )
        assert text == (
            '{\n'
            '  "epoch": [1.0, 2.0],\n'
            '  "stm": [\n'
            '    [1.0, 0.0],\n'
            '    [0.0, 1.0]\n'
            '  ],\n'
            '  "flags": [],\n'
            '  "meta": {},\n'
            '  "rows": [\n'
            '    {\n'
            '      "k": 1\n'
            '    },\n'
            '    [1, 2]\n'
            '  ]\n'
            '}'
        )

    def test_one_line_per_matrix_row_in_a_file(self, tmp_path):
        stms = np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3)
        path = dump_json({"stm": stms}, tmp_path / "stm.json")
        lines = path.read_text().splitlines()
        # The braces and the key's two brackets, then two matrices of a
        # bracket pair and three rows each
        assert len(lines) == 4 + 2 * (2 + 3)
        assert lines[3].strip() == "[0.0, 1.0, 2.0],"
        assert load_json(path) == {"stm": stms.tolist()}

    @pytest.mark.parametrize(
        "obj",
        [
            {"a": [1, 2.5, "x", True, None], 3: {"b": [[1, 2], [3, [4, 5]]]}},
            [[{"c": "é"}], [], {}],
            "text",
            7,
            None,
        ],
    )
    def test_decodes_like_the_compact_form(self, obj):
        compact = json.dumps(obj, cls=SCBJSONEncoder)
        assert "\n" not in compact
        assert json.loads(json.dumps(obj, cls=SCBJSONEncoder, indent=4)) == json.loads(compact)

    def test_keeps_the_json_options(self):
        obj = {"b": [float("nan")], "a": "é", 1.5: np.int64(2)}
        text = json.dumps(obj, cls=SCBJSONEncoder, indent=2, sort_keys=False, ensure_ascii=False)
        assert '"a": "é"' in text and '"1.5": 2' in text
        assert math.isnan(json.loads(text)["b"][0])
        ordered = json.dumps({"b": 1, "a": 2}, cls=SCBJSONEncoder, indent=2, sort_keys=True)
        assert list(json.loads(ordered)) == ["a", "b"]
        with pytest.raises(ValueError):
            json.dumps(obj, cls=SCBJSONEncoder, indent=2, allow_nan=False)

    def test_custom_default(self):
        class Tagged:
            pass

        text = json.dumps({"t": [Tagged()]}, cls=SCBJSONEncoder, indent=2, default=lambda o: "tag")
        assert json.loads(text) == {"t": ["tag"]}

    def test_keys_and_circular_references_as_the_standard_encoder(self):
        obj = {True: 1, None: 2, 3: 3, (1, 2): 4}
        with pytest.raises(TypeError, match="keys must be"):
            json.dumps(obj, cls=SCBJSONEncoder, indent=2)
        assert json.loads(json.dumps(obj, cls=SCBJSONEncoder, indent=2, skipkeys=True)) == (
            json.loads(json.dumps(obj, skipkeys=True))
        )
        assert json.dumps({(1, 2): 1}, cls=SCBJSONEncoder, indent=2, skipkeys=True) == "{}"
        looped = {"a": []}
        looped["a"].append(looped)
        with pytest.raises(ValueError, match="Circular"):
            json.dumps(looped, cls=SCBJSONEncoder, indent=2)

    def test_arrays_are_converted_as_they_are_written(self):
        """A large payload of arrays is never held as lists all at once."""
        converted = []

        def default(o):
            converted.append(o)
            return SCBJSONEncoder().default(o)

        stms = {str(k): np.full((2, 2), float(k)) for k in range(3)}
        chunks = SCBJSONEncoder(indent=2, default=default).iterencode({"STMs": stms})
        text = ""
        for chunk in chunks:
            text += chunk
            if '"1":' in text:
                break
        assert len(converted) == 1, "only the first matrix is converted so far"
        text += "".join(chunks)
        assert json.loads(text) == {"STMs": {k: v.tolist() for k, v in stms.items()}}


# endregion Tests     #
# --------------------#
