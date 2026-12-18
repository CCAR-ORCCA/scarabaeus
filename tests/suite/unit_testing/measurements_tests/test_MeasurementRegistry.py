# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
# ================================================#
#  Unit Tests for the MeasurementRegistry class  #
# ================================================#
import pytest

import scarabaeus as scb

pytestmark = pytest.mark.skip(reason = 'SKIPPING WHOLE THING FOR NOW')

# --------------------#
# region    Fixtures #
# --------------------#
class Station:
    """Stand-in for a ground station; only its name is read."""

    def __init__(self, name):
        self.name = name


# endregion Fixtures #
# --------------------#


# --------------#
# region Tests #
# --------------#
class TestRegistry:
    def test_known_types_resolve(self):
        for name in ("SequentialRangingReal", "DopplerReal", "RangeIdeal",
                     "RangeRateIdeal", "CentroidingIdeal"):
            assert scb.MeasurementRegistry.get(name).model_class.__name__ == name

    def test_type_carries_block_and_units(self):
        """Keeping units with the type is what stops a sigma and its
        observations being built in different units."""
        sr = scb.MeasurementRegistry.get("SequentialRangingReal")
        dop = scb.MeasurementRegistry.get("DopplerReal")
        assert sr.meas_name == "2W_sranging"
        assert dop.meas_name == "2W_doppler"
        assert sr.units is not dop.units

    def test_label_is_the_canonical_type(self):
        """The ideal and the real model of a type share one label, so their
        datasets are named alike."""
        get = scb.MeasurementRegistry.get
        assert get("DopplerReal").label == get("DopplerIdeal").label == "Doppler"
        assert get("SequentialRangingReal").label == get("RangeIdeal").label == "Range"

    def test_unknown_type_lists_options(self):
        with pytest.raises(KeyError, match="SequentialRangingReal"):
            scb.MeasurementRegistry.get("NotAType")
        with pytest.raises(ValueError, match="RangeIdeal"):
            scb.MeasurementRegistry.get("NotAType")

    def test_extensible(self):
        """A model of one's own is registered under its class name."""
        class MyRange:
            pass

        scb.MeasurementRegistry.register(
            scb.MeasurementType(MyRange, "blk", None, "Range"))
        try:
            assert scb.MeasurementRegistry.get("MyRange").meas_name == "blk"
            assert scb.MeasurementRegistry.resolve(MyRange).model_class is MyRange
        finally:
            del scb.MeasurementRegistry.all()["MyRange"]

    def test_every_model_has_one_entry(self):
        """One table: each entry is keyed by its model class name, which is
        also the type its datasets carry."""
        for name, entry in scb.MeasurementRegistry.all().items():
            assert entry.name == name == entry.model_class.__name__
            assert entry.variant == ("real" if entry.real else "ideal")
            assert scb.MeasurementRegistry.resolve(entry) is entry
            assert scb.MeasurementRegistry.resolve(entry.model_class) is entry
            assert scb.MeasurementRegistry.resolve(name) is entry

    def test_units_are_the_units_the_model_writes(self):
        """The scheduler builds a sigma in the registry's units and the model
        writes its values (and draws its noise and outliers) in its own: the
        two must be the same units."""
        for name, entry in scb.MeasurementRegistry.all().items():
            model_units = entry.model_class._MEAS_UNITS
            if entry.units is None or model_units is None:
                assert entry.units is None and model_units is None, name
            else:
                assert entry.units == model_units, name

    def test_every_measurement_model_is_registered(self):
        """Every model in scarabaeus.measurements that tags its datasets is
        in the table, under the tag it writes, and that tag is its class
        name. A new model that is left out of the table fails here."""
        import importlib
        import inspect
        import pkgutil
        import re

        import scarabaeus.measurements as package

        tag = re.compile(r"self\._measurement_type\s*=\s*[\"']([^\"']+)[\"']")
        written = {}
        for info in pkgutil.iter_modules(package.__path__):
            module = importlib.import_module(f"{package.__name__}.{info.name}")
            for cls in vars(module).values():
                if not (inspect.isclass(cls) and cls.__module__ == module.__name__):
                    continue
                if not issubclass(cls, scb.Measurement):
                    continue
                found = tag.findall(inspect.getsource(cls))
                if found:
                    written[cls.__name__] = found

        assert written, "no measurement model found"
        table = scb.MeasurementRegistry.all()
        for cls_name, tags in written.items():
            assert tags == [cls_name], f"{cls_name} tags its datasets {tags}"
            assert cls_name in table, f"{cls_name} is not registered"
        for name, entry in table.items():
            assert name in written, f"{name} does not tag its datasets with its name"


class TestResolve:
    @pytest.mark.parametrize(
        "written, expected",
        [
            ("RangeIdeal", "RangeIdeal"),
            ("RangeRateIdeal", "RangeRateIdeal"),
            ("DopplerIdeal", "DopplerIdeal"),
            ("DopplerReal", "DopplerReal"),
            ("DiffOneWayRangeIdeal", "DiffOneWayRangeIdeal"),
            ("SequentialRangingReal", "SequentialRangingReal"),
            ("CentroidingIdeal", "CentroidingIdeal"),
            ("AngularIdeal", "AngularIdeal"),
            ("CustomMeasurement", "CustomMeasurement"),
            (scb.DopplerReal, "DopplerReal"),
            (scb.DopplerIdeal, "DopplerIdeal"),
            (scb.CustomMeasurement, "CustomMeasurement"),
        ],
    )
    def test_class_names(self, written, expected):
        assert scb.MeasurementRegistry.resolve(written).name == expected

    @pytest.mark.parametrize(
        "written",
        ["SeqRange", "IdealRange", "Centroid", "Doppler", "range", "rangeideal",
         "Doppler_Ideal", "opnav", "RA_DEC", "DOR"],
    )
    def test_only_the_class_name_is_a_type(self, written):
        """One spelling per type: short names, case and separator variants
        are refused, and the error lists the names that are."""
        with pytest.raises(scb.MeasurementRegistry.UnknownMeasurementTypeError,
                           match="SequentialRangingReal"):
            scb.MeasurementRegistry.resolve(written)

    def test_unregistered_class_is_refused(self):
        """A class is matched by identity, not by a name it happens to share."""
        class RangeIdeal:
            pass

        with pytest.raises(scb.MeasurementRegistry.UnknownMeasurementTypeError):
            scb.MeasurementRegistry.resolve(RangeIdeal)

    def test_scheduler_and_registry_share_the_resolver(self):
        MS = scb.MeasurementScheduler
        assert MS.UnknownMeasurementTypeError is scb.MeasurementRegistry.UnknownMeasurementTypeError
        for written in ("RangeIdeal", "DopplerIdeal", "CentroidingIdeal",
                        "AngularIdeal", "DiffOneWayRangeIdeal", "CustomMeasurement"):
            assert MS.resolve_measurement_type(written) is scb.MeasurementRegistry.resolve(written)
        with pytest.raises(MS.UnknownMeasurementTypeError):
            MS.resolve_measurement_type("Doppler")

    def test_describe(self):
        describe = scb.MeasurementRegistry.describe
        assert describe("RangeIdeal") == "Range"
        assert describe("SequentialRangingReal") == "Range"
        assert describe("DopplerReal") == describe("DopplerIdeal") == "Doppler"
        assert describe("CentroidingIdeal sample") == "OpNav sample"
        assert describe("CentroidingIdeal line") == "OpNav line"
        assert describe("AngularIdeal ra") == "Angular ra"
        assert describe("CustomMeasurement") == "Custom"
        assert describe("NotRegistered x") == "NotRegistered x"


class TestDatasetNaming:
    def test_default_name_from_station_and_label(self):
        s = scb.MeasurementStream("f", "SequentialRangingReal", Station("DSS-34"))
        assert scb.MeasurementRegistry.assign_dataset_names([s]) == ["DSS-34 Range"]

    def test_counter_appended_on_repeat(self):
        """Datasets are keyed by name in the solution, so repeats must not
        collide. The multi-pass scripts hit this with eight streams."""
        gs = Station("DSS-25")
        streams = [scb.MeasurementStream(f"p{i}", "SequentialRangingReal", gs) for i in range(3)]
        assert scb.MeasurementRegistry.assign_dataset_names(streams) == [
            "DSS-25 Range", "DSS-25 Range 2", "DSS-25 Range 3"]

    def test_counter_is_per_station_and_type(self):
        a, b = Station("DSS-24"), Station("DSS-25")
        streams = [
            scb.MeasurementStream("p1", "SequentialRangingReal", a),
            scb.MeasurementStream("p2", "SequentialRangingReal", b),
            scb.MeasurementStream("p3", "SequentialRangingReal", a),
            scb.MeasurementStream("p4", "DopplerReal", a),
        ]
        assert scb.MeasurementRegistry.assign_dataset_names(streams) == [
            "DSS-24 Range", "DSS-25 Range", "DSS-24 Range 2", "DSS-24 Doppler"]

    def test_real_and_ideal_streams_are_named_alike(self):
        gs = Station("DSS-25")
        for real, ideal in (("DopplerReal", "DopplerIdeal"), ("SequentialRangingReal", "RangeIdeal")):
            names = [
                scb.MeasurementRegistry.assign_dataset_names(
                    [scb.MeasurementStream("f", meas_type, gs)])
                for meas_type in (real, ideal)
            ]
            assert names[0] == names[1]

    def test_explicit_name_wins(self):
        s = scb.MeasurementStream("f", "SequentialRangingReal", Station("DSS-34"),
                                  name="GS1 Real Range")
        assert scb.MeasurementRegistry.assign_dataset_names([s]) == ["GS1 Real Range"]

    def test_explicit_duplicate_raises(self):
        """A name written twice is a mistake, not a request for a counter."""
        gs = Station("DSS-34")
        streams = [scb.MeasurementStream("a", "SequentialRangingReal", gs, name="Same"),
                   scb.MeasurementStream("b", "SequentialRangingReal", gs, name="Same")]
        with pytest.raises(scb.MeasurementRegistry.DuplicateDatasetError, match="Same"):
            scb.MeasurementRegistry.assign_dataset_names(streams)

    def test_generated_name_steps_around_an_explicit_one(self):
        gs = Station("DSS-34")
        streams = [scb.MeasurementStream("a", "SequentialRangingReal", gs),
                   scb.MeasurementStream("b", "SequentialRangingReal", gs, name="DSS-34 Range")]
        assert scb.MeasurementRegistry.assign_dataset_names(streams) == [
            "DSS-34 Range 2", "DSS-34 Range"]

    def test_one_rule_for_one_name(self):
        """dataset_name is the rule both build() and schedule() go through."""
        name = scb.MeasurementRegistry.dataset_name
        assert name("DSS-14 Range") == "DSS-14 Range"
        assert name("DSS-14 Range", ["DSS-14 Range"]) == "DSS-14 Range 2"
        assert name("DSS-14 Range", ["DSS-14 Range", "DSS-14 Range 2"]) == "DSS-14 Range 3"
        assert name("DSS-14 Range", ["DSS-14 Range"], name="mine") == "mine"
        with pytest.raises(scb.MeasurementRegistry.DuplicateDatasetError):
            name("DSS-14 Range", ["mine"], name="mine")


# endregion Tests #
# --------------#
