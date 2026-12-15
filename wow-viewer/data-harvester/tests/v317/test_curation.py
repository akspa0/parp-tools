"""T009 curation tests."""

from __future__ import annotations

import numpy as np
import pytest

from harvester.v317.curation import (
    CurationError,
    CurationVerdict,
    analytic_normals,
    curate_donor,
    curate_height_field,
    relief_class_for,
    validate_record,
)


def test_clean_field_is_accepted(height_field):
    record = curate_height_field(height_field, subject="tile:0_0")
    assert record.verdict is CurationVerdict.ACCEPTED
    assert record.reason == ""
    assert record.relief_class in {"low", "medium", "high"}


def test_non_finite_is_rejected_with_reason(height_field):
    broken = height_field.copy()
    broken[10, 10] = np.inf
    record = curate_height_field(broken)
    assert record.verdict is CurationVerdict.REJECTED
    assert record.reason == "non_finite_height"


def test_denormal_is_rejected(height_field):
    broken = height_field.copy()
    broken[0, 0] = 1e-40
    record = curate_height_field(broken)
    assert record.verdict is CurationVerdict.REJECTED
    assert record.reason == "denormal_height"


def test_height_normal_mismatch_is_rejected(height_field):
    flipped = -analytic_normals(height_field)
    record = curate_height_field(height_field, normals=flipped)
    assert record.verdict is CurationVerdict.REJECTED
    assert record.reason.startswith("height_normal_mismatch")


def test_matching_normals_are_accepted(height_field):
    record = curate_height_field(height_field, normals=analytic_normals(height_field))
    assert record.verdict is CurationVerdict.ACCEPTED


def test_optional_gates_absent_do_not_block(height_field):
    record = curate_height_field(height_field)
    assert record.verdict is CurationVerdict.ACCEPTED
    unavailable = [gate.name for gate in record.gates if str(gate.verdict) == "unavailable"]
    assert unavailable == ["height_normal", "has_flag"]


def test_false_flag_is_rejected(height_field):
    flags = {"mccv": {"claimed": True, "content": False}}
    record = curate_height_field(height_field, flags=flags)
    assert record.verdict is CurationVerdict.REJECTED
    assert record.reason == "false_mccv_claims_present"


def test_donor_subject_is_prefixed(height_field):
    record = curate_donor(height_field, build="3_0_1_8303", map_name="Azeroth", tile_x=1, tile_y=2)
    assert record.subject == "donor:3_0_1_8303/Azeroth/1_2"


def test_silent_drop_guard():
    from harvester.v317.curation import CurationRecord

    with pytest.raises(CurationError, match="silent_drop"):
        validate_record(CurationRecord(subject="tile:0_0", verdict=CurationVerdict.REJECTED))


def test_relief_classes():
    flat = np.zeros((257, 257), dtype=np.float32)
    assert relief_class_for(flat) == "flat"
    assert relief_class_for(flat + 10.0) == "flat"
    assert relief_class_for(flat + np.linspace(0, 100, 257)[None, :]) == "medium"


def test_curate_donors_runs_every_donor(height_field):
    from harvester.v317.curation import curate_donors

    donors = [
        {"build": "3_0_1_8303", "map": "Azeroth", "tile_x": 1, "tile_y": 2, "height_257": height_field},
        {"build": "3_0_1_8303", "map": "Azeroth", "tile_x": 3, "tile_y": 4, "height_257": None},
    ]
    records = curate_donors(donors)
    assert [record.subject for record in records] == [
        "donor:3_0_1_8303/Azeroth/1_2",
        "donor:3_0_1_8303/Azeroth/3_4",
    ]
    assert records[0].verdict is CurationVerdict.ACCEPTED
    assert records[1].verdict is CurationVerdict.UNAVAILABLE
    assert records[1].reason == "height_absent"


def test_curate_donors_rejects_bad_donor(height_field):
    from harvester.v317.curation import curate_donors

    broken = height_field.copy()
    broken[0, 0] = np.inf
    records = curate_donors(
        [{"build": "3_0_1_8303", "map": "Azeroth", "tile_x": 1, "tile_y": 2, "height_257": broken}]
    )
    assert records[0].verdict is CurationVerdict.REJECTED
    assert records[0].reason == "non_finite_height"
