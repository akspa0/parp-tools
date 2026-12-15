"""T026 region-plan gate tests (coverage, patch extent, detail agreement)."""

from __future__ import annotations

from harvester.v317.evaluate import evaluate_region_plan


def _assignment(chunk, source="estimate", patch_id=None, detail_class=0):
    return {
        "tile_x": 0,
        "tile_y": 0,
        "chunk": chunk,
        "source": source,
        "donor_ref": None,
        "transform": None,
        "z_scale": None,
        "z_offset": None,
        "detail_class": detail_class,
        "confidence": 0.8,
        "patch_id": patch_id,
    }


def _patch(patch_id="patch/run/0", min_extent=4, detail_class=2):
    return {
        "patch_id": patch_id,
        "tile_x": 0,
        "tile_y": 0,
        "chunk_mask": b"\x00" * 32,
        "min_extent_chunks": min_extent,
        "detail_class": detail_class,
        "mcal_layers": 0,
        "mcly_ids": [],
        "albedo_variance": 0.0,
        "mprr_regions": 0,
        "mae_yd": 0.0,
    }


def _full_tile():
    return [_assignment(chunk) for chunk in range(256)]


def test_coverage_gate_passes_on_full_tiles():
    report = evaluate_region_plan(_full_tile(), [])
    assert report.ok


def test_coverage_gate_fails_on_missing_chunks():
    report = evaluate_region_plan(_full_tile()[:255], [])
    assert not report.ok
    assert any(check.name == "assignment_coverage" and not check.ok for check in report.checks)


def test_patch_extent_gate_fails_on_small_patch():
    assignments = _full_tile()
    assignments[0] = _assignment(0, source="donor", patch_id="patch/run/0", detail_class=2)
    report = evaluate_region_plan(assignments, [_patch(min_extent=3)])
    assert not report.ok
    assert any(check.name == "patch_extent" and not check.ok for check in report.checks)


def test_patch_extent_gate_fails_on_unknown_patch():
    assignments = _full_tile()
    assignments[0] = _assignment(0, source="donor", patch_id="patch/run/9", detail_class=2)
    report = evaluate_region_plan(assignments, [_patch()])
    assert not report.ok
    assert any(check.name == "patch_extent" and not check.ok for check in report.checks)


def test_detail_agreement_gate_fails_on_mismatch():
    assignments = _full_tile()
    assignments[0] = _assignment(0, source="donor", patch_id="patch/run/0", detail_class=1)
    report = evaluate_region_plan(assignments, [_patch(detail_class=2)])
    assert not report.ok
    assert any(check.name == "detail_agreement" and not check.ok for check in report.checks)


def test_region_plan_gate_passes_on_valid_plan():
    assignments = _full_tile()
    assignments[0] = _assignment(0, source="donor", patch_id="patch/run/0", detail_class=2)
    report = evaluate_region_plan(assignments, [_patch(detail_class=2)])
    assert report.ok
