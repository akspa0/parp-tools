"""T010 evaluation-gate tests."""

from __future__ import annotations

from harvester.v317.evaluate import evaluate_manifest, write_report


def test_clean_manifest_passes(manifest_row):
    report = evaluate_manifest([manifest_row(0, 0), manifest_row(1, 0)])
    assert report.ok, report.to_dict()


def test_missing_chunks_fails(manifest_row):
    report = evaluate_manifest([manifest_row(missing_chunks=1)])
    assert not report.ok
    assert any(check.name == "manifest_valid" for check in report.failures())


def test_preservation_failure_is_named(manifest_row):
    report = evaluate_manifest(
        [manifest_row(action="preserved", chunks_written=0, estimate_chunks=0,
                      base_sha256="e" * 64)]
    )
    assert not report.ok
    assert any("preserved_hash_mismatch" in check.detail for check in report.failures())


def test_determinism_detects_hash_drift(manifest_row):
    first = [manifest_row(0, 0, adt_sha256="a" * 64)]
    second = [manifest_row(0, 0, adt_sha256="b" * 64)]
    report = evaluate_manifest(first, second_rows=second)
    assert not report.ok
    assert any(check.name == "determinism" for check in report.failures())


def test_determinism_identical_passes(manifest_row):
    first = [manifest_row(0, 0)]
    second = [manifest_row(0, 0)]
    report = evaluate_manifest(first, second_rows=second)
    assert report.ok


def test_determinism_detects_row_drift(manifest_row):
    first = [manifest_row(0, 0, confidence=0.8)]
    second = [manifest_row(0, 0, confidence=0.9)]
    report = evaluate_manifest(first, second_rows=second)
    assert not report.ok
    assert any("row_differs" in check.detail for check in report.failures())


def test_report_writes_json_and_markdown(tmp_path, manifest_row):
    report = evaluate_manifest([manifest_row()])
    write_report(tmp_path / "evaluation.json", report)
    assert (tmp_path / "evaluation.json").is_file()
    assert (tmp_path / "evaluation.md").is_file()


def test_no_silent_drop_passes_when_every_tile_is_explained(manifest_row):
    rows = [
        manifest_row(0, 0, action="rebuilt"),
        manifest_row(1, 0, action="skipped", chunks_written=0, estimate_chunks=0, mccv=False),
        manifest_row(2, 0, action="skipped", chunks_written=0, estimate_chunks=0, mccv=False),
    ]
    curation = [{"subject": "tile:1_0", "verdict": "rejected", "reason": "bad"}]
    pairing = [{"tile_x": 2, "tile_y": 0, "reason": "no_adt"}]
    report = evaluate_manifest(rows, curation_rows=curation, pairing_rows=pairing)
    assert any(check.name == "no_silent_drop" and check.ok for check in report.checks)


def test_no_silent_drop_fails_on_unexplained_tile(manifest_row):
    rows = [
        manifest_row(0, 0, action="skipped", chunks_written=0, estimate_chunks=0, mccv=False)
    ]
    report = evaluate_manifest(rows, curation_rows=[], pairing_rows=[])
    assert not report.ok
    assert any(check.name == "no_silent_drop" and not check.ok for check in report.checks)


def _ab_group(**overrides):
    group = {
        "heightMaeMeanYd": 4.74,
        "rebuiltSeamMeanAbsDelta": 0.01,
        "rebuiltBoundaryRatioMean": 1.76,
        "anchorMaxErrorMaxYd": 0.0,
        "roughnessRatio": 4.27,
        "rebuiltBoundaryCurvatureMean": 1.69,
    }
    group.update(overrides)
    return {"rebuilt": group}


def test_evaluate_ab_passes_on_good_report():
    from harvester.v317.evaluate import evaluate_ab

    report = evaluate_ab(_ab_group())
    assert report.ok, report.to_dict()


def test_evaluate_ab_fails_on_bad_mae():
    from harvester.v317.evaluate import evaluate_ab

    report = evaluate_ab(_ab_group(heightMaeMeanYd=12.0))
    assert not report.ok
    assert any(check.name == "ab_mae" for check in report.failures())


def test_evaluate_ab_compares_to_baseline():
    from harvester.v317.evaluate import evaluate_ab

    baseline = _ab_group(
        heightMaeMeanYd=7.15,
        rebuiltSeamMeanAbsDelta=16.23,
        roughnessRatio=6.52,
        rebuiltBoundaryCurvatureMean=4.31,
    )
    report = evaluate_ab(_ab_group(), baseline=baseline)
    assert report.ok, report.to_dict()
    worse = evaluate_ab(_ab_group(heightMaeMeanYd=9.0), baseline=baseline)
    assert not worse.ok
    assert any(check.name == "ab_mae_vs_baseline" for check in worse.failures())
