"""T008 manifest tests."""

from __future__ import annotations

from harvester.v317.manifest import (
    RunHeader,
    fingerprint_dir,
    read_manifest,
    read_run_json,
    validate_manifest,
    write_manifest,
    write_run_json,
)


def test_manifest_round_trip(tmp_path, manifest_row):
    rows = [manifest_row(0, 0), manifest_row(1, 0, action="preserved", chunks_written=0,
                                             estimate_chunks=0, base_sha256="a" * 64)]
    path = tmp_path / "manifest.parquet"
    write_manifest(path, rows)
    read = read_manifest(path)
    assert [(row["tile_x"], row["tile_y"]) for row in read] == [(0, 0), (1, 0)]
    assert validate_manifest(read) == []


def test_missing_chunks_is_named(manifest_row):
    failures = validate_manifest([manifest_row(missing_chunks=3)])
    assert any(failure.startswith("missing_chunks") for failure in failures)


def test_chunk_sources_must_sum_to_256(manifest_row):
    failures = validate_manifest([manifest_row(estimate_chunks=200)])
    assert any(failure.startswith("chunk_sources_not_256") for failure in failures)


def test_silent_drop_is_named(manifest_row):
    failures = validate_manifest(
        [manifest_row(action="skipped", curation_verdict="rejected", curation_reason="")]
    )
    assert any(failure.startswith("silent_drop") for failure in failures)


def test_preserved_hash_mismatch_is_named(manifest_row):
    failures = validate_manifest(
        [manifest_row(action="preserved", chunks_written=0, estimate_chunks=0,
                      base_sha256="d" * 64)]
    )
    assert any(failure.startswith("preserved_hash_mismatch") for failure in failures)


def test_missing_mccv_is_named(manifest_row):
    failures = validate_manifest([manifest_row(mccv=False)])
    assert any(failure.startswith("missing_mccv") for failure in failures)


def test_run_header_round_trip(tmp_path):
    header = RunHeader.new("run-1", model_key="m", counts={"written": 2})
    path = tmp_path / "run.json"
    write_run_json(path, header)
    read = read_run_json(path)
    assert read.run_id == "run-1"
    assert read.counts == {"written": 2}


def test_fingerprint_is_path_independent(tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    for root in (first, second):
        root.mkdir()
        (root / "one.png").write_bytes(b"x")
        (root / "two.png").write_bytes(b"yy")
    assert fingerprint_dir(first) == fingerprint_dir(second)
