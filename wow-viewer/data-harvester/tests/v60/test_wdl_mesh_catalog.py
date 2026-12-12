"""Focused tests for the Spec 314 T011 mesh catalog."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zarr

from harvester.v60.wdl_mesh_catalog import (
    CHUNK_COUNT,
    DESCRIPTOR_LEN,
    RECORDS_PER_CHUNK,
    MeshCatalog,
    centered_mae,
    chunk_vertices,
    descriptor_digest,
    descriptor_from_arrays,
    descriptor_from_height,
    descriptor_key_for_tile,
    donor_rows,
    extract_chunk,
    ingest,
    packed_local,
    rank,
    read_tile,
    verify,
)
from harvester.v60.wdl_store import TileKey, WdlStore

BUILD = "0_5_3_3368"
MAP = "Kalidar"
TILES = ((30, 23), (30, 24), (30, 25))


def _height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 100.0 + 0.05 * x + 0.02 * y + 2.0 * np.sin(x / 31.0) * np.cos(y / 47.0)


def _make_donor(path: Path) -> None:
    group = zarr.open_group(str(path), mode="w")
    grid_y, grid_x = np.mgrid[0:257, 0:257]
    height = np.stack([_height(grid_x, grid_y)] * 3).astype("<f4")
    normal = np.zeros((3, 257, 257, 3), dtype="<f4")
    mask = np.zeros((3, 257, 257), dtype=bool)
    for row in range(3):
        normal[row, :, :, 2] = 1.0
        normal[row, :, :, 0] = -0.05
        normal[row, :, :, 1] = -0.02
        mask[row] = np.equal.outer(np.arange(257) % 2, np.arange(257) % 2)
    for name, values, dtype in (
        ("height_257", height, "<f4"),
        ("normal_xyz", normal, "<f4"),
        ("normal_mask", mask, bool),
    ):
        array = group.create_array(name, shape=values.shape, dtype=dtype)
        array[:] = values
    group.attrs["build_id"] = BUILD
    table = pa.table(
        {
            "build": [BUILD] * 3,
            "map": [MAP] * 3,
            "tile_x": [tile[0] for tile in TILES],
            "tile_y": [tile[1] for tile in TILES],
        }
    )
    pq.write_table(table, path / "index.parquet")


@pytest.fixture
def corpus(tmp_path: Path) -> dict:
    donor = tmp_path / "donor.zarr"
    _make_donor(donor)
    index_digest = hashlib.sha256((donor / "index.parquet").read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "wdl-height-benchmark-v1",
                "donors": [
                    {
                        "build": BUILD,
                        "map": MAP,
                        "store": donor.name,
                        "index_sha256": index_digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    wdl = WdlStore(tmp_path / "wdl.ocdbt")
    for index, (x, y) in enumerate(TILES):
        offset = 5 if index == 2 else 0
        outer = np.full((17, 17), 10 + offset, dtype=np.int16)
        inner = np.full((16, 16), 20 + offset, dtype=np.int16)
        wdl.put(TileKey(BUILD, MAP, x, y), outer, inner, source="synthetic")
    catalog = MeshCatalog(tmp_path / "catalog.ocdbt")
    return {"manifest": manifest, "wdl": wdl, "catalog": catalog, "donor": donor}


def test_packed_layout_matches_relationship_map() -> None:
    assert packed_local(0) == (0, 0)
    assert packed_local(8) == (16, 0)
    assert packed_local(9) == (1, 1)
    assert packed_local(72) == (8, 8)
    assert packed_local(144) == (16, 16)
    gx, gy = chunk_vertices(33)
    assert len(gx) == RECORDS_PER_CHUNK
    assert (gx[72], gy[72]) == (24, 40)
    assert gx.min() == 16 and gx.max() == 32
    assert gy.min() == 32 and gy.max() == 48
    assert len(set(zip(gx.tolist(), gy.tolist()))) == RECORDS_PER_CHUNK
    assert CHUNK_COUNT == 256


def test_descriptor_anchors_and_digest() -> None:
    grid_y, grid_x = np.mgrid[0:257, 0:257]
    height = _height(grid_x, grid_y)
    descriptor = descriptor_from_height(height)
    assert descriptor.shape == (DESCRIPTOR_LEN,)
    assert np.array_equal(descriptor[:289], np.asarray(height[::16, ::16].reshape(-1), dtype="<f4"))
    assert np.array_equal(descriptor[289:], np.asarray(height[8::16, 8::16].reshape(-1), dtype="<f4"))
    assert len(descriptor_digest(descriptor)) == 64
    assert descriptor_digest(descriptor) == descriptor_digest(descriptor.copy())


def test_centered_mae_removes_dc_offset() -> None:
    query = np.arange(DESCRIPTOR_LEN, dtype=np.float32)
    shifted = query + 7.0
    centered, absolute, offset = centered_mae(query, shifted)
    assert centered == pytest.approx(0.0)
    assert absolute == pytest.approx(7.0)
    assert offset == pytest.approx(7.0)


def test_extract_chunk_grid_frame_and_mask() -> None:
    grid_y, grid_x = np.mgrid[0:257, 0:257]
    height = _height(grid_x, grid_y)
    normal = np.zeros((257, 257, 3), dtype=np.float32)
    normal[:, :, 2] = 1.0
    normal[:, :, 0] = 0.5
    mask = np.equal.outer(np.arange(257) % 2, np.arange(257) % 2)
    mcvt, mcnr, base = extract_chunk(height, normal, mask, 33)
    gx, gy = chunk_vertices(33)
    assert np.array_equal(mcvt, np.asarray(height[gy, gx], dtype="<f4"))
    assert np.array_equal(mcnr[:, 0], np.full(145, 64, dtype=np.int8))
    assert np.array_equal(mcnr[:, 2], np.full(145, 127, dtype=np.int8))
    assert base == np.float32(0.0)
    _, masked, _ = extract_chunk(height, normal, np.zeros_like(mask), 33)
    assert not masked.any()


def test_ingest_is_content_addressed_and_idempotent(corpus: dict) -> None:
    catalog: MeshCatalog = corpus["catalog"]
    first = ingest(corpus["manifest"], catalog, corpus["wdl"])
    assert first["written"] == 3
    assert first["unchanged"] == 0
    assert first["unavailable_donors"] == []
    assert all(tile["normal_frame"] == "alpha-xzy" for tile in first["tiles"])
    assert all(tile["descriptor_source"] == "wdl-store" for tile in first["tiles"])

    key = descriptor_key_for_tile(catalog, BUILD, MAP, 30, 23)
    attrs = catalog.read_attributes(key)
    assert attrs["normal_frame"] == "alpha-xzy"
    assert attrs["lane"] == "native"
    assert len(attrs["index_sha256"]) == 64
    prefix = f"mesh/v1/{BUILD.lower()}/{MAP.lower()}/30_23"
    chunk_attrs = catalog.read_attributes(f"{prefix}/mcvt")
    assert chunk_attrs["source_row"] == 0
    assert chunk_attrs["normal_frame"] == "alpha-xzy"
    assert chunk_attrs["chunk_count"] == CHUNK_COUNT
    assert chunk_attrs["layout"] == "per-tile-chunk-axis"
    assert len(chunk_attrs["source_index_sha256"]) == 64
    record = catalog.read_record(f"{prefix}/index")
    assert record["layout"] == "per-tile-chunk-axis"
    assert len(record["chunk_hashes"]) == CHUNK_COUNT
    assert record["array_shapes"]["mcvt"] == [CHUNK_COUNT, RECORDS_PER_CHUNK]

    second = ingest(corpus["manifest"], catalog, corpus["wdl"])
    assert second["written"] == 0
    assert second["unchanged"] == 3
    assert [tile["tile_sha256"] for tile in first["tiles"]] == [
        tile["tile_sha256"] for tile in second["tiles"]
    ]

    report = verify(catalog, samples=2)
    assert report["counts"]["descriptors"] == 3
    assert report["counts"]["indices"] == 3
    assert report["counts"]["mcvt_tiles"] == 3
    assert report["counts"]["mcnr_tiles"] == 3
    assert report["counts"]["base_height_tiles"] == 3
    assert report["counts"]["chunks"] == 3 * CHUNK_COUNT
    assert report["counts"]["full_arrays"] == 9
    assert report["normal_frame_samples"] == {"alpha-xzy": 2}
    assert all(report["replay_determinism"].values())


def test_per_tile_arrays_have_chunk_axis(corpus: dict) -> None:
    catalog: MeshCatalog = corpus["catalog"]
    ingest(corpus["manifest"], catalog, corpus["wdl"])
    prefix = f"mesh/v1/{BUILD.lower()}/{MAP.lower()}/30_23"
    mcvt = catalog.read_array(f"{prefix}/mcvt")
    mcnr = catalog.read_array(f"{prefix}/mcnr")
    base = catalog.read_array(f"{prefix}/base_height")
    assert mcvt.shape == (CHUNK_COUNT, RECORDS_PER_CHUNK)
    assert mcnr.shape == (CHUNK_COUNT, RECORDS_PER_CHUNK, 3)
    assert base.shape == (CHUNK_COUNT,)
    group = zarr.open_group(str(corpus["donor"]), mode="r")
    height = np.asarray(group["height_257"][0], dtype="<f4")
    normal = np.asarray(group["normal_xyz"][0], dtype="<f4")
    mask = np.asarray(group["normal_mask"][0], dtype=bool)
    expected_mcvt, expected_mcnr, expected_base = extract_chunk(height, normal, mask, 33)
    assert np.array_equal(mcvt[33], expected_mcvt)
    assert np.array_equal(mcnr[33], expected_mcnr)
    assert base[33] == expected_base


def test_read_matches_source_row_byte_for_byte(corpus: dict) -> None:
    catalog: MeshCatalog = corpus["catalog"]
    ingest(corpus["manifest"], catalog, corpus["wdl"])
    report = read_tile(catalog, BUILD, MAP, 30, 23, chunk_index=33, manifest_path=corpus["manifest"])
    comparison = report["source_comparison"]
    assert all(comparison[name]["byte_identical"] for name in ("height_257", "normal_xyz", "normal_mask"))
    assert comparison["chunk_mcvt_byte_identical"]
    assert comparison["chunk_mcnr_byte_identical"]
    assert report["normal_frame"] == "alpha-xzy"
    assert report["tile_array_shapes"]["mcvt"] == [CHUNK_COUNT, RECORDS_PER_CHUNK]
    assert report["tile_array_shapes"]["mcnr"] == [CHUNK_COUNT, RECORDS_PER_CHUNK, 3]
    assert report["tile_array_shapes"]["base_height"] == [CHUNK_COUNT]
    assert report["mcvt_shape"] == [145]
    assert report["mcnr_shape"] == [145, 3]
    assert len(report["chunk_content_hash"]) == 64


def test_rank_excludes_identity_and_exposes_ties(corpus: dict) -> None:
    catalog: MeshCatalog = corpus["catalog"]
    ingest(corpus["manifest"], catalog, corpus["wdl"])
    key = descriptor_key_for_tile(catalog, BUILD, MAP, 30, 23)
    query = catalog.read_array(key)
    report = rank(catalog, query, query_key=key, top=5, tie_epsilon=0.01)
    assert report["excluded_self"]
    assert report["candidate_count"] == 2
    assert all(item["key"] != key for item in report["top"])
    assert all(item["centered_mae_yd"] == pytest.approx(0.0) for item in report["top"])
    assert report["ambiguous_count"] == 2
    assert any(item["offset_yd"] == pytest.approx(5.0) for item in report["top"])
    included = rank(catalog, query, query_key=key, top=5, exclude_self=False)
    assert any(item["key"] == key and item["centered_mae_yd"] == 0.0 for item in included["top"])


def test_missing_donor_store_is_recorded_as_gap(tmp_path: Path, corpus: dict) -> None:
    manifest = tmp_path / "with-gap.json"
    document = json.loads(corpus["manifest"].read_text(encoding="utf-8"))
    document["donors"].append(
        {"build": "3_3_5_12340", "map": "Northrend", "store": "absent.zarr"}
    )
    manifest.write_text(json.dumps(document), encoding="utf-8")
    rows, gaps = donor_rows(manifest)
    assert len(rows) == 3
    assert len(gaps) == 1
    assert gaps[0]["reason"] == "store missing"
    report = ingest(manifest, MeshCatalog(tmp_path / "gap-catalog.ocdbt"), corpus["wdl"])
    assert report["written"] == 3
    assert report["unavailable_donors"] == gaps
