"""Tests for the raw WDL repository against TensorStore Zarr v3 and OCDBT."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
import tensorstore as ts

from harvester.v60.wdl_store import TileKey, WdlStore, ingest_mare


def _samples() -> tuple[np.ndarray, np.ndarray]:
    outer = np.arange(289, dtype=np.float32).reshape(17, 17) - 144
    inner = np.zeros((16, 16), dtype=np.float32)
    return outer, inner


def test_ocdbt_roundtrip_and_exact_key_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "db"
    store = WdlStore(root)
    outer, inner = _samples()
    native = TileKey("0_5_3_3368", "Azeroth", 24, 60)
    other_build = TileKey("3_3_5_12340", "Azeroth", 24, 60)
    control = TileKey("0_5_3_3368", "Azeroth", 24, 60, "terrain-derived")
    analytic = TileKey("0_5_3_3368", "Azeroth", 24, 60, "analytic")
    punctuated_map = TileKey("3_0_1_8303", "Zul'gurub", 24, 60)
    assert native.prefix == "wdl/v1/native/0_5_3_3368/azeroth/24_60"
    assert store.put(native, outer, inner, source="mare.npz", source_sha256="F" * 64)
    assert store.put(other_build, outer + 1, inner, source="wrath.npz")
    assert store.put(control, outer + 0.25, inner, source="control.zarr")
    assert store.put(analytic, outer + 0.5, inner, source="plane")
    assert store.put(punctuated_map, outer - 1, inner, source="zul.npz")
    assert (root / "manifest.ocdbt").is_file()

    def no_list(*args, **kwargs):
        pytest.fail("exact lookup should never list OCDBT keys")

    monkeypatch.setattr(ts.KvStore, "list", no_list)
    reopened = WdlStore(root)
    record = reopened.get(TileKey("0_5_3_3368", "aZeRoTh", np.int32(24), 60))
    np.testing.assert_array_equal(record.outer, outer)
    np.testing.assert_array_equal(record.inner, inner)
    assert record.outer.dtype == record.inner.dtype == np.dtype("<i2")
    payload = outer.astype("<i2").tobytes() + inner.astype("<i2").tobytes()
    assert record.digest == hashlib.sha256(payload).hexdigest()
    assert record.source == "mare.npz"
    assert record.source_sha256 == "f" * 64
    saved_metadata = reopened._db.read(f"{native.prefix}/{record.digest}/outer/zarr.json").result()
    assert json.loads(saved_metadata.value)["zarr_format"] == 3
    assert reopened.get(other_build).outer[0, 0] == outer[0, 0] + 1
    control_tile = reopened.get(control)
    assert control_tile.outer.dtype == control_tile.inner.dtype == np.dtype("<f4")
    np.testing.assert_array_equal(control_tile.outer, outer + 0.25)
    np.testing.assert_array_equal(reopened.get(analytic).outer, outer + 0.5)
    np.testing.assert_array_equal(reopened.get(punctuated_map).outer, outer - 1)
    with pytest.raises(KeyError, match="60_24"):
        reopened.get(TileKey("0_5_3_3368", "Azeroth", 60, 24))


@pytest.mark.parametrize(
    "build,map_name,x,y,lane",
    [
        ("../native", "Azeroth", 0, 0, "native"),
        ("0_5_3_3368", "a\\b", 0, 0, "native"),
        ("0_5_3_3368", "a/b", 0, 0, "native"),
        ("0_5_3_3368", "", 0, 0, "native"),
        ("0_5_3_3368", "Azeroth", True, 0, "native"),
        ("0_5_3_3368", "Azeroth", 1.0, 0, "native"),
        ("0_5_3_3368", "Azeroth", 0, 64, "native"),
        ("0_5_3_3368", "Azeroth", 0, 0, "learned"),
    ],
)
def test_invalid_tile_key(build: str, map_name: str, x: int, y: int, lane: str) -> None:
    with pytest.raises(ValueError):
        TileKey(build, map_name, x, y, lane)


def test_idempotent_replay_keeps_original_provenance(tmp_path: Path) -> None:
    store = WdlStore(tmp_path / "db")
    key = TileKey("3_3_5_12340", "Northrend", 3, 4)
    outer, inner = _samples()
    assert store.put(key, outer, inner, source="original.npz")
    assert not store.put(key, outer.astype(np.int16), inner, source="other.npz")
    with pytest.raises(ValueError, match="conflicting WDL payload"):
        store.put(key, outer, inner + 1, source="wrong.npz")
    assert store.get(key).source == "original.npz"
    np.testing.assert_array_equal(store.get(key).inner, inner)


@pytest.mark.parametrize(
    "offset,expected", [(0.25, "signed 16-bit"), (40000, "signed 16-bit"), (np.nan, "finite")]
)
def test_bad_mare_heights_fail_before_publish(tmp_path: Path, offset: float, expected: str) -> None:
    store = WdlStore(tmp_path / "db")
    key = TileKey("3_3_5_12340", "Northrend", 3, 4)
    outer, inner = _samples()
    with pytest.raises(ValueError, match=expected):
        store.put(key, outer + offset, inner, source="wrong.npz")
    with pytest.raises(KeyError):
        store.get(key)
    assert store._db.list().result() == []


@pytest.mark.parametrize("delta", [0, 1])
def test_concurrent_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delta: int) -> None:
    root = tmp_path / "db"
    a, b = WdlStore(root), WdlStore(root)
    key = TileKey("0_5_3_3368", "Azeroth", 20, 11)
    outer, inner = _samples()
    barrier = Barrier(2, timeout=10)

    def simultaneous_commit(original):
        def commit(tiles):
            barrier.wait()
            return original(tiles)

        return commit

    for store in (a, b):
        monkeypatch.setattr(store, "_commit", simultaneous_commit(store._commit))

    def publish(store: WdlStore, values: np.ndarray, source: str) -> bool | str:
        try:
            return store.put(key, values, inner, source=source)
        except ValueError as exc:
            assert "conflicting WDL payload" in str(exc), str(exc)
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(publish, a, outer, "a")
        second = workers.submit(publish, b, outer + delta, "b")
        outcomes = [first.result(), second.result()]
    assert outcomes.count(True) == 1
    assert ("conflict" if delta else False) in outcomes
    result = WdlStore(root).get(key)
    np.testing.assert_array_equal(result.outer, outer if outcomes[0] is True else outer + delta)
    np.testing.assert_array_equal(result.inner, inner)


@pytest.mark.parametrize("published", [False, True])
def test_metadata_collision_requires_published_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: bool
) -> None:
    root = tmp_path / "db"
    contender, winner = WdlStore(root), WdlStore(root)
    key = TileKey("0_5_3_3368", "Azeroth", 20, 11)
    outer, inner = _samples()

    def collide(tiles):
        if published:
            assert winner.put(key, outer, inner, source="winner.npz")
        raise ValueError("ALREADY_EXISTS: Error writing outer/zarr.json")

    monkeypatch.setattr(contender, "_commit", collide)
    if published:
        assert not contender.put(key, outer, inner, source="contender.npz")
        assert contender.get(key).source == "winner.npz"
    else:
        with pytest.raises(ValueError, match="ALREADY_EXISTS"):
            contender.put(key, outer, inner, source="contender.npz")
        with pytest.raises(KeyError):
            contender.get(key)


def test_failed_two_array_commit_has_no_visible_partial_tile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = WdlStore(tmp_path / "db")
    key = TileKey("0_5_3_3368", "Azeroth", 20, 11)
    outer, inner = _samples()
    original = store._array

    def fail_second(key, digest, name, **kwargs):
        if name == "inner":
            raise RuntimeError("test second array failure")
        return original(key, digest, name, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(store, "_array", fail_second)
        with pytest.raises(RuntimeError, match="second array failure"):
            store.put(key, outer, inner, source="mare.npz")
        with pytest.raises(KeyError):
            store.get(key)
        assert store._db.list().result() == []
    assert store.put(key, outer, inner, source="mare.npz")


def test_bulk_ingest_replay_and_invalid_archive(tmp_path: Path) -> None:
    store = WdlStore(tmp_path / "db")
    npz = tmp_path / "map.npz"
    outer, inner = _samples()
    coords = np.array([(x, y) for y in range(3) for x in range(31)], dtype=np.int32)
    heights = np.broadcast_to(outer, (len(coords), *outer.shape))
    centers = np.broadcast_to(inner, (len(coords), *inner.shape))
    np.savez(npz, tile_xy=coords, outer=heights, inner=centers, version=np.array([18]))
    source_sha256 = hashlib.sha256(npz.read_bytes()).hexdigest()

    result = ingest_mare(store, npz, "0_5_3_3368", "Azeroth")
    assert result == {
        "written": 93,
        "unchanged": 0,
        "total": 93,
        "source_sha256": source_sha256,
    }
    assert ingest_mare(store, npz, "0_5_3_3368", "azeroth") == {
        **result,
        "written": 0,
        "unchanged": 93,
    }
    key = TileKey("0_5_3_3368", "AZEROTH", 30, 2)
    source = store.get(key)
    np.testing.assert_array_equal(source.outer, outer)
    np.testing.assert_array_equal(source.inner, inner)
    assert source.source_sha256 == source_sha256
    assert source.source == npz.as_posix()

    invalid = tmp_path / "invalid.npz"
    np.savez(
        invalid, tile_xy=np.repeat(coords[:1], 2, axis=0), outer=heights[:2], inner=centers[:2]
    )
    with pytest.raises(ValueError, match="duplicate"):
        ingest_mare(store, invalid, "0_5_3_3368", "OtherMap")
    np.savez(invalid, tile_xy=coords, outer=heights, inner=centers[:-1])
    with pytest.raises(ValueError, match="shape"):
        ingest_mare(store, invalid, "0_5_3_3368", "OtherMap")
    np.savez(invalid, tile_xy=coords, outer=heights)
    with pytest.raises(ValueError, match="missing inner"):
        ingest_mare(store, invalid, "0_5_3_3368", "OtherMap")
    with pytest.raises(KeyError):
        store.get(TileKey("0_5_3_3368", "OtherMap", 0, 0))
