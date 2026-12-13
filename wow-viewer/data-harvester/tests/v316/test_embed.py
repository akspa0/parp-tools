"""Embedding index/query tests (T022–T025)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from harvester.v316.addressing import query
from harvester.v316.embed import (
    benchmark,
    build_index,
    l2_normalize,
    load_index,
    model_key,
    pattern_vector,
    search,
)
from harvester.v316.store import DonorArchiveStore
from harvester.v316.stream import Frame
from tests.v316.fixtures import frame_for, synthetic_mcvt


def test_l2_normalize() -> None:
    vector = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    assert vector[0] == pytest.approx(0.6)


def test_pattern_vector_dim() -> None:
    vector = pattern_vector(np.arange(1000, dtype=np.float32), dim=64)
    assert vector.shape == (64,)
    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_model_key() -> None:
    assert model_key("embedding-gemma", "rev1", "run7") == "embedding-gemma@rev1#run7"


def test_build_and_search(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    key = model_key("pattern-fallback", "v1")
    entries = [
        ("a/1_1/-/mcvt", np.array([1.0, 0.0, 0.0], dtype=np.float32)),
        ("b/1_1/-/mcvt", np.array([0.0, 1.0, 0.0], dtype=np.float32)),
        ("c/1_1/-/mcvt", np.array([0.9, 0.1, 0.0], dtype=np.float32)),
    ]
    meta = build_index(
        archive,
        key,
        "cell-shape",
        entries,
        model_id="pattern-fallback",
        model_revision="v1",
    )
    assert meta["rows"] == 3
    matrix, loaded = load_index(archive, key)
    assert matrix.shape == (3, 3)
    assert len(loaded) == 3

    results = search(archive, key, "cell-shape", np.array([1.0, 0.0, 0.0]), top_k=2)
    assert results[0]["address"] == "a/1_1/-/mcvt"
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[0]["authority"] == "suggestion"
    assert results[1]["address"] == "c/1_1/-/mcvt"


def test_cold_restart_identical(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    key = model_key("pattern-fallback", "v1")
    entries = [
        (f"t{i}/1_1/-/mcvt", np.random.default_rng(i).random(16).astype(np.float32))
        for i in range(10)
    ]
    build_index(
        archive, key, "cell-shape", entries, model_id="pattern-fallback", model_revision="v1"
    )
    query_vector = np.random.default_rng(99).random(16).astype(np.float32)
    first = search(archive, key, "cell-shape", query_vector, top_k=5)
    second = search(archive, key, "cell-shape", query_vector, top_k=5)
    assert first == second


def test_benchmark_p95_under_one_second(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    key = model_key("pattern-fallback", "v1")
    rng = np.random.default_rng(7)
    entries = [
        (f"t{i}/1_1/-/mcvt", rng.random(256).astype(np.float32)) for i in range(100)
    ]
    build_index(
        archive, key, "cell-shape", entries, model_id="pattern-fallback", model_revision="v1"
    )
    queries = [rng.random(256).astype(np.float32) for _ in range(20)]
    report = benchmark(archive, key, "cell-shape", queries, top_k=10)
    assert report["p95_s"] < 1.0
    assert report["cold_restart_identical"] is True


def test_query_embedding_stage(archive_root: Path, allowed_roots: tuple[Path, ...]) -> None:
    store = DonorArchiveStore(archive_root, allowed_roots=allowed_roots)
    rev = store.open_revision("3_0_1_8303", source_fingerprint="fp")
    payload = synthetic_mcvt(0, 3, 5, 0.0).tobytes()
    header, payload = frame_for("mcvt", payload, chunk_row=3, chunk_col=5)
    store.write_frame(rev, Frame(header, payload))
    store.finalize(rev)

    key = model_key("pattern-fallback", "v1")
    build_index(
        archive_root,
        key,
        "cell-shape",
        [("3_0_1_8303/Northrend/12_28/-/mcvt", pattern_vector(np.frombuffer(payload, dtype=np.float32)))],
        model_id="pattern-fallback",
        model_revision="v1",
    )

    request = {
        "build_id": "3_0_1_8303",
        "map": "Northrend",
        "tile": "12_28",
        "chunk": [3, 5],
        "kinds": ["mcvt"],
        "units": ["cell-shape"],
        "top_k": 5,
    }
    result = query(archive_root, request)
    assert result["addresses"][0]["address"] == "3_0_1_8303/Northrend/12_28/53/mcvt"
    assert result["similar"]
    assert result["similar"][0]["authority"] == "suggestion"
    assert result["similar"][0]["model_key"] == key
    assert result["query_meta"]["model_key"] == key
