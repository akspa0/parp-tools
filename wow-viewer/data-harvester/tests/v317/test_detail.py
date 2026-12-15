"""T023 detail-classification tests."""

from __future__ import annotations

import numpy as np

from harvester.v317.detail import (
    CHUNK_GRID,
    DETAIL_FLAT,
    DETAIL_HIGH,
    DetailEvidence,
    build_detail,
    class_from_evidence,
    detail_from_minimap,
    detail_grid,
    detail_rows,
    read_detail,
    write_detail,
)


def _flat_image(value: float = 120.0) -> np.ndarray:
    return np.full((256, 256, 3), value, dtype=np.float64)


def _noise_image(seed: int = 317) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8).astype(np.float64)


def test_flat_minimap_is_flat_class():
    grid = detail_from_minimap(_flat_image())
    assert grid.shape == (CHUNK_GRID, CHUNK_GRID)
    assert int(grid.max()) == DETAIL_FLAT


def test_noisy_minimap_is_high_detail():
    grid = detail_from_minimap(_noise_image())
    assert int(grid.min()) >= DETAIL_HIGH - 1
    assert int(grid.max()) == DETAIL_HIGH


def test_smooth_shadow_gradient_is_stripped():
    y, x = np.indices((256, 256), dtype=np.float64)
    image = np.stack([x * 0.1, x * 0.1, x * 0.1], axis=-1)
    grid = detail_from_minimap(image)
    # A gentle low-frequency ramp is removed by the block-mean shadow strip.
    assert int(grid.max()) <= 1


def test_evidence_promotes_flat_minimap():
    evidence = {0: DetailEvidence(mcal_layers=3, mcly_ids=(1, 2, 3))}
    grid = detail_grid(_flat_image(), evidence)
    assert int(grid[0, 0]) == DETAIL_HIGH
    assert int(grid[0, 1]) == DETAIL_FLAT


def test_class_from_evidence_uses_max_signal():
    assert class_from_evidence(DetailEvidence()) == DETAIL_FLAT
    assert class_from_evidence(DetailEvidence(mcal_layers=2)) == 2
    assert class_from_evidence(DetailEvidence(mprr_regions=1)) == 1
    assert class_from_evidence(DetailEvidence(mprr_regions=2)) == 2
    assert class_from_evidence(DetailEvidence(mcly_ids=(7, 8, 9))) == DETAIL_HIGH


def test_detail_rows_cover_every_chunk():
    rows = detail_rows(3, 4, detail_from_minimap(_flat_image()))
    assert len(rows) == 256
    assert [row["chunk"] for row in rows] == list(range(256))
    assert all(row["tile_x"] == 3 and row["tile_y"] == 4 for row in rows)


def test_write_read_detail_roundtrip(tmp_path):
    rows = detail_rows(0, 0, detail_from_minimap(_noise_image()))
    path = tmp_path / "detail.parquet"
    write_detail(path, rows)
    loaded = read_detail(path)
    assert len(loaded) == 256
    assert loaded[0]["detail_class"] == rows[0]["detail_class"]


def test_build_detail_writes_ledger(tmp_path):
    from PIL import Image

    minimap_dir = tmp_path / "minimaps"
    minimap_dir.mkdir()
    Image.fromarray(_noise_image().astype(np.uint8), mode="RGB").save(
        minimap_dir / "development_0_0.png"
    )
    summary = build_detail(minimap_dir, tmp_path / "out", apply=True)
    assert summary["tiles"] == 1
    assert summary["chunks"] == 256
    assert sum(summary["class_histogram"].values()) == 256
    assert (tmp_path / "out" / "detail.parquet").exists()
