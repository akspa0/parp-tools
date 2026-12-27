"""Focused tests for the Spec 325 Wayfinder T5 canonical no-WDL benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_HARVESTER = Path(__file__).resolve().parents[2] / "src"
if str(_HARVESTER) not in sys.path:
    sys.path.insert(0, str(_HARVESTER))

from harvester.v60.no_wdl_benchmark import (  # noqa: E402
    BENCHMARK_VERSION,
    BLOCK_SIZE,
    SPLIT_SEED,
    VAL_FRACTION,
    build_benchmark,
    canonical_source_ok,
    discover_tiles,
    freeze_split,
    verify_benchmark,
)


def _make_tile(
    root: Path,
    x: int,
    y: int,
    *,
    wdl: bool = False,
    mcvt: bool = False,
    luma: float = 0.5,
    source_adt: str | None = None,
    source_minimap: str | None = None,
) -> Path:
    stem = f"{x}_{y}"
    tile = root / stem
    tile.mkdir(parents=True, exist_ok=True)
    meta = {
        "map": "development",
        "tile_x": x,
        "tile_y": y,
        "source_adt": source_adt,
        "source_minimap": source_minimap or f"I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Textures/Minimap/development_{x}_{y}.png",
    }
    (tile / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    base = np.full((256, 256, 3), int(luma * 255), dtype=np.uint8)
    if luma > 0.0:
        # Non-zero spatial variance so the tile is not classified as a blank minimap.
        ramp = np.linspace(-24.0, 24.0, 256, dtype=np.float32)[:, None, None]
        arr = np.clip(base.astype(np.float32) + ramp, 0, 255).astype(np.uint8)
    else:
        arr = base
    Image.fromarray(arr, mode="RGB").save(tile / "i_real.png")
    if wdl:
        np.save(tile / "h_wdl_257.npy", np.linspace(0.0, 100.0, 257 * 257, dtype=np.float32).reshape(257, 257))
    if mcvt:
        np.save(tile / "h_mcvt.npy", np.linspace(10.0, 110.0, 257 * 257, dtype=np.float32).reshape(257, 257))
    return tile


def test_canonical_corpus_guard() -> None:
    assert canonical_source_ok({"source_adt": None, "source_minimap": "I:/x/test_data/original_development/World/Textures/Minimap/development_1_2.png"})
    assert not canonical_source_ok({"source_adt": "H:/CLIENTS/WoW335/World/Maps/development/development_1_2.adt", "source_minimap": None})
    assert not canonical_source_ok({"source_adt": None, "source_minimap": "H:/CLIENTS/WoW335/World/Textures/Minimap/development_1_2.png"})
    assert not canonical_source_ok({"source_adt": "I:/x/test_data/development/World/Maps/development/development_1_2.adt", "source_minimap": None})


def test_freeze_split_is_leak_free_and_matches_landed_trestle_split() -> None:
    samples = [{"x": x, "y": y, "stem": f"{x}_{y}"} for x in range(16) for y in range(16)]
    train, val = freeze_split(samples)
    assert len(train) + len(val) == len(samples)
    assert len(val) == 64
    tr_blocks = {(s["x"] // BLOCK_SIZE, s["y"] // BLOCK_SIZE) for s in train}
    val_blocks = {(s["x"] // BLOCK_SIZE, s["y"] // BLOCK_SIZE) for s in val}
    assert tr_blocks.isdisjoint(val_blocks)
    train2, val2 = freeze_split(list(reversed(samples)))
    assert sorted(s["stem"] for s in train) == sorted(s["stem"] for s in train2)
    assert sorted(s["stem"] for s in val) == sorted(s["stem"] for s in val2)

    # Exact parity with the landed v325_trestle_residual.spatial_block_split algorithm.
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import v325_trestle_residual as tr  # noqa: E402

    tr_ref, val_ref = tr.spatial_block_split(samples, val_fraction=VAL_FRACTION, block_size=BLOCK_SIZE, seed=SPLIT_SEED)
    assert [s["stem"] for s in train] == [s["stem"] for s in tr_ref]
    assert [s["stem"] for s in val] == [s["stem"] for s in val_ref]


def test_discover_tiles_roles_tiers_and_neighbors(tmp_path: Path) -> None:
    guide = tmp_path / "guide"
    # A 4x4 block of paired WDL tiles, one with real h_mcvt (pseudo-WDL eval).
    for x in range(4):
        for y in range(4):
            _make_tile(guide, x, y, wdl=True, mcvt=(x == 0 and y == 0))
    # Tier 1: no WDL but one cardinal WDL neighbor at (3, 0).
    _make_tile(guide, 4, 0)
    # Tier 2: zero cardinal WDL neighbors.
    _make_tile(guide, 10, 10)
    # Tier 3: blank minimap, zero WDL neighbors.
    _make_tile(guide, 12, 12, luma=0.0)
    # Rejected: client-root loose development provenance.
    _make_tile(guide, 20, 20, source_adt="H:/CLIENTS/WoW335/World/Maps/development/development_20_20.adt")

    tiles = discover_tiles(guide)
    by_stem = {t.stem: t for t in tiles}
    assert len(tiles) == 19
    assert "20_20" not in by_stem
    assert by_stem["0_0"].role == "pseudo_wdl_eval"
    assert by_stem["0_1"].role == "paired_wdl"
    assert by_stem["4_0"].role == "no_wdl_target" and by_stem["4_0"].tier == 1
    assert by_stem["4_0"].cardinal_wdl_neighbors == 1
    assert by_stem["10_10"].role == "no_wdl_target" and by_stem["10_10"].tier == 2
    assert by_stem["10_10"].cardinal_wdl_neighbors == 0
    assert by_stem["12_12"].role == "blank_minimap" and by_stem["12_12"].tier == 3
    assert by_stem["0_0"].is_blank_minimap is False
    assert by_stem["12_12"].is_blank_minimap is True
    assert by_stem["0_0"].dxt1_endpoint_file == "dxt1_endpoints/0_0.npz"
    assert by_stem["4_0"].dxt1_endpoint_file is None
    assert len({tuple(t.block) for t in tiles}) == len({(t.split, tuple(t.block)) for t in tiles})


def test_build_benchmark_writes_frozen_manifest_and_splits(tmp_path: Path) -> None:
    guide = tmp_path / "guide"
    for x in range(4):
        for y in range(4):
            _make_tile(guide, x, y, wdl=True, mcvt=(x == 0 and y == 0))
    _make_tile(guide, 10, 10)
    anchors = tmp_path / "t2-anchors.json"
    anchors.write_text(json.dumps({"Corpus": {"Pm4Files": 616}, "Coverage": {"ALL": {"NoWdlGe1": 19}}}), encoding="utf-8")
    out = tmp_path / "benchmark"

    result = build_benchmark(guide_root=guide, anchor_report=anchors, out_dir=out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == BENCHMARK_VERSION
    assert manifest["split"]["block_size"] == BLOCK_SIZE
    assert manifest["split"]["seed"] == SPLIT_SEED
    assert manifest["counts"]["tiles"] == 17
    assert manifest["counts"]["paired_wdl"] == 16
    assert manifest["counts"]["pseudo_wdl_eval"] == 1
    assert manifest["counts"]["no_wdl_target"] == 1
    assert (out / "pm4_z_anchors.json").read_bytes() == anchors.read_bytes()
    dxt1 = json.loads((out / "dxt1_endpoints.manifest.json").read_text(encoding="utf-8"))
    assert len(dxt1["files"]) == 16
    assert all(entry["status"] == "pending_t1" for entry in dxt1["files"])
    assert (out / "splits" / "pseudo_wdl_eval.txt").read_text(encoding="utf-8").splitlines() == ["0_0"]
    assert (out / "splits" / "no_wdl_targets.txt").read_text(encoding="utf-8").splitlines() == ["10_10"]
    assert result["counts"] == manifest["counts"]
    assert verify_benchmark(out, guide_root=guide, anchor_report=anchors) == []


def test_pseudo_wdl_eval_includes_blank_minimap_tiles(tmp_path: Path) -> None:
    guide = tmp_path / "guide"
    _make_tile(guide, 0, 0, wdl=True, mcvt=True, luma=0.5)
    _make_tile(guide, 1, 0, wdl=True, mcvt=True, luma=0.0)
    anchors = tmp_path / "t2-anchors.json"
    anchors.write_text(json.dumps({"Corpus": {}, "Coverage": {"ALL": {}}}), encoding="utf-8")
    out = tmp_path / "benchmark"
    build_benchmark(guide, anchors, out)
    pseudo = (out / "splits" / "pseudo_wdl_eval.txt").read_text(encoding="utf-8").splitlines()
    blank = (out / "splits" / "blank_minimap.txt").read_text(encoding="utf-8").splitlines()
    assert pseudo == ["0_0", "1_0"]
    assert blank == ["1_0"]


def test_verify_benchmark_detects_split_drift(tmp_path: Path) -> None:
    guide = tmp_path / "guide"
    for x in range(4):
        _make_tile(guide, x, 0, wdl=True, mcvt=True)
    anchors = tmp_path / "t2-anchors.json"
    anchors.write_text(json.dumps({"Corpus": {"Pm4Files": 616}, "Coverage": {"ALL": {}}}), encoding="utf-8")
    out = tmp_path / "benchmark"
    build_benchmark(guide_root=guide, anchor_report=anchors, out_dir=out)
    assert verify_benchmark(out, guide_root=guide, anchor_report=anchors) == []
    (out / "splits" / "train.txt").write_text("0_0\n", encoding="utf-8")
    errors = verify_benchmark(out, guide_root=guide, anchor_report=anchors)
    assert errors and any("train.txt" in e for e in errors)
