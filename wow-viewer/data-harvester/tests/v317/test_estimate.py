"""T013b height-stage tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from harvester.v317.comfy import ComfyUnavailableError
from harvester.v317.estimate import HeightStageError, run_height_stage
from harvester.v317.heightio import read_height_index, read_height_npz
from harvester.v317.objects import write_object_mask
from harvester.v317.pairing import build_pairing
from harvester.v317.wdl_helper import run_wdl_stage

CKPT = "depth_anything_v2_vitl.pth"


class _FakeClient:
    """Duck-typed stand-in for :class:`ComfyClient`."""

    def __init__(self, depth: np.ndarray | None = None, error: Exception | None = None) -> None:
        self._depth = depth
        self._error = error

    def depth_map(self, path, workflow, *, ckpt_name, resolution, timeout=None):
        if self._error is not None:
            raise self._error
        return self._depth


def _tile(tile_x: int, tile_y: int) -> dict:
    return {
        "tileX": tile_x,
        "tileY": tile_y,
        "adtPath": f"development_{tile_x}_{tile_y}.adt",
        "adtSha256": "a" * 64,
        "terrainSpanYd": 0.0,
        "wdlOuter17": [float(value) for value in np.linspace(90.0, 110.0, 289)],
        "wdlInner16": [float(value) for value in np.linspace(92.0, 108.0, 256)],
    }


def _setup(tmp_path, minimap_png):
    minimap_dir = tmp_path / "minimaps"
    minimap_dir.mkdir()
    (minimap_dir / "development_0_0.png").write_bytes(minimap_png.read_bytes())
    inventory = tmp_path / "tile-inventory.json"
    inventory.write_text(
        json.dumps({"tileCount": 1, "tiles": [_tile(0, 0)]}), encoding="utf-8"
    )
    out = tmp_path / "out"
    build_pairing(minimap_dir, inventory, out, apply=True)
    return minimap_dir, out / "pairing.parquet", out


def _depth() -> np.ndarray:
    return np.linspace(0.0, 1.0, 256 * 256, dtype=np.float64).reshape(256, 256)


def test_height_stage_requires_the_wdl_report(tmp_path, minimap_png):
    minimap_dir, pairing, out = _setup(tmp_path, minimap_png)
    with pytest.raises(HeightStageError, match="wdl-estimate"):
        run_height_stage(
            pairing,
            minimap_dir,
            _FakeClient(_depth()),
            {},
            ckpt_name=CKPT,
            resolution=512,
            out_dir=out,
            apply=True,
        )


def test_height_stage_writes_npz_and_index(tmp_path, minimap_png):
    minimap_dir, pairing, out = _setup(tmp_path, minimap_png)
    client = _FakeClient(_depth())
    run_wdl_stage(
        pairing, minimap_dir, client, {}, ckpt_name=CKPT, resolution=512, out_dir=out, apply=True
    )

    summary = run_height_stage(
        pairing, minimap_dir, client, {}, ckpt_name=CKPT, resolution=512, out_dir=out, apply=True
    )

    assert summary["ok"] == 1
    assert summary["failed"] == 0
    field = read_height_npz(out / "height" / "0_0.npz")
    assert field.height_257.shape == (257, 257)
    assert field.calibration["anchor_max_error"] == pytest.approx(0.0, abs=1e-6)
    rows = read_height_index(out / "height-index.parquet")
    assert rows[0]["tile_x"] == 0 and rows[0]["tile_y"] == 0
    assert rows[0]["model_key"].startswith("depthanything-v2-comfyui@")
    assert rows[0]["sha256"] == field.sha256


def test_height_stage_records_depth_unavailable(tmp_path, minimap_png):
    minimap_dir, pairing, out = _setup(tmp_path, minimap_png)
    run_wdl_stage(
        pairing,
        minimap_dir,
        _FakeClient(_depth()),
        {},
        ckpt_name=CKPT,
        resolution=512,
        out_dir=out,
        apply=True,
    )

    summary = run_height_stage(
        pairing,
        minimap_dir,
        _FakeClient(error=ComfyUnavailableError("down")),
        {},
        ckpt_name=CKPT,
        resolution=512,
        out_dir=out,
        apply=True,
    )

    assert summary["failed"] == 1
    assert not (out / "height" / "0_0.npz").exists()


def test_height_stage_dry_run_writes_nothing(tmp_path, minimap_png):
    minimap_dir, pairing, out = _setup(tmp_path, minimap_png)
    client = _FakeClient(_depth())
    run_wdl_stage(
        pairing, minimap_dir, client, {}, ckpt_name=CKPT, resolution=512, out_dir=out, apply=True
    )

    summary = run_height_stage(
        pairing, minimap_dir, client, {}, ckpt_name=CKPT, resolution=512, out_dir=out, apply=False
    )

    assert summary["dry_run"] is True
    assert not (out / "height").exists()


def test_height_stage_rejects_an_implausible_mask(tmp_path, minimap_png):
    minimap_dir, pairing, out = _setup(tmp_path, minimap_png)
    client = _FakeClient(_depth())
    run_wdl_stage(
        pairing, minimap_dir, client, {}, ckpt_name=CKPT, resolution=512, out_dir=out, apply=True
    )
    masks = tmp_path / "masks"
    masks.mkdir()
    write_object_mask(masks / "object_mask_0_0.npz", np.ones((256, 256), dtype=np.float32))

    summary = run_height_stage(
        pairing,
        minimap_dir,
        client,
        {},
        ckpt_name=CKPT,
        resolution=512,
        out_dir=out,
        apply=True,
        object_masks_dir=masks,
    )

    assert summary["failed"] == 1
    assert not (out / "height" / "0_0.npz").exists()


def test_height_stage_consumes_a_mask(tmp_path, minimap_png):
    minimap_dir, pairing, out = _setup(tmp_path, minimap_png)
    client = _FakeClient(_depth())
    run_wdl_stage(
        pairing, minimap_dir, client, {}, ckpt_name=CKPT, resolution=512, out_dir=out, apply=True
    )
    masks = tmp_path / "masks"
    masks.mkdir()
    mask = np.zeros((256, 256), dtype=np.float32)
    mask[64:96, 64:96] = 1.0
    write_object_mask(masks / "object_mask_0_0.npz", mask)

    summary = run_height_stage(
        pairing,
        minimap_dir,
        client,
        {},
        ckpt_name=CKPT,
        resolution=512,
        out_dir=out,
        apply=True,
        object_masks_dir=masks,
    )

    assert summary["ok"] == 1
    field = read_height_npz(out / "height" / "0_0.npz")
    assert np.allclose(field.mask_256, mask)
    rows = read_height_index(out / "height-index.parquet")
    assert rows[0]["masked_fraction"] == pytest.approx(32 * 32 / (256 * 256))
