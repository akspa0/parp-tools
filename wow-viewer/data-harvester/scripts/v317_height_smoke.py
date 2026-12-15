"""Bounded end-to-end height-stage smoke (Spec 317 T013b/T017) on a real minimap.

Builds a one-tile pairing ledger, runs the Phase 2a WDL stage, writes a centered
object mask, then runs the Phase 2b height stage with the qwen-image-2.1 inpaint
workflow. Manual smoke tool, not part of the test suite.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from harvester.v317.comfy import ComfyClient, load_workflow
from harvester.v317.estimate import run_height_stage
from harvester.v317.heightio import read_height_npz
from harvester.v317.objects import write_object_mask
from harvester.v317.pairing import build_pairing
from harvester.v317.wdl_helper import run_wdl_stage

CKPT = "depth_anything_v2_vitl.pth"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--comfyui-url", default="http://localhost:8199")
    parser.add_argument("--depth-workflow", default="workflows/depthanything_v2.json")
    parser.add_argument("--inpaint-workflow", default="workflows/qwen_image_2_1_inpaint.json")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    minimaps = out / "minimaps"
    minimaps.mkdir(exist_ok=True)
    shutil.copyfile(args.image, minimaps / "development_0_0.png")

    inventory = out / "tile-inventory.json"
    inventory.write_text(
        json.dumps(
            {
                "tileCount": 1,
                "tiles": [
                    {
                        "tileX": 0,
                        "tileY": 0,
                        "adtPath": "development_0_0.adt",
                        "adtSha256": "a" * 64,
                        "terrainSpanYd": 0.0,
                        "wdlOuter17": [float(v) for v in np.linspace(90.0, 110.0, 289)],
                        "wdlInner16": [float(v) for v in np.linspace(92.0, 108.0, 256)],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    build_pairing(minimaps, inventory, out, apply=True)

    client = ComfyClient(args.comfyui_url)
    depth_workflow = load_workflow(args.depth_workflow)
    run_wdl_stage(
        out / "pairing.parquet",
        minimaps,
        client,
        depth_workflow,
        ckpt_name=CKPT,
        resolution=512,
        out_dir=out,
        apply=True,
    )

    masks = out / "masks"
    masks.mkdir(exist_ok=True)
    rgb = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.float32)
    height, width = rgb.shape[:2]
    side = max(32, int(round(0.5 * min(height, width))))
    mask = np.zeros((height, width), dtype=np.float32)
    mask[(height - side) // 2 : (height + side) // 2, (width - side) // 2 : (width + side) // 2] = 1.0
    write_object_mask(masks / "object_mask_0_0.npz", mask)

    inpaint_workflow = load_workflow(args.inpaint_workflow)
    summary = run_height_stage(
        out / "pairing.parquet",
        minimaps,
        client,
        depth_workflow,
        ckpt_name=CKPT,
        resolution=512,
        out_dir=out,
        apply=True,
        object_masks_dir=masks,
        inpaint_workflow=inpaint_workflow,
    )
    field = read_height_npz(out / "height" / "0_0.npz")
    print(
        {
            "summary": summary,
            "height_shape": list(field.height_257.shape),
            "height_min": float(field.height_257.min()),
            "height_max": float(field.height_257.max()),
            "calibration_kind": field.calibration.get("kind"),
            "anchor_max_error": field.calibration.get("anchor_max_error"),
            "masked_fraction": float(field.mask_256.mean()),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
