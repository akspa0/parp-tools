"""Bounded live smoke test for the qwen-image-2.1 inpaint workflow (Spec 317 T017).

Runs one real minimap through the ComfyUI qwen-image-2.1 inpaint graph with a
centered synthetic mask and writes the mask + inpainted image. This is a manual
smoke tool, not part of the test suite.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from harvester.v317.comfy import ComfyClient, load_workflow
from harvester.v317.inpaint import DEFAULT_INPAINT_PROMPT, inpaint_image, make_comfy_inpaint


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--comfyui-url", default="http://localhost:8199")
    parser.add_argument("--workflow", default="workflows/qwen_image_2_1_inpaint.json")
    parser.add_argument("--prompt", default=DEFAULT_INPAINT_PROMPT)
    parser.add_argument("--mask-fraction", type=float, default=0.25)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.float32)
    height, width = rgb.shape[:2]
    side = max(32, int(round((args.mask_fraction**0.5) * min(height, width))))
    y0 = (height - side) // 2
    x0 = (width - side) // 2
    mask = np.zeros((height, width), dtype=np.float32)
    mask[y0 : y0 + side, x0 : x0 + side] = 1.0
    Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(out / "mask.png")

    client = ComfyClient(args.comfyui_url)
    workflow = load_workflow(args.workflow)
    comfy = make_comfy_inpaint(client, workflow, out / "work", prompt=args.prompt)
    result, path = inpaint_image(rgb, mask, comfy=comfy)
    Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), mode="RGB").save(
        out / "inpainted.png"
    )
    print(
        {
            "path": path,
            "shape": list(result.shape),
            "min": float(result.min()),
            "max": float(result.max()),
            "masked_fraction": float(mask.mean()),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
