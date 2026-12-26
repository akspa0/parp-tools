"""Build a Stage-2-ready development factor pack from the loose C# guide packs.

`dev-guide-packs/development` already carries `i_real.png`, `n_mcnr.npy`, `h_mcvt.npy`,
`meta.json` and optional masks, but lacks the `a_albedo.png` and `s_shade.npy` targets
required by `minimap_lab/dataset.py::discover_tiles`. This script derives them from the
development map's own files (no client MPQ, no datastore):

- `s_shade.npy` = clamp(Nw · sun, 0, 1) from `n_mcnr.npy` in the dataset's Nw=(-ny,-nx,nz)
  frame, using the fitted development sun (az 217.2°, el 39.5°).
- `a_albedo.png` = clamp(i_real / max(s_shade, 0.15), 0, 1), lightly smoothed — the
  physical albedo/shade decomposition used by `dataset.py::fit_real_sun_direction`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

HARVESTER_SRC = Path(__file__).resolve().parents[1] / "src"
if str(HARVESTER_SRC) not in sys.path:
    sys.path.insert(0, str(HARVESTER_SRC))

from minimap_lab.dataset import _spherical_light_dir  # noqa: E402

DEFAULT_GUIDE_ROOT = (
    Path(__file__).resolve().parents[2] / "output" / "minimap-lab" / "dev-guide-packs" / "development"
)
DEFAULT_OUT_ROOT = (
    Path(__file__).resolve().parents[2] / "output" / "minimap-lab" / "factors-development" / "development"
)
COPIED_FILES = ("meta.json", "i_real.png", "n_mcnr.npy", "h_mcvt.npy", "m_water.png", "m_obj.png", "mprr_masks_256.npy", "h_wdl_257.npy", "wl_height_256.npy")


def build_pack(
    guide_root: Path = DEFAULT_GUIDE_ROOT,
    out_root: Path = DEFAULT_OUT_ROOT,
    *,
    azimuth_deg: float = 217.2,
    elevation_deg: float = 39.5,
    albedo_floor: float = 0.15,
    smooth_radius: float = 0.6,
) -> dict[str, Any]:
    sun = np.asarray(_spherical_light_dir(azimuth_deg, elevation_deg), dtype=np.float32)
    written = 0
    skipped: dict[str, int] = {"no_meta": 0, "no_real_adt": 0, "no_real_minimap": 0, "missing_input": 0}

    for tile_dir in sorted(guide_root.glob("*_*")):
        if not tile_dir.is_dir():
            continue
        meta_path = tile_dir / "meta.json"
        if not meta_path.is_file():
            skipped["no_meta"] += 1
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta.get("has_real_adt"):
            skipped["no_real_adt"] += 1
            continue
        if not meta.get("has_real_minimap"):
            skipped["no_real_minimap"] += 1
            continue
        normal_path = tile_dir / "n_mcnr.npy"
        real_path = tile_dir / "i_real.png"
        if not (normal_path.is_file() and real_path.is_file()):
            skipped["missing_input"] += 1
            continue

        n = np.load(normal_path).astype(np.float32)[:256, :256]
        if n.shape != (256, 256, 3):
            skipped["missing_input"] += 1
            continue
        nw = np.stack([-n[..., 1], -n[..., 0], n[..., 2]], axis=-1)
        shade = np.clip(nw @ sun, 0.0, 1.0).astype(np.float32)

        real = np.asarray(Image.open(real_path).convert("RGB"), dtype=np.float32) / 255.0
        if real.shape != (256, 256, 3):
            skipped["missing_input"] += 1
            continue
        albedo = np.clip(real / np.maximum(shade[..., None], albedo_floor), 0.0, 1.0)
        albedo_u8 = np.rint(albedo * 255.0).astype(np.uint8)
        if smooth_radius > 0:
            albedo_img = Image.fromarray(albedo_u8, mode="RGB").filter(ImageFilter.GaussianBlur(smooth_radius))
        else:
            albedo_img = Image.fromarray(albedo_u8, mode="RGB")

        out_dir = out_root / tile_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in COPIED_FILES:
            src = tile_dir / name
            if src.is_file():
                shutil.copy2(src, out_dir / name)
        albedo_img.save(out_dir / "a_albedo.png")
        np.save(out_dir / "s_shade.npy", shade)
        Image.fromarray(np.rint(shade * 255.0).astype(np.uint8), mode="L").save(out_dir / "s_shade.png")
        written += 1

    return {
        "guide_root": str(guide_root),
        "out_root": str(out_root),
        "sun": {"azimuth_deg": azimuth_deg, "elevation_deg": elevation_deg},
        "written": written,
        "skipped": skipped,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guide-root", type=Path, default=DEFAULT_GUIDE_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--azimuth", type=float, default=217.2)
    parser.add_argument("--elevation", type=float, default=39.5)
    args = parser.parse_args()
    print(json.dumps(build_pack(args.guide_root, args.out_root, azimuth_deg=args.azimuth, elevation_deg=args.elevation), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
