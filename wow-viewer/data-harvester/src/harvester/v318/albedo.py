"""MCCV albedo division for Spec 318 (amendment 2026-12-15).

The authored minimap is albedo x baked hillshade. MCCV is the authored albedo
(3.x+ maps, including the development map). Dividing the minimap luma by the
MCCV luma leaves the hillshade, which is the signal the deterministic inversion
actually needs. Without this step the inversion fits albedo as relief and the
height stays rough.

MCCV sources, in priority order:
1. Spec 316 donor archive ``mccv_rgb`` signal (3.0.1 revisions).
2. Museum ADT MCCV, dumped to a 257x257 RGB .npy by ``inspect adt mccv-dump``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from harvester.v316.plainfile import PlainZarrArray


def mccv_luma_from_archive(
    archive: Path, rev_id: str, map_name: str, tile_x: int, tile_y: int
) -> np.ndarray | None:
    """Read the 257x257 MCCV RGB grid from a donor-archive revision."""
    path = Path(archive) / "revisions" / rev_id / "signals" / map_name / "mccv_rgb"
    if not (path / "zarr.json").exists():
        return None
    rgb = np.asarray(PlainZarrArray(path).read_prefix((tile_y, tile_x)), dtype=np.float32)
    if rgb.shape != (257, 257, 3):
        return None
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255.0


def mccv_luma_from_npy(path: Path) -> np.ndarray | None:
    """Read a dumped MCCV grid: raw 257x257x3 bytes (.rgb) or .npy."""
    path = Path(path)
    if not path.exists():
        return None
    if path.suffix == ".rgb" or path.suffix == ".bin":
        raw = np.fromfile(path, dtype=np.uint8)
        if raw.size != 257 * 257 * 3:
            return None
        arr = raw.reshape(257, 257, 3)
    else:
        arr = np.load(path, allow_pickle=False)
    if arr.shape == (257, 257, 3):
        return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / (
            255.0 if arr.max() > 1.0 else 1.0
        )
    if arr.shape == (257, 257):
        return np.asarray(arr, dtype=np.float32)
    return None


def divide_albedo(
    minimap_luma: np.ndarray,
    mccv_luma: np.ndarray,
    *,
    floor: float = 0.08,
    smooth_sigma: float = 1.0,
) -> np.ndarray:
    """Return hillshade = minimap_luma / mccv_luma, clamped and smoothed.

    MCCV is vertex-colour resolution (257x257) while the minimap is 256x256;
    the caller should resize one to the other. Zero/near-zero MCCV is floored
    so dark albedo does not explode the quotient.
    """
    m = np.asarray(minimap_luma, dtype=np.float32)
    a = np.asarray(mccv_luma, dtype=np.float32)
    if a.shape != m.shape:
        from PIL import Image
        a = np.asarray(
            Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8)).resize(
                (m.shape[1], m.shape[0]), Image.BILINEAR
            ),
            dtype=np.float32,
        ) / 255.0
    safe = np.maximum(a, floor)
    ratio = m / safe
    # The minimap carries its own exposure/gain, so the raw quotient is not in
    # [0,1] (on real tiles it saturates at 1.0 and loses all relief). Normalise
    # by the 2nd..98th percentile so the hillshade keeps its relative variation
    # and lands in a usable range for the photometric solver.
    lo, hi = np.percentile(ratio, (2.0, 98.0))
    if hi - lo > 1e-6:
        shade = (ratio - lo) / (hi - lo)
    else:
        shade = np.full_like(ratio, 0.5)
    if smooth_sigma > 0:
        from scipy.ndimage import gaussian_filter
        shade = gaussian_filter(shade, sigma=smooth_sigma)
    return np.clip(shade, 0.0, 1.0).astype(np.float32)
