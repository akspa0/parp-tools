"""Clean paired corpus builder for Spec 318 (T004, T005, T008, T009).

Reads clean signals from the Spec 316 donor archive (plain-file Zarr v3) and
writes one NPZ payload plus one manifest row per accepted tile. The depth-map
prior is OPTIONAL: it is attached by content hash when the operator supplies
the recovered ComfyUI files, otherwise the sample records ``depth_status:
absent``. No depth map is ever regenerated here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from harvester.v316.plainfile import PlainZarrArray
from harvester.v318.albedo import divide_albedo
from harvester.v318.inversion import clean_minimap_luma
from harvester.v318.lighting import load_lighting_match

CORE_SIGNALS: dict[str, tuple[int, ...]] = {
    "height_257": (257, 257),
    "normal_xyz": (257, 257, 3),
    "minimap_rgb": (256, 256, 3),
    "wdl_outer_17": (17, 17),
    "wdl_inner_16": (16, 16),
    "alpha_256": (256, 256, 4),
    "mcly_texture_ids": (16, 16, 4),
    "liquid_present": (256, 81),
}
RAGGED_SIGNALS = ("mddf", "modf", "mtex_texture_paths")
CLEAN_LIGHT_SHAPE = (256, 256)
MANIFEST_COLUMNS = (
    "tile_id", "source_digest", "depth_status", "depth_digest",
    "rejection_reason", "payload",
    "clean_light_status", "lighting_azimuth_deg", "lighting_elevation_deg",
    "lighting_source",
)


class SampleRejectedError(RuntimeError):
    """A tile is rejected with a named reason; never silently dropped."""


@dataclass(frozen=True)
class CorpusSummary:
    tiles_seen: int
    tiles_written: int
    tiles_rejected: int
    depth_attached: int
    depth_absent: int
    reasons: dict[str, int]


def _digest_arrays(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        h.update(name.encode("utf-8"))
        a = np.ascontiguousarray(arrays[name], dtype="<f4" if np.issubdtype(arrays[name].dtype, np.floating) else arrays[name].dtype)
        h.update(a.tobytes())
    return h.hexdigest()


def read_tile_signals(
    revision_dir: Path,
    map_name: str,
    tile_x: int,
    tile_y: int,
) -> dict[str, np.ndarray]:
    """Read the core signals for one tile from a revision's Zarr arrays."""
    signals_dir = revision_dir / "signals" / map_name
    out: dict[str, np.ndarray] = {}
    for name in CORE_SIGNALS:
        path = signals_dir / name
        if not (path / "zarr.json").exists():
            raise SampleRejectedError(f"missing_signal:{name}")
        try:
            arr = PlainZarrArray(path).read_prefix((tile_y, tile_x))
        except Exception as exc:  # noqa: BLE001 - named reason, no silent drop
            raise SampleRejectedError(f"read_failed:{name}:{type(exc).__name__}") from exc
        out[name] = np.asarray(arr)
    return out


def _present_flag(
    revision_dir: Path,
    map_name: str,
    tile_x: int,
    tile_y: int,
    name: str,
) -> bool | None:
    """Read a ``present_<signal>`` flag; None when the archive has no such flag."""
    path = revision_dir / "signals" / map_name / f"present_{name}"
    if not (path / "zarr.json").exists():
        return None
    try:
        arr = np.asarray(PlainZarrArray(path).read_prefix((tile_y, tile_x)))
    except Exception:  # noqa: BLE001 - treat unreadable flag as unknown
        return None
    return bool(arr.size and arr.max() > 0)


def validate_sample(signals: dict[str, np.ndarray]) -> str | None:
    """Return a named rejection reason, or None when the sample is valid."""
    for name, expected in CORE_SIGNALS.items():
        arr = signals.get(name)
        if arr is None:
            return f"missing_signal:{name}"
        if tuple(arr.shape) != expected:
            return f"bad_shape:{name}:{tuple(arr.shape)}"
        if not np.isfinite(arr).all():
            return f"non_finite:{name}"
    h = signals["height_257"]
    if float(np.abs(h).max()) > 20000.0:
        return "out_of_world_bounds:height_257"
    n = signals["normal_xyz"]
    mag = np.linalg.norm(n, axis=-1)
    nonzero = mag > 1e-6
    # Alpha 0.5.3 normals are encoded with ~0.10 magnitude deviation (the archive
    # records mcnr unavailable at >0.08); accept up to 0.15, reject gross corruption.
    if nonzero.any() and not (np.abs(mag[nonzero] - 1.0) < 0.15).all():
        return "bad_normals:normal_xyz"
    return None


def _read_optional_signal(
    revision_dir: Path,
    map_name: str,
    tile_x: int,
    tile_y: int,
    name: str,
) -> np.ndarray | None:
    """Read an optional archive signal; return None when absent or unreadable."""
    path = revision_dir / "signals" / map_name / name
    if not (path / "zarr.json").exists():
        return None
    try:
        return np.asarray(PlainZarrArray(path).read_prefix((tile_y, tile_x)))
    except Exception:  # noqa: BLE001 - optional signal, named status recorded
        return None


def compute_clean_light_variant(
    signals: dict[str, np.ndarray],
    mccv_rgb: np.ndarray | None,
) -> np.ndarray | None:
    """Return the albedo-divided hillshade (minimap luma / MCCV luma), or None.

    The authored minimap is albedo x baked hillshade; dividing by the MCCV
    albedo leaves the hillshade the refiner should learn from. Returns None
    when the tile has no MCCV albedo (the caller records ``clean_light_status``).
    """
    if mccv_rgb is None or tuple(mccv_rgb.shape) != (257, 257, 3):
        return None
    minimap = signals.get("minimap_rgb")
    if minimap is None:
        return None
    mccv = np.asarray(mccv_rgb, dtype=np.float32)
    mccv_luma = (0.299 * mccv[..., 0] + 0.587 * mccv[..., 1] + 0.114 * mccv[..., 2]) / 255.0
    target = clean_minimap_luma(np.asarray(minimap, dtype=np.float32))
    return divide_albedo(target, mccv_luma)


def attach_lighting(
    lighting_dir: Path | None,
    map_name: str,
    tile_x: int,
    tile_y: int,
) -> tuple[float | None, float | None, str]:
    """Attach per-tile lighting provenance from C# ``lighting-match`` JSON files.

    Looks for ``lighting_<x>_<y>.json`` or ``<map>_<x>_<y>.json``. Returns
    ``(azimuth, elevation, source)``; ``source`` is ``absent`` when no usable
    record is found (never fabricated).
    """
    if lighting_dir is None or not lighting_dir.exists():
        return None, None, "absent"
    candidates = [
        lighting_dir / f"lighting_{tile_x}_{tile_y}.json",
        lighting_dir / f"{map_name}_{tile_x}_{tile_y}.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            match = load_lighting_match(path)
        except (ValueError, OSError):
            continue
        return match.azimuth_deg, match.elevation_deg, match.source
    return None, None, "absent"


def attach_depth(
    depth_dir: Path | None,
    tile_id: str,
    map_name: str,
    tile_x: int,
    tile_y: int,
) -> tuple[np.ndarray | None, str, str | None]:
    """Attach a depth prior by content hash. Never regenerate."""
    if depth_dir is None or not depth_dir.exists():
        return None, "absent", None
    candidates = [
        depth_dir / f"{map_name}_{tile_x}_{tile_y}.npy",
        depth_dir / f"{tile_x}_{tile_y}.npy",
        depth_dir / f"{tile_id.replace('/', '_')}.npy",
    ]
    for path in candidates:
        if path.exists():
            arr = np.load(path, allow_pickle=False)
            if tuple(arr.shape) != (257, 257) or not np.isfinite(arr).all():
                return None, "absent", None
            return np.asarray(arr, dtype="<f4"), "attached", hashlib.sha256(arr.tobytes()).hexdigest()
    return None, "absent", None


def _manifest_schema() -> pa.Schema:
    return pa.schema([
        ("tile_id", pa.string()),
        ("source_digest", pa.string()),
        ("depth_status", pa.string()),
        ("depth_digest", pa.string()),
        ("rejection_reason", pa.string()),
        ("payload", pa.string()),
        ("clean_light_status", pa.string()),
        ("lighting_azimuth_deg", pa.float64()),
        ("lighting_elevation_deg", pa.float64()),
        ("lighting_source", pa.string()),
    ])


def build_corpus(
    archive: Path,
    out: Path,
    depth_dir: Path | None = None,
    lighting_dir: Path | None = None,
    *,
    apply: bool = False,
    max_tiles: int | None = None,
) -> CorpusSummary:
    """Build the clean corpus. Dry-run by default; ``apply`` writes files."""
    archive = Path(archive)
    out = Path(out)
    revisions = pq.read_table(archive / "revisions.parquet").to_pylist()
    rows: list[dict[str, Any]] = []
    reasons: dict[str, int] = {}
    seen = written = depth_attached = depth_absent = 0

    for rev in revisions:
        if rev.get("state") != "complete":
            continue
        rev_dir = archive / "revisions" / rev["rev_id"]
        tiles = pq.read_table(rev_dir / "manifest" / "tiles.parquet").to_pylist()
        for tile in tiles:
            if max_tiles is not None and seen >= max_tiles:
                break
            if tile.get("status") != "complete":
                continue
            seen += 1
            map_name = tile["map"]
            tx, ty = int(tile["tile_x"]), int(tile["tile_y"])
            tile_id = f"{rev['build_id']}/{map_name}/{tx}_{ty}"
            try:
                signals = read_tile_signals(rev_dir, map_name, tx, ty)
            except SampleRejectedError as exc:
                reason = str(exc)
                reasons[reason] = reasons.get(reason, 0) + 1
                rows.append({
                    "tile_id": tile_id, "source_digest": "", "depth_status": "absent",
                    "depth_digest": None, "rejection_reason": reason, "payload": None,
                    "clean_light_status": "absent", "lighting_azimuth_deg": None,
                    "lighting_elevation_deg": None, "lighting_source": "absent",
                })
                continue
            reason = validate_sample(signals)
            if reason is None:
                # The archive stores all-zero arrays for absent signals; the
                # present_* flags are the authoritative presence record. A blank
                # tile with an all-zero minimap must not enter the corpus.
                for signal_name in ("minimap_rgb", "height_257"):
                    present = _present_flag(rev_dir, map_name, tx, ty, signal_name)
                    if present is False:
                        reason = f"absent_signal:{signal_name}"
                        break
            if reason is not None:
                reasons[reason] = reasons.get(reason, 0) + 1
                rows.append({
                    "tile_id": tile_id, "source_digest": "", "depth_status": "absent",
                    "depth_digest": None, "rejection_reason": reason, "payload": None,
                    "clean_light_status": "absent", "lighting_azimuth_deg": None,
                    "lighting_elevation_deg": None, "lighting_source": "absent",
                })
                continue
            depth, status, depth_digest = attach_depth(depth_dir, tile_id, map_name, tx, ty)
            if status == "attached":
                depth_attached += 1
            else:
                depth_absent += 1
            mccv_rgb = _read_optional_signal(rev_dir, map_name, tx, ty, "mccv_rgb")
            clean_light = compute_clean_light_variant(signals, mccv_rgb)
            clean_light_status = "attached" if clean_light is not None else "absent"
            light_az, light_el, light_source = attach_lighting(lighting_dir, map_name, tx, ty)
            digest = _digest_arrays(signals)
            payload_rel = f"payload/{tile_id.replace('/', '__')}.npz"
            if apply:
                payload_path = out / payload_rel
                payload_path.parent.mkdir(parents=True, exist_ok=True)
                save = {f"signal_{k}": v for k, v in signals.items()}
                if depth is not None:
                    save["depth_prior"] = depth
                if clean_light is not None:
                    save["clean_light_variant"] = clean_light
                np.savez_compressed(payload_path, **save)
            rows.append({
                "tile_id": tile_id, "source_digest": digest, "depth_status": status,
                "depth_digest": depth_digest, "rejection_reason": None, "payload": payload_rel,
                "clean_light_status": clean_light_status,
                "lighting_azimuth_deg": light_az,
                "lighting_elevation_deg": light_el,
                "lighting_source": light_source,
            })
            written += 1
        if max_tiles is not None and seen >= max_tiles:
            break

    if apply:
        out.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows, schema=_manifest_schema()), out / "manifest.parquet")
        (out / "summary.json").write_text(
            json.dumps({
                "tiles_seen": seen, "tiles_written": written,
                "tiles_rejected": seen - written, "depth_attached": depth_attached,
                "depth_absent": depth_absent, "reasons": reasons,
            }, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return CorpusSummary(seen, written, seen - written, depth_attached, depth_absent, reasons)
