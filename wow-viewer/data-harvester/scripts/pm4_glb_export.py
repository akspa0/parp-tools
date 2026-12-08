"""Headless PM4 -> GLB exporter (pure Python, no external GLB library).

Two modes:
  --mode tile   : export a real PM4 tile's MSUR/MSVI/MSVT collision mesh to GLB.
  --mode ghost  : export a diagnostic GLB of the 59 absent ("ghost") tiles, one flat quad per
                  absent tile at its world position, coloured by link count and raised by a
                  surface-count lower bound derived from the cross-tile links.

GLB is a simple container: 12-byte header + JSON chunk + BIN chunk. This writer emits a minimal
glTF 2.0 binary with per-class materials. No training, no GPU, no writes outside output/tmp.
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PM4_DIR = ROOT.parent / "test_data" / "development" / "World" / "Maps" / "development"
TILE_WORLD_SIZE = 533.33333
MAP_ORIGIN = 32.0 * TILE_WORLD_SIZE


def read_pm4_chunks(path: Path) -> dict[str, tuple[int, int]]:
    data = path.read_bytes()
    chunks: dict[str, tuple[int, int]] = {}
    pos = 0
    total = len(data)
    while pos + 8 <= total:
        magic = data[pos : pos + 4][::-1].decode("latin1", errors="ignore")
        size = struct.unpack_from("<I", data, pos + 4)[0]
        chunks[magic] = (pos + 8, size)
        pos += 8 + size
    return chunks


def class_color(group_key: int) -> tuple[float, float, float, float]:
    return {
        0x03: (0.00, 0.90, 1.00, 0.85),
        0x10: (0.00, 0.90, 0.45, 0.90),
        0x11: (0.30, 0.85, 0.39, 0.90),
        0x12: (0.30, 0.85, 0.39, 0.90),
        0x13: (0.85, 0.00, 0.98, 0.85),
        0x14: (1.00, 0.57, 0.00, 0.90),
        0x15: (1.00, 0.84, 0.00, 0.90),
    }.get(group_key, (0.16, 0.47, 1.00, 0.85))


def build_tile_triangles(path: Path) -> dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Return {groupKey: [(a,b,c), ...]} in world Y-up coordinates."""
    chunks = read_pm4_chunks(path)
    if "MSVT" not in chunks or "MSVI" not in chunks or "MSUR" not in chunks:
        return {}
    data = path.read_bytes()
    msvt_off, msvt_size = chunks["MSVT"]
    msvi_off, msvi_size = chunks["MSVI"]
    msur_off, msur_size = chunks["MSUR"]
    verts = np.frombuffer(data[msvt_off : msvt_off + msvt_size], dtype=np.float32).reshape(-1, 3)
    indices = np.frombuffer(data[msvi_off : msvi_off + msvi_size], dtype=np.uint32)
    n_sur = msur_size // 32
    by_class: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    for i in range(n_sur):
        base = msur_off + i * 32
        group_key = data[base]
        index_count = data[base + 1]
        msvi_first = struct.unpack_from("<I", data, base + 20)[0]
        if index_count < 3 or msvi_first + index_count > len(indices):
            continue
        fan = indices[msvi_first : msvi_first + index_count]
        if fan.max() >= len(verts):
            continue
        # PM4 MSVT is YXZ: world = (MAP_ORIGIN - x, MAP_ORIGIN - y, z). Convert to Y-up for glTF.
        def to_world(v: np.ndarray) -> np.ndarray:
            return np.array([MAP_ORIGIN - v[0], v[2], MAP_ORIGIN - v[1]], dtype=np.float32)
        v0 = to_world(verts[fan[0]])
        for k in range(1, index_count - 1):
            v1 = to_world(verts[fan[k]])
            v2 = to_world(verts[fan[k + 1]])
            by_class[group_key].append((v0, v1, v2))
    return by_class


def write_glb(output_path: Path, primitives: list[dict], bin_blob: bytes) -> None:
    """Write a minimal glTF 2.0 binary with the given primitives and BIN blob."""
    gltf = {
        "asset": {"version": "2.0", "generator": "wow-viewer pm4_glb_export"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "pm4"}],
        "meshes": [{"primitives": primitives}],
        "materials": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    # Accessors/bufferViews/materials are appended by the caller via primitives' metadata.
    # Rebuild them here from the primitive descriptors.
    accessors = []
    buffer_views = []
    materials = []
    offset = 0
    for prim in primitives:
        # positions
        pos_bytes = prim.pop("_pos_bytes")
        idx_bytes = prim.pop("_idx_bytes")
        pos_count = prim.pop("_pos_count")
        idx_count = prim.pop("_idx_count")
        color = prim.pop("_color")
        name = prim.pop("_name")
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(pos_bytes),
                             "target": 34962})
        pos_view = len(buffer_views) - 1
        offset += len(pos_bytes)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(idx_bytes),
                             "target": 34963})
        idx_view = len(buffer_views) - 1
        offset += len(idx_bytes)
        accessors.append({"bufferView": pos_view, "componentType": 5126, "count": pos_count,
                          "type": "VEC3", "min": prim.pop("_min"), "max": prim.pop("_max")})
        pos_acc = len(accessors) - 1
        accessors.append({"bufferView": idx_view, "componentType": 5125, "count": idx_count,
                          "type": "SCALAR"})
        idx_acc = len(accessors) - 1
        materials.append({"name": name, "pbrMetallicRoughness": {
            "baseColorFactor": list(color), "metallicFactor": 0.0, "roughnessFactor": 1.0},
            "doubleSided": True})
        prim["attributes"] = {"POSITION": pos_acc}
        prim["indices"] = idx_acc
        prim["material"] = len(materials) - 1
    gltf["accessors"] = accessors
    gltf["bufferViews"] = buffer_views
    gltf["materials"] = materials

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
    bin_blob += b"\x00" * ((4 - len(bin_blob) % 4) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    with output_path.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)


def export_tile(pm4_path: Path, output_path: Path) -> None:
    by_class = build_tile_triangles(pm4_path)
    if not by_class:
        print(f"{pm4_path.name}: no MSUR/MSVI/MSVT geometry")
        return
    primitives = []
    bin_parts = []
    for group_key, tris in sorted(by_class.items()):
        positions = np.array([v for tri in tris for v in tri], dtype=np.float32)
        indices = np.arange(len(positions), dtype=np.uint32)
        pos_bytes = positions.tobytes()
        idx_bytes = indices.tobytes()
        primitives.append({
            "_pos_bytes": pos_bytes, "_idx_bytes": idx_bytes,
            "_pos_count": len(positions), "_idx_count": len(indices),
            "_color": class_color(group_key), "_name": f"class_0x{group_key:02X}",
            "_min": positions.min(axis=0).tolist(), "_max": positions.max(axis=0).tolist(),
        })
        bin_parts.append(pos_bytes)
        bin_parts.append(idx_bytes)
    write_glb(output_path, primitives, b"".join(bin_parts))
    total_tris = sum(len(t) for t in by_class.values())
    print(f"{pm4_path.name}: {total_tris} triangles across {len(by_class)} classes -> {output_path}")


def export_ghost(output_path: Path) -> None:
    """Diagnostic GLB: one flat quad per absent tile, coloured by link count, raised by surface bound."""
    files = sorted(PM4_DIR.glob("development_*.pm4"))
    present = set()
    for path in files:
        parts = path.stem.split("_")
        if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
            present.add((int(parts[-2]), int(parts[-1])))
    ghost: dict[tuple[int, int], list[int]] = defaultdict(list)
    for path in files:
        chunks = read_pm4_chunks(path)
        if "MSLK" not in chunks:
            continue
        parts = path.stem.split("_")
        if len(parts) < 3 or not parts[-1].isdigit() or not parts[-2].isdigit():
            continue
        sx, sy = int(parts[-2]), int(parts[-1])
        off, size = chunks["MSLK"]
        data = path.read_bytes()
        for i in range(size // 20):
            base = off + i * 20
            link_id = struct.unpack_from("<I", data, base + 0x0C)[0]
            ref_index = struct.unpack_from("<H", data, base + 0x10)[0]
            if (link_id >> 16) & 0xFFFF != 0xFFFF:
                continue
            tx, ty = link_id & 0xFF, (link_id >> 8) & 0xFF
            if (tx, ty) == (sx, sy) or (tx, ty) in present:
                continue
            ghost[(tx, ty)].append(ref_index)

    positions = []
    indices = []
    for (tx, ty), refs in sorted(ghost.items()):
        # Tile world footprint (Y-up): x from tile X, z from tile Y.
        x0 = tx * TILE_WORLD_SIZE
        z0 = ty * TILE_WORLD_SIZE
        x1 = x0 + TILE_WORLD_SIZE
        z1 = z0 + TILE_WORLD_SIZE
        # Raise by surface-count lower bound (log scale) so bigger ghost tiles stand taller.
        h = float(np.log1p(max(refs)) * 20.0)
        base = len(positions)
        positions.extend([
            [x0, 0.0, z0], [x1, 0.0, z0], [x1, 0.0, z1], [x0, 0.0, z1],
            [x0, h, z0], [x1, h, z0], [x1, h, z1], [x0, h, z1],
        ])
        # top + sides
        indices.extend([base + 4, base + 5, base + 6, base + 4, base + 6, base + 7])
        indices.extend([base + 0, base + 1, base + 5, base + 0, base + 5, base + 4])
        indices.extend([base + 1, base + 2, base + 6, base + 1, base + 6, base + 5])
        indices.extend([base + 2, base + 3, base + 7, base + 2, base + 7, base + 6])
        indices.extend([base + 3, base + 0, base + 4, base + 3, base + 4, base + 7])

    if not positions:
        print("no ghost tiles found")
        return
    pos_arr = np.array(positions, dtype=np.float32)
    idx_arr = np.array(indices, dtype=np.uint32)
    primitives = [{
        "_pos_bytes": pos_arr.tobytes(), "_idx_bytes": idx_arr.tobytes(),
        "_pos_count": len(pos_arr), "_idx_count": len(idx_arr),
        "_color": (1.0, 0.35, 0.1, 0.9), "_name": "ghost_tiles",
        "_min": pos_arr.min(axis=0).tolist(), "_max": pos_arr.max(axis=0).tolist(),
    }]
    write_glb(output_path, primitives, pos_arr.tobytes() + idx_arr.tobytes())
    print(f"ghost tiles: {len(ghost)} -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tile", "ghost"], required=True)
    parser.add_argument("--pm4", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "tile":
        if args.pm4 is None:
            raise SystemExit("--pm4 required for tile mode")
        export_tile(args.pm4, args.output)
    else:
        export_ghost(args.output)
