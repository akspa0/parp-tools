"""Headless PM4 / ghost-tile -> GLB exporter (pure Python, no external GLB library).

Modes:
  --mode tile   : export a real PM4 tile's MSUR/MSVI/MSVT collision mesh to GLB (per-class colours).
  --mode ghost  : export the 59 absent ("ghost") tiles as REAL textured terrain, built from the
                  WoWMuseum 335-dev ADTs (MCVT heights) and textured with the development minimap PNGs.

GLB is a simple container: 12-byte header + JSON chunk + BIN chunk. This writer emits a minimal
glTF 2.0 binary with embedded PNG textures. No training, no GPU, no writes outside output/tmp.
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
DEV335 = ROOT.parent / "test_data" / "WoWMuseum" / "335-dev" / "World" / "Maps" / "development"
MINIMAP = ROOT.parent / "test_data" / "development" / "World" / "Textures" / "Minimap"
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
        0x03: (0.00, 0.90, 1.00, 0.85), 0x10: (0.00, 0.90, 0.45, 0.90),
        0x11: (0.30, 0.85, 0.39, 0.90), 0x12: (0.30, 0.85, 0.39, 0.90),
        0x13: (0.85, 0.00, 0.98, 0.85), 0x14: (1.00, 0.57, 0.00, 0.90),
        0x15: (1.00, 0.84, 0.00, 0.90),
    }.get(group_key, (0.16, 0.47, 1.00, 0.85))


def extract_height_257(adt_path: Path) -> np.ndarray:
    """Extract 257x257 MCVT height lattice (yards) from a root ADT (works for 3.3.5)."""
    data = adt_path.read_bytes()
    total = len(data)
    mcnk_offsets = []
    pos = 0
    while pos + 8 <= total:
        magic = data[pos : pos + 4][::-1]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        if magic == b"MCNK":
            mcnk_offsets.append(pos)
        pos += 8 + size
    h = np.zeros((257, 257), dtype=np.float32)
    valid = np.zeros((257, 257), dtype=bool)
    for off in mcnk_offsets:
        if off + 8 + 128 > total:
            continue
        header = data[off + 8 : off + 8 + 128]
        cx, cy = struct.unpack_from("<II", header, 4)
        if cx >= 16 or cy >= 16:
            continue
        ofs_mcvt = struct.unpack_from("<I", header, 0x14)[0]
        pos_z = struct.unpack_from("<f", header, 0x70)[0]
        if ofs_mcvt == 0 or off + 8 + ofs_mcvt + 145 * 4 > total:
            continue
        raw = np.frombuffer(data[off + 8 + ofs_mcvt : off + 8 + ofs_mcvt + 145 * 4], dtype=np.float32)
        if len(raw) != 145:
            continue
        idx = 0
        for row in range(17):
            inner = (row & 1) != 0
            count = 8 if inner else 9
            for col in range(count):
                lx = (col * 2 + 1) if inner else (col * 2)
                gx, gy = cx * 16 + lx, cy * 16 + row
                if gx < 257 and gy < 257:
                    h[gy, gx] = raw[idx] + pos_z
                    valid[gy, gx] = True
                idx += 1
    for y in range(257):
        for x in range(257):
            if not valid[y, x]:
                nbrs = []
                if x > 0 and valid[y, x - 1]:
                    nbrs.append(h[y, x - 1])
                if x < 256 and valid[y, x + 1]:
                    nbrs.append(h[y, x + 1])
                if y > 0 and valid[y - 1, x]:
                    nbrs.append(h[y - 1, x])
                if y < 256 and valid[y + 1, x]:
                    nbrs.append(h[y + 1, x])
                h[y, x] = float(np.mean(nbrs)) if nbrs else 0.0
    return h


def build_terrain_mesh(height257: np.ndarray, tile_x: int, tile_y: int, resolution: int = 64):
    """Build an NxN quad terrain mesh at the tile's world position, with UVs."""
    n = resolution
    positions = np.zeros((n + 1, n + 1, 3), dtype=np.float32)
    uvs = np.zeros((n + 1, n + 1, 2), dtype=np.float32)
    step = 256 / n
    for row in range(n + 1):
        for col in range(n + 1):
            x = tile_x * TILE_WORLD_SIZE + (col / n) * TILE_WORLD_SIZE
            z = tile_y * TILE_WORLD_SIZE + (row / n) * TILE_WORLD_SIZE
            src_row = min(256, int(round(row * step)))
            src_col = min(256, int(round(col * step)))
            y = float(height257[src_row, src_col])
            positions[row, col] = (x, y, z)
            uvs[row, col] = (col / n, row / n)
    indices = []
    for row in range(n):
        for col in range(n):
            a = row * (n + 1) + col
            b = a + 1
            c = a + (n + 1)
            d = c + 1
            indices.extend([a, c, b, b, c, d])
    return positions.reshape(-1, 3), uvs.reshape(-1, 2), np.array(indices, dtype=np.uint32)


def write_glb(output_path: Path, primitives: list[dict], bin_blob: bytes) -> None:
    gltf = {
        "asset": {"version": "2.0", "generator": "wow-viewer pm4_glb_export"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "pm4"}],
        "meshes": [{"primitives": primitives}], "materials": [], "accessors": [],
        "bufferViews": [], "buffers": [{"byteLength": len(bin_blob)}],
        "images": [], "samplers": [], "textures": [],
    }
    accessors, buffer_views, materials = [], [], []
    offset = 0

    def add_view(blob: bytes, target: int | None) -> int:
        nonlocal offset
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(blob)}
        if target is not None:
            view["target"] = target
        buffer_views.append(view)
        offset += len(blob)
        return len(buffer_views) - 1

    for prim in primitives:
        pos_bytes = prim.pop("_pos_bytes")
        uv_bytes = prim.pop("_uv_bytes")
        idx_bytes = prim.pop("_idx_bytes")
        pos_count = prim.pop("_pos_count")
        idx_count = prim.pop("_idx_count")
        color = prim.pop("_color")
        name = prim.pop("_name")
        png = prim.pop("_png", None)
        pos_view = add_view(pos_bytes, 34962)
        uv_view = add_view(uv_bytes, 34962)
        idx_view = add_view(idx_bytes, 34963)
        accessors.append({"bufferView": pos_view, "componentType": 5126, "count": pos_count,
                          "type": "VEC3", "min": prim.pop("_min"), "max": prim.pop("_max")})
        pos_acc = len(accessors) - 1
        accessors.append({"bufferView": uv_view, "componentType": 5126, "count": pos_count,
                          "type": "VEC2"})
        uv_acc = len(accessors) - 1
        accessors.append({"bufferView": idx_view, "componentType": 5125, "count": idx_count,
                          "type": "SCALAR"})
        idx_acc = len(accessors) - 1
        material = {"name": name, "pbrMetallicRoughness": {
            "baseColorFactor": list(color), "metallicFactor": 0.0, "roughnessFactor": 1.0},
            "doubleSided": True}
        if png is not None:
            img_view = add_view(png, None)
            gltf["images"].append({"bufferView": img_view, "mimeType": "image/png"})
            gltf["samplers"].append({"magFilter": 9729, "minFilter": 9987,
                                     "wrapS": 10497, "wrapT": 10497})
            gltf["textures"].append({"source": len(gltf["images"]) - 1,
                                     "sampler": len(gltf["samplers"]) - 1})
            material["pbrMetallicRoughness"]["baseColorTexture"] = {
                "index": len(gltf["textures"]) - 1}
        materials.append(material)
        prim["attributes"] = {"POSITION": pos_acc, "TEXCOORD_0": uv_acc}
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
    chunks = read_pm4_chunks(pm4_path)
    if not all(k in chunks for k in ("MSVT", "MSVI", "MSUR")):
        print(f"{pm4_path.name}: no MSUR/MSVI/MSVT geometry")
        return
    data = pm4_path.read_bytes()
    msvt_off, msvt_size = chunks["MSVT"]
    msvi_off, msvi_size = chunks["MSVI"]
    msur_off, msur_size = chunks["MSUR"]
    verts = np.frombuffer(data[msvt_off : msvt_off + msvt_size], dtype=np.float32).reshape(-1, 3)
    indices = np.frombuffer(data[msvi_off : msvi_off + msvi_size], dtype=np.uint32)
    by_class: dict[int, list] = defaultdict(list)
    for i in range(msur_size // 32):
        base = msur_off + i * 32
        group_key = data[base]
        index_count = data[base + 1]
        msvi_first = struct.unpack_from("<I", data, base + 20)[0]
        if index_count < 3 or msvi_first + index_count > len(indices):
            continue
        fan = indices[msvi_first : msvi_first + index_count]
        if fan.max() >= len(verts):
            continue
        def to_world(v):
            # Raw MSVT is already world-space in 0..34133 with raw Y = world X (tile X axis)
            # and raw X = world Y (tile Y axis). glTF is Y-up: (worldX, height, worldY).
            return np.array([v[1], v[2], v[0]], dtype=np.float32)
        v0 = to_world(verts[fan[0]])
        for k in range(1, index_count - 1):
            by_class[group_key].append((v0, to_world(verts[fan[k]]), to_world(verts[fan[k + 1]])))
    primitives, bin_parts = [], []
    for group_key, tris in sorted(by_class.items()):
        positions = np.array([v for tri in tris for v in tri], dtype=np.float32)
        uvs = np.zeros((len(positions), 2), dtype=np.float32)
        indices = np.arange(len(positions), dtype=np.uint32)
        primitives.append({
            "_pos_bytes": positions.tobytes(), "_uv_bytes": uvs.tobytes(),
            "_idx_bytes": indices.tobytes(), "_pos_count": len(positions),
            "_idx_count": len(indices), "_color": class_color(group_key),
            "_name": f"class_0x{group_key:02X}",
            "_min": positions.min(axis=0).tolist(), "_max": positions.max(axis=0).tolist(),
        })
        bin_parts.extend([positions.tobytes(), uvs.tobytes(), indices.tobytes()])
    write_glb(output_path, primitives, b"".join(bin_parts))
    print(f"{pm4_path.name}: {sum(len(t) for t in by_class.values())} triangles / "
          f"{len(by_class)} classes -> {output_path}")


def export_ghost(output_path: Path, resolution: int = 64) -> None:
    """Reconstruct absent tiles' portal boundaries from the PM4 cross-tile links.

    For every MSLK link with the 0xFFFF cross-tile marker whose target tile is absent, the link's
    MspiFirstIndex/MspiIndexCount window selects MSPI indices into MSPV — the portal quad geometry
    in the SOURCE tile that bridges to the absent tile. We transform those vertices to world space
    and build a GLB of the portal boundaries, grouped by target absent tile. This is the real PM4
    link data we hold about the absent tiles; no WoWMuseum ADT is used.
    """
    files = sorted(PM4_DIR.glob("development_*.pm4"))
    present = set()
    for path in files:
        parts = path.stem.split("_")
        if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
            present.add((int(parts[-2]), int(parts[-1])))

    # target absent tile -> list of portal polygons (each a list of world-space vertices)
    portals: dict[tuple[int, int], list[list[np.ndarray]]] = defaultdict(list)
    for path in files:
        chunks = read_pm4_chunks(path)
        if not all(k in chunks for k in ("MSLK", "MSPI", "MSPV")):
            continue
        parts = path.stem.split("_")
        if len(parts) < 3 or not parts[-1].isdigit() or not parts[-2].isdigit():
            continue
        sx, sy = int(parts[-2]), int(parts[-1])
        data = path.read_bytes()
        mslk_off, mslk_size = chunks["MSLK"]
        mspi_off, mspi_size = chunks["MSPI"]
        mspv_off, mspv_size = chunks["MSPV"]
        mspi = np.frombuffer(data[mspi_off : mspi_off + mspi_size], dtype=np.uint32)
        mspv = np.frombuffer(data[mspv_off : mspv_off + mspv_size], dtype=np.float32).reshape(-1, 3)
        for i in range(mslk_size // 20):
            base = mslk_off + i * 20
            link_id = struct.unpack_from("<I", data, base + 0x0C)[0]
            if (link_id >> 16) & 0xFFFF != 0xFFFF:
                continue
            tx, ty = link_id & 0xFF, (link_id >> 8) & 0xFF
            if (tx, ty) == (sx, sy) or (tx, ty) in present:
                continue
            first = struct.unpack_from("<i", data, base + 0x08 + 0)[0] & 0xFFFFFF
            if first & 0x800000:
                first -= 0x1000000
            count = data[base + 0x0B]
            if first < 0 or count < 2 or first + count > len(mspi):
                continue
            poly = []
            ok = True
            for j in range(count):
                vi = int(mspi[first + j])
                if vi >= len(mspv):
                    ok = False
                    break
                v = mspv[vi]
                # Raw MSPV is world-space in 0..34133: raw Y = world X, raw X = world Y.
                # glTF Y-up: (worldX, height, worldY) = (raw Y, raw Z, raw X).
                poly.append(np.array([v[1], v[2], v[0]], dtype=np.float32))
            if ok and len(poly) >= 2:
                portals[(tx, ty)].append(poly)

    # All absent tiles get a centre marker so the GLB shows where every ghost tile is.
    all_absent = set(portals.keys())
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
            if (link_id >> 16) & 0xFFFF != 0xFFFF:
                continue
            tx, ty = link_id & 0xFF, (link_id >> 8) & 0xFF
            if (tx, ty) != (sx, sy) and (tx, ty) not in present:
                all_absent.add((tx, ty))

    primitives, bin_parts = [], []
    # Centre markers for every absent tile (small cube at tile centre, 20 yd tall).
    marker_positions, marker_indices = [], []
    for (tx, ty) in sorted(all_absent):
        cx = (tx + 0.5) * TILE_WORLD_SIZE
        cz = (ty + 0.5) * TILE_WORLD_SIZE
        s = 8.0
        h = 20.0
        base = len(marker_positions)
        marker_positions.extend([
            [cx - s, 0, cz - s], [cx + s, 0, cz - s], [cx + s, 0, cz + s], [cx - s, 0, cz + s],
            [cx - s, h, cz - s], [cx + s, h, cz - s], [cx + s, h, cz + s], [cx - s, h, cz + s],
        ])
        marker_indices.extend([base + 4, base + 5, base + 6, base + 4, base + 6, base + 7])
        marker_indices.extend([base + 0, base + 1, base + 5, base + 0, base + 5, base + 4])
        marker_indices.extend([base + 1, base + 2, base + 6, base + 1, base + 6, base + 5])
        marker_indices.extend([base + 2, base + 3, base + 7, base + 2, base + 7, base + 6])
        marker_indices.extend([base + 3, base + 0, base + 4, base + 3, base + 4, base + 7])
    if marker_indices:
        mp = np.array(marker_positions, dtype=np.float32)
        mi = np.array(marker_indices, dtype=np.uint32)
        mu = np.zeros((len(mp), 2), dtype=np.float32)
        primitives.append({
            "_pos_bytes": mp.tobytes(), "_uv_bytes": mu.tobytes(), "_idx_bytes": mi.tobytes(),
            "_pos_count": len(mp), "_idx_count": len(mi), "_color": (0.2, 0.6, 1.0, 0.9),
            "_name": "ghost_tile_markers",
            "_min": mp.min(axis=0).tolist(), "_max": mp.max(axis=0).tolist(),
        })
        bin_parts.extend([mp.tobytes(), mu.tobytes(), mi.tobytes()])

    for (tx, ty), polys in sorted(portals.items()):
        positions = []
        indices = []
        for poly in polys:
            base = len(positions)
            positions.extend(poly)
            # fan the portal polygon
            for k in range(1, len(poly) - 1):
                indices.extend([base, base + k, base + k + 1])
        if not indices:
            continue
        pos_arr = np.array(positions, dtype=np.float32)
        idx_arr = np.array(indices, dtype=np.uint32)
        uvs = np.zeros((len(pos_arr), 2), dtype=np.float32)
        primitives.append({
            "_pos_bytes": pos_arr.tobytes(), "_uv_bytes": uvs.tobytes(),
            "_idx_bytes": idx_arr.tobytes(), "_pos_count": len(pos_arr),
            "_idx_count": len(idx_arr), "_color": (1.0, 0.35, 0.1, 0.9),
            "_name": f"ghost_portal_{tx:02d}_{ty:02d}",
            "_min": pos_arr.min(axis=0).tolist(), "_max": pos_arr.max(axis=0).tolist(),
        })
        bin_parts.extend([pos_arr.tobytes(), uvs.tobytes(), idx_arr.tobytes()])
    write_glb(output_path, primitives, b"".join(bin_parts))
    total_polys = sum(len(v) for v in portals.values())
    print(f"ghost tiles: {len(portals)} absent tiles, {total_polys} portal polygons -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tile", "ghost"], required=True)
    parser.add_argument("--pm4", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=64,
                        help="terrain quads per tile side for ghost mode (default 64)")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "tile":
        if args.pm4 is None:
            raise SystemExit("--pm4 required for tile mode")
        export_tile(args.pm4, args.output)
    else:
        export_ghost(args.output, args.resolution)
