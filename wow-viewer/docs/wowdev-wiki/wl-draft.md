# WL* (`WLW`, `WLM`, `WLL`, `WLQ`) — Format Specification & Rendering Guide

**Baseline `wowdev.wiki` Articles:**
- [WLW](https://wowdev.wiki/WLW) · [WLM](https://wowdev.wiki/WLM) · [WLQ](https://wowdev.wiki/WLQ)
- Related client liquid specs: [ADT/v18 (`MCLQ` / `MH2O`)](https://wowdev.wiki/ADT/v18) · [DB/LiquidType](https://wowdev.wiki/DB/LiquidType)

**Confidence labels** (per [wowdev-wiki/README.md](README.md)): **Verified** (backed by shared parser/rasterizer/test behavior), **Working interpretation** (consistent with corpus behavior and active rendering tooling), **Open** (observed fields whose native editor semantics remain undecoded).

---

## 1. Overview & `wowdev.wiki` Assumptions vs. Modifications

`WL*` files (`.wlw`, `.wlm`, `.wll`, `.wlq`) are **editor-side liquid heightmap project files** stored alongside map source data (typically `World\Maps\<MapName>\`). They are **not read by any shipped WoW game client** (clients read baked `MCLQ` or `MH2O` inside ADT tiles), but preserve 4×4 Z-up liquid patches—including water bodies that were later omitted or deleted from compiled tiles.

| Aspect | `wowdev.wiki` Baseline Assumption | Empirically Verified / Codebase Modification |
|---|---|---|
| **Magic (`0x00`)** | `WLW` lists `char magic[4]; // LIQ*` ([WLW](https://wowdev.wiki/WLW)). | Real little-endian streams use **`"*QIL"`** (`0x4C49512A`) as well as `"LIQ*"` (`0x2A51494C`); `WLQ` uses `"2QIL"` (`0x4C495132`). |
| **`WLW` `LiquidType` enum** | Lists `0=still, 1=ocean, ?=2, 4=slow/river, 6=magma, 8=fast` — omitting `3` ([WLW](https://wowdev.wiki/WLW)). | **`3` maps to `Slime`** (`0=StillWater, 1=Ocean, 3=Slime, 4=River, 6=Magma, 8=FastWater`). |
| **`WLM` & `.wll` variants** | [WLM](https://wowdev.wiki/WLM) assumes `liquidType` in the header is always `6`; `.wll` (Water Level Lava) is undocumented. | Both `.wlm` (magma) and `.wll` (lava) share the 16-byte `WLW` container layout. Parsers should **preserve `RawLiquidType` untouched** for inspection while resolving the effective liquid family to **`Magma`** (in the canonical 4-type terrain palette `Water / Ocean / Magma / Slime`). |
| **`block2` & trailing byte** | [WLW](https://wowdev.wiki/WLW) notes an optional `block2[block2_count]` (observed in `world/maps/azeroth/test.wlm`) and trailing `char unknown` for `version >= 1`. | Standard map `.wl*` parsing terminates cleanly after `BlockCount` 360-byte blocks (`block2` is unimplemented/ignored in `wow-viewer` readers). |
| **Triangulation & rendering** | Wiki notes only that 16 vertices start at lower-right (`15..0`), with no triangulation, coordinate mapping, terrain clipping, or pass ordering. | Section 3 specifies the complete patch triangulation, coordinate transform, body welding, Pass-2 depth/blend state, shader behavior, and artifact-prevention rules. |

---

## 2. Binary Format Specification (Little-Endian) (`Verified`)

All integers and IEEE-754 floats are little-endian. Each file consists of one header (`16` bytes for `WLW`/`WLM`/`WLL`; `38` bytes for `WLQ`) followed by `BlockCount` fixed-size `360`-byte blocks.

### 2.1 Magic & Container Detection

| Magic (ASCII) | LE `uint32` | Family | Identification Rule |
|---|---|---|---|
| `"*QIL"` or `"LIQ*"` | `0x4C49512A` / `0x2A51494C` | `WLW` / `WLM` / `WLL` | Extension `.wlm` → `WLM`; `.wll` → `WLL`; otherwise → `WLW`. |
| `"2QIL"` | `0x4C495132` | `WLQ` | Alternate WMO-style header; always `WLQ`. |

> **Container Caveat (`Verified`):** Because `WLW`, `WLM`, and `WLL` share the `"*QIL"` / `"LIQ*"` magic, parsing a `.wlm` or `.wll` byte stream without preserving its extension misclassifies it as `WLW` and reads `RawLiquidType` instead of applying the `Magma` family override.

### 2.2 `WLW` / `WLM` / `WLL` Header (16 bytes)

```c
struct WlwHeader {
  char     magic[4];        // "*QIL" or "LIQ*"
  uint16_t version;         // format version
  uint16_t unk06;           // Open (often 1)
  uint16_t rawLiquidType;   // WLW liquid enum (preserved verbatim)
  uint16_t padding;
  uint32_t blockCount;      // count of 360-byte WlBlock records
}; // 16 bytes (0x10)
```

### 2.3 `WLQ` Header (38 bytes)

```c
struct WlqHeader {
  char     magic[4];        // "2QIL"
  uint16_t version;         // format version
  uint16_t unk06;           // Open (often 1)
  uint8_t  unk08[4];        // observed 0 (Open)
  uint32_t rawLiquidType;   // WMO-style liquid enum (0..3)
  uint16_t unk10[9];        // 18 bytes (Open)
  uint32_t blockCount;      // count of 360-byte WlBlock records
}; // 38 bytes (0x26)
```

### 2.4 Block Record (360 bytes, identical across `WLW`/`WLM`/`WLL`/`WLQ`)

```c
struct WlVertex {
  float x;
  float y;
  float z;                  // Z-up elevation
};

struct WlBlock {
  WlVertex vertices[16];    // 0x000 (192 bytes): 4x4 grid stored in REVERSE order (15..0)
  float    coordX;          // 0x0C0 (4 bytes): internal grid X (Open — diagnostic metadata)
  float    coordY;          // 0x0C4 (4 bytes): internal grid Y (Open — diagnostic metadata)
  uint16_t data[80];        // 0x0C8 (160 bytes): unknown metadata words (Open)
}; // 360 bytes (0x168)
```

**4×4 Vertex Ordering (`Verified`):**
- `vertices[0..15]` is serialized from the **lower-right corner** `(row 3, col 3)` backward to the **upper-left corner** `(row 0, col 0)` at `vertices[15]`.
- Reversing the linear index restores row-major `(row, col) ∈ [0..3] × [0..3]`:
  ```text
  fileIndex(row, col) = 15 - (row * 4 + col)
  heights4x4[row * 4 + col] = vertices[15 - (row * 4 + col)].z
  ```
- **Lower-Right Anchor Trap:** `vertices[0]` is the **lower-right** corner, not the upper-left corner or patch center. Do not assign a block to a single ADT tile/chunk from `vertices[0]` alone if the patch straddles a tile boundary.

### 2.5 Cross-System Liquid Type Mapping (`Verified`)

| Raw `WLW` | Raw `WLQ` | Container | Resolved Family | Basic Palette (`0..3`) | `MCLQ` Byte | `MH2O` `LiquidTypeId` (`VertexFormat`) |
|---|---|---|---|---|---|---|
| `0` | — | `WLW` | `StillWater` | `Water (0)` | `River (4)` | `14` (`HeightDepth`) |
| `1` | `1` | `WLW` / `WLQ` | `Ocean` | `Ocean (1)` | `Ocean (1)` | `17` (`HeightDepth`) |
| `4` | `0` | `WLW` / `WLQ` | `River` | `Water (0)` | `River (4)` | `13` (`HeightDepth`) |
| `6` | `2` | `WLW` / `WLQ` | `Magma` | `Magma (2)` | `Magma (6)` | `19` (`HeightUv`) |
| `3` | `3` | `WLW` / `WLQ` | `Slime` | `Slime (3)` | `Slime (3)` | `20` (`HeightDepth`) |
| `8` | — | `WLW` | `FastWater` | `Water (0)` | `River (4)` | `13` (`HeightDepth`) |
| *any* | — | `WLM` / `WLL` | `Magma` | `Magma (2)` | `Magma (6)` | `19` (`HeightUv`) |

---

## 3. How to Render `WL*` Data Properly

### 3.1 Reconstruct the 4×4 Surface Patch (Avoid the Checkerboard Bug)

A `WL*` block is a **continuous 4×4 vertex surface** covering `3 × 3 = 9` quads (`18` triangles), not 16 sparse point samples. Plotting only block origins or vertices produces a 16×16 checkerboard artifact.

For each block, emit all 16 vertices (or weld matching boundary vertices) and triangulate each quad `(row = 0..2, col = 0..2)`:

```text
tl = 15 - (row * 4 + col)
tr = 15 - (row * 4 + col + 1)
bl = 15 - ((row + 1) * 4 + col)
br = 15 - ((row + 1) * 4 + col + 1)
```

- Emit consistent upward-facing (`+Z`) winding across all terrain liquids: `(tl, bl, tr)` and `(tr, bl, br)` (matching standard `MCLQ`/`MH2O` 9×9 chunk triangulation).

### 3.2 Align Coordinates to the Terrain Grid

Standard WoW world constants (`64 × 64` tiles, `16 × 16` chunks per tile):

```text
TileSize  = 533.33333f     // 16 * 33.33333f
MapOrigin = 17066.66666f   // 32 * TileSize
```

In WoW world coordinates (`wowX` = North↔South, `wowY` = East↔West, `wowZ` = elevation):

```text
tileX = clamp(floor((MapOrigin - wow.Y) / TileSize), 0, 63)   // column (E <-> W)
tileY = clamp(floor((MapOrigin - wow.X) / TileSize), 0, 63)   // row    (N <-> S)

rendererPos = (MapOrigin - wow.Y, MapOrigin - wow.X, wow.Z)
```

- **Tile Assignment Rule:** Assign or clip each block against **every** `(tileX, tileY)` overlapped by its 4×4 bounding box, rather than testing only `vertices[0]`, so border-straddling lakes are not clipped at tile seams.
- **Coordinate-Space Check:** Always verify whether incoming `WL*` vertices are stored in WoW world coordinates (requiring `(MapOrigin - v.Y, MapOrigin - v.X, v.Z)`) or already pre-transformed into your renderer's frame before uploading to GPU buffers.

### 3.3 Group Coherent Water Bodies & Partition for Culling

Because one `.wlw` file can contain multiple disjoint pools or tiers, group blocks via BFS (`PlaneWelded` mode):
- Two blocks belong to the same body when their XY bounds touch within `0.5` yd (`xyTolerance = 0.5f`), overlap along the perpendicular axis, and all 4 shared edge vertex heights match within `0.5` yd (`PlaneHeightTolerance`).
- Partition each body's geometry into `64 × 64` `(tileX, tileY)` draw fragments (plus an out-of-range bucket) with `uint32` index buffers (multi-block bodies can exceed `65,535` vertices), padded fragment AABBs (`±2.0` yd), and camera-window + frustum + distance culling (`maxRenderDistance = max(256, FogEnd + 96)`).

### 3.4 Render Pass, OpenGL State & Shading

1. **Pass Order:** Draw liquids in **Pass 2 (Liquid)** *after* all opaque terrain, opaque WMO, and opaque M2 passes (so the opaque depth buffer is populated) and *before* **Pass 3 (Transparent)** models/particles.
2. **GL State:**
   - Depth test **enabled** (`GL_LEQUAL`) so terrain slopes and submerged rocks occlude underwater pixels cleanly.
   - Depth writes **disabled** (`glDepthMask(false)`) so semi-transparent water does not occlude submerged geometry or deeper transparent layers.
   - Alpha blending **enabled** (`GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA`).
   - Backface culling **disabled** (`glDisable(GL_CULL_FACE)`) if underwater camera viewing is supported; otherwise enforce consistent `+Z` CCW winding.
   - Restore `glDepthMask(true)`, `glDisable(GL_BLEND)`, `glEnable(GL_CULL_FACE)`, and `GL_FILL` at pass end.
3. **Recommended Shading & Artifact Prevention:**
   - **Prevent subterranean bleed-through:** Keep opaque terrain depth intact when drawing, or clip baked masks against terrain (`surfaceZ >= terrainZ`).
   - **Avoid double-blending over `MCLQ`/`MH2O`:** Never blend `WL*` unconditionally on top of existing `MCLQ`/`MH2O` surfaces covering the same region; arbitrate strictly as **`MH2O > MCLQ > WL*`**.
   - **Compute patch normals:** Compute per-vertex normals from adjacent 4×4 patch vertices rather than assuming `(0, 0, 1)` so sloped rivers and waterfalls reflect sunlight accurately.
   - **Type-aware animation & wireframe sync:** Apply sinusoidal ripple displacement only to water/ocean/slime (not rigid magma crusts, or use viscous UV scroll), and apply identical displacement to any selection wireframe overlay so lines do not z-fight through the surface.
   - **Back-to-front sorting & shoreline fade:** Sort overlapping transparent liquid fragments back-to-front by camera distance, generate continuous world-space UVs (`worldXY / scale`) for textured shaders, and attenuate alpha by `(sceneDepth - waterDepth)` near shorelines.

---

## 4. Rasterization & Conversion Pipelines (`Verified` / `Working interpretation`)

### 4.1 257×257 Rasterization (Terrain Tensor / Mask Generation)

- Rasterize all 9 quads (18 triangles) per block at pixel centers `(x + 0.5, y + 0.5)` using barycentric coordinates (`scale = (resolution - 1) / TileSize`), mapping WoW world `(wow.X, wow.Y)` to raster `(row, col)`.
- Resolve multi-file type overlaps deterministically (`Magma < Slime < Ocean < Water`).
- Clip against aligned finite terrain heights (`KeepOnlyAboveTerrain`: clear pixel where `surfaceZ < terrainZ` or terrain is missing/non-finite).
- Composite unified liquid masks/heights with strict priority **`MH2O > MCLQ` (upsampled 129×129 → 257×257) `> WL*`**.

### 4.2 Conversion to `MCLQ` / `MH2O`

- Reverse `vertices[15 - i]` to get `heights4x4` and bilinearly upsample to `9 × 9`:
  `u = (x / 8.0) * 3.0`, `v = (y / 8.0) * 3.0` (`x, y ∈ 0..8`).
- Emit `804`-byte Alpha `MCLQ` chunks (`MinHeight`, `MaxHeight`, `81 × 8`B vertices, `64`B `TileFlags`, `nFlowvs=0`, `80`B flows) or `MH2O` `8 × 8` chunks (`HeightUv` for magma `19`, `HeightDepth` with `DepthMap = 128` for water/ocean/slime).
- **Multi-chunk caveat:** Do not map an entire `WL*` block to a single `(chunkX, chunkY)` using only `Vertices[0]` when converting blocks larger than `33.33` yd; sample world-space chunks overlapped by the block's full 4×4 footprint.

---

## 5. Reference Implementation Notes (`wow-viewer`)

- **Core models & reader:** `wow-viewer/src/core/WowViewer.Core/Maps/WlFile.cs` and `WowViewer.Core.IO/Maps/WlFileReader.cs`.
- **Duplicate IO model/reader & converter:** `wow-viewer/src/core/WowViewer.Core.IO/Liquids/WlFile.cs` and `WlToLiquidConverter.cs` (parallel `WlFile` definition; `WlToLiquidConverter` currently assigns one chunk via `Vertices[0]` and has no `SerializeMh2oTile` or unit tests).
- **257×257 rasterizer & tests:** `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlLiquidRasterizer.cs` (note `GetTypePrecedence(existing) <= GetTypePrecedence(incoming)` keeps the first block on equal-precedence overlaps), `AdtTensorPackBuilder.cs`, `LiquidBasicTypePackBuilder.cs`, and `wow-viewer/tests/WowViewer.Core.Tests/AdtTensorPackLiquidTests.cs`.
- **Viewer loader & renderer:** `wow-viewer/src/viewer/WoWViewer/Terrain/WlLiquidLoader.cs` and `LiquidRenderer.cs`:
  - `WlLiquidLoader.TransformSettings` defaults to identity (`SwapXYBeforeRotation = false`, `RotationDegrees = 0`, `Translation = 0`) and partitions tiles by `(MapOrigin - center.X, MapOrigin - center.Y)`; use **WL Transform Tuning** in the viewer if raw `WL*` files are in unswapped WoW world coordinates.
  - `WlLiquidLoader.BuildFragmentGeometry` emits `(tl, tr, bl)` / `(tr, br, bl)` winding (opposite of `LiquidRenderer.BuildLiquidMesh`'s `(tl, bl, tr)` / `(tr, bl, br)`), masked because `LiquidRenderer.Render` disables `CullFace`.
  - `LiquidRenderer` currently uses flat normal `(0, 0, 1)`, applies sinusoidal wave Z animation uniformly to all liquid types (`Water (0.15,0.35,0.65,0.55)`, `Ocean (0.10,0.25,0.55,0.60)`, `Magma (0.85,0.30,0.05,0.75)`, `Slime (0.20,0.70,0.15,0.65)`), draws wireframe overlays without wave displacement, and renders both `_meshes` (`MCLQ`/`MH2O`) and `_wlMeshes` in the same pass without back-to-front sorting or deduplication.
