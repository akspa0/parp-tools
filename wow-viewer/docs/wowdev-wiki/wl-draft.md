# WL\* (`WLW`, `WLM`, `WLL`, `WLQ`) — Format Reference

**Status:** current reference, reconciled 2026-12-05. Baseline articles: [WLW](https://wowdev.wiki/WLW) · [WLM](https://wowdev.wiki/WLM) · [WLQ](https://wowdev.wiki/WLQ) · [ADT/v18](https://wowdev.wiki/ADT/v18) · [DB/LiquidType](https://wowdev.wiki/DB/LiquidType).

**Sources:** local corpus (`70` WL\* files, `3,949` blocks, `466` companion ADTs), [Spec 304 Phase 0 receipt](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md), [PM4 anomaly sweep](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/pm4-anomaly-sweep.md), and operator-supplied PM4 research (2026-12-04/05).

**Confidence:** **Verified** = corpus-wide measurement with control; **Working** = supported interpretation; **Open** = observed, unexplained.

---

## 1. Scope

`WL*` files (`.wlw`, `.wlm`, `.wll`, `.wlq`) are **editor-side liquid heightmap project files** stored alongside map source data (`World\Maps\<MapName>\`). They are not read by shipped clients, which use baked `MCLQ` (Alpha) or `MH2O` (WotLK+) inside ADT tiles. `WL*` preserves liquid patches that were later omitted or deleted from compiled tiles, making it the authoritative source for restoring missing water.

---

## 2. Binary format (little-endian)

### 2.1 Magic and container detection

| Magic | LE `uint32` | Family | Rule |
|---|---|---|---|
| `"*QIL"` / `"LIQ*"` | `0x4C49512A` / `0x2A51494C` | `WLW` / `WLM` / `WLL` | extension `.wlm` → `WLM`, `.wll` → `WLL`, else `WLW` |
| `"2QIL"` | `0x4C495132` | `WLQ` | always `WLQ` |

`WLW`, `WLM`, and `WLL` share the magic, so a parser must preserve the file extension: without it a `.wlm` is misread as `WLW` and the magma override is lost.

### 2.2 `WLW` / `WLM` / `WLL` header (16 bytes)

```c
struct WlwHeader {
  char     magic[4];        // "*QIL" or "LIQ*"
  uint16_t version;         // 0, 1, or 2 in this corpus
  uint16_t unk06;           // Open (often 1)
  uint16_t rawLiquidType;   // preserved verbatim
  uint16_t padding;
  uint32_t blockCount;      // count of 360-byte blocks
};
```

### 2.3 `WLQ` header (38 bytes)

```c
struct WlqHeader {
  char     magic[4];        // "2QIL"
  uint16_t version;
  uint16_t unk06;
  uint8_t  unk08[4];        // observed 0
  uint32_t rawLiquidType;   // WMO-style enum 0..3
  uint16_t unk10[9];        // Open
  uint32_t blockCount;
};
```

### 2.4 Block record (360 bytes, all families)

```c
struct WlVertex { float x, y, z; };  // z = elevation

struct WlBlock {
  WlVertex vertices[16];    // 0x000 (192 B): 4x4 grid, REVERSE order (15..0)
  float    coordX;          // 0x0C0: internal grid X
  float    coordY;          // 0x0C4: internal grid Y
  uint16_t data[80];        // 0x0C8 (160 B): weld graph + padding (see §3)
};
```

**Vertex ordering:** `vertices[0]` is the lower-right corner `(row 3, col 3)`; `vertices[15]` is upper-left `(row 0, col 0)`. Restore row-major order with `fileIndex(row,col) = 15 - (row*4 + col)`. Do not assign a block to a single tile from `vertices[0]` alone — straddling blocks must be tested against every overlapped tile.

**Trailing bytes:** `version 0` files end with a 4-byte `block2Count = 0`; `version 1/2` files add a 5th byte (`1` in 65 of 67 files). `block2` payloads are not present in this corpus but the field must be preserved for round-trip fidelity.

### 2.5 Liquid type mapping

| Raw `WLW` | Raw `WLQ` | Container | Resolved family | `MCLQ` byte | `MH2O` `LiquidTypeId` |
|---|---|---|---|---|---|
| `0` | — | `WLW` | StillWater | `River (4)` | `14` (HeightDepth) |
| `1` | `1` | `WLW`/`WLQ` | Ocean | `Ocean (1)` | `17` (HeightDepth) |
| `4` | `0` | `WLW`/`WLQ` | River | `River (4)` | `13` (HeightDepth) |
| `6` | `2` | `WLW`/`WLQ` | Magma | `Magma (6)` | `19` (HeightUv) |
| `3` | `3` | `WLW`/`WLQ` | Slime | `Slime (3)` | `20` (HeightDepth) |
| `8` | — | `WLW` | FastWater | `River (4)` | `13` (HeightDepth) |
| any | — | `WLM`/`WLL` | Magma | `Magma (6)` | `19` (HeightUv) |

`.wll` v2 files store `LiquidType.dbc` IDs directly (`9` = FastWater New, `15` = GreenLava New). Preserve `RawLiquidType` for inspection; resolve the effective family separately.

---

## 3. Weld graph — `Data[0..63]` (Spec 304, Verified)

`Data[0..63]` is **16 × { int32 neighborBlockIndex, uint32 subIndex }** — the WoWEdit weld/adjacency graph.

| Field | Encoding | Corpus result |
|---|---|---|
| neighborBlockIndex | two u16 words, sign-extended to int32 | `-1` or valid `[0, BlockCount)`; **0 out-of-range** across 29,598 non-`-1` links |
| subIndex | `Data[4k+2]` | strictly `0..3` in 100% of entries |
| `Data[64..79]` | 16 zero u16 words | `0` in 3,949 / 3,949 blocks |

**Geometric meaning:**

- **100%** of links connect blocks that share a boundary vertex (shuffled-neighbour control: **5.77%**).
- Slots `12..15` are **axial edge links** (`S/E/N/W`) at 99.89–100% geometric agreement.
- Slots `0..11` are **corner links** connecting a corner vertex to the two axial neighbours and the diagonal neighbour around that corner (block-centre offsets include `(-25,-25)`, `(-25,25)`, `(25,25)`, `(25,-25)`).

This graph is what an interactive Weld/Unweld editor must update: welding snaps coincident edge vertices and writes reciprocal entries in both neighbour blocks; unwelding clears both to `(-1, 0)`.

---

## 4. Coordinate alignment and height corroboration

### 4.1 World transform

```text
TileSize  = 533.33333f
MapOrigin = 17066.66666f

tileX = floor((MapOrigin - v.Y) / TileSize)
tileY = floor((MapOrigin - v.X) / TileSize)

rendererPos = (MapOrigin - v.Y, MapOrigin - v.X, v.Z)
```

The default `WlLiquidLoader` mapping must be `(MO - v.Y, MO - v.X, v.Z)`. The earlier "buried water" symptom (5/60 files overlapping real ADTs) came from `SwapXYBeforeRotation = false` transposing tiles, not from a Z scale or offset. With the correct mapping, **51/60** non-empty files overlap their true ADT basins.

### 4.2 Height corroboration chain

```mermaid
flowchart LR
    WL["WL* vertex Z"] -->|"matches < 0.01 yd"| MH2O["ADT MH2O water Z"]
    PM4["PM4 MPRR liquid leaf<br/>height in quarter yards"] -->|"= 4 x MH2O Z<br/>534,752 / 534,786 cells"| MH2O
    MH2O -->|"baked into"| ADT["Compiled ADT tile"]
```

- Raw `WL*` vertex Z matches companion `MH2O` vertex Z bit-for-bit (`< 0.01` yd) on open-water blocks: `5,956/5,956` on `Test - DB Stream 01.wlw`, `1,673/1,673` on `Test - Thermal Pond .wlw`, `1,178/1,178` on `Test - Venture Co - 01.wlw`.
- PM4 `MPRR` liquid leaves store height in **quarter yards**; external research measured `4 × MH2O` agreement on `534,752 / 534,786` cells across 14 tiles. MPRR leaves are variable-size power-of-two squares (1×1..32×32) in an adaptive quadtree, not a uniform grid — see [`pm4-pd4-draft.md` §3.6](pm4-pd4-draft.md).
- Therefore `WL* Z ≈ MH2O Z ≈ PM4 liquid height / 4` — three independent sources agree on water elevation. This is the basis for regenerating missing development-map water from donor `WL*` files.

### 4.3 Cross-data gaps

- `92,000` PM4 liquid leaves across `109` tiles; `79` tiles have companion `MH2O`, `30` have none — water removed since the PM4 bake.
- Those 30 tiles are candidates for `WL*` donor overlay: copy water geometry from a donor map's `WL*` file without placing the file in the main map folder (operator idea, not yet implemented).

---

## 5. Rendering guide

### 5.1 Surface reconstruction

A block is a continuous 4×4 vertex surface covering 3×3 quads (18 triangles), not 16 sparse samples. Plotting only origins produces a checkerboard artifact. For each quad `(row, col) ∈ [0..2]²`:

```text
tl = 15 - (row*4 + col)
tr = 15 - (row*4 + col + 1)
bl = 15 - ((row+1)*4 + col)
br = 15 - ((row+1)*4 + col + 1)
```

Emit upward-facing `+Z` winding: `(tl, bl, tr)` and `(tr, bl, br)`.

### 5.2 Tile assignment and clipping

Test the full 16-vertex XY AABB against every overlapped tile; `WlLiquidRasterizer.BelongsToTile` must not check only `Vertices[0]`. Clip against terrain: keep only surface vertices above `MCVT` height (`KeepOnlyAboveTerrain`) so project-plane skirts do not bleed through hillsides.

### 5.3 Body grouping and culling

Group blocks into coherent bodies via BFS: two blocks belong together when XY bounds touch within `0.5` yd, overlap on the perpendicular axis, and shared edge heights match within `0.5` yd. Partition each body into 64×64 tile fragments with `uint32` index buffers, padded AABBs (`±2.0` yd), and camera-window + frustum + distance culling (`maxRenderDistance = max(256, FogEnd + 96)`).

### 5.4 Render pass and state

1. Draw in **Pass 2 (Liquid)** after opaque terrain/WMO/M2, before transparent models.
2. Depth test `GL_LEQUAL` enabled; depth writes disabled; alpha blending `SRC_ALPHA, ONE_MINUS_SRC_ALPHA`; backface culling disabled for underwater viewing.
3. Restore `glDepthMask(true)`, `glDisable(GL_BLEND)`, `glEnable(GL_CULL_FACE)`, `GL_FILL` at pass end.
4. Arbitrate overlaps strictly **`MH2O > MCLQ > WL*`** — never blend `WL*` unconditionally over baked water.
5. Compute per-vertex normals from adjacent patch vertices; apply ripple displacement only to water/ocean/slime, not magma crusts.
6. Sort overlapping transparent fragments back-to-front; attenuate alpha near shorelines by `(sceneDepth - waterDepth)`.

---

## 6. Rasterization and conversion

### 6.1 257×257 masks

Rasterize all 9 quads (18 triangles) per block at pixel centres using barycentric coordinates (`scale = 256 / TileSize`). Resolve type overlaps deterministically (`Magma < Slime < Ocean < Water`). Clip against finite terrain heights. Composite with priority `MH2O > MCLQ > WL*`.

### 6.2 Conversion to `MCLQ` / `MH2O`

Reverse `vertices[15-i]` to get `heights4x4`, bilinearly upsample to 9×9 (`u = x/8*3`, `v = y/8*3`). Emit 804-byte Alpha `MCLQ` chunks or `MH2O` 8×8 chunks (`HeightUv` for magma, `HeightDepth` with `DepthMap = 128` for water/ocean/slime). For blocks larger than 33.33 yd, sample every overlapped chunk from the full footprint, not just `Vertices[0]`.

---

## 7. Viewer implementation notes

- Core models: canonical `WowViewer.Core/Maps/WlFile.cs` (`WlFileDocument` / `WlBlockRecord` / `WlWeldLink`), `WowViewer.Core.IO/Maps/WlFileReader.cs` and byte-exact `Maps/WlFileWriter.cs`. Spec 304 Phase 1 (2026-12-05) deleted the duplicate `WowViewer.Core.IO/Liquids/WlFile.cs` and migrated `Liquids/WlToLiquidConverter.cs`; the writer round-trips all 70/70 real WL* files byte-exactly.
- Rasterizer: `WowViewer.Core.IO/Maps/WlLiquidRasterizer.cs`, `AdtTensorPackBuilder.cs`, `LiquidBasicTypePackBuilder.cs`.
- Loader: `wow-viewer/src/viewer/WoWViewer/Terrain/WlLiquidLoader.cs` — default transform must be WoW-aligned; the legacy `SwapXYBeforeRotation = false` path is retained only as a diagnostic toggle.
- Renderer: `LiquidRenderer.cs` computes area-weighted upward (`+Z`) per-vertex normals via `WlDisplayProcessor.ComputeVertexNormals`, suppresses wave/caustic animation for `Magma`, arbitrates `MH2O`/`MCLQ > WL*` overlaps per tile via `WlDisplayProcessor.ShouldSkipWlFragmentForBakedCoverage` (`ArbitrateWlAgainstBakedLiquids = true` by default), and sorts transparent liquid meshes back-to-front per frame (live visual confirmation remains operator-owned).
- Weld/Unweld editing (`WlEditService` + `WlOverlayWorkbench`) shipped in Spec 304 Phase 3 (2026-12-05) after Phase 1 core consolidation; live visual confirmation remains operator-owned.

---

## 8. Open questions

- `unk06`, `unk08`, `unk10`, `coordX`/`coordY` native semantics.
- `block2` payload layout (not present in this corpus; preserve bytes for round-trip).
- MPRL edge-point sampling rule in PM4 (irregular, median 0.92 yd spacing).
- Donor-map `WL*` overlay for the 30 tiles with PM4 liquid but no MH2O (operator idea).
- Operator live visual proof of the weld/unweld editor (Spec 304 T042).
