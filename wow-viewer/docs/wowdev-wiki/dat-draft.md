# DAT (`v22`, `v23`, `v26`) — Format Specification, `wowdev.wiki` Deltas & Rendering Guide

**Baseline `wowdev.wiki` Articles:**
- [ADT/v22](https://wowdev.wiki/ADT/v22) · [ADT/v23](https://wowdev.wiki/ADT/v23) · [ADT/v18](https://wowdev.wiki/ADT/v18)
- Related repo docs: [DAT v26 MediaWiki page](dat-v26.wiki) · [DAT v26 research write-up](../architecture/adt-v26-format.md)

**DAT** files are Blizzard's internal raw terrain project files from which shipped client ADTs are compiled (`v22`, `v23`, and `v26`, where `v26` first appeared publicly in `wow_classic_beta` build `1.60.1.69876`).

**Confidence labels** (per [wowdev-wiki/README.md](README.md)): **Verified** (measured across `v22`/`v23`/`v26` corpora and shared parsers), **Working interpretation** (active rendering behavior supported by placement/seam checks), **Open** (observed fields without final editor semantics).

---

## 1. `wowdev.wiki` Assumptions vs. Modifications

| Aspect | `wowdev.wiki` Baseline Assumption ([ADT/v22](https://wowdev.wiki/ADT/v22) / [ADT/v23](https://wowdev.wiki/ADT/v23)) | Empirically Verified / Codebase Modification |
|---|---|---|
| **Format role** | Describes `v22`/`v23` as *"temporary versions on the way to Cataclysm — do not bother implementing"*. | These are Blizzard's raw editor-side **DAT terrain project files** (`v22`, `v23`, `v26`). Both [ADT/v22](https://wowdev.wiki/ADT/v22) and `wow_classic_beta` (`1.60.1.69876`) confirm the active `v22 → v23 → v26` lineage. |
| **`AVTX` height units** | Units unmentioned. | Stored in **inches** (`1` yard = `36` inches). Dividing by `36.0` converts directly to ADT yard elevations (`-18559.47 in ÷ 36 = -515.54 yd`). |
| **`ANRM` component order** | States `int8[3]` (`127 = 1.0`, `-127 = -1.0`) without component order. | Component order is **`(column, vertical, row)`**, matching `ACDO` positions (mean dot `0.985` against height-derived normals; next-best permutation `0.658`). |
| **`AMAP` encoding & semantics** | Claims `AMAP` is *"uncompressed 8-bit or 4-bit RLE"* (assuming `MCAL` sequential alpha). | **Refuted on both counts:** in **`v23`/`v26`**, `4096`-byte `AMAP` stores **per-layer blend weights summing to `~255`** across all layers (including Layer `0`), not sequential alpha; in **`v22`**, variable `128..3474`-byte `AMAP` fails `MCAL` RLE decoding (`137/1385` = chance level; encoding remains `Open`). |
| **`ACNK` chunk count** | Assumes 256 chunks (`v23` notes headerless non-root). | **`v22` omits empty `ACNK`s** (`243–255` observed per file). Readers must key chunks by `ACNK.index_x` / `index_y`, never ordinal array position. |
| **`ACDO` layout & frame** | Lists `int modelid; float position[3]; float rotation[3]; float scale[3]; float; uint uniqueId; DWORD[]`. | **Corrected layout (`0x38` or `0x3C`B):** `+0x1C` is a **scalar `float scale`** (not `float[3]`); `+0x2C` is a **signed `int32 uniqueId`** (v26 mixes positive `63,418,942..63,423,379` and negative `-1,233..-2` IDs); `+0x30` is `extra_count` (`0` for M2, `1` for WMO). Positions are **inches** relative to **chunk center (`±600` in)** and **mean of the chunk's `145` `AVTX` heights**. |
| **`ATEX` / `ADOO` strings** | Unspecified NUL termination. | **`Latin1` (`ISO-8859-1`) without NUL terminator** (length equals chunk `size`; readers should strip an optional trailing NUL if present). |
| **Revision-specific chunks** | `v23` adds `AFBO` and `ACVT`. | **`v26`** places `MVER` before `AHDR` and adds **`ALOC`** (explicit tile coordinates), **`AOCH`** (`2048`B zeros), and **`ADST`** (`12`B model/uniqueId pairs); **`AFBO`** (`72`B) is observed in `v23` only. |

---

## 2. Format Revision Summary (`v22`, `v23`, `v26`) (`Verified`)

| Feature | `v22` | `v23` | `v26` |
|---|---|---|---|
| **Leading chunks** | `MVER (22)`, `AHDR` | `MVER (23)`, `AHDR` | `MVER (26)`, `AHDR`, `ALOC`, `AOCH` |
| **Tile location** | Filename (`_XX_YY`) | Filename (`_XX_YY`) | **`ALOC` chunk** (`+0x04` `tileX`, `+0x08` `tileY`) |
| **`AVTX` / `ANRM`** | `129×129` outer + `128×128` inner | `129×129` outer + `128×128` inner | `129×129` outer + `128×128` inner |
| **`ACVT`** | Absent | Present (`132,100`B BGRA) | Present (`132,100`B BGRA) |
| **`AFBO`** | Absent | Present (`72`B) | Absent |
| **`ADOO` / `ADST`** | `ADOO` present / `ADST` absent | Sampled without `ADOO`/`ADST` | `ADOO` + optional `ADST` (`12`B) |
| **`ACNK` count** | Variable (`243–255`, omits empty) | `256` | `256` |
| **`AMAP`** | `128–3474`B (encoded, `Open`) | `4096`B (8-bit blend weights) | `4096`B (8-bit blend weights) |

---

## 3. How to Render DAT (`v22` / `v23` / `v26`) Terrain & Objects

### 3.1 Tile Coordinates & World Frame

1. **Sniffing:** DAT tiles may carry no file extension (e.g. FileDataIDs `6893600–6894299`). Detect by magic (`AHDR`, or `MVER` immediately followed by `AHDR`).
2. **Tile Indices:** Read `(alocX, alocY)` from `ALOC` (`+0x04`, `+0x08`), or parse the last two integers from the filename stem when `ALOC` is absent (`v22`/`v23`). Map to standard terrain tile axes (`MapOrigin = 17066.66666`, `TileSize = 533.33333`, `ChunkSize = 33.33333`, `VertexSpacing = 4.166667`):
   ```text
   rendererTileX = alocY   // N <-> S row
   rendererTileY = alocX   // E <-> W column

   chunkWorldX = MapOrigin - rendererTileX * TileSize - chunk.index_y * ChunkSize
   chunkWorldY = MapOrigin - rendererTileY * TileSize - chunk.index_x * ChunkSize
   ```
   *(Open question: expose a `TransposeChunks` option if aligning against shipped ADTs where X/Y ordering may differ.)*

### 3.2 `AVTX` → `145`-Vertex Chunk Mesh (`÷ 36` Inches → Yards)

`AVTX` stores `129 × 129` row-major outer heights followed by `128 × 128` row-major inner heights (`33,024` floats = `132,096` bytes; note `132,100` in some early file notes vs `16,641 + 16,384 = 33,025` floats = `132,100` bytes).
1. **Slice each `(chunkX, chunkY)` into `145` interleaved vertices (`17` rows, `r = row / 2`):**
   - Even rows (`row % 2 == 0`, `9` vertices): `Outer[(chunkY * 8 + r) * 129 + chunkX * 8 + col]` (`col = 0..8`).
   - Odd rows (`row % 2 == 1`, `8` vertices): `Inner[(chunkY * 8 + r) * 128 + chunkX * 8 + col]` (`col = 0..7`).
   - In `v22`, synthesize empty chunks for any missing `(chunkX, chunkY)` or skip absent chunks safely.
2. **Scale to yards:** `heightYards = rawHeightInches / 36.0`.
3. **Position & UV:**
   - Outer `(col, r)`: `localX = col * subCell`, `localY = r * subCell`, `uv = (col / 8.0, r / 8.0)`.
   - Inner `(col, r)`: `localX = (col + 0.5) * subCell`, `localY = (r + 0.5) * subCell`, `uv = ((col + 0.5) / 8.0, (r + 0.5) / 8.0)`.
   - World vertex: `(chunkWorldX - localY, chunkWorldY - localX, heightYards)`.
4. **Triangulation (`8 × 8` cells = `256` triangles per chunk):** For each cell `(cy, cx)`, fan 4 triangles from the inner vertex `center` to outer corners `(tl, tr, br, bl)`: `(center, tr, tl)`, `(center, br, tr)`, `(center, bl, br)`, `(center, tl, bl)`.

### 3.3 `ANRM` Normal Unpacking & Axis Remapping

- **When `÷ 36` yard scaling is active and `ANRM` (`99,075`B) is present:** slice the 145 `int8[3]` vectors in file order `(n_col, n_vertical, n_row)` (`127 = 1.0`), and remap to Z-up renderer axes:
  $$\mathbf{n}_{\text{renderer}} = \operatorname{normalize}(-n_{\text{row}},\; -n_{\text{col}},\; n_{\text{vertical}})$$
- **Fallback (`ANRM` missing or custom height divisor):** compute central differences across `OuterHeights` using spacing `VertexSpacing * HeightDivisor`, and set each inner vertex normal to the normalized sum of its 4 surrounding outer vertex normals.

### 3.4 `ACVT` Vertex Color Unpacking & Shader Modulation

- Slice `145` 4-byte records from `ACVT` (`132,100`B; neutral default `127, 127, 127, 255` when absent, as in `v22`), unpack as **BGRA** (`B=[0], G=[1], R=[2], A=[3]`) normalized to `[0, 1]`.
- In the terrain fragment shader, double and clamp RGB (`tint = clamp(vVertexColor.rgb * 2.0, 0.0, 2.0)`) and multiply into the lit diffuse color (`127/255 * 2.0 ≈ 1.0` neutral). Ignore `vVertexColor.a`.

### 3.5 `ATEX` + `ALYR` / `AMAP` Texture Layer Blending

- **Weights → Sequential Alpha (`v23` / `v26`, where every layer carries a `4096`B `AMAP`):**
  Because `AMAP` weights $w_0 \dots w_{n-1}$ sum to `~255` per pixel across all layers (including Layer `0`), standard sequential `mix(prev, layer_i, alpha_i)` terrain shaders require converting each upper layer $i \ge 1$:
  $$a_i[p] = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w_i[p] \cdot 255}{\sum_{k=0}^{i} w_k[p]}\right),\; 0,\; 255\right)$$
  *(or `0` when the running sum is $\le 0$)*.
- **`v22` fallback:** When any layer's `AMAP` is not `4096` bytes (`v22`), leave upper alpha channels at `0` (render Layer `0` only) so undecoded alpha blobs do not make upper layers opaque and hide the base texture.

### 3.6 `ADOO` + `ACDO` Object Placement

For each `ACDO` record inside chunk `(chunkX, chunkY)`:
1. **Chunk Anchor Height:** Compute `ChunkMeanHeight` = arithmetic mean of all `145` raw `AVTX` heights (in inches) in that chunk.
2. **Grid Coordinates (`InchesPerCell = 150.0`, chunk center = `4` cells):**
   ```text
   col    = chunkX * 8 + 4 + acdo.position[0] / 150.0
   row    = chunkY * 8 + 4 + acdo.position[2] / 150.0
   worldZ = (ChunkMeanHeight + acdo.position[1]) / 36.0
   ```
   ```text
   rendererPos = (
     MapOrigin - rendererTileX * TileSize - row * VertexSpacing,
     MapOrigin - rendererTileY * TileSize - col * VertexSpacing,
     worldZ
   )
   ```
3. **Orientation, Scale & Model Type:** Map `rotation = (rot[0], rot[2], rot[1])` degrees, use scalar `scale` (`1.0` fallback; `.wmo` ignores scale), deduplicate multi-tile references by `UniqueId`, and compose the model matrix `Rz(π) * S * Rx(-rotY) * Ry(-rotX) * Rz(rotZ) * T`. Ignore `ADST` for rendering (rows carry no positions).

---

## 4. Reference Implementation Notes (`wow-viewer`)

- **Core reader, slicer, alpha & LK exporter:** `wow-viewer/src/core/WowViewer.Core/Maps/AdtAhdr/AdtAhdrTile.cs`, `WowViewer.Core.IO/Maps/AdtAhdrReader.cs`, `AdtAhdrTileSlicer.cs`, `AdtAhdrAlpha.cs`, `AdtAhdrWriter.cs`, and `DatToLkAdtConverter.cs`.
- **Viewer adapter, layer source & mesh/shader pipeline:** `wow-viewer/src/viewer/WoWViewer/Terrain/AhdrTerrainAdapter.cs`, `DatLayerSource.cs`, `TerrainTileMeshBuilder.cs`, `TerrainRenderer.cs`, and `Workbench/Services/CascAhdr/CascAhdrSourceService.cs`.
- **Implementation notes:** `AdtAhdrWriter` omits `MVER`/`ALOC` when null and unconditionally emits `AOCH`; `AdtAhdrReader` skips `AFBO` (tracked separately by `AdtV23SummaryReader`); `AhdrTerrainAdapter` does not load `ASHD` (observed all-zero in `v26`) and leaves chunk `HoleMask = 0`.
