# Phase 0 Forensic Evidence Ledger — PM4/PD4, WL\*, and LIT Corpora

**Spec:** `304-pm4-wl-lit-forensic-decode-and-rendering`
**Date:** 2026-12-04
**Status:** Baseline corpus measurements recorded from read-only repository probes; Phase 0 falsifiable experiments **executed 2026-12-04** — see [`evidence/phase0-forensic-receipt.md`](evidence/phase0-forensic-receipt.md) and [`evidence/phase0-probe-data.json`](evidence/phase0-probe-data.json). Phase 1 remains gated pending operator review of two partial criteria (W1 overall threshold, M2 containment frame).

## 2026-12-04 operator-supplied external evidence (Titi PM4 research)

The operator supplied `.secrets/from_Titi/PM4.md`, `PM4_ADT_pathing_creation.txt`, and `PM4-odd-cases.md`. These are **operator-provided external research**, not `wowdev.wiki` or "community" claims (`FR-037`). They resolve the framing used by the Phase 0 probes: MPRR is a 16-byte quadtree (leaf type at `0x03`, quarter-yard liquid height at `0x04`, `0xFFFF` on non-liquid); leaf MPRL ranges partition all `178,588` contacts; MPRL `0x04` is the touched MSUR polygon index and `0x14` its edge ordinal; MSCN is polygon centroids plus connection-id portal points; MSLK `0x04` is a dense connection id. The odd-cases file catalogues terrain-changed tiles, type `0x19`/`0x29` liquid cells, extra steep cells, MSCN centroid shifts, MSLK flag `0x04`, MSUR classes 20/21, and shared MSHD `b` values.

---

## 1. Local Corpus Baseline Audited

| Domain | Corpus Location (repo-relative) | Counts & Scope |
|---|---|---|
| **PM4** | `wow-viewer/test_data/development/World/Maps/development/` & `wow-viewer/test_data/original_development/World/Maps/development/` | `616` `.pm4` files (`502` structured, `114` zero-byte, `309` with geometry; part of `2,464` total `.pm4` across `wow-viewer/test_data/`) |
| **PD4** | `wow-viewer/test_data/pd4/` | `2` `.pd4` v48 files (`6or_garrison_workshop_v3_snow.pd4`, `_lod1.pd4`) |
| **WL\*** | `wow-viewer/test_data/original_development/World/Maps/development/` | `70` unique files (`64` `.wlw`, `4` `.wlm`, `2` `.wll`; `3,949` blocks; `10` empty with `BlockCount == 0`; `0` `.wlq` files; mirrored identically in `development/`, `WoWMuseum/335-dev/`, `WoWMuseum/orig-pm4/`) |
| **Companion ADTs** | `wow-viewer/test_data/original_development/World/Maps/development/` | `466` root `.adt` tiles (`0` non-empty `MCLQ`, `MH2O` active) |
| **LIT** | `wow-viewer/test_data/WoWMuseum/335-dev/World/Maps/development/` | `2` `.lit` files (`areatest.lit` `5,324` B v2; `lights.lit` `1,247,624` B v84 with `57` lights) |
| **Client RE Refs** | `wow-viewer/test_data/native-research/1.0.0-decomp/`, `gillijimproject_refactor/src/MdxViewer/documentation/detailed_analysis/` | `liq_mapwater_render.c`, `liq_liquid_type_table.c`, `liq_liquid_type2.c`, `WoWClient-0.5.3-Lua-Lighting-Analysis.md` |

---

## 2. Proven vs. Open — PM4 / PD4 Corpus (`616` `development` PM4s + `2` PD4s)

### 2.1 `MPRR` 16-Byte Block Re-Framing (Resolves "38% OOB MPRL Misses" & "768 Grid")

Previous probes (`Pm4PathNodeProbe`, `Pm4OpenQuestionFollowupProbe`) split `MPRR` on `Value1 == 0xFFFF` (`IsSentinel`), slicing through the middle of 16-byte blocks (`0xFFFF` sits at word pair `[1]`, `index % 4 == 1`) and fusing `[min, max]` of block `b`, `k` child-pointer blocks, and `[mprl_first, flags]` of block `b + k + 1` into illusory `4k + 3` runs.

**Measured directly across all `502` structured PM4 files:**

- Every `MPRR` chunk is an exact multiple of `16` bytes (`0 / 502` remainders) — `4` `uint16` pairs per block (`N_blk = len(MPRR) / 16`).
- **Leaf / terminal node blocks (`3,171,410` blocks):** `e2 == 0xFFFF && e3 == 0`.
  - Pair `[0] = (e0, e1)`: `e0 = mprl_first_index` (or `0`), `e1 = (high_byte_flags << 8) | mprl_count`. Verified on `development_00_00.pm4`: `max(e0 + (e1 & 0xFF)) == 2,493 == MPRL.Count` sequentially partitioning all `2,493` entries.
  - Pair `[1] = (0xFFFF, 0x0000)`.
  - Pairs `[2..3] = (minX, minY), (maxX, maxY)` in a **`512 × 512` tile grid** (`0..511`, NOT `768 × 768`; `0x0300 == 768` was a flag word in `e1`, not a coordinate bound). Ordered `min <= max` in **`3,171,410 / 3,171,410` (`100.00%`)**.
- **Internal quadtree child-list blocks (`1,039,787` blocks):** `(e1, e3, e5, e7) == (0, 0, 0, 0)` and `(e0, e2, e4, e6) < N_blk` — **four 16-byte block indices into `MPRR` itself**. This accounts for `4,096,099 / 4,097,098` previously misclassified "out-of-range `MPRL`" indices.
- **Two remaining sub-anomalies (`Exp M1`, `Exp M2`):**
  1. `76,463` blocks (`1.78%`) have `e2 != 0xFFFF`, valid `min <= max`, `e3 == 0`, and `(e1 >> 8) ∈ {0x09, 0x19, 0x29}` (bit `0x08` set; e.g., `development_01_00.pm4` with `MPRL.Count == 0` has `(0, 0x0900) | (275, 0) | (minX, minY) | (maxX, maxY)`; top `e2` values corpus-wide are `0` (`58,926`), `60` (`5,432`), `9` (`2,740`), `239` (`1,571`), `130` (`1,437`), `65533/-3` (`1,056`), `65523/-13` (`919`)).
  2. In `development_00_00.pm4`, `MPRL[e0 .. e0 + cnt)` falls inside the leaf's own `512 × 512` box for `816 / 2,493` (`32.7%`) vs. **`1,778 / 2,493` (`71.3%`)** inside its **parent** block's box, suggesting `(e0, e1)` may be an 8-byte shifted parent footer or leaf boxes use a padded/dilated radius.

### 2.2 `MSLK` Partitioning, `_0x00` Bitfield, and "34.4% Unlinked" Resolution

- `MSUR._0x18 .. + MSUR._0x02` partitions **`100%`** of all `1,273,335` `MSLK` records (`517,783 / 517,783` chain fits, `0` overruns).
- Target addressing: `targetTileX = _0x0c & 0xFF`, `targetTileY = (_0x0c >> 8) & 0xFF`, `target = MSUR[msur_index]` (`0xFFFF` high 16 bits = `100%`; `_0x02 = 0` = `100%`; `_0x12 = 0x8000` = `100%`). Same-tile misses = `0`; `1,114` links target absent PM4 tiles; only `723` (`0.057%`) addressed links lack a direct `B -> A` `MSUR` back-link.
- **Why legacy audits reported `"34.4% unlinked"`:** `TryPartitionSurfaceGroupByMslk` requires `GroupObjectId != 0` with `>= 2` **local** surfaces sharing the same `GroupObjectId`, excluding cross-tile links and link types whose reciprocal edges do not share `_0x04`.
- **`MSLK._0x00` (`TypeFlags`) bitfield (`1,273,335` records):**
  - Bit `0` (`0x01`; in `0x01` `670,499` & `0x11` `3,954`): **`100.0%` no wall geometry** (`MSPI_first == -1`), `med_dZ = 0.10 / 0.25` yd; shares `_0x04` across reciprocal pairs in `98.92%` (`0x01`) and `100.00%` (`0x11`) -> produces the `~437k` exact pairs.
  - Bit `1` (`0x02`, `451,195`) vs. Bit `2` (`0x04`, `54,724`): mutually exclusive (`0` records with `0x06`), `med_wallH = 1.72–2.00` yd, `med_dZ = 0.41–0.73` yd; `0x02` shares `_0x04` on `46.85%` of reciprocal edges vs. `1.50%` for `0x04` -> produces most `_0x04` singletons.
  - Bit `3` (`0x08`; in `0x0A` `64,048`, `0x0C` `23,411`, `0x1A` `836`, `0x1C` `188`): **height-step / drop / ledge links** (`med_dZ` doubles to `1.04–1.41` yd; `med_wallH` drops to `0.85–1.26` yd to match `med_dZ`; `MSPI_index_count == 4` in `99.8%`; shares `_0x04` `0.00%–1.50%`).
  - Bit `4` (`0x10`; in `0x11, 0x12, 0x14, 0x1A, 0x1C`): **`100.00%` local WMO-only** (`0.00%` cross-tile links AND `0.0%` `MSUR._0x00 == 3` on source and target).
- `98.97%` of `MPRL._0x04` values appear in `MSLK._0x04` (only `~5–11%` of `MSLK._0x04` appear in `MPRL._0x04` because `MPRL` has `42,092` groups vs. `690k+` `MSLK._0x04` groups).

### 2.3 `MSCN` Emission Order & Unindexed Structure

- No chunk indexes `MSCN` (`MSUR._0x18 -> MSCN` falsified with `6,240` overruns).
- Across `1,342,101` consecutive `MSCN` steps: `30.05%` (`403,298`) jump `> 10` yd, `13.63%` (`182,990`) jump `> 25` yd, `6.57%` (`88,188`) jump `> 50` yd.
- In `development_00_00.pm4`, `MSCN[0..7]` and `MSCN[8..15]` are identical 8-point patterns translated by `(-114.52, -5.49, +12.39)` matching `MSUR[0..3]` and `MSUR[8..11]` within `0.46` yd, and `MSCN[0..2]` repeats verbatim as `MSCN[3..5]` for co-located `MSUR[0]` and `MSUR[3]`. Thus `MSCN` is emitted in `MSUR` / placed-object traversal order and duplicated per stacked surface/instance.

### 2.4 `MSUR._0x1C`, `MSUR._0x00`, `MPRL._0x14/_0x16`, and `MSHD`

- **`MSUR._0x1C`**: Matches `MODF/MDDF.Position.Z` bit-exact for `904 / 966` (`93.58%`) joined objects and `231,383 / 332,032` (`69.7%`) map-wide nonzero entries; `0.0f` (`186,060`) is the merged M2 bucket. `62` joined misses and `100,649` map-wide nonzero misses remain unexplained (`Exp S1`).
- **`MSUR._0x00`**: Exactly **7 distinct values** across all `518,092` surfaces: `3` (`184,356`), `16` (`87,243`), `17` (`13,493`), `18` (`161,359`), `19` (`71,293`), `20` (`105`), `21` (`243`). `0x14` (`20`) and `0x15` (`21`) plus `0x10..0x13` overlap remain unexplained (`Exp S2`).
- **`MPRL._0x14` & `_0x16`**: Corpus probe verified `MPRL._0x02 = -1`, `_0x06 = 0x8000` (`100%`); `_0x16` takes only `2` values (`0` in `129,701` entries, `0x3FFF` in `48,887` entries); `_0x14 == -1` (`48,887`) pairs 1:1 with `_0x16 == 0x3FFF`, while remaining `_0x14` spans `0..15` (`40,478; 38,047; 31,265; 16,375; ...`). *(Supersedes stale counts `101,851/39,367` and `1,603/507` still printed in legacy doc notes.)*
- **`MSHD._0x00.._0x08`**: `_0x0C.._0x1C = 0` (`502/502`); `_0x00` and `_0x08` are clamped at `534` and overshoot `MSVT`/`MSCN` extents by median `+42..+96` (`r = 0.78/0.85`); `_0x04 == 1` on `140/193` empty tiles and `0/309` geometry tiles, with `62` values shared across geometry tiles (`Exp H1`).

### 2.5 Seven Verified Viewer Decoding & Rendering Bugs

1. `LoadLoosePm4File` (`Pm4OverlayScene.cs:415-464`) does not invoke `Pd4ResearchReader.Read` on `.pd4` files (20B vs 24B `MSLK`, missing `(y,x,z)` `MSVT` swap, wrong world `MapOrigin` subtraction).
2. `Pm4CompoundObjectService.StitchCrossTileCompoundObjects` (`Pm4CompoundObjectService.cs:219-265`) does not populate `MslkCrossTileTargets` / `OwnedSurfaceIndices` (disabling Spec 303 Step 1 stitching) and indexes `tileMscn` by `h.DominantMscnRefIndex` (`MSUR._0x18`).
3. `Pm4OverlayGeometry.cs` (`509, 637, 813, 850, 888, 941, 1260, 1402`) matches `link.RefIndex` locally without checking target tile `(LinkId & 0xFF, (LinkId >> 8) & 0xFF)`, and `CollectLinkedPositionRefs` (`888-913`) indexes `Mprl[link.RefIndex]` instead of joining `MSLK._0x04 == MPRL._0x04`.
4. Legacy `MscnRefIndex` (`MSUR._0x18`) indexing into `MSCN` (`Pm4PlacementMath.BuildConnectorKeys`, `SplitSurfaceGroupByMscnRef`) and legacy `MPRL.Unk04` heading-angle math (`Pm4OverlayMprlHelpers.cs`, `Pm4PlacementMath.cs`) remain active.
5. `BuildMslkWallTriangles` merges walls into parent `Pm4OverlayObject.Triangles`/`Lines`, causing wall/floor color inheritance and preventing independent `Pm4ShowPathWalls` toggling.
6. `Pm4OverlayMeshRenderer.cs:244` passes localized `obj.Center` (near `0,0,0`) to `BatchPin` without `PlacementAnchor`, and `Pm4OverlayScene.cs:1227,1881` / `Reports.cs:1146,1156` evaluate `ElevationRamp` / `ColorMode.Height` on localized Z rather than world Z.
7. `ComputeTileFingerprint` (`Pm4OverlayMeshRenderer.cs:572-612`) omits type filters (`Type40/80/Other`), `_pm4HiddenSurfaceClasses`, per-object/per-CK24 transforms, full `_pm4OverlayTransform`, `_highlightedPm4ObjectKeys` element identity, `_pm4MinObjectZ`/`_pm4MaxObjectZ`, and `_pm4MergedObjectGroupKeys` (and `Pm4ColorCodingEngine.cs:84` XML doc cites `MSUR.0x08` instead of `MSUR.+0x00`).

---

## 3. Proven vs. Open — WL\* Corpus (`70` `development` WL\* Files vs. `466` Companion ADTs)

### 3.1 Root Cause of "WL\* Surfaces Always Lower Than Chunk Data"

Comparing raw `WlBlock.Vertices[0..15]` directly against companion `development_*.adt` `MCVT` terrain and `MH2O` liquid layers proves:

- **Raw `WL*` vertex Z matches `MH2O` vertex Z bit-for-bit (`< 0.01` yd)** (`Test - DB Stream 01.wlw`: `5,956 / 5,956`; `Test - Thermal Pond .wlw`: `1,673 / 1,673`; `Test - Venture Co - 01.wlw`: `1,178 / 1,178`; `Test - HFjord - Terrace 02.wlw`: `2,968 / 3,280`; `Test - Tauren Town 02.wlw`: `2,947 / 2,981`; Spec 209 `0.5.3` `Azeroth`: `ΔH Mean = 0.00`, `Max <= 0.12`). **There is zero Z scale or vertical offset.**
- **Cause 1 — X/Y Transposition in `WlLiquidLoader`:** `StandardTerrainAdapter` places ADT tile `(tx, ty)` at `worldX = MapOrigin - tx * 533.33333`, `worldY = MapOrigin - ty * 533.33333` (swapped relative to WoW `MCNK.posX/posY`). `WlLiquidLoader.cs` defaults `SwapXYBeforeRotation = false` and partitions tiles by `(MapOrigin - center.X, MapOrigin - center.Y)`, placing off-diagonal `WL*` surfaces onto **transposed tile `(ty, tx)`**:

| Coordinate Mapping | Non-Empty WL\* Files Overlapping Real ADTs (`of 60`) | Example `Test - Iceberg Pond 01.wlw` (`WL_Z = 0.09`) |
|---|---|---|
| True WoW (`tx = floor((MO - v.Y)/533.33)`, `ty = floor((MO - v.X)/533.33)`) | **51 / 60** | Sits cleanly inside basin `(39, 31)` where `MCVT ∈ [-100.12, +36.63]` |
| `WlLiquidLoader` default `(MO - v.X, MO - v.Y)` | **5 / 60** (diagonal/symmetric only) | Buried under rising terrain at transposed `(31, 39)` where `MCVT ∈ [+4.69, +185.70]` |

- **Cause 2 — Unclipped Pre-Bake Project Skirts:** `WL*` project planes routinely extend far under surrounding banks/hills (e.g., `Test - Terrace Pond 01.wlw` sea-level `Z = 0.033` plane spans `(16,50)..(17,51)` under `+309` yd mountains, with only `299 / 2,848` vertices above `MCVT`). `WlLiquidLoader` renders all blocks unclipped without terrain comparison, and `WlLiquidRasterizer.BelongsToTile` (`:141-150`) only checks `Vertices[0]` instead of the full 16-vertex AABB.

### 3.2 Exact `WL*` Binary Header, Trailing Bytes, Geometry & `Data[80]` Weld Table

Measured across all `70` files (`3,949` blocks):

- **Trailing bytes (`70 / 70` files non-empty):**
  - `Version == 0` (`3` files): `4` trailing bytes = `00 00 00 00` (`uint32 block2Count = 0`).
  - `Version == 1 | 2` (`67` files): `5` trailing bytes = `uint32 block2Count (0)` + `uint8 unk` (`1` in `65` files, `0` in `2` files: `Designer Island - Clayton Dubin Test.wlw`, `Test - csteele.wlw`).
- **`RawLiquidType`:** `Version == 2` `.wll` stores `LiquidType.dbc` IDs directly (`9` = FastWater New, `15` = GreenLava New) matching `MH2O.liquidType`.
- **In-block vertex grid:** In `3,748 / 3,949` blocks, `v[1] - v[0] = (0, +8.3333)` (`+Y` = `2` `MCLQ` cells at `150/36 = 4.1667` yd) and `v[4] - v[0] = (+8.3333, 0)` (`+X`), making each standard `25 × 25` yd block `3 × 3` WL quads = `6 × 6` `MCLQ`/`MH2O` cells.
- **`CoordX` / `CoordY`:** Per-component integer block-grid indices `(col, row)` along `(+Y, +X)` stepping `25.0` yd (`3,660 / 3,927` multi-block records within `1.0` yd).
- **`Data[80]` (`ushort[80]`, `160` bytes):**
  - `Data[64..79]` (final `32` bytes) is `0x0000` in **`3,949 / 3,949` blocks (`100%`)**.
  - `Data[0..63]` (`128` bytes) encodes **`16 × 8-byte` records `{ int32 neighborBlockIndex, uint32 subIndex }`**:
    - `neighborBlockIndex`: `-1` (`33,586` entries) or valid `0`-based block index in `[0, BlockCount)` with **`0` out-of-range values across `29,598` non-`-1` entries**; isolated blocks have all `16` entries `(-1, 0)`.
    - `subIndex`: strictly in `{0, 1, 2, 3}` in `100%` of entries (`Data[4k+3] == 0x0000`).

---

## 4. Proven vs. Open — LIT Corpus (`areatest.lit` + `lights.lit`)

### 4.1 Real Binary Corrections vs. Reader/Wiki Assumptions

| Finding | Measured Evidence in `areatest.lit` / `lights.lit` | Reader / Wiki Bug Exposed |
|---|---|---|
| `areatest.lit` Default Header (`0x08..0x43`) | `60` bytes (no `Dropoff`), `chunk = (-1, -1, 0)`, name `"Global Light"` | `LitLightHeaderProfile.IsDefault` (`LitProfileModels.cs:73`) requires `ChunkRadius == -1` and fails (`ChunkRadius == 0`). |
| `areatest.lit` Bytes `0x44..0x83` | **Second local light header**: `chunk = (0,0,0)`, `rawPos = (588000, 0, 1116000)` -> `(16333.3, 31000.0, 0.0)`, `rad = 7920 (220.0w)`, `dropoff = 12000 (333.3w)`, name `"a\0o\0..."` | `LitProfileReader.ReadVersion02PreAlphaHeader` & archived Spec `157-lit-documentation-update/research.md:96` falsely treat `0x44..0x83` as an all-zero 60-byte legacy prefix + reserved `uint32`. |
| `areatest.lit` DataSet `1` (`0xAA8`) | All `9` color tracks populated with `length = 1` at `t = 1440` (RGB test palette), `FB0[0] = 12000.0`, `FB1[0] = 0.5` | Legacy spec/test assumed `LegacyPartialAlternate` is trackless. |
| `lights.lit` `Dropoff` vs `Radius` | **`56 / 56`** local zones have `Dropoff > Radius` (`35.5..2516.2w` vs `76.2..2647.5w`, ratio `1.05..5.64`) | `LitProfileModels.cs:89`, `LitListEntrySummary.cs:86`, `LitLoader.cs:636-641` treat `Dropoff` as additive (`Radius + Dropoff`) instead of `FalloffEnd` outer radius. |
| `lights.lit` `FloatBands[0..5]` Keying | `FB0..1` share **Track 7's** keyframe count/timestamps; `FB2..5` share **Track 9's** keyframe count/timestamps (`WoWClient-0.5.3-Lua-Lighting-Analysis.md:344-354`); unused slots hold **stale non-zero floats** (`Light [0]`: `T7.len=6` vs `8` floats; `Light [8]`: `T7.len=5` vs `8` floats; `Light [1]`: `T9.len=2` vs `3` floats). | `LitLoader.EvaluateFloatCurve` strips trailing `< 0.0001f` and assumes uniform `2880 / (N - 1)` timing — reading stale garbage and collapsing valid `0.0` `FB1` curves to `0.25f`. |
| Negative `FB1` (`FogStartScalar`) | Present in **`26 / 57` Clear** (`-0.1..-0.9`) and **`48 / 52` ClearWater** (`-0.5..-2.0`) | `TerrainLightingMath.ComputeFogRange` (`:311-314`) clamps `fogStartScalar` to `[0, 1]`, destroying dense near-camera & underwater haze. |
| Multi-Group Population (`57` lights) | Group `0` (`Clear`): `57/57`; Group `1` (`Storm`): `14/57`; Group `2` (`ClearWater`): `52/57`; Group `3` (`StormWater`): `0/57`; `HighlightSky = 1` in `15/57` Clear entries | Viewer only evaluates Group `0` (`Clear`), disables all `56` local zones (`includeUnprovenLocalZones: false`), and consumes only `5 / 18` color tracks (`0, 1, 2, 6, 7`). |

### 4.2 Viewer LIT Rendering Gaps

- `WorldScene.cs:3025` leaves `includeUnprovenLocalZones: false`; `LitLoader` zone blending (`436-460`) uses order-dependent sequential `Lerp` capped at `totalWeight = 1.0` instead of order-independent normalized blend weights.
- `SkyDomeRenderer` & `WorldScene` discard Sky Tracks `3, 4, 5`, `Sun` (`9`), `SunHalo` (`10`), `Cloud` (`12`), and `FloatBands[2..5]`.
- `LiquidRenderer` (`WoWViewer`, `Core.Renderer`, `WmoLiquidRenderer`) ignores `WaterLight` (`16`) and `WaterDark` (`17`), hardcoding RGBA water constants.
- `TerrainRenderer` ignores `Track 8` and `GroundShadow` (`15`), hardcoding `uShadowStrength = 0.60f`.
- `Native0533368WorldLightDirection` (2-cycle `phiTable = [127°, 110°, 127°, 110°]`) is wired only in CLI diagnostics, never as an option in `TerrainLighting` / `SkyDomeRenderer`.

---

## 5. Wiki-Hallucination & Shortcut Ledger

| Artifact / Wiki Claim | False Premise | Verified Real-Data Ground Truth |
|---|---|---|
| `PM4` `MPRR` `768×768` grid & `0xFFFF` terminator | Splitting `MPRR` on `Value1 == 0xFFFF` yielded `4k+3` runs with `38%` OOB values and `0x0300` as a grid cap | `MPRR` is 16B blocks (`0..511` `512×512` grid); `0xFFFF` is pair `[1]` of a leaf; internal blocks hold 4 `MPRR` block indices (`< N_blk`). |
| `PM4` `MSLK` `"34.4% unlinked"` | Implied 1/3 of `MSLK` entries fail to link | `100%` chain fit from `MSUR._0x18..+_0x02`; only `0.057%` (`723`) lack direct reciprocity; `"34.4%"` was an artifact of same-`_0x04` local-only filter. |
| `PM4` `MSUR._0x18` = `MSCN` index | Used `MSUR._0x18` to index `MSCN` in `Pm4PlacementMath` & `Pm4CompoundObjectService` | `MSUR._0x18` is `MSLK` first index (`0` overruns); indexing `MSCN` causes `6,240` overruns. |
| `PM4` `MPRL._0x04` = packed yaw | Decoded `Unk04 * 2π / 65536` as heading radians | `MPRL._0x04` is `MSLK._0x04` (`GroupObjectId`; `98.97%` overlap). |
| `PM4` `MSUR.0x08` semantic key | Code comments / Spec 302 cited offset `0x08` | Offset `+0x00` is `GroupKey`; `+0x08` is `Normal.Y`. |
| `WL*` `"surfaces are lower than chunk Z"` | Assumed `WL*` Z scale/offset differed from `MH2O`/`MCLQ` | Z matches `MH2O` `< 0.01` yd; `WlLiquidLoader` placed `(tx, ty)` on transposed `(ty, tx)` due to `SwapXYBeforeRotation = false` and lacked skirt clipping. |
| `WL*` `Data[80]` unknown/padding | Treated as opaque 160-byte blob; `block2` trailing bytes ignored | `Data[0..63]` = `16 × { int32 neighborBlk, uint32 subIdx }` (`0` OOB in `29,598` links); `Data[64..79] == 0`; `4/5` trailing bytes in `70/70` files. |
| `LIT` `areatest.lit` prefix & DataSet 1 | Claimed `0x44..0x83` is 60B zeros and DataSet 1 is empty | `0x44..0x83` is a real second local light header (`"a"`, `rad=220w, dropoff=333.3w`); DataSet 1 has all 9 RGB test tracks + `FB0..1`. |
| `LIT` `Dropoff`, `FloatBands`, `FB1` clamp | Additive `Radius+Dropoff`, uniform `FB` spacing, `[0,1]` `FB1` clamp | `Dropoff` is `FalloffEnd` (`56/56 > Radius`); `FB0..1` use Track 7 timestamps & `FB2..5` use Track 9 timestamps; `FB1 < 0` in `26/57` Clear & `48/52` ClearWater. |

---

## 6. Phase 0 Falsifiable Experiments (Must Execute Read-Only Before Writer/Editor Code)

Each experiment writes a machine-readable JSON/Markdown receipt into `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-forensic-receipt.md` with explicit positive controls and negative/shuffled controls:

| Exp ID | Target Question | Positive Signal / Threshold | Negative / Falsifying Control |
|---|---|---|---|
| **Exp M1** | `MPRR` `76,463` `e2 != 0xFFFF` blocks (`flags ∈ {0x09,0x19,0x29}`) | Test `e2` match rate against `MSUR`, `MSCN`, `MSVT`, `MPRR` block count, and `MPRL` count vs geometry presence | Shuffled `e2` across blocks / empty-tile comparison |
| **Exp M2** | `MPRR` leaf (`32.7%`) vs parent (`71.3%`) `MPRL[e0]` containment | Test 8-byte shifted footer framing AND cell dilation margin (`0..16` cells) across all `178,588` `MPRL` points; require `>= 99%` containment | Permuted `e0` assignments within same file |
| **Exp L1** | Physical difference of `MSLK` `0x02` vs `0x04` vs `0x08` (`±0x10`) | Measure signed `(srcZ - tgtZ)` histogram, `MSPV` wall normal vs surface normal, and `MSUR._0x00` edge matrix | Compare mirrored reversed edges `B -> A` |
| **Exp L2** | `723` non-reciprocal `MSLK` links | Measure how many share a 3D edge (`< 0.1` yd) with an adjacent `MSUR[C]` that links back to `A`, vs true one-way drops (`0x04`/`0x0C`) | Random same-tile surface pairs |
| **Exp C1** | Exact `MSUR` -> `MSCN` emission correlation | Spearman rank correlation between `MSUR[i]` and nearest-`MSCN[j]` + jump `>25` yd alignment with `MSUR._0x1C` / centroid jumps | Shuffled `MSCN` point array within each tile |
| **Exp C2** | Duplicate `MSCN` contour loops | Fraction of `MSCN` entries with exact (`< 0.01` yd) twin `<= 8` steps prior corresponding to co-located `MSUR` surfaces | Nearest non-consecutive `MSCN` distance distribution |
| **Exp S1** | `62` joined & `100,649` map-wide nonzero `MSUR._0x1C` misses | Test `Position.Z ± 1e-3`, `BoundsMin.Z`, `* 36` scale, and cross-tile neighboring `_obj0.adt` `MODF` placements intersecting the tile | Non-overlapping neighbor `MODF` Z pool |
| **Exp S2** | `MSUR._0x00 ∈ {20, 21}` (`348` surfaces) & `16..19` meaning | Inspect owning tiles/`MODF`s, slopes, normals, and terrain contact for all `20`/`21` surfaces; map `{3, 16..21}` to geometry role | Random surface baseline |
| **Exp P1** | `MPRL._0x14` (`-1`, `0..15`) & `_0x16` (`0`, `0x3FFF`) | Test vertical `Z` monotonicity of `_0x14` within `_0x04` groups and surface-class containment of `_0x16 == 0x3FFF` vs `0` | Within-group shuffled `_0x14` labels |
| **Exp H1** | `MSHD._0x00/_0x08` (`+42..+96`, clamped `534`) & `_0x04` sharing | Test formula vs `MPRR` `512`-grid bounds, tile border padding (`48` yd?), and cross-tile graph connectivity of shared `_0x04` tiles | Unconnected tile pairs |
| **Exp W1** | `WL*` `Data[0..63]` (`16 × { int32 blk, uint32 subIdx ∈ 0..3 }`) | Decode exact correspondence between slot `0..15`, `subIndex`, block edge (`N/S/E/W` / corner), and boundary vertex sharing across all `3,949` blocks; require `>= 99%` geometric edge agreement on non-`-1` links | Wrong-slot permutation baseline |

---

## 7. `0.5.3.3368 WoWClient.exe` REA / Ghidra Audit Baseline & Experiments (`Exp A1..A7`)

### 7.1 Available Analysis Tooling & Existing Anchors

- **REA MCP Server + Live Native Decompiler Verified:** `rea:binary_session` confirms headless **Ghidra `12.1.2`** native PE x86/x86-64 analysis is available (`open_binary` with `provider_id: "ghidra"`, `list_segments`, `read_binary_inventory_summary`, `search_strings`, `search_procedures`, `search_bytes`, `list_procedures`, `xrefs`, `read_bytes`, `analyze_function`, `procedure_pseudo_code`, `procedure_assembly`, `procedure_callers`, `procedure_callees`, `inspect_native_data_type`, `resolve_native_call_targets`, `batch_decompile`, `get_call_graph`, `export_evidence_bundle`, `close_binary`).
- **Existing 0.5.3 RE Baselines (Do Not Duplicate — Extend & Verify):**
  - `wow-viewer/docs/architecture/alpha-wdt-ghidra-research-2026-05-10.md`: documented `CMapChunk::Create` (`0x699000`), `CMapChunk::CreateRefs` (`0x69a0c0`), hardcoded Alpha `MCNK` subchunk positions (`+0x88` `MCVT`, `+0x2CC` `MCNR`, `+0x48C` `MCLY`), and `< 15000` byte `chunkInfo->size` assert.
  - `gillijimproject_refactor/src/MdxViewer/documentation/detailed_analysis/WoWClient-0.5.3-Lua-Lighting-Analysis.md`: documented `LoadLightsAndFog`, `ReadSingleLightGroup`, `CalcLightColors`, `CalcIndividualLightColor` (`Track 7`/`Track 9` float counts and 2-cycle `phiTable`).

### 7.2 REA Binary Audit Experiments (`Exp A1..A7`)

All REA probes operate read-only against the operator-supplied `<client-root>/WoWClient.exe` (`0.5.3.3368`), record exact SHA-256 identity and REA Evidence IDs, separate **Observed** bytes/instructions from **Inferred** interpretations and unresolved **Unknowns**, and treat binary strings/decompiled bodies strictly as untrusted data.

| Exp ID | Subsystem / Binary Scope | Specific Hidden-Encoding & Parity Questions | Reader Surface Diffed Against |
|---|---|---|---|
| **Exp A1** | Alpha WDT / `MCNK` / `MCVT` / `MCNR` / `MCLY` / `MCAL` / `MCSH` / `MCLQ` / `MDDF` / `MODF` | Audit every field offset read in `CMapArea`/`CMapChunk`: unused vs. secret header bits (`0x00..0x7F`), `MCLY` flags/ground-effect IDs, `MCAL` 4-bit/8-bit/63-column edge quirks, `MCSH` bit layout, `MCLQ` tile flags/depth/flow/holes, and `MDDF`/`MODF` flags/padding. | `WowViewer.Core.IO/Maps/*`, `AlphaTerrainAdapter` |
| **Exp A2** | `LIT`, Sky, Fog, Weather, Underwater & Solar (`LoadLightsAndFog` / `CalcLightColors`) | Direct binary proof of US3 semantics: v2 header parsing (`0x44..0x83`), `Dropoff` (`FalloffEnd` vs. additive), `Track 7`/`Track 9` `FloatBands[0..5]` indexing, negative `FogStartScalar`, all `18` color tracks `0..17`, `HighlightSky`, `CloudMask`, `Groups 0..3`, and 2-cycle `phiTable` solar angle. | `LitProfileReader.cs`, `LitLoader.cs`, `TerrainLightingMath.cs`, `Native0533368WorldLightDirection.cs`, `SkyDomeRenderer.cs` |
| **Exp A3** | `WL*` / Map-Water & Liquid Renderer (`*QIL`, `WLW`/`WLM`/`WLL`, `150.0f/36.0f`, `25.0f`, `LiquidType`) | Inspect liquid cell rendering, depth-fog/alpha attenuation, UV scroll math, `LiquidType` table behavior, and any surviving WorldEdit / liquid-project references in `0.5.3.3368`. | `WlLiquidLoader.cs`, `WlLiquidRasterizer.cs`, `LiquidRenderer.cs`, `DbcLiquidTypeTable.cs` |
| **Exp A4** | `WMO v14` (`CMapObj`, `CMapObjGroup`, `MOMO`, `MOHD`, `MOMT`, `MOGP`, `MOPY`, `MOCV`, `MOLT`, `MODD`, `MFOG`, `MLIQ`, BSP/portals) | Identify every chunk field/flag actually read by `0.5.3.3368`, including indoor/outdoor `MOCV` blending, portal winding/culling quirks, and hidden material flags. | `WmoV14ToV17Converter.cs`, `WmoFullLoader.cs` |
| **Exp A5** | Alpha `MDX` (`MDLX`: `VERS`, `MODL`, `SEQS`, `GLBS`, `MTLS`, `TEXS`, `TXAN`, `GEOS`, `GEOA`, `BONE`, `LITE`, `HELP`, `ATCH`, `PIVT`, `PRE2`, `RIBB`, `CAMS`, `EVTS`, `CLID`, `HTST`) | Audit blend modes, layer flags, replaceable texture IDs, particle/ribbon/collision/hit-test fields, and compressed track encodings vs. WC3/later M2 assumptions. | `WowViewer.Core.IO/M2/*`, `WowViewer.Core/Mdx/*` |
| **Exp A6** | `BLP0`/`BLP1` & Alpha `DBC`s (`AreaTable`, `Light*`, `LiquidType`, `SoundEntries`, `SoundWaterType`, `Map`) | Check palette/JPEG/alpha-depth (`0/1/4/8`-bit) edge cases, mipmap clamping, and exact struct layouts of Alpha client `DBC`s. | `WowViewer.Core.IO/Blp/*`, `WowViewer.Core.IO/Dbc/*` |
| **Exp A7** | Dead Code, Unreferenced Functions, Debug Commands & Unused FourCCs | Catalog caller-count-0 procedures in World/Map/Light/Model/Liquid subsystems, leftover debug/console strings, unused chunk FourCCs, and deprecated lighting/fog/shadow prototypes for technical reference documentation. | Technical reference (`wow-0.5.3-client-binary-audit.md`) |

---

## 8. Weak-Signal Terrain (`±2.778` / `33.333×`) & Hidden Map-Construction Residue Forensics (`Exp R1..R6`)

### 8.1 Existing Measurements & Known Detector Blind Spots

Recorded measurements in `wow-viewer/memory-bank/archive/2026-11-05-weak-signal-tile-archaeology-pre-consolidation.md` plus operator discoveries establish:

- **WoWEdit Eraser Scaling Antics:** WoWEdit's built-in terrain eraser does not clear `MCVT` vertex data; instead it attenuates height relief by a designer-configured factor — measured as **`33.333×` in `0.5.3`**, storing multi-generation erased terrain inside the **`Z = ±2.778`** band (and arbitrary designer-chosen factors in post-0.5.3 builds).
- **Prior `0.5.3` Baseline Measurements:** Out of `1,756` `0.5.3` tiles, `361` were degenerate (`205` with non-zero surviving relief, `156` bit-exact flat, `33` `rich_terrain` with `>= 65` distinct height levels and sub-millimetre continuous coastlines down to `5.19e-4` at `Z = -501`). Across `4.0.0.11927` Azeroth (`174` degenerate tiles), almost all were underwater seafloors rather than abandoned land. Holed cells (`holeMask != 0`, `#310000` in `0.5.3` minimaps) retain full underlying `MCVT` geometry.
- **Three Proven Blind Spots That Previously Hid Residue:**
  1. **Post-Alpha `float32` ULP destruction:** Decoding world Z as `float32(rawDelta + baseHeight)` destroys sub-millimetre levels at altitude (`~6.1e-5` ULP at `|Z| = 515` on `4.0.0` Kalimdor). `surviving_height_levels` MUST be measured on **raw `MCVT` deltas before adding `MCNK.Position.Z`**.
  2. **`nearZeroBand = 50.0` exclusion:** `WeakSignalDetector` rejected all high-altitude compressed tiles (e.g., `|Z| p50 = 441`, excluding all `71` Kalimdor tiles until band-free `is_compressed_range` was added).
  3. **Unwired amplification helpers:** `WeakSignalDetector.EstimateFactorFromRanges` currently has zero callers, and viewer auto-factor computation (`epsilon = 0.001`) skips sub-millimetre tiles.

### 8.2 Map-Construction Residue Experiments (`Exp R1..R6`)

Each experiment reports per-detector hit counts, exact chunk/offset provenance, positive controls, and null/noise negative controls (`Constitution Principle IV`):

| Exp ID | Target Chunks / Signals | What Is Measured | Positive / Negative Control |
|---|---|---|---|
| **Exp R1** | `MCVT` raw deltas + `MCNR` normals | Raw-delta `surviving_height_levels`, band-free compressed range, `|Z| <= 2.778` / `33.333×` clustering, arbitrary scale factor estimation, and `MCNR`-vs-`MCVT` finite-difference gradient ratio (detecting erased/multi-pass normals vs. heights). | Cross-tile boundary continuity correlation (`\|r\| >= 0.85` on rich terrain) vs. bit-exact flat and synthetic Gaussian quantization noise. |
| **Exp R2** | `holeMask != 0` & sub-liquid basins (`MCLQ`/`MH2O`) | Hidden `MCVT` relief, `MCNR` slopes, orphaned `MCLY`/`MCAL` paint layers, `MCSH` shadows, and `MCCV` colors strictly inside holed quads or under water planes. | Open-water seafloors vs. holed authored relief (`#310000` era-exact minimap check, never ad-hoc red heuristics). |
| **Exp R3** | `ADT` & `Alpha WDT` multi-chunk non-cleanup | Scan for: (a) unreferenced `MTEX`/`MMDX`/`MWMO` table entries, (b) orphan/zero-scale/buried `MDDF`/`MODF` placements (`0` `MCRF`/`MCRD`/`MCRW` refs or `Z << MCVT`), (c) trailing `MCAL` bytes past active `MCLY` layers, (d) phantom `MCSH` shadows without ridges/occluders, (e) disabled `MCLQ` (`0x0F`) / `MH2O` cells retaining non-zero water heights, and (f) non-zero `MCNK` header (`0x00..0x7F`), `Alpha WDT` ignored offset (`0x18..0x30`), `MAIN`, and `MDDF`/`MODF` padding bytes. | Split `_obj0.adt`/`_tex0.adt` cross-reference awareness so valid split placements are never misflagged as orphans. |
| **Exp R4** | `PM4` vs. `ADT` ghost structures | Correlate unmatched `PM4` hulls & `MSUR._0x1C` heights with surviving `MCSH` shadows and `Exp R1` weak-signal terrain imprints to spot deleted/moved buildings. | Paired matched `MODF` buildings vs. wrong-tile/shuffled `PM4` controls. |
| **Exp R5** | `0.5.3.3368 WoWClient.exe` float constants (`Exp A1..A3` link) | Check whether `33.33333`, `2.77778` (`100/36` / `33.333/12`), `1/36`, or terrain unit scalars appear in `WoWClient.exe` terrain/editor/collision tables via REA. | Direct binary constant & xref lookup with REA Evidence IDs. |
| **Exp R6** | Per-detector calibration & precision audit | Quantify false-positive rate per residue detector against clean shipped tiles and synthetic flat/noisy fixtures before surfacing detectors in `WoWViewer`. | Synthetic bit-exact flat + Gaussian noise fixtures. |
