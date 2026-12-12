# WDL ↔ ADT ↔ MCNR relationship map — 2026-12-11

**Scope.** Read-only research slice S1. Maps the exact index transforms between a tile's 545 WDL
anchors, its 257×257 dense height field, its 256 MCNK chunks (145 packed MCVT records each), and
MCNR normal bytes; states the donor-residual transfer equations; proposes a datastore layout; and
separates implemented from missing work. No source, spec, task, memory-bank or config file was
changed. No client MPQ read, harvest, training, GPU job, build or test was run.

**Evidence legend.** **[C]** = verified from code in this workspace (file:line cited). **[I]** =
inference / design proposal, not yet implemented or not provable from code alone. **[S]** = stated
in a spec or receipt, not re-derived here. All paths are relative to `i:/parp/parp-tools`.

---

## 1. Exact index transforms

### 1.1 WDL outer/inner node → 257×257 dense grid

A WDL MARE record is 545 `int16` values: 289 outer (17×17) followed by 256 inner (16×16).
**[C]** [`WdlSummaryReader.cs:10-11`](wow-viewer/src/core/WowViewer.Core.IO/Maps/WdlSummaryReader.cs:10),
[`WdlSummaryReader.cs:106-128`](wow-viewer/src/core/WowViewer.Core.IO/Maps/WdlSummaryReader.cs:106),
[`WdlFileWriter.cs:22-23`](wow-viewer/src/core/WowViewer.Core.Runtime/World/Terrain/Stratigraphy/WdlFileWriter.cs:22),
[`WdlFileWriter.cs:74-82`](wow-viewer/src/core/WowViewer.Core.Runtime/World/Terrain/Stratigraphy/WdlFileWriter.cs:74),
[`WdlParser.cs:26-27`](wow-viewer/src/viewer/WoWViewer/Terrain/Vlm/WdlParser.cs:26).

Let `D = 257`, `P = D-1 = 256`, cell size `s = 16`, half-cell `h = 8`. For outer index `(i,j)`,
`i,j ∈ [0,16]`, and inner index `(p,q)`, `p,q ∈ [0,15]`:

```
dense_y = 16*i          dense_x = 16*j          (outer)     ... (1a)
dense_y = 16*p + 8      dense_x = 16*q + 8      (inner)     ... (1b)
```

**[C]** [`TerrainWdlLattice.cs:10-12`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainWdlLattice.cs:10),
[`TerrainWdlLattice.cs:38-56`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainWdlLattice.cs:38),
[`v24/lattice.py:13-16`](wow-viewer/data-harvester/src/harvester/v24/lattice.py:13),
[`v24/lattice.py:19-31`](wow-viewer/data-harvester/src/harvester/v24/lattice.py:19).
The Python inverse is `outer = H[::16,::16]`, `inner = H[8::16,8::16]`. **[C]**
[`wdl_refiner.py:46-49`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner.py:46).

*Worked example.* Outer `(i,j)=(1,2)` → dense `(16,32)`. Inner `(p,q)=(1,2)` → dense `(24,40)`.
Corner `(0,0)` → `(0,0)`; last outer `(16,16)` → `(256,256)`; last inner `(15,15)` → `(248,248)`.
Count: `17² + 16² = 289 + 256 = 545`. **[C]** [`TerrainWdlLattice.cs:12`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainWdlLattice.cs:12).

`fan-v1` evaluates each 16×16 cell as four triangles through its center. With local `x,y ∈ [0,16]`
and `d = (y, 16-x, 16-y, x)`, `k = argmin d`, `w = d[k]`, `a = (x,y,x,y)[k]`,
`S = (TL,TR,BL,TL)[k]`, `E = (TR,BR,BR,BL)[k]`:

```
H(x,y) = [ (16 - a - w)*S + (a - w)*E + 2*w*C ] / 16                 ... (1c)
```

**[C]** [`wdl_refiner.py:96-99`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner.py:96),
[`wdl_refiner.py:119-137`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner.py:119).
At `(0,0)` this gives `TL`; at `(8,8)` it gives `C`; at `(16,16)` it gives `BR`, so all 545 knots
are reproduced exactly. **[S]** [`native-wdl-donor-benchmark-2026-12-11.md:83`](wow-viewer/specs/314-wdl-heightmap-refiner/evidence/native-wdl-donor-benchmark-2026-12-11.md:83).

### 1.2 Dense grid → MCNK chunk index and intra-chunk vertex index

Only same-parity dense nodes `(gx & 1) == (gy & 1)` are real MCVT vertices. **[C]**
[`TerrainVertexLattice.cs:58-72`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainVertexLattice.cs:58),
[`DonorHeight257Sampler.cs:8-10`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:8).

```
cx = min(floor(gx/16), 15)      cy = min(floor(gy/16), 15)           ... (2a)
lx = gx - 16*cx                 ly = gy - 16*cy        (0..16)       ... (2b)
chunk_index = 16*cy + cx                                             ... (2c)
sample = (ly/2)*17 + lx/2                    if ly even (outer)      ... (2d)
sample = ((ly-1)/2)*17 + 9 + (lx-1)/2        if ly odd  (inner)      ... (2e)
```

**[C]** [`TerrainVertexLattice.cs:83-92`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainVertexLattice.cs:83),
[`TerrainVertexLattice.cs:94-126`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainVertexLattice.cs:94),
[`DonorHeight257Sampler.cs:112-123`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:112).
Inverse (packed → local): walk 17 rows of size 9 (even) / 8 (odd); `lx = 2*col` or `2*col+1`.
**[C]** [`TerrainVertexLattice.cs:94-114`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainVertexLattice.cs:94).

*Worked example.* Dense `(gx,gy)=(24,40)` (a WDL inner node, inner `(p,q)=(1,2)`) → `cx=1, cy=2`,
`lx=8, ly=8`, `chunk_index=16*2+1=33`. `ly` even → `sample = (8/2)*17 + 8/2 = 4*17+4 = 72`.
Inverse check: the walk subtracts **every** row's size (9,8,9,8,…), so rows 0–7 consume
`9+8+9+8+9+8+9+8 = 68`; `72-68 = 4 < 9` at row 8 → `lx = 2*4 = 8`, `ly = 8`, recovering
`(16*1+8, 16*2+8) = (24,40)`. **[C]** [`TerrainVertexLattice.cs:94-126`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainVertexLattice.cs:94).

### 1.3 Packed 145-record layout vs unique-vertex dedup

```
packed per tile  = 256 chunks * 145 records = 37,120                 ... (3a)
unique per tile  = 129^2 (even/even) + 128^2 (odd/odd)
                 = 16,641 + 16,384 = 33,025                          ... (3b)
duplicates       = 37,120 - 33,025 = 4,095 (shared chunk edges)      ... (3c)
4x4 patch        = 16*145 = 2,320 packed; 33^2 + 32^2 = 2,113 unique ... (3d)
```

**[C]** [`TerrainVertexLattice.cs:11-14`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainVertexLattice.cs:11),
[`DonorHeight257Sampler.cs:98-105`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:98),
[`DonorHeight257Sampler.cs:79-81`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:79),
[`TopologyIdentifier.cs:4-6`](wow-viewer/src/core/WowViewer.Core.IO/PM4Investigation/TopologyIdentifier.cs:4),
**[S]** [`amendment-2026-12-11-mesh-normals.md:7`](wow-viewer/specs/314-wdl-heightmap-refiner/amendment-2026-12-11-mesh-normals.md:7).
The 257×257 interchange has `66,049` cells; `66,049 - 33,025 = 33,024` mixed-parity cells are
gap-filled, not real vertices. **[C]** [`DonorHeight257Sampler.cs:80-81`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:80).

### 1.4 MCNR byte offsets per vertex

Each chunk's MCNR payload is `448` bytes = `145*3` normal bytes + `13` trailing padding. **[C]**
[`DonorHeight257Sampler.cs:103`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:103),
[`Mcnk.cs:38-42`](wow-viewer/src/core/WowViewer.Core.IO/Lk/Mcnk.cs:38),
[`quilt_adt_materializer.py:179-186`](wow-viewer/data-harvester/src/harvester/v60/quilt_adt_materializer.py:179).

```
normal_byte_offset(v) = mcnr_payload_start + 3*v        (v = 0..144)  ... (4a)
tile_mcnr_byte(k)     = tile_mcnr_start + 448*k         (k = 0..255)  ... (4b)
tile_mcnr_total       = 256*448 = 114,688 bytes                      ... (4c)
```

**[C]** [`AdtTensorPackBuilder.cs:695-697`](wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtTensorPackBuilder.cs:695),
[`WorldTerrainTileBuilder.cs:295-299`](wow-viewer/src/core/WowViewer.Core.Runtime/World/Terrain/WorldTerrainTileBuilder.cs:295),
[`TerrainHarvestLane.cs:59-60`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/TerrainHarvestLane.cs:59).
*Worked example.* `v=100` → offset `300` inside the payload; bytes `300,301,302` are that vertex's
three components; bytes `435..447` are padding. Chunk `k=33` starts at `33*448 = 14,784`.

---

## 2. MCVT / MCNR storage layout facts

| Fact | Status | Citation |
| --- | --- | --- |
| 145 MCVT floats = 580 bytes per MCNK; 448 MCNR bytes per MCNK | **[C]** | [`AdtTensorPackBuilder.cs:22-26`](wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtTensorPackBuilder.cs:22), [`WorldTerrainTileBuilder.cs:15-22`](wow-viewer/src/core/WowViewer.Core.Runtime/World/Terrain/WorldTerrainTileBuilder.cs:15) |
| MCNR consumed size is `0x1C0` (448) even when declared size is short (3.3.5 excludes 13 trailing bytes) | **[C]** | [`Mcnk.cs:38-42`](wow-viewer/src/core/WowViewer.Core.IO/Lk/Mcnk.cs:38), [`Mcnk.cs:316-327`](wow-viewer/src/core/WowViewer.Core.IO/Lk/Mcnk.cs:316) |
| Standard/Wrath MCVT heights are **relative** to chunk base height at MCNK `0x70`; absolute Z = base + relative | **[C]** | [`WorldTerrainTileBuilder.cs:74-76`](wow-viewer/src/core/WowViewer.Core.Runtime/World/Terrain/WorldTerrainTileBuilder.cs:74), [`StandardTerrainAdapter.cs:1568-1570`](wow-viewer/src/viewer/WoWViewer/Terrain/StandardTerrainAdapter.cs:1568), [`Pm4AdtTerrainExporter.cs:175`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/Pm4AdtTerrainExporter.cs:175) |
| Alpha v50.1 MCVT heights are **absolute** world Z (no base addition) | **[C]** | [`AlphaEmbeddedAdtReader.cs:583-585`](wow-viewer/src/viewer/WowViewer.App.Defunct/AlphaEmbeddedAdtReader.cs:583), [`AlphaTerrainAdapter.cs:1750-1759`](wow-viewer/src/viewer/WoWViewer/Terrain/AlphaTerrainAdapter.cs:1750) |
| Alpha MCVT/MCNR are **grouped**: 81 outer then 64 inner; reordered to interleaved 9/8 rows on read | **[C]** | [`AlphaTerrainAdapter.cs:1808-1847`](wow-viewer/src/viewer/WoWViewer/Terrain/AlphaTerrainAdapter.cs:1808), [`AlphaTerrainAdapter.cs:1849-1892`](wow-viewer/src/viewer/WoWViewer/Terrain/AlphaTerrainAdapter.cs:1849) |
| Wrath/LK MCVT/MCNR are **interleaved** (9 outer, 8 inner alternating rows) | **[C]** | [`StandardTerrainAdapter.cs:1568`](wow-viewer/src/viewer/WoWViewer/Terrain/StandardTerrainAdapter.cs:1568), [`StandardTerrainAdapter.cs:1936`](wow-viewer/src/viewer/WoWViewer/Terrain/StandardTerrainAdapter.cs:1936), [`HybridTerrainHeightResolver.cs:201-204`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/HybridTerrainHeightResolver.cs:201) |
| MCNR normals are signed bytes scaled by `/127`; zero-length normal falls back to unit Z | **[C]** | [`AdtTensorPackBuilder.cs:714-718`](wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtTensorPackBuilder.cs:714), [`AlphaTerrainAdapter.cs:1895-1904`](wow-viewer/src/viewer/WoWViewer/Terrain/AlphaTerrainAdapter.cs:1895) |
| Donor Zarr stores hold row-aligned `height_257` (257×257 f32), `normal_xyz` (257×257×3 f32), `normal_mask` (257×257 bool), plus `wdl_outer_17`/`wdl_inner_16` and presence masks | **[C]** | [`zarr.json:14-51`](wow-viewer/output/datasets/v50/v50.1/0_5_3_3368-Kalidar.zarr/zarr.json:14), [`zarr.json:242-292`](wow-viewer/output/datasets/v50/v50.1/0_5_3_3368-Kalidar.zarr/zarr.json:242) |
| Native-vertex mask is `(x&1)==(y&1)` when a store lacks an explicit mask | **[C]** | [`wdl_refiner_benchmark.py:21-25`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner_benchmark.py:21), [`wdl_refiner_benchmark.py:108-110`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner_benchmark.py:108) |
| MCNR validity is a checkerboard: 145 real vertices per chunk, 50% of the 257×257 grid | **[C]** | [`v16_1_dataset.py:91-95`](wow-viewer/data-harvester/src/harvester/v16_1_dataset.py:91), [`v50/normal_guidance.py:31-32`](wow-viewer/data-harvester/src/harvester/v50/normal_guidance.py:31) |

**Inferred [I]:** the 13 MCNR padding bytes are not normals and must be excluded from any
per-vertex read; all readers above stop at `145*3`. No code was found that assigns meaning to them.

---

## 3. Normal-frame conventions and least-squares consequence

The two donor builds use **different horizontal channel conventions** for the three MCNR bytes.
**[S]** [`amendment-2026-12-11-mesh-normals.md:9`](wow-viewer/specs/314-wdl-heightmap-refiner/amendment-2026-12-11-mesh-normals.md:9).
The code records a *measured* comparison (mean `|dot|` against normals central-differenced from the
tile's own heightmap):

| Client | raw `(b0,b1,b2)` | swapped `(b0,b2,b1)` | Reader path |
| --- | ---: | ---: | --- |
| 0.5.3.3368 Alpha (v50.1) | 0.1809 | **0.9976** | swap: bytes are `(X,Z,Y)`, up = `b1` |
| 4.0.0.12025 Cataclysm | **0.9766** | 0.0303 | raw: bytes are `(X,Y,Z)`, up = `b2` |
| 5.0.1.15464 MoP | **0.8366** | 0.2068 | raw |

**[C]** [`AdtTensorPackBuilder.cs:698-713`](wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtTensorPackBuilder.cs:698),
[`StandardTerrainAdapter.cs:1937-1952`](wow-viewer/src/viewer/WoWViewer/Terrain/StandardTerrainAdapter.cs:1937).
Alpha decode: `nx=b0, nz=b1, ny=b2` then `TransformAdtNormalToRenderer`. **[C]**
[`AlphaTerrainAdapter.cs:1895-1904`](wow-viewer/src/viewer/WoWViewer/Terrain/AlphaTerrainAdapter.cs:1895).
Wrath/LK decode: `nx=b0, ny=b1, nz=b2` raw. **[C]**
[`StandardTerrainAdapter.cs:1953-1959`](wow-viewer/src/viewer/WoWViewer/Terrain/StandardTerrainAdapter.cs:1953).
The renderer transform is `(-ny, -nx, nz)` in grid→world axes. **[C]**
[`TerrainNormalGeometry.cs:13-23`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainNormalGeometry.cs:13),
[`TerrainSolarDirection.cs:8-11`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainSolarDirection.cs:8).
The stored Zarr `normal_xyz` is already in ADT grid axes with channel 2 up **for the Alpha v50.1
store**; channel 0 tracks the axis-1 (x) gradient and channel 1 the axis-0 (y) gradient, verified to
correlation +0.97. **[C]**
[`v50/normal_guidance.py:27-32`](wow-viewer/data-harvester/src/harvester/v50/normal_guidance.py:27),
[`v50/normal_guidance.py:67-86`](wow-viewer/data-harvester/src/harvester/v50/normal_guidance.py:67).

**Correction (T010, 2026-12-11).** The legacy **Wrath v16** store is **not** grid-frame: its
`normal_xyz` is renderer-frame `(-ny,-nx,nz)`. The T010 diagnostic measured `corr(p_n,p_h) ≈ 0.93–0.97`
for Alpha but `corr(p_n,q_h) ≈ -0.6…-0.98` and `corr(q_n,p_h) ≈ -0.4…-0.94` for Wrath; without the
conversion the Wrath MCNR-guided MAE was 3.458 yd (worse than fan), with it 1.618 yd. The normal
refiner therefore takes an explicit `stored_frame` (`grid` for Alpha, `renderer` for Wrath v16) and
the catalog records `normal_frame` per tile. **[C]**
[`normal-refiner-2026-12-11.md`](wow-viewer/specs/314-wdl-heightmap-refiner/evidence/normal-refiner-2026-12-11.md).

**Consequence for least-squares height integration.** For a height field `z=h(x,y)` the surface
normal is `(-∂h/∂x, -∂h/∂y, 1)`, so the gradient constraints are

```
p = ∂h/∂x = -nx/nz        q = ∂h/∂y = -ny/nz        (world yd per world yd)   ... (5a)
```

**[C]** [`normal_height_reconstructor.py:6-14`](wow-viewer/data-harvester/src/harvester/normal_height_reconstructor.py:6),
[`v50/normal_guidance.py:13-25`](wow-viewer/data-harvester/src/harvester/v50/normal_guidance.py:13).
A solver minimises `Σ_valid w_i (h_{i+dx}-h_i - p_i·Δ)^2 + (h_{i+dy}-h_i - q_i·Δ)^2` subject to
anchor constraints, with `Δ = 533.33333/256 ≈ 2.0833 yd` per dense step. **[C]**
[`v50/normal_guidance.py:39-41`](wow-viewer/data-harvester/src/harvester/v50/normal_guidance.py:39),
[`wdl_refiner_benchmark.py:22`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner_benchmark.py:22).
If the wrong channel convention is applied, the up component lands in a horizontal axis: `nz`
becomes near zero, `p,q` diverge, and the reconstructed surface is ~70° off the true slope — the
measured failure behind the swap table above. **[C]** [`AdtTensorPackBuilder.cs:707-712`](wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtTensorPackBuilder.cs:707).
Existing solvers: Frankot–Chellappa FFT integration **[C]**
[`normal_height_reconstructor.py:22-67`](wow-viewer/data-harvester/src/harvester/normal_height_reconstructor.py:22),
and analytic height→normal `n = normalize(-∂h/∂x, -∂h/∂y, 1)` **[C]**
[`height_to_normal.py:21-48`](wow-viewer/data-harvester/src/harvester/height_to_normal.py:21).
Neither is yet wired to the native MCNK vertex graph with WDL anchors (T010 open). **[S]**
[`tasks.md:38`](wow-viewer/specs/314-wdl-heightmap-refiner/tasks.md:38).

---

## 4. Donor-residual transfer model

Let `W_T`, `W_D` be the target and donor WDL anchor pairs; `F = fan(W)` the deterministic refiner
(§1.1); `H_D` the donor's full-resolution height field; `A` the 545 anchor dense coordinates.
**[I]** throughout, following the operator amendment **[S]**
[`amendment-2026-12-11-mesh-normals.md:15`](wow-viewer/specs/314-wdl-heightmap-refiner/amendment-2026-12-11-mesh-normals.md:15).

```
Donor fan:          F_D = fan(W_D)                                   ... (6a)
Donor fine residual R_D = H_D - F_D                                  ... (6b)
Warp to target:     R_w = warp(R_D; transform, offset)               ... (6c)
Taper:              t(x,y) ∈ [0,1], t=0 on tile perimeter            ... (6d)
Compose:            H_out = F_T + t · R_w                            ... (6e)
Restore anchors:    H_out[a] = W_T[a]   for all a ∈ A (545)          ... (6f)
Recompute normals:  N_out = normalize(-∂H_out/∂x, -∂H_out/∂y, 1)     ... (6g)
```

`warp` uses the 8 D4 dihedral transforms and integer/fractional dense-cell offsets already
implemented in [`DonorHeight257Sampler.cs:125-212`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:125)
**[C]**; even-integer shifts hit authentic donor MCVT vertices bit-for-bit **[C]**
[`DonorHeight257Sampler.cs:84-90`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:84).
The residual-then-compose pattern already exists as `residual_target` / `compose_refined_height`
**[C]** [`height_residual_chain.py:96-101`](wow-viewer/data-harvester/src/harvester/height_residual_chain.py:96).

**Bas-relief ambiguity.** Normals constrain only gradients `p,q`; integrating them determines `h`
up to an arbitrary additive constant (the DC term `Z(0,0)=0` in the FFT solver) **[C]**
[`normal_height_reconstructor.py:10-14`](wow-viewer/data-harvester/src/harvester/normal_height_reconstructor.py:10),
[`normal_height_reconstructor.py:60-66`](wow-viewer/data-harvester/src/harvester/normal_height_reconstructor.py:60).
More generally, a family of surfaces with identical normals exists under shape-from-shading
**[S]** [`amendment-2026-12-11-mesh-normals.md:25`](wow-viewer/specs/314-wdl-heightmap-refiner/amendment-2026-12-11-mesh-normals.md:25).
The 545 WDL anchors (and the perimeter) are therefore **required** to fix the datum and prevent
drift; without them the transferred residual could float the whole tile. The benchmark already
showed a second surface with the same WDL knots concealing up to 8 yd of relief **[S]**
[`native-wdl-donor-benchmark-2026-12-11.md:75`](wow-viewer/specs/314-wdl-heightmap-refiner/evidence/native-wdl-donor-benchmark-2026-12-11.md:75).

---

## 5. Proposed datastore key/attribute layout

**Already on disk [C].** `output/zarr/wdl-refiner.ocdbt` is an OCDBT KV store with `manifest.ocdbt`
and `d/`; keys are `wdl/v1/<lane>/<build>/<map>/<x>_<y>/<digest>/{outer,inner}/` as Zarr v3 arrays
plus `.../record.json` **[C]** [`wdl_store.py:54-56`](wow-viewer/data-harvester/src/harvester/v60/wdl_store.py:54),
[`wdl_store.py:94-95`](wow-viewer/data-harvester/src/harvester/v60/wdl_store.py:94),
[`wdl_store.py:153-186`](wow-viewer/data-harvester/src/harvester/v60/wdl_store.py:153).
Native arrays are `<i2`, controls `<f4`; `record.json` carries `digest`, `source`, `source_sha256`
**[C]** [`wdl_store.py:68-87`](wow-viewer/data-harvester/src/harvester/v60/wdl_store.py:68),
[`wdl_store.py:227-236`](wow-viewer/data-harvester/src/harvester/v60/wdl_store.py:227).
Donor stores: `output/datasets/v50/v50.1/0_5_3_3368-Kalidar.zarr` (56 rows) and the external
`G:/wow-model-training-temps/v16/datasets/v16/3_3_5_12340.zarr` (1,131 Northrend heights) **[C]**
[`donor-samples.json:7`](wow-viewer/output/wdl-refiner/donor-samples.json:7),
[`donor-samples.json:85`](wow-viewer/output/wdl-refiner/donor-samples.json:85).
Rows are resolved by `index.parquet` build/map/tile columns; `height_257` is row-aligned f32
**[C]** [`wdl_refiner_benchmark.py:43-110`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner_benchmark.py:43).

**Proposal [I]** — consistent with Spec 313 `donor-signals-v1` **[S]**
[`313 data-model.md:10`](wow-viewer/specs/313-zarr-donor-datastore/data-model.md:10) and Spec 314
T011 **[S]** [`tasks.md:39`](wow-viewer/specs/314-wdl-heightmap-refiner/tasks.md:39):

| Object | Key | Payload / attributes |
| --- | --- | --- |
| WDL descriptor | `wdl/v1/<lane>/<build>/<map>/<x>_<y>/<digest>/descriptor` | 545-value f32 concat(outer17, inner16); attrs `build`, `map`, `x`, `y`, `lane`, `source_sha256`, `normal_frame`, `index_sha256` |
| Chunk mesh row | `mesh/v1/<build>/<map>/<x>_<y>/<chunk_index>` | `mcvt` f32[145] (absolute yd), `mcnr` i8[145,3] (grid frame, ch2 up), `base_height` f32; attrs `source_row`, `normal_frame`, `content_hash` |
| Tile mesh index | `mesh/v1/<build>/<map>/<x>_<y>/index` | 256 chunk rows + `tile_sha256`, `normal_frame`, `source_index_sha256` |
| Donor match | `match/v1/<target_key>/<donor_key>` | vertically-centered MAE, absolute MAE, offset, transform, offset cells, `review_state` |

`normal_frame` must be one of `alpha-xzy` (v50.1) or `standard-xyz` (v16) so integration (§3) picks
the right channel mapping. **[I]** The 4×4 patch output is `(16,145)` packed records **[S]**
[`amendment-2026-12-11-mesh-normals.md:21`](wow-viewer/specs/314-wdl-heightmap-refiner/amendment-2026-12-11-mesh-normals.md:21).

---

## 6. Already implemented vs missing

| Item | Status | Real symbol / path |
| --- | --- | --- |
| Spec 314 T002 fan refiner | **Implemented** | `refine_heightmap`, `height_digest`, `_triangle_fan` — [`wdl_refiner.py:21`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner.py:21), [`:53`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner.py:53), [`:119`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner.py:119) |
| Spec 314 T003 WDL store | **Implemented** | `TileKey`, `WdlTile`, `WdlStore`, `ingest_mare` — [`wdl_store.py:23`](wow-viewer/data-harvester/src/harvester/v60/wdl_store.py:23), [`:59`](wow-viewer/data-harvester/src/harvester/v60/wdl_store.py:59), [`:98`](wow-viewer/data-harvester/src/harvester/v60/wdl_store.py:98), [`:239`](wow-viewer/data-harvester/src/harvester/v60/wdl_store.py:239) |
| Spec 314 T004 CLI | **Implemented** | `main` — [`wdl_heightmap_refiner.py:15`](wow-viewer/data-harvester/scripts/wdl_heightmap_refiner.py:15) |
| Spec 314 T005/T006 benchmark | **Implemented** | `DonorTile`, `donor_tiles`, `run_benchmark`, `_compare_method` — [`wdl_refiner_benchmark.py:30`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner_benchmark.py:30), [`:43`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner_benchmark.py:43), [`:358`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner_benchmark.py:358), [`:197`](wow-viewer/data-harvester/src/harvester/v60/wdl_refiner_benchmark.py:197) |
| Dense↔MCNK↔MCNR transforms | **Implemented (C#)** | `ResolveSampleIndex`, `ResolveLocalHalfStepCoordinates`, `McvtToLocalDense`, `EncodeChunkNormals` — [`TerrainVertexLattice.cs:94`](wow-viewer/src/core/WowViewer.Core/Terrain/TerrainVertexLattice.cs:94), [`DonorHeight257Sampler.cs:112`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:112), [`:396`](wow-viewer/src/core/WowViewer.Core.IO/PM4Terrain/DonorHeight257Sampler.cs:396) |
| Normal integration primitives | **Implemented (generic)** | `reconstruct_height_from_normals`, `anchor_heights`, `analytic_normals_from_height` — [`normal_height_reconstructor.py:22`](wow-viewer/data-harvester/src/harvester/normal_height_reconstructor.py:22), [`:70`](wow-viewer/data-harvester/src/harvester/normal_height_reconstructor.py:70), [`height_to_normal.py:21`](wow-viewer/data-harvester/src/harvester/height_to_normal.py:21) |
| Spec 314 T010 native-vertex normal integration | **Missing** | `wdl_normal_refiner.py` absent from [`v60/`](wow-viewer/data-harvester/src/harvester/v60/) listing; [`tasks.md:38`](wow-viewer/specs/314-wdl-heightmap-refiner/tasks.md:38) `[ ]` |
| Spec 314 T011 mesh catalog / shape rank | **Missing** | `wdl_mesh_catalog.py` absent; [`tasks.md:39`](wow-viewer/specs/314-wdl-heightmap-refiner/tasks.md:39) `[ ]` |
| Spec 314 T012 donor transfer + 4×4 pack | **Missing** | `wdl_mesh_refiner.py` absent; [`tasks.md:40`](wow-viewer/specs/314-wdl-heightmap-refiner/tasks.md:40) `[ ]` |
| Spec 313 US-1 ingest / US-2 query | **Missing (draft)** | Spec status Draft; no `zarr_donor` ingest module found — [`313 spec.md:3`](wow-viewer/specs/313-zarr-donor-datastore/spec.md:3), [`313 spec.md:34`](wow-viewer/specs/313-zarr-donor-datastore/spec.md:34) |

---

## 7. Open questions (ranked)

1. **Q1 — Which normal frame does each stored `normal_xyz` row actually use?** The donor Zarr
   `zarr.json` declares `normal_xyz` but no `normal_frame` attribute **[C]**
   [`zarr.json:26-38`](wow-viewer/output/datasets/v50/v50.1/0_5_3_3368-Kalidar.zarr/zarr.json:26).
   *Resolution:* add an explicit `normal_frame` attribute per store (`alpha-xzy` for v50.1,
   `standard-xyz` for v16) and verify each with the measured dot test before integration; block
   T010 until recorded.
2. **Q2 — Is the Wrath v16 store reachable in this workspace?** Its path is external
   (`G:/…`) **[C]** [`donor-samples.json:85`](wow-viewer/output/wdl-refiner/donor-samples.json:85).
   *Resolution:* operator supplies the store path or copies it under `output/`; T011/T012 run
   against the Alpha store only until then, with the gap recorded.
3. **Q3 — What warp/taper parameters define a "matched" donor?** Vertical-centering MAE is named
   but no threshold, transform set or taper width is fixed **[S]**
   [`amendment-2026-12-11-mesh-normals.md:14`](wow-viewer/specs/314-wdl-heightmap-refiner/amendment-2026-12-11-mesh-normals.md:14).
   *Resolution:* declare a v1 contract — 8 D4 transforms, integer cell offsets, cosine taper over
   the outer 16 dense cells, MAE threshold from calibration tiles — as a dated amendment before
   T012 code.
4. **Q4 — Does the 545-anchor restore conflict with the taper at the perimeter?** Anchors on the
   border are also where `t=0`; order of operations matters for exact seam retention. *Resolution:*
   apply taper first (6e), then hard-restore anchors (6f), and assert the 21 shared native edges
   remain exact as in Stage 1 **[S]**
   [`native-wdl-donor-benchmark-2026-12-11.md:83`](wow-viewer/specs/314-wdl-heightmap-refiner/evidence/native-wdl-donor-benchmark-2026-12-11.md:83).
5. **Q5 — Where does the 4×4 patch write, and under what review gate?** Terrain-only, review-gated
   is specified **[S]** [`amendment-2026-12-11-mesh-normals.md:15`](wow-viewer/specs/314-wdl-heightmap-refiner/amendment-2026-12-11-mesh-normals.md:15)
   but no output path or receipt schema exists. *Resolution:* reuse the Spec 311 review-file
   pattern under `output/` with both input identities, match metrics and output digests; operator
   owns the accept/apply step.
