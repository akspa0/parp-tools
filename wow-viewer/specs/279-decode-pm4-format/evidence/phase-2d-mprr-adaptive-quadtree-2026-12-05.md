# Phase 2D — MPRR adaptive quadtree / leaf-shape sub-step (2026-12-05)

Spec: [279 — Decode PM4 format](../spec.md), task T022 ("Test MPRR record/run relationships in a
separately validated sub-step"). Owner: read-only research. No production rendering, terrain mesh,
`MprrTerrainGrid`, `Pm4TerrainTileMesh` or frozen format reader was changed.

## Question and alternatives

Operator feedback (2026-12-05): "wonky chunks not adhering to their 'quilted' behavior ... only
really detailed/jagged edged chunks have this issue ... Titi's visualization showed more of a
square-within-a-square-within-a-square sort of dynamic decimation, while ours shows the 512x512
grid."

Alternatives stated before measurement:

- **A1 (uniform grid):** MPRR leaves are all 1x1 cells; the 512x512 grid is the native structure.
- **A2 (adaptive quadtree):** leaves are variable-size power-of-two squares produced by recursive
  subdivision of 32x32 chunk roots; depth encodes size.
- **B1 (no terrain coupling):** leaf size is independent of donor-ADT terrain steepness.
- **B2 (steepness coupling):** small leaves are enriched on steep donor-ADT normals.

## Files changed

| Path | Change |
|---|---|
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4MprrLeafShapeSupport.cs` | added — read-only probe support class |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs` | modified — `pm4 mprr-leaf-shape` dispatch + usage line only |
| `wow-viewer/specs/279-decode-pm4-format/evidence/mprr-leaf-shape-raw-2026-12-05.txt` | added — captured real probe output |
| `wow-viewer/specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md` | added — this receipt |
| `wow-viewer/docs/research/pm4-format-reference.md` | modified — measured finding + receipt link |
| `wow-viewer/specs/279-decode-pm4-format/tasks.md` | modified — T022 checked after receipt complete |
| `wow-viewer/memory-bank/activeContext.md` | modified — live-lane handoff entry (doc-hygiene) |
| `wow-viewer/memory-bank/progress.md` | modified — newest-first phase entry (doc-hygiene) |

No other files were changed. Nothing was staged. The pre-existing dirty `wow-viewer/imgui.ini` was
left untouched.

## Inputs and fingerprints

| Input | Bytes | SHA-256 |
|---|---:|---|
| `development_33_38.pm4` | 207,212 | `BDFBCDB1B359D2FDCBCFC77808EF3F08508A65393381811411A2351D19C24D2A` |
| `development_14_50.pm4` | 576,228 | `C67080005777DD1FCEBCEC8939086CED90AD4F62B5FEB06C9C35CCC996E03B8F` |
| `development_42_49.pm4` | 4,117,692 | `87E22EB2FBFFED5D85DCAAD05D16EB582DFD92F844F9D947C9F6C01AD70D4F4F` |
| `development_13_28.pm4` | 4,256 | `F048C3803EA58177E64DBA75FD50DFEB1D7C7D2729112134857F9B1E2DF8903E` |
| `development_14_50.adt` | 337,107 | `2E78E3E088A393F2B88F2195AE50A3D5DC4B4267C1C1FC5F72AB7BDD02B04D7D` |
| `development_13_28.adt` | 304,256 | `1039A4F4D3FA91CE8EBED5AC5463E32728D3DE1BB23256C0F7CE9B6CE5BED8A9` |

All inputs are repository fixtures under
`wow-viewer/test_data/development/World/Maps/development/`. No machine-local client path is used.

## Exact commands and exit status

PowerShell 7 compatible; run from `I:/parp/parp-tools`.

1. Build (final state, after all probe edits):

   ```powershell
   dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
   ```

   Exit status **0** — `Build succeeded.`, `0 Error(s)`, `4 Warning(s)` (pre-existing warnings).
   Log: `wow-viewer/output/tmp/build-t022-final.log`.

2. Probe over the four fixtures (output captured with `Tee-Object`):

   ```powershell
   dotnet I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 mprr-leaf-shape --input I:/parp/parp-tools/wow-viewer/test_data/development/World/Maps/development --tiles 33_38,14_50,42_49,13_28 --adt-dir I:/parp/parp-tools/wow-viewer/test_data/development/World/Maps/development | Tee-Object -FilePath I:/parp/parp-tools/wow-viewer/specs/279-decode-pm4-format/evidence/mprr-leaf-shape-raw-2026-12-05.txt
   ```

   Exit status **0**. Full real output:
   [mprr-leaf-shape-raw-2026-12-05.txt](mprr-leaf-shape-raw-2026-12-05.txt).

3. Input fingerprints (`Get-FileHash -Algorithm SHA256`), exit status **0**; values in the table above.

## Method

- Leaf blocks and child pointers come from `Pm4MprrAnalyzer.ParseBlocks` via `ParseFile`; no frozen
  reader was modified and no `0xFFFF` run slicing is used.
- Leaf size = `MaxX-MinX+1` by `MaxY-MinY+1`. Square/power-of-two status is counted explicitly.
- Partition test: every ordered leaf rectangle increments a 512x512 coverage array; the probe
  reports area sum, zero-coverage cells (gaps), multiply-covered cells (overlaps) and max coverage.
- Quadtree roots are blocks with in-degree 0 over all internal-node child pointers; traversal from
  those roots records leaf depth with cycle/multi-parent detection.
- Donor normals: MCNR subchunks are read from the companion ADT. The up byte is **detected from the
  data** (largest mean absolute component) because these ADTs declare `MVER=4` yet store flat
  normals as `(0,0,127)`; detection returned `upByte=+2` for both companion ADTs. Steepness uses
  `MprrTerrainGrid.SteepNormalZThreshold` (0.6018, Titi's 53° limit). Each 32x32 MPRR chunk is
  mapped to one MCNK's staggered 145-normal lattice by nearest sample.
- Control with power: steepness labels are held fixed at each cell while size labels are shuffled
  with a fixed seed (279). A genuine size/steepness association must vanish under this control.

## Real results

### Leaf shape, partition and tree structure (all four tiles)

| Tile | Blocks | Leaves | Internal | Distinct sizes | Non-square | Non-power-of-2 | Leaf area sum | Gaps | Overlap cells | Max coverage | Roots | Max depth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13_28 | 256 | 256 | 0 | 1 | 0 | 0 | 262,144 | 0 | 0 | 1 | 256 | 0 |
| 14_50 | 8,804 | 6,667 | 2,137 | 6 | 0 | 0 | 262,144 | 0 | 0 | 1 | 256 | 5 |
| 33_38 | 7,876 | 5,971 | 1,905 | 6 | 0 | 0 | 262,144 | 0 | 0 | 1 | 256 | 5 |
| 42_49 | 17,936 | 13,516 | 4,420 | 6 | 0 | 0 | 262,144 | 0 | 0 | 1 | 256 | 5 |

Every tile's leaf rectangles tile the 512x512 grid **exactly once**: area sum = 262,144 =
512x512, zero gaps, zero overlaps, max coverage 1. All leaves are square power-of-two sizes in
{1,2,4,8,16,32}. Child pointers are all in range (e.g. 33_38: 7,620/7,620 valid, 0 self-refs,
0 multi-parent, 0 repeated edges).

### Depth ↔ size correspondence

Depth is measured from each of the 256 chunk roots (root = depth 0). In every subdivided tile the
depth histogram matches the size histogram exactly: depth 0 → 32x32, 1 → 16x16, 2 → 8x8,
3 → 4x4, 4 → 2x2, 5 → 1x1. Example (33_38): 174 / 118 / 399 / 1,177 / 1,763 / 2,340 leaves at
depths 0..5, identical to the 32x32 / 16x16 / 8x8 / 4x4 / 2x2 / 1x1 counts. 13_28 has 256 roots
that are all 32x32 leaves and no internal nodes — the un-subdivided control.

### Donor-ADT steep-normal correlation

| Tile | Companion ADT | Covered cells with normal | Steep cells | Baseline steep frac | Small (1x1+2x2) steep frac | Large (16x16+32x32) steep frac | Ratio | Shuffled-label control diff |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 14_50 | yes (256 chunks, 37,120 samples) | 262,144 | 4,480 | 0.0171 | 0.1325 | 0.0023 | **57.98** | −0.0001 |
| 13_28 | yes (256 chunks, 37,120 samples) | 262,144 | 0 | 0.0000 | n/a (no small leaves) | 0.0000 | n/a | n/a |
| 33_38 | no | — | — | — | — | — | — | — |
| 42_49 | no | — | — | — | — | — | — | — |

Per-bucket detail for 14_50 (steep fraction): 1x1 0.1491, 2x2 0.1245, 4x4 0.1188, 8x8 0.0653,
16x16 0.0305, 32x32 0.0000. The monotone decline with leaf size and the near-zero shuffled control
(−0.0001) support B2. 13_28 is a flat negative control (mean normal Z = 1.0000, zero steep cells)
whose MPRR is entirely 32x32. No correlation is claimed for 33_38 or 42_49 because no companion
ADT exists; those cells are explicitly unresolved, not zero.

## Criterion → evidence table

| Criterion (from task/operator deliverables) | Real output evidence | Verdict |
|---|---|---|
| Reuse `Pm4MprrAnalyzer.ParseBlocks`; do not modify frozen readers | Probe calls `ParseFile` → `ParseBlocks`; files-changed table contains no reader/terrain path | Pass |
| Per-tile leaf size histogram | Raw output "leaf size histogram" blocks for all four tiles; 6 distinct sizes in subdivided tiles, 1 in 13_28 | Pass |
| Quadtree depth distribution | Raw output "depth histogram" blocks; depth 0..5 with exact size correspondence; 256 roots, 0 unreachable leaves | Pass |
| Partition test: sum of leaf areas == 512x512, no overlaps/gaps | `leafAreaSum=262144 expected=262144 gaps=0 overlapCells=0 maxCoverage=1 exactOnce=True` for all four tiles | Pass |
| Correlation of small leaves with steep donor-ADT normals where companion ADT exists | 14_50 small 0.1325 vs large 0.0023 (ratio 57.98), shuffled control −0.0001; 13_28 flat control; 33_38/42_49 explicitly "none" | Pass (14_50); unresolved where no ADT |
| Build with 0 errors after adding probe | `dotnet build ... WowViewer.slnx -c Debug` exit 0, `0 Error(s)` | Pass |
| Exact commands + exit status recorded | Section "Exact commands and exit status" above | Pass |
| Read-only; no production rendering/mesh/frozen-reader changes | Files-changed table; `git status` checked at session end | Pass |
| No runtime/visual/FPS/audio claim from build output | Explicit limitation below | Pass |

## Interpretation

- **A1 refuted, A2 supported (M):** MPRR is an adaptive quadtree of variable-size square leaves,
  not a uniform 1x1 grid. The 512x512 array in `MprrTerrainGrid.Build()` is a *flattened view* of
  that tree; the hierarchy is discarded there. The 256 roots correspond to the 16x16 array of
  32x32 MCNK-sized chunks, and subdivision depth d yields leaf side 32/2^d. This is the
  "square-within-a-square" decimation the operator described.
- **B2 supported for 14_50 (M, single tile):** small leaves are strongly enriched on steep donor
  normals; the shuffled control removes the effect. This is an association, not proof that
  steepness *causes* subdivision — MPRR type flags may encode the same terrain property directly.
- **13_28 (M):** flat donor normals and zero internal nodes are mutually consistent; it is the
  un-subdivided control, not a counterexample.
- **33_38 / 42_49 (U):** no companion ADT, so the steepness correlation is untested there.

## Limitations

- This is a read-only data investigation. It does **not** prove runtime, visual, FPS, GPU, audio or
  real-client behavior. Build success and unit tests alone cannot satisfy those criteria; no such
  claim is made.
- Donor MCNR up-byte was detected from data; interleaving was inferred from the detected component
  order (up at +2 → LK interleaved). The two companion ADTs declare `MVER=4`, which conflicts with
  that component order; the conflict is recorded rather than resolved by this sub-step.
- The correlation uses nearest-sample normal fill on a staggered lattice; it measures association
  at 1-yard cell resolution, not exact MCNR vertex correspondence.
- Only four fixtures were measured; whole-map generality remains U.

## Scope compliance

No changes to production rendering, terrain mesh, `MprrTerrainGrid`, `Pm4TerrainTileMesh`, frozen
format readers, `WorldScene` or `ViewerApp`. All generated files are inside the repository. No
operator-owned GPU/client/billed run was executed.
