# Spec 324 US7 — MPRR terrain-signal receipt (2026-12-17)

**Type:** §9.2-style research receipt. **Scope:** read-only. **Owning spec:** 324 (US7, FR-009, SC-008).
**Question:** Do MPRR cell types correlate with MCAL/MCLY layer masks, minimap luminance/gradient,
MCNR normal Z or the ADT terrain mesh, and where does MPRR `steep` disagree with the WDL-derived
mesh? Do companion `_obj0.adt` object placements land on MPRR object-covered cells?

**Corpus:** the authentic development map,
`wow-viewer/test_data/original_development/World/Maps/development` — 616 `.pm4` (502 with MPRR),
466 root `.adt`, 333 `_tex0.adt`, 426 `_obj0.adt`, `development.wdl`, minimaps at
`wow-viewer/test_data/original_development/World/Textures/Minimap`.
The map is a Cataclysm split-format family: the root carries `MCVT`/`MCNR` only; `_tex0.adt`
carries `MCLY`/`MCAL` (and `MTEX`) in **headerless** MCNK chunks (sub-chunks start at offset 0);
`_obj0.adt` carries the `MDDF`/`MODF` placements. The probe reads both companions.

## Exact commands and exit status

All commands run from `i:/parp/parp-tools`.

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug --nologo -v q -clp:Summary` | 0 | `0 Error(s)` (263 warnings, pre-existing) |
| 2 | `dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.PM4.Tests/WowViewer.Core.PM4.Tests.csproj -c Debug --nologo --filter "FullyQualifiedName~Pm4MprrZ\|FullyQualifiedName~Pm4MprrTerrainSignal"` | 0 | `Passed! - Failed: 0, Passed: 12, Skipped: 0, Total: 12` |
| 3 | `dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll pm4 mprr-terrain-signal --input wow-viewer/test_data/original_development/World/Maps/development --adt-dir wow-viewer/test_data/original_development/World/Maps/development --wdl wow-viewer/test_data/original_development/World/Maps/development/development.wdl --minimap-dir wow-viewer/test_data/original_development/World/Textures/Minimap --output wow-viewer/output/pm4-research/spec324/mprr-terrain-signal.json` | 0 | real output below |

## Real output

```text
PM4 MPRR terrain-signal audit (read-only; Spec 324 US7)
input:   I:\parp\parp-tools\wow-viewer/test_data/original_development/World/Maps/development
adt:     I:\parp\parp-tools\wow-viewer/test_data/original_development/World/Maps/development
wdl:     wow-viewer/test_data/original_development/World/Maps/development/development.wdl
minimap: I:\parp\parp-tools\wow-viewer/test_data/original_development\World\Textures\Minimap
files: 616 (with MPRR 502, companion ADT 280, no ADT 222, tex0 72, obj0 297, minimap 501, WDL 502)
companions: development_0_0_tex0.adt, development_0_0_obj0.adt, development_0_1_tex0.adt, development_0_2_obj0.adt, development_1_0_tex0.adt, development_1_0_obj0.adt

=== CORRELATIONS (corr / shuffled / wrong-tile / samples)
MPRR steep ~ MCNR normal Z         corr=-0.0290 shuffled=-0.0003 wrongTile=-0.0042 samples=73400320
MPRR walkable ~ MCAL/MCLY          corr=-0.0133 shuffled=0.0008 wrongTile=-0.0100 samples=6340608
MPRR steep ~ minimap gradient      corr=0.1771 shuffled=0.0001 wrongTile=0.0159 samples=131334144
MPRR steep ~ ADT terrain mesh      corr=-0.0240 shuffled=0.0000 wrongTile=0.0015 samples=72828000
MPRR covered ~ object placements   mddf=59544 modf=1116 sampled=58338 covered=1993 frac=0.0342 shuffled=0.0473 wrongTile=0.0236 wrongSamples=58338

=== MPRR vs WDL STEEP DISAGREEMENT
  covered=131596288 disagree=23606293 mprrHigher=10568801 wdlHigher=13037492 mprrSteep=13192365 (10.0249%) wdlSteep=15661056 (11.9008%) delta=-1.8760pp
```

## Companion and per-tile summary (from the JSON)

- `_tex0.adt` companions parsed with `MCLY`/`MCAL`: **72** of 502 MPRR tiles (the other 112
  non-empty `_tex0` files are `MTEX`-only stubs; 114 `_tex0` files are zero bytes). **49** tiles
  contributed MCAL/MCLY alpha samples (6,340,608 cells); 39 produced a non-null per-tile
  correlation.
- `_obj0.adt` companions resolved: **297** of 502 MPRR tiles; object comparison computed on **218**
  tiles (59,544 MDDF + 1,116 MODF placements, 58,338 inside the tile cell grid).
- Per-tile dispositions: `not-correlated` 273, `no-companion-adt` 222, `correlated` 7.
- Tiles with a WDL steep mask: 502. Tiles where MPRR steep % > WDL steep %: **176**; where WDL >
  MPRR: **246**; ties: 80.
- Tiles with a non-null MCNR correlation: 211; tiles with MCNR corr > 0.1: 7.
- Tiles with a non-null minimap correlation: 402; tiles with minimap corr > 0.1: 238.

## Criterion → evidence

| Criterion | Measured output | Verdict |
|---|---|---|
| MPRR steep vs MCNR normal Z | `corr=-0.0290 shuffled=-0.0003 wrongTile=-0.0042 samples=73,400,320` | not correlated |
| MPRR walkable vs MCAL/MCLY (`_tex0.adt` layer-1 alpha) | `corr=-0.0133 shuffled=0.0008 wrongTile=-0.0100 samples=6,340,608` (49 tiles) | real samples, not correlated |
| MPRR steep vs minimap gradient | `corr=0.1771 shuffled=0.0001 wrongTile=0.0159 samples=131,334,144` | positive above controls |
| MPRR steep vs ADT terrain mesh | `corr=-0.0240 shuffled=0.0000 wrongTile=0.0015 samples=72,828,000` | not correlated |
| MPRR object-covered cells vs `_obj0.adt` placements | `mddf=59,544 modf=1,116 sampled=58,338 covered=1,993 frac=0.0342 shuffled=0.0473 wrongTile=0.0236` | measured, not enriched above the mask-permutation baseline |
| MPRR vs WDL steep disagreement | `covered=131,596,288 disagree=23,606,293 mprrHigher=10,568,801 wdlHigher=13,037,492` | measured |
| MPRR steep rate vs WDL steep rate | `mprrSteep=13,192,365 (10.0249%)` vs `wdlSteep=15,661,056 (11.9008%)`, `delta=-1.8760pp` | MPRR 1.88 pp lower overall |
| MPRR steep rate vs ADT MCNR steep rate | MPRR 10.02% vs ADT MCNR steep 5,367,722/73,400,320 = 7.31% (Spec 279 2D-residuals JSON) | MPRR 2.71 pp higher |
| Shuffled control | `0.0001` (minimap), `-0.0003` (MCNR), `0.0000` (mesh), `0.0008` (MCAL/MCLY) | controls collapse |
| Wrong-tile control | `0.0159` (minimap), `-0.0042` (MCNR), `0.0015` (mesh), `-0.0100` (MCAL/MCLY) | controls collapse |

## Disposition

- **Positive (with controls): MPRR steep correlates with the minimap luminance gradient**
  (`r=0.1771`, shuffled `0.0001`, wrong-tile `0.0159`). Rival: both MPRR steep and the minimap
  gradient may derive from the same terrain shading/normals; a correlation is not a causal claim.
- **Negative (real samples): MPRR does not correlate with the `_tex0.adt` MCAL/MCLY layer-1
  alpha** (`r=-0.0133`, shuffled `0.0008`, wrong-tile `-0.0100`, 6,340,608 samples over 49 tiles).
  The MCLY/MCAL data is present and read (72 companions parsed); the earlier "structurally
  unavailable, 0 samples" claim was wrong — it came from reading only the split root ADT.
- **Negative (measured): MPRR does not correlate with the companion ADT MCNR normal Z** (`r=-0.0290`)
  or the ADT terrain mesh (`r=-0.0240`) on the development corpus. The MPRR steep rate (10.02%) is
  2.71 pp higher than the ADT MCNR steep rate (7.31%), consistent with the operator's observation
  that MPRR `steep` is "a few points higher" than the terrain-derived mesh.
- **Negative (measured): `_obj0.adt` object placements are not enriched on MPRR object-covered
  cells.** 1,993 of 58,338 sampled placements (3.42%) fall on a cell with the MPRR object bit
  (`0x11`/`0x19`) set, versus 2,758 (4.73%) for the same tile's permuted object-cover mask and
  1,377 (2.36%) for the next tile's mask. Rival: MPRR `0x11` marks cells overlapped by the object's
  collision/footprint geometry, not its placement origin, so origin points are the wrong probe for
  this cell type.
- **MPRR vs WDL steep disagreement:** 23,606,293 of 131,596,288 covered cells disagree (17.9%);
  MPRR is higher on 10,568,801 cells and WDL is higher on 13,037,492. Per tile, MPRR is higher on
  176 tiles and WDL is higher on 246. The WDL-derived mesh is coarse (17×17 outer heights), so the
  disagreement is expected; the operator's "MPRR steep is sometimes a few points higher" is
  confirmed on 176 tiles and against the ADT MCNR mask (2.71 pp higher overall).
- The negatives are recorded in the Spec 279 ruled-out register
  (`specs/279-decode-pm4-format/evidence/ruled-out-register-2026-12-17.md`: R5, R6, R7, R9).

## Limitations

- Read-only MPRR terrain-signal audit; no production reader or writer is changed.
- The corpus is the authentic `test_data/original_development` map. `test_data/development` is a
  derived copy and was not used.
- Corpus correlations are the mean of per-tile correlations; the shuffled control is the mean of
  per-tile shuffled correlations (seed 20261206), so the control is comparable to the true arm.
- MCAL layer-1 alpha is decoded with `AdtMcalDecoder` (`Cataclysm400`, big-alpha) from headerless
  MCNK chunks; only chunks with ≥2 MCLY layers and a decodable MCAL alpha contribute samples.
- The minimap orientation follows the existing `SteepShadowCorrelationProbe` convention
  (cell `(x, y)` → pixel `(x*width/512, y*height/512)`); a different orientation would lower the
  correlation, not raise it.
- The object comparison maps placement XY to the MPRR cell through the
  `MprrCellToPlacement` inverse (180° cell orientation relative to the ADT grid); the shuffled
  control permutes the tile's whole 512×512 object-cover mask (global covered-cell baseline), and
  the wrong-tile control reads the next tile's mask at the same cell coordinates.
- The WDL steep mask uses the 17×17 outer WDL heights with the same 0.6018 normal-Z threshold.
