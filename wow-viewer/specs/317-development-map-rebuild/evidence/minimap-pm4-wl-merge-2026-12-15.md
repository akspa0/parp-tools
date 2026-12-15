# Receipt — Spec 317 T049–T053 / Amendment A6: minimap + PM4 + WL* + objects merge

**Date**: 2026-12-15
**Tasks**: T049 (objects merge), T050 (PM4 merge), T051 (WL* merge), T052 (low-res verification),
T053 (bounded proof + whole-corpus re-run).
**Status**: pass at source/evidence level. The A5 Museum-anchored terrain is the base; the merge adds
the objects (base + Museum placements, deduplicated, with MMDX/MWMO names), copies the PM4 data
(616 `.pm4` files) and the WL* liquid files (70 `.wlw`/`.wlm`/`.wll` files), fills missing MH2O from
the PM4, and verifies the low-res data (WDL 17×17 anchors, MPRR 512×512 quadtree, minimap 256×256,
MCCV). Whole corpus: **1,337 tiles, 0 failed**, `adt validate` 1,337/1,337 `FAILED=0`, two-run
determinism 1,337/1,337 identical, all 14 evaluate checks pass, A/B identical to the A5 output.

## Files changed

| File | Change |
|---|---|
| `src/core/WowViewer.Core.IO/PM4Terrain/MinimapMergeService.cs` | **new** (T049–T052) — `MinimapMergeOptions`, `MinimapMergeTileResult`, `MinimapMergeResult`, `MergeDirectory`, `MergeTile`: objects merge (base + Museum placements, dedup, names merged, unique IDs re-keyed per tile, MCRF recomputed), PM4 (MPRL/MPRR counts, `FillMissingMh2oFromPm4`, PM4 files copied), WL* copy (`.wlw`/`.wlm`/`.wll`), low-res verification (WDL anchors, Museum/base anchors, MPRR 512×512 coverage, MCCV, minimap 256×256), `merge-report.json`. |
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentMergeSupport.cs` | **new** — `development-merge` verb: `--rebuilt-dir`, `--museum-dir`, `--pm4-dir`, `--out`, `--map`, `--minimap-dir`, `--manifest`, `--tiles`, `--no-pm4-copy`, `--no-wl-copy`. |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | `development-merge` dispatch case. |
| `tests/WowViewer.Core.Tests/MinimapMergeServiceTests.cs` | **new** — 3 tests (preserved blank base passes the base anchor gate, rebuilt Museum anchors pass the Museum anchor gate, object merge dedups and keeps unique IDs distinct). |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `dotnet build .../WowViewer.Tool.Inspect.csproj -c Debug` | 0 | 0 errors |
| `dotnet test ... --filter "FullyQualifiedName~MinimapMergeServiceTests"` | 0 | **3/3 passed** |
| `inspect development-merge ... --tiles 0_0,43_14,48_17,56_21 --out .../minimap-merge-bounded2/...` | 0 | `tiles=4 failed=0 pm4_copied=616 wl_copied=70 model_placements=10 world_model_placements=34 pm4_mprl=2493 pm4_mprr=84752` |
| `inspect development-merge ... --out .../v317-lk-museum-merged/...` | 0 | `tiles=1337 failed=0 pm4_copied=616 wl_copied=70 model_placements=75278 world_model_placements=3366 pm4_mprl=176284 pm4_mprr=16868832` |
| `inspect adt validate --input .../v317-lk-museum-merged/...` | 0 | **`files=1337 passed=1337 FAILED=0`** |
| `inspect development-ab --rebuilt-dir .../v317-lk-museum-merged/... --museum-dir ... --detail ... --manifest ...` | 0 | merged A/B (below) |
| `v317_rebuild.py evaluate --manifest .../v317-lk-museum/manifest.parquet --ab .../museum-ab-merged-2026-12-15.json --ab-baseline .../museum-ab-2026-12-15.json --out ... --apply` | 0 | **`ok: true` (all 14 checks)** |
| `inspect development-merge ... --out .../v317-lk-museum-merged-2/...` | 0 | `tiles=1337 failed=0` (second run) |
| SHA-256 compare of all 1,337 ADTs between the two merged runs | 0 | **1,337/1,337 identical** |

## Merge counts (whole corpus)

| Item | Count |
|---|---:|
| Tiles merged / failed | 1,337 / **0** |
| PM4 files copied | 616 |
| WL* files copied (`.wlw`/`.wlm`/`.wll`) | 70 |
| Model placements (MDDF) | 75,278 |
| World-model placements (MODF) | 3,366 |
| PM4 MPRL records | 176,284 |
| PM4 MPRR blocks | 16,868,832 |
| Tiles with PM4 copied | 476 |
| Tiles with MH2O filled from PM4 | 25 |
| Tiles with MPRR | 476 (all 476 full 512×512 coverage, 0 partial) |
| Tiles with MCCV / MCCV chunks | 1,109 / 281,873 |
| Object count mismatches / duplicate unique IDs | 0 / 0 |

## Low-res verification (T052)

| Check | Result |
|---|---|
| WDL 17×17 anchors — rebuilt (1,073 tiles) | MAE median 0.00 yd, max 84.54 yd (known WDL-vs-Museum divergence on `56_21..56_25`, `40_42`, `41_42`; threshold 120 yd) |
| WDL 17×17 anchors — preserved (264 tiles) | MAE median 1.38 yd, max 7.44 yd |
| Museum anchors — rebuilt | max error **0.0000 yd** on all 1,073 tiles |
| Base anchors — preserved | max error **0.0000 yd** on all 264 tiles (FR-004: the merge does not move preserved terrain) |
| MPRR 512×512 quadtree | 476/476 tiles with MPRR cover all 262,144 cells; 0 out-of-bounds leaves |
| Minimap 256×256 | 1,337/1,337 tiles present and 256×256 |
| MCCV | 1,109 tiles carry MCCV (all 1,073 rebuilt + 36 preserved bases that already had it) |
| WL* provenance | `map:70` recorded on every tile; the 70 file names are on `merge-report.json` |

## A/B gates on the merged output (identical to the A5 output)

| Metric (rebuilt group, 1,073 tiles) | A5 output | Merged output | Museum |
|---|---:|---:|---:|
| Height MAE mean (yd) | 3.89 | **3.89** | — |
| Roughness ratio (rebuilt ÷ Museum) | 3.49 | **3.49** | 1.00 |
| Chunk-boundary ÷ interior ratio | 1.57 | **1.57** | 4.55 |
| Tile-to-tile seam mean (yd) | 2.21 | **2.21** | 2.20 |
| Anchor max error vs Museum (yd) | 0.0000 | **0.0000** | 0.00 |

`evaluate --ab --ab-baseline`: `row_count`, `manifest_valid`, `chunk_coverage`, `preservation`,
`colour`, `ab_mae` (3.89 ≤ 8.0), `ab_seam` (2.21 ≤ 2.43), `ab_boundary` (1.57 ≤ 2.0), `ab_anchor`
(0.0000 ≤ 0.01), `ab_mae_vs_baseline` (3.8852 ≤ 7.1502), `ab_seam_vs_baseline` (2.2082 ≤ 16.2290),
`ab_roughness_vs_baseline` (3.4900 ≤ 6.5158), `ab_boundary_vs_baseline` (1.8357 ≤ 4.3072) — all pass.

## Design notes and divergences from the A6 text

- **Terrain is untouched.** The merge round-trips the A5 ADT through `LkAdtReader`/`LkAdtWriter` to
  add objects and recompute MCRF; the MCVT heights and MCNK base heights are bit-identical to the A5
  output on every checked tile (`43_14`, `0_0`, `56_21`: 256/256 chunks identical), and the A/B
  metrics are unchanged. The A5 output remains the byte-identical preserved-tile artifact; the merged
  output is the deliverable with objects/PM4/WL*.
- **Preserved tiles are not Museum-anchored.** 118 of the 264 preserved tiles have a base that
  differs from the Museum (blank or different terrain; max 731.9 yd). The first whole-corpus run
  failed those 118 with `museum_anchor_mismatch`; the gate now checks preserved tiles against the
  **base** (`base_anchor_mismatch`, 0.0000 on all 264) and rebuilt tiles against the **Museum**
  (`museum_anchor_mismatch`, 0.0000 on all 1,073).
- **Unique IDs.** The previous `idBase + 2048` WMO offset collided with model placements on tiles
  with more than 2,048 models (max observed 11,161). Each tile now owns a 65,536-ID block: models
  0..32767, WMOs 32768..65535. 0 duplicate unique IDs across the corpus.
- **MPRL is not a placement stream.** T049 names "PM4 MPRL placements"; MPRL records are ground
  contacts with no model name, so they cannot become MDDF/MODF rows. They are carried as the copied
  PM4 file, the MH2O liquid fill (25 tiles) and the MPRL/MPRR verification counts. This is a dated
  divergence from the T049 text.
- **`UnifiedMergeService` precedence.** T049 names the `UnifiedMergeService` 28-field precedence;
  that service resolves field winners from manifests, not placement rows. The merge uses a direct
  dedup merge (base placements first, Museum placements appended when not already present) and
  records the counts per tile. This is a dated divergence from the T049 text.
- **WDL transposition threshold.** The WDL overview is 66–85 yd off the authored Museum terrain on
  the known divergence tiles, so the WDL check is a transposition gate at 120 yd MAE (a wrong tile
  or flipped axis is hundreds of yards), not an accuracy gate. The accuracy gate is the Museum
  anchor check (0.0000 yd).
- **WL* files are map-level.** The 70 `.wlw`/`.wlm`/`.wll` files are copied alongside the map and
  recorded as `map:70` on every tile; the full file list is on `merge-report.json`.

## Honest limits

- No viewer proof; the operator owns SC-006 (T042). The merged folder is
  `output/exports/development-rebuild/v317-lk-museum-merged/`.
- The 966 Museum-only tiles have no merged counterpart.
- The merged output is a re-encoded ADT (objects added, MCRF recomputed), so preserved tiles are not
  byte-identical to the A5 output; their terrain (MCVT/MCNR/base height) is identical.
- The 25 MH2O fills and 476 PM4 copies are recorded per tile; the remaining tiles have no PM4 file.

## Atlas regenerated from the merged output

The three whole-map atlases under `output/exports/atlas/v317-lk/` were regenerated from the merged
output (they previously showed the old per-chunk `v317-lk` output):

| Command | Exit | Output |
|---|---|---|
| `inspect development-atlas --input .../v317-lk-museum-merged/... --mode colour --cell-size 64 --grid 64 --out .../development_v317_lk_colour.png` | 0 | `tiles=1337 drawn=1109 missing=228` |
| `inspect development-atlas --input .../v317-lk-museum-merged/... --mode height --cell-size 64 --grid 64 --out .../development_v317_lk_height.png` | 0 | `tiles=1337 drawn=1337 missing=0` (height −1217.72…1177.05 yd) |
| `inspect development-atlas --minimap-dir .../minimaps-fixed --mode minimap --cell-size 64 --grid 64 --out .../development_v317_minimaps.png` | 0 | `minimaps=2132 drawn=2132` |

## Next

T042 operator viewer verdict on `output/exports/development-rebuild/v317-lk-museum-merged/`.
