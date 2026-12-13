# Spec 316 — MCCV lane on real 3.3.5 Northrend (operator directive)

**Date:** 2026-12-13 · **Scope:** real 3.3.5 `Northrend_20_20` + `ExteriorTest_30_25`,
MCCV harvest and transfer, A2 gate. **Status:** complete at source/evidence level.

## Operator directives applied

- **MCSH is not a signal we use.** Removed from `LkDefaultKinds`; new exports do not
  emit it. The registry entry stays for old archives.
- **Northrend / ExteriorTest are the MCCV test maps.** This run uses both.

## What changed

1. **MCCV is now harvested.** The exporter had no `mccv_rgb` emission at all, so every
   transfer reported `mccv=false`. Added `BuildMccv257` in
   [`DonorArchiveExportSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExportSupport.cs):
   each chunk's 580-byte BGRA MCCV is written into the tile-wide 257×257 RGB grid
   (outer vertices on even coordinates, inner on odd), matching the transfer's
   `SliceMccv`. `mccv_rgb` is now in the default kinds.
2. **Alpha grid resolution fixed.** The tile alpha grid is 256×256 (16×16 pixels per
   chunk), but the exporter and `LkAdtAlphaEncoder` indexed it with 64-pixel strides,
   which crashed on the first real MCAL tile. The exporter now downsamples each 64×64
   MCAL block 4× into the 256×256 grid; the encoder upsamples the 16×16 block back to
   64×64. This matches the project's established `alpha_256` convention.
3. **MCSH dropped** from the default harvest (operator directive).
4. **Robustness:** `BuildAlpha256` caps at four layer slots and skips short decoded
   blocks; the exporter prints the full exception (stack trace) on failure.

## Commands and results

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `donor-archive-export --client-root <3.3.5> --build-id 3_3_5 --maps Northrend,ExteriorTest --tiles 20_20,30_25 --kinds all --source mpq --workers 4` | 0 | `tiles=3`, `frames=4657`; `mccv_rgb 3`, `alpha_256 3`, `mcly_texture_ids 3`, `mddf 3`, `modf 3`, `mcvt/base_height/mcnr/liquid_* 768`; no `mcsh` |
| 2 | `v316_dataset.py build --archive …/archive --build-id 3_3_5 --frames …/export.d316 --apply` | 0 | `objects_written=4648`, `objects_failed=0`, `absent_recorded=9`; `mccv_rgb` in `signal_kinds` |
| 3 | `v316_dataset.py finalize --rev-id 01M9PR9W0DXV06ZHZ7CTM62P0N --apply` | 0 | `state=complete`, `objects_written=4648`, `objects_failed=0` |
| 4 | `v316_dataset.py verify --rev-id 01M9PR9W0DXV06ZHZ7CTM62P0N --no-source-reads` | 0 | `{"checked":4648,"failures":[],"ok":true,"source_reads":0}` |
| 5 | `donor-archive-transfer --archive …/archive --rev-id 01M9PR9W0DXV06ZHZ7CTM62P0N --map Northrend --tile 20_20 --out …/Northrend_20_20.adt` | 0 | `bytes=2696839`, `chunks=256`, **`mccv=true`**, `mcal=true`, `mcly_layers=true`, `liquid=true`, `placements=true`, `mddf=757`, `modf=1`, `texture_names=true`, `validation.valid=true` |
| 6 | `adt validate …/Northrend_20_20.adt` | 0 | `files=1 passed=1 FAILED=0`; `chunks=268 mcnk=256`; top-level `MVER MHDR MCIN MTEX MMDX MMID MWMO MWID MDDF MODF MH2O MTXF` |
| 7 | `donor-archive-export --client-root …/gate-root --build-id 3_3_5 --maps Northrend --tiles 20_20 --kinds all --source loose` | 0 | `frames=1551`; `mccv_rgb 1`, `alpha_256 1`, `mcly_texture_ids 1`, `mddf 1`, `modf 1` |
| 8 | `v316_dataset.py build --archive …/gate-archive --build-id 3_3_5 --frames …/gate-frames.d316 --apply` | 0 | `objects_written=1548`, `objects_failed=0`, `absent_recorded=3`; unavailable only `raw_adt` (`unsupported_kind`), `wdl_*` (`wdl_tile_missing`) |
| 9 | `v316_dataset.py finalize --rev-id 01M9PRF4YVGHBJXNW1QZ2T95BK --apply` | 0 | `state=complete`, `objects_written=1548`, `objects_failed=0` |
| 10 | `v316_dataset.py verify --rev-id 01M9PRF4YVGHBJXNW1QZ2T95BK --no-source-reads` | 0 | `{"checked":1548,"failures":[],"ok":true,"source_reads":0}` |
| 11 | `uv run pytest tests/v316 -q` | 0 | `114 passed in 59.41s` |
| 12 | `dotnet build WowViewer.slnx -c Debug -p:SkipUiReferenceCheck=true` | 0 | `Build succeeded. 0 Error(s)` |
| 13 | `dotnet test … --filter "FullyQualifiedName~LkAdtAlphaEncoder\|FullyQualifiedName~DonorArchiveReader"` | 0 | `Passed! Failed: 0, Passed: 10` |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| MCCV is harvested from a real 3.3.5 tile | #1 `mccv_rgb 3`; #2 `mccv_rgb` in `signal_kinds` |
| MCCV survives the transfer | #5 `mccv=true` on `Northrend_20_20` |
| Textures, alpha, placements and liquid survive too | #5 `mcal=true`, `mcly_layers=true`, `placements=true` (757 MDDF / 1 MODF), `liquid=true` |
| Rebuilt tile is structurally valid | #6 `passed=1 FAILED=0`, `mcnk=256` |
| Rebuilt tile passes the A2 gate | #7–#10: 1548 written, 0 failed, 3 absent-with-reason, `verify --no-source-reads` `ok:true` |
| MCSH is no longer harvested | #1 `by_kind` has no `mcsh` |
| No regression | #11 `114 passed`, #12 build 0 errors, #13 `10 passed` |

## Honest limits

- `mccv_rgb` is listed in `unavailable_signals` because one of the three exported tiles
  has no MCCV; the kind is present for the others. The per-kind reporting is coarser
  than per-tile presence.
- `alpha_256` is `mcal_missing` on one tile (single-layer terrain); the Northrend tile
  carries it.
- `raw_adt`/`raw_wdl`/`raw_wdt` remain `unsupported_kind` (raw custody is a later lane).
- No live viewer proof: this receipt proves structure, MCCV presence and gate
  compliance, not rendered appearance.
