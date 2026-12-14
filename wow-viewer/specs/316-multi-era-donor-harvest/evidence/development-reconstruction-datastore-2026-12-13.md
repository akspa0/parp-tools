# Receipt — development reconstruction from the datastore using the ledger's real donor matches

> **Superseded 2026-12-14 (whole-tile directive, dated note, original retained).** The operator
> rejected this output too: 18,469 chunk writes on a flat base are scattered patches ("cheese
> grater"), not coherent terrain. The sanctioned replacement is the whole-tile reconstruction
> receipt [`development-whole-tile-reconstruction-2026-12-13.md`](development-whole-tile-reconstruction-2026-12-13.md),
> which writes one complete donor ADT per target tile from the LK-era archive. Do **not** reuse
> `output/exports/donor-brush-matcher/development-reconstruction-datastore-full-2026-12-13/` as a
> base; start from `output/exports/world/maps/development`. This receipt stays as the record of the
> `brush-apply --from-datastore` experiment and its gate results.

**Date:** 2026-12-13 (bounded and full runs completed 2026-12-14 UTC).
**Scope:** add `brush-apply --from-datastore <archive> --rev-id <rev>` and rebuild the `development`
map from the ledger's 24,053 `unique` matches, resolving each donor mesh from the Spec 316 Zarr
archive instead of MPQ. This is a structural, real-data test only — **no visual, FPS, audio or
client-load claim**. The operator must open the output in the viewer to judge coherence.

## Why this supersedes the `--same-tile` output

`brush-fill --same-tile` resolved `absent` cells from the same coordinates of one donor map
(Kalimdor), ignoring the ledger's real donor assignments. The operator reported scattered squares
with no coherent terrain. This run uses `brush-apply` with the ledger's `unique` rows, each carrying
its own `DonorMap`, `DonorTile`, `DonorChunkX/Y`, `Transform`, `ZScale` and `ZOffset`. The earlier
receipt is marked superseded in place; it is not deleted.

## Inputs

| Item | Value |
|---|---|
| Archive | `wow-viewer/output/zarr/donor-archive` |
| Revision | `01M9QRGXMW9T126DWCSXC910ZB` (3.0.1.8303, 4,745 tiles, 7,379,809 objects, `source_reads 0`) |
| Ledger | `wow-viewer/output/exports/donor-brush-matcher/full-corpus-grouped/cell-matches-grouped.json` (382,976 rows; 24,053 `unique`, 43,784 `absent`, 79,606 `ambiguous`, 235,533 `flat`) |
| Base map | `wow-viewer/output/exports/world/maps/development` (1,496 ADTs + WDT + WDL) |
| Bounded output | `wow-viewer/output/exports/donor-brush-matcher/development-reconstruction-datastore-bounded-2026-12-13/` |
| Full output | `wow-viewer/output/exports/donor-brush-matcher/development-reconstruction-datastore-full-2026-12-13/` |
| Bounded tiles | `36_20,38_42,15_38,22_20,35_20,36_19,41_45,38_45,37_45,38_44,41_41,35_44` (12 tiles, 2,614 `unique` matches) |

## Files changed

| File | Change |
|---|---|
| `tools/inspect/WowViewer.Tool.Inspect/DonorBrushApplySupport.cs` | `--from-datastore`/`--rev-id` parsing (mutually exclusive with `--inventory`); datastore branch in `Run`; optional `validateCandidate` in `Execute` with per-cell named skips; `DatastoreMeshResolver` cache; report `source`/`archive`/`revId`/`resolutionSkipped`/`resolutionSkips`. MPQ branch unchanged. |
| `tools/inspect/WowViewer.Tool.Inspect/DonorBrushFillSupport.cs` | `ResolveArchiveMesh` refactored into shared `TryResolveArchiveMesh(archive, revId, candidate)` + two delegating overloads; named fail-closed reasons (`missing-mcvt`, `missing-base_height`, `non-finite-*`, `invalid-mesh`). Uses the candidate's real donor map. |
| `tests/WowViewer.Core.Tests/DonorBrushApplyDatastoreTests.cs` | New: 9 tests for parsing, shared mesh read, transform/Z map, named failures, cache, per-cell skip in `Execute`, and WDL preservation. |
| `tests/WowViewer.Core.Tests/DonorArchiveReaderTests.cs` | `WriteArray` made `internal static` for fixture reuse. |
| `specs/316-multi-era-donor-harvest/evidence/development-reconstruction-2026-12-13.md` | Dated superseded note added; original content retained. |
| `memory-bank/progress.md` | New newest-first entry. |

No `DonorArchiveReader` semantics or archive format change; no alpha→LK conversion; no new
`WorldScene`/`ViewerApp` members; no source file above ~2,000 lines.

## Commands and exit status

| Command | Exit | Result |
|---|---|---|
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug` | 0 | `Build succeeded. 0 Error(s)` |
| `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --filter "FullyQualifiedName~DonorBrush"` | 0 | `Passed! - Failed: 0, Passed: 43, Skipped: 0, Total: 43` |
| `uv run python -m pytest tests/v316 -q` (from `wow-viewer/data-harvester`) | 0 | `149 passed in 40.74s` |
| `dotnet <tool.dll> brush-apply --ledger <ledger> --base <base> --out <bounded> --accept-all --z-scale --from-datastore <archive> --rev-id 01M9QRGXMW9T126DWCSXC910ZB --tiles <12 tiles> --provenance <bounded>/provenance.csv` | 0 | `tiles=12 matches=2614 written=2604 skipped=10 conflicts=10 unresolved=0 resolutionSkipped=0` |
| `dotnet <tool.dll> adt validate <bounded>` | 0 | `files=12 passed=12 FAILED=0` |
| `dotnet <tool.dll> brush-apply --ledger <ledger> --base <base> --out <full> --accept-all --z-scale --from-datastore <archive> --rev-id 01M9QRGXMW9T126DWCSXC910ZB --provenance <full>/provenance.csv` | 0 | `tiles=1496 matches=24053 written=18469 skipped=5584 conflicts=5584 unresolved=0 resolutionSkipped=0` |
| `dotnet <tool.dll> adt validate <full>` | 0 | `files=1496 passed=1496 FAILED=0` |
| `dotnet build wow-viewer/WowViewer.slnx -c Debug` | 12 | **Blocked by the operator's running viewer** (`ParpToolsWoWViewer.exe` PID 35332) holding `WowViewer.Core*.dll` in `src/viewer/WoWViewer/bin/Debug/net10.0-windows/`. All 12 errors are `MSB3027`/`MSB3021` copy-lock errors; **0 `CS` compile errors**. The tool and test projects build with 0 errors. The viewer was not killed. |

`brush-apply` exit 0 is derived from `ok: true` in each report (`return ok ? 0 : 1`) and the absence
of a `gate failure` line in the console output.

## Measured counts

### Bounded (12 tiles)

| Metric | Value |
|---|---|
| Ledger rows in scope / matches built | 3,072 / 2,614 |
| Written / skipped (edge conflict) / conflicts | 2,604 / 10 / 10 |
| Unresolved / resolution-skipped (missing donor chunk) | 0 / 0 |
| Non-identity matches | 0 (these 12 tiles' `unique` matches are all identity) |
| Provenance rows | 2,604 |
| `validate` | `ok true`, 12/12, `failed 0` |
| `mcvt` | `ok true`, `nonFinite 0`, `innerZero 395`, `newInnerZero 0`, `wildSpans 194`, `spikeTiles 0` |
| `determinism` | `ok true`, 14/14 identical |
| Tile spans | 158.299–654.694 yd; 0 flat tiles |

### Full map (1,496 tiles)

| Metric | Value |
|---|---|
| Ledger rows / matches built | 382,976 / 24,053 |
| Written / skipped (edge conflict) / conflicts | 18,469 / 5,584 / 5,584 |
| Unresolved / resolution-skipped | 0 / 0 |
| Non-identity matches | 3,392 (`flipx 481`, `flipy 496`, `rot90 504`, `rot180 458`, `rot270 488`, `transpose 587`, `antitranspose 378`) |
| Tiles changed / copied byte-for-byte from base | 847 / 649 |
| Changed-tile spans | 5.786–1,512.030 yd; 0 flat tiles |
| Provenance rows | 18,469 |
| `validate` | `ok true`, 1,496/1,496, `failed 0` |
| `mcvt` | `ok true`, `nonFinite 0`, `innerZero 29,600`, `newInnerZero 0`, `wildSpans 6,933`, `spikeTiles 0` |
| `determinism` | `ok true`, 1,498/1,498 identical |

The 5,584 skips are the transfer's edge-conflict guard: a chunk whose shared edge vertices disagree
with an already-accepted neighbour is refused rather than written as a discontinuous patch. This is
the contiguity rule the operator asked for; the 18,469 written chunks are edge-consistent by
construction. No donor chunk was missing, so `resolutionSkipped 0` and no terrain was fabricated.

## WDL preservation

The full output's `development.wdl` is **byte-identical** to the base WDL:

```
base  SHA256 727b6a42f2d3a4ffe073f3b4858f64aaed79be3c16231c5ac5e84afec010afea
out   SHA256 727b6a42f2d3a4ffe073f3b4858f64aaed79be3c16231c5ac5e84afec010afea
```

Both are 1,718,852 bytes; `development.wdt` is 32,844 bytes in both. The ledger's matches were
selected on WDL anchors, so the regenerated overview grid reproduces the base WDL exactly — the
WDL was not thrown out. A regression test (`ApplyWritesWdlDerivedFromEditedTerrain`) asserts the
written WDL carries non-zero outer and inner heights.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| `brush-apply` resolves from the archive, not MPQ | Report `source: "datastore"`, `archive` and `revId` set; no `--inventory` accepted with `--from-datastore`; `Run` takes the datastore branch before `LoadInventory`/`MpqArchiveCatalog`. |
| Ledger's real donor matches are used | `matches 24,053` equals the ledger's `unique` count; provenance CSV has 18,469 rows with per-row donor map/tile/chunk/transform/Z map; 3,392 non-identity matches across all 7 D4 transforms. |
| Per-cell fail-closed, no fabrication | `resolutionSkipped 0` on real data (all donor chunks present); synthetic tests assert `missing-mcvt:` / `missing-base_height:` reasons and that `Execute` records the named reason and writes nothing for that cell. |
| Existing MPQ path unchanged | No-flag parse test asserts `FromDatastore null`, `RevId null`, default inventory; `Run`'s MPQ block is the original code verbatim. |
| Structurally valid output | Independent `adt validate`: bounded 12/12 and full 1,496/1,496 `FAILED=0`. |
| MCVT gate | Bounded and full: `nonFinite 0`, `spikeTiles 0`, `newInnerZero 0`; `wildSpans` reported (194 / 6,933) but not a gate failure. |
| Deterministic | 14/14 and 1,498/1,498 identical. |
| WDL retained | SHA-256 identical to base; regression test for non-zero WDL heights. |

## Boundaries

- No visual, FPS, audio, GPU or real-client claim. Coherence in the viewer is operator-owned.
- The 5,584 edge-conflict skips are reported, not hidden; filling them would require a different
  (whole-tile or block-contiguous) transfer contract and a dated amendment.
- The solution-level build is blocked by the operator's running viewer; this does not invalidate the
  tool/test project builds or the real runs, which used the freshly built tool DLL.
- Preferred delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` is not available in this
  harness (no model-pinning sub-agent tool). Primary-agent fallback used; no work was routed to Terra.
