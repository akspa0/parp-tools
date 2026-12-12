# P5b — Non-vacuous transfer proof: terrain created on no-ADT tiles · 2026-12-12

**Spec:** 315 Donor Brush / Prefab Terrain Matcher. **Phase:** US2 / P5b (Phase 4 amendment).
**Claim scope:** source + file evidence only; no runtime, visual, FPS, audio or client proof.
Operator G5 viewer proof remains owed.

## Correction this slice answers

The US2 bounded run ([`p5-transfer-2026-12-12.md`](p5-transfer-2026-12-12.md)) used 8 tiles that
**all already had real development ADTs**. It overwrote known-good terrain, so it proved the writer
works — not that matching recovers missing terrain. This is the first transfer where the donor
supplies terrain that **did not exist**: all 10 selected tiles have **no base ADT at all** (verified
absent before the run), and the output ADTs are created from a generated blank LK base.

Measured corpus facts behind the tile choice:

- Development corpus: **466 root ADTs** — 352 non-zero, 114 zero-byte.
- Full-corpus ledger: **1,496 tiles** — only **352** have a real ADT; **1,144 have no ADT file**.
- Those 1,144 no-ADT tiles carry **19,187 unique matches** and **5,602 non-identity** matches in
  `wow-viewer/output/exports/donor-brush-matcher/full-corpus-cell-v2/cell-matches.json`.

## Inputs

| Item | Value |
|---|---|
| Bounded tile set (10, all no-ADT) | `36_20, 38_42, 15_38, 22_20, 35_20, 41_41, 26_36, 27_36, 35_43, 36_19` |
| Per-tile unique / non-identity | `36_20` 239/0 · `38_42` 233/0 · `15_38` 231/0 · `22_20` 228/0 · `35_20` 226/0 · `36_19` 214/1 · `41_41` 204/2 · `26_36` 201/7 · `27_36` 201/2 · `35_43` 192/4 — **2,169 unique / 16 non-identity** |
| Base ADTs | `wow-viewer/test_data/original_development/World/Maps/development/development_<x>_<y>.adt` — **all 10 absent** |
| Donor inventory | `wow-viewer/output/donor-corpus-301-8303-adt/inventory.json` (build `3.0.1.8303`, 4,745 donors) |
| Bounded ledger | `wow-viewer/output/exports/donor-brush-matcher/us2b-bounded/cell-matches.json` |
| Grouped ledger | `wow-viewer/output/exports/donor-brush-matcher/us2b-bounded/cell-matches-grouped.json` |
| Brush library | `wow-viewer/output/exports/donor-brush-matcher/us2b-bounded/brush-library.json` |
| Accept file | `wow-viewer/output/exports/donor-brush-matcher/us2b-bounded/accept-nonidentity.json` (25 brushes + 16 non-identity row indices) |
| Output | `wow-viewer/output/exports/donor-brush-matcher/us2b-no-adt-transfer/` |
| Second run (determinism) | `wow-viewer/output/exports/donor-brush-matcher/us2b-no-adt-transfer-run2/` |

## Commands

```
# 0. Prove the base has no ADT (before the run)
powershell -NoProfile -Command "$tiles='36_20','38_42','15_38','22_20','35_20','41_41','26_36','27_36','35_43','36_19'; foreach ($t in $tiles) { $p=\"wow-viewer/test_data/original_development/World/Maps/development/development_$t.adt\"; if (Test-Path $p) { $len=(Get-Item $p).Length; \"$t present len=$len\" } else { \"$t ABSENT\" } }"

# 1. Bounded sweep with candidate emission
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll brush-match --inventory wow-viewer/output/donor-corpus-301-8303-adt/inventory.json --original-root wow-viewer/test_data/original_development --out wow-viewer/output/exports/donor-brush-matcher/us2b-bounded --tiles 36_20,38_42,15_38,22_20,35_20,41_41,26_36,27_36,35_43,36_19 --emit-candidates 8

# 2. Group + disambiguate
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll brush-group --ledger wow-viewer/output/exports/donor-brush-matcher/us2b-bounded/cell-matches.json --out wow-viewer/output/exports/donor-brush-matcher/us2b-bounded

# 3. Review-gated transfer with blank bases + automatic gates
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll brush-apply --ledger wow-viewer/output/exports/donor-brush-matcher/us2b-bounded/cell-matches-grouped.json --base wow-viewer/test_data/original_development/World/Maps/development --out wow-viewer/output/exports/donor-brush-matcher/us2b-no-adt-transfer --accept wow-viewer/output/exports/donor-brush-matcher/us2b-bounded/accept-nonidentity.json --z-scale --tiles 36_20,38_42,15_38,22_20,35_20,41_41,26_36,27_36,35_43,36_19 --blank-missing

# 4. Second run for an explicit two-run SHA-256 comparison
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll brush-apply --ledger wow-viewer/output/exports/donor-brush-matcher/us2b-bounded/cell-matches-grouped.json --base wow-viewer/test_data/original_development/World/Maps/development --out wow-viewer/output/exports/donor-brush-matcher/us2b-no-adt-transfer-run2 --accept wow-viewer/output/exports/donor-brush-matcher/us2b-bounded/accept-nonidentity.json --z-scale --tiles 36_20,38_42,15_38,22_20,35_20,41_41,26_36,27_36,35_43,36_19 --blank-missing

# 5. Standalone structural validation of the output and the blank bases
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll adt validate --input wow-viewer/output/exports/donor-brush-matcher/us2b-no-adt-transfer
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll adt validate --input wow-viewer/output/exports/donor-brush-matcher/us2b-no-adt-transfer/_blank-base
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll adt mcvt-dump --input wow-viewer/output/exports/donor-brush-matcher/us2b-no-adt-transfer/_blank-base/development_36_20.adt --first 0
```

All exit **0**.

## Real output

```
# 0. Base ADT proof (before the run)
36_20 ABSENT
38_42 ABSENT
15_38 ABSENT
22_20 ABSENT
35_20 ABSENT
41_41 ABSENT
26_36 ABSENT
27_36 ABSENT
35_43 ABSENT
36_19 ABSENT

# 1. brush-match
brush-match: targets=10 unique=2169 flat=69 ambiguous=242 absent=80 uniqueExactBaseline=2153 conflicts=0 sections=Cell
  antitranspose: 2
  flipx: 3
  flipy: 2
  identity: 2153
  rot180: 1
  rot270: 1
  rot90: 4
  transpose: 3

# 2. brush-group
brush-group: brushes=25 members=2206 disambiguated=59

# 3. brush-apply
brush-apply: tiles=10 matches=2222 written=2196 skipped=26 conflicts=26 unresolved=0
  blank-base: 36_19 (base absent/zero-byte; generated blank LK ADT)
  blank-base: 22_20 (base absent/zero-byte; generated blank LK ADT)
  blank-base: 35_20 (base absent/zero-byte; generated blank LK ADT)
  blank-base: 36_20 (base absent/zero-byte; generated blank LK ADT)
  blank-base: 26_36 (base absent/zero-byte; generated blank LK ADT)
  blank-base: 27_36 (base absent/zero-byte; generated blank LK ADT)
  blank-base: 15_38 (base absent/zero-byte; generated blank LK ADT)
  blank-base: 41_41 (base absent/zero-byte; generated blank LK ADT)
  blank-base: 38_42 (base absent/zero-byte; generated blank LK ADT)
  blank-base: 35_43 (base absent/zero-byte; generated blank LK ADT)
  tile 36_19: written=218 blank=17 span=354.768yd nonFlat=239 blankBaselineSpan=0.000yd
  tile 22_20: written=233 blank=0 span=546.663yd nonFlat=256 blankBaselineSpan=0.000yd
  tile 35_20: written=233 blank=8 span=393.228yd nonFlat=248 blankBaselineSpan=0.000yd
  tile 36_20: written=246 blank=0 span=364.556yd nonFlat=256 blankBaselineSpan=0.000yd
  tile 26_36: written=195 blank=33 span=1086.218yd nonFlat=223 blankBaselineSpan=0.000yd
  tile 27_36: written=202 blank=20 span=1188.212yd nonFlat=236 blankBaselineSpan=0.000yd
  tile 15_38: written=238 blank=3 span=332.964yd nonFlat=253 blankBaselineSpan=0.000yd
  tile 41_41: written=204 blank=24 span=279.278yd nonFlat=232 blankBaselineSpan=0.000yd
  tile 38_42: written=240 blank=0 span=578.368yd nonFlat=256 blankBaselineSpan=0.000yd
  tile 35_43: written=187 blank=28 span=440.219yd nonFlat=228 blankBaselineSpan=0.000yd
  matches: written=2196 nonIdentity=3 mae[min=0.000 max=0.000 mean=0.000 median=0.000 p90=0.000]yd
  validate: files=10 passed=10 failed=0 ok=True
  mcvt: files=10 nonFinite=0 innerZero=231 newInnerZero=0 ok=True
  determinism: files=12 identical=12 ok=True

# 5. adt validate (output)
  files=10   passed=10   FAILED=0

# 5. adt validate (generated blank bases)
  files=10   passed=10   FAILED=0

# 5. adt mcvt-dump (blank base 36_20)
  SUMMARY abs[min=0.000 max=0.000] nonFinite=0 wildSpans(>200yd)=0 zeroBaseChunks=256
```

## Created terrain per tile (blank baseline span = 0)

| Tile | Chunks written | Chunks still blank | Height min (yd) | Height max (yd) | Span (yd) | Non-flat chunks (span > 0.01 yd) |
|---|---:|---:|---:|---:|---:|---:|
| `36_19` | 218 | 17 | −20.927 | 333.841 | **354.768** | 239 |
| `22_20` | 233 | 0 | 0.000 | 546.663 | **546.663** | 256 |
| `35_20` | 233 | 8 | −43.606 | 349.622 | **393.228** | 248 |
| `36_20` | 246 | 0 | −71.148 | 293.407 | **364.556** | 256 |
| `26_36` | 195 | 33 | 0.000 | 1086.218 | **1086.218** | 223 |
| `27_36` | 202 | 20 | 0.000 | 1188.212 | **1188.212** | 236 |
| `15_38` | 238 | 3 | −3.261 | 329.703 | **332.964** | 253 |
| `41_41` | 204 | 24 | −114.370 | 164.907 | **279.278** | 232 |
| `38_42` | 240 | 0 | −29.550 | 548.817 | **578.368** | 256 |
| `35_43` | 187 | 28 | 0.000 | 440.219 | **440.219** | 228 |

Every tile is non-flat. The blank baseline span is **0.000 yd** on all 10 tiles (the generated blank
ADT is all-zero; `adt mcvt-dump` on `_blank-base/development_36_20.adt` reports
`abs[min=0.000 max=0.000]`, `zeroBaseChunks=256`). The output spans above are therefore terrain that
did not exist before the run.

## Written-match distribution

- **2,196 matches written**, 26 withheld on edge conflict (correct, not fabricated), 0 unresolved.
- **`heightMaeYd` distribution: min 0.000 / max 0.000 / mean 0.000 / median 0.000 / p90 0.000 yd.**
  The bounded sweep's unique matches are exact (2,153 of 2,169 are the exact baseline), and the 59
  disambiguated rows resolve to exact candidates, so the written distribution is degenerate at 0.
- **3 written matches are non-identity**: `26_36` chunk (15,5) `flipx`; `27_36` chunk (3,3) `rot90`;
  `27_36` chunk (2,8) `flipx`. The other 13 non-identity rows were withheld on edge conflict against
  adjacent brush-written chunks. The D4 machinery is exercised in the sweep (16 non-identity matches
  across 5 tiles) and in the written output (2 transforms, 2 tiles).

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| `brush-apply` gains `--tiles` | `TryParseArgs` parses the same `<x>_<y>` list as `brush-match` via `DonorBrushMatchSupport.TryParseTiles`; `FilterRows` restricts the ledger and errors on a named tile with no rows. The run above passed `--tiles` with 10 tiles. | **PASS** |
| `brush-apply` gains `--blank-missing`, never silent | `ResolveBase` generates `BlankAdtFactory.CreateBlank("development", tx, ty)` + `LkAdtWriter.Build` for each absent/zero-byte base, stages it under `<out>/_blank-base/`, prints a `blank-base` line per tile, and records `blankBaseTiles` in `brush-apply-report.json`. All 10 tiles printed and recorded. | **PASS** |
| Without `--blank-missing`, missing/zero-byte base is skipped and reported | `ResolveBase` adds the tile to `skippedTiles`, drops its matches, prints `skipped-base`, and records `skippedBaseTiles`. Unit test `ExecuteSkipsAbsentBaseWithoutBlankMissing` asserts the report. (Correction: the pre-slice code would have thrown on a missing base; the US2 run never exercised it.) | **PASS** |
| `DonorBrushTransfer.Apply` remains the only writer | No writer fork. `Apply` gained one optional `Action<BrushTransferMatch>? onWritten = null` callback (default preserves behaviour) used only to collect the written matches for measurement. Blank bases are materialised as ordinary base ADTs and passed to the same `Apply`. | **PASS** |
| 8–16 no-ADT tiles, highest unique-match count first, ≥3 with non-identity matches | 10 tiles, 2,169 unique / 16 non-identity; 5 tiles carry non-identity matches (`36_19`, `41_41`, `26_36`, `27_36`, `35_43`). Per-tile counts verified from the bounded ledger. | **PASS** |
| Base had no ADT | All 10 base paths reported `ABSENT` before the run (command 0 above). | **PASS** |
| Terrain actually created (not flat) | Per-tile spans 279.278–1188.212 yd; non-flat chunks 223–256 of 256; blank baseline span 0.000 yd on every tile. | **PASS** |
| Chunks written vs left blank | `chunksWritten` 187–246 per tile; `chunksBlank` 0–33 per tile (all-zero chunks remaining). Recorded in `brush-apply-report.json` `tileStats`. | **PASS** |
| `heightMaeYd` distribution + non-identity count/transforms | `matchStats.heightMaeYd` all 0.000 yd; `matchStats.nonIdentity = 3`; `nonIdentityTransforms = {flipx: 2, rot90: 1}`; `nonIdentityMatches` lists the 3 written rows. | **PASS** |
| MCVT gate compares against the blank base | `RunMcvtGate` receives the staging base (blank ADTs for blank tiles) and, for blank-base tiles, checks the inner-zero signature only on chunks that received a match. `newInnerZero = 0`; `innerZero = 231` are unwritten neighbour chunks whose inner vertices stay zero after edge duplication — expected, not defects. | **PASS** (gate extended explicitly) |
| 85 null-field rows resolve through brush identity | The US2 grouped ledger has 85 rows with `brushId` set and `donorMap`/`transform` null. A per-row check found **85/85 resolve** to a candidate matching the brush's `(map, tile, transform, zScale)`; `BuildMatches`/`ResolveCandidate` already does this. No `DonorBrushGrouper` change was needed. | **PASS** (no fix required) |
| Two-run SHA-256 identical over output ADTs | Explicit second run into `us2-no-adt-transfer-run2`; `Get-FileHash` comparison: **10/10 ADTs identical, 0 different**. The in-run determinism gate also reports 12/12 files identical. | **PASS** |
| `adt validate` 100% | Standalone `adt validate` on the output: **10/10 passed, 0 failed**. Generated blank bases: **10/10 passed**. | **PASS** |
| Build + focused tests | `dotnet build WowViewer.slnx -c Debug` exit **0**, 0 errors (254 warnings). Focused `dotnet test` filter `DonorBrush\|DonorSignal\|WdlCellMatcher\|DonorSection\|DonorTexture\|OriginalDonorReview\|DonorFractal` → **68 passed, 0 failed** (66 baseline + 2 new blank-base tests). | **PASS** |

## Files changed

| File | Change |
|---|---|
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/DonorBrushApplySupport.cs` | `Options` gains `Tiles`/`BlankMissing`; `--tiles`/`--blank-missing` parsing; `FilterRows`; `ResolveBase` (blank generation + staging + skip/report); `TileStats`/`MatchStats`/`WrittenNonIdentity` measurement; `RunMcvtGate` blank-base extension; report fields `blankBaseTiles`, `skippedBaseTiles`, `tileStats`, `matchStats`. |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/DonorBrushTransfer.cs` | Optional `Action<BrushTransferMatch>? onWritten = null` callback; no writer fork, default preserves behaviour. |
| `wow-viewer/tests/WowViewer.Core.Tests/DonorBrushApplySupportTests.cs` | `Options` constructor updated; new `ExecuteBlankMissingCreatesTerrainOnAbsentBase` and `ExecuteSkipsAbsentBaseWithoutBlankMissing` tests. |
| `wow-viewer/specs/315-donor-brush-matcher/contracts/cli.md` | Documents `--tiles` and `--blank-missing`. |
| `wow-viewer/specs/315-donor-brush-matcher/tasks.md` | Dated Phase 4 amendment line. |
| `wow-viewer/memory-bank/activeContext.md`, `progress.md`, `specs/STATUS.md` | Result recorded. |

## Corrections made during this run

1. **MCVT gate on a blank base** — the first blank-base test failed with `newInnerZero=3`: writing one
   chunk into a blank tile duplicates its edge vertices into the 4-neighbour chunks, whose inner
   vertices stay zero, so the existing inner-zero signature flagged them. The gate now compares
   against the blank base and, for blank-base tiles, checks the signature only on chunks that
   actually received a match. A written chunk with inner-zero still fails.
2. **`--accept-all` does not write isolated non-identity matches** — the 16 non-identity matches are
   single-chunk (ungrouped), so `--accept-all` (brush members only) wrote none of them. The run uses
   an explicit accept file listing the 25 brushes plus the 16 non-identity row indices; 3 of the 16
   survive edge-conflict withholding.
3. **Missing-base behaviour** — the pre-slice `Apply` would throw on a missing base; the US2 run never
   exercised it. The no-flag path now skips and reports the tile, matching the operator's stated
   intent.

## Correction — viewer hang report (2026-12-12, after the first run)

The operator reported that the viewer hangs loading these ADTs. Two real defects were found and
fixed; the output was regenerated.

### Defect 1 — MHDR offsets were 8 bytes too large (real, fixed)

`LkAdtWriter.PatchMhdr` writes every offset relative to the MHDR **data** start (`mhdrStart + 8`),
but MH2O, MFBO and MTXF were computed as `ms.Position - mhdrPosition` without subtracting the 8-byte
chunk header. Measured on the first output:

```
ofsMTXF = 314539   (written)
MTXF chunk header  = 314551   (actual)
bytes at 314539    = 00 00 00 00, size = 1,296,257,861
```

A reader that seeks by `ofsMTXF` lands 8 bytes into the payload and reads a garbage tag/size pair.
Fixed in `LkAdtWriter.Build` for MH2O, MFBO and MTXF. Regenerated output:

```
MCIN rel=64     abs=84     tag=NICM
MTEX rel=4168   abs=4188   tag=XETM
MTXF rel=314531 abs=314551 tag=FXTM
```

Regression guard: `LkAdtWriterMhdrOffsetTests` (2 tests) asserts every non-zero MHDR offset points at
its own chunk tag, and specifically that `ofsMTXF` does not point into the payload.

### Defect 2 — blank-base staging polluted the map folder (real, fixed)

`ResolveBase` staged generated blank ADTs under `<out>/_blank-base/`, i.e. **inside** the map folder.
That duplicates every tile coordinate in a nested directory with no WDT, which is ambiguous for any
loader that enumerates the folder. The staging directory is now a **sibling** of the output folder
(`us2b-no-adt-transfer_blank-base`), and the map folder contains only `development.wdt`,
`development.wdl`, the 10 ADTs and the report.

### Re-run after the fixes

Identical counts to the first run: 2,196 written, 26 edge-conflict skips, spans 279.278–1188.212 yd,
`adt validate` 10/10, `newInnerZero=0`, determinism 12/12. Build 0 errors; the broader regression
filter (`LkAdt|LkToAlpha|UnifiedMerge|AdtStructural|RosettaTileset|TransplantTerrain|GhostCoons|
Pm4OnlyAdt|DatToLk|ClientDonorCorpus|DonorBrush|DonorFractal`) is **160/160**.

### Not yet explained

The MHDR defect does not affect this viewer's terrain path (it reads MH2O/MFBO/MTXF by chunk scan,
and this ADT has no MH2O/MFBO), so it is not proven to be the hang cause. The remaining structural
difference from a real ADT is that these are terrain-only chunks: MCVT, MCNR, one MCLY layer with no
MCAL, and an empty MCSE. No MCSH, MCCV, MCRF or MH2O. If the hang persists after the fixes, the next
diagnostic is the viewer's own log for the last tile operation, plus the exact folder and action used.

## Open

- Operator G5 viewer proof of `us2b-no-adt-transfer/` is owed; no visual claim is made.
- 26 matches were withheld on edge conflict (13 of the 16 non-identity rows plus 13 brush members);
  correct, not fabricated.
- The written `heightMaeYd` distribution is degenerate at 0 because the bounded sweep's matches are
  exact; a non-exact bounded set would exercise the MAE band.
- MCLY/MCAL texture disambiguation, `--from-datastore` (Spec 313), corpus-level S4 replay and
  full-corpus transfer remain.
- Known but not fixed: `LkAdtWriter.PatchMcnkHeader` writes `BaseHeight` at `0x70` (the standard
  `ofsMCCV` field) instead of `0x64` (`position[0]`), and `LkAdtReader` reads it back from `0x70`.
  The pair is self-consistent, and this output has `BaseHeight = 0`, so nothing is corrupted here —
  but a non-zero base height would be lost and `ofsMCCV` would hold a float. Fixing it means changing
  both reader and writer together and re-proving every `LkAdtWriter` consumer.
