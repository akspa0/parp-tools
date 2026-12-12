# Full-corpus transform-aware sweep (S2) · 2026-12-12

**Spec:** 315 Donor Brush / Prefab Terrain Matcher. **Phase:** P1 / T014. **Claim scope:** source + ledger evidence only; no runtime, visual or client proof.

## Inputs

| Item | Value |
|---|---|
| Donor inventory | `wow-viewer/output/donor-corpus-301-8303-adt/inventory.json` — build `3.0.1.8303`, 4,745 donors, fingerprint `43D323C3EEA38C89F5B3B3E0B00D17B48DB1FA929EF7CF424182E2D4A34A44CC`, 0 failures |
| Client root (runtime config, from inventory metadata) | `H:\CLIENTS\Wrath\3.X_Pre-Release_Windows_enUS_3.0.1.8303\World of Warcraft` |
| Target WDL | `wow-viewer/test_data/original_development/World/Maps/development/development.wdl` — 1,496 tiles |
| Granularity | `cell` (whole WDL cell, 4 corners + center) |
| Texture weight | `0.25` default; MCLY/MCAL decoding is a later slice, so `textureScore` is `null` and `rankScore` is the height term only |

## Commands

```
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll brush-match --inventory wow-viewer/output/donor-corpus-301-8303-adt/inventory.json --original-root wow-viewer/test_data/original_development --out wow-viewer/output/exports/donor-brush-matcher/full-corpus-cell-v2
dotnet wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll brush-match --inventory wow-viewer/output/donor-corpus-301-8303-adt/inventory.json --original-root wow-viewer/test_data/original_development --out wow-viewer/output/exports/donor-brush-matcher/full-corpus-cell-v2-run2
```

Both exit **0**.

## Real output

```
brush-match: targets=1496 unique=24053 flat=235533 ambiguous=79606 absent=43784 uniqueExactBaseline=18744 conflicts=0 sections=Cell
  antitranspose: 929
  flipx: 1111
  flipy: 1191
  identity: 16135
  rot180: 1066
  rot270: 1167
  rot90: 1145
  transpose: 1309
  t014aBaselineUniqueMain: 17711
```

Counts partition the 383,296 target cells: 24,053 + 235,533 + 79,606 + 43,784 = **383,296**.

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| S2 — unique matches increase vs T014a baseline (17,711 main) with per-transform counts | Extended sweep unique **24,053** = **1.36×** the 17,711 baseline (+6,342). Exact-only baseline on the same 1,496-tile set is **18,744**; the extended lane adds **5,309** unique matches. Non-identity unique matches total **7,918** (24,053 − 16,135 identity), all reported per transform above. | **PASS** |
| Ledger validates against `data-model.md` `CellMatch` field rules | `cell-matches.json` rows carry `target`, `chunkX/Y`, `donorMap`, `donorTile`, `donorChunkX/Y`, `transform`, `zScale`, `zOffset`, `heightMaeYd`, `textureScore`, `rankScore`, `status`, `evidence{targetAnchors,residual,candidateCount,exactCount}`. `unique` rows carry finite `heightMaeYd`, `zScale`, `zOffset`; ambiguous/flat/absent rows carry no donor payload. | **PASS** |
| Two runs byte-identical | `cell-matches.json` SHA-256 `D5078ED37E70A69714552B51254007828ECCF3FB727488DA3A6375C695087199` on both runs; `transform-histogram.json` SHA-256 `2043EE605A263CEACB609ABCF899B464CBFE2C48A7071C727AD85073031AE15D` on both runs. | **PASS** |
| No hours-long WDL scan | The exact-shape prefilter (GCD-canonicalised corner deviations) keeps candidate buckets small. An earlier 1/8-quantised prefilter made the same sweep CPU-bound (>6 min, 355 s CPU, killed); after replacing it with the exact key the full 1,496-tile sweep completes within the command timeout. | **PASS** (qualitative; no benchmark harness in this slice) |
| Build + focused tests | `dotnet build WowViewer.slnx -c Debug` exit **0**, 0 errors. Focused `dotnet test` filter `DonorBrushMatcher\|DonorSignalResolver\|WdlCellMatcher\|DonorSectionMatcher\|DonorTextureSignal\|DonorBrushMatchSupport` → **40 passed, 0 failed**. | **PASS** |
| Full solution suite (regression check) | `dotnet test WowViewer.slnx -c Debug --no-build` → Core.Tests 2,273 passed / 19 failed / 1 skipped; Curation 95/95; Editor 39/39; PM4 454/454. All 19 failures are pre-existing and unrelated (WtfLineClassifier, EnrichmentStreamFormat, ModelFootprintReader, MccvTerrainShadowService, TerrainHoleInvestigation, AdtV23SummaryReader, UiControlDocumentation, LitSummaryReader, WmoRealData). No 315 test failed. | **PASS** (no new failures) |

## Corrections made during this run

1. **Shape prefilter** — the original 1/8-normalised key collapsed tens of thousands of unrelated cells into one bucket and made the sweep CPU-bound. Replaced with an exact GCD-canonicalised key (D4-invariant via sorted corner deviations, scale/offset-invariant via GCD division). No quantization collisions; integer-scaled copies still share a key.
2. **Exact-match precedence** — the first extended run produced only 13,145 unique matches because affine-equivalent donors made many exact T014a matches ambiguous. Exact whole-cell matches are now authoritative, preserving 18,744 baseline matches while the extended lane adds 5,309 more.

## Open

- `--from-datastore` is accepted with a "pending Spec 313" notice and falls back to file/MPQ; S5 throughput comparison is blocked on the Spec 313 C# reader.
- MCLY/MCAL texture signals are not decoded yet; `textureScore` is `null` on every row.
- Sub-cell (`--sections half|quarter`) sweeps are unit-tested but not run on the corpus in this slice.
- No ADT transfer, no `adt validate` / `adt mcvt-dump` gate, no viewer proof — US2/US3 remain separate review-gated work.
