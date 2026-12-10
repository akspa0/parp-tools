# Receipt — Epic 311 T004/T005/T006: Phase 0 minimap quick filter + PM4 object mask

**Date**: 2026-12-10 · **Gate**: GQ · **Tasks**: T004, T005, T006 · **Status**: PASS at source/evidence level

## 1. What changed

| File | Change |
|---|---|
| `wow-viewer/data-harvester/scripts/phase0_quick_filter.py` | **NEW** (529 lines). Phase 0 quick-filter CLI. Wires `multi_era_donor_matcher.embed()/tile_of()/DONORS` (32×32 RGB+gradient cosine, era priority, 0.90 threshold), `teacher_prior.build_prior_tensor()` with the unchanged `DEFAULT_MASK_PRIORITY` chain, and `asset_matcher.score_candidates()/build_hypothesis_from_bbox()/build_thumbnails_from_captures()`. Writes a classification ledger only. |
| `wow-viewer/output/phase0_quick_filter_ledger.json` | **NEW**. Bounded 24-tile ledger: per-tile similarity, mask source, agreement, classification and hard reason. |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/AdtPm4MaskBuilder.cs` | 324 → **427 lines**. Added `TryBuildWithObjects(...)` with a fourth `out float[,]? objectFootprintMask`; `TryBuild(...)` delegates to it with `out _`. New branch rasterizes MSUR surfaces grouped into object components by `Pm4ObjectSegmentBuilder` (CK24 / `(GroupKey, AttributeMask)` / MSLK identity). Existing path/building/MPRL masks and the return expression are unchanged. |
| `wow-viewer/tests/WowViewer.Core.Tests/AdtPm4MaskBuilderObjectTests.cs` | **NEW**. Synthetic-PM4 xUnit test: 257×257 shape, non-vacuous rasterization, determinism, tile-boundedness, object ⊆ building, legacy-mask equality. |
| `wow-viewer/specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-10.md` | **NEW**. Required PM4 upstream check (823 insertions / 215 deletions; no naming/semantics change affecting T005). |

No primitive was modified: `multi_era_donor_matcher.py`, `asset_matcher.py`, `teacher_prior.py` and
`TerrainVisibleObjectMaskRasterizer.cs` are untouched. No terrain was written, no gate was lowered
and no threshold was changed to manufacture an easy tile. The four dirty spec-305 `a2-output`
manifests were left untouched.

## 2. Commands and exit codes

Python commands run from `i:/parp/parp-tools/wow-viewer/data-harvester` inside its `uv`
environment (never from the repository root). .NET commands run from `i:/parp/parp-tools`.

| # | Command | Exit |
|---|---|---|
| C1 | `uv run python scripts/multi_era_donor_matcher.py --threshold 0.90 --out ../output/tmp/phase0-probe-matches.json` | 0 |
| C2 | `uv run python scripts/phase0_quick_filter.py --tiles 20_30,21_30,22_30,23_28,23_29,23_30,24_28,24_29,20_6,21_7,13_7,14_7,58_28,58_27,36_33,15_49,13_13,13_18,13_25,13_46,14_18,14_22,14_46,15_18 --out ../output/phase0_quick_filter_ledger.json` | 0 |
| C3 | `uv run python -c "import json,collections; d=json.load(open('../output/phase0_quick_filter_ledger.json')); r=d['rows']; print('summary',d['summary']); print('minimap_clear',sum(1 for x in r if x['minimap']['clearsThreshold'])); print('mask_available',sum(1 for x in r if x['object']['maskSource'])); print('agreement_max',max((x['object']['agreement'] or 0) for x in r)); print('reasons',collections.Counter(tuple(x['reasons']) for x in r))"` (primary-agent independent check) | 0 |
| C4 | `dotnet build wow-viewer/WowViewer.slnx -c Debug` (primary-agent run) | 0 |
| C5 | `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug --no-build --filter "FullyQualifiedName~AdtPm4MaskBuilderObjectTests"` (primary-agent run) | 0 |
| C6 | `git status --short` | 0 |
| C7 | `curl.exe -L --max-time 25 -sS -o wow-viewer/output/tmp/titi-pm4-upstream-2026-12-10.md https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md` | 0 |
| C8 | `git diff --no-index --stat -- .secrets/from_Titi/PM4.md wow-viewer/output/tmp/titi-pm4-upstream-2026-12-10.md` | 1 (differences present, expected) |

## 3. Criterion → evidence

| Criterion | Evidence (real output) | Result |
|---|---|---|
| T004: existing minimap matcher wired into a Phase 0 quick-filter CLI | C2 runs `phase0_quick_filter.py`; the script imports `embed`, `tile_of`, `DONORS` from `multi_era_donor_matcher.py` and records `similarity`, `bestEra`, `bestDonorTile` per row. C1 (unmodified matcher) reports 2,252 dev minimaps, 736 + 988 donors, 1,894/2,252 matched at 0.90. | PASS |
| T004: similarity score recorded per tile | C3: `minimap_clear 16` of 24; ledger rows carry `minimap.similarity` (e.g. `development_13_13` = 0.8878) and `eraBest` for both eras. | PASS |
| T004/T006: easy iff minimap clears threshold AND object mask agrees; hard otherwise | `_classify_row` sets `easy = not reasons`; reasons are `minimap_below_threshold`, `object_agreement_below_threshold` or a missing-signal reason. C2: `easy=0 hard=24 total=24`. | PASS |
| T006: `asset_matcher.py` wired as second discriminator via the reused mask chain | Script imports `score_candidates`, `build_hypothesis_from_bbox`, `build_thumbnails_from_captures` and `build_prior_tensor`/`DEFAULT_MASK_PRIORITY`. C2: `library: 512 thumbnails from 5841 asset rows`; C3: `mask_available 11`, all resolved to `object_precise_mask`. | PASS |
| T006: agreement recorded per tile | Ledger rows carry `object.componentCount`, `agreeingComponents`, `agreement`, `bestCandidateScore`, `maskSource`, `maskOrigin` and a hypothesis with ranked asset candidates. C3: `agreement_max 0.4118`. | PASS |
| GQ: hard tiles recorded, not silently dropped | C2: `row_count_check=PASS`; C3: `summary {'selected': 24, 'rowCount': 24, 'rowCountCheck': 'PASS', 'easy': 0, 'hard': 24}`. 24 rows, 24 unique tiles. | PASS |
| GQ: no gate lowered to force easy | Ledger `thresholds` = `minimapSimilarity 0.9`, `objectAgreement 0.5`, `candidateScoreFloor 0.5` — all defaults. Max observed agreement 0.4118 < 0.50, so zero easy is the honest result. | PASS |
| T005: PM4 object footprints rasterized, read-only | `TryBuildWithObjects` adds a 257×257 object mask from identity-grouped MSUR surfaces; no ADT/PM4/terrain write. C5: 1/1 test passes including determinism, tile-boundedness and legacy-mask equality. | PASS |
| T005: backward compatibility and line limit | `TryBuild` signature unchanged and delegates with `out _`; C5 asserts legacy masks equal. C6 line counts: 529 (Python) and 427 (C#), both far below ~2,000. | PASS |
| Build | C4: `0 Error(s)`, `18 Warning(s)` (pre-existing NU1902 / UI-reference warnings). | PASS |
| Write containment | C6: only the named new/modified files plus the four pre-existing dirty spec-305 manifests; all generated outputs under `wow-viewer/output/`. | PASS |
| PM4 upstream check | C7/C8: fetched 72,665 bytes vs 19,889-byte snapshot; 823 insertions / 215 deletions; delta recorded in Spec 279 evidence. No naming/semantics change affecting T005. | PASS |

## 4. Real output (verbatim excerpts)

### C2 — bounded real quick-filter run

```
selected tiles: 24
library: 512 thumbnails from 5841 asset rows
object-mask root: I:\parp\parp-tools\wow-viewer\output\datasets\v60
easy=0 hard=24 total=24 row_count_check=PASS
```

### C3 — primary-agent independent ledger check

```
summary {'selected': 24, 'rowCount': 24, 'rowCountCheck': 'PASS', 'easy': 0, 'hard': 24}
minimap_clear 16
mask_available 11
agreement_max 0.4118
reasons Counter({('missing_object_mask',): 8, ('object_agreement_below_threshold',): 8, ('minimap_below_threshold', 'missing_object_mask'): 5, ('minimap_below_threshold', 'object_agreement_below_threshold'): 3})
```

Reason totals (a row may carry two): `minimap_below_threshold` 8, `missing_object_mask` 13,
`object_agreement_below_threshold` 11. Example hard rows, verbatim from the ledger:

- `development_13_13` → `["minimap_below_threshold", "missing_object_mask"]`, similarity `0.8878`
- `development_20_6` → `["missing_object_mask"]`
- `development_20_30` → `["object_agreement_below_threshold"]`
- `development_14_18` → `["minimap_below_threshold", "object_agreement_below_threshold"]`

### C4 — build

```
    18 Warning(s)
    0 Error(s)

Time Elapsed 00:00:07.03
```

### C5 — focused test

```
Passed!  - Failed:     0, Passed:     1, Skipped:     0, Total:     1, Duration: 116 ms - WowViewer.Core.Tests.dll (net10.0)
```

## 5. Delegate model note

Requested delegate model: `openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort.
The available task tool exposes no model parameter, so the requested model could not be pinned.
**Actual model used: `tencent/hy4-flash`** for both delegated slices. This is recorded per the
slice-handoff rule.

## 6. Proof limits (§9.2)

- This receipt proves **source/evidence-level** behaviour: the quick filter runs on real minimaps,
  object masks and an asset library; the ledger records every selected tile; the C# mask builder
  compiles and its focused unit test passes.
- It does **not** prove runtime, visual, FPS, GPU, audio or real-client behaviour. Builds and unit
  tests alone never prove those; no such claim is made here.
- No operator-owned long run, viewer smoke, live-viewer confirmation or real-client proof was
  performed. G5 remains operator-owned.

## 7. Limitations and exact next bounded step

1. **Zero easy tiles in this bounded set.** 16/24 tiles clear the 0.90 minimap threshold and 11
   have a real object mask, but the maximum asset agreement is 0.4118 < the 0.50 floor. The easy
   path is implemented but not exercised by this sample. No threshold was lowered. Next bounded
   step: operator decides whether to approve a different agreement floor or supply
   development-native object masks, then re-run C2 on the same 24 tiles.
2. **No 3.3.5 object-mask store exists** in `output/`; every 3.3.5-matched tile is hard with
   `missing_object_mask`. No development-native mask exists either — the mask used is the matched
   donor tile's ADT-derived mask from the 3.0.1 v60 store, recorded per row in `object.maskOrigin`.
3. **Asset captures were materialised from zarr arrays** (512 of 5,841 assets) into
   `output/tmp/phase0-quick-filter/captures/` so the unmodified `build_thumbnails_from_captures()`
   could consume them. The library is 0.5.3-era while the masks are 3.0.1; cross-era score floors
   may be conservative.
4. **PM4 object mask shares the builder's unverified corner-relative space** and is a subset of
   (and may coincide with) the building mask, because object surfaces are also MSUR surfaces. It is
   the identity-grouped signal, not an independent data source. `Pm4ObjectSegmentBuilder.Build` is
   research-grade and per-file cost was not benchmarked; a per-file `try/catch` keeps malformed
   files from breaking the three established masks.
5. The filter is a **discriminator only**: it writes no terrain and lowers no gate. Hard tiles are
   recorded for the later 3D/correlation work, not dropped.
