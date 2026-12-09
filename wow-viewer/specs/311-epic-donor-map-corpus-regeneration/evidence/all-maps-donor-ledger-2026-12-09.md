# Evidence — Slice D1: all-3.0.1-maps donor ledger + expanded targets + WDL gate + atlas regen

Date: 2026-12-09 · Slice: D1 · Status: evidence + bounded validation. No ADT written into any
corpus, no spec status promotion, no spec task checkbox changed.

## 0. Model, scope, and proposed-vs-applied statement

- Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` was not available in
  this harness; this slice ran on the active code-mode fallback (`z-ai/glm-flash-latest`).
  Recorded per handoff constraint.
- Read only: the approved `3.0.1-8303` root (WDL extraction via `WowViewer.Tool.WdlRead`),
  `test_data/original_development/World/Maps/development` (base + its own WDL as self-donor),
  `test_data/development/World/Maps/development` (PM4), the existing listfile cache, and the
  Slice C atlas scripts. No WoWMuseum folder, no Museum-derived output (`clean_development` was
  only cross-checked read-only by the pre-existing atlas code path), no zarr store, no other
  client root opened.
- **Proposed vs applied — explicit statement:** everything in this slice is proposal-level. The
  two `merge-three-way --propose` runs wrote 17 review JSON files and **zero ADTs** (the CLI's own
  contract fails the command otherwise). Nothing was applied; `--apply` was never run.
- **Operator amendments during the slice (both applied):** (1) the original development map itself
  must be a donor to other parts of itself (self-donor); (2) the WDL gate tolerance was amended
  from the handoff's 533 yd → 100 yd → **133 yd (final operative default)**. The history is kept
  because the measured distribution motivated the final value (§5).

## 1. Matcher defect found and fixed (blocks the whole slice)

While validating the first ledger build, three rows showed `ssd = 0.0` (exact) together with
`wdlDeltaYd` of 544–609 yd — an impossible combination. Root cause (brute-force ground truth on a
small synthetic field, all 8 transforms, max error 4e-6 after the fix):

1. [`wdl_cell_matcher_fast.py`](../../../data-harvester/scripts/wdl_cell_matcher_fast.py) placed
   the **reversed** patch in the FFT padding and sliced the correlation by `(OUTER-1, OUTER-1)`.
   Ground truth shows `irfft2(conj(rfft2(p_padded)) * field_fft)` with the **unreversed** patch
   equals `sum(f[d+i]*p[i])` at index d = window top-left with **no slice**, while the `s2` box
   convolution needs the `(OUTER-1)` slice. The old mix correlated the flipped patch against one
   window and the `f²` term against another, producing meaningless SSDs with ~24k spurious exact
   zeros per tile (the `np.maximum(..., 0)` clamp turned negative garbage into fake `exact` rows).
   Because the dihedral group is closed under composition the *search* still covered every
   transform, but every recorded `transform` label was off by rot180 and the SSD values were wrong.
2. The `antiTranspose` lambda `rot90(fliplr(p), 1)` algebraically equals `p.T` — a duplicate — so
   only 7 of the 8 dihedral elements were ever searched. Fixed to `fliplr(rot90(p, 1))`.

Both fixes are in the shipped matcher (marked `2026-12-09 (Slice D1) matcher fix`) and mirrored in
the new ledger builder (`matcherVersion: 2`; stale part ledgers are re-computed, never reused).
The earlier `output/tmp/slice-a-wdl/cell-ledger-301-8303.json` came from the *minimap-guided*
matcher (`wdl_terrain_cell_matcher.py`), not this one, so it is not affected by this defect.

## 2. Self-donor (operator directive, mid-slice)

`test_data/original_development/World/Maps/development/development.wdl` is **byte-identical** to
the PM4 matching base WDL (both 1,719,068 bytes, SHA-256 `1161BC93895C63813D3AFD91A8DC750205DCA4A16AD079F2C486F64286E70B1B`).
It is added as donor map `development` / `donorBuild original-development`, with each tile's own
identity window **masked** so the best self-donor row is always a genuine "copy from elsewhere in
the map" candidate, never the no-op self-copy. Result: the self-donor is the best donor for
**1,095 of 1,496** development tiles (82 exact) — the operator's expectation confirmed: most
signals already exist in-map at full resolution and only need copying.

## 3. All-maps donor ledger (deliverable 1)

Script: [`data-harvester/scripts/build_all_maps_donor_ledger.py`](../../../data-harvester/scripts/build_all_maps_donor_ledger.py).
Loops every WDL map in the client root's listfile cache (89 maps in 3.0.1-8303), extracts each
WDL → NPZ with the real `WowViewer.Tool.WdlRead read` CLI, runs the corrected fast matcher
(`--dev-divisor 8` semantics, all 8 dihedral transforms, whole-field 1-cell resolution), and emits
one union ledger. Resumable: a map is skipped when its NPZ **and** a `matcherVersion`-current part
ledger exist; failed maps are recorded in a part file and reported (exit 2 if any failed).

Validation run — 5 donor maps, deterministic pick = the 5 largest by WDL tile count per Slice A §2
measured counts (Kalimdor 1,018 · Expansion01 800 · Northrend 736 · Azeroth 687 · EmeraldDream
256), plus the self-donor:

```
uv run python scripts/build_all_maps_donor_ledger.py `
  --client-root 'H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft' `
  --cache ../output/tmp/slice-a-listfile-cache/3.0.1-8303.json `
  --maps Kalimdor,Expansion01,Northrend,Azeroth,EmeraldDream `
  --out ../output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json
```
(exit 0; per-map match time 536–678 s; self-donor 550 s)

Union ledger `output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json`:

| Field | Value |
|---|---|
| Chosen rows (one per dev tile, best across maps) | **1,496** |
| Candidate rows (all maps, full audit trail in `candidates`) | **8,976** (6 × 1,496) |
| Every row carries `donorMap` + `donorBuild` | yes (verifier-checked in the atlas) |
| `wdlDeltaYd` per row | min 0.0 · median 4.0 · max 133.75 yd |
| `ssd` distribution | 506 exact (0.0) · 553 ≤ 1 · 691 ≤ 64 · 980 ≤ 1024 · max 135,560 |

Per-map match counts (validation run):

| Donor map | Donor tiles | Rows | Best-donor-for (chosen) | Exact (chosen) |
|---|---:|---:|---:|---:|
| development (self-donor) | 1,496 | 1,496 | 1,095 | 82 |
| Expansion01 | 800 | 1,496 | 401 | 401 |
| Kalimdor | 1,018 | 1,496 | 0 | — |
| Northrend | 736 | 1,496 | 0 | — |
| Azeroth | 687 | 1,496 | 0 | — |
| EmeraldDream | 256 | 1,496 | 0 | — |

Expansion01 winning 401 tiles **all exact** is a strong new signal: whole development tiles match
Expansion01 terrain bit-for-bit at the WDL-lattice level.

## 4. WDL gate as candidate filter (deliverable 3)

- CLI: `merge-three-way --propose` gained `--tolerance <yd>` (default **133**). Rows whose ledger
  `wdlDeltaYd` exceeds it are skipped with an explicit warning
  (`<tile>: wdlDeltaYd … yd > tolerance … yd, skipped (over-tolerance)`) — never silently dropped.
  Rows without any `wdlDeltaYd` (legacy ledgers) are not gated. Changes:
  [`ThreeWayMergeEngine.cs`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs)
  (`ThreeWayProposeOptions.ToleranceYd`, gate check, `LedgerRow` now separates the gate metric
  from the evidence fallback), [`Pm4ThreeWayMergeSupport.cs`](../../../tools/inspect/WowViewer.Tool.Inspect/Pm4ThreeWayMergeSupport.cs)
  (`--tolerance` parse), usage line in `Pm4InvestigationCommandSupport.cs`. Build 0 errors;
  6/6 ThreeWay tests pass.
- Atlas: rows above tolerance get status `over-tolerance` (yellow) when the tile is representable,
  and every over-tolerance ledger row is listed in `notes.overToleranceRows` regardless of
  representability. The per-tile review file remains the real gate.
- Tolerance history: handoff said 533 yd; operator amended to 100 yd, then to **133 yd** after
  seeing the measured distribution (median 4.0, max 133.75). At 133 yd exactly **1** chosen row is
  over-tolerance: `22_49` (self-donor, `wdlDeltaYd` 133.75, `ssd` 0 — an exact rot180-free
  identity-window match whose single-cell delta is 133.75 yd). It is visible in
  `notes.overToleranceRows` and skipped by the CLI gate. Raising the default to 134 would include
  it; left at 133 per "133 or something like that".

## 5. Expanded targets + atlas regen (deliverable 2)

[`three_way_provenance_atlas.py`](../../../data-harvester/scripts/three_way_provenance_atlas.py)
now targets **base tiles + ghost tiles + PM4-only tiles** and reads `donorMap`/`donorBuild`/
`wdlDeltaYd` from the ledger rows (no single-donor assumption). New statuses: `over-tolerance`
and `pm4-only`. **The previous atlas files were OVERWRITTEN in place** (same paths, not versioned)
— the old 519-tile artifacts are reproducible from the Slice C receipt commands if needed.

```
uv run python scripts/three_way_provenance_atlas.py --emit-donor-standins ../output/tmp/three-way-real/donor-adt-sampled
```

```
base ADTs: 466 · PM4 files: 616 · cell-ledger rows: 1496
ghost tiles: 59 (with portal geometry: 44; linked but base-present: 6)   ← unchanged 59/44/15
status counts: donor-proposed 346 · over-tolerance 0 · ghost-rebuilt 44 ·
                ghost-no-geometry 15 · base-only 114 · no-PM4 0 · pm4-only 222
represented tiles: 741 (counts sum 741 == tiles 741)
```

- PM4-only 222 represented ✓ (verifier asserts `pm4-only count == notes.pm4OnlyTiles`).
- Ghost 44/15 unchanged ✓. `no-PM4` dropped 7 → 0 and `base-only` 163 → 114 because the expanded
  ledger now covers those base tiles (346 donor-proposed vs 290 in Slice C).
- Sample: seed **3018303**, population **352** (ledger rows with base ADT, within tolerance),
  size **17** incl. `0_0`:
  `0_0, 15_32, 19_38, 19_52, 26_18, 27_52, 29_43, 2_1, 31_22, 32_22, 40_30, 43_15, 43_41, 48_24, 49_25, 49_52, 54_40`.
- Donor ADTs for the sample: **1 real self-donor tile** (`0_0` ← `development_0_1.adt`, identity,
  tile-aligned — genuine full-resolution donor terrain per the operator's directive) and
  **16 stand-ins** (byte copies of each tile's own base ADT, no donor lineage claim), recorded
  per-tile in `sample.donorAdt`.

## 6. Real CLI review files (deliverable 4, zero ADTs)

The sample spans two donor maps, so the real Slice B CLI ran once per donor group (the CLI takes
one donor identity per invocation), both into `output/tmp/three-way-real/sampled-reviews/`:

```
WowViewer.Tool.Inspect.exe pm4-investigation merge-three-way --propose `
  --base …\test_data\original_development\World\Maps\development `
  --pm4-src …\test_data\development\World\Maps\development `
  --cell-ledger …\output\tmp\three-way-real\cell-ledger-301-8303-allmaps.json `
  --donor-adt …\output\tmp\three-way-real\donor-adt-sampled `
  --out …\output\tmp\three-way-real\sampled-reviews --map development `
  --donor-build original-development --donor-map development `
  --donor-archive "loose-file test_data/original_development" `
  --donor-wdl "World\Maps\development\development.wdl" --tolerance 133 `
  --tile 0_0 --tile 19_38 --tile 19_52 --tile 26_18 --tile 27_52 --tile 29_43 --tile 2_1 `
  --tile 31_22 --tile 32_22 --tile 40_30 --tile 43_15 --tile 43_41 --tile 48_24 `
  --tile 49_25 --tile 49_52 --tile 54_40
→ propose: review files=16 adt files=0   (exit 0, no warnings)

… same again with --donor-build 3.0.1.8303 --donor-map Expansion01
  --donor-archive "unresolved 3.0.1.8303 corpus MPQ"
  --donor-wdl "World\Maps\Expansion01\Expansion01.wdl" --tile 15_32
→ propose: review files=1 adt files=0    (exit 0, no warnings)
```

17 review files total, all `decision: pending`, zero ADTs. Unlike Slice C, `wdlDeltaYd` is now
populated from the real ledger (e.g. `0_0.json`: `cellSsd` 424.453, `wdlDeltaYd` 6.5 yd,
`transform` identity, donor = self-donor `development/original-development`).

## 7. Verification record

- `verify_three_way_atlas.py` (extended: new statuses, `wdlDeltaYd` field, gate consistency,
  pm4-only == notes, donorMap/donorBuild presence): **ALL CHECKS PASSED** — counts sum 741 == 741,
  ghostStatus `rebuilt 44 / no-geometry 15 / not-ghost 682`, decision `pending 405 / none 336`,
  sample seed/population/rosetta OK, 17 review JSON / 0 ADT, PNG 214,622 bytes.
- `dotnet build …WowViewer.Tool.Inspect.csproj -c Debug` → 0 errors (twice, after each C# edit).
- `dotnet test … --filter FullyQualifiedName~ThreeWay` → **6/6 passed**.
- Matcher fix validated against brute force on a synthetic field: max |fft − brute| = 4e-6 across
  all 8 transforms (probe script deleted after use; result recorded here).
- Union ledger parses; every chosen row carries `donorMap`/`donorBuild`/`wdlDeltaYd`.

## 8. Full 89-map batch — OPERATOR-OWNED (PowerShell 7, from `wow-viewer/data-harvester`)

```powershell
# ~10 min per map (measured 536–678 s); resumable — re-run freely after interruption.
uv run python scripts/build_all_maps_donor_ledger.py `
  --client-root 'H:/CLIENTS/Wrath/3.X_Pre-Release_Windows_enUS_3.0.1.8303/World of Warcraft' `
  --cache ../output/tmp/slice-a-listfile-cache/3.0.1-8303.json `
  --out ../output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json

# After the batch: regenerate the atlas from the full ledger (same paths, overwritten again),
# then re-sample and re-run the per-donor-group propose commands from §6 if the sample changes.
uv run python scripts/three_way_provenance_atlas.py --emit-donor-standins ../output/tmp/three-way-real/donor-adt-sampled
uv run python scripts/verify_three_way_atlas.py
```

Notes for the batch: 0-tile dungeon WDLs produce empty part ledgers and are skipped by the matcher
harmlessly; any map whose `WdlRead` fails is recorded in `parts/<map>.json` with an `error` field
and the script exits 2 at the end — re-run resumes without redoing completed maps. The other
approved roots (3.3.5-12340 / 8334 / 8391 / cata-beta-11927) are runtime args only; not read here.

## 9. Criterion → evidence table

| Criterion | Evidence |
|---|---|
| Union ledger parses; every row has donorMap/donorBuild | §3 (1,496 chosen / 8,976 candidates); verifier check `donorMapsInLedger` |
| 5-map validation counts reported | §3 table (per-map donorTiles/rows/best-donor-for) |
| Atlas regenerates with expanded targets; counts sum | §5 + §7: 741 == 741 (346+44+15+114+222) |
| Ghost 44/15 unchanged | §5/§7 ghostStatus distribution |
| PM4-only 222 represented | §5/§7 `pm4-only: tiles=222 == notes.pm4OnlyTiles=222` |
| Over-tolerance rows visible, not dropped | §4: `notes.overToleranceRows` lists `22_49` (133.75 yd); CLI skips with warning; atlas status vocabulary ready |
| Sampled review files real CLI output, pending, zero ADTs | §6: two real invocations, `adt files=0`, verifier `17 json, 0 adt`, all pending |
| Receipt contains real output + full-batch commands | §3/§5/§6/§7/§8 |
| No Museum inputs; no MPRR-derived MCVT; no ADT writes | §0; no MPRR height code touched; only review JSONs written |

## 10. Residual notes

- The 5-map validation ledger covers 6 donor maps (5 client + self-donor). After the operator's
  89-map batch the same paths gain the remaining 83 maps; the atlas/sample then reflect the full
  corpus (re-run §8's atlas commands).
- Donor ADTs for client-donor tiles remain stand-ins until approved-client ADT extraction lands
  (Slice B open item); the 1 real self-donor donor ADT (`0_0`) is genuine base-corpus terrain.
- `--donor-archive` for Expansion01 is recorded as unresolved; per-map MPQ resolution is available
  via `MpqArchiveCatalog.TryResolveFileSource` if the receipt needs it later.
- The 3 pre-fix "over-tolerance" rows (544–609 yd with ssd 0) were artifacts of the broken matcher
  and no longer exist after the fix; the current over-tolerance row `22_49` is a genuine
  single-cell 133.75 yd delta on an otherwise exact match.
