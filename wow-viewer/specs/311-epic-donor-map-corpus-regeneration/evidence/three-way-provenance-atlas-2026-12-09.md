# Evidence — Slice C: corpus-wide three-way merge provenance atlas + sampled review set

Date: 2026-12-09 · Slice: C (proof-in-pudding artifacts) · Status: evidence only. No spec status
promotion, no ADT in any corpus modified, no spec task checkbox changed.

## 0. Model and scope notes

- Requested delegate model `openrouter/deepseek/deepseek-v4.1-flash-1017` was not available in
  this harness; this slice ran on the active code-mode fallback (`z-ai/glm-flash-latest`).
  Recorded per handoff constraint.
- Read only: `test_data/original_development/World/Maps/development` (base), `test_data/development/World/Maps/development`
  (PM4), `output/tmp/slice-a-wdl/cell-ledger-301-8303.json` (named ledger), `output/exports/clean_development`
  (cross-check), and minimap PNGs. No zarr store, no WoWMuseum folder, no client roots opened,
  no GPU/billed/long run.
- **Proposed vs applied — explicit statement:** every tile in the atlas and every sampled review
  file is **proposal-level only**. The Slice B merge is review-gated: nothing in this slice ran
  `--apply`, zero ADTs were written into any corpus directory, and the atlas PNG/JSON are pure
  read-only artifacts. The patch set shown (290 donor-proposed + 59 ghost tiles) is what the
  merge *would* propose, not what has been applied anywhere.
- **No donor-lineage claim:** `donorBuild`/`donorMap`/`donorTile`/`window` in the atlas are
  proposal-level labels from the real regenerated cell ledger (Slice A WDL matching). The donor
  ADTs used for the sampled `--propose` run are **stand-ins**: byte copies of each sampled
  tile's *own* base ADT (see C3). They prove the propose mechanics only and carry no donor-map
  lineage claim. The ledger's hardcoded `donorWdl` metadata field (which names the forbidden
  Museum WDL) is never read by the merge CLI and was never opened by this slice.

## 1. Produced artifacts

| Artifact | Path |
|---|---|
| Atlas writer (new) | `data-harvester/scripts/three_way_provenance_atlas.py` |
| Focused verifier (new) | `data-harvester/scripts/verify_three_way_atlas.py` |
| Atlas PNG (new) | `output/exports/atlas/three_way_merge_provenance.png` |
| Atlas JSON (new) | `output/exports/atlas/three_way_merge_provenance.json` |
| Sampled review files (new, CLI `--propose` output) | `output/tmp/three-way-real/sampled-reviews/` |
| Stand-in donor ADTs (new, scratch input for propose) | `output/tmp/three-way-real/donor-adt-sampled/` |

The PNG/JSON reuse the existing atlas convention
(`data-harvester/scripts/tile_provenance_atlas.py` → `output/exports/atlas/development_tile_provenance.{png,json}`):
top-level `grid` (64), `tilePx` (16), `counts`, `tiles`, minimap background blended under status
colour, legend below. Additive keys beyond the convention: `sample` and `notes`.

## 2. Commands and real output

### C1 — atlas generation (exit 0)

```
uv run python scripts/three_way_provenance_atlas.py
```
(run from `wow-viewer/data-harvester/`, its `uv` environment)

```
base ADTs: 466
PM4 files: 616
cell-ledger rows: 1261
ghost (PM4-linked, absent from PM4 corpus) tiles: 59 (with portal geometry: 44; linked but base-present: 6)
clean_development export tiles: 2303 (ghost-rebuilt present there: 44)
status counts:
  donor-proposed: 290
  ghost-rebuilt: 44
  ghost-no-geometry: 15
  base-only: 163
  no-PM4: 7
  (represented tiles: 519; ledger rows on ghost tiles: 46)
sample: seed=3018303 population=295 size=17 (incl. 0_0)
```

### C2 — stand-in donor ADTs for the sampled tiles (exit 0)

```
uv run python scripts/three_way_provenance_atlas.py --emit-donor-standins ../output/tmp/three-way-real/donor-adt-sampled
```

```
stand-in donor ADTs (byte copies of each tile's own base ADT): ..\output\tmp\three-way-real\donor-adt-sampled
```

17 files written into scratch `output/tmp`; nothing written into `test_data/` or any corpus.
The propose CLI requires a per-tile donor ADT
([`FindDonorAdt`](../../../src/core/WowViewer.Core.IO/PM4Terrain/ThreeWayMergeEngine.cs) resolves
`donor_<x>_<y>.adt`); without stand-ins the CLI would omit terrain proposals for every tile
except `0_0`.

### C3 — real Slice B CLI `--propose` for all 17 sampled tiles (exit 0)

```
I:/parp/parp-tools/wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.exe pm4-investigation merge-three-way --propose --base I:/parp/parp-tools/wow-viewer/test_data/original_development/World/Maps/development --pm4-src I:/parp/parp-tools/wow-viewer/test_data/development/World/Maps/development --cell-ledger I:/parp/parp-tools/wow-viewer/output/tmp/slice-a-wdl/cell-ledger-301-8303.json --donor-adt I:/parp/parp-tools/wow-viewer/output/tmp/three-way-real/donor-adt-sampled --out I:/parp/parp-tools/wow-viewer/output/tmp/three-way-real/sampled-reviews --map development --donor-build 3.0.1.8303 --donor-map EmeraldDream --donor-archive common-2.MPQ --donor-wdl "World\Maps\EmeraldDream\EmeraldDream.wdl" --tile 0_0 --tile 15_32 --tile 20_34 --tile 20_38 --tile 27_19 --tile 28_42 --tile 30_25 --tile 30_42 --tile 31_50 --tile 36_21 --tile 44_46 --tile 47_32 --tile 48_25 --tile 48_33 --tile 51_37 --tile 57_63 --tile 63_63
```

```
propose: review files=17 adt files=0
  review: 0_0.json
  review: 15_32.json
  ... (17 lines total)
  review: 63_63.json
```

No warnings. `adt files=0` is the CLI's own enforced contract (a non-zero ADT count fails the
command). Review files are genuine `--propose` output, not hand-written JSON. Example
(`output/tmp/three-way-real/sampled-reviews/15_32.json`, excerpt): donor MCVT + MCNR replace
proposals with `cellSsd: 0` / `transform: identity` from the real ledger row, plus a PM4 MH2O
fill proposal; every proposal `decision: pending`.

### C4 — atlas finalized with review files (exit 0)

```
uv run python scripts/three_way_provenance_atlas.py --reviews ../output/tmp/three-way-real/sampled-reviews
```

Same counts as C1; the 17 sampled rows now carry `decision: "pending"` read back from the real
review files.

### C5 — focused verification (exit 0)

```
uv run python scripts/verify_three_way_atlas.py
```

```
counts: {'base-only': 163, 'donor-proposed': 290, 'ghost-no-geometry': 15, 'ghost-rebuilt': 44, 'no-PM4': 7}
counts sum: 519 == tiles: 519
ghostStatus distribution: {'no-geometry': 15, 'not-ghost': 460, 'rebuilt': 44}
decision distribution: {'none': 170, 'pending': 349}
sample: seed=3018303 population=295 tiles=17 (incl 0_0: True)
sampled tiles: 0_0, 15_32, 20_34, 20_38, 27_19, 28_42, 30_25, 30_42, 31_50, 36_21, 44_46, 47_32, 48_25, 48_33, 51_37, 57_63, 63_63
review files: 17 json, 0 adt
png: I:\parp\parp-tools\wow-viewer\output\exports\atlas\three_way_merge_provenance.png (138402 bytes)
ALL CHECKS PASSED
```

## 3. Deterministic sample

- Seed: **3018303** (the donor client build; recorded in the atlas JSON under `sample.seed`).
- Population: **295** regenerated tiles = cell-ledger rows whose base ADT exists — exactly the
  set the real CLI can emit review files for.
- Selection: `random.Random(3018303).sample(sorted(population), 16)`, plus `0_0` forced as the
  Rosetta stone → **17 tiles**.
- Sampled tiles: `0_0, 15_32, 20_34, 20_38, 27_19, 28_42, 30_25, 30_42, 31_50, 36_21, 44_46, 47_32, 48_25, 48_33, 51_37, 57_63, 63_63`
- Re-running the atlas with the same seed reproduces the same list (deterministic; Python's
  Mersenne Twister seeded per run).

## 4. Corpus facts surfaced by the atlas

- Ghost status (PM4 MSLK→MSPI/MSPV portal links over the 616 PM4 files): **59 absent tiles —
  44 with portal geometry (`rebuilt`), 15 without (`no-geometry`)**. All 44 rebuilt tiles are
  also present in the earlier `clean_development` export (cross-check count 44).
- 6 of the 59 ghost tiles also carry a base ADT (`notes.ghostTilesWithBaseAdt`); their `baseAdt`
  field is populated so the overlap is visible rather than hidden.
- Ledger coverage: 1,261 rows — 295 on base tiles (290 donor-proposed + 5 ghost-status tiles with
  base ADTs), 46 on ghost tiles, 966 on tiles with no base ADT anywhere in scope. The latter are
  counted in `notes.ledgerCoverage.withoutBaseAdt` and deliberately not coloured: they have no
  base ADT and no PM4 ghost link, so this merge cannot touch them.
- 222 PM4-only tiles (PM4 file but no base ADT, not ghost-linked) are counted in
  `notes.pm4OnlyTiles` and not represented in the five-status grid, matching the existing atlas
  convention.

## 5. Criterion → evidence table

| Criterion | Evidence |
|---|---|
| PNG exists, opens, 64×64 grid with legend | C5 (138,402 bytes); visually confirmed render with legend rows `donor-proposed (290) / ghost-rebuilt (44) / ghost-no-geometry (15) / base-only (163) / no-PM4 (7)` and caption "proposal-level provenance; nothing applied (review-gated merge)" |
| JSON parses with all required per-tile fields | C5: `grid/tilePx/counts/tiles` present; all 14 required fields present on all 519 rows (verifier asserts) |
| Counts sum correctly | C5: `counts sum: 519 == tiles: 519` (290+44+15+163+7) |
| Sample is 12–20 plus `0_0` | C5: 17 tiles, rosetta included, seed + population recorded |
| Every sampled review file produced by the real CLI | C3: real `merge-three-way --propose` invocation, `propose: review files=17 adt files=0`, exit 0, no warnings |
| `decision: pending` everywhere | C5: all 17 review files parse, all proposals `{"pending"}`; atlas decision distribution `pending: 349` (290 donor-proposed + 44 + 15 ghost = the whole patch set) |
| Zero ADTs in sampled output dir | C5: `17 json, 0 adt`; C3 CLI contract check would fail the command otherwise |
| Ghost status explicit | C5: `ghostStatus` distribution `rebuilt: 44, no-geometry: 15, not-ghost: 460`; handoff numbers 59/44/15 reproduced exactly |
| No ADT writes for the atlas run | Atlas is read-only except `output/exports/atlas/` (C1, C4); only C2 wrote scratch stand-ins under `output/tmp/`, never into a corpus |
| Proposed vs applied stated plainly | §0 first bullet: nothing applied, zero corpus ADTs written, patch set is proposal-level |

## 6. Residual notes

- The five `no-PM4` base tiles and 163 `base-only` tiles are context, not patch set: the merge
  would not touch them (no ledger row).
- `wdlDeltaYd` is `null` in review files because the real ledger rows carry no such field — the
  CLI emits null rather than a fabricated value (Slice B precedent).
- Stand-in donor ADTs (C2) are byte copies of each tile's own base ADT. If operator-approved
  donor ADT extraction (3.0.1 8303 archives, approved roots only) lands later, re-running C3
  with real donor ADTs reuses the same sample, seed and directories unchanged.
