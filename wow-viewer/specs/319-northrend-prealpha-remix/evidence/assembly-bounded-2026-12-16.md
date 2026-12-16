# Spec 319 US2 — Bounded real assembly receipt (T021)

**Date**: 2026-12-16
**Scope**: first viewer-loadable `northrend_prealpha` assembly over the region-coherent seed set
(Spec 318 verified regions + the 28-tile verified transfer set), **not** the whole scored ledger.
**Plan**: `output/tmp/v319/stitch/stitch-plan.json` (34 tiles, all `byte-copy`)
**Export**: `output/exports/northrend-prealpha/` (37 files: 34 ADTs + WDT + WDL + manifest)
**Second run**: `output/exports/northrend-prealpha-run2/` (determinism comparison)

## What was run

| Step | Command | Exit |
|---|---|---|
| Seed set | `uv run python scripts/_make_v319_seed_csv.py` → `output/tmp/v319/stitch/verified-regions.csv` (28 transferred rows from `output/tmp/v318/donor-transfer/run-verified/donor-transfer-provenance.csv` + 6 Northrend `+7,+19` region rows from the Spec 318 match table) | 0 |
| Stitch plan | `uv run python scripts/v319_stitch_plan.py --ledger ../output/tmp/v319/chunk-ledger.parquet --verdicts ../output/tmp/v319/chunk-verdicts.parquet --consensus-gate 0.6 --conflict-policy score-then-coherence --verified-transfers ../output/tmp/v319/stitch/verified-regions.csv --tiles-file ../output/tmp/v319/stitch/seed-tiles.txt --out ../output/tmp/v319/stitch/stitch-plan.json` | 0 |
| Assembly run 1 | `WowViewer.Tool.Inspect.exe development-chunk-stitch --plan …\stitch-plan.json --out …\output\exports\northrend-prealpha --client-root <3.0.1.8303>,<3.0.1.8334>,<3.0.1.8391>` | 0 |
| Assembly run 2 | same command, `--out …\output\exports\northrend-prealpha-run2` | 0 |
| Validate | `WowViewer.Tool.Inspect.exe adt validate --input …\output\exports\northrend-prealpha\World\Maps\northrend_prealpha` | 0 |
| Determinism | PowerShell `Get-FileHash -Algorithm SHA256` over every file in both exports, `Compare-Object` | 0 |

Logs: `output/tmp/v319/stitch/_plan.log`, `_run1.log`, `_run2.log`, `_validate.log`,
`_sha256.log`, `_sha256_run1.txt`, `_manifest_inspect.txt`.

## Coverage table

| Metric | Value |
|---|---|
| Tiles placed | 34 |
| Tiles skipped | 0 |
| Mode split | **byte-copy 34, chunk-stitch 0** |
| Plan chunk coverage | sourced 0, holes 8,704 (256 per tile) |
| Donor builds | `3_0_1_8303` (client MPQ byte-copy) |
| Donor maps | PVPLordaeron 9, Northrend 7, bladesedgearena 6, DrakTheronKeep 4, ChamberOfAspectsBlack 2, HellfireRampart 2, UtgardePinnacle 2, AhnQirajTemple 1, PVPZone05 1 |
| Manifest rows | 8,738 = 34 tile rows + 8,704 chunk rows; every chunk row names its donor (rev/map/tile/chunk) |
| WDT | `northrend_prealpha.wdt` 32,844 bytes (v18, MAIN tile bitmap over the 34 placed tiles) |
| WDL | `northrend_prealpha.wdl` 55,096 bytes (outer 17×17 / inner 16×16 per placed tile, sampled from the written ADTs) |

### Per-tile provenance

| dev tile | donor map | donor tile | corr | source | adt sha256 (first 12) |
|---|---|---|---|---|---|
| 57_15 | DrakTheronKeep | 34_31 | 0.9653 | spec318-csv | 0c0edd7e0745 |
| 57_16 | DrakTheronKeep | 34_31 | 0.9655 | spec318-csv | 0c0edd7e0745 |
| 57_17 | DrakTheronKeep | 34_31 | 0.9649 | spec318-csv | 0c0edd7e0745 |
| 57_18 | DrakTheronKeep | 34_31 | 0.9625 | spec318-csv | 0c0edd7e0745 |
| 43_19 | ChamberOfAspectsBlack | 32_27 | 0.9518 | spec318-csv | 827511ece4a4 |
| 18_22 | PVPLordaeron | 29_27 | 0.9839 | spec318-csv | 92364a5e4467 |
| 17_24 | ChamberOfAspectsBlack | 30_27 | 0.9613 | spec318-csv | a15de733502c |
| 34_30 | UtgardePinnacle | 33_33 | 0.9721 | spec318-csv | 69e172cd26d1 |
| 20_32 | AhnQirajTemple | 28_46 | 0.9543 | spec318-csv | 62c3f202daab |
| 5_34 | bladesedgearena | 32_20 | 0.9693 | spec318-csv | 08285dcaa4f9 |
| 5_38 | bladesedgearena | 32_20 | 0.9701 | spec318-csv | 08285dcaa4f9 |
| 5_39 | bladesedgearena | 32_20 | 0.9652 | spec318-csv | 08285dcaa4f9 |
| 5_42 | bladesedgearena | 32_20 | 0.9545 | spec318-csv | 08285dcaa4f9 |
| 21_42 | bladesedgearena | 31_19 | 0.9545 | spec318-csv | 68e29df19408 |
| 5_43 | bladesedgearena | 32_20 | 0.9692 | spec318-csv | 08285dcaa4f9 |
| 36_43 | Northrend | 29_24 | 0.9698 | spec318-csv | 094fb14379a6 |
| 40_43 | PVPZone05 | 26_23 | 0.9606 | spec318-csv | 21ed1aa1b558 |
| 51_43 | PVPLordaeron | 27_30 | 0.9906 | spec318-csv | a18f69610847 |
| 33_44 | Northrend | 26_25 | 0.920 | spec318-region | 4312aaa719b4 |
| 34_44 | Northrend | 27_25 | 0.969 | spec318-region | 8b04111ccd8e |
| 35_44 | Northrend | 28_25 | 0.976 | spec318-region | ab8f37fdebcb |
| 36_44 | Northrend | 29_25 | 0.982 | spec318-region | 5cd552125496 |
| 52_44 | PVPLordaeron | 28_31 | 0.9720 | spec318-csv | 666ce4f1bc3f |
| 25_45 | UtgardePinnacle | 34_31 | 0.9765 | spec318-csv | 77da82e0ecce |
| 35_45 | Northrend | 28_26 | 0.964 | spec318-region | 2183789f50e9 |
| 36_45 | Northrend | 29_26 | 0.943 | spec318-region | 4b868cb4d3c0 |
| 51_45 | HellfireRampart | 30_33 | 0.9660 | spec318-csv | a779c356c6b0 |
| 38_48 | PVPLordaeron | 29_30 | 0.9845 | spec318-csv | 3478c0b4fa4e |
| 38_49 | PVPLordaeron | 29_30 | 0.9849 | spec318-csv | 3478c0b4fa4e |
| 43_50 | PVPLordaeron | 27_29 | 0.9963 | spec318-csv | 8b8e002e0027 |
| 44_50 | PVPLordaeron | 29_27 | 0.9939 | spec318-csv | 92364a5e4467 |
| 43_51 | PVPLordaeron | 27_30 | 0.9906 | spec318-csv | a18f69610847 |
| 45_51 | HellfireRampart | 30_33 | 0.9660 | spec318-csv | a779c356c6b0 |
| 44_52 | PVPLordaeron | 28_31 | 0.9720 | spec318-csv | 666ce4f1bc3f |

## Gate results

| Gate | Result |
|---|---|
| `adt validate` over all 34 placed tiles | `files=34 passed=34 FAILED=0` (exit 0) |
| Two-run SHA-256 determinism | `files_a=37 files_b=37 diffs=0` — **identical** (34 ADTs + WDT + WDL + manifest) |
| Byte-copy identity | all 28 Spec 318 CSV tiles' ADT SHA-256 equal the `sha256` column of `donor-transfer-provenance.csv` (e.g. 17_24 `a15de733…`, 57_15 `0c0edd7e…`, 43_50 `8b8e002e…`, 51_43 `a18f6961…`) |
| Plan contract | 34 tiles, sorted by (tile_y, tile_x), byte-copy donors complete, coverage partitions 256 per tile |
| Manifest provenance (FR-7) | 8,704 chunk rows, 8,704 with a donor (0 without) |

## Honest limits

- **All 34 placed tiles are `byte-copy`; zero `chunk-stitch` tiles in this bounded run.** The seed
  tiles are blank development tiles (no root ADT / all-zero chunk-dump) with no matchable dev
  signal, so the ledger has no rows for them and the only faithful source is the Spec 318 verified
  whole-tile donor. The chunk-stitch path (per-chunk zarr composition, Z-anchor to the dev
  chunk-dump base, flat holes, `FeatherNeighbourRing` semantics, WDT/WDL/manifest) is exercised by
  the synthetic end-to-end test `DevelopmentChunkStitchTests.Assemble_ChunkStitchTile_IsDeterministicAndValid`
  (15/15 focused tests pass), not by real data in this run.
- **Plan chunk coverage is 0 sourced / 8,704 holes.** That is the honest chunk-level verdict for
  these tiles: the whole-tile transfer rests on Spec 318 minimap correlation (0.92–0.996), not on
  per-chunk signal matching. The manifest records every chunk as `byte-copy` with its donor
  tile/chunk.
- **Six Northrend `+7,+19` region tiles (33_44, 34_44, 35_44, 35_45, 36_44, 36_45) were not in the
  Spec 318 transfer CSV**; their donor ADTs were resolved from the 3.0.1 client MPQs during this
  run (36_43 was already in the CSV). All six resolved and validated.
- **No minimap export** in this pass (tasks.md T019 mentions it; the operator's task list scoped
  T019 to `manifest.parquet`). The export folder is viewer-loadable for terrain/objects but has no
  `minimaps/` directory.
- **No placements on chunk-stitch tiles** by design (mixed donors make placement transfer unsound;
  the zarr `mddf`/`modf` signal gap is the T063 finding). Byte-copy tiles carry the donor's
  placements verbatim.
- **Viewer verdict is operator-owned.** This receipt proves structure, determinism and provenance
  only — not runtime, visual or client behaviour.
- The whole scored ledger (271 tiles, dominated by one 0.5.3 Azeroth donor tile) was deliberately
  not assembled; that is the US3 iteration loop's job.
