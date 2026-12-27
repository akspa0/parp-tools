# Wayfinder T5 — Canonical Paired Benchmark for No-WDL Candidates (2026-12-27)

**Question:** Freeze a 4×4 spatial-block train/val split over the 1,241 real paired tiles plus a
pseudo-WDL evaluation set derived from the 266 real `h_mcvt` tiles, with a manifest of PM4 Z
anchors and DXT1 endpoint files, so T1–T4 compare on identical data.

**Resolution:** LANDED. Benchmark `no-wdl-v1` frozen at
[`output/minimap-lab/benchmarks/no-wdl-v1/`](../../../output/minimap-lab/benchmarks/no-wdl-v1/).

## Implementation

- [`no_wdl_benchmark.py`](../../../data-harvester/src/harvester/v60/no_wdl_benchmark.py): canonical
  corpus guard (`source_minimap` and non-null `source_adt` must both contain
  `original_development`), `freeze_split` (exact parity with
  [`v325_trestle_residual.spatial_block_split`](../../../data-harvester/scripts/v325_trestle_residual.py:77)),
  `discover_tiles`, `build_benchmark`, `verify_benchmark`.
- [`v325_build_no_wdl_benchmark.py`](../../../data-harvester/scripts/v325_build_no_wdl_benchmark.py):
  CLI with `--check` drift verification.
- [`test_v325_no_wdl_benchmark.py`](../../../data-harvester/tests/v60/test_v325_no_wdl_benchmark.py):
  6 focused tests (canonical guard, split parity/leak-freedom, roles/tiers/neighbors, manifest
  write, pseudo-WDL/blank overlap, drift detection).

## Split design

The 4×4 block split is anchored on the **266 non-flat `h_mcvt` tiles** with `block_size=4`,
`val_fraction=0.2`, `seed=325` — the exact algorithm and seed of the landed trestle residual
trainer — yielding **19 val blocks, 212 train / 54 val** (exact parity with the 60-epoch GPU run).
Every other tile inherits its split from its 4×4 block, so no block crosses train/val anywhere in
the 1,890-tile benchmark.

| Set | Count | Train / Val |
|---|---:|---:|
| All canonical minimap tiles | 1,890 | 1,657 / 233 |
| Real paired WDL (`h_wdl_257.npy`) | 1,241 | 1,022 / 219 |
| Non-flat `h_mcvt` (split anchor) | 266 | 212 / 54 |
| Pseudo-WDL eval (`pseudo_wdl_eval.txt`, all non-flat `h_mcvt`) | 266 | 212 / 54 |
| No-WDL target (`no_wdl_target`, non-blank) | 611 | — |
| Tier 1 (≥1 cardinal WDL neighbor) | 48 | — |
| Tier 2 (zero cardinal WDL neighbors) | 563 | — |
| Tier 3 (`blank_minimap`, `luma_std < 0.01`) | 107 | — |

Six of the 266 non-flat `h_mcvt` tiles have blank minimaps: their exclusive training `role` is
`blank_minimap` and they appear in `blank_minimap.txt`, while `pseudo_wdl_eval.txt` still lists
all 266 real-height tiles (their height supervision is valid even when the minimap is blank).
Of the 107 blank-minimap tiles, 69 have real WDL and 38 do not. The 48/563 tier counts are the
non-blank subsets of the 59 neighbor-continuation and 590 zero-neighbor no-WDL tiles measured in
[`no-wdl-hole-2026-12-27.md`](no-wdl-hole-2026-12-27.md).

## Frozen artifacts

- `manifest.json` — version, canonical corpus, split parameters + `val_blocks`, counts, per-tile
  rows (`stem`, `x`, `y`, `block`, `split`, `role`, `tier`, `has_real_wdl`, `has_h_mcvt`,
  `h_mcvt_std`, `luma_std`, `cardinal_wdl_neighbors`, `dxt1_endpoint_file`).
- `splits/{train,val,paired_wdl,pseudo_wdl_eval,no_wdl_targets,tier1_neighbor,tier2_zero_neighbor,tier3_blank,blank_minimap}.txt`
  — sorted stem lists.
- `pm4_z_anchors.json` — verbatim copy of the T2 report
  ([`t2-pm4-z-anchors.json`](../../../output/tmp/t2-pm4-z-anchors.json)): 1,254,664 combined
  distinct anchors, 19/590 zero-neighbor no-WDL tiles with ≥1 anchor, MPRL MAE 1.816 yd on
  4,918 XY-sampled residuals.
- `dxt1_endpoints.manifest.json` — 1,241 canonical `<stem>.npz` paths under `dxt1_endpoints/`,
  `status: pending_t1`. T1 must write the 64×64 endpoint-pair fields to these exact paths from
  raw mip-0 BLP2/DXT1 blocks via `MpqArchiveCatalog` (client MPQ read, operator-owned).

## Commands and exit status (§9.2)

| Command | Exit | Real output |
|---|---:|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v60/test_v325_no_wdl_benchmark.py -q` | 0 | `6 passed in 2.86s` |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v60/no_wdl_benchmark.py scripts/v325_build_no_wdl_benchmark.py tests/v60/test_v325_no_wdl_benchmark.py` | 0 | `All checks passed!` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_build_no_wdl_benchmark.py` | 0 | `{"tiles": 1890, "train": 1657, "val": 233, "paired_wdl": 1241, "pseudo_wdl_eval": 266, "no_wdl_target": 611, "tier1_neighbor": 48, "tier2_zero_neighbor": 563, "tier3_blank": 107, "blank_minimap": 107, "val_blocks": 19, "version": "no-wdl-v1"}` |
| `cd wow-viewer/data-harvester && uv run python -u scripts/v325_build_no_wdl_benchmark.py --check` | 0 | `{"ok": true, "version": "no-wdl-v1", ...}` |
| `cd wow-viewer/data-harvester && uv run pytest tests/v60 -q` | 0 | `352 passed, 1 skipped in 29.32s` |

Whole-tree `uv run pytest -q` has pre-existing collection errors from duplicate test basenames
(`tests/v317/test_curation.py`, `test_prior.py`, `tests/v318/test_evaluate.py`) and whole-tree
`uv run ruff check .` reports 2,170 pre-existing errors; neither is caused by this slice. The
three new/changed Python files pass `ruff` cleanly.

| Criterion | Evidence | Result |
|---|---|---|
| 4×4 leak-free split over 1,241 paired tiles + 266 real `h_mcvt` tiles | `manifest.json` `split.val_blocks` (19), 212/54 parity on 266 non-flat `h_mcvt`; `test_freeze_split_is_leak_free_and_matches_landed_trestle_split` | PASS |
| PM4 Z-anchor manifest | `pm4_z_anchors.json` byte-identical to T2 report; `manifest.json` `pm4_z_anchors` summary | PASS |
| DXT1 endpoint file manifest | `dxt1_endpoints.manifest.json` 1,241 `pending_t1` paths | PASS |
| Canonical corpus only | `canonical_source_ok` guard + `test_canonical_corpus_guard`; 1,890 tiles all from `original_development` | PASS |
| Drift detection | `test_verify_benchmark_detects_split_drift`; `--check` exit 0 | PASS |

Proof boundary: read-only corpus enumeration + frozen manifest/split files + focused tests. No
GPU training, MPQ harvest, DXT1 endpoint extraction, viewer, or real-client proof is claimed.
