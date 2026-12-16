# Alpha-mask-guided swath discovery — receipt (2026-12-16)

**Purpose**: land Spec 319 Amendment A2 first slice — discovery + ledger + contact sheet, with
**no writer changes**. Alpha is the primary signal; height/minimap are cross-checks only. The
per-chunk exact-hash ledger is demoted to a candidate source, not a placement authority.

## What changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v319/swaths.py` | New module: `load_dev_alpha_grid` (delegates to the proven `chunkledger.load_dev_alpha`), `alpha_key_grid` (reuses `v316.pastes.alpha_key_grid` / `chunk_alpha_signature` verbatim), `discover_swaths` (4-connected grown blocks, empty chunks skipped, optional documented `key_alias` near-key tolerance), `query_swath` (constant-offset donor-block match against `blocks.parquet` + `instances.parquet`, rarity-weighted deterministic ranking), `minimap_crop_corr` (mean-removed RGB cosine on the swath crop), plus dev/donor minimap and donor-alpha loaders. |
| `data-harvester/scripts/v319_swath_match.py` | New CLI: `--dev-alpha-dir --atlas-dir --minimap-dir --donor-root --out --min-chunks --min-corr --tiles` (+ `--top --archive --limit`); writes `swath-ledger.parquet` and `swath-summary.json`. |
| `data-harvester/scripts/v319_swath_contact.py` | New CLI: four-panel contact sheet (dev alpha / donor alpha / dev minimap / donor minimap) for the top N ledger rows. |
| `data-harvester/tests/v319/test_swaths.py` | New tests: alpha round-trip + signature reuse, synthetic block discovery, synthetic atlas query, synthetic minimap crop corr, no-single-chunk invariant, key-alias tolerance, partial-offset rejection. |
| `data-harvester/scripts/v319_mcnk_position_probe.py` | Trailing newline added so the required `ruff check scripts/v319_*.py` gate passes (pre-existing W292). |

## Verification

| Command | Exit | Result |
|---|---:|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v319 -q` | 0 | 71 passed in 2.12s |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v319 tests/v319 scripts/v319_*.py` | 0 | All checks passed |
| `uv run python scripts/v319_swath_match.py --dev-alpha-dir ../output/tmp/v319/dev-alpha --atlas-dir ../output/zarr/donor-archive/pastes-alpha --minimap-dir ../output/tmp/v317-real/minimaps-fixed --donor-root ../output/tmp/v318/minimaps-335-full --archive ../output/zarr/donor-archive --out ../output/tmp/v319/swath-ledger --min-chunks 4 --min-corr 0.5` | 0 | 57 tiles, 28 swaths, 10 with candidates, 63 rows, 6 verified |
| `uv run python scripts/v319_swath_contact.py --ledger ../output/tmp/v319/swath-ledger/swath-ledger.parquet --dev-alpha-dir ../output/tmp/v319/dev-alpha --minimap-dir ../output/tmp/v317-real/minimaps-fixed --donor-root ../output/tmp/v318/minimaps-335-full --archive ../output/zarr/donor-archive --out ../output/tmp/v319/swath-contact.png --top 12` | 0 | 63 ledger rows; rendered top 12 |

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Alpha signature is not reinvented | `alpha_key_grid` calls `v316.pastes.alpha_key_grid`; test asserts equality with `chunk_alpha_signature` on a painted chunk. |
| Swaths are contiguous multi-chunk blocks | `discover_swaths` grows 4-connected equal-key blocks via `v316.pastes.grow_blocks`; synthetic test yields one 6-chunk 3×2 swath; invariant test confirms no swath below `min_chunks` and no single-chunk placement. |
| Constant-offset donor match | `query_swath` requires every swath chunk to map into one donor block under one `(dev_row - donor_row, dev_col - donor_col)` translation; synthetic atlas test recovers offset `(-4,-6)`; oversized-shape test returns no candidate. |
| Minimap is a cross-check gate, not the driver | All 63 candidates are alpha-matched first; `minimap_crop_corr` then gates them. 57 fail (`below_minimap`), 6 pass at `min_corr=0.5`. |
| Determinism | Rows sorted by `(dev_y, dev_x, -chunk_count, key, rect, donor address, offset)`; candidates ranked by `(-matched, -rarity, build, map, tile, offset)`; atlas tables cached per resolved path. |
| No writer changes | No C# file, Spec 318 code, ADT/WDT/WDL writer or stitch plan touched. |

## Bounded real run

- **Dev alpha tiles**: 57 (`output/tmp/v319/dev-alpha`).
- **Swaths discovered**: 28 (all ≥ 4 chunks; sizes 4, 5, 6 and 22).
- **Swaths with atlas candidates**: 10.
- **Candidate rows**: 63 (37 from `0_5_3_3368` / Azeroth, 26 from `3_0_1_8303` / Northrend).
- **Passing the minimap crop gate (`corr >= 0.5`)**: 6 rows, all on dev tile `48_24`, a 4-chunk swath
  (key `5f70bf18a0860070`, rect rows 7–8 × cols 3–5).
- **Top donor maps (verified rows)**: Azeroth 5, Northrend 1.
- **Best single match**: dev `48_24` → `3_0_1_8303` Northrend `43_32`, offset `(6,0)`, 4/4 chunks,
  minimap crop corr **0.8813**. The same swath also matches `0_5_3_3368` Azeroth `30_56` at five
  nearby offsets with corr 0.72–0.83 — a genuine ambiguity the eye sheet exposes.
- **Contact sheet**: `output/tmp/v319/swath-contact.png` (top 12 rows, four panels each).
- **Ledger**: `output/tmp/v319/swath-ledger/swath-ledger.parquet`; summary
  `output/tmp/v319/swath-ledger/swath-summary.json`.

## Honest limits

- The 22-chunk swaths are the generic default-alpha paint; they produce many atlas candidates but
  every one fails the minimap gate. Rarity weighting demotes them but does not remove them — the
  eye gate is what rejects them.
- Only 6 candidate rows pass at `min_corr=0.5`, all from one dev tile and one 4-chunk swath. This is
  a discovery slice, not a placement set; no ADT was written and no viewer verdict was sought.
- The 0.5.3 donor minimaps come from zarr `minimap_rgb`; 3.0.1/3.3.5 donors come from the
  `minimaps-335-full` PNG tree. The two sources are not guaranteed to share a colour response, so
  cross-era correlations are comparative, not absolute.
- Near-key tolerance is an explicit `key_alias` mapping, not a hash-distance computation: the
  signature is a sha256 prefix, so "near" must be supplied by the caller from the quantised alpha
  block. Default is exact equality, matching the atlas.

## Next bounded step

Operator eye-review of `output/tmp/v319/swath-contact.png` to confirm or reject the six verified
rows and the Azeroth/Northrend ambiguity. If accepted, the next slice wires swath placements into
the US2 stitch plan (replacing per-chunk votes) — still no writer change until that plan is signed
off. No training, GPU or real-client proof in this slice.
