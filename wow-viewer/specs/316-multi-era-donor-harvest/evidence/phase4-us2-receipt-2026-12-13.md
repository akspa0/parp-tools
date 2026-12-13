# Receipt — Spec 316 Phase 4 US2 (T017–T021)

**Date**: 2026-12-13 · **Scope**: single request object, three-stage correlation,
`correlate-query`. **No operator-owned run was executed.**

## 1. Files changed

| file | purpose |
|---|---|
| `data-harvester/src/harvester/v316/correlate.py` | D4 transforms, MCVT→17×17 grid, Z-scale fit, WDL/minimap signatures, candidate generation, chunk verification, PasteBlock aggregation, archive loader, `run_correlation`, `query_blocks` |
| `data-harvester/src/harvester/v316/addressing.py` | `query()` request object (exact address → object resolution → exact-match → embedding stage) |
| `data-harvester/scripts/v316_dataset.py` | real `correlate`, `correlate-query`, `query` verbs (dry-run default for `correlate`) |
| `data-harvester/tests/v316/test_correlate.py` | 11 tests: geometry, signatures, candidates, verification, block split, archive run, request object |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `uv run pytest tests/v316 -q` | 0 | `76 passed in 14.12s` |
| `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py` | 0 | `All checks passed!` |
| `uv run python scripts/v316_dataset.py correlate ... --apply` | 0 | `{"tiles":2,"candidates":1,"pairs":1,"chunk_matches":256,"blocks":1,"candidate_sources":{"wdl-hash":1,...},"wall_clock_s":0.586}` |
| `uv run python scripts/v316_dataset.py correlate-query ... --dst-map MapB` | 0 | one block: `transform_id=0`, `z_scale=1.0`, `member_chunks=256`, `coverage_fraction=1.0`, `provenance_level=exact` |
| `uv run python scripts/v316_dataset.py query ...` | 0 | `stages_used=["exact-address","object-resolution","embedding"]`, address `3_0_1_8303/MapA/12_28/53/mcvt`, object `resolved=false` with reason, `similar=[]` with Phase 5 note |

## 3. Criterion → evidence

| criterion | evidence |
|---|---|
| T017 single request object | `test_query_request_object`: exact address resolved, object selector returns `resolved=false` + terrain address, embedding stage returns `similar=[]` with a reason; `query_meta.wall_clock_s` recorded |
| T018 candidate generation | `test_generate_candidates_uses_wdl`: identical WDL → candidate, different seed → no candidate; `test_wdl_signature_is_d4_canonical` proves the signature is invariant under all 8 transforms |
| T019 chunk verification | `test_verify_chunk_pair_identity_and_rotation`: identity → transform 0, z=1, RMSE 0; rot90 → transform 1, RMSE 0; `test_verify_pair_and_blocks` → 256 matches, `status=matched` |
| T020 PasteBlock aggregation | `test_verify_pair_and_blocks` → one block, 256 members, transform 0, `provenance=exact`; `test_aggregate_splits_on_transform` → forcing half the matches to transform 1 yields **two** blocks, never a mixed block (315 A1) |
| T021 correlate-query | CLI run above returns the block by `dst_map`; `query_blocks` filters by map/coverage/provenance |
| FR01b archive-only | `run_correlation` reads only `revisions/<rev>/signals/*` and `catalog.parquet`; no client archive is opened |
| A1 no mixed transforms | `aggregate_paste_blocks` groups by `(transform_id, round(z_scale,3))` before connected-component growth; the split test proves it |

## 4. Deviations and dated notes

- **Blocks are per tile pair.** `PasteBlock.src_tile_span`/`dst_tile_span` are the single
  tile of the pair. Multi-tile spans require merging blocks across tile pairs and are
  deferred; the contract's bbox fields are populated with the tile id.
- **Object resolution is declared, not stored.** `mddf`/`modf` are ragged kinds whose
  storage lands in Phase 7; the request object returns `resolved=false` with the reason and
  the resolved terrain address rather than a fabricated placement row.
- **Embedding stage is empty until Phase 5.** `units` adds the stage and returns
  `similar=[]` with `embedding_note`; it never suppresses or reorders exact matches.
- **Minimap candidate source needs `minimap_rgb`.** The exporter does not emit minimaps yet,
  so the CLI run used `wdl-hash` only (`candidate_sources.minimap-hash=0`). The descriptor
  and similarity functions are implemented and tested.
- **`build_id` is read from the revision attrs.** `TileSignals.build_id` is the canonical
  build id, not the revision id, so correlation rows name the build.

## 5. Operator-owned work still open

T015/T016 (real harvest runs), T024 (GPU fine-tune), and every real-client G5 proof remain
operator-owned. This receipt proves the Phase 4 machinery on synthetic tiles and the CLI
seam only.
