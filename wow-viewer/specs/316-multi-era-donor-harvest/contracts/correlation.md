# Contract: cross-map correlation output

**Feature**: 316 Multi-era donor harvest · **Date**: 2026-12-12 ·
**Consumers**: Spec 315 brush matcher (Amendments A1/A4), whole-tile donor transfer, macro-paste
review, operator receipts · **Transport**: CLI + Parquet/JSON files — no HTTP.

Authority: [`../research.md`](../research.md) R7 (three-stage design), R8 (Z-scale and transform);
[`../data-model.md`](../data-model.md) §9.

---

## 1. What this contract delivers

For **every map pair across every build**, the archive pre-computes matched MCVT + WDL data pairs
under all 8 D4 transforms with a fitted Z scale, joined with AreaID and MCNK flag evidence and
minimap-similarity scores (FR01b). Consumers query the result instead of re-scanning archives.

Three tables, one run:

| table | grain | answers |
|---|---|---|
| `pairs.parquet` | tile pair | which tiles look like copies of each other, and why |
| `chunk-matches.parquet` | chunk pair | which chunks match, under which transform and scale |
| `blocks.parquet` | paste block | which contiguous region is one macro paste (A1/A4) |

## 2. Invocation

```powershell
# from wow-viewer/data-harvester (uv env)
uv run python -m harvester.donor_archive correlate `
  --archive ../output/zarr/donor-archive `
  --rev-ids 0_5_3_3368,2_0_1_xxxxx,3_0_1_8303,3_0_1_8334,3_0_1_8391,3_3_5_12340,4_0_1_xxxxx `
  [--maps all] `
  [--candidate-sources wdl-hash,minimap-hash] `
  [--include-embeddings] `
  [--min-chunk-matches 4] `
  [--out-dir ../output/zarr/donor-archive/correlations] `
  [--dry-run] `
  [--limit-pairs <n>]
```

- `--rev-ids` — the revisions to correlate; every ordered pair of maps across these revisions is
  considered (including a map against itself in a different build).
- `--candidate-sources` — which cheap signals generate candidates. `wdl-hash` and `minimap-hash` are
  the defaults; `embedding` is opt-in and requires a complete embedding space.
- `--min-chunk-matches` — a tile pair below this count is recorded `weak`, not dropped.
- `--dry-run` — report candidate counts and estimated work; write nothing.
- `--limit-pairs` — bounded sample for agent-side validation; full sweeps are operator-owned.

## 3. Stage behaviour (fixed order, recorded in `run.json`)

1. **Candidate generation.** Per-tile WDL signature (17×17 outer + 16×16 inner, D4-canonicalized,
   quantized to 8-bit codes) joined on exact/near-exact buckets; minimap descriptor (32×32 luma,
   D4-canonicalized) bucket join; optional embedding ANN. Each candidate row records
   `candidate_source`.
2. **Chunk verification.** Per-chunk MCVT match under all 8 D4 transforms with a least-squares
   Z-scale fit through the origin; joined with AreaID equality, MCNK flag agreement and chunk-local
   minimap similarity. Acceptance: `|z_scale − 1| ≤ 0.5` **or** residual RMSE ≤ 0.5 yd.
3. **Block aggregation.** Contiguous chunk/tile matches sharing exactly one
   `(source region, transform_id, z_scale)` collapse into a `PasteBlock`. A candidate block that
   would mix transforms is **split**, never merged (A1: no mixture of fitted and unfitted chunks
   inside one region).

## 4. Output — `pairs.parquet`

| column | type | notes |
|---|---|---|
| `pair_id` | str | stable hash of the ordered pair + run |
| `src_build`, `src_map`, `src_tile` | str | source side |
| `dst_build`, `dst_map`, `dst_tile` | str | target side |
| `candidate_source` | str | `wdl-hash` \| `minimap-hash` \| `embedding` |
| `wdl_signature_distance` | float | quantized-code distance |
| `minimap_similarity` | float | 0..1 |
| `chunk_matches` | int | after verification |
| `best_transform_id` | int | 0..7 |
| `best_z_scale` | float | fitted |
| `status` | str | `matched` \| `weak` \| `rejected` |

## 5. Output — `chunk-matches.parquet`

| column | type | notes |
|---|---|---|
| `pair_id` | str | FK to `pairs.parquet` |
| `src_chunk`, `dst_chunk` | int | 0..255 |
| `transform_id` | int | 0..7 D4 |
| `transform_matrix` | list[int8] | 2×2 plus offset — the transform is reproducible from the row |
| `z_scale` | float | least-squares slope through origin |
| `z_scale_residual_yd` | float | RMSE of the fit |
| `n_anchors` | int | finite anchors used |
| `mcvt_rmse_yd` | float | post-transform residual |
| `area_id_match` | bool | AreaID equality |
| `mcnk_flags_agree` | bool | flag-band agreement |
| `minimap_similarity` | float | chunk-local score |
| `status` | str | `unique` \| `ambiguous` \| `flat` \| `absent` |

`ambiguous`, `flat` and `absent` are retained and distinguishable — never collapsed into `weak`
(US2b: flat, absent, ambiguous and conflicting candidates stay distinguishable).

## 6. Output — `blocks.parquet`

| column | type | notes |
|---|---|---|
| `block_id` | str | stable hash of member set + transform + z_scale |
| `src_build`, `src_map`, `src_tile_span` | str | source region bbox |
| `dst_build`, `dst_map`, `dst_tile_span` | str | target region bbox |
| `transform_id`, `z_scale` | int/float | one transform per block |
| `member_chunks` | int | member `ChunkMatch` count |
| `coverage_fraction` | float | members / bbox chunks |
| `evidence` | struct | mean MCVT RMSE, AreaID agreement rate, flag agreement rate, minimap similarity |
| `provenance_level` | str | `exact` \| `strong` \| `weak` |

## 7. Output — `run.json`

Records: `corr_run_id`, input `rev_ids`, candidate thresholds, acceptance rule, per-stage wall-clock,
candidate counts per source, output row counts, and the archive `schema_version`. A correlation run is
reproducible from this file alone.

## 8. Querying the result

```powershell
uv run python -m harvester.donor_archive correlate-query `
  --archive ../output/zarr/donor-archive `
  --corr-run <corr_run_id> `
  [--dst-map development] `
  [--src-map EmeraldDream] `
  [--min-coverage 0.5] `
  [--provenance exact,strong] `
  --out ../output/tmp/donor316/pastes-development.json
```

Returns `PasteBlock` rows with their member `ChunkMatch` rows and the evidence struct. This is the
query Spec 315 A4's minimap-first block sweep consumes instead of re-scanning archives.

## 9. Exit codes

| code | meaning |
|---|---|
| 0 | run completed (including zero matches — reported honestly) |
| 1 | one or more input revisions are not `complete`, or a required signal kind is absent for a
requested map (named in the message) |
| 2 | usage/containment error |
| 3 | output directory already holds a run with the same id but different inputs (conflict) |

## 10. Acceptance hooks

- US2: a cross-map MCVT+WDL correlation query returns the known Emerald Dream → Development paste
  pairs with transform and Z scale; every result carries provenance.
- A1: no `PasteBlock` mixes transforms or Z scales (validation rule K2).
- A4: the minimap-first candidate source is present and its contribution is counted separately in
  `run.json`.
- FR01b: the sweep is pre-computed — a consumer query touches only `correlations/<run>/`, never a
  client archive (probed by `verify --no-source-reads`).
- Receipts: command + exit code + `run.json` + row counts → `specs/316-multi-era-donor-harvest/evidence/`.
