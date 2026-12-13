# Receipt — Spec 316 Phase 5 US2b (T022–T025)

**Date**: 2026-12-13 · **Scope**: embedding index, exact search, query path, fine-tune lane
preparation, T025 gate. **The GPU fine-tune (T024) was not run; it is operator-owned.**

## 1. Files changed

| file | purpose |
|---|---|
| `data-harvester/src/harvester/v316/embed.py` | `EmbeddingEntry`, `model_key`, L2 normalization, deterministic pattern vector, Zarr v3 `vectors` + `index.parquet` + `meta.json`, exact brute-force `search`, `benchmark` |
| `data-harvester/src/harvester/v316/addressing.py` | embedding stage in `query()` (`_embedding_query`, `_newest_model_key`); suggestions never suppress exact matches |
| `data-harvester/scripts/v316_dataset.py` | real `embed` verb (dry-run default) and `query --similar-to` |
| `data-harvester/scripts/v316_finetune_embedding.py` | T024 lane: dataset export + guarded unsloth launch (operator-owned) |
| `data-harvester/tests/v316/test_embed.py` | 7 tests: normalization, pattern vector, build/search, cold restart, p95 gate, query embedding stage |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `uv run pytest tests/v316 -q` | 0 | `83 passed in 14.03s` |
| `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py scripts/v316_finetune_embedding.py` | 0 | `All checks passed!` |
| `uv run python scripts/v316_dataset.py embed --archive ... --unit cell-shape --apply` | 0 | `{"rows":2,"dim":256,"model_key":"pattern-fallback@v1#","unit":"cell-shape"}` |
| `uv run python scripts/v316_dataset.py query ... --similar-to 3_0_1_8303/MapA/12_28/53/mcvt` | 0 | exact address first; `similar` has 2 rows with `authority:"suggestion"`, `model_key:"pattern-fallback@v1#"`, `query_meta.model_key` set |

## 3. Criterion → evidence

| criterion | evidence |
|---|---|
| T022 embedding index | `test_build_and_search`: 3 rows, `vectors` shape `(3,3)`, `index.parquet` loads, top result is the exact vector with score 1.0; `test_model_key` proves `model@revision#finetune_run` |
| T023 query path | `test_query_embedding_stage`: exact address returned first, `similar` non-empty with `authority:"suggestion"`, `query_meta.model_key` set; CLI run above |
| T024 fine-tune lane prepared | `scripts/v316_finetune_embedding.py` exports the dataset and prints the exact command; `--apply` requires `--model-path`/`--out-model-dir` and refuses without `unsloth`; the GPU run is operator-owned |
| T025 warm p95 < 1 s | `test_benchmark_p95_under_one_second`: 100 vectors, 20 queries, `p95_s < 1.0` |
| T025 cold restart identical | `test_cold_restart_identical` and `benchmark.cold_restart_identical` compare two independent loads |
| T025 exact-match authority | `query()` returns `addresses` before `similar`; `similar` rows carry `authority:"suggestion"` and never reorder the exact stage |
| E1–E5 (data-model §10) | `vectors.shape == [len(index), D]`; one row per `(model_key, unit, address)`; L2-normalized at write; units never mixed in one ranking; suggestions never authorize writes |

## 4. Deviations and dated notes

- **The pattern vector is a fallback, not a Gemma embedding.** `pattern_vector` is a
  deterministic block-averaged descriptor used to prove the index/query path. The real
  embedding model and its fine-tune are T024 (operator GPU); the fallback is labelled
  `pattern-fallback` and never presented as a model embedding.
- **Index directory names are sanitized.** Canonical keys contain `@`/`#`, which TensorStore's
  file driver rejects; `_safe_dir` maps them to `_` and `meta.json` keeps the canonical
  `model_key`. `_newest_model_key` returns the canonical key from metadata.
- **Full-archive p95 is operator-owned.** The gate test proves the path on 100 vectors; the
  full-archive measurement requires the operator's harvest and is recorded in the T025
  receipt when that run happens.
- **`texture-descriptor` has no producer yet.** The unit is accepted by the index/query API;
  the texture-PNG lane (Phase 7) supplies its patterns.

## 5. Operator-owned work still open

T015/T016 (real harvest runs), T024 (GPU fine-tune), and every real-client G5 proof remain
operator-owned. This receipt proves the Phase 5 machinery on synthetic data and the CLI seam.
