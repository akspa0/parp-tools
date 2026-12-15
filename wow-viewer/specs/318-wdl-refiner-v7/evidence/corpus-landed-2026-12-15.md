# Receipt — Spec 318 clean corpus builder (T001, T004, T005, T008–T011)

**Date**: 2026-12-15
**Status**: pass at source/evidence level. No depth maps were regenerated; no GPU jobs were run.

## Files changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v318/__init__.py` | new — package exports |
| `data-harvester/src/harvester/v318/corpus.py` | new — `CORE_SIGNALS`, `SampleRejectedError`, `CorpusSummary`, `read_tile_signals`, `validate_sample`, `attach_depth`, `build_corpus` |
| `data-harvester/src/harvester/v318/model.py`, `dataset.py`, `loss.py`, `infer.py`, `evaluate.py` | new — module stubs for later slices |
| `data-harvester/tests/v318/test_corpus.py` | new — 5 tests (clean sample, non-finite rejection, depth absent, depth attach by hash, synthetic archive build) |
| `data-harvester/scripts/v318_build_corpus.py` | new — CLI (`--archive`, `--out`, `--depth-dir`, `--max-tiles`, `--apply`) |

## Commands and exit status

| Command | Exit | Output |
|---|---|---|
| `uv run pytest tests/v318 -q` | 0 | `5 passed` |
| `uv run ruff check src/harvester/v318 tests/v318 scripts/v318_build_corpus.py` | 0 | `All checks passed!` |
| `uv run python scripts/v318_build_corpus.py --archive ../output/zarr/donor-archive --out ../output/tmp/v318/corpus-smoke --max-tiles 5 --apply` | 0 | `tiles_seen=5, tiles_written=4, tiles_rejected=1, depth_absent=4, depth_attached=0` |

## Real-archive smoke result

The 5 sampled tiles came from three revisions. Four were written with `depth_status: absent` (no depth dir supplied). One was rejected with the named reason `missing_signal:height_257` (the 3.3.5 Kalimdor tile genuinely lacks that signal). No silent drops.

Two validation rules were calibrated against the real archive:
- Zero-magnitude normals are valid (they mark absent vertices); only non-zero normals must be near unit length.
- Alpha 0.5.3 normals deviate up to ~0.10 in magnitude (the archive records `mcnr` unavailable at >0.08), so the tolerance is 0.15.

## Honest limits

- The depth prior is absent for all smoke samples; the operator will look for the ComfyUI output copies. No depth regeneration was attempted.
- The ragged signals (`mddf`, `modf`, `mtex_texture_paths`) are not loaded as arrays in this slice; they are recorded as present/absent in the archive manifest.
- The model, loss, dataset, inference, rebuild integration and evaluation modules are stubs; T012 onward will implement them.
- No viewer proof; the operator owns the visual verdict.
