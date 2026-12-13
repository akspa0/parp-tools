# Receipt — Spec 316 Phase 6 US3 (T026–T027)

**Date**: 2026-12-13 · **Scope**: archive-only reconstruction and byte-parity proof.
**The real-client ADT parity and Spec 315 gates are operator-owned and were not run.**

## 1. Files changed

| file | purpose |
|---|---|
| `data-harvester/src/harvester/v316/replay.py` | `reconstruct_tile`, `reconstruct_map`, `compare_payloads`, `source_reads` guard |
| `data-harvester/scripts/v316_dataset.py` | `replay` verb (dry-run default) |
| `data-harvester/tests/v316/test_replay.py` | 5 tests: byte parity, map manifest, dry-run, missing tile, kind filter |

## 2. Commands and exit status

| command | exit | output |
|---|---|---|
| `uv run pytest tests/v316 -q` | 0 | `88 passed in 32.24s` |
| `uv run ruff check src/harvester/v316 tests/v316 scripts/v316_dataset.py scripts/v316_finetune_embedding.py` | 0 | `All checks passed!` |
| `uv run python scripts/v316_dataset.py replay --archive ... --rev-id ... --map MapA --out-dir ... --apply` | 0 | `{"tiles":1,"signals":258,"source_reads":0,"dry_run":false}` |

## 3. Criterion → evidence

| criterion | evidence |
|---|---|
| T026 archive-only reconstruction | `reconstruct_tile` reads only `catalog.parquet` and `revisions/<rev>/signals/*`; `test_reconstruct_tile_byte_parity` reconstructs 258 signals and `compare_payloads` returns `[]` |
| T026 zero source reads | `source_reads()` is 0 in every test and in the CLI summary; the module has no client-path code |
| T027 byte parity | `test_reconstruct_tile_byte_parity` compares every reconstructed payload to the original frame payload byte-for-byte |
| T027 map replay | `test_reconstruct_map_writes_manifest`: one tile, 258 signals, `Northrend_12_28.json` + `manifest.json` written |
| T027 dry-run | `test_reconstruct_map_dry_run`: no output directory created |
| T027 kind filter | `test_reconstruct_kind_filter`: only `height_257` reconstructed, payload shape `(257*257,)` |

## 4. Deviations and dated notes

- **Replay emits signal JSON, not ADTs.** The Python side reconstructs the stored
  payloads; the C# `LkAdtWriter` turns them into ADTs. The ADT-level Spec 315 gates
  (`adt validate`, MCVT gate, determinism) need that writer and a real client reference,
  so they remain operator-owned.
- **Real-client parity is operator-owned.** The synthetic parity proof compares against the
  frames that produced the archive. The direct-from-client reference for a pinned revision
  requires the operator's client root and is recorded in the T027 receipt when that run
  happens.
- **`source_reads` is a module counter, not a sandbox.** It proves this module never opens a
  client path; the CLI `verify --no-source-reads` remains the archive-level guard.

## 5. Operator-owned work still open

T015/T016 (real harvest runs), T024 (GPU fine-tune), the real-client ADT parity and Spec 315
gates, and every real-client G5 proof remain operator-owned.
