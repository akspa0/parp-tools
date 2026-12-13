# Implementation Plan: 316 — Multi-era donor harvest into a TensorStore/Zarr v3 archive

**Branch**: `316-multi-era-donor-harvest` | **Date**: 2026-12-12 | **Spec**: [`spec.md`](spec.md)

**Input**: Feature specification from `specs/316-multi-era-donor-harvest/spec.md` (unmodified by this
pass). Planning artifacts: [`research.md`](research.md), [`data-model.md`](data-model.md),
[`contracts/ingest.md`](contracts/ingest.md), [`contracts/addressing.md`](contracts/addressing.md),
[`contracts/correlation.md`](contracts/correlation.md), [`quickstart.md`](quickstart.md).

## Summary

Harvest every map-attached data bit from the operator's five client families — 0.5.3, 2.0.1, 3.0.1
(three beta builds: 8303, 8334, 8391), 3.3.5, 4.0.1 — into **one revisioned TensorStore-backed Zarr
v3 archive** at `wow-viewer/output/zarr/donor-archive/`, seven revisions in total. C# frozen readers
decode client data and stream self-describing frames to a Python TensorStore writer over the
established length-prefixed stdout transport; Python owns the store, the index, the correlation
sweep and the embedding space. Every ADT, chunk, cell, placement, liquid instance, minimap tile,
texture and WDL grid is addressable by `(build, map, tile, chunk, kind)` alone, with raw source bytes
retained for lossless round-trips. The archive pre-computes cross-map MCVT + WDL correlations under
all 8 D4 transforms with fitted Z scale, aggregated into coherent **paste blocks** so Spec 315's
macro-paste discovery queries the store instead of re-scanning archives. Embedding-Gemma vectors
index cell-shape, tile-shape, texture and minimap descriptors for sub-second candidate ranking that
never overrides an exact match. **Amendment A12 (2026-12-13) right-sizes the signal corpus for the
current restoration work:** 33 required kinds, 6 derived-optional, and 26 deferred ML-only kinds
(the old v50/v60 loss/weight masks, object-occlusion chain and object-sieve rows). The full catalog
stays registered as the historical baseline; it is no longer the required set. Normals are required
for every era: `mcnr` raw plus the decoded `normal_xyz` grid, with `normal_mask`/`mcnr_mask_257`
as derived validity masks.

## Operator Intent Check

**Binding directives (2026-12-12), each mapped to where this plan honours it:**

| Directive | Where honoured |
|---|---|
| **A1** — output is the artists' macro pastes; coherent regions from AreaID + MCNK flags + minimap guidance; never a mixture of fitted/unfitted chunks inside a region | `PasteBlock` is a first-class stored entity ([`data-model.md`](data-model.md) §9.3); block aggregation splits on transform/scale mismatch (validation K2); [`contracts/correlation.md`](contracts/correlation.md) §3 stage 3 |
| **A2** — complete tiles carry MCCV + MCLY/MCAL textures + MDDF/MODF placements | `mccv_rgb`, `mcly_*`, `alpha_256`, `mddf`/`modf` are baseline kinds ([`data-model.md`](data-model.md) §13.2, §13.7); completeness is checked per tile in `verify --full` |
| **A3** — PM4/MPRR terrain-recovery lane reinstated; the past problem was our ADT writer (commit `8ca39743`) | `pm4_mprr` / `pm4_mprl` / `pm4_provenance` kinds (§13.8); MCNK header read at posX 0x68 / posY 0x6C / posZ 0x70 for every era (research R14) |
| **A4** — minimap-first tile-block discovery over the Zarr store | `minimap-hash` is a default candidate source in the correlation sweep; `minimap_rgb` / `minimap_rgb_1024` / `minimap_raw` are baseline kinds; `correlate-query` returns blocks for the A4 sweep |
| **Store contract** — multi-threaded Zarr-first harvest; direct addressing of any ADT/chunk/cell/signal by `(build, map, tile, chunk, kind)`; pre-computed cross-map MCVT+WDL correlations | research R2 (dense tile grid = O(1) addressing), R5 (worker model), R7 (correlation); [`contracts/addressing.md`](contracts/addressing.md); [`contracts/correlation.md`](contracts/correlation.md) |
| **Complete corpus (FR07)** — object masks at two levels + occlusion chain, WL\* liquid masks, all v50/v60 loss/weight masks stored as data, DBC-enriched metadata, minimap bytes at every era | [`data-model.md`](data-model.md) §13 is the completeness baseline, with an explicit recorded-gap table (§13.9) |
| **Boundary (FR09)** — TensorStore + Zarr v3 driver run in Python under `data-harvester/`; **no C# TensorStore plugin**; C# frozen readers stream records; embedding-Gemma fine-tuning per the unsloth guide against the operator's on-disk model library; GPU runs operator-owned | research R10, R13; Project Structure below; the C# side contains **zero** TensorStore references |
| **Texture interoperability** (operator directive received during this planning pass) — tileset images decoded to PNG, and object textures too, so segmentation models can be built for WoW data | research R12; `TextureAsset` entity ([`data-model.md`](data-model.md) §7); `texture_png` kind (§13.2) |

**Post-design re-check (Phase 1 done).** TensorStore zarr3 is the only storage engine and it runs in
Python only. The Parquet files are metadata *about* Zarr objects, not a competing store. The C# side
decodes and consumes; it never opens the store with a TensorStore binding. Embedding-Gemma is the
only embedding family named. Every performance claim is a measured number in a receipt. No intent
drift.

**One recorded tension (operator action, not a spec edit).** Spec 315 R7 says "C# TensorStore donor
datastore". FR09 supersedes that for the storage engine: C# reads the archive through the plain-file
Zarr v3 reader (research R13). No `spec.md` is modified by this pass; the operator should amend 315
R7 when convenient.

## Technical Context

**Language/Version**: Python 3.14.x (uv-managed env in `wow-viewer/data-harvester/`) for the archive,
ingest, index, correlation, embedding and query tooling; C# / .NET 10 for the stream exporter, the
DBC resolution and the plain-file Zarr v3 reader.

**Primary Dependencies**:

- `tensorstore` — the Zarr v3 (`zarr3`) driver with the `file` kvstore is the only write/read path
  for the archive. Spec 313's plan already adds it to
  [`pyproject.toml`](../../data-harvester/pyproject.toml); if that task has not landed, adding it is
  the first implementation step.
- `numpy` ≥2.0, `pyarrow` ≥24 — payload arrays and the Parquet index/manifest/correlation tables.
- `torch`, `transformers`, `huggingface_hub` — embedding-Gemma inference; `unsloth` for the
  operator-owned fine-tune lane.
- C# side: in-box `System.Text.Json` for `zarr.json` parsing in the plain-file reader; the existing
  DBCD/WoWDBDefs path for Cataclysm+ tables
  ([`DbcTableLoader.cs`](../../src/core/WowViewer.Core.IO/Dbc/DbcTableLoader.cs)) and
  [`DbcReader.cs`](../../src/core/WowViewer.Core.IO/Dbc/DbcReader.cs) for WDBC. **No TensorStore
  binding, no new NuGet package for storage.**

**Storage**: TensorStore Zarr v3 (`zarr3` driver, `file` kvstore) at
`wow-viewer/output/zarr/donor-archive/` (operator-supplied path allowed via CLI; write containment
per AGENTS §5 — never desktops, drive roots or OS temp). Parquet beside the arrays holds the index,
the three harvest ledgers, the DBC name tables, the correlation tables and the embedding index.

**Testing**: `pytest` under `data-harvester/tests/donor_archive/` (synthetic fixtures; real-client
checks are receipts); `dotnet test wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj`
for the exporter and the plain-file reader. Every runtime, throughput, latency and parity claim gets a
§9.2 receipt under `evidence/` — builds and unit tests never prove runtime behaviour.

**Target Platform**: Windows 11 Pro workstation, local SSD (NTFS), single operator; local-disk first
(sharding and object-store backends out of scope).

**Project Type**: library + thin CLIs (no service, no HTTP). Python package
`harvester.donor_archive`; C# exporter in `tools/inspect/`; plain-file reader in `WowViewer.Core.IO`.

**Performance Goals** (all measured, recorded in receipts):

- Direct-address read: **< 50 ms warm** per `(build, map, tile, chunk, kind)`.
- Embedding query: **< 1 s p95** warm over the full archive, identical results after a cold restart
  (spec success criterion 2).
- Ingest: bounded per build, throughput recorded as tiles/min and MB/s; a second pass on unchanged
  clients rewrites **0 signal bytes** (success criterion 1).
- Correlation sweep: bounded wall-clock recorded; candidate generation must keep the verified pair
  count far below the all-pairs count (the ratio is the receipt).
- Replay: archive-only reconstruction wall-clock recorded next to the direct-MPQ path.

**Constraints**:

- Write containment: all writes under `wow-viewer/output/` or an operator-supplied root; receipts
  under `specs/316-multi-era-donor-harvest/evidence/`.
- Client roots are runtime configuration; no machine-local client path in source, tests or docs
  (FR03, AGENTS §5). The operator's model library path (`J:\fresh\models\LLM\`) appears only as an
  operator note in [`research.md`](research.md) R10 and [`quickstart.md`](quickstart.md) §8.
- Frozen: every existing reader/writer, `AlphaWdtWriter.cs`, the 28-field precedence table, the
  Spec 315 gates. The archive is a new layer above them (FR10).
- No new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines. `Program.cs` gains
  at most a one-line dispatch for the new verb.
- Operator-owned (prepared commands only, never executed by the agent): full harvests, the
  correlation sweep, embedding generation, any fine-tune or GPU job, real-client reconstruction
  acceptance.
- Python work stays in `wow-viewer/data-harvester/` under `uv`; never launched from the repo root.

**Scale/Scope**: 5 client families → **7 build revisions**; ~100+ maps per build; up to 4,096 tiles
per map; 256 MCNKs per tile; ~40 baseline signal kinds plus raw custody; 8 D4 transforms per
correlation pair; 4 embedding units. One archive root; 8 CLI verbs (`ingest`, `finalize`,
`correlate`, `correlate-query`, `embed`, `fetch`, `query`, `verify`).

## Constitution Check (Gates)

*GATE: Must pass before Phase 0 research. Re-checked after Phase 1 design — see Operator Intent Check
above.*

| Gate | Verdict | Notes |
|---|---|---|
| I. Repo Independence | PASS | All code under `wow-viewer/` (`data-harvester/src/harvester/donor_archive/`, `src/core/WowViewer.Core.IO/DonorArchive/`, `tools/inspect/`). No path outside `wow-viewer/` referenced by source. |
| II. Library-First | PASS | The archive is a library (`harvester.donor_archive`); CLIs are thin argparse wrappers; the C# reader lives in `WowViewer.Core.IO` (format I/O home); the exporter is a bounded verb in `tools/inspect/`. Frozen readers are consumed, never duplicated. |
| III. Real-Data Validation | PASS | Ingest reads the real clients; every gate records commands, exit codes and measured numbers; sampled byte-identity against source signals and raw custody blobs is the integrity proof. |
| IV. Model Architecture / Evidence | PASS (operator-owned training) | No architecture is invented here. Embedding-Gemma is used as a frozen encoder; fine-tuning follows the unsloth guide, produces a new `model_key`, and every run records base model id + revision, dataset digest, hyperparameters and adapter digest. Training runs are operator-owned. |
| V. Streaming-First Dataset Pipeline | PASS | C# decode streams to the Python TensorStore writer over `donor-stream-v1`; the Zarr archive is the only on-disk artifact of ingest. No NPZ intermediate, no staging file format. |
| VI. No Game Client Path Assumptions | PASS | Every client root is an explicit CLI argument; the revision records the root fingerprint, never the raw machine path. |
| VII. Blizzard Containers Read-Only / Zarr v3 Own Storage | PASS | Client MPQ/CASC archives are opened **read-only** by the frozen readers; every write goes to the Zarr archive. Zero container writes. |
| Safety: read-only reference, frozen files | PASS | `gillijimproject_refactor/` untouched; `AlphaWdtWriter.cs` untouched; frozen readers consumed read-only; no `spec.md` modified by this pass. |
| One phase at a time / bite-sized plans | PASS | The delivery phases below are bounded; the later `tasks.md` pass keeps each phase ≤10 independently validatable steps with a named receipt. |
| God-class freeze & UI standard | PASS (N/A) | No viewer UI work; no `WorldScene`/`ViewerApp` members; no file above ~2,000 lines. |

Two deliberate deviations are recorded in Complexity Tracking (FR09's Python-owned store, and the
second C# read path). No gate is violated.

## Project Structure

### Documentation (this feature)

```text
specs/316-multi-era-donor-harvest/
├── spec.md                 # Binding specification (unmodified by this pass)
├── plan.md                 # This file
├── research.md             # Phase 0: R1–R16 decisions + open items
├── data-model.md           # Phase 1: entities, keys, validation, FR07 baseline
├── contracts/
│   ├── ingest.md           # donor-stream-v1 + ingest/finalize CLI
│   ├── addressing.md       # direct addressing, request object, embedding query
│   └── correlation.md      # pairs / chunk-matches / blocks output contract
├── quickstart.md           # Operator runnable path (PowerShell 7, uv, dry-run first)
├── checklists/requirements.md
├── tasks.md                # LATER pass (speckit-tasks) — not produced here
└── evidence/               # §9.2 receipts (created by implementation tasks)
```

### Source Code (repository layout for this feature)

```text
wow-viewer/data-harvester/
├── pyproject.toml                          # + tensorstore (if 313's T001 has not landed)
├── src/harvester/donor_archive/
│   ├── __init__.py
│   ├── schema.py                           # kinds, dtypes, shapes, addresses — single authority
│   ├── store.py                            # TensorStore zarr3 open/write/read helpers
│   ├── addressing.py                       # address parse/format, index arithmetic
│   ├── stream.py                           # donor-stream-v1 frame reader (D316)
│   ├── ingest.py                           # content-addressed skip, batch commits, resume
│   ├── finalize.py                         # COMPLETE.json + catalog publication
│   ├── index.py                            # Parquet index writers/readers
│   ├── manifest.py                         # sources / tiles / chunks / runs ledgers
│   ├── correlate.py                        # three-stage correlation sweep
│   ├── correlate_query.py                  # block/pair queries
│   ├── embed.py                            # embedding-Gemma inference + vector store
│   ├── finetune/                           # unsloth fine-tune lane (operator-owned runs)
│   ├── fetch.py                            # direct addressing
│   ├── query.py                            # request-object resolution
│   ├── verify.py                           # completeness, hashes, skip-rate, no-source-reads
│   └── cli.py                              # argparse: 8 verbs
└── tests/donor_archive/                    # pytest (synthetic fixtures; real-client = receipts)

wow-viewer/src/core/WowViewer.Core.IO/DonorArchive/
├── DonorArchiveAddress.cs                  # address parse/format (mirrors schema.py)
├── DonorArchiveReader.cs                   # plain-file Zarr v3 reader (no TensorStore)
└── DonorArchiveDbcResolver.cs              # DBC name resolution for ingest metadata

wow-viewer/tools/inspect/WowViewer.Tool.Inspect/
└── DonorArchiveExporter.cs                 # donor-archive-export verb (frozen readers, workers)
```

**Structure Decision**: Python owns the archive (write path, index, correlation, embeddings, query)
inside the data-harvester uv project per FR09 and AGENTS §5. C# owns decode (frozen readers, streamed
per constitution V), DBC resolution (AGENTS "data tooling is C#") and consumption (plain-file reader).
The Zarr archive on disk is the only interchange surface — no HTTP, no shared process, no C#
TensorStore binding. `Program.cs` gains at most a one-line dispatch; the exporter logic lives in
[`DonorArchiveExporter.cs`](../../tools/inspect/WowViewer.Tool.Inspect/DonorArchiveExporter.cs).

## Delivery Phases

Each phase is independently validatable with a named receipt. The later `tasks.md` pass expands these
into ≤10-step task groups.

1. **Foundations.** `schema.py` (kinds/dtypes/shapes/addresses), `store.py` (TensorStore zarr3
   helpers), `stream.py` (`D316` frame reader), `addressing.py`, the archive skeleton with
   `catalog.parquet`, and the C# `DonorArchiveAddress` mirror. Gate: a synthetic round-trip writes
   and reads one address through TensorStore and through the plain-file reader with identical bytes.
2. **Single-build vertical slice.** 0.5.3 (the hardest era: reversed tags, headerless MCNK) end to
   end on a bounded tile set: exporter → stream → ingest → finalize → `fetch`. Gate: direct address
   returns the exact source bytes; a killed run resumes with `objects_written ≈ 0` for completed
   tiles.
3. **All seven builds, full corpus.** Era normalization for `lk-monolithic` and `cata-split`
   (companion merge), the complete §13 kind set including raw custody, DBC name tables, and the
   texture PNG lane. Gate: FR07 baseline coverage report — every kind present or recorded-absent with
   a reason; FR03 accounting sums to the exporter inventory.
4. **Correlation sweep.** Candidate generation (WDL hash, minimap hash), chunk verification with D4 +
   Z-scale fit, block aggregation. Gate: the known Emerald Dream → Development paste pairs are
   returned with transform and Z scale; no block mixes transforms.
5. **Embeddings and the fine-tune lane.** Vector generation for the four units, exact brute-force
   query, determinism and latency gates; the unsloth fine-tune lane produces a new `model_key`
   without touching the base space. Gate: identical results after a cold restart; p95 < 1 s.
6. **Replay and acceptance.** Archive-only reconstruction with `verify --no-source-reads`, byte
   parity against the direct-from-client reference, and the Spec 315 gates unchanged. Gate: zero
   source reads; byte parity for the pinned revision.

## Phase 11 — Signal right-sizing (Amendment A12, 2026-12-13)

**Why.** The v50/v60 catalogs were the completeness baseline for a different job
(large-corpus ML training). The current work is donor-tile restoration and consumes a
much smaller set. Phase 11 makes that split explicit in code, coverage and the
exporter, so the remaining harvest is bounded by what the pipeline actually reads.

**Inputs.** [`contracts/signal-requirements.md`](contracts/signal-requirements.md)
(required / derived-optional / deferred, with consumer evidence), research R17,
[`data-model.md`](data-model.md) §13.10.

**Technical approach.**

1. `contracts.py` gains a `required` flag (or a `REQUIRED_KINDS` set) and a
   `DEFERRED_KINDS` set; the registry stays the single authority.
2. `coverage.py` reports `present` / `recorded-absent` / `deferred` /
   `not-harvested`; only a required kind with no rows is a gap.
3. `DonorArchiveExportSupport` gains `--kinds required` (new default) and keeps
   `--kinds all`; `raw_adt` becomes default-on for ADTs, `raw_wdt`/`raw_wdl` stay
   opt-in.
4. A real minimap harvest lane (`minimap_rgb` from the client BLP) is added because
   the correlation and atlas lanes require it and no lane writes it today.
5. **LK/Cata normals:** the LK exporter decodes MCNR into the `normal_xyz` grid (it
   currently emits only raw `mcnr`), and the derived lane writes
   `normal_mask`/`mcnr_mask_257` so real normals are distinguishable from the
   transfer's neutral up-normal fallback.
6. `data-model.md` §13.10 and `quickstart.md` record the reduced harvest command and
   the new coverage semantics.

**Gates.**

- `coverage` on a real revision: 26 deferred kinds reported `deferred`, 0 required
  kinds `not-harvested` (or each named absent with a reason).
- `donor-archive-export --kinds required` emits every required kind the source tile
  carries, including `normal_xyz` on LK/Cata tiles; the A2/A8/A9 complete-tile gates
  are unchanged.
- `pytest tests/v316` green, including a new coverage-semantics test and a
  normal-grid test.

**Out of scope.** The deferred ML-only kinds (object-occlusion chain, loss/weight
masks, object-sieve library rows, `texture_png`, `raw_chunk`) are not implemented in
this phase; they stay registered and reported as `deferred`.

## Verification Gate (spec 316 Amendment A2 — verified data only)

Every ingest path runs the A2 verification gate before a signal is written; a failure records
the signal **absent with the failing check named** (fail-closed, never zero-filled):

1. **Structural** — chunk sizes/offsets in bounds; declared counts match payloads.
2. **Round-trip** — decode → re-encode → byte-compare where the format allows.
3. **Plausibility** — heights within world bounds; positions match the tile math
   (`posX = (32−tileY)·533.333`, `posY = (32−tileX)·533.333`); no denormal/garbage floats
   (the 2026-12-12 MCNK header bug class: a wrong offset produced denormal ≈ 0 values that
   passed a mere finiteness check).
4. **Cross-signal** — MCVT vs native WDL anchors (exact-match test that proved base@0x70),
   MCNR unit-length normals, MCLY layer count vs `nLayers`, MCCV = 580 bytes, hole masks vs flags.

Raw source bytes are always retained (raw custody), so any decode can be re-proven. Derived or
interpolated values live only in explicitly labeled derived layers and never masquerade as
source data. Each harvest publishes a verification report: per-signal verified / rejected /
absent-with-reason counts with named evidence.

## FR Traceability

| FR | Requirement (abbreviated) | Plan / design home | Acceptance |
|---|---|---|---|
| **FR01** | One revisioned archive per harvest covering all builds; 3.0.1 = three revisions; TensorStore zarr3 is the read/write path; every record carries build, map, address, virtual path, SHA-256 | Summary; research R1; [`data-model.md`](data-model.md) §1, §4; [`contracts/ingest.md`](contracts/ingest.md) §5–§6 | Revision catalog row per build; `verify --full` provenance check |
| **FR01a** | Direct addressing of any chunk/tile/cell/cell-signal set/placement/minimap/WDL by `(build, map, tile, chunk, kind)` with raw bytes and decoded fields; multi-threaded harvest | research R2, R3, R5; [`data-model.md`](data-model.md) §4, §12; [`contracts/addressing.md`](contracts/addressing.md) §1–§2 | `fetch` byte-identity; direct-address latency receipt |
| **FR01b** | Pre-computed cross-map MCVT + WDL correlations for every map pair, 8 D4 transforms, fitted Z scale, joined with AreaID + MCNK flags + minimap similarity | research R7, R8; [`data-model.md`](data-model.md) §9; [`contracts/correlation.md`](contracts/correlation.md) | Emerald Dream → Development pairs returned with transform + Z scale |
| **FR02** | Normalize alpha / LK monolithic / Cata split at ingest into one record shape, raw bytes retained; measured MCNK header layout (0x68/0x6C/0x70) governs every era | research R14; [`data-model.md`](data-model.md) §2, §3, §13.8 | Era-profile coverage per revision; raw-chunk hash recomputation |
| **FR03** | Per-build explicit completeness: every map/WDT/ADT/WDL/asset present or absent with a reason; client roots are runtime config | research R6; [`data-model.md`](data-model.md) §1, §2, §11; [`contracts/ingest.md`](contracts/ingest.md) §2, §8 | Accounting sums to inventory; `absent_reason` required by validation T2 |
| **FR04** | Gemma embeddings index cell-shape (primary) and tile-shape (secondary) plus texture and minimap descriptors; ranking never authorizes writes or suppresses exact matches | research R9, R10; [`data-model.md`](data-model.md) §10; [`contracts/addressing.md`](contracts/addressing.md) §3–§4 | `authority: "suggestion"`; exact stage runs first; cold-restart identity |
| **FR05** | Replay performs zero donor MPQ/loose/raw reads; cache misses and partial stores are explicit failures; ingest/index/matching/fetch/validation reported separately | research R15; [`contracts/addressing.md`](contracts/addressing.md) §6; [`quickstart.md`](quickstart.md) §10 | `verify --no-source-reads` with a raising guard |
| **FR06** | Additive revisions; consumers pin a revision; old revisions stay readable; harvester resumable and bounded per era | research R1, R6; [`data-model.md`](data-model.md) §1, §11 | Resume no-op receipt; `staging` revision refused by consumers |
| **FR07** | Signal completeness against the v50.1/v60 catalogs: heights, normals + validity, WDL lattices, minimap, shadow, MCLY/alpha, MCCV, flags/holes, signal_class, liquid instances and masks, placements with names, object masks at two levels + occlusion chain, object-capture rows, training loss/weight masks — each present or recorded-absent | [`data-model.md`](data-model.md) §13 (baseline + §13.9 recorded gaps) | `verify --full` FR07 coverage report |
| **FR08** | DBC-enriched metadata: texture ids, alpha layer semantics, area ids, liquid types, map/light references resolved to names | research R11; [`data-model.md`](data-model.md) §8; [`contracts/addressing.md`](contracts/addressing.md) §5 | Unresolved-id report per revision; `resolver` recorded per row |
| **FR09** | TensorStore + Zarr v3 driver run in Python under `data-harvester/`; **no C# TensorStore plugin**; C# frozen readers stream records; embedding-Gemma fine-tuning per the unsloth guide against the operator's on-disk library; GPU runs operator-owned | research R10, R13; Project Structure; [`contracts/ingest.md`](contracts/ingest.md) §1 | Zero TensorStore references in C#; receipt records the process boundary |
| **FR10** | Existing readers/writers stay frozen; the archive is a new layer above them; embedding work under `data-harvester/`; harvest CLIs that decode client formats stay in `tools/` and stream to the store | Project Structure; Constraints | Frozen-file check in the receipt; no reader/writer diff |

**FR07 re-scope (A12).** FR07's "complete corpus" is now the **required set** in
[`contracts/signal-requirements.md`](contracts/signal-requirements.md) (33 kinds), not
the full v50/v60 catalog. The 26 deferred kinds stay registered and are reported as
`deferred`, not as coverage gaps. Phase 11 implements the classification, the coverage
semantics, the `--kinds required` exporter default, the missing `minimap_rgb` lane and
the LK/Cata `normal_xyz` decode.

## Complexity Tracking

| Deviation | Why Needed | Simpler Alternative Rejected Because |
|---|---|---|
| **Python owns TensorStore; C# has no TensorStore binding** (deviates from the workspace's "data tooling is C#" default) | FR09 is an explicit operator directive for this spec: the Zarr v3 driver runs in the Python data-harvester environment. | A C# TensorStore plugin was rejected by the operator; a C#-only store would also duplicate the Python ML lane's read path. |
| **Second read path: C# plain-file Zarr v3 reader** | Spec 315's matcher is C# and must read the archive without a TensorStore binding and without a process hop on a sub-second path. | A Python query service per read was rejected (process hop, service dependency); a C# TensorStore plugin was rejected by FR09. |
| **Derived layers stored as data** (`signal_class`, `terrain_shadow_256`, `ground_intent_height_257`, `object_presence_257`, `mddf_mask`/`modf_mask`) | FR07 requires the loss/weight masks to be stored so no post-hoc re-render is needed to rebuild a training loss. | Recomputing at query time was rejected: it re-introduces the rendering step FR07 removes, and it makes a loss non-reproducible across rule changes. |

## Notes

- **No `tasks.md` in this pass.** The handoff scopes this to the plan artifact set; `tasks.md` is a
  later `speckit-tasks` pass. The delivery phases above are the input to it.
- **No `spec.md` edits.** The texture-PNG directive and the Spec 315 R7 wording tension are recorded
  in [`research.md`](research.md) R12/R13 and in the Operator Intent Check; spec amendments are
  operator-owned.
- **Superseded stores are not migration sources.** The old v50/v60 Zarr datasets were deleted in the
  2026-12-12 output cleanup; their *signal catalogs* are the completeness baseline (FR07), not a data
  source. The archive is built fresh from the clients.
- **Archive root is spec-bound** at `wow-viewer/output/zarr/donor-archive/`, intentionally distinct
  from the generic `wow-viewer/output/datasets/` convention in
  [`memory-bank/data-paths.md`](../../memory-bank/data-paths.md); a one-line data-paths update belongs
  in the later `tasks.md` so the path authority stays consistent.
- **Spec 313 relationship.** 316 supersedes 313's single-build (8303-only) scope. 313's
  `donor-signals` store and its `--from-datastore` consumer switch are not extended by this plan; the
  archive is a new layer with its own schema version (`donor-archive-v1`).
- **Spec 315 relationship.** 316 supplies the donor side: direct addressing for the brush matcher,
  pre-computed paste blocks for A4's minimap-first sweep, and the complete-tile signal set A2
  requires. 315's gates (validate / mcvt / determinism) are unchanged and are the replay acceptance
  in phase 6.
