# Implementation Plan: 313 — Zarr v3 Donor-Signal Datastore with Embedding Search

**Branch**: `313-zarr-donor-datastore` | **Date**: 2026-12-11 | **Spec**: [`spec.md`](spec.md)

**Input**: Feature specification from `/specs/313-zarr-donor-datastore/spec.md`

## Summary

Make a TensorStore-backed **Zarr v3** datastore the single read path for donor terrain signals.
Every donor signal the Epic 311 pipeline uses — MCVT heights (145 floats/chunk), MCNR normals
(448 bytes/chunk), per-cell liquid (MH2O/MCLQ decoded presence/type/height), WDL 17×17 samples and
donor-window matches — is ingested **once** from the corpora already on disk into individually
addressable arrays under `wow-viewer/output/zarr/donor-signals/`, with the metadata markers hidden
in the datastream (AreaID, MCNK flags, liquid type, WDL region identity, source build/map/tile)
decoded alongside as Parquet index fields and Zarr attributes — never as opaque blobs. Ingest is
idempotent and content-addressed (SHA-256 of source bytes; unchanged sources skipped, ≤1% work on
re-run) and records an `IngestManifest`. Donor matching becomes a metadata-index-first query
(Parquet filter → batched TensorStore signal reads), measured in minutes for the full 1,496-tile
corpus instead of hours. Signal patterns are embedded with **embeddinggemma-2** (availability
measured 2026-12-11: present on HF hub, see [`research.md`](research.md) §5) into a stored vector
array for <1 s nearest-neighbour search. `build-mixed-base` gains `--from-datastore` and consumes
the store through a thin C# Zarr v3 reader (file-based interchange at the store level; no HTTP);
the scan-based path stays behind a flag, and T047's manifest (original=347, museum-terrain=817,
blank=332) is the acceptance comparator.

## Operator Intent Check

**Operator binding (2026-12-11, verbatim intent):**

- "we need TensorStore's Zarr v3 driver as the center of our tooling for this task" — TensorStore
  Zarr v3 is the storage substrate, not an implementation detail to be second-guessed.
- "performance is #1" — every phase records measured throughput/latency; design choices favour
  read-path speed and ingest skip-rate over generality.
- "embeddinggemma-2 embedding for instantaneous access to the data patterns" — the named model is
  binding; if unavailable, the embedding phase is BLOCKED pending operator guidance (measured
  2026-12-11: **available** — [`research.md`](research.md) §5).
- "use speckit" — this plan/tasks pair is the speckit artifact set.
- **Wait-state**: the operator directed the backbone be built BEFORE further Epic 311 pipeline work;
  T048/T049/T050 are frozen until this datastore lands. This slice is planning only — no Epic 311
  pipeline code is touched.

**Post-design re-check (Phase 1 done):** the design keeps every binding — TensorStore zarr3 driver
is the only storage engine; the Parquet index is metadata *about* Zarr objects (constitution's
"Parquet: index and metadata files"), not a competing store; embeddinggemma-2 is the only embedding
model named in code; all performance gates carry measured-number receipts. No intent drift.

## Technical Context

**Language/Version**: Python 3.14.5 (uv-managed env in `wow-viewer/data-harvester/`; measured
2026-12-11) for the datastore, ingest, query and embedding tooling; C# / .NET 10 for the thin Zarr
reader and the `build-mixed-base` consumer switch.

**Primary Dependencies**:

- `tensorstore` — **NOT installed** (measured 2026-12-11: `ModuleNotFoundError`); added to
  `wow-viewer/data-harvester/pyproject.toml` as the first implementation task. Zarr v3 driver
  (`zarr3`) with the `file` kvstore is the storage engine.
- `zarr` 3.1.6 (installed, measured) — used only where a raw-zarr fallback/inspection helps;
  TensorStore is the write/read path.
- `numpy` ≥2.0, `pyarrow` ≥24 (installed) — Parquet metadata index.
- `torch` 2.12.0+cu130, `transformers` 5.9.0, `huggingface_hub` (installed, measured) —
  embeddinggemma-2 inference (`google/embeddinggemma-2`, feature-extraction, 744,371,512 params
  BF16, measured via HF hub API 2026-12-11).
- C# side: `System.Text.Json` (in-box) for `zarr.json` parsing; no new NuGet dependency required by
  the constrained interchange profile ([`research.md`](research.md) §3).

**Storage**: TensorStore Zarr v3 (`zarr3` driver, `file` kvstore) at
`wow-viewer/output/zarr/donor-signals/` (operator-supplied path allowed via CLI arg; write
containment per AGENTS §5 — never desktops, drive roots, OS temp). Parquet files beside the arrays
hold the queryable metadata index and the ingest manifest (constitution Technology Stack: "Zarr v3"
substrate + "Parquet: index and metadata files").

**Testing**: `pytest` (data-harvester dev deps) for Python; `dotnet test
wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj` for the C# reader. All
runtime/performance claims get §9.2 receipts under
[`evidence/`](evidence/) — builds and unit tests never prove runtime behaviour.

**Target Platform**: Windows 11 Pro workstation, local SSD (NTFS), single operator; local-disk
first (sharding/object-store backends out of scope per spec §7).

**Project Type**: library + thin CLIs (no service, no HTTP). Python package
`harvester.zarr_donor` in `wow-viewer/data-harvester/src/`; C# reader in `WowViewer.Core.IO`;
bounded edit to the existing `build-mixed-base` CLI.

**Performance Goals** (all measured, recorded in receipts):

- Full-corpus ingest of the 6-donor corpus: bounded wall-clock, recorded (target: well under the
  hours-long scan cycle; exact number measured, not promised).
- Re-ingest of unchanged sources: ≤1% of the original work (content-addressed skip).
- Full-corpus candidate query (1,496 dev tiles): **minutes, not hours**.
- Nearest-neighbour query on a stored pattern: **< 1 s** per query; self-retrieval top-1 on ≥100
  sampled patterns.
- `build-mixed-base --from-datastore`: wall-clock recorded and compared against the scan-based run.

**Constraints**:

- Write containment: all writes under `wow-viewer/output/` (datastore root
  `wow-viewer/output/zarr/donor-signals/`) or an operator-supplied path; receipts under
  `specs/313-zarr-donor-datastore/evidence/`.
- No client MPQ reads: ingest sources are the loose corpora already on disk (6-donor harvested
  ADTs, `test_data/original_development`, `test_data/WoWMuseum/335-dev`, donor WDL artifacts,
  616 PM4 files under `test_data/development/World/Maps/development`).
- No HTTP service; the C#↔Python interchange is the Zarr store itself (constrained profile,
  [`research.md`](research.md) §3).
- No changes to: the byte-level ADT writer, the 28-field precedence table, G3/G4 gates, frozen
  readers (`LkAdtReader` et al. are consumed, never modified), `AlphaWdtWriter.cs`, viewer runtime.
- Operator-owned (prepared commands only, never executed by the agent): full-corpus ingest run,
  full-corpus query timing run, full-corpus embedding run, any GPU job.
- Python work stays in `wow-viewer/data-harvester/` under `uv`; never launched from repo root.

**Scale/Scope**: 6 donor maps + development/Museum loose corpora + donor WDLs + 616 PM4 files;
~1,496 development tiles; ~383k donor chunks (1,496 tiles × 256 MCNKs) × ~5 signal families;
embedding vector count of the same order; one datastore root; 4 CLI verbs
(`ingest`, `query-candidates`, `embed`, `verify`).

## Constitution Check (Gates)

*GATE: Must pass before Phase 0 research. Re-checked after Phase 1 design — see Operator Intent
Check above.*

| Gate | Verdict | Notes |
|---|---|---|
| I. Repo Independence | PASS | All code/paths under `wow-viewer/` (`data-harvester/src/harvester/zarr_donor/`, `src/core/WowViewer.Core.IO/`, `tools/inspect/`). No path outside `wow-viewer/` referenced by source. |
| II. Library-First | PASS | Datastore IO is a library (`harvester.zarr_donor`); CLIs are thin argparse wrappers; the C# reader lives in `WowViewer.Core.IO` (format I/O home); `build-mixed-base` stays a thin consumer. Format readers are reused (frozen `LkAdtReader`/WDL readers), never duplicated. |
| III. Real-Data Validation | PASS | Ingest reads the real donor corpora on disk; every gate records commands, exit codes and measured numbers; sampled byte-identity against source signals is the integrity proof. |
| IV. Model Architecture / Evidence | PASS (N/A + intent preserved) | No model is trained; embeddinggemma-2 is frozen inference. Retrieval-quality claims are reported per pattern class (chunk height/normal/liquid, WDL window) — the per-signal reporting intent. |
| V. Streaming-First Dataset Pipeline | PASS | Donor ADT/WDL decode happens in C# with the frozen readers and streams to the Python TensorStore writer over the length-prefixed stdout protocol; the Zarr store is the only on-disk artifact of ingest. Where a signal already exists in a v60 store, ingest imports the stored array instead of re-decoding (spec §9). |
| VI. No Game Client Path Assumptions | PASS | Every source root is an explicit CLI argument / sources-manifest entry; no client path is hardcoded; no MPQ is read at all. |
| VII. Blizzard Containers Read-Only / Zarr v3 Own Storage | PASS | This spec **is** Principle VII's substrate: the project's donor datastore is Zarr v3; zero container writes; zero container reads (loose corpora only). |
| Safety: read-only reference, frozen files | PASS | `gillijimproject_refactor/` untouched; `AlphaWdtWriter.cs` untouched; frozen readers consumed read-only. |
| One phase at a time / bite-sized plans | PASS | [`tasks.md`](tasks.md) phases are ≤10 steps, each independently validatable with a named receipt. |

No gate violations → Complexity Tracking table stays empty.

## Project Structure

### Documentation (this feature)

```text
specs/313-zarr-donor-datastore/
├── spec.md                 # Binding specification (authored via speckit-specify)
├── plan.md                 # This file
├── research.md             # Phase 0: decisions (layout, interchange, embeddings, hashing, query)
├── data-model.md           # Phase 1: entities, keys, validation, state transitions
├── contracts/              # Phase 1: CLI contracts (no HTTP)
│   ├── ingest.md
│   ├── query-candidates.md
│   ├── embed.md
│   └── verify.md
├── quickstart.md           # Operator runnable path (PowerShell 7, uv, data-harvester)
├── tasks.md                # Phase 2 output (speckit-tasks)
├── checklists/requirements.md
└── evidence/               # §9.2 receipts (created by implementation tasks)
```

### Source Code (repository layout for this feature)

```text
wow-viewer/data-harvester/
├── pyproject.toml                      # + tensorstore dependency (T001)
├── configs/zarr-donor/
│   └── donor-corpus-sources.json       # sources manifest for the 6-donor ingest
├── src/harvester/zarr_donor/
│   ├── __init__.py
│   ├── schema.py                       # keys, shapes, attrs, schema version (single authority)
│   ├── store.py                        # TensorStore zarr3 open/write/read helpers
│   ├── index.py                        # Parquet metadata index (signals, regions, windows)
│   ├── manifest.py                     # IngestManifest (runs, sources, skip accounting)
│   ├── ingest.py                       # idempotent content-addressed ingest
│   ├── query.py                        # metadata-first candidate query
│   ├── embed.py                        # embeddinggemma-2 generation + vector store
│   ├── verify.py                       # verify checks (byte-identity, skip-rate, latency)
│   └── cli.py                          # argparse: ingest | query-candidates | embed | verify
└── tests/zarr_donor/                   # pytest (synthetic fixtures; real-corpus checks are receipts)

wow-viewer/src/core/WowViewer.Core.IO/
└── ZarrDonor/
    ├── ZarrDonorReader.cs              # thin Zarr v3 reader (constrained interchange profile)
    └── ZarrDonorReaderTests.cs         # (in tests/WowViewer.Core.Tests)

wow-viewer/tools/inspect/WowViewer.Tool.Inspect/
└── MixedSignalBaseBuilder.cs           # bounded edit: --from-datastore <store-root> path
```

**Structure Decision**: Python owns the datastore (write path, index, query, embeddings) inside the
data-harvester uv project per AGENTS §5; C# owns decode (frozen readers, streamed per constitution
V) and consumption (`WowViewer.Core.IO` reader + the existing `build-mixed-base` CLI). The Zarr
store on disk is the only interchange surface between the two sides — no HTTP, no shared process.
`Program.cs` gains at most a one-line argument pass-through (it is already over the ~2,000-line
guideline; the `--from-datastore` logic lives in [`MixedSignalBaseBuilder.cs`](../../tools/inspect/WowViewer.Tool.Inspect/MixedSignalBaseBuilder.cs)).

## Complexity Tracking

> No constitution violations — table intentionally empty.

| Violation | Why Needed | Simpler Alternative Rejected Because |
|---|---|---|
| — | — | — |

## Notes

- `.specify/scripts/powershell/update-agent-context.ps1` **does not exist** in this repo (checked
  2026-12-11; the directory holds only `check-prerequisites.ps1`, `common.ps1`,
  `create-new-feature.ps1`, `setup-plan.ps1`, `setup-tasks.ps1`). The agent-context update step of
  the speckit-plan workflow is therefore **skipped**, recorded here as the audit trail. No agent
  context file was modified by this planning slice.
- Datastore root `wow-viewer/output/zarr/` is spec-bound (operator directive) and intentionally
  distinct from the generic `wow-viewer/output/datasets/` convention in
  [`memory-bank/data-paths.md`](../memory-bank/data-paths.md); a one-line data-paths update is
  included in [`tasks.md`](tasks.md) so the path authority stays consistent.
- Superseded v60 donor stores (`height_257`, `normal_xyz`, `mcly_*`, `alpha_256`) are not deleted by
  this spec; they stop being the donor **read path** once `--from-datastore` lands. Ingest imports
  their decoded arrays where a signal already exists rather than re-decoding (spec §9).
