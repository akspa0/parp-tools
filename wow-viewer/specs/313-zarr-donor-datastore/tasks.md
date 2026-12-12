# Tasks: 313 — Zarr v3 Donor-Signal Datastore with Embedding Search

**Input**: Design documents from `/specs/313-zarr-donor-datastore/` ([`plan.md`](plan.md),
[`research.md`](research.md), [`data-model.md`](data-model.md), [`contracts/`](contracts/),
[`quickstart.md`](quickstart.md))

**Prerequisites**: plan.md ✅ · research.md ✅ · data-model.md ✅ · contracts/ ✅ · spec.md ✅

**Tests**: pytest for the Python datastore library; `dotnet test` for the C# reader. Runtime,
performance and corpus gates are §9.2 receipts with measured numbers — builds and unit tests never
prove runtime behaviour.

**Ordering principle**: environment/availability → foundational store → ingest → index/query →
C# consumer → embeddings → receipts. **Epic 311 T048/T049/T050 stay frozen until Phase 5
(T019–T022) lands** — the operator directed the backbone first.

**Receipt convention (AGENTS §9.2)**: every implementation task ends with files changed, exact
commands + exit status, and a criterion→evidence table with real output under
`wow-viewer/specs/313-zarr-donor-datastore/evidence/`. Tasks marked **[operator-owned]** are
prepared-command-only for the agent (AGENTS: operator owns harvests/long runs/GPU); the agent
prepares the exact PowerShell and records the handoff.

---

## Phase 1: Environment & Availability (blocking)

**Purpose**: measured environment truth before any code. Both tasks parallel-safe.

- [ ] T001 Add `tensorstore` to `wow-viewer/data-harvester/pyproject.toml` dependencies and lock it
      (`uv add tensorstore`); measured import receipt (version print) into
      `specs/313-zarr-donor-datastore/evidence/env-tensorstore.md`. Measured baseline 2026-12-11:
      absent (`ModuleNotFoundError`), zarr 3.1.6 present. **Receipt**: command + exit code +
      version output.
- [ ] T002 [P] embeddinggemma-2 load smoke: probe script
      `wow-viewer/data-harvester/scripts/zarr313_model_load_probe.py` downloads and loads
      `google/embeddinggemma-2` (transformers), records measured embedding `dim` (from model
      config, never hardcoded), mean encode latency per pattern, and HF revision hash into
      `evidence/embedding-model-availability.md`. **BLOCKED protocol**: on load failure write the
      BLOCKED receipt with the exact error and stop — no substitute model (spec §7). Measured
      baseline 2026-12-11: hub repo exists (744M BF16, feature-extraction). **Receipt**: measured
      dim + latency, or BLOCKED evidence.

**Checkpoint**: tensorstore importable; embedding model measured available (or BLOCKED receipt
written and Phase 6 re-planned with the operator).

---

## Phase 2: Foundational — Store, Index, Manifest, CLI skeleton

**Purpose**: the datastore library core every story depends on. No user-story work before this.

- [ ] T003 Create `wow-viewer/data-harvester/src/harvester/zarr_donor/` package:
      `schema.py` (keys, shapes, attrs, `donor-signals-v1` constants — mirrors
      [`data-model.md`](data-model.md)) and `store.py` (TensorStore zarr3 open/write/read helpers;
      constrained interchange profile: rank ≤2, single chunk, `bytes`-LE codec —
      [`research.md`](research.md) §3). Tests
      `wow-viewer/data-harvester/tests/zarr_donor/test_store_profile.py` (synthetic round-trip +
      profile violations rejected). **Receipt**: pytest output (exit 0).
- [ ] T004 [P] `index.py` (Parquet schemas: `signals`, `regions`, `wdl_windows`, `embeddings` —
      data-model §1–§3) and `manifest.py` (IngestManifest: `ingest-runs`, `sources`, `latest.json`
      — data-model §4). Tests `tests/zarr_donor/test_index_manifest.py` (schema round-trip,
      accounting rule M2). **Receipt**: pytest output.
- [ ] T005 [P] Sources manifest `wow-viewer/data-harvester/configs/zarr-donor/donor-corpus-sources.json`
      listing the real roots (donor ledger `../output/tmp/three-way-real/cell-ledger-301-8303-allmaps.json`,
      `../test_data/original_development/World/Maps/development`,
      `../test_data/WoWMuseum/335-dev/World/Maps/development`,
      `../test_data/development/World/Maps/development` PM4, staged donor ADT roots, donor WDLs)
      + loader validation that every root exists. **Receipt**: measured root-existence listing in
      `evidence/sources-manifest.md` (no MPQ paths anywhere).
- [ ] T006 `cli.py` skeleton with the four verbs (`ingest`, `query-candidates`, `embed`, `verify`),
      exit codes 0/1/2 per [`contracts/`](contracts/), and the write-containment guard (refuses
      store/out roots outside `wow-viewer/output/` or operator-supplied paths). Tests
      `tests/zarr_donor/test_cli_contract.py`. **Receipt**: pytest output.

**Checkpoint**: library core + CLI contract in place; synthetic store round-trips.

---

## Phase 3: US1 — Ingest donor signals (P1) 🎯 MVP

**Goal**: the 6-donor corpus ingested once, idempotently, content-addressed, with decoded
metadata markers.

**Independent test**: bounded-sample ingest → `verify --sample` byte-identity PASS → re-run
skip-rate ≤1%.

- [ ] T007 C# stream exporter `zarr-donor-export` in
      `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/ZarrDonorExporter.cs` (+ one-line dispatch
      in `Program.cs`): reads donor ADTs/WDLs with the **frozen readers** (`LkAdtReader`, WDL
      readers — consumed, never modified) and emits length-prefixed frames (source path, sha256,
      tile/chunk keys, metadata markers AreaID/flags/liquid-type/WDL-region, payload bytes) on
      stdout per constitution V. **Receipt**: 12-tile sample stream written to
      `output/tmp/zarr313/sample-stream.bin`; frame count/shapes verified; build exit 0.
- [ ] T008 `ingest.py` consumer (`--from-stdin` + direct mode): content-addressed skip
      (`manifest/sources.parquet` sha256 — research §4), SignalObject writes (arrays + index rows +
      attributes), run accounting (data-model §4 M1–M3). Tests
      `tests/zarr_donor/test_ingest_idempotent.py` (synthetic stream; re-run writes 0). **Receipt**:
      pytest output.
- [ ] T009 [P] v60 import adapter (`ingest.py` or `v60_import.py`): import existing signals
      (`height_257`, `normal_xyz`, `wdl_outer_17`, `wdl_inner_16`, `liquid_*`) from v60 stores
      instead of re-decoding (spec §9). Test: sampled imported array equals the v60 source array.
      **Receipt**: pytest + sampled equality note.
- [ ] T010 Liquid grid verification (research §8): decode a real MH2O chunk via `LkAdtReader`,
      pin the 9×9/8×8 semantics in `schema.py` and a dated note in [`data-model.md`](data-model.md)
      §1. **Receipt**: measured decode (chunk dump summary) in `evidence/liquid-grid.md`.
- [ ] T011 `verify.py` core checks + `verify` verb: byte-identity (`--sample`/`--full`),
      skip-rate (`--skip-rate`), structural (V1–V5, M1–M4) per [`contracts/verify.md`](contracts/verify.md).
      Tests `tests/zarr_donor/test_verify.py`. **Receipt**: pytest output.
- [ ] T012 Bounded-sample end-to-end: ingest 12 tiles (ledger sample) through
      `zarr-donor-export | ingest --from-stdin`, then `verify --sample 100 --skip-rate`. **Receipt**:
      `evidence/ingest-bounded-sample.md` with commands, exit codes, JSON summaries.
- [ ] T013 **[operator-owned]** Full-corpus ingest + unchanged re-run, exactly as
      [`quickstart.md`](quickstart.md) §1–§2 (prepared commands; agent does not execute). **Receipt**:
      operator-provided `ingest-run1.json`/`ingest-run2.json` + skip-ratio filed under `evidence/`
      (US-1 gates: measured wall-clock; ≤1% re-run work).

**Checkpoint**: US-1 independently satisfied on the sample; full-corpus numbers operator-filed.

---

## Phase 4: US2 — Metadata index + candidate query (P1)

**Goal**: full-corpus candidate queries in minutes from the index, never opening donor sources.

- [ ] T014 Index build: derive `index/regions.parquet` (RegionMacro, data-model §2 R1–R2) and
      `index/wdl_windows.parquet` from ingested metadata (in `index.py`/`query.py`). **Receipt**:
      row counts + R1/R2 check output in `evidence/index-build.md`.
- [ ] T015 `query.py` metadata+signal stages + `query-candidates` verb per
      [`contracts/query-candidates.md`](contracts/query-candidates.md) (Parquet filter → batched
      TensorStore reads → ranked top-k with payloads; `query_meta.wall_clock_s` measured). Tests
      `tests/zarr_donor/test_query.py` (synthetic store; known-answer ranking). **Receipt**: pytest.
- [ ] T016 Agreement gate: `verify --agreement --agreement-ledger …` (scan-based comparator =
      Epic 311 `cell-ledger-301-8303-allmaps.json`) + sampled run on ≥50 dev tiles. **Receipt**:
      `evidence/query-agreement-sample.md` (per-tile agreement or documented justified diffs).
- [ ] T017 `verify --no-source-open` probe + `--query-latency` (sampled timed queries). **Receipt**:
      `evidence/query-latency-sample.md` (measured per-query latency; no-source-open PASS).
- [ ] T018 **[operator-owned]** Full-corpus query timing (1,496 tiles,
      [`quickstart.md`](quickstart.md) §3 prepared command). **Receipt**: operator-provided timing
      JSON filed under `evidence/` (US-2 gate: minutes not hours).

**Checkpoint**: US-2 satisfied on sample; full-corpus timing operator-filed.

---

## Phase 5: US4 — C# consumer switch (P2)

**Goal**: `build-mixed-base --from-datastore` reads the store through a thin C# reader; scan path
kept behind a flag; T047 manifest is the comparator.

- [ ] T019 Thin Zarr v3 reader `wow-viewer/src/core/WowViewer.Core.IO/ZarrDonor/ZarrDonorReader.cs`
      (constrained profile: `zarr.json` via `System.Text.Json`, single-chunk `bytes`-LE decode —
      research §3; no new NuGet deps) + tests
      `wow-viewer/tests/WowViewer.Core.Tests/ZarrDonorReaderTests.cs` reading a Python-written
      fixture store. **Receipt**: `dotnet test --filter ZarrDonorReaderTests` output (exit 0).
- [ ] T020 `build-mixed-base --from-datastore <store-root>` in
      `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/MixedSignalBaseBuilder.cs` (bounded edit;
      donor terrain signals resolved from the datastore; scan-based path remains the default
      behind the flag's absence; `Program.cs` +≤1 line). **Receipt**: `dotnet build` exit 0 +
      focused test/`--help` output in `evidence/from-datastore-flag.md`.
- [ ] T021 Sampled acceptance: `--from-datastore` build on a bounded tile set → per-tile
      terrain byte-identity vs the T047 scan-based base
      (`output/tmp/fullcorpus-mixed-base-1496/`) + manifest counts agreement
      (**original=347, museum-terrain=817, blank=332**). **Receipt**:
      `evidence/from-datastore-sample-agreement.md` (counts table + byte-identity results).
- [ ] T022 **[operator-owned]** Full-corpus `--from-datastore` build + wall-clock comparison vs
      the scan-based run ([`quickstart.md`](quickstart.md) §5 prepared command). **Receipt**:
      operator-provided manifest + timing filed under `evidence/` (US-4 gate).

**Checkpoint**: US-4 satisfied on sample; full-corpus proof operator-filed. **Epic 311
T048/T049/T050 may resume after this checkpoint** (operator call).

---

## Phase 6: US3 — Embeddings + ANN search (P2, gated by T002)

**Goal**: embeddinggemma-2 vectors over stored patterns; resumable; self-retrieval top-1; <1 s
queries. **If T002 recorded BLOCKED, this phase does not start** — operator guidance first.

- [ ] T023 `embed.py` pattern serialization + `embeddings/vectors` store + resumable
      content-addressed ledger (data-model §3 E1–E4; `model_id`/`model_revision` pinned). Tests
      `tests/zarr_donor/test_embed.py` (synthetic patterns, resume-skip). **Receipt**: pytest.
- [ ] T024 `embed` verb per [`contracts/embed.md`](contracts/embed.md) incl. the BLOCKED gate
      (load failure → exit 1 + BLOCKED receipt, no substitution) + bounded sample run (500
      patterns, measured throughput). **Receipt**: `evidence/embed-bounded-sample.md` (summary JSON).
- [ ] T025 ANN query path (`query-candidates --use-embeddings`; brute-force normalized dot
      measured <1 s — research §6) + `verify --self-retrieval` check. **Receipt**:
      `evidence/ann-sample.md` (sampled latency + top-1 self hits).
- [ ] T026 **[operator-owned]** Full-corpus embedding run + self-retrieval ≥100 patterns
      ([`quickstart.md`](quickstart.md) §6 prepared commands). **Receipt**: operator-provided
      summaries filed under `evidence/` (US-3 gates).

**Checkpoint**: US-3 satisfied (or phase BLOCKED with evidence + operator decision recorded).

---

## Phase 7: Receipts, doc sync, wrap-up

- [ ] T027 Register the datastore root in `wow-viewer/memory-bank/data-paths.md` (one line:
      `wow-viewer/output/zarr/` = donor-signal datastore root, spec 313-bound — research §9).
      **Receipt**: doc diff in the task summary.
- [ ] T028 Evidence sweep: consolidate every summary/verify JSON + command transcript into
      `specs/313-zarr-donor-datastore/evidence/`; write the phase receipt(s) with
      criterion→evidence tables (§9.2); spec-sync check (code vs spec agreement; divergences get a
      dated amendment note). **Receipt**: `evidence/receipt-313-final.md`.
- [ ] T029 Memory-bank + registry update: `memory-bank/activeContext.md` (one-screen lane update),
      `memory-bank/progress.md` (newest-first entry), `specs/STATUS.md` row for 313 (status →
      implemented phases + owed operator proofs). **Receipt**: updated files (no commit — operator
      commits).

---

## Dependencies & Execution Order

### Phase dependencies

- **Phase 1** → blocks everything (measured environment truth).
- **Phase 2** → blocks Phases 3–6 (library core).
- **Phase 3 (US1)** → blocks Phase 4 (query needs ingested data) and Phase 5 (consumer needs the
  store) and Phase 6 (embeddings need patterns).
- **Phase 4** and **Phase 5** can proceed in parallel once Phase 3's bounded sample (T012) is
  green; Phase 5's full acceptance (T021) needs the index (T014) for donor resolution.
- **Phase 6** gated by T002 (model availability) and needs ingested patterns (T012+).
- **Phase 7** last; T028/T029 depend on all operator-owned runs being filed or explicitly owed.

### Within each phase

- Schema/store (T003) before index/manifest (T004) before CLI (T006).
- Exporter (T007) before ingest consumer (T008); verification (T011) before end-to-end (T012).
- Reader (T019) before consumer switch (T020) before acceptance (T021).
- Operator-owned tasks (T013, T018, T022, T026) run after their bounded-sample proof and are
  never executed by the agent.

### Parallel opportunities

- T001 ∥ T002 (Phase 1).
- T004 ∥ T005 (Phase 2, after T003 starts — different files).
- T009 ∥ T010 (Phase 3, independent files).
- Phase 4 ∥ Phase 5 after T012.
- T027 ∥ T028 (Phase 7, different files).

## Implementation Strategy

- **MVP first**: Phases 1–3 deliver the ingested, verifiable datastore (US-1) — the operator's
  "backbone before pipeline" milestone. STOP and validate at the T012 checkpoint.
- **Incremental**: add the query lane (US-2), then the consumer switch (US-4), then embeddings
  (US-3). Each story is independently testable per its contract.
- **Operator-owned runs** are handoffs, not gaps: each carries its prepared PowerShell command in
  [`quickstart.md`](quickstart.md) and a named evidence file to fill.

## Notes

- [P] tasks = different files, no dependencies.
- Every `[x]` requires its §9.2 receipt; measured numbers are quoted verbatim (performance #1).
- No commit in this slice or by the agent — the operator commits.
- Frozen surfaces untouched: byte-level ADT writer, 28-field precedence, G3/G4 gates,
  `AlphaWdtWriter.cs`, frozen format readers (consumed read-only), viewer runtime.
