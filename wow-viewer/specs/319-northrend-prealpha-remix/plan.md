# Implementation Plan: Pre-Alpha Northrend Remix Map

**Branch**: `319-northrend-prealpha-remix` | **Date**: 2026-12-16 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `wow-viewer/specs/319-northrend-prealpha-remix/spec.md`
(including Amendment A1: chunk-level matching and stitching).

## Summary

Build the chunk-level resorting pipeline: match every chunk of every development tile against the
multi-era donor corpus (per-chunk height/normal/alpha signatures already stored in the Spec 316
zarr), stitch matched chunks back into complete tiles under a named consensus/conflict policy, and
assemble the result as a new viewer-loadable map (`northrend_prealpha`) with full per-chunk
provenance. The mosaic (US0, landed) and the hand-drawn zone annotations it revealed are the human
seeds; the BlizzCon photo is conceptual reference only.

## Technical Context

**Language/Version**: Python 3.14 (uv env under `wow-viewer/data-harvester/`) for matching,
ledgers and mosaics; C# .NET 10 for ADT/WDT/WDL writing and validation.

**Primary Dependencies**: `harvester.v316` (zarr donor archive reader, `pastes.py` chunk-signature
atlas machinery), `harvester.v318` matching scripts (32×32 + full-resolution minimap verification),
`WowViewer.Core.IO` LK ADT reader/writer stack (`LkAdtReader`, `LkAdtWriter`,
`DonorBrushTransfer`'s per-chunk lattice writer), `NativeMpqService` for client MPQ reads.

**Storage**: Spec 316 donor archive `output/zarr/donor-archive` (per-chunk signals); ledgers and
plans as parquet/JSON under `output/tmp/v319/`; the assembled map folder under
`output/exports/northrend-prealpha/`.

**Testing**: `uv run pytest tests/v319` (new), focused `dotnet test`, `adt validate` on every
assembled tile, two-run SHA-256 determinism.

**Target Platform**: Windows 11 local; operator owns viewer verdicts and client-root
configuration. No GPU work.

**Project Type**: Data pipeline (Python orchestration + C# map I/O CLI verbs).

**Performance Goals**: chunk-level query over the dev map's ~1,496 tiles × 256 chunks (~383k
chunks) against the corpus atlases in bounded time using the existing atlas indexes (exact-hash
prefilter, score only the shortlist).

**Constraints**:
- Data operations in C#; Python never parses or writes ADT binaries (orchestration + matching
  only). Chunk *signatures* are computed from zarr signals (Python), never from ADT bytes.
- No training, no depth regeneration, no GPU.
- Operator owns viewer verdicts and client roots; no machine-local paths in source.
- No new members in `WorldScene`/`ViewerApp`; no source file above ~2,000 lines.
- Frozen readers/writers untouched; new adapters only.

**Scale/Scope**: ~383k dev chunks; corpus atlases already built (0.5.3 Azeroth, 3.0.1 Northrend,
cross-era merges); first assembly milestone = the hand-labeled Northrend region set from the
mosaic, not the whole dev map.

## Operator Intent Check

| Operator words | How this plan addresses it |
|---|---|
| "piece together the northrend pre-alpha map ... as a new map" | US2 assembly emits `northrend_prealpha` as a complete map folder the viewer loads. |
| "we did full tiles only and not chunks" | Amendment A1: matching and stitching at chunk granularity (per-chunk ledger, per-chunk coverage). |
| "stitch all the regeneration stuff we have to do this right" | US2 stitching: consensus across evidence sources, named conflict policy, per-chunk coverage; regenerated minimaps participate as evidence. |
| "the best damn tool for resorting the tiles back into these early development maps" | Full per-chunk provenance: every assembled chunk names its source or hole marker (FR-7, new success criterion). |
| "we can probably ascertain what parts of development were parts of this map" | US0 mosaic (landed) + US1 ledger; the hand-drawn zone labels ("Dragonblight", "Lake /Intergrasp", "VCham", "Nothing") are human-verified seeds. |
| "bizarre blender/remix experiment" | US3 iteration loop; exploratory framing recorded in the spec's assumptions. |

## Constitution Check

- No new `WorldScene`/`ViewerApp` members: **pass** (pipeline + CLI only).
- No source file above ~2,000 lines: **pass** (new bounded modules).
- Data operations in C#, Python only for ML/orchestration: **pass** (chunk signatures from zarr
  signals; all ADT/WDT/WDL writes in C#).
- Operator owns viewer proof: **pass**.
- Spec Kit first: **pass** (spec → plan → tasks).
- Frozen files untouched: **pass**.

## Project Structure

### Documentation (this feature)

```text
wow-viewer/specs/319-northrend-prealpha-remix/
├── spec.md
├── plan.md                 # this file
├── research.md             # Phase 0
├── data-model.md           # Phase 1
├── contracts/              # Phase 1 (chunk-ledger, stitch-plan, remix-manifest)
├── quickstart.md           # Phase 1
├── checklists/requirements.md
└── tasks.md                # Phase 2 (speckit-tasks)
```

### Source Code (repository root)

```text
wow-viewer/data-harvester/src/harvester/v319/
├── __init__.py
├── chunkledger.py          # per-chunk signature + atlas query + ledger rows
├── stitch.py               # consensus/conflict policy, coverage tracking, stitch plan
└── mosaic.py               # tile + chunk state maps (US0 follow-ups)
wow-viewer/data-harvester/scripts/v319_*.py
wow-viewer/tools/inspect/WowViewer.Tool.Inspect/
└── DevelopmentChunkStitchSupport.cs   # new verb: development-chunk-stitch
wow-viewer/tests/v319/                   # pytest
```

## Roadmap (phases → tasks land via speckit-tasks)

1. **Phase A — chunk ledger (US1)**: chunk signature extraction for dev tiles from the zarr;
   atlas queries; per-chunk ledger with scores + named rejections; tile aggregates as a view.
2. **Phase B — stitch plan (US2a)**: consensus/conflict policy, region-coherence weighting,
   coverage report; human seeds from the mosaic regions weight the shortlist.
3. **Phase C — stitch writer (US2b)**: C# `development-chunk-stitch` composes ADTs from the stitch
   plan (per-chunk transfer into the LK lattice, `adt validate`, determinism).
4. **Phase D — map assembly (US2c)**: WDT/WDL synthesis for `northrend_prealpha`, minimap export,
   provenance manifest, viewer-loadable folder.
5. **Phase E — iteration (US3)**: gate sweeps, ledger diffs, re-assembly; operator verdict loop.

## Dependencies / Risks

- Chunk-signature query scale: mitigate with the existing exact-hash atlas prefilter before scoring.
- WDT/WDL synthesis for a brand-new map is the least-precedented piece; bounded first (single
  region), reusing the LK writer stack.
- The zarr `mddf`/`modf` signal gap (T063 finding) means object provenance needs the ADT-level
  route (byte-copy donors) until the signals are re-harvested.
