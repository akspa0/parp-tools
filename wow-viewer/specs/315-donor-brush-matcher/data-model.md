# Data Model: 315 — Donor Brush / Prefab Terrain Matcher

All artifacts live under `wow-viewer/output/exports/donor-brush-matcher/`. JSON schemas are
contract-first (see [`contracts/cli.md`](contracts/cli.md)); Parquet mirrors the ledger for bulk
queries once Spec 313's index conventions land.

## Entities

### Terrain selection (A5, U2a)

`TerrainSelection.unit` is an ADT terrain quad (`cell`), an MCNK (`chunk`) or a whole
`tile`. `TerrainSelection.origin` is relative to each ADT independently. Chunk X,Y range
from 0 to 15 and cell X,Y from 0 to 7 within a chunk. The corresponding half-step pitches
are 2, 16 and 256. An archive signal index and a WDL cell have different meanings. The
fit uses the same orientation and height conventions as `CellMatch` below.

### CellMatch (ledger row; extends the T014a `cell-transfers.json` patch row)

| Field | Type | Rules |
|---|---|---|
| `target` | string | `"<tx>_<ty>"`, 0..63 both axes |
| `chunkX`, `chunkY` | int | 0..15 |
| `section` | object? | `{x0,y0,size}` half-step window when section-level; absent for whole-cell |
| `donorMap` | string | map name from the inventory |
| `donorTile` | string | `"<tx>_<ty>"` |
| `donorChunkX`, `donorChunkY` | int | 0..15 |
| `donorSection` | object? | same shape as `section` |
| `transform` | string | one of `identity|rot90|rot180|rot270|flipx|flipy|transpose|antitranspose` |
| `zScale`, `zOffset` | float | from the anchor least-squares fit; `zScale ∈ [0.25, 4]` |
| `heightMaeYd` | float | ≤ match threshold for `unique` status |
| `textureScore` | float? | Jaccard + flag agreement, when MCLY decoded |
| `status` | string | `unique | ambiguous | flat | absent | edge-conflict` |
| `evidence` | object | anchor heights (5), source/target SHA-256, residual |

Validation: `unique` rows must carry finite `heightMaeYd`, `zScale`, `zOffset`; ambiguous/flat rows
carry no transfer payload. Two runs over unchanged inputs produce byte-identical ledgers
(dictionary iteration ordered; no timestamps — same determinism contract as the T014a ledger).

### BrushInstance (brush library row)

| Field | Type | Rules |
|---|---|---|
| `brushId` | string | stable hash of (source region, transform, zScale) + ordinal |
| `sourceRegion` | object | `{map, tile0x, tile0y, tile1x, tile1y}` donor span |
| `targetRegion` | object | same shape, development span |
| `transform` | string | single D4 name for the whole brush |
| `zScale`, `zOffset` | float | brush-level consensus (per-match values within tolerance) |
| `members` | int[] | CellMatch ledger row indices |
| `edgeContinuity` | bool | all shared section edges agree within 0.0001 yd |
| `provenanceLevel` | string | `donor` (brushes are always donor-derived) |

State transitions: `proposed → accepted | rejected` by operator review; only `accepted` brushes are
re-appliable. Re-application (S4) writes to a clean target and must reproduce heights within the
member matches' error band.

### FractalCandidate (P7, opt-in lane)

| Field | Type | Rules |
|---|---|---|
| `region` | object | development span with no donor/corpus coverage |
| `generator` | string | `fbm | ridged | domainwarp-fbm` |
| `seed`, `params` | object | generator parameters (octaves, lacunarity, gain, warp) |
| `reconstructionMaeYd` | float | vs the region's WDL anchors + minimap luminance proxy |
| `status` | string | `candidate | accepted | rejected` (threshold operator-set) |

Never writes liquid/objects/textures; heights only; review-gated like every transfer.

### DonorSignalRecord (read path; owned by Spec 313)

Per tile/chunk/cell: MCVT heights, MCNR normals, liquid presence/type, WDL 17×17 samples, MCLY
texture ids + alpha flags, source build/map/tile identity. Until the 313 C# reader lands, resolved
on demand from the T014 inventory + MPQ via the existing resolvers; the 315 matcher depends only on
the interface, not the storage.

## Relationships

- `BrushInstance 1—* CellMatch` (members).
- `CellMatch *—1 DonorSignalRecord` (donor side), `*—1` target signal (development side).
- `FractalCandidate` standalone; mutually exclusive with CellMatch coverage per region.

## Invariants carried over from Epic 311

- MCVT vertices exist only at even/even and odd/odd dense positions; mixed-parity values are
  derived, never stored as evidence (spike-fix invariant, 2026-12-12).
- Every transferred ADT: `adt validate` pass, `adt mcvt-dump` shows no inner-zero signature and no
  non-finite heights, two-run SHA-256 identical.
- MCIN is the chunk-index authority when present; header IndexX/IndexY never trusted for indexing.
