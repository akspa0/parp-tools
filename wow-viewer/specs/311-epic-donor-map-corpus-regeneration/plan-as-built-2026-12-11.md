# Implementation Plan — Epic 311 AS-BUILT (2026-12-11)

**Branch**: `311-epic-donor-map-corpus-regeneration` | **Date**: 2026-12-11 | **Spec**: [`spec.md`](spec.md)

**Status**: **APPROVED 2026-12-11 by operator.** AS-BUILT re-plan. This replaces the original DRAFT
plan's write-path assumption. The operator directed: *"Stop and re-plan first: write a fresh plan.md
with a single mermaid chart reflecting the ACTUAL current pipeline (rebuild + conversion + the
settled source rules), get my approval, then implement from that — no more ad-hoc patches."* The
operator approved this plan as the contract for further work; the pipeline is complete at the
source/evidence level and the only remaining gate is G5 (operator live-viewer proof).

This document records **what the code actually does today** (T001–T046), the settled source rules,
and the single end-to-end pipeline. It is the contract for any further work: no ad-hoc patches.

---

## 1. The actual pipeline — single mermaid chart

```mermaid
flowchart TD
    subgraph SRC["SOURCES"]
        S1["original_development<br/>root ADT + split _tex0/_obj0<br/>352 non-empty + 1,144 blanks<br/>terrain/texture/objects/MCCV"]
        S2["approved clients 3.0.1/3.3.5/Cata<br/>WDL index + high-res ADT payload<br/>donor terrain/texture/objects"]
        S3["616 PM4 files<br/>MPRR subdivision, portals, MH2O leaves"]
        S4["minimaps + WL*<br/>MCCV imagery, liquid planes"]
        S5["Museum 335-dev<br/>DETAIL REFERENCE ONLY<br/>never wholesale source"]
    end

    subgraph P0["PHASE 0 — FOUNDATION (T004–T013)"]
        direction TB
        F0Q["Q minimap quick filter T004–T006<br/>RGB+gradient + object-mask<br/>GQ PASS"]
        F0A["A0 self-donor anchor fix T007–T009<br/>FloorDiv window,16 for all rows<br/>G0 PASS"]
        F0B["A1 sub-ADT matcher T010–T011<br/>2-based windows, 8 transforms<br/>G1 PASS"]
        F0G["G ghost low-res source T012–T013<br/>44 rebuilt, 15 anchor-only"]
        F0Q --> F0A --> F0B --> F0G
    end

    subgraph P1["PHASE 1 — HARVEST LANES (T015–T020)"]
        direction LR
        LT["T terrain T015<br/>257x257 lattice + MCNR"]
        LX["X texture/alpha T016<br/>MTEX/MCLY/MCAL/MCSH"]
        LC["C MCCV T017<br/>minimap bake Halved"]
        LO["O objects T018<br/>MDDF/MODF + tables"]
        LL["L liquids T019<br/>MH2O/MCLQ era-aware"]
        LT --> G2["G2 gate T020<br/>byte-identity + shapes<br/>G2 PASS"]
        LX --> G2
        LC --> G2
        LO --> G2
        LL --> G2
    end

    subgraph P1B["PHASE 1B — DONOR READ FIX (T042)"]
        direction TB
        CV["CataclysmSplitToLkConverter<br/>root + _tex0 + _obj0 -> monolithic LK<br/>MCAL row-major big-alpha, flag 0x100<br/>cumulative offsets, layer 0 appends nothing"]
        CV --> P1
    end

    subgraph P2["PHASE 2 — CONVERGENCE (T021–T027, T041)"]
        direction TB
        M["UnifiedMergeService<br/>28-field precedence table<br/>original -> donor -> PM4 -> generated<br/>one review file per tile, zero-ADT propose"]
        W["byte-level stages in fixed order<br/>terrain -> liquid -> texture -> objects -> MCCV last"]
        R["LkAdtRebuildService T041<br/>read staged ADT via LkAdtReader<br/>overlay MCLY/MCAL/MCSH/MCRF<br/>serialize via LkAdtWriter.Build"]
        S["structural validity G3s<br/>flags/AreaId/HoleMask/MCSE/MFBO preserved<br/>HoleMask never cleared"]
        M --> W --> R --> S
    end

    subgraph P3["PHASE 3 — OUTPUT & PROOF (T028–T036)"]
        direction TB
        O["cohesive folder<br/>1,496 ADTs + WDT + WDL<br/>44 ghost-rebuilt overlaid"]
        Lg["lineage 41,888 rows<br/>per-field before/after SHA-256"]
        A["atlas + report set<br/>provenanceLevel=applied"]
        G4["G4/G4r gates<br/>WDT+WDL agree, lineage complete"]
        G5["G5 operator viewer proof<br/>PENDING — operator-owned"]
        O --> Lg --> A --> G4 --> G5
    end

    S1 --> P0
    S2 --> P0
    S3 --> P0
    S4 --> P0
    S5 --> P0
    P0 --> P1B
    P1B --> P1
    P1 --> P2
    S1 -.->|"base terrain only"| P2
    S2 -.->|"donor fill"| P2
    S3 -.->|"portal + MPRR + liquid"| P2
    S4 -.->|"MCCV + liquid"| P2
    S5 -.->|"detail reference only"| P2
    P2 --> P3
```

---

## 2. Settled source rules (operator-approved, 2026-12-11)

These are the **final** rules. No further reversal.

| Field | Rule | Notes |
|---|---|---|
| **Base** | original-development ADTs only (352 non-empty + 1,144 valid blanks) | Museum is NOT the base. No zero-byte ADTs. |
| **Terrain MCVT/MCNR** | keep original when base MCVT detail >= 60% of Museum MCVT detail; else patch from WDL-matched donor lattice | `AdtMcvtDetail` comparison. Museum is a **detail reference only**. MPRR is **excluded** as a terrain source (bristled point cloud, not a mesh). Flat donor lattices never overwrite real-Z base terrain. |
| **Texture MTEX/MCLY/MCAL/MCSH** | original when present; donor fills missing | MCSH packed to 512-byte LK bitmask via `McshShadowCodec`. |
| **MCCV** | original when present; minimap bake **Halved** | Viewer applies 2× multiply, so `Full` rendered too bright. `Halved` is correct. |
| **Objects MDDF/MODF** | original when present; donor fills missing | MCRF refs restored to base chunk positions; WMO/MDDF uniqueID collisions re-keyed deterministically (144→0). |
| **Liquid MH2O/MCLQ** | original when present; PM4 leaf / WL* prior; Museum partial as guide | 3.0.1 donors may carry MCLQ, 3.3.5 MH2O; preserve native format, convert only if required. Never fabricate a surface. |
| **Ghost geometry** | PM4 portal rebuild (44 tiles); 15 no-geometry stay anchor-only | Museum is a byte template for ghost MCCV/texture/objects, never a height source. |
| **Structural fields** | preserved verbatim from base | flags, AreaId, NLayers, HoleMask, positions, MCSE/MCMS/MCRW/MCBB/MCMT, MFBO, skybox-bearing placements. HoleMask never cleared. |

---

## 3. Write path (as-built)

1. **Terrain** — `ApplyTerrainStage`: `AdtMcvtDetail` guard, then `MuseumPm4MapMerger.PatchTileTerrainFromHeight257` (byte-level MCVT/MCNR).
2. **Liquid** — `ApplyLiquidStage`: `EraLiquidResolver` (native format preserved) or `FillMissingMh2oFromPm4`.
3. **Texture** — `ApplyTextureStage`: MTEX replaced byte-level; MCLY/MCAL/MCSH deferred to rebuild.
4. **Objects** — `ApplyObjectsStage`: MDDF/MODF + tables.
5. **MCCV last** — `ApplyMccvStage`: minimap bake `Halved`.
6. **Rebuild** — `ApplyRebuildStage` (T041): `LkAdtRebuildService` reads staged ADT via `LkAdtReader`, overlays MCLY/MCAL/MCSH/MCRF, serializes via `LkAdtWriter.Build`.
7. **G3s** — `AdtStructuralValidator` fail-closed; `rebuildApplied` contract.

---

## 4. Gates

| Gate | Pass condition | Status |
|---|---|---|
| GQ | Minimap filter reproduces known easy matches | PASS |
| G0 | Non-vacuous self-donor tile `16_40` output ≠ base | PASS |
| G1 | 2-based sub-ADT windows recover known pastes | PASS |
| G2 | Per-lane non-target fields byte-identical | PASS |
| G3 | `adt validate` 100%, two-run SHA-256 identical, one review file per tile | PASS |
| G3s | Structural validity: flags/AreaId/HoleMask/positions/MCSE/MFBO preserved | PASS |
| G4 | WDT+WDL present, counts agree, per-field provenance complete | PASS |
| G4r | Lineage record for every tile/field; report set from manifests | PASS |
| G5 | **Operator live viewer confirmation** | **PENDING — operator-owned** |

---

## 5. Current output state (verified 2026-12-11)

- Cohesive folder: `wow-viewer/output/exports/cohesive-311-fullcorpus/` = **1,496 ADTs** + WDT + WDL, 0 zero-byte, `adt validate` 1496/1496.
- Lineage: 41,888 rows (1,496 × 28), 0 silent drops.
- Atlas: `wow-viewer/output/exports/atlas/three_way_merge_provenance.{png,json}` regenerated 2026-12-11 02:29, `provenanceLevel=applied`, 1,452 regenerated / 44 ghost-rebuilt.
- Gates: G3/G3s/G4/G4r PASS; two-run SHA-256 identical.
- **G5 operator live-viewer re-proof owed** — this is the only remaining gate.

---

## 6. What is NOT in this plan (explicitly out of scope)

- **T014** — full 89-map donor batch (operator-owned, resumable, ~10 min/map). Not run.
- **Museum as a wholesale source** — reference only, per settled rule.
- **MPRR as a terrain source** — excluded (bristled point cloud).
- **MCCV `Full` brightness** — reverted to `Halved` (viewer 2× multiply).
- **Any new ad-hoc patch** — further work must be a named task in this plan, approved by the operator.

---

## 7. Next bounded step

The pipeline is complete at the source/evidence level. The only remaining gate is **G5**:
operator opens `wow-viewer/output/exports/cohesive-311-fullcorpus/` in the viewer and confirms
terrain/textures/objects/liquid/MCCV render correctly on the regenerated tiles (including the 44
ghost-rebuilt tiles and the 1,144 blank-based tiles). No code change is proposed until G5 feedback
identifies a specific defect.