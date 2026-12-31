# Deterministic `development` Map Restoration Architecture

**Status:** Active regrouping architecture (2026-12-31).
**Companion Plan:** [`pm4-mastering-and-inspector-plan.md`](pm4-mastering-and-inspector-plan.md)
**Operator Runbook:** [`../WoWViewer/development-map-restoration.md`](../WoWViewer/development-map-restoration.md)
**PM4 Naming Authority:** Titi's `PM4.md` & `MakePathing.md` ([2026-12-31 PM delta](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31b.md))

This document defines the clean, deterministic architecture for restoring the `development` map.
It intentionally **pauses ML training** and **retires noisy chunk-donor patchwork** until a
repeatable, verifiable, deterministic baseline exists.

---

## 1. Core Principles (Regrouping Contract)

1. **Deterministic first.** Every tile modification must trace directly to real game data
   (`original_development`, multi-era client MPQs via C# `MpqArchiveCatalog`, `WL*`, WDL, or PM4/PD4).
   No invented detail, no hallucinated terrain relief.
2. **Smooth, honest terrain with sharp ridgelines.** For tiles without an authentic ADT or verified
   whole-tile donor, prioritize clean low-frequency shape + accurate water planes + sharp ridgelines
   from `MPRR` steepness and Sobel creases — never noisy mid-frequency chunk-donor pastes.
3. **Retextured clones still count as geometry donors.** Seasonal or retextured map copies (such as
   Winter Arathi Basin vs. standard Arathi Basin) share identical terrain geometry and hillshade
   structure even when RGB tileset textures differ completely. Geometry matching must be
   **albedo-invariant**.
4. **Tier 1 authentic tiles are untouchable.** Authentic `original_development` split ADTs are
   converted cleanly to monolithic LK ADTs and never overwritten by donors or generated terrain.
5. **ML training is paused.** No new training runs until the deterministic 5-tier baseline produces
   consistently clean results without mixing good and bad tiles.
6. **C# owns all data operations.** MPQ reads, ADT/WDL/PM4/PD4 mastering, matching, and writing live
   in `WowViewer.Core*` and `tools/`. Never hardcode machine-local client paths in source or docs.

---

## 2. What Each Real Game Signal Gives Us

```mermaid
flowchart LR
    subgraph AUTH["Authentic original_development"]
        ROOT["Root ADTs (466)\nMCVT / MCNR"]
        TEX0["_tex0.adt (333)\nMCLY / MCAL / MTEX"]
        OBJ0["_obj0.adt (426)\nMDDF / MODF"]
        PM4["PM4 Tiles (616)\nMPRR / MPRL / MSUR / MSLK"]
        WDL["development.wdl\n17x17 + 16x16 heights"]
        MINI["Minimaps (2,132)\n256x256 RGB"]
        WL["WL* Liquid Files\nWLW / WLM / WLQ / WLL"]
    end

    subgraph DONORS["Multi-Era Donor MPQs (via C# MpqArchiveCatalog)"]
        MPQ053["0.5.3 Alpha Client"]
        MPQ301["3.0.1 Pre-Release Client"]
        MPQ40X["4.0.x Early Cataclysm Client"]
    end

    subgraph RECOVER["Deterministic Recoverable Outputs"]
        OUT_H["Exact or Donor Terrain Height"]
        OUT_R["Sharp Ridgelines and Smooth Base"]
        OUT_L["Exact Liquid Planes and Beds"]
        OUT_O["Exact WMO and M2 Placements"]
        OUT_T["Verified Textures or Minimap MCCV"]
        NO["Not Recoverable Without Guessing\n(missing mid-freq micro bumps)"]
    end

    ROOT --> OUT_H
    TEX0 --> OUT_T
    OBJ0 --> OUT_O
    WDL --> OUT_R
    WL --> OUT_L
    MINI --> OUT_R
    MINI --> OUT_T
    PM4 --> OUT_L
    PM4 --> OUT_O
    PM4 --> OUT_R
    MPQ053 --> OUT_H
    MPQ301 --> OUT_H
    MPQ40X --> OUT_H
    MPQ053 --> OUT_O
    MPQ301 --> OUT_O
    MPQ40X --> OUT_O
    MPQ053 --> OUT_T
    MPQ301 --> OUT_T
    MPQ40X --> OUT_T
    WDL -.->|"cannot invent alone"| NO
```

*Canonical corpus:* `wow-viewer/test_data/original_development/World/Maps/development` and
`wow-viewer/test_data/original_development/World/Textures/Minimap`. Note that PM4 stems are
zero-padded (`development_00_00.pm4`), while ADT stems are unpadded for single-digit coordinates
(`development_0_0.adt`). Always resolve companions through the C# resolver helpers.

---

## 3. Five-Tier Deterministic Restoration Decision Tree

```mermaid
flowchart TD
    START["Target Tile (x, y)\nfrom development.wdt"] --> Q1{"Has authentic\noriginal_development\nroot ADT?"}
    Q1 -- "Yes" --> T1["Tier 1: Authentic Conversion\nCataclysmSplitToLkConverter\n(never overwritten)"]
    Q1 -- "No" --> Q2{"Verified whole-tile or\nmacro-region donor?\n(Sobel + MPRR + hillshade)"}
    Q2 -- "Yes" --> T2["Tier 2: Verified Donor\n0.5.3 / 3.0.1 / 4.0.x / self-authored\nZ-anchored via DevelopmentDonorZAligner\n(WDL -> WL* -> MPRL -> borders -> clamp)"]
    T2 --> Q2T{"Does donor RGB\nalbedo also match?"}
    Q2T -- "Yes" --> T2A["Keep donor height, objects,\nAND donor MCLY/MCAL/MTEX"]
    Q2T -- "No (retextured clone)" --> T2B["Keep donor height + objects;\nbake target minimap into MCCV"]
    Q2 -- "No" --> Q3{"Has WDL or\nWL* liquid data?"}
    Q3 -- "Yes" --> T3["Tier 3: Smooth Ridgeline Terrain\nWDL + WL* bed/bank + MPRL contacts\n+ MPRR/Sobel ridge creases + MCCV\n(ZERO chunk-donor patchwork)"]
    Q3 -- "No" --> Q4{"Has MPRL or\nneighbor borders?"}
    Q4 -- "Yes" --> T4["Tier 4: Anchored No-WDL Terrain\nWL* / MPRL / neighbor continuation\n+ smooth fill + MCCV"]
    Q4 -- "No" --> T5["Tier 5: Ghost Portal Tile\nDangling cross-tile MSLK->MSPI->MSPV\nportals + MPRR/MPRL"]

    T1 --> PM4OBJ["Exact PM4/PD4 Object Patching\n(7-DOF Umeyama + ICP + Z lock)"]
    T2A --> PM4OBJ
    T2B --> PM4OBJ
    T3 --> PM4OBJ
    T4 --> PM4OBJ
    T5 --> PM4OBJ
```

### Z-Anchoring Priority for Tier 2 Donors (`DevelopmentDonorZAligner`)

When a donor tile is transferred to a different coordinate or lacks matching raw elevation:
1. **WDL 17×17 anchors** (highest authority for shape and vertical offset when WDL exists).
2. **`WL*` liquid bed/bank + `MH2O`-to-`WL*` water lock** (anchors shoreline elevation directly).
3. **PM4 `MPRL` ground contacts & `MPRR` liquid leaves** (measured `MPRL` MAE ~1.8 yd).
4. **Multi-pass neighbor border propagation** (eliminates seams against Tier 1 and anchored neighbors).
5. **No-WDL relief clamp** (`--donor-max-relief-no-wdl`, prevents wild vertical excursions when no
   WDL exists; rigid `MDDF`/`MODF` ground-follow adjusts placed objects with terrain deltas).

---

## 4. Texture-Invariant Donor Matching (Why Winter Arathi Basin Missed)

Earlier Tier 2 matching gated donor acceptance using raw RGB Pearson correlation
(`ComputeRgbPearson >= 0.55`). That fails whenever Blizzard retextured a copy of an existing map:
for example, a **Winter Arathi Basin** tile has identical mountains, roads, cliffs, and hillshade
as standard Arathi Basin, yet snow textures invert/flatten raw RGB colors and drop RGB Pearson
below the gate.

Decoupling **geometry matching** from **texture copying** solves this deterministically:

```mermaid
flowchart LR
    TGT["Target Minimap + PM4 MPRR"] --> FEAT_T["Shape Descriptor\n1. Sobel gradient mag & dir\n2. High-pass luminance NCC\n3. MPRR 64x64 steep/cover/liquid"]
    DNR["Donor Minimap + Donor MPRR\n(0.5.3, 3.0.1, 4.0.x, self)"] --> FEAT_D["Shape Descriptor\n1. Sobel gradient mag & dir\n2. High-pass luminance NCC\n3. MPRR 64x64 steep/cover/liquid"]

    FEAT_T --> SCORE{"Albedo-Invariant\nGeometry Score\n+ macro offset consensus"}
    FEAT_D --> SCORE

    SCORE -- "Reject" --> FALL["Fall through to Tier 3\nSmooth Ridgeline Terrain"]
    SCORE -- "Accept Geometry" --> COPY_G["Copy Donor Height (MCVT/MCNR)\n+ Objects (MDDF/MODF)\n+ Z-Anchor Alignment"]
    COPY_G --> RGB_CHK{"RGB Albedo\nPearson Gate"}
    RGB_CHK -- "Matches" --> COPY_T["Also copy donor\nMCLY / MCAL / MTEX"]
    RGB_CHK -- "Differs (e.g. Winter BG)" --> MCCV_T["Bake target minimap\ninto MCCV vertex colors"]
```

**Why this matters:**
- Unlocks retextured PVP battleground clones (e.g. Winter Arathi Basin) and seasonal variants.
- Eliminates false rejections caused by lighting tint or snow/ash swaps.
- Prevents pasting summer grass textures onto snow tiles by keeping texture transfer behind its own
  explicit albedo gate.

---

## 5. Exact PM4/PD4 Object Recovery Pipeline

Titi's `PM4.md` establishes exact float32 placement math and WMO/M2 surface provenance. We pair
complete PM4 mastering (fixing the `BuildAdjacencyAndPools` bug first in Phase 1) with a Stage-1
PD4 WMO library and M2 collision library:

```mermaid
flowchart LR
    MPQ["Donor Client MPQs\n(0.5.3 / 3.0.1 / 4.0.x)"] --> PD4["Stage-1 PD4 WMO Library\nPm4Pd4LibraryBuilder"]
    MPQ --> M2LIB["M2 Collision Library\nPm4M2LibraryMatcher"]
    MPQ --> MASTER["Complete PM4 Mastering\nPm4MapMasteringService\n(+ .provenance.json)"]

    PD4 --> MATCH["Geometry & Provenance Matcher\nPm4ProvenanceObjectMatcher"]
    M2LIB --> MATCH
    MASTER --> MATCH
    DEV_PM4["original_development\n.pm4 Tiles"] --> MATCH

    MATCH --> SOLVE["Exact 7-DOF Solver\nPm4ExactPlacementSolver\n(Umeyama + trimmed ICP\n+ M2 scale1024 snap\n+ WMO MSUR+0x1C Z lock)"]
    SOLVE --> PATCH["Pm4AdtPlacementPatcher\n(MDDF / MODF -> LK ADT)"]
```

Key accuracy rules (from Titi's `PM4.md`):
- M2 corner-0 XY/Z placement order with double-precision `cos`/`sin` on float32 angles.
- WMO `MSUR+0x1C` (`PlacementZ`) locks vertical placement without arbitrary scaling.
- `PATHCHUNKLIQUIDS` 9×9 vertex-wetness rule recovers accurate liquid outlines and heights.
- `MOGP 0x80` unreachable WMO groups are excluded as floors and blockers.
- PD4 `.pd4` caches restore `(raw.Y, raw.X, raw.Z)` axes to match `Pm4BinaryWriter.WritePd4Msvt`.

---

## 6. Retired & Paused Lanes

| Lane / Idea | Status | Reason & Evidence |
|---|---|---|
| **Chunk-donor patchwork + WDL refinement** | **Retired** | Injects incoherent mid-frequency noise and wrong height assumptions, mixing bad tiles with good tiles. |
| **Raw RGB-only donor gating (`Pearson >= 0.55`)** | **Replaced (Phase 2)** | Misses retextured clones (e.g. Winter Arathi Basin) where terrain shape matches identically but tileset colors differ. |
| **Minimap → height ML regression (v318)** | **Stopped** | Input information limit: minimap luma vs hillshade correlation is only ~0.20 on 0.5.3 ([receipt](../../specs/318-wdl-refiner-v7/evidence/minimap-to-height-information-limit-2026-12-18.md)). |
| **7-channel MPRR-steep ML refiner** | **Paused / failed closed** | Roughness ratio regressed to `1.9387 > 1.2` vs `1.135` baseline ([receipt](../../specs/325-development-map-terrain-lane/evidence/mprr-steep-ablation-2026-12-27.md)). |
| **No-WDL WDL17 ML prior (Tier 2)** | **Stopped** | Failed gate: `r = -0.0496`, MAE 124.32 yd, 32 spikes ([receipt](../../specs/325-development-map-terrain-lane/evidence/wdl17-prior-gate-result-2026-12-27.md)). |
| **Old `dev-map-trestle-residual-t6` build** | **Rejected** | 52.91–55.01 yd corner spikes on flat tiles ([Amendment A4](../../specs/325-development-map-terrain-lane/AMENDMENT-2026-12-27-restoration-contract.md)). |
| **All further ML training** | **Paused** | Revisit only after the deterministic baseline is clean, repeatable, and visually accepted. |
| **3.3.5 / Museum as donor source** | **Excluded by policy** | `335-dev` contains derived/non-authoritative overlays; prefer `0.5.3`, `3.0.1`, `4.0.x`, and `original_development` self-authored tiles ([Amendment A4](../../specs/325-development-map-terrain-lane/AMENDMENT-2026-12-27-restoration-contract.md)). |
