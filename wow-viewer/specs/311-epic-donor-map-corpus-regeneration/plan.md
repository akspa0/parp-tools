# Implementation Plan: Unified Donor-Map Regeneration (DRAFT — FOR OPERATOR CRITIQUE)

**Branch**: `311-epic-donor-map-corpus-regeneration` | **Date**: 2026-12-10 | **Spec**: [`spec.md`](spec.md)

**Input**: Epic 311 spec + operator intent 2026-12-10, including the operator's answers to the five critique questions and the minimap quick-filter direction.

**Status**: SUPERSEDED 2026-12-11. This DRAFT plan's write-path assumption (byte-level patch only,
no reader→writer round-trip) was abandoned during implementation. The **approved contract is
[`plan-as-built-2026-12-11.md`](plan-as-built-2026-12-11.md)** — a single mermaid chart of the actual
current pipeline (rebuild + Cataclysm split→LK conversion + settled source rules), approved by the
operator 2026-12-11. Refer to that document for the authoritative pipeline, source rules, gates and
current output state.

## Summary

The regeneration is a **river crossing**: four source corpora feed parallel harvest lanes that split up, then meet at one safe convergence point where a single field-level merge writes one cohesive LK ADT folder. The convergence is the only place where sources are allowed to overwrite one another; every lane before it is read-only with respect to the output.

The operator's governing rule: **original files came first, so use them when they have the signal; they usually lack texturing and objects, so add missing signals from the donors; a donor wins where it is strictly more complete.** Museum is allowed only in partial chunks (e.g. MH2O) as a guide, never as a wholesale source.

A **minimap quick filter** runs first as a cheap visual discriminator: it sorts easy matches from hard ones before any expensive WDL/ADT work. It is a filter, not a terrain source.

## Order of operations — mermaid chart

```mermaid
flowchart TD
    DEV[("original_development<br/>came first; full-res on a handful of tiles<br/>usually NO texturing/objects")]
    CLI[("approved clients<br/>3.0.1 alpha/beta + 3.3.5 + Cata alpha<br/>WDL index + high-res ADT payload")]
    PM4[("616 PM4 files<br/>MPRR subdivision guide,<br/>portals, MH2O leaves")]
    AUX[("minimaps + WL* + Museum partial chunks<br/>MCCV imagery, liquid planes, MH2O guide")]

    subgraph F0["PHASE 0 — Foundation (BLOCKING)"]
        direction TB
        F0Q["Q Minimap quick filter<br/>visual similarity + object-mask match<br/>sorts EASY from HARD; filter only, not a terrain source"]
        F0A["A0 Fix self-donor anchor<br/>709/1095 rows resolve wrong ADT<br/>+ regression test + non-vacuous tile 16_40"]
        F0B["A1 Sub-ADT matcher<br/>2-based windows: 2x2, 2x4, 4x4, 8x8, 16x16<br/>MPRR subdivision as guide"]
        F0G["G Ghost-tile reconstruction<br/>LOW-RES TERRAIN SOURCE — runs before the merge<br/>patched like WDL / original / MPRR terrain"]
        F0C["A2 Full 89-map donor batch<br/>operator-owned long run, resumable<br/>(NOT ghost reconstruction)"]
        F0Q --> F0A --> F0B --> F0G --> F0C
    end

    subgraph F1["PHASE 1 — Parallel harvest lanes (disjoint sub-agent slices)"]
        direction LR
        LT["T — terrain<br/>MCVT/MCNR incl. ghost low-res"]
        LX["X — texture/alpha<br/>MTEX/MCLY/MCAL/MCSH"]
        LC["C — MCCV<br/>minimap; Museum byte copy as guide"]
        LO["O — objects<br/>MDDF/MODF"]
        LL["L — liquids<br/>MH2O / WL* / MPRR; Museum MH2O partial"]
    end

    subgraph F2["PHASE 2 — Convergence: THE SAFE CROSSING"]
        direction TB
        F2M["Unified merge service<br/>COMPLETENESS-BASED precedence<br/>one review file per tile, all fields"]
        F2W["Byte-level writes in fixed order<br/>terrain → liquid → texture → objects → MCCV last"]
        F2M --> F2W
    end

    subgraph F3["PHASE 3 — Output & proof"]
        direction TB
        F3O["Cohesive folder<br/>WDT + WDL + all ADTs + textures + objects + liquids"]
        F3G["Gates: adt validate 100%, non-target byte identity,<br/>two-run determinism, per-field provenance"]
        F3V["Operator viewer proof<br/>(live, visual — not from builds/tests)"]
        F3O --> F3G --> F3V
    end

    DEV --> F0
    CLI --> F0
    PM4 --> F0
    AUX --> F0
    F0 --> F1
    DEV --> LT & LX & LO & LL
    CLI --> LT
    PM4 --> LT & LL
    AUX --> LC & LL
    F1 --> F2
    F2 --> F3
```

## Minimap quick filter — existing tooling to wire up, not rebuild

The operator's direction: use minimaps for visual similarity as a **first, quick step**; it tests the tooling and sorts easy data from hard data. Tiles with no matching minimap may be heightmap-only and need the harder 3D analysis later.

Verified existing pieces (do not reimplement):

| Piece | Location | Current state | What is needed |
|---|---|---|---|
| Minimap colour+gradient cosine matcher | `data-harvester/scripts/multi_era_donor_matcher.py` | Works: 32×32 RGB+gradient embedding, threshold, era priority | Wire into the Phase 0 filter; record score per tile |
| Object-mask rasterizer (ADT) | `src/core/WowViewer.Core.IO/Maps/TerrainVisibleObjectMaskRasterizer.cs` | Exists | Reuse as-is |
| PM4 path/building/portal masks | `src/core/WowViewer.Core.IO/Maps/AdtPm4MaskBuilder.cs` | Rasterizes MSLK paths, building footprints, MPRL portals to 257×257 | **Update for PM4 objects** per operator |
| Object-mask → asset thumbnail matcher | `data-harvester/src/harvester/asset_matcher.py` | Works: connected components in predicted mask compared to asset crops | Wire in as the second discriminator |
| Minimap → object-mask models | `spec102/m0.py`, `spec118/object_segment_*`, `v60/real_object_mask_model.py` | Trained/inferred paths exist | Reuse for predicted masks where no ADT object data exists |
| Object-mask preference chain | `data-harvester/src/harvester/teacher_prior.py` | `object_filtered_mask` → `object_precise_mask` → `object_mask` | Reuse for mask selection |

**Filter logic**: a tile is "easy" when a minimap match clears the similarity threshold *and* its object mask agrees with the candidate; "hard" when either signal is missing or disagrees. Easy tiles go straight to the harvest lanes; hard tiles are recorded for the later 3D/correlation work. The filter never writes terrain and never lowers a gate.

**Object-mask library idea** (operator): for tiles with no data, generate every possible object's mask and match mask to image data. This is a second discriminator on the same quick-filter layer, built on `asset_matcher.py` + the PM4 object-mask update — not a new model.

## Signal relationships — what we have vs what we don't

| Signal | Where it exists | Where it is missing | Relationship to use |
|---|---|---|---|
| Minimap RGB | development + donor eras | some tiles have no matching minimap | quick visual filter; disassemble into terrain-shadow + object mask |
| WDL 17×17 | all development tiles | donor WDLs vary by map | low-res index into high-res ADT payload |
| MCVT/MCNR | handful of full-res original tiles | most tiles are WDL-built | target of WDL→MCVT refinement |
| MPRR | 616 PM4 files | absent where no PM4 | subdivision guide + classification; no ground Z |
| Object masks | ADT-derived + PM4-derived | tiles with no ADT and no PM4 | predicted from minimap; matched to asset library |
| MH2O / WL* | original + WL* files | generated tiles | liquid source; Museum partial as guide |
| MCCV | original + minimap bake | generated tiles | vertex colour, written last |

The rule: **disassemble a minimap into its parts** (terrain shadow, object mask, liquid) before comparing; a raw RGB comparison alone is not sufficient for hard tiles.

## Signal inventory — every ADT layer accounted for

A tile is not "done" until every row has a recorded source or an explicit "preserved from base / not applicable" decision. No row may be silently dropped.

### Top-level chunks

| Chunk | Signal | Source rule | Patch behaviour |
|---|---|---|---|
| `MVER` | format version | base | preserved verbatim |
| `MHDR` | chunk offsets | base | offsets fixed only when a chunk is inserted (`MH2O`, `MCCV`) |
| `MCIN` | per-chunk offsets | base | offsets fixed only when a per-chunk chunk is inserted |
| `MTEX` | texture BLP names | original → donor | replaced only when original has none and donor is more complete |
| `MMDX` / `MMID` | model filename table + indices | original → donor | carried with `MDDF`; table and indices must stay consistent |
| `MWMO` / `MWID` | WMO filename table + indices | original → donor | carried with `MODF`; table and indices must stay consistent |
| `MDDF` | doodad placements | original → donor | rows appended/replaced; unique IDs preserved |
| `MODF` | WMO placements | original → donor | rows appended/replaced; doodad refs stay in bounds |
| `MFBO` | flight bounds | base | preserved verbatim (round-trip would drop it) |
| `MH2O` | liquid surfaces (WotLK+ format) | original → PM4 leaf / WL* → Museum partial guide | insert + `MHDR.ofsMH2O` fix; never fabricate a surface |
| `MCLQ` | legacy per-chunk liquid (pre-WotLK / early LK) | 3.0.1 donors may carry this **instead of** MH2O; 3.3.5 used where 3.0.1 lacks the data | preserved verbatim; convert with `LiquidConverter.MclqToMh2o` only when the target needs MH2O |
| `MCRF` / `MCSE` | render flags / sound emitters | base | preserved verbatim |

### Per-MCNK chunks (×256)

| Chunk | Signal | Source rule | Patch behaviour |
|---|---|---|---|
| `MCVT` | 145 interleaved heights | original → donor → ghost low-res → generated WDL+MPRR | byte-level overwrite; interleaved stride 17 |
| `MCNR` | 448 normals | derived from final `MCVT` | recompute after terrain write, never copied independently |
| `MCLY` | texture layer definitions | original → donor | replaced with `MTEX` as one unit |
| `MCAL` | alpha masks | original → donor | replaced with `MCLY` as one unit |
| `MCSH` | shadow layer | base | preserved verbatim |
| `MCCV` | vertex colours | original → minimap bake → Museum byte copy as guide | written **last**; insert + flag `0x40` + `MCIN`/`MHDR`/`MCNK` offset fixes |
| `MCLV` | vertex lighting | base | preserved verbatim |
| `MCSE` | sound emitters | base | preserved verbatim |
| `MCRF` | render flags | base | preserved verbatim |
| `MCLQ` | legacy liquid | base | preserved verbatim |
| `MCSE` | positional sound emitters | base | preserved verbatim; frame is measured, not assumed (`McseFrameEvidence`) |
| `MCMS` | sound emitter references | base | preserved verbatim |
| `MCRW` | split WMO references | base | preserved verbatim |
| `MCBB` | blend batches (20-byte records) | base | preserved verbatim |
| `MCMT` | material/other sub-chunk | base | preserved verbatim |

### MCNK header fields (not chunks — inside the 128-byte MCNK header)

| Field | Signal | Source rule | Patch behaviour |
|---|---|---|---|
| `Flags` | MCNK flags (liquid, holes, MCCV bit `0x40`, etc.) | base | preserved verbatim; only `0x40` set when MCCV is inserted |
| `AreaId` | zone/subzone identity | base | preserved verbatim; never inferred from terrain |
| `NLayers` | texture layer count | base | kept consistent with `MCLY` when texturing is replaced |
| `HoleMask` | terrain holes | base | preserved verbatim — **a real signal, not just structure**: most original development tiles have hole flags set, honouring PM4 underground pathfinding meshes; never cleared or inferred away |
| `PosX` / `PosY` / `PosZ` | chunk world position | base | preserved verbatim |
| `DoodadRefs` / `MapObjRefs` | reference offsets | base | offsets fixed when object tables change |
| `BaseHeight` | MCNK base Z | base | preserved; `MCVT` stays relative to it |

### Map-level

| File | Signal | Source rule |
|---|---|---|
| `development.wdt` | tile table | union of all tiles; `MPHD`/`MWMO`/`MODF` preserved |
| `development.wdl` | low-res height index | copied verbatim from `original_development`; never regenerated in this phase |
| `*.pm4` | provenance | copied intact, SHA-256 recorded |

### Skybox and area identity (cross-file, not ADT chunks)

| Signal | Where it lives | Source rule |
|---|---|---|
| Skybox model | WMO `MOSB` (`WmoSkyboxSummary`), Light DBC `LightSkybox` via `LightParams.LightSkyboxId`, and backdrop-like M2 placements (`WorldSkyboxBackdropClassifier`) | preserved from base WMO/M2 tables and DBC; never regenerated from terrain |
| Area identity | MCNK `AreaId` + `AreaTable` DBC (`AreaIdMapper`, `AreaTableService`) | preserved verbatim from base; `AreaIdentityLayout` is build-scoped (0.5.x packed vs LK direct) |
| WMO flags | `MODF.Flags` incl. `ShowSkybox` `0x40000` (`WmoPortalVisibilityDecision`) | preserved verbatim with `MODF` rows |

**Validity rule:** a generated or patched ADT is not valid unless every structural field above is present and consistent. The byte-level patch path preserves these because it copies the base ADT verbatim and overwrites only selected ranges; the risk is the *generated* tile path (`Pm4AdtTerrainExporter` → `BlankAdtFactory`), which must be checked explicitly for MCNK flags, AreaId, NLayers, HoleMask, MCSE and skybox-bearing placements. `adt validate` alone does not prove these fields are correct — it only proves chunk structure parses.

## Per-tile assembly — mermaid chart

```mermaid
flowchart LR
    B["base ADT<br/>original or generated"]
    T["terrain lattice<br/>donor / original / ghost / PM4"]
    L["liquid<br/>MH2O / PM4 / WL* / Museum guide"]
    X["texture + alpha<br/>MTEX / MCLY / MCAL / MCSH"]
    O["objects<br/>MMDX/MMID/MWMO/MWID/MDDF/MODF"]
    C["MCCV<br/>original / minimap / Museum guide"]

    B --> W1["1. MCVT/MCNR byte patch"]
    T --> W1
    W1 --> W2["2. MH2O insert/fill + offset fix"]
    L --> W2
    W2 --> W3["3. MTEX/MCLY/MCAL/MCSH"]
    X --> W3
    W3 --> W4["4. object tables + placements"]
    O --> W4
    W4 --> W5["5. MCCV last"]
    C --> W5
    W5 --> V["adt validate + provenance + SHA-256"]
```

## Output ADT construction — detailed mermaid chart

This is the "dig into it" view: every contributor, every discrimination step, and the exact chunk that lands in the final LK ADT. The shape of the data is checked at each stage — a source only wins a field if its evidence passes the gate for that field.

```mermaid
flowchart TD
    subgraph SRC["SOURCES — every contributor on hand"]
        S1["original_development ADT<br/>came first; full-res on a handful of tiles<br/>MCVT/MCNR, MTEX/MCLY/MCAL/MCSH,<br/>MCCV, MDDF/MODF, MH2O,<br/>MCNK flags/AreaId/HoleMask, MCSE"]
        S2["approved-client ADT<br/>3.0.1 alpha/beta + 3.3.5 + Cata alpha<br/>high-res MCVT/MCNR, MTEX/MCLY/MCAL,<br/>MDDF/MODF, MH2O"]
        S3["616 PM4 files<br/>MPRR subdivision guide, MSPI/MSPV portals,<br/>MH2O leaves, object masks"]
        S4["minimaps + WL*<br/>MCCV imagery, liquid planes"]
        S5["Museum partial chunks<br/>MH2O as guide only"]
    end

    subgraph DISC["DISCRIMINATION — which source wins each field"]
        direction TB
        D1["Q minimap quick filter<br/>RGB+gradient cosine, object-mask match<br/>sorts EASY from HARD"]
        D2["WDL cell match<br/>17x17 + 2-based sub-windows<br/>SSD, wdlDeltaYd, transform"]
        D3["object-mask agreement<br/>PM4/ADT mask vs minimap crop<br/>second discriminator"]
        D4["review gate<br/>one proposal per field<br/>operator accept; no auto-winner"]
        D5["precedence rule<br/>original when present<br/>donor fills missing signals<br/>donor wins if strictly more complete"]
        D1 --> D2 --> D3 --> D4 --> D5
    end

    subgraph OUT["OUTPUT — one valid LK root ADT per tile"]
        direction TB
        O0["MHDR + MCIN<br/>chunk offsets fixed on insert"]
        O1["MCNK x256 header<br/>Flags, AreaId, NLayers, HoleMask,<br/>PosX/Y/Z, BaseHeight, refs"]
        O2["MCVT 145 floats + MCNR 448 bytes<br/>terrain: original / donor / ghost / PM4<br/>MCNR recomputed from final MCVT"]
        O3["MTEX + MCLY + MCAL + MCSH<br/>texturing: original or donor"]
        O4["MMDX/MMID + MWMO/MWID + MDDF/MODF<br/>objects: original or donor<br/>skybox-bearing M2 + WMO ShowSkybox flag"]
        O5["MH2O + MCLQ<br/>liquid: original / PM4 leaf / WL* / Museum guide<br/>3.0.1 donors may carry MCLQ, 3.3.5 MH2O<br/>preserve native format; convert only if required"]
        O6["MCCV + MCLV<br/>vertex colour: original / minimap / Museum guide<br/>written LAST"]
        O7["MCSE/MCMS/MCRW/MCBB/MCMT + MFBO<br/>preserved from base; never defaulted"]
        O0 --> O1 --> O2 --> O3 --> O4 --> O5 --> O6 --> O7
    end

    S1 --> DISC
    S2 --> DISC
    S3 --> DISC
    S4 --> DISC
    S5 --> DISC
    DISC --> O0
    S1 -.->|"kept-base fields"| O1 & O7
    S2 -.->|"terrain/texture/object fill"| O2 & O3 & O4
    S3 -.->|"portal + MPRR + liquid"| O2 & O5
    S4 -.->|"MCCV + liquid plane"| O5 & O6
    S5 -.->|"MH2O guide only"| O5
```

**What we expect to see when we dig in:**

- `MCVT`/`MCNR`: heights from the winning terrain source, normals recomputed from those exact heights; chunk edges continuous; hole flags preserved (PM4 underground paths).
- `MTEX`/`MCLY`/`MCAL`: original names where present, donor fill where original has none; `NLayers` consistent with `MCLY`.
- `MDDF`/`MODF`: original placements where present, donor fill otherwise; name tables and indices consistent; skybox-bearing M2 and WMO `ShowSkybox` flag intact.
- `MH2O`/`MCLQ`: original surface where present, else PM4 grounded leaf or WL* prior; Museum partial only as a guide; 3.0.1 donors may carry MCLQ where 3.3.5 carries MH2O — preserve the native format and convert only if the target requires it; never fabricated.
- `MCCV`: original colours where present, else minimap bake; written last so it reflects final terrain/liquid.
- `MCSE`/`MCMS`/`MCRW`/`MCBB`/`MCMT`/`MFBO`: byte-identical to base — these are the fields a partial output would silently drop, and G3s exists to catch that.

## Field precedence (operator-approved direction)

| Field | Rule | Notes |
|---|---|---|
| `MCVT` / `MCNR` | original when present; donor where original is low-res/missing; donor wins if strictly more complete | ghost low-res terrain patched the same way as WDL / original / MPRR terrain |
| `MTEX` / `MCLY` / `MCAL` / `MCSH` | original when present; donor fills missing texturing | original tiles usually have none — donor-fill is the common case |
| `MCCV` | original when present; minimap bake; Museum byte copy as guide only | Museum is not a wholesale MCCV source |
| `MDDF` / `MODF` | original when present; donor fills missing objects | original tiles usually have none |
| `MH2O` / `MCLQ` | original when present; PM4 liquid leaf / WL* prior; Museum partial as guide; **3.0.1 donors may supply MCLQ where 3.3.5 supplies MH2O** | never fabricate a surface; preserve the donor's native format, convert only when the target requires it |
| Ghost geometry | PM4 portal rebuild, then patched like any other low-res terrain | 15 no-geometry tiles stay anchor-only |

## Sub-ADT window sizes (operator direction)

Arbitrary sizes are theoretically in scope, typically 2-based, but **practically restrict to 2-based sizes** (2×2, 2×4, 4×4, 8×8, 16×16) — odd shapes like 1×16 produce bad matches and take too long. The client never reads less than 16×16 terrain cells at a time; the player renders 4–8 tiles around them, each with 256 chunks. MPRR's adaptive subdivision is the guide to designer paste granularity.

## Write ordering (fixed, testable)

1. **Terrain** — `MCVT`/`MCNR` via `MuseumPm4MapMerger.PatchTileTerrainFromHeight257`, including ghost low-res terrain.
2. **Liquid** — `MH2O` fill via `FillMissingMh2oFromPm4`; WL* prior only where flagged; Museum `MH2O` partial as guide.
3. **Texture/alpha** — `MTEX`/`MCLY`/`MCAL`/`MCSH` from original or donor.
4. **Objects** — `MMDX`/`MMID`/`MWMO`/`MWID`/`MDDF`/`MODF` via `AdtPlacementEditor`.
5. **MCCV last** — vertex colours derive from the final terrain/liquid state; baking earlier would be invalidated.

## Gates

| Gate | Phase | Pass condition |
|---|---|---|
| GQ | F0Q | Minimap filter reproduces known easy matches; hard tiles are recorded, not silently dropped |
| G0 | A0 | Non-vacuous self-donor tile `16_40` output ≠ base; edge continuity passes; regression test green |
| G1 | A1 | 2-based sub-ADT windows recover known pastes with shuffled/wrong-map controls |
| G2 | F1 | Per-lane: non-target fields byte-identical to source |
| G3 | F2 | `adt validate` 100%; two runs SHA-256 identical; one review file per tile covering all fields |
| G3s | F2 | **Structural validity**: every MCNK has flags, AreaId, NLayers, HoleMask, positions, MCSE/MCMS/MCRW/MCBB/MCMT preserved; skybox-bearing placements and WMO `ShowSkybox` flag intact; no field silently defaulted |
| G4 | F3 | WDT + WDL both present, declared tile counts agree; per-field provenance complete |
| G4r | F3 | Lineage record exists for every tile/field contributor; report set generated from manifests with real numbers and images |
| G5 | F3 | Operator live viewer confirmation — operator-owned |

## Lineage — every contributor to the final output

The operator's rule: **fully log the lineage of every single contributor**. A tile is not done until its lineage record names, per field, the exact source that supplied the bytes and why it won. No field may be silently attributed to "base" without a recorded decision.

### Per-tile lineage record (JSON, one row per tile)

| Field | Recorded for every contributor |
|---|---|
| `tile` | `x_y` id |
| `field` | one of the ADT chunks/header fields in the signal inventory |
| `source` | `original_development` / approved-client build+map+archive+virtualPath / PM4 file / minimap / WL* / Museum partial / generated |
| `evidence` | WDL cell SSD, `wdlDeltaYd`, minimap similarity, object-mask agreement, transform, window offset |
| `decision` | `kept-base` / `replaced` / `filled-missing` / `deferred` with the precedence reason |
| `beforeSha256` / `afterSha256` | byte identity of the field's range before and after |
| `gate` | which gate admitted the write (GQ/G0/G1/G2/G3/G3s) |

This extends the existing `donor-provenance.json` / `donor-transfer-manifest.json` and the provenance atlas rows (`donorBuild`/`donorMap`/`donorTile`/`window`/`transform`/`cellSsd`/`wdlDeltaYd`) to **every field**, not just terrain. Reuse `three_way_provenance_atlas.py` and `tile_provenance_atlas.py` as the renderers; do not fork a new atlas format.

### Report set (markdown + images)

Generated under `wow-viewer/output/exports/reports/` from the lineage JSON, using the existing atlas PNGs and contact-sheet helpers:

1. **`README.md` — the achievement report.** The story of the reconstruction: what priors were actually available (a handful of full-res tiles, a partial WDL, 616 PM4 files, donor corpora, minimaps), what was missing, and how each signal was recovered. Lead with the before/after map image and the counts; make the "impossible with almost no priors" case with real numbers, not adjectives.
2. **`workflow.md` — the order of operations.** Embeds the two mermaid charts from this plan plus the gate table, so the method is reproducible and reviewable.
3. **`lineage.md` — per-field contributor table.** One row per tile/field with source, evidence, decision and hashes; generated from the lineage JSON, not hand-written.
4. **`atlas.md` — visual proof.** Embeds the provenance atlas, weak-signal atlas, minimap/MCCV comparison and object-mask contact sheets already produced by the existing scripts.
5. **`gates.md` — proof ledger.** Gate results with real output (validate counts, determinism hashes, structural validity), and the operator-owned visual proof left explicitly pending.

**Truth rule:** every number and image in these reports comes from a generated manifest or receipt. No fabricated before/after, no claimed visual proof, no "historical certainty" without a control comparison. The reports show what was actually done — which is already remarkable given the priors.

## Deferred — ML lane (operator: defer until regeneration works)

Do not build ML into this plan. Recorded here to seed a future speckit plan:

- **Data representation**: WDL and all ADT terrain as a zarr dataset on tensorstore. Store raw data; write the encoder/decoder in the ML model itself rather than baking interpretation into the dataset.
- **Only proven path**: the v7 WDL→MCVT refinement model from February is the only demonstrated way to rebuild maps with no other priors. WDL→MCVT is possible; a 3M / 10M / 30M parameter model is the target scale per data-harvester research.
- **Do not pursue**: minimap→terrain mesh shape has no working method and has already cost hundreds of dollars. Revisit only if a new, concrete signal appears.
- **Principle**: clean input data and simple models that do one thing right.
- **Later**: the operator's screenshots of earlier terrain can be used for reconstruction once the deterministic workflow works.

## Explicit non-goals — no bogus work

- No ML training, GPU jobs or billed harvests in this plan (deferred above).
- No minimap→mesh-shape model.
- No new minimap matcher from scratch — wire up `multi_era_donor_matcher.py`, `asset_matcher.py` and the existing object-mask models; only the PM4 object-mask update is new.
- No split `_tex0` / `_obj0` / `_obj1` files and no Cataclysm-format ADTs — output stays one LK root ADT set.
- No `LkAdtReader`→`LkAdtWriter` round-trip on existing tiles; byte-level patch only.
- No new writer fork; all writes go through the existing byte-level helpers.
- No wholesale Museum import — partial chunks only, as a guide.
- No odd-shaped paste windows (1×16 etc.); 2-based only.
- No terrain replacement on a tile whose gate failed.
- No fabricated liquid surfaces.
- No partial/Frankenstein ADTs: every structural field (MCNK flags, AreaId, NLayers, HoleMask, positions, MCSE/MCMS/MCRW/MCBB/MCMT, skybox-bearing placements) must be present and consistent, not just the chunks we happened to patch.
- No new `WorldScene` / `ViewerApp` members; no source file above ~2,000 lines.
- No release tag, viewer feature work or real-client proof by this plan.

## Sub-agent slice boundaries

Per AGENTS §2, each lane is a fresh sub-agent with a disjoint write scope. The primary agent keeps architecture, spec interpretation, conflict resolution and operator handoff. No slice may edit `WorldScene`, `ViewerApp`, `AlphaWdtWriter`, or another spec's `tasks.md`.

## Clarification recorded

**A2 is the full 89-map donor batch** — the operator-owned, resumable long run over all 3.0.1-8303 WDL maps (~10 min/map), not ghost-tile reconstruction. Ghost reconstruction is lane G, moved into Phase 0 as a low-res terrain source per operator direction.

## 2026-12-11 T014 supersedes the WDL-only A2 scope

Inspect uses Map.dbc and internal MPQ listfiles, probes all 64×64 root ADT names per
directory, reads the bytes and records per-tile hashes. Derive every outer grid from ADT heights and compare it with any native WDL. Match each map independently,
retain per-map candidates and publish the transfer ledger only on complete coverage.
Separate the donor inventory from winners, review and operator-owned application.

## Original WDL replay · 2026-12-11

Read the original WDL in native yards. Index the 545 samples per grid, expand
low-resolution main and ghost frames separately, then search cells globally by
four corners and center under eight orientations. Resolve unique signatures
through the hashed MPQ inventory, route all 145 donor vertices to the matched
destination, and withhold collisions. Write isolated pending previews, rebuild
their overviews, and verify stored meshes, ADT validity and repeatability.
See [workflow and measured crossing](evidence/donor-pipelines-2026-12-11.md).
