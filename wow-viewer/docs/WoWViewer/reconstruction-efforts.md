# Reconstruction efforts — restoring the `development` map from game files

> [!NOTE]
> **2026-12-31 Regrouping Update:** This file is the **historical ledger through 2026-12-18**.
> The current active architecture, Mermaid diagrams, and 4-phase deterministic plan live in:
> - [`../architecture/development-restoration-architecture.md`](../architecture/development-restoration-architecture.md)
> - [`../architecture/pm4-mastering-and-inspector-plan.md`](../architecture/pm4-mastering-and-inspector-plan.md)
> - [`development-map-restoration.md`](development-map-restoration.md) (updated pipeline guide)
>
> In particular, the 2026-12-18 note below stating "Museum covers 100% / donor lane closed" was
> superseded by Amendment A4 (2026-12-27) and Spec 329 (2026-12-31), which restore from
> `original_development`, multi-era donor MPQs (`0.5.3` / `3.0.1` / `4.0.x`), and PM4/PD4 data
> rather than treating `335-dev` / Museum as authoritative.

This document is the consolidated record of every attempt to restore the `development` map from
data that resides in the various game files: the original development corpus, the PM4 collision
files, the WDL height index, the minimap images, the `WL*` liquid bodies, and the multi-era donor
builds (0.5.3, 2.0.0, 3.0.1, 3.3.5, 4.0.1). It explains the **ghost tiles**, what the **PM4 data**
actually contains (and what it does not), and why each reconstruction route was accepted, rejected,
or parked.

It is a narrative and evidence index, not a runbook. The operator runbook for the PM4-backed
restoration tool is [`development-map-restoration.md`](development-map-restoration.md).

---

## 1. The target and the base

The `development` map is the **target**. It does not exist in any shipped game build; it is a
development-era map whose authored record is partial. The base on hand is
`wow-viewer/test_data/original_development/World/Maps/development`:

| Input | Count / shape | Notes |
|---|---|---|
| `.pm4` collision files | 616 | 502 carry `MPRR`; 265 carry `MPRL` |
| root `.adt` | 466 | includes 114 zero-byte withheld coordinates |
| `_tex0.adt` | 333 | `MCLY`/`MCAL` (and `MTEX`) in headerless MCNK chunks |
| `_obj0.adt` | 426 | `MDDF`/`MODF` placements |
| `development.wdl` | 1 | 17×17 outer + 16×16 inner height index |
| minimaps | 2,132 | `World/Textures/Minimap/development_<x>_<y>.png` |

The map is a **Cataclysm split-format family**: the root ADT carries `MCVT`/`MCNR` only, `_tex0.adt`
carries the texture layers and alpha, and `_obj0.adt` carries the object placements. PM4 files
zero-pad both tile numbers (`development_00_00.pm4`); ADTs are unpadded for single digits
(`development_0_0.adt`, `development_0_0_obj0.adt`). Companion paths must be resolved through the
resolvers, never by appending a suffix to the raw PM4 stem.

The source policy was corrected on 2026-12-16: the development map is the target, `original_development`
is the base, the Zarr donor archive (game data) fills the gaps, and `335-dev` / the Museum are **not**
sources. See
[`source-policy-correction-2026-12-16.md`](../../specs/318-wdl-refiner-v7/evidence/source-policy-correction-2026-12-16.md)
and
[`development-target-correction-2026-12-17.md`](../../specs/321-epic-native-client-signal-path/evidence/development-target-correction-2026-12-17.md).

### Coverage today

| Set | Count |
|---|---:|
| WDT-indexed slots (`development.wdt` MAIN, 64×64) | 1,496 |
| Present in the **Museum** corpus (`WoWMuseum/335-dev`) | **1,496 (100%)** |
| `original_development` root ADTs | 466 (352 WDT-indexed) |
| Spec 317 rebuild output tiles (`v317-lk-museum-smooth-merged`) | 1,337 |
| WDT-indexed slots not in the rebuild output | 159 |
| — of those, with an original root ADT | 24 |
| — of those, with a Museum ADT | **159** |
| — of those, with neither an original root ADT nor a Museum ADT (**truly missing**) | **0** |

**Correction (2026-12-18).** The 2026-12-17 coverage policy called 135 of the 159 rebuild-uncovered
slots "truly missing" because it counted only `original_development` and the rebuild output. The
Museum corpus (`WoWMuseum/335-dev`) is the base the rebuild was anchored to and it carries **all
1,496 WDT-indexed slots**, so every one of the 159 already has an authored tile and there are **no
truly missing tiles**. The donor-replacement lane is closed. The 114 zero-byte coordinates are not
WDT-indexed and are not donor targets. See
[`coverage-museum-correction-2026-12-18.md`](../../specs/321-epic-native-client-signal-path/evidence/coverage-museum-correction-2026-12-18.md)
and [`rebuild-coverage-policy-2026-12-17.md`](../../specs/321-epic-native-client-signal-path/evidence/rebuild-coverage-policy-2026-12-17.md).

```mermaid
flowchart TD
    WDT["development.wdt<br/>1,496 indexed slots"] --> REB["Spec 317 rebuild<br/>1,337 tiles"]
    WDT --> MUSEUM["Museum corpus (335-dev)<br/>1,496 / 1,496 present"]
    WDT --> UNCOV["159 not in the rebuild"]
    UNCOV --> ORIG["24 have an original root ADT"]
    UNCOV --> MUSEUM2["159 have a Museum ADT"]
    MUSEUM2 --> NONE["0 truly missing<br/>donor-replacement lane closed"]
    NONE -.->|"superseded 2026-12-18"| TRIAGE["Triage: interior vs ocean/edge"]
    TRIAGE -.-> QUAL["Qualify a donor"]
    QUAL -.-> STAGE["Stage with --rebuild-root"]
    STAGE -.-> T014["T014 operator viewer acceptance"]
```

---

## 2. What each game file can and cannot give us

```mermaid
flowchart LR
    subgraph TERRAIN["Terrain height"]
        ADT["root ADT<br/>MCVT / MCNR"]
        WDL["development.wdl<br/>17x17 outer + 16x16 inner"]
        MINI["minimap PNG<br/>256x256 RGB"]
        DONOR["donor ADTs<br/>0.5.3 / 2.0.0 / 3.0.1 / 3.3.5 / 4.0.1"]
    end
    subgraph OBJECTS["Objects and liquid"]
        PM4["PM4<br/>MPRL / MSUR / MPRR / MSLK"]
        OBJ0["_obj0.adt<br/>MDDF / MODF"]
        WL["WL* liquid bodies"]
        MH2O["MH2O liquid surfaces"]
    end
    subgraph PAINT["Texture and alpha"]
        TEX0["_tex0.adt<br/>MCLY / MCAL / MTEX"]
        PAINT1["native 64x64 PAINT1"]
        ALPHA["zarr alpha_256"]
    end

    ADT -->|"exact where present"| OUT["development tile"]
    WDL -->|"low-res prior only"| OUT
    MINI -->|"shading / albedo, not height"| OUT
    DONOR -->|"whole-tile or residual"| OUT
    PM4 -->|"object placement + liquid height"| OUT
    OBJ0 -->|"placements"| OUT
    WL -->|"liquid plane"| OUT
    MH2O -->|"liquid surface"| OUT
    TEX0 -->|"layers + alpha"| OUT
    PAINT1 -->|"matching signal"| OUT
    ALPHA -->|"coarse matching signal"| OUT
```

### 2.1 PM4 — what the collision files actually contain

The PM4 files are the richest non-ADT source, but they are **collision geometry, not terrain**.
Titi's PM4 document (the naming and semantics authority) states plainly that terrain heights are not
stored in PM4 — they are the ADT's. The Spec 324 read-only audit over the 616-file corpus confirmed
this with controls:

| Question | Measured result | Verdict |
|---|---|---|
| Does `MPRR` carry terrain Z beyond the leaf liquid height? | leaf-type correlations `0x19` 0.0049, `0x29` 0.0002, `0x20` 0 records; liquid height vs terrain Z 0.0158 (shuffled 0.0001) | **No** |
| Do leaf types `0x19`/`0x29`/`0x20` encode a height-like signal? | `0x19` 5,277 leaves, `0x29` 17,820 leaves, `0x20` 0 leaves; correlations at noise level | **No — classification only** |
| `MPRL` Z vs ADT terrain Z | `medianAbs=24.7246` yd, `1,450/69,652` within 0.1 yd | Large residual |
| `MSUR` placement Z vs ADT terrain Z | `medianAbs=15.7929` yd, `46/18,895` within 0.1 yd | Large residual |
| `_obj0.adt` `MODF` placement Z vs ADT terrain Z | `medianAbs=49.1558` yd, `5/255` within 0.1 yd | Large residual |
| `MPRL` Z vs `MSUR` placement Z | `medianAbs=3.1397` yd, `940/18,895` within 0.1 yd | Closer, not a reconstruction |
| `MPRR` steep vs `MCNR` normal Z | `r=-0.0290` (shuffled `-0.0003`, wrong-tile `-0.0042`) | **No** |
| `MPRR` steep vs ADT terrain mesh | `r=-0.0240` (shuffled `0.0000`, wrong-tile `0.0015`) | **No** |
| `MPRR` steep vs minimap gradient | `r=0.1771` (shuffled `0.0001`, wrong-tile `0.0159`) | **Positive, with controls** |
| `MPRR` walkable vs `_tex0` `MCAL`/`MCLY` | `r=-0.0133` (shuffled `0.0008`, wrong-tile `-0.0100`, 6,340,608 samples) | **No** |
| `MPRR` covered vs `_obj0` placements | `frac=0.0342` (shuffled `0.0473`, wrong-tile `0.0236`, 58,338 samples) | **Not enriched** |
| `MPRR` steep rate vs WDL steep rate | 10.02% vs 11.90% (delta −1.88 pp; MPRR higher on 176 tiles, WDL higher on 246) | Measured |

The corpus leaf-type histogram (3,247,873 leaves):

| Leaf type | Meaning (Titi) | Count |
|---|---|---:|
| `0x03` | walkable ground | 1,483,949 |
| `0x05` | too steep | 1,016,226 |
| `0x09` | liquid deep enough to swim | 62,688 |
| `0x11` | ground covered by an object | 655,672 |
| `0x19` | liquid under an object floor | 8,675 |
| `0x29` | liquid with an object | 20,663 |

The slack/window audit also closed the "hidden data" question: every constant field is constant
(`distinct=1` across 502 non-empty files), `uncovered=0` of 177,290,071 bytes, `MSVI`/`MSLK` windows
are back-to-back `517,783/517,783`, `MSVT` first-use `309/309`, and the `MSHD` shared rectangle holds
`620/657` exact. There is no hidden terrain signal in the padding or the reserved fields.

**What PM4 is good for:** object placement restoration (the `restore-unauthored` path), liquid height
(the `MPRR` liquid-leaf height at `+0x04` is already grounded — 53,359/54,065 = 98.7% within 0.25 yd
of `MH2O`, median miss 0.049 yd), and ghost-tile portal boundaries (the `MSLK → MSPI → MSPV`
cross-tile links).

**What PM4 is not good for:** terrain height. The MPRR refiner's per-vertex relief was removed
(`MaxMprrRelief = 0`) because MPRR carries no ground Z and the relief produced a `\` artifact and
wonky chunks.

Receipts:
[`mprr-z-2026-12-17.md`](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) ·
[`mprr-terrain-signal-2026-12-17.md`](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) ·
[`ruled-out-register-2026-12-17.md`](../../specs/279-decode-pm4-format/evidence/ruled-out-register-2026-12-17.md) ·
[`pm4-format-reference.md`](../research/pm4-format-reference.md)

```mermaid
flowchart TD
    PM4["PM4 file"] --> MPRL["MPRL<br/>object placement records"]
    PM4 --> MSUR["MSUR<br/>surface records"]
    PM4 --> MPRR["MPRR<br/>512x512 cell types"]
    PM4 --> MSLK["MSLK<br/>cross-tile links"]
    PM4 --> MSPI["MSPI / MSPV<br/>portal quads"]

    MPRL -->|"placement XY + Z"| OBJREST["Object placement restoration<br/>restore-unauthored"]
    MSUR -->|"placement Z"| OBJREST
    MPRR -->|"leaf liquid height +0x04"| LIQ["MH2O liquid fill<br/>98.7% within 0.25 yd"]
    MPRR -->|"steep / walkable / covered"| CLASS["Classification only<br/>NOT terrain height"]
    MSLK --> MSPI --> MSPV --> GHOST["Ghost-tile portal boundary<br/>44 of 59 tiles"]
    MPRR -.->|"r=-0.029 vs MCNR"| NOZ["No terrain Z<br/>ruled out R3-R9"]
```

### 2.2 WDL — a low-res index, not a height source

The WDL is a 17×17 outer + 16×16 inner height index. It is useful as a **prior** and as a **shape
gate**, but it is coarse and unreliable as a direct height source. The Spec 314 normal-guided refiner
reached 0.85 yd MAE on Alpha Kalidar and 1.62 yd on Wrath Northrend against the WDL anchors, and the
donor residual transfer reached 3.36 yd MAE versus 28.05 yd for a raw copy. The Spec 317 rebuild's
WDL MAE was 33.24 yd mean / 355.58 max — a real measurement, not a pass.

### 2.3 Minimap — the authored record, but shading not height

The minimaps are the authored visual record (so the MAE gate is honest), but they are shaded
albedo, not height. The Spec 317 rebuild used DepthAnything-v2 via the local ComfyUI server plus
WDL-anchor calibration. The minimap is also the strongest **donor-matching** signal: the Spec 318
minimap-donor discovery found 170 strong matches (corr ≥ 0.8, up to 0.997), 85 of them blank tiles,
clustering into copied regions with a constant per-region offset.

### 2.4 Donor builds — the multi-era archive

The Zarr donor archive (`wow-viewer/output/zarr/donor-archive`) holds five complete revisions:

| Revision | Build | Notes |
|---|---|---|
| `01M9Q6PN7KG4SZ52Q2EQY2XEXE` | 0.5.3.3368 | 1,872 tiles; `minimap_rgb`, `height_257`, `alpha_256`, `mcly_texture_ids`, MDDF/MODF; **no MCCV** |
| `01M9QB94A5KQXXBPPZTKZ3Q5M1` | 2.0.0.5610 | — |
| `01M9QRGXMW9T126DWCSXC910ZB` | 3.0.1.8303 | `mcvt`, `mccv_rgb`, `alpha_256`, `minimap_rgb` (where authored), MDDF/MODF |
| `01M9RAY7X5AE9RRR8CTEP8HMWA` | 3.0.1.8334 | — |
| `01MA17KATNKV94W58BAE6S4ZMQ` | smoke | — |

Per-map signals include `minimap_rgb`, `mtex_texture_paths`, `height_257`, `alpha_256`,
`mcly_texture_ids`, `mcly_layer_mask`, `hole_mask_16`, `mcnk_flags_16`, `area_id_16`, `normal_xyz`,
`mddf`, `modf`, `mmdx`, `mwmo`, `wdl_outer_17`, `wdl_inner_16`, `liquid_*`, `shadow_mask`, `wdt_flags`.

---

## 3. Ghost tiles

**Ghost tiles** are tiles that the PM4 cross-tile links reference but that are absent from the
development ADT corpus. There are **59** of them. They are not the same as the 135 truly-missing
WDT-indexed slots: the ghost set is defined by PM4 link geometry, and all 59 are present in the
Museum (6 also carry a base ADT).

| Ghost-tile fact | Value |
|---|---:|
| Ghost tiles (referenced by PM4 links, absent from dev ADTs) | 59 |
| With recoverable portal geometry (`MSLK → MSPI → MSPV`) | 44 |
| Without link geometry | 15 |
| Portal polygons recovered | 571 |
| Portal minimum Z within 5 yd of WDL minimum | 13/44 (30%) |
| `WL*` files covering ghost tiles | 4 of 70 files (118 tiles total) |

### How ghost tiles were reconstructed

The reconstruction collects one ground sample per portal polygon: the `MSLK` cross-tile link selects
an `MSPI` window, the `MSPV` vertices are transformed to world space, and the polygon's centroid XY
plus **minimum Z** becomes a ground sample (the polygons are vertical walls, so the mean/max are wall
tops and the minimum is the ground contact). Those samples build a 257×257 IDW surface. The tile is
then stitched to its four neighbours' shared edges (exact boundary copy + weighted interior blend),
with fallbacks in order: the tile's own `MH2O` liquid surface (terrain within ~2.7 yd of liquid), then
a `WL*` body, then the portal IDW.

```mermaid
flowchart TD
    LINK["PM4 MSLK cross-tile link"] --> WIN["MSPI window<br/>MspiFirstIndex / MspiIndexCount"]
    WIN --> VERTS["MSPV vertices<br/>Pm4LocalToAdtPlacement"]
    VERTS --> SAMPLE["One ground sample per portal polygon<br/>centroid XY + minimum Z"]
    SAMPLE --> IDW["257x257 IDW surface"]
    IDW --> STITCH["Neighbour shared-edge stitch<br/>exact boundary + weighted interior"]
    STITCH --> WRITE["WriteGhostTile<br/>Museum textures/layers/objects kept"]
    FALLBACK1["Own MH2O liquid surface<br/>terrain within ~2.7 yd"] -.-> WRITE
    FALLBACK2["WL* liquid body"] -.-> WRITE
    FALLBACK3["Portal IDW"] -.-> WRITE
    NOGEO["15 tiles with no link geometry"] --> KEEP["Keep base terrain<br/>reported, not fabricated"]
```

### Ghost-tile findings and fixes

- **Portal Z vs WDL:** the portal minimum agrees with the WDL minimum within 5 yd on 13/44 tiles
  (30%). On the other 31 the portal minimum is far off. The portal minimum is a cheap sanity check,
  not a height source.
- **MPRR liquid height is grounded:** the `MPRR` liquid-leaf height at `+0x04` matches the ADT's
  `MH2O` surface on 53,359/54,065 comparisons (98.7%) within 0.25 yd, median miss 0.049 yd. It is
  used to fill `MH2O` on tiles with liquid leaves and no `MH2O` (26 tiles).
- **Ghost spike-terrain fix (2026-12-12):** the inner-MCVT zero leak in the ghost Coons field was
  fixed and regression-tested; `adt mcvt-dump` was added as a diagnostic.
- **15 geometry-less ghost tiles** stay on base terrain; they are reported, not fabricated.

Receipts:
[`ghost-portal-reconstruction-2026-12-08.md`](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-reconstruction-2026-12-08.md) ·
[`ghost-portal-wdl-2026-12-08.md`](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-wdl-2026-12-08.md) ·
[`ghost-lowres-terrain-source-2026-12-10.md`](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-lowres-terrain-source-2026-12-10.md) ·
[`ghost-portal-adt-2026-12-10.md`](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-portal-adt-2026-12-10.md) ·
[`ghost-mcvt-spike-fix-2026-12-12.md`](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-mcvt-spike-fix-2026-12-12.md)

---

## 4. The reconstruction attempts, in order

```mermaid
timeline
    title Reconstruction attempts on the development map
    2026-12-08 : Spec 306 PM4 to GLB and ghost portals
               : Spec 308 clean development map rebuild
    2026-12-09 : Spec 311 donor-map corpus regeneration
    2026-12-11 : Spec 314 WDL-to-heightmap refiner
    2026-12-12 : Spec 315 donor brush matcher
               : Spec 316 multi-era donor harvest
    2026-12-14 : Spec 317 development rebuild from minimaps
               : Reconstruction outputs rejected by operator
    2026-12-15 : Spec 317 A5/A5b Museum-anchored smooth residual
               : Spec 317 A6 merge with objects, PM4, WL*
    2026-12-16 : Spec 318 minimap-donor discovery
               : Spec 318 T061/T062 whole-tile donor transfer
               : Spec 318 deterministic donor-tile / paste route
    2026-12-17 : Spec 319 A6 paint-region matching
               : Spec 321 T013 alpha donor transfer
               : Spec 321 coverage policy (135 truly missing)
               : Spec 324 PM4 slack/window/MPRR-Z audit
    2026-12-18 : Missing-tile triage and donor qualification
```

### 4.1 Spec 306 — PM4 to GLB, ghost portals, Museum+PM4 merge (2026-12-08)

- Headless PM4→GLB export: real tile `14_50` → 3,166 collision triangles / 3 classes / valid
  153,972-byte GLB; ghost mode → 59 absent tiles as diagnostic quads.
- Ghost-tile reconstruction from PM4 links: 44 of 59 absent tiles have recoverable portal geometry
  (571 polygons).
- Merged Museum + PM4-restored map: 616 PM4-derived LK ADTs, 2,364 ADTs total.
- MPRR refiner relief removed (`MaxMprrRelief = 0`) — MPRR carries no ground Z.
- Ghost tiles from neighbours + minimap height predictor; MPRR liquid height grounded.

### 4.2 Spec 308 — clean development map rebuild (2026-12-08)

Museum base (1,496 WDT tiles), replace `MCVT`/`MCNR` from the real development ADTs on all 352
overlapping tiles, then ghost-tile + `MH2O` + trailing-zero trim, byte-level patch, everything else
preserved. Result: `clean_development` 2,303 tiles, 405 patched, 37 ghost, `adt validate`
2,303/2,303, terrain exact, reproducible. Provenance atlas + Arathi object shift (3 tiles, 2,618
MDDF / 15 MODF shifted).

### 4.3 Spec 311 — donor-map corpus regeneration (2026-12-09 → 2026-12-12)

Unified pipeline binding Specs 307–310: donor anchor/transfer, clean map, lineage, dataset index.
Five harvest lanes, 28-field precedence, G2/G3/G3s/G4/G4r gates, cohesive 470-tile folder, lineage
13,160 rows. T041 per-MCNK sub-chunk rebuild; T042 Cataclysm split→LK donor conversion (row-major
MCAL, MCCV/texture/objects transfer). Ghost-tile reconstruction became a low-res terrain source
patched through the same byte-level `MCVT`/`MCNR` path.

### 4.4 Spec 314 — WDL-to-heightmap refiner (2026-12-11)

Deterministic 16× height refiner over TensorStore Zarr v3. Normal-guided refiner: Alpha 0.85 yd MAE
vs fan 2.66 yd; Wrath 1.62 vs 2.33. Donor residual transfer: 3.36 yd MAE vs raw-copy 28.05 yd.
Terrain-only review-gated ADT applier (`adt validate` 1/1, deterministic).

### 4.5 Spec 315 — donor brush / prefab terrain matcher (2026-12-12)

Transform-aware (8× D4 + Z-scale) cell/section matching. Full 1,496-tile sweep: 24,053 unique
matches (1.36× the earlier 17,711; 7,918 non-identity), two-run SHA-256 identical. `brush-group`
(32 brushes / 949 members / 85 disambiguated on 8 tiles) and `brush-apply` review-gated transfer.
10 tiles with no base ADT at all → 2,196 matches written, every tile non-flat. Fractal fitter:
52 candidates / 0 accepted at 8 yd (best 31.168 yd), 13/39 at 40 yd.

### 4.6 Spec 316 — multi-era donor harvest (2026-12-12 → 2026-12-13)

Harvest all map-attached data from 0.5.3 / 2.0.0 / 3.0.1 (8303, 8334, 8391) / 3.3.5 / 4.0.1 into
one revisioned TensorStore Zarr v3 archive. Every ADT/chunk/cell/signal directly addressable and
copyable. Complete signal corpus including object/liquid/loss masks, DBC names, texture-PNG lane,
Gemma-embedding search. This archive is the paired supervision for every later converter attempt.

### 4.7 Spec 317 — development map rebuild from minimaps (2026-12-14 → 2026-12-15)

Rebuild the development map from its minimaps: pair every minimap to its real tile, estimate
257×257 height with a depth model (DepthAnything-v2 via the local ComfyUI server) plus per-tile
WDL-anchor calibration, write contiguous ≥4×4-chunk regions, apply the v50/v60 curation gates, bake
MCCV on every tile, preserve real base terrain.

| Stage | Result |
|---|---|
| Whole-corpus depth | 1,496 tiles, 1,489 ok / 7 failed, WDL MAE 33.24 yd mean / 355.58 max |
| Height | 1,489 ok, `anchor_max_error 0.0` |
| Curation | 1,444 accepted / 45 rejected |
| Rebuild (first) | 1,444 tiles (271 preserved + 1,173 rebuilt, 0 failures) |
| Orientation fix | 1,337 tiles (264 preserved + 1,073 rebuilt, 0 failures) |
| A5/A5b Museum-anchored smooth residual | MAE 0.55 yd (old 3.89), roughness ratio 1.15 (old 3.49), seams 2.26 yd (Museum 2.20), detail agreement 0.921 (old 0.663), anchor 0.0000 |
| A6 merge with objects, PM4, WL* | 1,337 tiles, 0 failed, `adt validate` 1,337/1,337, determinism 1,337/1,337 |

The A6 merge output is `output/exports/development-rebuild/v317-lk-museum-smooth-merged/` — the
1,337-tile rebuild that defines the 135 truly-missing slots.

### 4.8 Spec 318 — minimap-donor discovery and whole-tile transfer (2026-12-15 → 2026-12-16)

**The discovery:** the development map contains whole tiles copied from the donor maps (Azeroth,
Kalimdor, Northrend, and 0.5.3-era maps) with the minimap copied along. Matching the development
minimaps against the donor minimaps (32×32 RGB normalised correlation, full-resolution degenerate
filter) found **170 strong matches** (corr ≥ 0.8, up to 0.997), 85 of them blank tiles, clustering
into copied regions with a constant per-region offset:

| Donor | Offset | Dev tiles | Corr |
|---|---|---|---|
| Northrend (3.3.5) | (+7, +19) | 33_44, 34_44, 35_44, 35_45, 36_43, 36_44, 36_45 (all blank) | 0.92–0.97 |
| Azeroth@0.5.3 zarr | (+33, −50) | 61_1, 61_2, 62_0, 62_1, 62_2 | 0.82–0.90 |
| Azeroth (3.3.5) | (+33, −50) | 63_0, 63_1, 63_2 | 0.94–0.96 |
| Azeroth (3.3.5) | (+7, +1) | 49_27, 49_28, 49_29, 49_30 (all blank) | 0.84–0.88 |
| Azeroth@0.5.3 zarr | (−7, −29) | 22_28, 27_14 | 0.81–0.82 |

**T062 full-coverage minimap donor match:** minimaps extracted for all 106 maps in the 3.3.5 client
(57 maps with PNGs, 5,286 tiles); re-match with all 57 donor dirs + 0.5.3 zarr donors → **326 strong
matches** (corr ≥ 0.8, up to 0.999), 266 blank / 60 real-terrain, 14 copied regions.

**T061 whole-tile donor transfer:** donor source corrected to the 3.0.1 builds. The faithful transfer
is a byte-exact donor ADT copy (dev WDL at the blanks never matched the donor WDL — 80 NaN / 14 flat
/ 172 shaped — while 9/110 comparable tiles show WDL shape-MAE ≈ 0, double proof of whole-tile copy).
Full run: **192/266 transferred**, 74 named skips (30 donor-is-0.5.3-zarr; 44 donor maps absent from
3.0.1). `adt validate` 192/192; two-run SHA-256 determinism 192/192. Full-res 256×256 verification
cut 266 → 39 candidates ≥ 0.95 → re-transfer **28/39** (11 donor maps absent from 3.0.1).

**Deterministic donor-tile / paste route (ADR 318):** the operator rejected the learned
minimap→height converter and pointed at the deterministic donor-tile tooling. Reframing: WDL is
unreliable (a low-res index only); the terrain is made of swaths/"pastes" (MCVT+MCNR+MCLY patterns
copied everywhere); index them into a rosetta paste atlas. Built: 0.5.3 Azeroth paste atlas (685
tiles, 1,620 patterns, 55,604 instances, 1,003 blocks).

**Extended 2026-12-18 — all 4 donor revisions, all maps, MCVT + alpha.** `pastes/` now holds
38,397 patterns / 1,928,688 instances / 15,408 blocks (4,715 ≥4×4, 82 exact 4×4); `pastes-alpha/`
holds 96,993 patterns / 785,300 instances / 10,583 blocks (4,174 ≥4×4). Per-revision: 0.5.3 (9 maps,
1,872 tiles), 2.0.0 (29 maps, 3,384), 3.0.1.8303 (49 maps, 4,745), 3.0.1.8334 (49 maps, 4,745).
`_tiles_in_revision` was vectorized (0.15 s vs minutes on the 424 MB catalog). See
[`paste-atlas-extension-2026-12-18.md`](../../specs/318-wdl-refiner-v7/evidence/paste-atlas-extension-2026-12-18.md).

### 4.9 Spec 319 — paint-region matching (2026-12-16 → 2026-12-17)

The pre-alpha remix lane. A6 paint-region matching: dev paint is sparse (57/466 tiles, 6,926/119,296
chunks, 92 painted-chunk components) and **not** byte-identical to donor paint (exact chunk-signature
overlap = 1 generic blanket). Bounded run: 466 dev tiles, 153 regions, 18 matched, 113 rows, coarse
index 561,097 rows (3.0.1 Northrend + 0.5.3 all maps). Real large-region matches (contact sheet
visually confirmed):

- dev `1_0` → 0.5.3 Azeroth `1_0` off (0,0) 36/38 consensus
- dev `0_1`/`0_0` → 0.5.3 Azeroth `0_0`/`0_1` off (0,0) 188–198/201
- dev `2_0` → 0.5.3 Azeroth `2_0`/`31_49` + 3.0.1 Azeroth `31_49` off (0,0) 242–252/253

### 4.10 Spec 321 — native client signal path and alpha donor transfer (2026-12-17)

- `inspect adt native-paint-dump --client` now covers a whole map; the paint-region matcher reads
  the native 64×64 PAINT1 donor field when present (`donor_source = "native"`) and falls back to
  zarr `alpha_256` (`donor_source = "alpha_256"`).
- **T013 alpha donor transfer:** 0.5.3.3368 Azeroth `29_52` → development `62_2`. `AlphaToLkConverter`
  now reads the native 1024×1024 alpha pack and `[cx, cy]` layer/hole indexing. Staged ADT SHA-256
  `ae4b5633…9886`, `adt validate` 1/1, PAINT1 readback 0 layer/texture/mask diffs across 895 layers
  (mask hash equal), 256 MCNK on target, 663 MDDF + 10 MODF rebased, base files unchanged.
- **Coverage policy:** `62_2` is covered by the rebuild, so the staged tile is a diagnostic control
  only. `development-alpha-donor-transfer` now requires `--rebuild-root` and refuses covered targets.

### 4.11 Spec 324 — PM4 slack, window and MPRR-Z audit (2026-12-17)

Five read-only probes (`pm4 slack-field-audit`, `chunk-coverage`, `mprr-z`, `msur-window`,
`mprr-terrain-signal`) + 19 focused tests over the authentic corpus. The ruled-out register R1–R9
(see §2.1) closes the "hidden PM4 terrain signal" question. The positives: the `MSUR → MSVI / MSLK /
MSVT` window layout is contiguous, the `MSHD` multi-tile rectangle holds, and `MPRR` steep correlates
with the minimap luminance gradient (`r=0.1771`).

### 4.12 2026-12-18 — missing-tile triage and donor qualification

`inspect development-missing-triage` classified the 135 truly-missing tiles:

| Classification | Count |
|---|---:|
| `terrain` | 113 |
| `ocean-or-flat` | 21 |
| `no-minimap` | 1 (`49_60`) |

By minimap standard deviation: 64 blank (std < 4), 18 weak (4 ≤ std < 15), 52 terrain (std ≥ 15).
Only **7 tiles** have a non-flat WDL: `42_52` (579 yd), `44_52` (307), `45_52` (289), `43_52` (267),
`48_52` (223), `54_61` (74), `51_61` (34).

Donor qualification on those 7 tiles via `development-swath-reconstruct --signal minimap` (7/7
pasted):

| Target | Donor source | Donor tile | Match MAE | Z offset (yd) |
|---|---|---|---:|---:|
| `51_61` | 0.5.3.3368 | `32_34` | **4.84** | 1.12 |
| `45_52` | original_development | `38_52` | 16.76 | 24.08 |
| `43_52` | original_development | `28_23` | 19.49 | 63.13 |
| `44_52` | original_development | `49_43` | 26.16 | 137.25 |
| `48_52` | original_development | `18_33` | 34.78 | 26.20 |
| `42_52` | 0.5.3.3368 | `28_28` | 44.40 | 149.20 |
| `54_61` | original_development | `53_61` | 58.01 | 2.18 |

On `42_52`, the WDL-signal match was poor (3.0.1.8303 `38_26`, MAE 78.92, Z offset −163.86) versus
the minimap-signal match (0.5.3 `28_28`, MAE 44.40, Z offset 149.20).

**Resolved 2026-12-18 — the 0-texture false match.** The first pass matched `51_61` to 0.5.3
`32_34` with MAE 4.84, but the map was `DeadminesInstance`: a dungeon interior with a 183-byte
minimap and **no** `mcly_texture_ids`/`mcly_layer_mask` and a 0-row `mtex_texture_paths`. The
output ADT therefore had `textures=0`, `MTEX: count=1 bytes=0`. Two guards now reject texture-less
donors: `DevelopmentSwathReconstructSupport` skips archive donors that fail `HasTextureData`, and
`AlphaDonorTransferSupport.TransferTile` fails when `textureNames.Count == 0`. After the fix `42_52`
keeps the textured 0.5.3 Azeroth `28_28` donor (5 textures, 534 layers) and `51_61` re-matches
`original_development` `38_26` (terrain only). Target `42_52` was then staged from 0.5.3 `28_28`
with `--rebuild-root` — see
[`t014-staging-42_52-2026-12-18.md`](../../specs/321-epic-native-client-signal-path/evidence/t014-staging-42_52-2026-12-18.md).

Artifacts:
[`development-missing-triage-2026-12-18.json`](../../output/tmp/development-missing-triage-2026-12-18.json) ·
[`development-wdlband-qualify-minimap-2026-12-18/provenance.csv`](../../output/tmp/development-wdlband-qualify-minimap-2026-12-18/provenance.csv) ·
[`development-42_52-qualify-2026-12-18/provenance.csv`](../../output/tmp/development-42_52-qualify-2026-12-18/provenance.csv) ·
[`development-42_52-qualify-minimap-2026-12-18/provenance.csv`](../../output/tmp/development-42_52-qualify-minimap-2026-12-18/provenance.csv)

---

## 5. Rejected attempts (2026-12-14)

All reconstruction outputs produced before 2026-12-14 were **rejected by the operator**. No accepted
output exists from that batch. They are retained only as evidence of what was tried and why it
failed.

| Attempt | Output | Operator verdict |
|---|---|---|
| `brush-fill --same-tile` | `development-reconstruction-2026-12-13/` | "cheese grater" — scattered squares, no coherent terrain |
| `brush-apply --from-datastore` | `development-reconstruction-datastore-full-2026-12-13/` | 18,469 chunk writes on a flat base — scattered patches |
| LK-era whole-tile copy (all 1,496 replaced) | `development-whole-tile-full-2026-12-14/` | real dev tiles replaced with donors sunk to −500…−1200 yd; no 0.5.3 data; raw alpha MCAL; no Z-fit; no target MCCV |
| Preserve + 0.5.3 Azeroth + Z-fit + minimap MCCV | `development-corrected-full-2026-12-14/` | flat gray plane with white spikes; still not the target |
| Preserve + 3.0.1 whole-tile + Z-fit + minimap MCCV | `development-301-bounded-2026-12-14/` | flat tiles for flat targets; still a copy pipeline, not a converter |

The operator's target statement at that handoff:

> "build a prior ADT mesh and then patch it with donor data and then smooth that data out so it
> sorta links back to the original WDL data in some way that enables the mesh that we generate to
> resemble something the WDL data would have been appropriate for... Maybe we need to build a
> model, now, from all the grounded data we have harvested into the Zarr archives, and build a
> literal universal converter that understands minimap as input and ADT as output?"

And:

> "we want contiguous meshes, not your fruitcake-ass weird as fuck 9-chunk pastes that don't
> include adjacent chunks. use the 3.0.1 builds we have in the zarr archive."

The target is **not** a donor copy/paste pipeline. It is a learned or structured converter: minimap
(and WDL) in → complete ADT out, with the WDL as a geometric prior, donor detail as a residual, and
smoothing/anchor-restoration so the generated mesh is consistent with the WDL lattice. Contiguous
meshes, not chunk patches. 3.0.1 builds are the named donor era.

See
[`handoff-2026-12-14-reconstruction-failures.md`](../../memory-bank/handoff-2026-12-14-reconstruction-failures.md).

---

## 6. Parked and unproven hypotheses

- **Scaled-band / erasure-factor hypothesis** (2026-12-06): the operator's hypothesis that the
  development map was produced by scaling/erasing bands of donor terrain. The amplifier exists in
  the Archaeology workbench (constant-derived 192×/100× presets in
  `TerrainControlsPanelService.Sidebars.cs`, registered in `eng/ui/ui-controls.json`). The
  hypothesis is **NOT PROVEN**; operator owns live visual confirmation. Spec 304 T059–T060 remain
  open. See
  [`scaled-band-erasure-hypothesis-2026-12-06.md`](../research/scaled-band-erasure-hypothesis-2026-12-06.md).
- **Weak-signal tile archaeology** (2026-08-03): historical tile-scale/relocation hypotheses are
  parked. Exact minimap colors were era-specific; the archived note records the false positives and
  the limits of those measurements. No whole-corpus campaign is scheduled.
- **Learned minimap→height converter** (Specs 114/117/121/139/317): rejected by the operator after
  repeated failures on real data. The Spec 317 rebuild is the surviving minimap-driven route, and it
  is a rebuild, not a converter.

---

## 7. What the evidence says about the map's construction

The strongest structural finding is that the development map is a **composite of copied donor
regions**:

- Whole tiles were copied from Azeroth, Kalimdor, Northrend, and 0.5.3-era maps, with the minimap
  copied along. The copied regions carry a constant per-region tile offset (Spec 318).
- The paint is sparse and not byte-identical to donor paint; the large painted regions match 0.5.3
  Azeroth at offset (0,0) (Spec 319 A6).
- The PM4 collision files are the map's own collision data, not a terrain height source. They carry
  object placements, liquid heights, and cross-tile portal boundaries (Spec 324).
- The WDL is a coarse index that agrees with the terrain only at the anchor scale; it is a prior,
  not a height source (Spec 314/317).
- The minimap is the authored visual record and the strongest donor-matching signal (Spec 318).

```mermaid
flowchart TD
    DEV["development map<br/>(target)"] --> COPY["Copied donor regions<br/>constant per-region offset"]
    DEV --> PAINT["Sparse authored paint<br/>57/466 tiles"]
    DEV --> PM4["Own PM4 collision<br/>616 files"]
    DEV --> WDL["Own WDL<br/>17x17 + 16x16"]
    DEV --> MINI["Own minimaps<br/>2,132 PNGs"]

    COPY --> AZ["Azeroth 0.5.3 / 3.3.5"]
    COPY --> KAL["Kalimdor"]
    COPY --> NOR["Northrend 3.0.1 / 3.3.5"]
    PAINT --> AZ
    PM4 --> OBJ["Object placements<br/>+ liquid heights<br/>+ ghost portals"]
    WDL --> PRIOR["Low-res prior"]
    MINI --> MATCH["Donor matching signal"]
```

---

## 8. Current state and next bounded step

- **Rebuild:** 1,337 tiles in `output/exports/development-rebuild/v317-lk-museum-smooth-merged/`.
- **Museum coverage:** all 1,496 WDT-indexed slots exist in `WoWMuseum/335-dev`; **0 tiles are truly
  missing**. The 2026-12-17 "135 truly missing" set ignored the Museum and is void.
- **Triage (historical):** 113 terrain / 21 ocean-or-flat / 1 no-minimap; 7 WDL-shaped tiles.
- **`42_52` diagnostic control (not to integrate):** the Museum tile already exists (500,319 bytes;
  3 textures, 159 layers, 625 MDDF, 8 MODF). The 0.5.3.3368 Azeroth `28_28` staging (minimap MAE
  44.40, WDL MAE 78.92) is a weak match, not a qualified donor. `development-alpha-donor-transfer`
  now takes `--museum-root` and refuses `target-covered-by-museum`.
- **0-texture fix (kept):** archive donor index skips texture-less tiles; the alpha transfer
  refuses `textureNames.Count == 0`.
- **Next:** the donor-replacement lane is closed. Operator decision on the 159 Museum-only slots:
  keep the Museum tiles as the map's state, or rebuild them to match the rest of the 1,337. See
  [`coverage-museum-correction-2026-12-18.md`](../../specs/321-epic-native-client-signal-path/evidence/coverage-museum-correction-2026-12-18.md).

---

## 9. Evidence index

| Topic | Receipt |
|---|---|
| Source policy correction | [`source-policy-correction-2026-12-16.md`](../../specs/318-wdl-refiner-v7/evidence/source-policy-correction-2026-12-16.md) |
| Development target correction | [`development-target-correction-2026-12-17.md`](../../specs/321-epic-native-client-signal-path/evidence/development-target-correction-2026-12-17.md) |
| Rebuild coverage policy (135 missing) — superseded | [`rebuild-coverage-policy-2026-12-17.md`](../../specs/321-epic-native-client-signal-path/evidence/rebuild-coverage-policy-2026-12-17.md) |
| Museum coverage correction (0 truly missing) | [`coverage-museum-correction-2026-12-18.md`](../../specs/321-epic-native-client-signal-path/evidence/coverage-museum-correction-2026-12-18.md) |
| T013 alpha donor transfer | [`t013-alpha-transfer-2026-12-17.md`](../../specs/321-epic-native-client-signal-path/evidence/t013-alpha-transfer-2026-12-17.md) |
| PM4 MPRR-Z audit | [`mprr-z-2026-12-17.md`](../../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) |
| PM4 MPRR terrain signal | [`mprr-terrain-signal-2026-12-17.md`](../../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) |
| PM4 ruled-out register | [`ruled-out-register-2026-12-17.md`](../../specs/279-decode-pm4-format/evidence/ruled-out-register-2026-12-17.md) |
| Ghost portal reconstruction | [`ghost-portal-reconstruction-2026-12-08.md`](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-reconstruction-2026-12-08.md) |
| Ghost portal vs WDL | [`ghost-portal-wdl-2026-12-08.md`](../../specs/306-pm4-mprr-signal-completeness/evidence/ghost-portal-wdl-2026-12-08.md) |
| Ghost low-res terrain source | [`ghost-lowres-terrain-source-2026-12-10.md`](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-lowres-terrain-source-2026-12-10.md) |
| Ghost portal ADT | [`ghost-portal-adt-2026-12-10.md`](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-portal-adt-2026-12-10.md) |
| Ghost MCVT spike fix | [`ghost-mcvt-spike-fix-2026-12-12.md`](../../specs/311-epic-donor-map-corpus-regeneration/evidence/ghost-mcvt-spike-fix-2026-12-12.md) |
| Clean development map rebuild | [`clean-development-rebuild-2026-12-08.md`](../../specs/308-clean-development-map-rebuild/evidence/clean-development-rebuild-2026-12-08.md) |
| Spec 317 real pipeline | [`us2-real-pipeline-2026-12-14.md`](../../specs/317-development-map-rebuild/evidence/us2-real-pipeline-2026-12-14.md) |
| Spec 317 Museum-anchored smooth residual | [`museum-anchored-2026-12-15.md`](../../specs/317-development-map-rebuild/evidence/museum-anchored-2026-12-15.md) |
| Spec 317 A6 merge | [`minimap-pm4-wl-merge-2026-12-15.md`](../../specs/317-development-map-rebuild/evidence/minimap-pm4-wl-merge-2026-12-15.md) |
| Minimap-donor discovery | [`minimap-donor-discovery-2026-12-16.md`](../../specs/318-wdl-refiner-v7/evidence/minimap-donor-discovery-2026-12-16.md) |
| T061 whole-tile donor transfer | [`t061-donor-tile-transfer-2026-12-16.md`](../../specs/318-wdl-refiner-v7/evidence/t061-donor-tile-transfer-2026-12-16.md) |
| T062 full minimap extraction | [`t062-full-minimap-extraction-2026-12-16.md`](../../specs/318-wdl-refiner-v7/evidence/t062-full-minimap-extraction-2026-12-16.md) |
| Deterministic donor audit | [`deterministic-donor-audit-2026-12-16.md`](../../specs/318-wdl-refiner-v7/evidence/deterministic-donor-audit-2026-12-16.md) |
| Paint-region bounded run | [`paint-region-bounded-2026-12-17.md`](../../specs/319-northrend-prealpha-remix/evidence/paint-region-bounded-2026-12-17.md) |
| Native paint match | [`native-match.md`](../../specs/321-epic-native-client-signal-path/evidence/native-match.md) |
| Rejected reconstruction attempts | [`handoff-2026-12-14-reconstruction-failures.md`](../../memory-bank/handoff-2026-12-14-reconstruction-failures.md) |
| Minimap-donor handoff | [`handoff-2026-12-16-spec318-minimap.md`](../../memory-bank/handoff-2026-12-16-spec318-minimap.md) |
| Deterministic inversion handoff | [`handoff-2026-12-16-spec318-inversion.md`](../../memory-bank/handoff-2026-12-16-spec318-inversion.md) |
| ADR 317 development rebuild | [`adr-317-development-rebuild-2026-12-14.md`](../architecture/adr-317-development-rebuild-2026-12-14.md) |
| ADR 318 deterministic donor | [`adr-318-deterministic-donor-2026-12-16.md`](../architecture/adr-318-deterministic-donor-2026-12-16.md) |
| ADR 319 paint-region matching | [`adr-319-paint-region-matching-2026-12-17.md`](../architecture/adr-319-paint-region-matching-2026-12-17.md) |
| PM4 format reference | [`pm4-format-reference.md`](../research/pm4-format-reference.md) |
| Scaled-band erasure hypothesis | [`scaled-band-erasure-hypothesis-2026-12-06.md`](../research/scaled-band-erasure-hypothesis-2026-12-06.md) |
| Missing-tile triage (2026-12-18) | [`development-missing-triage-2026-12-18.json`](../../output/tmp/development-missing-triage-2026-12-18.json) |
| Donor qualification (2026-12-18) | [`development-wdlband-qualify-minimap-2026-12-18/provenance.csv`](../../output/tmp/development-wdlband-qualify-minimap-2026-12-18/provenance.csv) |
