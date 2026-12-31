# PM4 Mastering Fix, Texture-Invariant Matching & Calm Inspector Plan

**Status:** Written plan & Spec Kit ready for implementation in a fresh chat (2026-12-31, no code changes yet).
**Spec Kit:** [spec.md](../../specs/330-deterministic-restoration-and-pm4-inspector/spec.md) · [plan.md](../../specs/330-deterministic-restoration-and-pm4-inspector/plan.md) · [tasks.md](../../specs/330-deterministic-restoration-and-pm4-inspector/tasks.md)
**Architecture Overview:** [`development-restoration-architecture.md`](development-restoration-architecture.md)
**Titi Upstream Authority:** [`titi-upstream-delta-2026-12-31b.md`](../../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-31b.md)

This plan breaks the next work into **four small, calm, independently verifiable phases**.
Each phase has one clear outcome and zero surprise scope creep.

---

## 1. Roadmap Overview

```mermaid
flowchart LR
    P1["Phase 1 (~30-45 min)\nFix 213s PM4 Hang\n+ Titi 2026-12-31b Rules"]
    P2["Phase 2\nTexture-Invariant\nDonor Matching\n(Winter BG Fix)"]
    P3["Phase 3\nCalm Titi-Inspired\nPM4 Inspector UI\n+ Hover Tooltips"]
    P4["Phase 4\nSmooth Terrain\nwith Sharp Ridgelines\n(No Chunk Noise)"]

    P1 --> P2
    P1 --> P3
    P2 --> P4
    P3 --> P4
```

*Phases 2 and 3 are independent after Phase 1 and can be done in whichever order feels lightest.*

---

## 2. Why Full-PM4 Mastering Hung at 213 Seconds (Exact Diagnosis)

Measured directly on `AhnQiraj_29_48.pm4` from the aborted `Release` run:

| Chunk | Size on Disk | Count | Expected Order |
|---|---:|---:|---|
| `MSUR` | 143,936 B | 4,498 surfaces | Normal |
| `MSVT` | 37,284 B | 3,107 verts | Normal |
| `MPRR` | 551,040 B | — | Normal |
| **`MSLK`** | **57,190,140 B** | **2,859,507 links (~635/surface!)** | ~5,000–25,000 |
| **`MSPI`** | **45,672,528 B** | **11,418,132 portal indices** | ~20,000–80,000 |
| **`MSCN`** | **17,215,104 B** | **1,434,592 vectors** | ~5,000–15,000 |
| **Total file** | **120,959,960 B (121 MB)** | — | **~1–2 MB** |

Titi's C++ `MakePathing` masters **all 106 maps of the client in under 3 minutes** (Azeroth: 687
tiles in 11.2 s / 6.7 s with PD4s; Northrend: 1,131 tiles in 27.5 s).

### Five Concrete Bugs in `Pm4NavmeshMasterBuilder.cs` (`BuildAdjacencyAndPools`)

Located in [`Pm4NavmeshMasterBuilder.cs`](../../src/core/WowViewer.Core.PM4/Mastering/Pm4NavmeshMasterBuilder.cs#L1306-L1541):

1. **`HasClearSight` is a stub returning `true` unconditionally** (line 1540:
   `=> Vector3.DistanceSquared(from, to) >= 0f`). No ray occlusion test exists against WMO/M2
   blockers.
2. **Missing `CPathPortalCover` occlusion tracking.** Once a polygon has a valid shared edge or
   portal on an edge, Titi skips any later portal whose midpoint falls inside the already-covered
   opening (distance `< 0.05 yd`, cross tolerance `0.01 yd²`). Our code emits every redundant pair.
3. **Unclipped infinite-line `BuildPortalQuad`.** `t0`/`t1` project any collinear edge along the
   infinite line `a0..a1` and clamp to `[0, 1]`, inventing portals between polygons far apart or on
   different floors. Titi instead builds the neighbor wall `[b, b+room, a+room, a]` and clips it
   against `from.planes[prev]`, `from.planes[next]`, `from.plane`, and `from.ceiling`.
4. **`byte count` overflow bug.** `count < 250` is checked only on the outer `ea` loop (lines 1358
   and 1412), **not** inside the inner `candidates` loop (`for (int ci = 0; ...)`). On tiled raid
   floors with hundreds of collinear edges, `count++` wraps `byte` (`255 -> 0`), bypassing the cap
   and emitting thousands of links per polygon.
5. **Missing 3D `FLOOR_SEARCH_MARGIN = 1.0f` box filter + `DropOneWayLinks()`.** Without 3D Z gating
   and the final symmetry pass, vertical neighbors and one-way links linger permanently.

```mermaid
flowchart TD
    subgraph BROKEN["Current Broken Loop (121 MB / 213 s)"]
        B1["2D padded query\n(all floors stacked in Z)"] --> B2["Infinite-line BuildPortalQuad\nclamped to [0, 1]"]
        B2 --> B3["HasClearSight() stub\n(always returns true)"]
        B3 --> B4["No CPathPortalCover\n(emits duplicate portals)"]
        B4 --> B5["byte count wraps 255 -> 0\n(2.86M links emitted!)"]
    end

    subgraph TITI["Titi PathFloorLinks.cpp Pipeline (~1-2 MB / <1 s)"]
        T1["3D box query\n(FLOOR_SEARCH_MARGIN = 1.0f)"] --> T2["3 Passes: Shared -> Collinear -> Gap\n(wall quad clipped to room planes)"]
        T2 --> T3["CPathPortalCover\n(skip already-covered openings)"]
        T3 --> T4["Real CPathSight ray occlusion\n(eye +0.33 yd, WMO 0.01, M2 1e-6)"]
        T4 --> T5["Safe int cap + DropOneWayLinks()\n(symmetric links only)"]
    end
```

---

## 3. Phase-by-Phase Execution Plan

### Phase 1 — Fix the 213 s Mastering Hang, Modularize `MakePathing` Rules & Add `1.0` (50°) WMO Mode (~30–45 min)

**Goal:** Drop `AhnQiraj_29_48.pm4` from 121 MB / 213 s down to ~1–2 MB / < 1 s, extract modular
Titi-aligned classes out of `Pm4NavmeshMasterBuilder.cs` (currently 1,984 lines, right at the
2,000-line ceiling), sync Titi's 2026-12-31 PM mechanics, and expose `--pm4-version 1.0|3.3.5` for
vanilla/0.5.3 WMO Stage-1 floors.

> **Historical note on `.pd4` and `1.0` (50°):** Known `.pd4` files are from WoW 6.0 (2014). Whether
> Blizzard already called their 2004–2010 Stage-1 WMO floor cache `.pd4` is **unproven** (per
> Titi's `MakePathing.md`). Our `Pm4Pd4LibraryBuilder` uses `.pd4` strictly as a modern on-disk
> cache container for Stage-1 WMO floors. What *is* proven from the vanilla–2010 `development` PM4s
> is that Blizzard reused cached Stage-1 WMO floors across six historical builds: release 1.0 used
> **50° (`cos 50° = 0.642788f`)** with x87 `'53'` rounding, and a 1.x patch raised the WMO cutoff
> to **53° (`cos 53° = 0.601815f`)**. Terrain (`MPRR`) and M2s always stay at **53°**.

| File | Bounded Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Mastering/Pm4FloorTree.cs` *(new)* | Extract 3D AABB k-d tree (`FLOOR_SEARCH_MARGIN = 1.0f`, `FIND_MAX = 4096`) matching Titi's `PathFloorTree.cpp`. |
| `src/core/WowViewer.Core.PM4/Mastering/Pm4TileSight.cs` *(new)* | Extract 16-yd 2D blocker grid (`SIGHT_SQUARE_SIZE = 16.0f`) and real model-local ray-triangle occlusion (`LINK_EYE_HEIGHT = 0.33f`, `WMO_RAY_TOLERANCE = 0.01f`, `M2_RAY_TOLERANCE = 1e-6f`) matching Titi's `PathSight.cpp`. |
| `src/core/WowViewer.Core.PM4/Mastering/Pm4FloorLinker.cs` *(new)* | Extract `CPathPortalCover`, 3-pass linker (`Shared` → `Collinear` → `Gap`), wall-quad room clipping (`GetCollinearPortal` & `GetGapPortal` with `m_front` planes), safe `int` link cap inside the inner loop, and `DropOneWayLinks()` matching Titi's `PathFloorLinks.cpp`. |
| `src/core/WowViewer.Core.PM4/Mastering/Pm4VertexPool.cs` *(new)* | Extract O(1) 27-cell 3D spatial hash vertex pool (`VERTEX_MERGE_DISTANCE = 0.01f`) matching Titi's `PathVertexPool.cpp`. |
| `src/core/WowViewer.Core.PM4/Mastering/Pm4NavmeshMasterBuilder.cs` | Delegate linking, sight, floor tree, and vertex pooling to the 4 extracted classes (bringing file well under 2,000 lines); wire `1.0` (50° `0.642788f`) vs `3.3.5` (53° `0.601815f`) cutoff strictly for WMO Stage-1 floors; use whole-map `floor(coord * 0.96f)` float32 cell lookup for `MPRL` ground contacts (`OO_COORD_TO_SUBCHUNK`). |
| `src/core/WowViewer.Core.PM4/Mastering/Pm4MprrQuadtreeBuilder.cs` | Implement Titi's `PATHCHUNKLIQUIDS` 9×9 vertex-wetness rule (last row/col maps to last cell; ADT cell wet if any of its 4 vertices is wet; format-2 ocean layers write no heights) and double-precision normal length (`1 / length`) on WMO cover rays. |
| `src/core/WowViewer.Core.IO/PM4Terrain/Pm4AssetGeometryReaders.cs` | Skip WMO groups flagged `MOGP 0x80` (unreachable groups ignored by client movement). |
| `tools/minimap-lab/WowViewer.Tool.MinimapLab/Pm4MasterCommand.cs` *(and `Converter`/`Inspect` wrappers as thin passthroughs)* | Expose `--pm4-version 1.0\|3.3.5` (default `3.3.5`; selects `0.642788f` vs `0.601815f` for WMO Stage-1 floors only). |
| `tests/WowViewer.Core.PM4.Tests/` | Add focused unit tests: (a) dense tiled multi-story raid floor stays bounded (no `byte` wraparound) with symmetric links; (b) `CPathPortalCover` rejects covered openings; (c) `Pm4TileSight` blocks occluded portals; (d) `PATHCHUNKLIQUIDS` 9×9 vertex wetness expands 1 cell up/left and leaves format-2 ocean heights intact; (e) `1.0` (50°) drops 50°–53° WMO faces while keeping terrain and M2s at 53°. |

**Verification:**
- `dotnet test tests/WowViewer.Core.PM4.Tests -c Debug` (all pass).
- Bounded single-map `AhnQiraj` mastering run: confirm `AhnQiraj` completes in seconds (not minutes)
  and `AhnQiraj_29_48.pm4` is a few MB (not 121 MB).

---

### Phase 2 — Texture-Invariant Donor Matching (Winter Arathi Basin Fix)

**Goal:** Match seasonal and retextured map clones (same geometry, swapped tileset colors) cleanly
without pasting mismatched textures.

| File | Bounded Change |
|---|---|
| `src/core/WowViewer.Core.PM4/Matching/Pm4MprrDonorMatcher.cs` | Ensure `MPRR` steep/cover/liquid fingerprint scoring works cleanly alongside minimap shape descriptors and supports multi-tile macro-region offset consensus. |
| `tools/minimap-lab/.../DevelopmentDeterministicRestoreCommand.cs` | Replace single RGB-Pearson gate (`>= 0.55`) with decoupled **Geometry Gate** (Sobel gradient magnitude/orientation + high-pass luminance NCC + `MPRR` match) and **Albedo Gate** (copy donor `MCLY`/`MCAL`/`MTEX` only when RGB also matches; otherwise keep donor height + objects and bake target's own minimap into MCCV). |
| `tests/MinimapLab.Tests/` | Add synthetic retextured-clone test (identical hillshade/height, swapped grass-to-snow albedo): verifies Tier 2 geometry + object match succeeds and target snow MCCV is preserved. |

**Verification:**
- `dotnet test tests/MinimapLab.Tests -c Debug` (all pass).
- Bounded check against a known retextured clone region in `original_development` (e.g. Winter BG).

---

### Phase 3 — Calm Titi-Inspired PM4 Inspector UI + 3D Hover Tooltips

**Goal:** Replace the scattered, noisy PM4 sidebar experience with one calm, scannable **Pathing
Inspector** modeled directly on Titi's `WowEditPathing.cpp` and `PathingDlg.cpp` — plus 3D
mouse-over tooltips so you can inspect any surface, portal, cell, or contact simply by hovering.

**Design (modeled on Titi's `PathingDlg.cpp`):**
- **6 grouped layer checkboxes** with inline color swatches and a group tri-state toggle:
  1. `M2` (solid floor polygons, border edges)
  2. `WMO` (grouped by flags: `0x01`, `Exterior`, `Under Liquid`, combined)
  3. `Links` (by kind: `Shared Edge`, `Collinear`, `Step`, `Gap`, `Gap+Step`, `Building`)
  4. `Graph` (polygon `MSCN` graph points & link segments)
  5. `Terrain (MPRR)` (by cell type: `Walkable`, `Steep`, `Liquid`, `Liquid+M2`, `Liquid+WMO`, `Covered`)
  6. `Contacts (MPRL)` (`Inside`, `Edge`, `Contact Lines`)
- Per-group `Fill` / `Outlines` toggles.
- Global `Draw Through` (disable depth test) and `Frustum Cull` toggles.
- `Building State` selector (`0: Intact`, `1..3: Alternatives`, `All overlapping`).
- Compact tile/view counter header (floors, portals, contacts, terrain cells, draw calls).
- **3D Mouse-Over Hover Tooltip:** Raycast under the cursor against visible PM4 elements and show
  a crisp tooltip with decoded Titi semantics:
  - `MSUR`: surface index, flags, `SurfaceClass`, `PlacementZ`, normal, `MSLK` window.
  - `MSLK`: link kind, target tile/surface, portal vertex count, building bit.
  - `MPRR`: cell type name, decoded liquid height (yd, `× 0.25`).
  - `MPRL`: contact Z, edge index, linked surface.
  - Matched WMO/M2 path when provenance data is present.
- **Standalone-WDT clear feedback:** When opening a loose `.wdt` without a configured game client
  root, surface a clear prompt/status message instead of silently rendering an empty void.

**Architecture constraints (`AGENTS.md` §10):**
- Zero new members in `WorldScene` or `ViewerApp`.
- Implement as cohesive new services using `SharedUiWidgets`; keep every file well under ~2,000 lines.
- Register new UI controls in `viewer-ui-surface-inventory.md` / `UI-REFERENCE.md`.

---

### Phase 4 — Clean Smooth Terrain with Sharp Ridgelines (No Chunk Noise)

**Goal:** Ensure every tile without an authentic ADT or Tier 2 donor gets clean, honest, smooth
terrain with sharp ridgelines — zero chunk-donor patchwork and zero ML roughness noise.

- Combine WDL 17×17 + `WL*` liquid beds/banks + `MPRL` ground contacts as hard deterministic anchors.
- Add gentle, deterministic ridgeline preservation only where `MPRR` steepness boundaries and
  minimap Sobel ridge creases agree.
- Keep `MDDF`/`MODF` placements strictly grounded to the final terrain or `MSUR+0x1C` Z lock.
- Pause ML consideration until the operator visually inspects and approves this clean deterministic
  baseline in `WoWViewer`.
