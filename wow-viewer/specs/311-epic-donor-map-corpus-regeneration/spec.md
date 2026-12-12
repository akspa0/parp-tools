# Epic 311 — Donor-Map Restoration & Corpus Regeneration

**Created**: 2026-12-08 · **Status**: Active · **Binding**: operator instruction of 2026-12-08
("bind 307–310 together as a single epic that must be built using sub-agents in this chat")

This epic **binds four existing specs into one delivery line** because they share one pipeline, one
byte-level ADT writer and one donor store. It does not replace their `spec.md` / `plan.md` /
`tasks.md`: those remain the authority for each workstream's scope, acceptance criteria and task
IDs. This file owns **order, shared contracts, write containment and proof gates** only.

## Bound workstreams

| WS | Spec | Scope | State at binding |
|---|---|---|---|
| WS-1 | [307 Hybrid Donor-Map Restoration](../307-hybrid-donor-map-restoration/spec.md) | Multi-era donor matching, WDL/cell gate, PM4-object anchor, mesh-only transfer | Phase 0 + per-tile cell matching landed (612 exact 17×17); Phase 1–4 queued |
| WS-2 | [308 Clean Development Map Rebuild](../308-clean-development-map-rebuild/spec.md) | Museum base + real dev-ADT terrain, ghost tiles, MH2O, provenance atlas | Phases 0–5 complete (source/evidence); operator visual proof owed |
| WS-3 | [309 Map Lineage & Editor-Construction Forensics](../309-map-lineage-forensics/spec.md) | Water-band signature, MCNK flag layout, flag/leaf-type correlation, lineage graph | Phase 1–2 complete (flag layout pinned; loose dungeon band scan); Phases 3–4 queued |
| WS-4 | [310 Corpus-Wide Tile Regeneration](../310-corpus-tile-regeneration/spec.md) | Dataset index (data on hand), corpus-wide visual match, selective terrain regeneration | Spec/plan/tasks authored; Phase 0 queued |

## Why one epic

- All four consume the **same artifacts already on hand**: donor `v60` zarr stores (`height_257`,
  `normal_xyz`, `mcly_*`, `alpha_256`, placement tables), the development/Museum loose ADT corpora,
  and 616 PM4 files. No client MPQ is read or indexed.
- All four write through the **same byte-level author** (`MuseumPm4MapMerger` and the clean builder),
  so terrain writes must not diverge into a second writer.
- WS-1's transfer target is WS-2's clean map; WS-4 generalises WS-1's matching to the whole corpus;
  WS-3 supplies the lineage evidence that justifies which donor may overwrite which tile.

## Shared invariants (binding on every workstream)

1. **One writer.** Terrain/liquid/texture edits go through the byte-level patch path that preserves
   unmodified bytes and top-level chunk order (`MH2O`/`MFBO` must not be dropped). No
   `LkAdtReader`→`LkAdtWriter` round-trip for patching.
2. **No unproven anchors.** A donor is written only after its own gate passes (WDL cell agreement or
   anchor + WDL check). A visually plausible match is a candidate, never proof.
3. **Prior ≠ terrain.** WL\*-derived flat terrain is `prior-only` and is never counted in real-terrain
   or match-rate statistics.
4. **Lineage per run.** Every tile written records source build/tile, transform, changed fields and
   before/after hashes.
5. **Write containment.** Outputs go only under `wow-viewer/output/…` or an operator-supplied path.
6. **Proof split.** Builds/unit tests never prove runtime or visuals (AGENTS §9.2). Operator owns
   viewer smoke, screenshots, FPS and any billed/long run.

## Delivery order (dependency graph)

```
WS-2 P5 (WL* prior)  ──┐
                       ├─→ WS-1 P1 (anchor) → WS-1 P2/P3 (transfer, eras) → WS-1 P4 (full run)
WS-3 P1 (flag layout) ─┤
WS-3 P2 (dungeon band)─┘
WS-4 P0 (corpus index) ──→ WS-4 P1..P3 (match + selective transfer) → WS-4 P4 (viewer) → WS-4 P5
```

Hard edges:

- WS-1 P2 needs WS-2 P5 only for prior-only tiles (it may run on real-terrain tiles first).
- WS-1 P2 must not start until **G3** (anchor accepted) exists.
- WS-4 P2 reuses the WS-1 transfer writer and the WS-1/WS-4 ledgers; it must not fork the writer.
- WS-3 P3 (correlation) may run in parallel with WS-1 but may not gate it.

## Proof gates

| Gate | Workstream | Pass condition | Evidence location |
|---|---|---|---|
| G1 | WS-2 P5 | Every `WL*` tile recorded; prior-only tiles flagged; `adt validate` 100%; two runs byte-identical | `specs/308-…/evidence/` |
| G2 | WS-3 P1/P2 | Flag offset/value pinned with a unit test on a known tile; band scan on loose dungeon maps on hand with shuffled/wrong-map controls | `specs/309-…/evidence/` |
| G3 | WS-1 P1 | Object-derived offset reported with residual (scale check) **and** development-vs-donor WDL agreement inside the operator tolerance (50 yd default; 100 yd also measured). Self-donor arm accepted at 50 yd (1,073/1,260); museum-donor arm rejected on data grounds | `specs/307-…/evidence/` |
| G4 | WS-4 P0 | Index enumerates builds→maps→tiles→terrain data for the operator dataset folder (no MPQ); a tile present in two datasets returns both | `specs/310-…/evidence/` |
| G5 | WS-1 P2 / WS-4 P2 | `adt validate` 100%; non-selected fields byte-identical; lineage manifest complete | per spec `evidence/` |

A gate that fails is reported as a measured negative, not silently patched by loosening tolerance.

## Sub-agent slice plan

Per root `AGENTS.md` §2, every long-horizon slice runs in a **fresh sub-agent** with a named
deliverable, disjoint write scope and file-based verification. Default model:
`openrouter/deepseek/deepseek-v4.1-flash-1017` at high reasoning effort (fallback recorded in the
slice handoff if unavailable). The primary agent keeps architecture, spec interpretation, conflict
resolution, integration and operator handoff.

| Slice | Workstream / tasks | Write scope (exclusive) | Deliverable |
|---|---|---|---|
| S1 | WS-2 Phase 5 (T050–T052) | `src/core/WowViewer.Core.IO/PM4Terrain/`, `tools/inspect/`, clean-map tests, `specs/308-…/evidence/` | WL\* prior in builder + CLI + probe + tests + G1 receipt |
| S2 | WS-3 Phase 1–2 (T010–T021) | `data-harvester/scripts/`, `specs/309-…/evidence/`, one core test for the flag layout | Pinned flag layout + loose dungeon band rescan (no MPQ) + G2 receipt |
| S3 | WS-1 Phase 1 (T010–T013) | `data-harvester/scripts/` (new probe files only), `specs/307-…/evidence/` | Object-anchor probes, SotA offset, scale residual, WDL check + G3 receipt |
| S4 | WS-4 Phase 0 (T001–T002) | `data-harvester/scripts/corpus_index_probe.py`, `specs/310-…/evidence/` | Dataset index manifest (data on hand) + two-dataset query test + G4 receipt |
| S5 | WS-1 Phase 2 (T020–T023) | core `PM4Terrain/` donor sampling + CLI, `specs/307-…/evidence/` | Sampler + unit test + mesh-only `patched_development` + G5 receipt |

Slices S1–S4 are disjoint and may run in any order; S5 is blocked on S1 (shared writer files) and
G3 (S3). No slice may edit `WorldScene`, `ViewerApp`, `AlphaWdtWriter`, or another spec's `tasks.md`.

## Epic backlog (route to the owning spec)

| ID | Item | Owner |
|---|---|---|
| E-01 | WS-2 Phase 5 WL\* terrain prior | 308 |
| E-02 | WS-3 Phase 1–4 flag layout, loose dungeon band, lineage | 309 |
| E-03 | WS-1 Phase 1–4 anchor, transfer, eras, full run | 307 |
| E-04 | WS-4 Phase 0–3 dataset index, matching, selective terrain regeneration | 310 |
| E-05 | Review-gated three-way merge (propose/apply) over base + PM4 + donor cells | 311 amendment |

## Amendment 2026-12-09 — Review-gated three-way merge

Operator decision 2026-12-09: neither donor nor base auto-wins terrain. The merge tool MUST run in
two phases. `--propose` writes a per-tile review file and zero ADTs; `--apply` reads operator
decisions and writes only accepted proposals. This adopts Spec 281 US2's review-before-write pattern
for the Epic 311 delivery line and supersedes any auto-winner assumption in Specs 307/308/310.

### Data scope (binding)

Only these roots may be read for this amendment:

- `original_development` tiles (base corpus, 1,913 files under `World/Maps/development`);
- the 616 PM4 files under `test_data/development/World/Maps/development`;
- approved clients: 3.3.5 retail `12340`; 3.0.1 pre-release `8303`, `8334`, `8391`; Cata beta `11927`
  (the latter three for dungeon maps).

No zarr stores, no WoWMuseum folder, no ledgers derived from them. Any cell/WDL ledger consumed by
the tool MUST be regenerated from the approved clients' WDLs, not from the Museum WDL.

### Contract

1. Base = `original_development` ADTs; every non-terrain byte preserved exactly (MDDF/MODF/MTEX/
   MCLY/MCAL/MH2O/MFBO/MCCV/MCLV/MCSH/MCSE/MCRF).
2. Terrain proposals = donor cell matches from approved clients, MCVT/MCNR only.
3. PM4 proposals = ghost-tile geometry, missing-MH2O fill, object-anchor candidates; never raw
   height (MPRR carries no ground Z — measured, Specs 306/308).
4. One byte-level writer: extend `MuseumPm4MapMerger`; no Python ADT writer fork.
5. Gates: `adt validate` 100%; non-selected bytes byte-identical; two runs SHA-256 identical;
   lineage manifest per tile; `--propose` writes zero ADTs.
6. Implementation via delegated slices; primary agent keeps architecture, conflict resolution and
   operator handoff.

## Amendment 2026-12-10 — Full data port into the proof map

Operator finding 2026-12-10: the MPRR-generated terrain now looks good, but the proof map is still
incomplete — "maps that have data in the original corpus that are not being brought over — data
like texturing is still missing... we are not bringing any ghost tiles rebuilt either, and we're
missing objects too." This amendment binds the remaining work as **Slice I** and supersedes the
"terrain only for now" scope in Spec 310 for the proof-map deliverable only.

### Scope

1. **Texturing from the original corpus.** Every tile whose `original_development` ADT carries
   MTEX/MCLY/MCAL/MCSH must carry that data in the proof map. The current Museum overlay covers only
   190 of the 222 generated tiles; the original corpus is the authority where it has data. Texture
   BLPs must be resolvable by the viewer (loose overlay root or client archive) — report which.
2. **Ghost tiles rebuilt.** The 44 PM4-link ghost tiles with portal geometry (15 have none) must be
   present as rebuilt ADTs in the proof map, sourced from PM4 links and/or the operator-approved
   Museum rebuild — not silently omitted.
3. **Object placements.** MDDF/MODF from the original corpus and the operator-approved Museum tiles
   must be carried into the proof map. Generated PM4-only tiles are terrain-only today; that is a
   known gap, not an accepted end state.
4. **Liquids (MH2O + WL\*).** Bring MH2O from the original corpus and approved Museum tiles where
   present; bring `WL*` liquid bodies for tiles that have them (70 `WL*` files cover 118 tiles, 4
   ghost tiles). Generated PM4-only tiles with MPRR liquid leaves but no MH2O get the grounded MPRR
   liquid height (98.7% within 0.25 yd of MH2O — measured). Report per-tile liquid source; never
   fabricate a liquid surface.
5. **Complete map folder.** The deliverable is a viewer-openable folder: `development.wdt` +
   `development.wdl` + all ADTs + textures + objects + liquids. The WDL copy defect (Slice F wrote
   WDT only) must not recur — the exporter must emit WDL automatically.

### Gates

- `adt validate` 100% on the final folder; WDT and WDL both present and declared tile counts agree.
- Per-field provenance: for every tile, which source supplied terrain, texturing, ghost geometry and
  objects; no field silently dropped.
- Two runs SHA-256 identical; byte-level patching only; no `LkAdtReader`→`LkAdtWriter` round-trip on
  existing tiles.
- Operator owns the live viewer confirmation of texturing, ghost tiles and objects.

### Slice I (new, after H)

| Item | Owner | Write scope |
|---|---|---|
| I-1 original-corpus texture/alpha port | 310 | `PM4Terrain/` exporter + CLI + tests |
| I-2 ghost-tile rebuild port | 308 | `PM4Terrain/` + `specs/308-…/evidence/` |
| I-3 object placement port | 307 | `PM4Terrain/` + `specs/307-…/evidence/` |
| I-4 complete-folder verification + WDL auto-copy | 311 | `PM4Terrain/` + `specs/311-…/evidence/` |

No slice may edit `WorldScene`/`ViewerApp` or another spec's `tasks.md`. Museum is an approved input
for this amendment only (MCCV copy, texture overlay, ghost rebuild, object source); no Museum ADT
terrain is used as a height source.

## Validation commands

```powershell
dotnet build I:/parp/parp-tools/wow-viewer/WowViewer.slnx -c Debug
dotnet test I:/parp/parp-tools/wow-viewer/tests/WowViewer.Core.Tests/WowViewer.Core.Tests.csproj -c Debug
inspect adt validate --input <output-folder>
```

Python probes run from `wow-viewer/data-harvester` inside its `uv` environment.

## Non-goals

- No terrain replacement on tiles whose gate failed.
- No claim of historical/lineage certainty without a control comparison.
- No viewer feature work beyond the WS-4 data-source switch.
- No release tag, GPU job or billed harvest.
## 2026-12-11 operator correction to T014

Every root terrain ADT on every map in the donor client belongs in the donor pool.
Neither the 89 WDL names nor the winning maps in a transfer atlas define coverage.
Keep zero-tile maps visible and account for every unreadable tile before accepting a ledger.
The 2026-12-11 zero-derived correction requires actual MCVT-derived outer grids for every donor. A native WDL supplies comparison evidence only.

## 2026-12-11 operator correction · original WDL before donor operations

Use original_development/development.wdl from World/Maps/development as the sole
low-resolution target authority. Materialize the WDL tiles before donor matching.
Keep the linked ghost cohort outside the main target for separate inspection.
Resolve source coordinates from the winning donor window, independently of the
target. Keep review before application.

## 2026-12-11 binding clarification · cell matching

The unit of comparison is a WDL cell, independent of tile boundaries. Search the
original target against native donor WDL cells globally. Resolve the matched donor
cell to its ADT and MCNK, then copy the transformed mesh to the detected destination
cell in a separate preview. Tile identity is only a storage address. Original loose
ADT evidence supersedes the historical /8 scale assumption for this WDL.
