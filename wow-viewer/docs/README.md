# wow-viewer documentation

Canonical documentation router for `wow-viewer`. Start here for user guides, CLI tools, format research, and spec/continuity order.

## Fresh-Chat Reading Order (Development & Specs)

1. [`../specs/STATUS.md`](../specs/STATUS.md) — active epics, active specs, release line (`v0.7.3`), and operator-owned proof gates.
2. [`../memory-bank/activeContext.md`](../memory-bank/activeContext.md) — current handoff, constraints, and recent changes (`progress.md` holds session history).
3. Selected spec's `spec.md`, `plan.md`, and `tasks.md` under `../specs/<spec-id>/`.

## Viewer, Core & CLI Tooling

- [Viewer user guide](WoWViewer/USERGUIDE.md) — app controls, docks, shortcuts, and workflows.
- [UI reference](WoWViewer/UI-REFERENCE.md) — build-enforced generated list of all 198 documented controls.
- [Development map restoration guide](WoWViewer/development-map-restoration.md) — current deterministic `MinimapLab` PM4/PD4 restoration workflow and safe run layout.
- [Deterministic restoration architecture](architecture/development-restoration-architecture.md) — Mermaid diagrams, 5-tier deterministic tree, texture-invariant matching, and paused/retired lanes (2026-12-31).
- [PM4 mastering fix & inspector plan](architecture/pm4-mastering-and-inspector-plan.md) — 4-phase roadmap covering the 213 s mastering hang diagnosis, Winter BG matching fix, and Titi-inspired hover-tooltip UI (2026-12-31).
- [Viewer guide index](WoWViewer/README.md) — viewer documentation entry points (`src/viewer/WoWViewer/README.md` covers app structure).
- [Core libraries](../src/core/README.md) — ownership boundaries for all 8 shared libraries in `src/core/`.
- [CLI tooling](../tools/README.md) — canonical single-document entry point for all 10 CLI projects.
- [Expanded CLI reference](CLI-TOOLS.md) — detailed command examples across `Inspect`, `Converter`, `Harvest`, and companion tools.

## Format Specifications & `wowdev.wiki` Drafts

- [`wowdev.wiki` draft index](wowdev-wiki/README.md) — generalized specs, `wowdev.wiki` citations, assumption deltas, and rendering pipelines (`Verified`, `Working interpretation`, `Open`).
- [WL\* Liquid Formats (`WLW`/`WLM`/`WLL`/`WLQ`) & Proper Rendering Guide](wowdev-wiki/wl-draft.md) — [WLW](https://wowdev.wiki/WLW)/[WLM](https://wowdev.wiki/WLM)/[WLQ](https://wowdev.wiki/WLQ) deltas, headers, reverse 4×4 grid, coordinate alignment, 257×257 rasterization, `MCLQ`/`MH2O` conversion, and OpenGL rendering pipeline.
- [LIT Lighting Format & Rendering Guide](wowdev-wiki/lit-draft.md) — [LIT](https://wowdev.wiki/LIT) deltas, `v2`/`v83`/`v84`/`v85` layouts, `1/36` XZY & `FogEnd`, 2880-clock interpolation, spatial blending, sun/sky/scene shaders, and Light DBC fallback.
- [DAT (`v22`/`v23`/`v26`) Format & Rendering Guide](wowdev-wiki/dat-draft.md) — [ADT/v22](https://wowdev.wiki/ADT/v22)/[ADT/v23](https://wowdev.wiki/ADT/v23) deltas, `÷ 36` `AVTX`/`ANRM`/`ACVT` mesh pipeline, `AMAP` blend-weight→alpha math, and `ACDO` placement (plus MediaWiki [dat-v26.wiki](wowdev-wiki/dat-v26.wiki)).
- [PM4 measured format reference](research/pm4-format-reference.md) — [PM4](https://wowdev.wiki/PM4)/[PD4](https://wowdev.wiki/PD4) corpus-measured layouts, whole-map relationships, Specs 288–303 findings, and rendering recipe.
- [PM4 / PD4 `wowdev.wiki` draft](wowdev-wiki/pm4-pd4-draft.md) — reconciled wiki deltas and standalone PM4/PD4 overlay rendering guide.
- [Alpha `wowdev.wiki` draft](wowdev-wiki/alpha-draft.md) — [Alpha](https://wowdev.wiki/Alpha) 0.5.3–0.5.5 WDT/ADT/MDX/WMO v14 notes and wiki deltas.
- [ADT/v18 follow-ups](wowdev-wiki/adt-v18-followups.md) — [ADT/v18](https://wowdev.wiki/ADT/v18) 64-bit holes, `MCNK` advance rules, sparse `MCCV`, split ADTs, `MAID`/`MDID`, and `MH2O` LVF notes.

## Active Architecture vs. Historical Reference

- **Active architecture docs (`architecture/`)**: [`development-restoration-architecture.md`](architecture/development-restoration-architecture.md), [`pm4-mastering-and-inspector-plan.md`](architecture/pm4-mastering-and-inspector-plan.md), [`pm4-chunk-semantics.md`](architecture/pm4-chunk-semantics.md), [`pm4-color-palette.md`](architecture/pm4-color-palette.md), [`adt-v26-format.md`](architecture/adt-v26-format.md).
- **Historical & release records**: `archive/` and `releases/` (e.g. [`releases/v0.7.3.md`](releases/v0.7.3.md)) record shipped snapshots and superseded design packs; do not treat archived docs as active specification authority unless linked from a live spec.
