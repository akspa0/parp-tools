# Implementation Plan: Clean Development Map Rebuild

**Spec**: [spec.md](spec.md) · **Branch**: `308-clean-development-map-rebuild` · **Created**: 2026-12-08

## What already exists (measured 2026-12-08)

- `MuseumPm4MapMerger` (`src/core/WowViewer.Core.IO/PM4Terrain/`): byte-level MCVT/MCNR patch,
  trailing-zero trim, ghost-tile rebuild from PM4 portal links, MH2O fill from MPRR liquid.
- `map_source_audit_probe.py`: Museum-vs-development terrain audit (352 tiles, 9 bad).
- Development root ADTs: alpha split format, `REVM`/`RDHM`/`KNCM`/`TVCM`/`RNCM`/`OBFM`, absolute
  non-interleaved MCVT (81 outer + 64 inner), base height at MCNK `+0x70`, subchunks at `+0x80`.
- Museum ADTs: LK format, normal fourCC, MCVT relative to base height, subchunks at `+0x80`.

## Gaps

1. No reader for the development alpha root ADT's MCVT.
2. No builder that replaces Museum terrain with development terrain.
3. No CLI command for the clean rebuild.

## Technical approach

### Development ADT reader

`DevelopmentAdtTerrainReader` (new, in `WowViewer.Core.IO/PM4Terrain/`):

1. Scan top-level chunks; detect alpha by `REVM`/`RDHM`.
2. For each `KNCM`/`MCNK`, read `indexX` at `+0x04`, `indexY` at `+0x08`, `baseHeight` at `+0x70`.
3. Walk subchunks from `+0x80`; on `TVCM`/`MCVT` read 145 floats.
4. Reorder alpha grouped layout (81 outer 9x9 row-major, then 64 inner 8x8 row-major) to the
   interleaved 17x17 order.
5. Alpha heights are absolute; do not add `baseHeight`.

### Clean builder

`CleanDevelopmentMapBuilder` (new, in `WowViewer.Core.IO/PM4Terrain/`):

1. Index Museum ADTs, development root ADTs and PM4 files by tile.
2. Copy every Museum file except the WDT; trim trailing zeros from ADTs.
3. For each Museum tile with a development root ADT:
   - Read the development 145 absolute heights per chunk.
   - Read the Museum MCNK `baseHeight` and MCVT offset.
   - Write `devAbsolute - museumBaseHeight` into the Museum MCVT.
   - Recompute MCNR from the patched 17x17 lattice.
   - Preserve every other byte.
4. Ghost tiles: reuse the merger's portal-link samples and neighbour field.
5. MH2O fill: reuse the merger's MPRR liquid fill.
6. WDT: copy the Museum WDT (1,496 tiles).
7. WDL: copy the Museum WDL, or the supplied development WDL when the Museum has none.

### WL* terrain prior (FR-009..FR-011)

The `WLW`/`WLM`/`WLL` bodies place water at a plane Z. By map design, terrain sits within about
±2.7 yd of that plane. The builder already reads `WL*` in `LoadWlLiquid` for the ghost-tile liquid
anchor; it now also uses the plane as a terrain prior:

1. For every tile with a `WL*` body, record the mean plane Z.
2. If the tile has no terrain signal (absent/empty ADT, or a `WLW` at 0 sea level), write a flat
   MCVT prior at the plane and record the tile as `prior-only` in the result/manifest.
3. The prior is an input, not real terrain: the future minimap-based deterministic model replaces
   it. It is never counted as a real-terrain tile.

### CLI

`inspect pm4-investigation clean-development-map --museum <dir> --dev-adt <dir> --pm4-src <dir>
--out <dir> [--wdl <file>] [--map development]`.

## Phases

- **Phase 1** — Development ADT reader + unit test against a synthetic alpha lattice.
- **Phase 2** — Clean builder + CLI + focused tests.
- **Phase 3** — Real run over the Museum + development corpus; validate; byte-identity; reproducibility.
- **Phase 4** — Receipt + memory bank + STATUS.

## Validation

- `inspect adt validate` on the output folder: 100% pass.
- Non-mesh fields byte-identical to the Museum source: verifier.
- The 9 bad tiles: mean |dZ| 0.0000 yd against the development ADT.
- Two runs byte-identical.

## Risks

- The development ADT's MCVT layout could be misread; the unit test pins the reorder.
- The Museum base height may differ from the development base height; writing the difference keeps
  the absolute terrain correct.
- Ghost tiles depend on PM4 link geometry; the 15 without geometry stay byte-identical.
