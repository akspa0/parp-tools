# Phase 0 Research — Epic 321 Native Client Signal Path

**Date**: 2026-12-17
**Input**: [spec.md](spec.md), [audit report](../../docs/audits/data-harvesting-baseline-2026-12-17.md)

## R1 — The native paint dump today

`inspect adt native-paint-dump` (`AdtNativePaintDumpSupport.cs`, 227 lines) has three modes:

- `--input <file.adt> --output <paint.bin>` — one loose ADT.
- `--input-dir <map-dir> --output-dir <out-dir>` — a loose map directory.
- `--client <client-root> --map <name> --tiles <x_y,...> --output-dir <out-dir>` — a bounded
  MPQ-read mode via `MpqArchiveCatalog`.

The bounded MPQ-read mode already reads the client directly. The 20-tile `donor-301-native-wide`
dump is the only donor paint on disk.

**Decision**: widen the `--client` mode to a whole map (no `--tiles` required) and a map list, so
the candidate donor maps can be dumped in one bounded run.

## R2 — The matcher's donor-field source today

`harvester/v319/paint_regions.py` `donor_region_field` reads the zarr `alpha_256` (16×16 per
chunk) and upsamples to 64×64. The dev side is the native 64×64 PAINT1. The comparison is
native-vs-downsampled.

**Decision**: add a native donor-field source: if a PAINT1 dump exists for the donor tile, use it
(native 64×64); otherwise fall back to the zarr `alpha_256` (upsampled) with a named flag
(`donor_source = "native" | "alpha_256"`).

## R3 — The candidate donor maps

| Build | Map | `alpha_256` tiles | Native paint dump |
|---|---|---:|---|
| `3_0_1_8303` | Northrend | 736 | 20 (wide) |
| `0_5_3_3368` | Azeroth, Kalimdor, Kalidar, PvP, instances | 1,214 | 0 |
| `2_0_0_5610` | Azeroth, Kalimdor, Expansion01, … | 2,292 | 0 |

**Decision**: the bounded dump covers 3.0.1 Northrend (736) + 0.5.3 all maps (1,214) first; 2.0.0
is a follow-up if the matcher needs it.

## R4 — The PAINT1 format

`PAINT1` (6-byte magic + int32 tileX/tileY/chunkCount=256 + 256 chunks × layerCount × (textureId,
flags, alphaMapOffset, effectId, 4096 raw alpha bytes)). The parser is `load_native_paint` in
`native_swaths.py`. The format is unchanged.

## R5 — The contact sheet

`v319_paint_region_contact.py` renders the dev field and the donor field. With the native donor
paint, both panels are native 64×64 (no upsampling).

**Decision**: the contact sheet uses the native donor field when available; the label names the
donor source.

## R6 — The viewer

No viewer change. The dump is a read-only C# command; the matcher is Python.
