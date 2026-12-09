# Perimeter water-band probe — 2026-12-08

**Type:** §9.2-style research receipt. **Owning spec:** 309 (`T001`).
**Probe:** `data-harvester/scripts/adt_water_band_probe.py`.

**Superseded note (2026-12-09):** the operator directed that no client MPQ be read or indexed. The
"extract from client MPQs" next step below is historical; the dungeon band scan now runs on loose
maps already on hand.

## Operator observation

> "ADTs will have a band of map chunks along their perimeter that are flagged for water. This
> happens in the top left Designer Island ... as well as many dungeon maps where the maps are very
> old and unique, or even those that were copy/pasted from elsewhere (DeadminesInstance comes to
> mind) ... we really do want to build out a map lineage tool that maps out precisely when and
> where things were created and sourced from."

## Method

`adt_water_band_probe.py` reads the 256 MCNK flags per ADT, splits them into the 60-chunk perimeter
ring and the 196 interior chunks, and counts chunks whose flags carry the water bits
(`0x08` MCLQ, `0x40` MH2O). `bandOnly` is true when the perimeter has water and the interior does
not.

```
uv run python scripts/adt_water_band_probe.py
```

## Real output

```
tiles: 352
  perimeter-only water band: 0
  perimeter water > 0: 49
  interior water > 0: 51
  13_32: perimWater=60/60 innerWater=196/196 bandOnly=False
  14_32: perimWater=60/60 innerWater=196/196 bandOnly=False
  ...
manifest: output/exports/atlas/adt_water_band.json
```

The development MCNK flags read as `0x00008000` on `development_0_0.adt`, not the standard low-byte
flag word. The split-format flag layout is therefore not pinned yet.

## What this settles

- **Settles:** the detector runs over the development corpus and reports per-tile counts.
- **Settles:** the development corpus has **no perimeter-only band**; the 49 perimeter-water tiles
  are fully-water ocean tiles (`perimWater=60/60 innerWater=196/196`).
- **Does not settle:** the dungeon maps the operator cites (DeadminesInstance, Designer Island).
  They are still inside client MPQs and are not in the local corpus.
- **Does not settle:** whether the development `0x8000` flag is the water bit; the split-format flag
  layout needs pinning before the band signal is trustworthy.

## Next bounded step

Pin the split-format MCNK flag layout (T010), then extract DeadminesInstance / Designer Island from
the client MPQs (T020) and run the detector there. The band signal is only meaningful once the flag
bit is confirmed on a map known to carry it.