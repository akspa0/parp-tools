# Weak-signal terrain atlas — 2026-12-08

**Type:** §9.2-style research receipt. **Owning spec:** 308.
**Probe:** `data-harvester/scripts/weak_signal_atlas_probe.py`.

## Operator request

> "we ought to also farm the existing development terrain for any weak signal terrain that could
> be scaled back, packed in regions that are meant to be 'erased', and point out on an atlas where
> such tiles exist, to examine in the viewer when it's all merged, or to automate the digging for
> and recovery of that data, based on the terrain data adjacent to it, as that may give us a height
> signal that helps us determine at what scale or level the data was erased at, to properly
> rehydrate it without it being a random sore spot or out of place for the rest of the data around
> it."

## Method

`weak_signal_atlas_probe.py` reads every clean-map ADT's 145 MCVT heights per chunk and classifies
each tile with the v60 store's signal-class definition:

- **strong**: relief range > 50 yd AND >= 64 distinct height levels.
- **weak**: relief range < 5 yd OR < 64 distinct levels.
- **other**: in between.

For every weak tile it records the tile's own median height and the median of the four neighbours'
tile medians as the **adjacent reference**; the difference is the rehydration offset.

## Real output

```
tiles: 2303
classification: {'strong': 898, 'weak': 1304, 'other': 101}
weak tiles: 1304
  0_3: range=0.0 levels=1 own=0.0 adjacent=15.586 offset=15.586
  0_57: range=0.0 levels=1 own=0.0 adjacent=0.0 offset=0.0
  0_58: range=0.0 levels=1 own=0.0 adjacent=0.0 offset=0.0
  ...
atlas: output/exports/atlas/development_weak_signal.png
manifest: output/exports/atlas/development_weak_signal.json
```

## What this settles

- **Settles:** 1,304 of 2,303 clean-map tiles are weak (flattened/erased) and 898 are strong.
- **Settles:** each weak tile now carries an adjacent reference height and a rehydration offset
  (e.g. `0_3` is flat 0.0 with adjacent 15.586, so it would rehydrate to ~15.6 yd).
- **Settles:** the atlas `development_weak_signal.png` shows every weak tile in red over the
  development minimap.
- **Does not settle:** the rehydration itself. The offset is a first-order prior from neighbours;
  the erased scale/level needs the future model.
- **Does not settle:** whether every flat tile is erased or genuinely flat water. The all-zero
  regions (`0_57..0_63`, `1_57..1_63`) have adjacent 0.0 and may be ocean, not erased terrain.

## Next bounded step

For each weak tile with a non-zero adjacent reference, write a rehydration prior that blends the
tile's own median toward the adjacent median (e.g. `own + clamp(offset, ±band)`), then let the
minimap model refine the relief. Tiles whose neighbours are also 0.0 are water, not erased.

## Files

- [`weak_signal_atlas_probe.py`](wow-viewer/data-harvester/scripts/weak_signal_atlas_probe.py)
- `output/exports/atlas/development_weak_signal.png`
- `output/exports/atlas/development_weak_signal.json`