# PM4 absent-tile reconstruction from cross-tile links — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only probe over all 616 real PM4 files.
**Owning spec:** 306 (`FR-002`, `SC-001`). **Probe:** `data-harvester/scripts/pm4_absent_tile_reconstruction_probe.py`.

## Question

The operator asked: cross-tile links point to tiles that do not exist on disk — do we have something
that builds the data we *do* have about those absent tiles? This probe reconstructs the "ghost data"
we already hold about absent tiles from the MSLK links that reference them.

## Method

```
cd wow-viewer/data-harvester
uv run python scripts/pm4_absent_tile_reconstruction_probe.py --limit 616
```
Exit 0. Raw output: `output/tmp/pm4-absent-tile-2026-12-08.txt`. For every MSLK link with the
`0xFFFF` cross-tile marker, the probe extracts the packed target tile (`LinkId` low byte = X, next
byte = Y) and `RefIndex` (+0x10 u16), then aggregates links whose target tile is not present on disk.

## Real output (all 616 files)

```
files scanned: 616; present tiles: 616
total MSLK links: 1273335; cross-tile links: 15773
absent target tiles referenced: 59
links pointing to absent tiles: 1114

absent tiles by link count (top 20):
  tile 29_47: links=158 sources=2 refIndex=44..2798 types={1: 29, 2: 123, 4: 6}
  tile 35_40: links=115 sources=1 refIndex=192..1554 types={1: 36, 2: 72, 4: 4, 12: 3}
  tile 55_23: links=82 sources=2 refIndex=32..1482 types={2: 45, 1: 31, 4: 5, 12: 1}
  tile 47_15: links=58 sources=1 refIndex=645..2075 types={1: 23, 2: 32, 12: 3}
  tile 24_52: links=48 sources=1 refIndex=11..727 types={2: 25, 1: 22, 10: 1}
  tile 34_42: links=48 sources=2 refIndex=0..88 types={1: 27, 2: 21}
  tile 35_24: links=38 sources=1 refIndex=10..162 types={1: 22, 2: 16}
  tile 46_27: links=35 sources=2 refIndex=9..1152 types={2: 8, 1: 26, 4: 1}
  tile 36_31: links=26 sources=1 refIndex=50..411 types={1: 15, 4: 3, 2: 7, 12: 1}
  tile 39_31: links=26 sources=2 refIndex=11..524 types={1: 16, 2: 10}
  tile 47_16: links=26 sources=1 refIndex=2204..3621 types={4: 1, 2: 13, 1: 12}
  tile 46_38: links=26 sources=1 refIndex=215..318 types={2: 12, 1: 13, 12: 1}
  tile 41_20: links=24 sources=1 refIndex=20..100 types={2: 14, 1: 10}
  tile 45_15: links=24 sources=1 refIndex=94..188 types={1: 17, 2: 7}
  tile 26_19: links=23 sources=1 refIndex=86..144 types={1: 18, 4: 3, 12: 1, 2: 1}
  tile 54_24: links=22 sources=1 refIndex=63..552 types={1: 11, 2: 11}
  tile 40_30: links=19 sources=1 refIndex=49..124 types={1: 14, 12: 1, 2: 4}
  tile 17_49: links=18 sources=2 refIndex=5..45 types={1: 12, 2: 6}
  tile 22_17: links=18 sources=1 refIndex=14..358 types={2: 13, 1: 5}
  tile 15_49: links=17 sources=2 refIndex=10..33 types={2: 6, 1: 11}

summary:
  absent tiles with >=1 link: 59
  absent tiles with >=2 links: 54
  max links to one absent tile: 158
  RefIndex range across absent targets: 0..3621
```

## Finding

**Yes — we already hold substantial ghost data about absent tiles.** For each of the 59 absent
tiles, the cross-tile links give us:

- **Existence and coordinates** — the packed target tile address names the tile exactly.
- **A lower bound on its MSUR surface count** — the maximum `RefIndex` seen is a lower bound on the
  target tile's polygon count. `29_47` has `RefIndex` up to 2,798 (≥2,799 surfaces); `47_16` up to
  3,621; `35_40` up to 1,554. These are large, well-populated tiles, not empty stubs.
- **Adjacency** — which present tiles link to it (1–2 sources each), and the link type mix
  (1 = full edge, 2 = portal quad, 4 = non-collinear, 12 = 0x0C, 10 = 0x0A).
- **Contact/portal structure** — the link types tell us whether the absent tile shares full edges or
  portal quads with its neighbours.

This is enough to reconstruct a partial adjacency graph and surface-count estimate for every absent
tile without the file. It is exactly the "dead data" the operator described: the absent tiles are
referenced by real geometry, so their existence and rough topology are recoverable.

## What this settles and what it does not

- **Settles:** the absent tiles are not unknown — 59 are referenced by 1,114 links, with surface-count
  lower bounds and adjacency recoverable from the links alone.
- **Does not settle:** the absent tiles' actual geometry, heights, or classification — only their
  existence, adjacency and a surface-count lower bound. Reconstructing full geometry would need the
  missing files or a generative model (operator-owned).
- **Does not settle:** whether the 59 absent tiles are a data-availability gap (files never shipped)
  or a corpus-selection gap (files exist elsewhere). That is a separate provenance question.

## Residual gaps

- No runtime, visual, FPS, GPU or real-client proof claimed.
- The probe reports link-derived bounds only; it does not fabricate geometry for absent tiles.
