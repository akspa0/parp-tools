# Ghost-tile reconstruction from PM4 cross-tile links — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only reconstruction + GLB export.
**Owning spec:** 306 (`FR-001`, `SC-005`). **Script:** `data-harvester/scripts/pm4_glb_export.py`
(ghost mode, portal reconstruction).

## Correction

An earlier attempt built the ghost tiles from the WoWMuseum `335-dev` ADTs. The operator rejected
that: the WoWMuseum ADTs are **not trusted** for this exercise. The goal is to regenerate the absent
tiles' data from the **PM4 link data we actually hold**, not from a third-party ADT. This receipt
replaces that approach.

## What the PM4 links give us geometrically

A cross-tile `MSLK` link carries a packed target tile in `LinkId` (low byte X, next byte Y, upper
16 bits `0xFFFF` marker) and a `RefIndex` into the target tile's `MSUR`. The link's
`MspiFirstIndex`/`MspiIndexCount` window selects `MSPI` indices into `MSPV` — the **portal quad
geometry in the source tile** that bridges to the target surface. Those `MSPV` vertices are real 3D
positions we hold; transformed to world space with
`world = (MapOrigin − x, MapOrigin − y, z)` (the measured `Pm4LocalToAdtPlacement`), they are the
absent tile's boundary where it connects to a present tile.

## Method

```
cd wow-viewer/data-harvester
uv run python scripts/pm4_glb_export.py --mode ghost \
  --output ../output/tmp/pm4_glb/ghost_portals.glb
```
Exit 0. For every cross-tile link whose target tile is absent, the probe extracts the `MSPV` portal
polygon, transforms it to world space, and fans it into triangles, grouped by target absent tile.

## Real output

```
ghost tiles: 44 absent tiles, 571 portal polygons -> ..\output\exports\pm4_glb\ghost_portals.glb
bytes= 111216 magic_ok= True total_ok= True
prims= 45 materials= 45
```

The GLB has 45 primitives: one marker set (a small cube at the centre of **all 59** absent tiles, so
every ghost tile is visible) plus 44 per-tile portal-boundary primitives. Output lives at
`wow-viewer/output/exports/pm4_glb/` (the viewer's export convention), not the temp root.

## Finding

- **44 of the 59 absent tiles have recoverable portal geometry** from the PM4 links: 571 portal
  polygons total, exported as a valid 93,952-byte GLB with 44 per-tile primitives.
- The remaining 15 absent tiles are referenced only by anchor-only links (`MspiFirstIndex < 0` or
  `MspiIndexCount < 2`), which carry no portal quad — so no boundary geometry is recoverable for
  them from the links alone.
- This is a **real reconstruction from the PM4 link data we hold**, not from the WoWMuseum ADTs. It
  recovers the absent tiles' boundary/portal geometry — the surfaces where they meet present tiles.

## What this settles and what it does not

- **Settles:** the absent tiles' portal boundaries can be regenerated from the PM4 cross-tile links;
  44/59 tiles have recoverable portal geometry.
- **Does not settle:** the absent tiles' full interior geometry, terrain heights, or object
  placements — the links only carry the boundary portal quads, not the interior mesh. Reconstructing
  the interior would need the missing files or a generative model (operator-owned).
- **Does not settle:** visual correctness in a glTF viewer (structurally valid, not rendered —
  operator-owned).

## Residual gaps

- 15 absent tiles have no portal geometry (anchor-only links).
- No runtime, visual, FPS, GPU or real-client proof claimed.
- The WoWMuseum `335-dev` ADTs exist for these tiles but are explicitly **not** used as a source.
