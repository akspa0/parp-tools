# PM4 → GLB headless export — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** new read-only exporter + two sample GLBs.
**Owning spec:** 306 (`FR-001`, `SC-005`). **Script:** `data-harvester/scripts/pm4_glb_export.py`.

## Question

The operator asked whether we can generate the ghost data tiles as GLB samples to prove the
pipeline works, and whether the viewer has the tooling. Answer: the viewer has `Pm4GlbExporter`
(`ExportTilePm4Glb`, `ExportAllLoadedPm4Glb`) and `MapGlbExporter`, but they need a live
`TerrainManager` (operator-owned). This receipt adds a **headless** pure-Python exporter so the
pipeline can be proven without a live viewer.

## Method

```
cd wow-viewer/data-harvester
uv run python scripts/pm4_glb_export.py --mode tile \
  --pm4 ../test_data/development/World/Maps/development/development_14_50.pm4 \
  --output ../output/tmp/pm4_glb/development_14_50.glb
uv run python scripts/pm4_glb_export.py --mode ghost \
  --output ../output/tmp/pm4_glb/ghost_tiles.glb
```
Exit 0. The exporter parses MSVT (float32 xyz), MSVI (uint32 indices) and MSUR (32-byte records:
GroupKey +0x00, IndexCount +0x01, MsviFirstIndex +0x14), fans each surface into triangles, converts
PM4 YXZ to glTF Y-up, and writes a minimal glTF 2.0 binary (12-byte header + JSON chunk + BIN chunk)
with per-class materials. No external GLB library.

## Real output

```
development_14_50.pm4: 3166 triangles across 3 classes -> ..\output\tmp\pm4_glb\development_14_50.glb
ghost tiles: 59 -> ..\output\tmp\pm4_glb\ghost_tiles.glb
```

GLB validation (header + JSON parse):
```
development_14_50 bytes= 153972 magic_ok= True prims= 3
ghost_tiles      bytes=  13544 magic_ok= True prims= 1
```

## Finding

- **The PM4 → GLB pipeline works headlessly.** A real tile (`14_50`) exports 3,166 collision
  triangles across 3 surface classes into a valid 153,972-byte GLB with 3 primitives.
- **The ghost tiles export as a diagnostic GLB.** All 59 absent tiles are drawn as flat quads at
  their world positions, raised by a log-scaled surface-count lower bound derived from the
  cross-tile links, into a valid 13,544-byte GLB. This is a *visualization of what we know* about
  absent tiles, not fabricated geometry.
- The viewer's own `Pm4GlbExporter` remains the production path for live-world export; this headless
  exporter is the proof/CI path.

## What this settles and what it does not

- **Settles:** PM4 collision geometry can be exported to valid GLB without a live viewer; the ghost
  tiles can be visualized from link-derived data.
- **Does not settle:** the ghost GLB is a diagnostic (tile footprints + surface-count bars), not a
  reconstruction of the absent tiles' actual terrain. Reconstructing real geometry for absent tiles
  needs the missing files or a generative model (operator-owned).
- **Does not settle:** visual correctness in a glTF viewer — the GLBs parse and have valid headers,
  but no rendered screenshot was captured (operator-owned).

## Residual gaps

- No runtime, visual, FPS, GPU or real-client proof claimed; the GLBs are validated structurally,
  not rendered.
- The ghost GLB uses a log-scaled height for the surface-count bound; it is a diagnostic encoding,
  not a physical height.
