# ADR 319: MCNK header position relocation on cross-map tile stitching

**Date**: 2026-12-16
**Status**: Accepted (operator directive)
**Spec**: 319-northrend-prealpha-remix

## Context

The remix assembly writes donor ADTs into a new map at new tile coordinates. The first
bounded assembly (34 tiles, commit `46a60b1b`) used a byte-exact copy of the donor ADT —
terrain, alpha, normals, placements all preserved. `adt validate` passed 34/34 and two-run
SHA-256 was identical, so the file was structurally valid.

The operator flagged the classic cross-map stitching gotcha: **the MCNK header carries the
chunk's world position, and a byte copy leaves the donor's position in place**. A probe of
the written tiles (`scripts/v319_mcnk_position_probe.py`) confirmed it:

| Tile | MCNK (0,0) header PosX/PosY | Required for new tile |
|---|---|---|
| `northrend_prealpha_57_15` (donor DrakTheronKeep 34_31) | 533.3, -1066.7 | 9066.7, -13333.3 |
| `northrend_prealpha_57_16` (same donor) | 533.3, -1066.7 | 8533.3, -13333.3 |
| `northrend_prealpha_57_17` (same donor) | 533.3, -1066.7 | 8000.0, -13333.3 |

The header values are the **donor tile's** chunk positions. The client renders the chunk at
those world coordinates, so the tile never appears at its new location — exactly the
operator's decade-old experience: "tiles need to have their mcnk tile_x and tile_y values
updated or else the tiles you write will never end up rendered at their new locations."

## Decision

Every written ADT — byte-copy **and** chunk-stitch — must have each of its 256 MCNK header
position fields rewritten to the **target tile's** world position before the file is
written:

- `PosX` at header offset `0x68` (float32 LE) = `MapOrigin − targetTileY × TileSize − chunk.IndexY × ChunkSize`
- `PosY` at header offset `0x6C` (float32 LE) = `MapOrigin − targetTileX × TileSize − chunk.IndexX × ChunkSize`
- `PosZ` / base height at `0x70` is **not** changed by relocation (terrain Z is authored data).
- `IndexX`/`IndexY` at `0x04`/`0x08` are chunk-local (0..15) and are **not** tile coordinates —
  they stay as-is.

Constants: `MapOrigin = 17066.6667`, `TileSize = 533.3333`, `ChunkSize = 33.3333` yards
(matching `TerrainConstants` and the renderer's `TerrainMeshBuilder` convention).

The rewrite is a post-copy patch on the raw bytes (locate each `KNCM` token — chunk names
are stored reversed in these files — skip the 4-byte size, patch `0x68`/`0x6C` in the
0x80-byte header). It is deterministic and does not alter any other chunk bytes.

## Alternatives considered

- **Rebuild the ADT through `LkAdtWriter`**: the writer's `PatchMcnkHeader` writes
  `chunk.PosX`/`PosY` from the `LkMcnkData`, and `LkAdtReader` reads them from the file — so
  a read→write round-trip alone preserves the donor values. Would require explicitly
  recomputing positions in the model; more invasive than a byte patch.
- **Leave positions as-is**: rejected — the tile renders at the donor's world location.
- **Patch only byte-copy tiles**: rejected — chunk-stitch tiles compose donor chunks too and
  need the same relocation.

## Consequences

- The 34-tile bounded assembly must be re-run with the patch; its SHA-256 determinism
  receipt must be regenerated (the old hashes are superseded).
- A regression test must assert, for a relocated tile, that every MCNK header's PosX/PosY
  equals the target-tile formula and that no other header bytes changed.
- The `adt validate` gate alone cannot catch this — it validates structure, not world
  placement. The new gate is a position audit (`v319_mcnk_position_probe.py` extended to
  assert all 256 chunks per tile).
