# MCNK relocation fix — ADR 319 (2026-12-16)

**Operator directive**: "tiles need to have their mcnk tile_x and tile_y values updated or else
the tiles you write will never end up rendered at their new locations. That's key to stitching
ADT tiles from one map to another, that everyone always forgets about."

**ADR**: [adr-319-mcnk-relocation-2026-12-16.md](../../docs/architecture/adr-319-mcnk-relocation-2026-12-16.md) ·
**Glossary**: [glossary-319-mcnk-relocation-2026-12-16.md](../../docs/architecture/glossary-319-mcnk-relocation-2026-12-16.md)

## The bug (measured)

The first bounded assembly (`46a60b1b`) byte-copied donor ADTs into the new map. `adt validate`
passed 34/34 and determinism was identical — but the MCNK header PosX/PosY still held the
**donor's** world position. Probe (`scripts/v319_mcnk_position_probe.py`):

| Tile | Before (donor) | Required (target) | After |
|---|---|---|---|
| `57_15` (donor DrakTheronKeep 34_31) | 533.3, -1066.7 | 9066.7, -13333.3 | 9066.7, -13333.3 |
| `57_16` | 533.3, -1066.7 | 8533.3, -13333.3 | 8533.3, -13333.3 |
| `57_17` | 533.3, -1066.7 | 8000.0, -13333.3 | 8000.0, -13333.3 |

`LkAdtReader` reads PosX/PosY from the file and `LkAdtWriter.PatchMcnkHeader` writes them back
verbatim — a read→write round-trip does not fix it. `adt validate` checks structure, not world
placement, so it could not catch this.

## The fix

`DevelopmentChunkStitchSupport.RelocateMcnkPositions` patches all 256 MCNK headers in both the
byte-copy and chunk-stitch paths: `PosX` (0x68) = `17066.6667 − targetTileY×533.3333 − IndexY×33.3333`,
`PosY` (0x6C) = `17066.6667 − targetTileX×533.3333 − IndexX×33.3333`. Chunk tokens are stored
reversed (`KNCM`); PosZ (0x70) and IndexX/IndexY (0x04/0x08) are untouched. Throws if the patch
count is not exactly 256.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `dotnet build WowViewer.Tool.Inspect.csproj -c Debug` | 0 | 0 errors |
| `dotnet test WowViewer.Core.Tests --filter DevelopmentChunkStitch` | 0 | 16/16 passed (2 new relocation tests) |
| `development-chunk-stitch ... --out .../northrend-prealpha-relocated` | 0 | 34/34 written, validation_failures=0 |
| `v319_mcnk_position_probe.py` | 0 | all sampled chunks match target formula exactly |
| `adt validate --input-dir .../northrend-prealpha-relocated` | 0 | passed, FAILED=0 |
| two-run SHA-256 (relocated vs relocated2) | 0 | 34/34 identical |

**Superseded**: `output/exports/northrend-prealpha/` (unrelocated) — do not use for viewer proof.
**Current**: `output/exports/northrend-prealpha-relocated/`.
