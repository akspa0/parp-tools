# MPRR subdivision depth and partition completeness — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only probe over real PM4 files.
**Owning spec:** 306 (`FR-003`, `FR-004`, `SC-003`). **Probe:** `inspect pm4 mprr-leaf-shape`
(existing, Spec 279 T022).

## Question

Is the 512×512 MPRR grid subdivided as deeply as the format intends, or is our parser stopping
short? Are there hidden leaves below the depth we currently reach?

## Method

```
dotnet wow-viewer/tools/inspect/.../WowViewer.Tool.Inspect.dll pm4 mprr-leaf-shape \
  --input I:/parp/parp-tools/wow-viewer/test_data/development/World/Maps/development \
  --tiles 14_50,13_28,32_23,29_18,42_49 \
  --adt-dir I:/parp/parp-tools/wow-viewer/test_data/development/World/Maps/development
```
Exit 0. Raw output: `output/tmp/mprr-leaf-shape-2026-12-08.txt`.

## Real output (per tile)

| Tile | blocks | leaves | internal | maxDepth | leaf sizes | partition |
|---|---|---|---|---|---|---|
| 13_28 | 256 | 256 | 0 | 0 | 32×32 only | exact (262,144; 0 gaps; 0 overlap) |
| 14_50 | 8,804 | 6,667 | 2,137 | **5** | 32/16/8/4/2/1 | exact |
| 29_18 | 19,172 | 14,443 | 4,729 | **5** | 32/16/8/4/2/1 | exact |
| 32_23 | 10,660 | 8,059 | 2,601 | **5** | 32/16/8/4/2/1 | exact |
| 42_49 | 17,936 | 13,516 | 4,420 | **5** | 32/16/8/4/2/1 | exact |

Depth histogram (14_50): depth 0 = 201 leaves (205,824 cells), 1 = 64, 2 = 269, 3 = 741,
4 = 1,824, 5 = 3,568 leaves (3,568 cells). 1×1 leaves are present on every non-flat tile
(3,568 on 14_50; 6,060 on 42_49).

## Finding

**The 512×512 grid is subdivided to the finest possible 1×1 cell.** A 32×32 root subdivided five
times reaches 1×1 (32 / 2⁵ = 1), so `maxDepth=5` is the theoretical maximum. The parser reaches it
on every non-flat tile. The partition is exact on all five tiles: leaf area sums to 262,144, with
zero gaps and zero overlapping cells (`exactOnce=True`). No hidden deeper leaves exist below 1×1 —
there is no finer cell in a 512×512 grid.

`13_28` is a flat stub (all 32×32, maxDepth 0) — a genuine format outcome, not a parser gap.

## What this does and does not settle

- **Settles:** subdivision depth (max 1×1 reached), partition completeness (exact), leaf shape
  (all square power-of-two, no non-square/non-power-of-two/unordered leaves).
- **Does not settle:** whether the MPRR block bytes beyond +0x03 node type and +0x04 liquid height
  carry hidden signals (Spec 306 Phase 2), and whether the per-tile leaf-size distribution is
  semantically meaningful beyond steepness (the 14_50 small-vs-large steep ratio 57.98 vs shuffled
  −0.0001 is already recorded in `phase-2d`).

## Residual gaps

- Five tiles sampled; the full 616-file corpus run is Spec 306 T005.
- No runtime, visual, FPS, GPU or real-client proof claimed.
