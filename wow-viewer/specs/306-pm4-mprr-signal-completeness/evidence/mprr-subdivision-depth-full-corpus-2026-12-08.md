# MPRR subdivision depth — full 616-tile corpus — 2026-12-08

**Type:** §9.2-style research receipt. **Scope:** read-only probe over all 616 real PM4 files.
**Owning spec:** 306 (`FR-003`, `FR-004`, `SC-003`). **Probe:** `inspect pm4 mprr-leaf-shape`.
**Supersedes** the 5-tile sample in `mprr-subdivision-depth-2026-12-08.md` (that sample happened to
pick only depth-5 tiles; the full corpus is more varied).

## Question

Is the 512×512 MPRR grid subdivided as deeply as the format intends, across the whole corpus — not
just a sample? The operator warned there are "weird tiles".

## Method

```
pwsh -NoProfile -Command "$tiles = Get-ChildItem '.../development_*.pm4' | % { $_.BaseName -replace '^development_','' }; \
  dotnet .../WowViewer.Tool.Inspect.dll pm4 mprr-leaf-shape --input .../development --tiles ($tiles -join ',') \
  --adt-dir .../development *> output/tmp/mprr-leaf-shape-all-2026-12-08.txt"
```
Exit 0. 616 tiles processed. Raw output: `output/tmp/mprr-leaf-shape-all-2026-12-08.txt`.

## Real output (aggregate over 616 tiles)

```
total=616  empty_blocks0=114  with_data=502  exact=502
--- maxDepth distribution (tiles with data) ---
  maxDepth=0 : 76
  maxDepth=3 : 11
  maxDepth=4 : 127
  maxDepth=5 : 288
--- non-exact tiles WITH data: 0
```

Per-tile invariants across all 502 tiles with data:
- `nonSquare=0`, `nonPowerOfTwo=0`, `unordered=0` on every tile — all leaves are square powers of two.
- `overlapCells=0` on every tile — no cell is covered twice.
- `gaps=0` and `exactOnce=True` on every tile with data — the partition is exact.

The 114 non-exact tiles are all `blocks=0` (empty/stub PM4 files, `maxDepth=-1`, `leaves=0`), not
parser gaps. Examples: `10_18`, `35_61`, `51_44` — all `blocks=0 leaves=0`.

## Finding

**The 512×512 grid is fully decodable to 1×1 cells, but not every tile uses the full depth.** The
format supports depth 5 (32→16→8→4→2→1); 288 of 502 data tiles reach it. The rest stop coarser:
127 at depth 4 (2×2 minimum), 11 at depth 3 (4×4 minimum), 76 flat at depth 0 (all 32×32). This is a
genuine per-tile format outcome — flat or simple terrain does not need deep subdivision — not a
parser gap, because the partition is exact on all 502 tiles with data.

The 114 empty files are stubs with no MPRR blocks; they are not "weird" in the sense of a decode
failure, but they are tiles where PM4 carries no terrain classification at all.

## What this settles

- Subdivision depth: the parser reaches the maximum (1×1) where the data uses it; the depth
  distribution is real and varies by tile.
- Partition completeness: exact on all 502 tiles with data; the only "gaps" are the 114 empty stubs.
- Leaf shape: always square power-of-two; no malformed leaves anywhere in the corpus.

## Residual gaps

- The 114 empty PM4 files are a data-availability fact, not a decode result; whether they should
  exist (and what they mean for the WoWMuseum restoration) is a separate question.
- No runtime, visual, FPS, GPU or real-client proof claimed.
