# Titi PM4.md upstream delta — axis-fix task check 2026-12-06 (third fetch of the day)

Required by root `AGENTS.md` (PM4 naming/semantics authority): at every new PM4 task, fetch the current
upstream text, diff against the local snapshot, and record any delta before relying on it.

## Check result

- Status: **fetched and diffed** (network available).
- Upstream: `https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md` (HTTP 200).
- Fetched copy: `wow-viewer/output/tmp/PM4-upstream-2026-12-06-axisfix.md`.
- Fetched SHA-256: `AC040BEFB671A2549FBC3447F86AF2B31B9C813867F88BF02AED43AEBF5E16EE`.
- Local snapshot: `.secrets/from_Titi/PM4.md`, SHA-256
  `8DB79BAB42A529A3B8E21EC89E9E720E31C5BC0DAC3D545A1EBACF6D8C98D74D`.
- **The fetched SHA-256 is identical to the recheck fetch already on record**
  (`titi-upstream-delta-2026-12-06-recheck.md`): upstream has not moved since that fetch. The
  snapshot-vs-upstream diff (942 insertions, 82 deletions; saved at
  `wow-viewer/output/tmp/PM4-upstream-diff-axisfix.txt`) is the delta already summarised in the recheck
  record — M2 vertex dedup / WMO merge / polygon-cutter material, plus MPRR cover-rule and steep-rule
  refinements. No new delta.

## Coordinates section (the authority for this task's axis-convention fix)

**Unchanged.** The string `Cell x runs` — the MPRR grid row of §Coordinates — appears nowhere in the
snapshot-vs-upstream diff, and the diff's changed-section list contains no `## Coordinates` hunk. The
facts relied on for the `PlacementAlignmentService.ProjectFootprintCells` correction are therefore
current upstream text (snapshot line 60, verbatim):

> MPRR grid | 512 × 512 cells a tile, 1.0417 yd (4 per ADT outer-vertex spacing). Cell x runs along the
> file's x (world −Y), cell y along world −X; cell (0,0) is the tile's corner of largest world X and Y |
> Verified (the quadtree's rects; the ADT comparisons)

No existing evidence receipt was modified by this check; this file is a new check record.
