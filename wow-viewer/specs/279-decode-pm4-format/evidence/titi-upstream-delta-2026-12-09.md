# Titi PM4.md upstream delta — 2026-12-09

Binding check per root `AGENTS.md` (PM4 naming/semantics authority): fetched at the start of this
PM4-touching task before relying on any PM4 claim.

## Commands and real output

```text
Invoke-WebRequest -Uri https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md `
  -OutFile wow-viewer/output/tmp/PM4-upstream-2026-12-09.md -UseBasicParsing
UPSTREAM_BYTES=72665
LOCAL_BYTES=19889
git diff --no-index --stat -- .secrets/from_Titi/PM4.md wow-viewer/output/tmp/PM4-upstream-2026-12-09.md
 .../output/tmp/PM4-upstream-2026-12-09.md | 1038 ++++++++++++++++----
 1 file changed, 823 insertions(+), 215 deletions(-)
```

## Delta summary (headings and substantive additions)

- New front-matter for agents: start at **What is left**; check **Ruled out: do not retry** before
  testing an idea.
- TOC restructured: §9 now expands into generator recipe, generator construction, comparison
  sources, source faces/groups, removed floor, merging, cuts inside floors, M2 floors, reference
  generator/chunk diff. New §10 **What is left** and §11 **Ruled out: do not retry**.
- Chunk sections retitled: `MSUR (32 bytes): a polygon` → `MSUR: polygons`; `MSLK (20 bytes):
  polygon adjacency` → `MSLK: links`; `MSCN: the path graph's points` → `MSCN: path graph points`;
  `Leaf types, against the ADT` → `Leaf types`.
- New generator detail: per-model then per-placement WMO floors; merge per group into convex
  polygons dropping corners within 7 mm of straight; skip pieces under 0.01 yd² or thinner than
  4 cm; drop step groups; M2 floor edges under 0.1 yd collapsed, polygons under 0.01 yd² dropped.
- New **Ruled out** entry: 0.6 client WMOs as input (`PM4_WMO_ROOT`) — 850 / 298.

## Disposition

Recorded, not adopted. This task diagnoses ADT merge tooling; no PM4 field semantics from the
upstream text were used to justify a code change. The local snapshot remains the pinned authority
until an operator-approved spec amendment adopts the new sections. No production code, status
promotion, runtime or visual proof.
