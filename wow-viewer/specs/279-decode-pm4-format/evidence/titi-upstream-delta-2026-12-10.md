# Titi PM4.md upstream delta — 2026-12-10

**Trigger:** AGENTS.md PM4 rule — check at every new PM4 task and at each hour boundary of active
PM4 work. This check accompanied Epic 311 T005 (PM4 object-footprint mask).

## Fetch

| Item | Value |
|---|---|
| Upstream | `https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md` |
| Local snapshot | `.secrets/from_Titi/PM4.md` (19,889 bytes) |
| Fetched copy | `wow-viewer/output/tmp/titi-pm4-upstream-2026-12-10.md` (72,665 bytes) |
| Diff command | `git diff --no-index --stat -- .secrets/from_Titi/PM4.md wow-viewer/output/tmp/titi-pm4-upstream-2026-12-10.md` |
| Diff result | 1 file changed, **823 insertions(+), 215 deletions(-)** (exit 1 = differences present) |

## Delta relevant to this slice

The expanded document adds substantial detail on the object navmesh and generation: MSUR ordering
within an object, object-cover bit `0x10`, per-placement float32 stage-2 cuts under other objects'
merged floors, and expanded comparison/test-object sections. No statement in the fetched text
redefines the `CK24` / `(GroupKey, AttributeMask)` / MSLK object-identity rule that
`Pm4ObjectSegmentBuilder` implements, and no PM4 field was renamed for T005.

**Disposition:** T005 reuses the existing decoded object-component precedent and makes no new PM4
naming or semantics decision. The delta does not invalidate its object-footprint signal. The
expanded generation/cover material is recorded here for future PM4 work; it was not applied to code
in this slice.

## Proof limits

This is a document delta record, not a runtime, visual or format-comprehension proof. The local
snapshot was **not** overwritten; the fetched copy stays under `wow-viewer/output/tmp/`.
