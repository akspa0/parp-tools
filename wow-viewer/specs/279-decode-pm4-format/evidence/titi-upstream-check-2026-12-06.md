# Titi PM4.md hourly upstream check — 2026-12-06

Required by root `AGENTS.md` (PM4 naming/semantics authority) at the start of PM4 work.

## Check result

- Status: **fetched and diffed** (network available).
- Upstream: `https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md`
- Fetched copy: `wow-viewer/output/tmp/PM4-upstream-2026-12-06.md` (90,442 bytes)
- Local snapshot: `.secrets/from_Titi/PM4.md` (19,889 bytes)
- Local SHA-256: `8DB79BAB42A529A3B8E21EC89E9E720E31C5BC0DAC3D545A1EBACF6D8C98D74D`
- Upstream SHA-256: `B20FAF041F02E1DC34E74D91F09DA6158E16D9C66DABE7B41ECFE518251BAE68`
- `git diff --no-index --stat`: 1 file changed, 828 insertions(+), 82 deletions(-)
- Delta: **PRESENT**. The local snapshot is stale; the upstream text is authoritative for this task.

## Delta summary (relevant to the documentation rewrite)

1. **MPRL 0x14 is now labelled Verified**: "the polygon's edge the point lies on; −1 for a point inside the
   polygon" (97.8% of 129,701 edge records within 0.05 yd). `0x16` is `0x3FFF` when `0x14 = −1`, else `0`
   (Verified 265/265). Read as one u32, `0x14` is the edge index or `0x3FFFFFFF` for an interior point.
2. **MPRR quadtree is now labelled Verified**: 16-byte nodes, roots 0–255 in rows, inner nodes hold four child
   indices, leaves own MPRL ranges; minimal-by-type; chunk roots then depth-first subtrees; MPRL records in
   leaf depth-first order (502/502 files).
3. **Steep rule replaced**: the per-cell normal-z ≥ 0.6 rule is superseded by a per-2×2-ADT-cell-square rule at
   normal z < cos 53° = 0.6018 (Verified 99.98%, 2,795,386/2,795,927 on 14 tiles). The former "0.6% extra steep
   cells" are explained by the per-square rule and are no longer listed as Open upstream.
4. **Object cover bit 0x10 is Working, not Verified**: band + inside rule (`pm4gen.object_cover`), IoU 0.975 on
   32_23, 0.974 on 20_38, 0.930 on 60_1, 0.796 on 46_52.
5. **New upstream sections**: "How the data was generated" expanded (comparison sources, source faces/groups,
   removed floor, merging, cuts inside floors, M2 floors, reference generator, unlinked polygons); "Community
   update of 2026-12 (parp-tools d0d86151, spec 304)"; "Checked in the editor (2026-12-05)".
6. **MSHD a/b/c remains Open** upstream.
7. Upstream's "Community claims" table retains "Refuted" verdicts for earlier readings. Per the 2026-12-06
   operator instruction, our docs state current verified facts plainly and keep historical provenance in a
   short History appendix only where needed.

## Consequence for this documentation slice

The three PM4 docs are rewritten against the upstream text, not the stale local snapshot. Claims that are
Verified upstream or backed by a local §9.2 receipt are retained with a citation; claims that are only Working
or Open upstream and have no local receipt are moved to an explicitly labelled Open questions section with a
next test. No existing evidence receipt was modified; this file is a new check record.
