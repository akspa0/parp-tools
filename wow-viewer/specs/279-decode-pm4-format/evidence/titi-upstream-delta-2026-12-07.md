# Titi PM4.md upstream delta — 2026-12-07

**Type:** §9.2-style research/audit receipt. **Scope:** read-only fetch + diff; one new evidence file.
**Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`). **Rule:** AGENTS.md PM4 authority clause —
"fetch the current upstream text, diff against the local snapshot, and record any delta in
`wow-viewer/specs/279-decode-pm4-format/evidence/` before relying on it."

## Source and method

- **Authority:** Titi's PM4 document, upstream
  `https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md`; raw fetch
  `https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md`.
- **Local snapshot:** `.secrets/from_Titi/PM4.md` (19,889 bytes, pre-existing, unchanged).
- **Fetched this pass:** `wow-viewer/output/tmp/titi-pm4-upstream-2026-12-07.md` (42,112 bytes,
  610 lines, ETag `fbf3213d09da801084bdee4e0e482a3e270c2919587898ecf2212ab6124a52b2`).
- **Prior fetch:** `wow-viewer/output/tmp/pm4-upstream-2026-12-06.md` (101,885 bytes).
- **Commands:** `curl -L --fail --silent --show-error <raw> -o <tmp>` (exit 0);
  `git diff --no-index --stat <prior> <fetched>` (exit 0);
  `git diff --no-index <prior> <fetched> > wow-viewer/output/tmp/pm4-upstream-diff-2026-12-07.txt`
  (exit 0); PowerShell `Select-String -Pattern '^#{1,4} '` on both files (exit 0). No client roots,
  GPU, training, builds or tests.
- **Delta vs prior fetch:** 1 file changed, 469 insertions(+), 1050 deletions(-). The document was
  substantially rewritten and condensed (101,885 → 42,112 bytes), not merely appended to.

## Section-level delta (prior fetch → today)

| Prior heading | Today's heading | Change |
|---|---|---|
| `## Community claims` (L1051) | — | **Removed** |
| `### Community update of 2026-12 (parp-tools d0d86151, spec 304)` (L1070) | — | **Removed** |
| `## Checked in the editor (2026-12-05)` (L1134) | — | **Removed** |
| `### Unlinked polygons` (L1038) | — | **Removed** (content folded elsewhere) |
| `### What it resembles` (L1045) | L352 (inside generator section) | Moved/condensed |
| `## How the data was generated` (L506) | L284 | Rewritten; 7-step recipe retained |
| — | `### How the generator was built` (L313) | **New — the material change** |
| `## Open questions` (L1090, 16 questions) | L573 (11 questions) | Condensed/renumbered |
| `## Editor support` (L1153) | L590 | Retained, condensed |

## Material semantic delta — `How the generator was built` (L313–355)

This section is new as of 2026-12-07 and is the first upstream statement of a **reconstruction of
the pre-export mesh pipeline**, matching the operator-relayed Titi message that prompted this pass:

> "so it seems that to generate pm4 objects meshes, it uses the original 3D models before export to
> M2/wmo format and triangles merge optimizations etc"
> "msot of the work I'm doing is trying to restore pre WMO/M2 mesh exports optimizations rather than
> the PM4 generation itself"

External claims from Titi, **not local receipts**. They change what local tests should target; none
changes a status in the coverage-gap register without a local criterion→evidence receipt.

1. **One merge, one cut, two stages (L318–327).** One directed merge (convex, ≤10 corners, receivers
   in list order, straight corners dropped, refuse a corner bending inward >0.2 mm, plane tolerance
   1/6 yd) and one cut (subtract what lies 0.1–2 yd under a cutter polygon's least-squares plane;
   other objects' cutters lowest first; cuts under 0.005 yd² skipped). Stage 1: **per model, in model
   coordinates, WMOs only** — merge kept walkable triangles per group, cut under the WMO's own
   merged floors, merge the pieces. Stage 2: **per placement, in float32 world coordinates, every
   object** — cut the triangle list under its own merged floors (M2s) and other objects' merged
   floors, clip to tile, merge. M2 list = walkable triangles ≥1 yd²; WMO list = stage-1 polygons
   fanned from vertex 0.
2. **Why the double merge exists (L329–332).** Explains WMO polygons looking merged twice with a fan
   between, M2s showing no fan (fanning their merged floors loses: 32_23 527, 29_18 203 vs 530/213),
   and quads split along the other diagonal in the 3.3.5 mesh (Westfall_Barn uid 1113039, polygons
   596/597 at (4497.3, −88.0, 273.34)).
3. **Score ladder (L334–343).** Matched WMO polygons per tile (32_23 / 29_18 / 29_19 / 46_52 / 60_1):
   cut triangles 716 / — / — / 5374 / 981; merge-cut-merge 737 / 1708 / 254 / 5623 / 984; fan+merge
   after stage 1 860 / 1953 / 292 / 5873 / 1003; stage-2 merge is M2 merge 865 / 1974 / 293 / 5874 /
   1003; stage-1 merges are M2 merge too 863 / 1980 / 290 / 5884 / 1003; fan triangles clipped before
   merge 860 / 1959 / 290 / 5875 / 1005; all placed in float32 876 / 2025 / 291 / 5923 / 1001;
   **+ other-object cut (current generator) 876 / 2199 / 326 / 5926 / 1001**.
4. **Open in this picture (L349–350).** Whether stage 1 also ran for M2s; the wall trims and
   step-group rule belong to stage 1; the MSUR prefix and WMO head rule.
5. **Reference generator (L528–547).** `pm4gen.py` rebuilds a tile's chunks in memory from ADT/WMO/M2;
   `pm4diff.py` compares chunk by chunk; **writes no PM4 file**. 32_23 scores: MPRR cell types
   261212/262144 (99.64%), MPRR liquid heights 6422/6422, MPRR nodes identical, MSCN polygon points
   triangles 654/671 and 4+ corners xy 1086/1229, MPRL interior 85/99, MPRL edge 738/1047, MSLK
   same-tile 4684/4698 (flags 4662), M2 floors 530/551, WMO floors 876/1349.
6. **Not baked (L374–376).** 39 FENCE_GHOSTLANDS fences and 11 WestfallBarrel01 (scale 8714) on
   32_23, and 29_18 ExcavationRopes — no polygon, no cover; reads as models with no walkable
   collision in 2005, not a scale limit. M2 scales were re-quantized by the bake (L372–373).

## Effect on local research

- The new section is a **generation-pipeline hypothesis**, not a PM4 field decode. It does not change
  any Q-row status in `coverage-gap-register-2026-12-06.md`.
- It reframes the operator's "continue iterative PM4 research" request: the discriminating local
  question is whether our corpus/code can test the **pre-export mesh restoration** premise (stage-1
  model-space merge/cut vs stage-2 placement-space), not another raw-field probe.
- The removed "Community update of 2026-12 (parp-tools d0d86151, spec 304)" section means upstream no
  longer carries our Spec 304 findings as a separate verdict table; the local receipts remain the
  authority for those.

## Residual gaps

- No local test of the two-stage reconstruction has been run; all scores above are Titi's.
- No runtime, visual, FPS, GPU or real-client proof is claimed.
- The local snapshot was not updated; it remains the pre-2026-12 baseline for future diffs.
