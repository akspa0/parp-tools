# Titi PM4.md upstream delta — 2026-12-08

**Type:** §9.2-style research/audit receipt. **Scope:** read-only fetch + diff; one new evidence file.
**Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`). **Rule:** AGENTS.md PM4 authority clause —
"fetch the current upstream text, diff against the local snapshot, and record any delta in
`wow-viewer/specs/279-decode-pm4-format/evidence/` before relying on it."

## Source and method

- **Authority:** Titi's PM4 document, upstream
  `https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md`; raw fetch
  `https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md`.
- **Local snapshot:** `.secrets/from_Titi/PM4.md` (19,889 bytes, pre-existing, unchanged).
- **Fetched this pass:** `wow-viewer/output/tmp/titi-pm4-upstream-2026-12-08.md` (72,665 bytes, 939 lines).
- **Prior fetch:** `wow-viewer/output/tmp/titi-pm4-upstream-2026-12-07.md` (42,112 bytes).
- **Commands:** `curl -sSL --max-time 45 <raw> -o <tmp>` (exit 0);
  `git diff --no-index --stat <snapshot> <fetched>` (exit 0, 823 insertions / 215 deletions);
  `git diff --no-index --stat <prior> <fetched>` (exit 0, 388 insertions / 59 deletions);
  heading diff via `git diff --no-index ... | findstr /R "^+##"`. No client roots, GPU, training,
  builds or tests.
- **Delta vs prior fetch:** 388 insertions / 59 deletions. The document grew by ~30 KB with three
  new/renamed sections; it is an expansion, not a rewrite.

## Section-level delta (2026-12-07 fetch → today)

| Prior heading | Today's heading | Change |
|---|---|---|
| `## Open questions` (11 questions) | `## What is left` → `### Open questions` (L680/L721) | **Renamed parent + new content above** |
| — | `## Ruled out: do not retry` (L738) | **New — the material change** |
| `## Editor support` | `## Editor support` (L919) | Retained, expanded |

## Material semantic delta

1. **Current scores and floor-miss breakdown (`What is left`, L680–719).** Exact-ring scores now:
   WMO floors 32_23 `984/1349` (73%), 29_18 `2658/5734`, 29_19 `407/766`, 46_52 `6611/9189`,
   60_1 `1008/1048`; M2 floors `530/551`, `214/232`, `82/82`; MPRR cell types `99.64%`, nodes
   identical; MSLK flags `99.5%`. **The PM4 writer is not built.** A new table classifies WMO floor
   misses by kind (cut corners never made / only on generated edge / all made; uncut edges on no
   mesh edge / all on mesh edges; generated with no file floor) with counts for 32_23 and 29_19 and
   the fix each needs. Payoff order: pre-cut polygons → cut-piece partition → M2 cases → MSUR order
   → writer. The 0.6 models score worse and 1.12 is identical to 3.3.5, so the baked models were
   3.3.5 — work on the algorithm, not on guessing other model data.
2. **New `Ruled out: do not retry` section (L738–918).** A large negative-results register: measured
   alternatives that lost against the current rule, across Terrain/MPRR, Contacts/MPRL, Links/MSLK,
   MSCN points, MSHD, Source faces, Removed floor and Merge. Examples: per-cell steep test 0.6%
   wrong; vertex-normal steepness 3× false cells; MPRL nearest-point position 95.3%; no MSLK
   existence candidate splits real from false (best F1 0.18); MSHD counts/geometry all `|r| < 0.3`
   and `b` is not a region id; render+detail faces add 8,400 polygons and lose 195 matches; plane
   tolerance other than 1/6 yd loses; stage-1 merge in float32 world coordinates −32 on 46_52.
   Caveat stated upstream: a result measured on an older pipeline can flip after a big change —
   rerun the cheap lines that touch it.
3. **Open questions (L721–736).** Still 11, now under `What is left`; wording refined (MSHD a/b/c;
   MSUR bit 0x01 and MPRR 0x20/0x29/0x19; MSLK candidate/flag-4 partner/bit 0x10; MPRL edge points
   best Jaccard 0.56; MSCN 4+ corner offsets; object cover IoU 0.80; swim depth and 1.45–1.61 yd
   bit-0x04 limit; WMO/M2 floor details; MSUR order; M2 scale/fence mystery).
4. **Editor support (L919–938).** Expanded with concrete WowEdit paths (`PathingDlg.h`,
   `WowEditCameraTools.h`, `docs/DebugCommands.md`, `docs/PM4-odd-cases.md`), portal flag colours,
   camera commands (`camGoto`, `camTile`, `pathingState`, `pathingGraph`), and the note that the
   Impassable overlay is Blizzard's 8.1 50°-per-pixel shader, not PM4's 53°-per-2-cell rule. The
   MSHD rectangle is still not drawn.

## Effect on local research

- These are **external claims from Titi**, not local receipts. They change what local tests should
  target; none changes a status in `coverage-gap-register-2026-12-06.md` without a local
  criterion→evidence receipt.
- The `Ruled out` register is directly useful as a **negative-control catalogue**: it names
  alternatives our own probes should not re-litigate, and its caveat (rerun cheap lines after a big
  pipeline change) matches our own settled-answer discipline.
- The floor-miss breakdown sharpens the open stage-1 question: the gap is shape/partition, not
  which floor exists — consistent with our Spec 279 phase-2q/2r/2s shape audit (over-merge,
  under-merge, cut remainder, unclassified ring gap).
- No local probe was run this pass; no status promoted.

## Re-check 2026-12-08 03:52 UTC

Re-fetched upstream at the start of the terrain-correlation research task:
`wow-viewer/output/tmp/titi-pm4-upstream-2026-12-08b.md`, 72,665 bytes, byte-identical to the
03:40 fetch above (`git diff --no-index --stat` produced no changed-lines line). No new delta;
the section-level and semantic deltas above remain current.

## Residual gaps

- No local test of the new scores or the ruled-out alternatives was run; all numbers above are
  Titi's.
- No runtime, visual, FPS, GPU or real-client proof is claimed.
- The local snapshot was not updated; it remains the pre-2026-12 baseline for future diffs.
