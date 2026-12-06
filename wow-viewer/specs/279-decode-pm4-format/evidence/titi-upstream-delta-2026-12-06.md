# Titi PM4.md upstream delta — 2026-12-06

**Type:** §9.2-style research/audit receipt. **Scope:** read-only fetch + diff; one new evidence file.
**Owning spec:** 279 (`FR-003`, `FR-005`, `SC-005`). **Rule:** AGENTS.md PM4 authority clause — "fetch the current
upstream text, diff against the local snapshot, and record any delta in
`wow-viewer/specs/279-decode-pm4-format/evidence/` before relying on it."

## Source and method

- **Authority:** Titi's PM4 document, upstream
  `https://github.com/T1ti/wowdecomp/blob/t1ti_main/docs/PM4.md`; raw fetch
  `https://raw.githubusercontent.com/T1ti/wowdecomp/t1ti_main/docs/PM4.md`.
- **Local snapshot:** `.secrets/from_Titi/PM4.md` (19,889 bytes, pre-existing).
- **Fetched this pass:** `wow-viewer/output/tmp/pm4-upstream-2026-12-06.md` (101,885 bytes).
- **Commands:** `curl -L --fail --silent --show-error --max-time 60 <raw> -o <tmp>` (exit 0);
  `git diff --no-index --stat <snapshot> <fetched>` (exit 0); `git diff --no-index <snapshot> <fetched> >
  wow-viewer/output/tmp/pm4-upstream-diff-2026-12-06.txt` (exit 0); PowerShell `Select-String -Pattern '^#{1,4} '`
  on both files (exit 0). No client roots, GPU, training, builds or tests.
- **Delta size:** 1 file changed, 942 insertions(+), 82 deletions(-). Snapshot 19,889 → upstream 101,885 bytes.

## Section-level delta

| Snapshot heading | Upstream heading | Change |
|---|---|---|
| `# PM4: Blizzard's server pathing files` (L1) | L1 | Title unchanged |
| `## Contents` (L25) | L25 | Expanded |
| `## Overview` (L40) | L45 | Expanded |
| `## Coordinates` (L53) | L58 | Expanded |
| `## Chunk order` (L67) | L72 | Expanded |
| `## Object navmesh` (L75) | L80 | Expanded |
| `### MSUR (32 bytes)` (L77) | L82 | Expanded |
| `### MSVT, MSVI` (L103) | L144 | Expanded |
| `### MSLK (20 bytes)` (L107) | L175 | Expanded |
| `### MSPV, MSPI` (L134) | L253 | Expanded |
| `### MSCN` (L138) | L260 | Expanded |
| `## Terrain: MPRR` (L149) | L306 | Expanded |
| `### Leaf types, against the ADT` (L174) | L331 | Expanded |
| `## Ground contacts: MPRL` (L203) | L411 | Expanded |
| `## Destructible buildings` (L226) | L472 | Expanded |
| `## MSHD` (L242) | L488 | Expanded with concrete rectangle hypothesis (see below) |
| `## How the data was generated` (L256) | L506 | Expanded from a short recipe to 7 numbered steps |
| — | `### Comparison sources and test objects` (L555) | **New** |
| — | `### Source faces and groups` (L630) | **New** |
| — | `### Removed floor` (L658) | **New** |
| — | `### Merging` (L787) | **New** |
| — | `### Cuts inside floors` (L864) | **New** |
| — | `### M2 floors` (L896) | **New** |
| — | `### Reference generator and chunk diff` (L1013) | **New** |
| — | `### Unlinked polygons` (L1038) | **New** |
| — | `### What it resembles` (L1045) | **New** |
| `## Community claims` (L288) | L1051 | Expanded verdict table |
| — | `### Community update of 2026-12 (parp-tools d0d86151, spec 304)` (L1070) | **New** — Titi has incorporated our Spec 304 findings |
| `## Open questions` (L307) | L1090 | Expanded to 16 numbered questions + answered-on-2026-12-05/06 notes |
| — | `## Checked in the editor (2026-12-05)` (L1134) | **New** — operator WowEdit walkthrough of `PM4-odd-cases.md` |
| `## Editor support` (L318) | L1153 | Expanded |

## Semantic deltas relevant to Spec 279 questions

These are **external claims from Titi**, not local receipts. They change what the next local tests should
target; none changes a status in the coverage-gap register without a local criterion→evidence receipt.

1. **Q02 (MSHD) — hypothesis sharpened.** Upstream L490–504: `[u32 a, u32 b, u32 c, 0×5]`, last five zero in
   502/502; a/c ≤ 534 = ceil(tile size); b = 1 on tiles with no surfaces, up to 3285 otherwise. a/c follow the
   object geometry's extent (r = 0.72 against MSVT span along the matching stored axis — a: stored y, c: stored
   x — median +28 yd margin, clamped to 534). **Values are often shared by neighbouring tiles**: a/c behave as
   the overlap of a shared multi-tile rectangle with the tile, b constant over the group. Concrete groups
   (transcribed from fetched L499–501): `(31,38)–(31,42)` a = 209, b = 974, c = 376/534/534/534/440;
   `(30,38)` b = 974, a = 534; `(27–29,49–50)` b = 3285. b recurs on far-apart tiles (249 on 24_20, 24_35,
   26_51, 42_49), so b is not a region id. Not explained (|r| < 0.3) by MSUR/MSLK/MSVT/leaf counts, geometry/
   MPRL spans, ADT height range, MH2O extents, terrain connected regions or MODF objects. This matches the
   rank-2 test's positive controls and adds the r = 0.72 MSVT-span arm and the "tiles without geometry"
   counterexample.
   **Correction 2026-12-06:** an earlier paraphrase here read `a = 209/534/534/534/440`, conflating `a` and
   `c`; the fetched authority L499 has `a = 209` constant and the varying series in `c`. The Q02 probe
   ([`phase-2g-mshd-rectangle-2026-12-06.md`](phase-2g-mshd-rectangle-2026-12-06.md)) transcribed expectations
   from the fetched text and reproduces all three groups bit-exactly. Axis note: "a: stored y, c: stored x"
   maps `a` to the filename's **first** number and `c` to the second (per `Pm4CoordinateService`); a reversed
   run produced a false negative and is not the receipted result.
2. **Q19 (adjacency component) — premise retracted.** Upstream L1087: "34.4% unlinked MSLK retracted". The
   34.4% figure that motivated Q19 is withdrawn by the community; the local register already notes it is not
   reproduced (674,453/1,273,335 = 53.0%). Q19's next test should be reframed as a metric-definition correction
   plus one-way-link classification, not as a search for a missing 34.4% population.
3. **Q11 (MPRL._0x14) — upstream confirms our local resolution.** L1062/L1079: polygon edge index, −1 inside;
   L1077 resolves the 76,463 "anomaly M1" blocks as liquid leaves with e2 = liquid height in quarter yards
   (239 = 59.75 yd on 22_18), and 3,171,410 + 76,463 = 3,247,873 leaf count. Consistent with the local
   `phase-2e-mprl-0x14-2026-12-06.md` and `phase-2d-mprr-adaptive-quadtree-2026-12-05.md` receipts.
4. **Q03 (MSUR classes) — 0x10..0x15 "height strata" refuted.** L1057/L1084: these are flag bits (WMO, outdoor,
   not placed by the ADT), not height strata. Class 20/21 are bit-0x04 floors under WMO liquid (L1147, L1150).
5. **Q05 (MSUR._0x1c) — confirmed as placement Z.** L1056: WMO MODF height; 0 for M2s. L1086: matching against
   the tile and its 8 neighbours gives 1057/1061 objects; the 4 unmatched are bit-0x04 floors whose 0x1c is a
   WMO liquid height. This supplies the equal-height/scaled counterexample set Q05 asks for, but as an external
   claim only.
6. **Q06 (MSLK._0x04) — refuted as object group id.** L1059/L1080: connection id; MPRL._0x04 is an MSUR index
   (always < len(MSUR), the point on/over that polygon). Consistent with local refutation.
7. **Q10 (MSCN contour) — refuted.** L1064: centroids + portal points, not navmesh boundary contour. L1099–1101
   narrows the residual to cut-piece centroids and 10–28 yd outliers; the common 0.1–0.26 yd shift is solved by
   the triangle routine's 0.33333.
8. **Q13/Q14 (destructibles) — decoded externally.** L1066: MDBH/MDBI/MDBF/MDOS/MDSF confirmed and decoded
   (uniqueIds, states, surface sets); 00_00 holds phasing/destructible data.
9. **Q12 (MPRR) — partly confirmed.** L1065: 16-byte-node quadtree over the terrain grid, leaves own MPRL
   ranges; the "sentinel" is a leaf's 0xFFFF liquid field. Consistent with local resolution.
10. **Q07 (MSLK flags) — geometry rules supplied.** L1082/L1083: bit 3 (0x08) = target ~1 yd higher; bit 4
    (0x10) = local WMO-only (counts identical), meaning still open. L1095–1096: flags follow geometry 99.5%;
    offset, overlap, step, nearest candidate and mesh topology do not decide which candidates become links.
11. **Q15 (authored editor nodes) — operator walkthrough now recorded.** L1134–1152: operator went through
    `docs/PM4-odd-cases.md` in WowEdit; categories and results tabulated. This is operator evidence, not a local
    receipt; T023 remains operator-owned.
12. **New generation detail (L506–553).** 7-step recipe: WMO floors (collidable/walkable faces, normal z ≥
    cos 53° = 0.601815, remove covered/solid/step-group floors, cut at walls/2 yd under sloping faces/tile
    border, merge to convex ≤10 corners in WMO triangle order); M2 floors (MDDF, 1 yd² triangle filter, cut by
    own merged floor planes, clip to tile, 0.2 mm convexity limit, cut pieces pushed to front); plane (Newell
    normal, d through vertex 0); adjacency (flag-1 full share, portals on partly shared/stepped edges, 2-yard
    quads, steps ≤1.95 yd, connection ids first-use order); graph points (centroids then portal centres in
    connection-id order); terrain (1.04-yard cells, per-2×2-square steepness, MH2O, object cover 0x10/0x20,
    minimal quadtree per ADT chunk, 256 chunk nodes then subtree depth-first); contacts (MPRL per walkable leaf
    and reachable polygon, nearest leaf cell to MSCN, inside→centre else perpendicular foot on furthest-outside
    edge, height rules, depth-first leaves). Internal `.dat` height grid is the ADT's (129×129 outer + 128×128
    inner per tile, 4.1667 yd spacing, inches); MPRL interior points sit exactly on ADT triangles.
13. **Editor support (L1153–1160).** View > Display > Pathing (PM4) renders object floors by class, portals,
    cross-tile links, terrain cells draped on the loaded ADT and ground contacts; World > Pathing Tool toggles it.
    Files read from project folder or MPQs at `World\Maps\<map>\<map>_<x>_<y>.pm4`.

## Impact on the next bounded step

- **Q02 remains the best rank-2 target** and is now better specified: test the shared multi-tile rectangle with
  the concrete positive groups, the r = 0.72 MSVT-span arm, and the "tiles without geometry" (b = 1) arm.
- **Q19 should be reframed** as a metric-definition correction + one-way-link classification; the 34.4% premise
  is retracted upstream.
- **Q11, Q12, Q06, Q10, Q13/Q14** external claims align with or are consistent with local receipts; no status
  change without a local receipt.
- **Q03, Q05, Q07** gain concrete external hypotheses that can be converted into local discriminating tests.

## Write containment

Created: this evidence file. Temporary fetch/diff artifacts under `wow-viewer/output/tmp/` are untracked working
files. No existing file was modified, staged or committed. Pre-existing dirty files (`wow-viewer/imgui.ini`,
`.gitignore`, Spec 305 research/spec/receipt, `HybridTerrainHeightResolver.cs`) were left untouched.
