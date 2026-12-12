# T030 — Operator G5 viewer proof checklist · 2026-12-12

**Spec:** 315 Donor Brush / Prefab Terrain Matcher. **Task:** T030 (operator handoff).
**Claim scope:** this document is a script for the operator. It claims no runtime, visual, FPS or
client proof. The proof is the operator's to make.

## Which output to open — and which not to

**Open:** `wow-viewer/output/exports/donor-brush-matcher/us2b-no-adt-transfer/`

These 10 tiles had **no base ADT at all** before the run. The terrain in them was created by the
donor transfer, so this is the only output that demonstrates matching recovering missing terrain.
Receipt: [`p5b-no-adt-transfer-2026-12-12.md`](p5b-no-adt-transfer-2026-12-12.md).

**Do not use as the headline proof:** `us2-transfer/`. All 8 of its tiles already had real
development ADTs, so it overwrote known-good terrain and demonstrates the writer, not the matching.
It remains valid as a writer/gate regression fixture.

## Expected shape of each tile

Measured from the output ADTs (`adt mcvt-dump`), blank baseline span = 0.000 yd:

| Tile | Height min (yd) | Height max (yd) | Span (yd) | Non-flat chunks / 256 | Chunks still blank |
|---|---:|---:|---:|---:|---:|
| `36_19` | −20.927 | 333.841 | 354.768 | 239 | 17 |
| `22_20` | 0.000 | 546.663 | 546.663 | 256 | 0 |
| `35_20` | −43.606 | 349.622 | 393.228 | 248 | 8 |
| `36_20` | −71.148 | 293.407 | 364.556 | 256 | 0 |
| `26_36` | 0.000 | 1086.218 | 1086.218 | 223 | 33 |
| `27_36` | 0.000 | 1188.212 | 1188.212 | 236 | 20 |
| `15_38` | −3.261 | 329.703 | 332.964 | 253 | 3 |
| `41_41` | −114.370 | 164.907 | 279.278 | 232 | 24 |
| `38_42` | −29.550 | 548.817 | 578.368 | 256 | 0 |
| `35_43` | 0.000 | 440.219 | 440.219 | 228 | 28 |

## Checklist

1. Open `us2b-no-adt-transfer/` as the `development` map in the viewer.
2. For each of the 10 tiles, confirm the terrain is continuous — no spikes, no `\` diagonal
   artifacts, no flat plateau where the table above says the span is hundreds of yards.
3. Check the adjacent pairs that exist in this set: `36_19`/`36_20`, `35_20`/`35_43`,
   `26_36`/`27_36`. Shared edges should meet without a cliff.
4. Check the three non-identity chunks for a visible mirror seam against their neighbours:
   `26_36` chunk (15,5) `flipx`; `27_36` chunk (3,3) `rot90`; `27_36` chunk (2,8) `flipx`.
5. Expect flat patches: 26 matches were withheld on edge conflict, so those chunks are flat 0.
   They will read as holes or flat patches. That is the honest result, not a defect to hide.
6. Record which tiles pass and which fail, with a screenshot per failing tile.

## Falsifiers — what would mean the claim is wrong

- A tile renders flat despite a non-zero span in the table → the writer or the viewer path is wrong.
- A visible cliff at a shared edge between two written chunks → the edge-conflict logic is
  insufficient.
- Any spike above 200 yd → regression of the Epic 311 ghost spike class
  ([`ghost-mcvt-spike-fix-2026-12-12.md`](../../311-epic-donor-map-corpus-regeneration/evidence/ghost-mcvt-spike-fix-2026-12-12.md)).

## Full-corpus run (operator-owned — not run here)

Two long steps. Grouping the full 1,496-tile ledger has **not** been run; only bounded sets were
grouped. Both commands are PowerShell 7 compatible.

```powershell
$inspect = "wow-viewer/tools/inspect/WowViewer.Tool.Inspect/bin/Debug/net10.0/WowViewer.Tool.Inspect.dll"
$root    = "wow-viewer/output/exports/donor-brush-matcher"

# 1. Group the full-corpus ledger (long: 382,976 rows)
dotnet $inspect brush-group `
  --ledger "$root/full-corpus-cell-v2/cell-matches.json" `
  --out    "$root/full-corpus-grouped"

# 2. Transfer only the no-ADT tiles (blank base generated where the ADT is absent)
dotnet $inspect brush-apply `
  --ledger "$root/full-corpus-grouped/cell-matches-grouped.json" `
  --base   "wow-viewer/test_data/original_development/World/Maps/development" `
  --out    "$root/us2b-full-no-adt" `
  --accept-all --z-scale --blank-missing
```

**Expected ceiling, not a prediction:** 19,187 unique matches across the 1,144 no-ADT tiles, of
which 5,602 are non-identity. The written count will be lower — edge conflicts, ambiguous rows and
flat rows are withheld. Do not expect 19,187.

**Caveat:** `--accept-all` is proof-only. A production run needs a review file
(`--accept <review-file.json>`), which is the operator's review step.

## Not claimed

No runtime, visual, FPS, audio or client proof is claimed by this checklist. Builds and unit tests
never prove viewer behaviour (§9.2).
