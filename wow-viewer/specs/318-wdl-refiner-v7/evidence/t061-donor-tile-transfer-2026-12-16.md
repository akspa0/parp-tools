# T061 — whole-tile donor terrain transfer from the 3.0.1 builds (2026-12-16)

**Operator directive (2026-12-16)**: use the **3.0.1 builds** as the donor ADT source, not 3.3.5.
The minimap match (T060/T062) identified the donor tile coordinates; those coordinates are
build-independent, so the terrain transfer reads the donor ADT from the 3.0.1 clients at the
matched coordinates.

## Route decision — byte-exact copy, no Z fit

Probes before implementation ([`v318_t061_wdl_crosscheck.py`](../../../data-harvester/scripts/v318_t061_wdl_crosscheck.py),
[`v318_t061_wdl_shape_probe.py`](../../../data-harvester/scripts/v318_t061_wdl_shape_probe.py)):

- The dev WDL at the matched blank tiles does **not** match the donor WDL (raw MAE 20–768 yd;
  80 of 266 blank tiles have NaN WDL in the pairing ledger, 14 flat, 172 shaped). The WDL was
  **not** copied with the terrain — consistent with the operator's standing finding that the WDL
  is a low-res index and unreliable.
- Where the dev WDL *is* shaped and comparable (110 tiles), 9 have shape-MAE ≈ 0 with offset ≈ 0
  (e.g. 34_44 → Northrend 27_25, 35_44 → Northrend 28_25, 63_0 → Azeroth 30_50, 16_38 → Azeroth
  31_49) — double proof (minimap + WDL) that the tile is a whole-tile copy in the donor's own
  Z frame.
- Therefore the faithful restoration is a **byte-exact copy of the donor ADT** (LK v18 in the
  3.0.1 builds, same format as the target). No Z anchoring, no rewriting: any rewrite would
  fabricate terrain the evidence does not determine.

## What was built

| File | Change |
|---|---|
| `data-harvester/scripts/v318_donor_transfer_plan.py` | Builds `transfer-plan.json`: rank-1 minimap matches (corr ≥ 0.8) ∩ pairing-fixed blanks, with per-tile donor map/tile, corr, offset, dev-WDL state and 3.0.1 zarr donor-WDL evidence. |
| `tools/inspect/WowViewer.Tool.Inspect/DevelopmentDonorTileTransferSupport.cs` | New verb `development-donor-tile-transfer --client-root <r1,r2,...> --plan <json> --out <dir> [--base <dir>] [--tiles x_y,...]`: reads the donor ADT from the 3.0.1 client MPQs via `NativeMpqService` (roots tried in order; plain + swapped tile-name candidates), byte-copies it to `development_<x>_<y>.adt`, copies `development.wdt`/`development.wdl` from the base, writes provenance CSV (donor SHA-256 per tile) + summary JSON. |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | Dispatch case `development-donor-tile-transfer`. |

## Results (full plan run)

- Plan: **266 blank tiles** across 29 donor maps (60 of the 326 rank-1 matches are real-terrain
  and are never overwritten).
- **Transferred 192/266**; 74 skipped with named reasons:
  - 30 tiles whose donor is the **0.5.3 zarr revision** (`Azeroth@01M9Q6PN` ×9, `Kalimdor@01M9Q6PN`
    ×19, `Kalidar@01M9Q6PN` ×2) — the match was against the 0.5.3 zarr minimap, and 3.0.1 terrain
    at those coordinates is not verified identical, so they are not transferred from 3.0.1.
  - 44 tiles whose donor map is **absent from all three 3.0.1 builds**: `Azjol_LowerCity` ×30,
    `ChamberofAspectsRed` ×12, `HallsOfReflection` ×2 (3.3+ content).
- `adt validate` on the 192 transferred ADTs: **192 passed / 0 failed** (256 MCNK each).
- Two-run determinism: run1 vs run2 SHA-256 over all 192 ADTs — **0 differing**.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `dotnet build WowViewer.Tool.Inspect.csproj -c Debug` | 0 | 0 errors |
| `v318_donor_transfer_plan.py ... --out ../output/tmp/v318/donor-transfer/transfer-plan.json` | 0 | 266 rows / 29 donor maps |
| `development-donor-tile-transfer --client-root <8303,8334,8391> --plan ... --out .../run1` | 1 | 192 transferred / 74 donor-adt-missing / 0 errors (exit 1 is the named skips) |
| `adt validate --input-dir .../run1` | 0 | 192 passed / 0 failed |
| `development-donor-tile-transfer ... --out .../run2` + SHA-256 compare | 0 | 192/192 identical |
| `uv run ruff check scripts/v318_donor_transfer_plan.py scripts/v318_t061_*.py` | 0 | clean |

Outputs: `output/tmp/v318/donor-transfer/{transfer-plan.json,run1,run2}`
(provenance CSV + summary JSON in each run dir).

## T063 operator verdict + diagnostics (2026-12-16, addendum)

Operator viewer feedback on the 192-tile run: "objects are not transferred, sometimes it's right,
and sometimes it's wrong, sometimes it matches tiles right, but not all the tiles next to each
other, which is odd. it's not terrible, though."

Diagnostics ([`v318_t063_transfer_diagnostic.py`](../../../data-harvester/scripts/v318_t063_transfer_diagnostic.py),
[`v318_t063_adt_objects_probe.py`](../../../data-harvester/scripts/v318_t063_adt_objects_probe.py),
[`v318_t063_repeat_probe.py`](../../../data-harvester/scripts/v318_t063_repeat_probe.py)):

1. **Objects ARE in the transferred files.** Direct chunk walk of the 192 ADTs: 117 carry MDDF
   (36,318 doodad placements), 80 carry MODF (339 world-model placements), 63 carry neither. The
   zarr `mddf`/`modf` signals read 0 for all 192 donors — a zarr signal gap, not ground truth.
   Objects not *rendering* in the viewer is therefore an asset-resolution issue: the 3.0.1 donor
   ADTs reference WMO/M2 by path, and the client the viewer loads the dev map with must contain
   those 3.0.1-era assets. Not a transfer bug.
2. **The 32×32 matcher over-matches.** 30 donor tiles each attract multiple dev tiles whose dev
   minimaps are all distinct (bladesedgearena 31_19 ← 20 dev tiles; 32_20 ← 14; PVPLordaeron
   28_31 ← 9; ChamberOfAspectsBlack 32_27 ← 9). Generic donor tiles correlate ≥ 0.8 at 32×32 with
   lots of unrelated terrain — this is the "some tiles right, neighbours wrong" symptom.
3. **Full-resolution verification** ([`v318_t063_fullres_verify.py`](../../../data-harvester/scripts/v318_t063_fullres_verify.py)):
   recompute the correlation at 256×256 for all 266 candidates. Distribution: bulk 0.74–0.95
   (lookalikes), 39 tiles ≥ 0.95. Re-ran the transfer with the verified plan
   (`transfer-plan-verified.json`): **28/39 transferred** (11 skipped: Azjol_LowerCity ×8,
   ChamberofAspectsRed ×3 — donor maps absent from the 3.0.1 builds), `adt validate` 28/28 passed.
   Output: `output/tmp/v318/donor-transfer/run-verified/`.

The verified 28-tile set is the operator-review candidate; the 192-tile run is superseded for
review purposes (its extra tiles include the false positives diagnosed above).

## Honest limits

- The 74 skipped tiles need either the 0.5.3 donor route (zarr `height_257`-driven transfer, or
  reading 0.5.3 ADTs from the alpha client) or a 3.3.5/3.3+ donor source the operator approves.
- The transferred tiles are byte-exact donor ADTs; their minimaps already match (corr ≥ 0.8), but
  the **viewer verdict (T063)** is operator-owned and not yet given.
- The dev WDL still disagrees with the transferred terrain at most tiles (the WDL was never
  updated by the original authors); a WDL rewrite is a separate decision, not part of T061.
- No training, no depth regeneration, no viewer proof.
