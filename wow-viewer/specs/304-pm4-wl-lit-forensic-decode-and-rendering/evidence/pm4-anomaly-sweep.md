# PM4 Anomaly Sweep — Data That Does Not Match Other Data

**Date:** 2026-12-05
**Command:** `dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect -c Debug -- phase0-forensic --pm4-dir wow-viewer/test_data/development/World/Maps/development --anomaly-sweep --output <evidence>/anomaly-sweep.json`
**Machine-readable output:** [`anomaly-sweep.json`](anomaly-sweep.json)

## 1. Files changed

| Path | Change |
|---|---|
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Pm4AnomalySweep.cs` | NEW — read-only anomaly sweep (chunk inventory, empty files, cross-tile links, MDOS semantics, placement-Z vs ADT) |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Phase0ForensicCommandSupport.cs` | Added `--anomaly-sweep` option and report printer |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/anomaly-sweep.json` | NEW — full JSON metrics |

## 2. Verification

- `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug` — exit 0, 0 errors.
- Full sweep over `616` PM4 files — exit 0, JSON written.

## 3. Findings

### 3.1 Chunk inventory — nothing skipped

All `502` structured files contain exactly the 16 known chunk signatures (`MVER`, `MPRL`, `MPRR`, `MDBH`, `MDBI`, `MDBF`, `MSHD`, `MSPV`, `MSPI`, `MSCN`, `MSLK`, `MSVT`, `MSVI`, `MSUR`, `MDOS`, `MDSF`). **0 unknown chunks, 0 parse diagnostics.** No data is being skipped by the reader.

### 3.2 Empty files

- `114 / 616` files are zero-byte (no chunks at all).
- `140 / 502` structured files have `MSHD.Field04 == 1` (empty-stub region marker). These carry all 16 chunks but no surfaces.
- The two populations overlap but are not identical: zero-byte files have no `MSHD` at all.

### 3.3 Cross-tile MSLK links

- `15,773` cross-tile links (target tile differs from source).
- `1,114` target a tile with **no PM4 file on disk** (7.1%) — top missing targets: `29_47` (158), `35_40` (115), `55_23` (82), `47_15` (58), `24_52` (48), `34_42` (48).
- `0` target files that exist but have no `MSUR` (no empty-target links).
- `0` out-of-range `RefIndex` into an existing target tile.
- `14,356 / 15,773` (91.0%) have a reciprocal link back from the target tile to the owning source `MSUR` index. The remaining `1,417` are one-way; the external research reports ~95% reciprocity on a different corpus.

**Conclusion:** cross-tile links are structurally sound; the only real gap is `1,114` links to tiles absent from this corpus. These are expected when the map's PM4 set is incomplete, not a decode error.

### 3.4 Destructible buildings — MDOS field misread by legacy audit

The legacy `pm4 audit-directory` reports `MDOS.buildingIndex→MDBH: total=25 invalid=24`. The sweep shows why:

- `24 / 24` non-empty `MDOS` entries have `word0` equal to an `MDBI` value (the building's `MODF` **uniqueId**).
- `0 / 24` have `word0 < MDBH.DestructibleBuildingCount` (10).

So `MDOS.word0` is a **uniqueId**, not an index into `MDBH`. The legacy audit's "invalid" count is a field-semantics error, not corrupt data. This confirms the operator-supplied research (`MDOS = (u32 MODF uniqueId, u32 state)`).

### 3.5 MSUR placement-Z vs ADT placements

- `381` tiles have at least one companion ADT (`_obj0` or root) in the tile or one of the 8 neighbours.
- `271,603` non-zero `MSUR._0x1C` values checked against all placements in the 9-tile neighbourhood.
- `230,280` (84.8%) match a placement Z within `0.001` yd.
- `41,323` (15.2%) have **no matching placement** in the tile or its 8 neighbours.

The unmatched population is consistent with the external research's note that the companion ADTs are **newer than the PM4 bake** — objects moved or removed since the PM4 was generated. Example: `development_00_01.pm4` has surfaces at `z=40.398` with no placement. This is a genuine cross-data mismatch, not a decode failure; it marks tiles where PM4 reconstruction cannot be validated against current ADT placements.

### 3.6 MPRR liquid leaves vs companion MH2O

- `92,000` liquid leaves across `109` tiles (type byte `0x03` bit `0x08`).
- `79 / 109` tiles have at least one `MH2O` layer in the companion root ADT.
- `30 / 109` tiles have liquid leaves but **no MH2O at all** — a genuine cross-data mismatch, matching
  the operator-supplied odd-case catalogue ("liquid cells with no MH2O under them", e.g. tiles
  `17_51`, `23_17`, `23_18`, `26_34`, `34_25`, `36_24`, `43_25`, `43_42`, `47_38`, `47_39`).
- This is consistent with the ADTs being newer than the PM4 bake: water was removed or the PM4
  liquid classification reflects a bake-time water surface no longer present in the current ADT.

### 3.7 MPRL contact heights vs MCVT terrain

Already measured in the corpus (documented in `pm4-pd4-draft.md` §3.5): MPRL height has median error
`0.202` yd against terrain beneath the object footprint, 80.8% within 1 yd, versus 5.267 yd median
for object placement Z. No new probe was needed; the existing measurement stands.
- Operator idea (recorded, not implemented): overlay WL\* files from **donor maps** so missing development-map water can be regenerated without copying files into the main map folder.

## 4. Verdict

No skipped or unparsed data was found inside PM4 files. All mismatches are either **field-semantics errors in legacy audits** (MDOS), **expected incomplete-corpus links** (cross-tile to absent tiles), or **genuine cross-build drift** (placement-Z unmatched). The two remaining ADT cross-checks are queued as follow-ups.
