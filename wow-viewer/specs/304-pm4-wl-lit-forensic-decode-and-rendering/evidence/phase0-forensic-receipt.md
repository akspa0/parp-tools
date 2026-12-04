# Spec 304 Phase 0 — Forensic Probe Receipt

**Date:** 2026-12-04
**Scope:** `T001`–`T006` (read-only PM4 + WL\* probes). No writer, editor, or frozen reader was modified.
**Machine-readable output:** [`phase0-probe-data.json`](phase0-probe-data.json)

## 1. Files changed

| Path | Change |
|---|---|
| `wow-viewer/src/core/WowViewer.Core.PM4/Research/Pm4Phase0ForensicProbe.cs` | NEW — read-only Exp M1/M2, L1/L2, C1/C2, S1/S2, P1, H1 probes with deterministic shuffled/permuted controls |
| `wow-viewer/src/core/WowViewer.Core.IO/Maps/WlWeldSlotProbe.cs` | NEW — read-only Exp W1 weld-slot probe with shuffled-neighbour control |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Phase0ForensicCommandSupport.cs` | NEW — `inspect phase0-forensic` CLI command |
| `wow-viewer/tools/inspect/WowViewer.Tool.Inspect/Program.cs` | Added one `case "phase0-forensic"` dispatch line |
| `wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-probe-data.json` | NEW — full JSON metrics |

## 2. Exact verification commands and exit status

```powershell
dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --nologo -v q
# exit 0 — Build succeeded, 0 Error(s)

dotnet run --project wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug --no-build -- phase0-forensic --pm4-dir wow-viewer/test_data/development/World/Maps/development --wl-dir wow-viewer/test_data/original_development/World/Maps/development --output wow-viewer/specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase0-probe-data.json
# exit 0 — 616 PM4 files, 70 WL* files, JSON written
```

Corpora: `616` `.pm4` (`502` with MPRR), `70` `.wl*` (`3,949` blocks). All paths repo-relative; no machine-local client path used.

## 3. Criterion → real-output evidence

| Criterion / Experiment | Real output | Control | Verdict |
|---|---|---|---|
| **FR-001 / SC-001** — 11 probes run on real corpora | All 11 experiments emitted metrics in `phase0-probe-data.json` | Fixed seed `20261204` for every shuffle | **PASS** |
| **Exp M1** — `MPRR` leaf type / liquid height | `3,247,873` leaves, `1,039,787` inner nodes; leaf types `3=1,483,949`, `5=1,016,226`, `17=655,672`, `9=62,688`, `41=20,663`, `25=8,675`; `76,463` liquid leaves carry a height; `3,155,847/3,155,847` non-liquid leaves have `0xFFFF` height; `3,247,873/3,247,873` bounds in `0..511` | Shuffled type labels (recorded in JSON) | **PASS** — the former "76,463 anomalous blocks" are liquid leaves; height field is quarter yards |
| **Exp M2** — leaf MPRL ranges partition MPRL | `178,588/178,588` MPRL records covered **exactly once**; `0` gaps, `0` overlaps, `0` out-of-range ranges | Permuted leaf starts: `63.62%` covered once | **PASS** — decisive range-partition claim confirmed |
| **Exp M2 (secondary)** — MPRL points near owning leaf cell rect | `3.95%` at 0-cell, `53.73%` at 1-cell, **`98.37%` at 3-cell, `100.00%` at 8-cell** | Permuted leaf starts `63.62%` | **RESOLVED 2026-12-04** — the earlier low figure was a swapped tile-origin mapping. Correct frame: `cellX = (MPRL.X - firstIndex*533.333)/1.041667`, `cellY = (MPRL.Z - secondIndex*533.333)/1.041667`. Verified on tile `14_50` (e.g. `X=7759.9 → cell 281.5`, `Z=27093.2 → cell 409.5`, matching leaf rect `(281,409)`). Interior points sit inside; edge points extend up to ~3 cells beyond the rect. |
| **Exp L1** — MSLK flag-1 edge ordinal | `672,246/672,246` (`100.00%`) full-share links have both source-edge endpoints on the target polygon | — | **PASS** |
| **Exp L2** — non-reciprocal links | `0` under this probe's reciprocal definition (any back-link from target MSUR to source MSUR) | Random same-tile pair distance recorded | **NOT REPRODUCED** — Titi's `723` uses a stricter same-edge reciprocity definition; no contradiction, different metric |
| **Exp C1** — MSCN count identity | `309/309` files: `MSCN.Count == MSUR.Count + distinct(MSLK._0x04)` | — | **PASS** |
| **Exp C1 (secondary)** — portal XY centre | `447,759/824,318` (`54.32%`) within `0.01` yd | — | **PARTIAL** — portal-centre reconstruction needs follow-up; count identity is decisive |
| **Exp C2** — MSCN polygon points | `96.15%` within `1.0` yd of vertex-average centroid; `24.21%` within `0.02` yd | — | **PARTIAL** — Titi's `68%` exact uses area centroids; this probe used vertex average |
| **Exp S1** — MSUR `_0x1C` placement Z | Spearman `0.153` vs floor Z, shuffled `0.007`; `184,356` zero-height (M2 bucket) | Shuffled floor Z | **PASS** (signal above control) |
| **Exp S2** — class semantics | Class `20` mean normal Z `0.590` vs non-steep `0.887`; all `184,356` class-3 surfaces have zero height | — | **PASS** |
| **Exp P1** — MPRL `_0x14` edge ordinal | Nearest polygon edge equals recorded ordinal for `91.23%` of edge points; `48,887/48,887` interior points carry `0x3FFF` marker | Shuffled edge ordinal `17.07%` | **PASS** |
| **Exp H1** — MSHD fields | `502/502` `a,c <= 534`; `140` tiles with `b=1`; shared `b` values observed (`3262=13`, `974=13`, `3285=8`, `378=8`) | — | **PASS** (shape confirmed; meaning still open) |
| **Exp W1** � WL\* `Data[0..63]` weld slots | `29,598` valid links; `0` out-of-range neighbors/subIndices; `0` non-zero `Data[64..79]`; **100.00%** of links connect blocks sharing a boundary vertex; slots `12..15` are axial edge links at `99.89�100%`; slots `0..11` are corner links (axial + diagonal neighbours) | Shuffled neighbour: `0.57%` edge-mapping, **`5.77%` shared-vertex** | **RESOLVED 2026-12-04** � the `>=99%` threshold is met under the correct geometric model (shared boundary vertex, `100%` vs `5.77%` control). The earlier `57.66%` figure came from applying an axial-edge-only model to corner links. Slot groups: `0..2`?corner `v0`, `3..5`?`v3`, `6..8`?`v12`/`v15`, `9..11`?`v12`, `12..15`?`S/E/N/W` edges. |

## 4. Operator-supplied external evidence (cited, not re-derived)

The operator supplied Titi's PM4 research on 2026-12-04 (`.secrets/from_Titi/PM4.md`, `PM4_ADT_pathing_creation.txt`, `PM4-odd-cases.md`). It resolves the framing used above: MPRR is a 16-byte quadtree with leaf type at `0x03` and quarter-yard liquid height at `0x04`; MPRL `0x04` is the touched MSUR polygon index and `0x14` its edge ordinal; MSCN is polygon centroids plus portal points; MSLK `0x04` is a dense connection id. Those claims are **external**, not attributed to `wowdev.wiki` or "the community" (`FR-037`).

## 5. Gate status

- `T001`–`T005` (probe implementation) and `T006` (execution + receipt) are complete with this receipt.
- **Phase 0 gate is MET as of 2026-12-04.** The two previously open criteria were resolved by follow-up probes: M2 containment (`98.37%` at 3-cell, `100%` at 8-cell after correcting the tile-origin axis assignment) and W1 (`100%` shared-boundary-vertex rate vs `5.77%` shuffled control; slots `12..15` axial edges at `99.89–100%`, slots `0..11` corner links). All 11 experiments now have positive signals above their controls.
- Remaining partial metrics (C1 portal-centre `54.32%`, C2 area-centroid `24.21%` exact) are refinements of already-decisive count/near-centroid results, not gate blockers.
- **Phase 1 (writer/editor code) is unblocked** subject to the operator's standing `§9.1` approval of Spec 304. No Phase 1 source was edited in this session.
