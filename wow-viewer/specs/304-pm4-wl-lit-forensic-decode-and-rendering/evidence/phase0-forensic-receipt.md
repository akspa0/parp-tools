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
| **Exp M2 (secondary)** — edge points within 0.6 cell of owning leaf | `0.09%` at 0-cell, `1.30%` at 1-cell margin | — | **INCONCLUSIVE** — tile-relative cell-frame offset not resolved by this probe; external Titi measurement (`~0.6` cell) cited, not re-proven here |
| **Exp L1** — MSLK flag-1 edge ordinal | `672,246/672,246` (`100.00%`) full-share links have both source-edge endpoints on the target polygon | — | **PASS** |
| **Exp L2** — non-reciprocal links | `0` under this probe's reciprocal definition (any back-link from target MSUR to source MSUR) | Random same-tile pair distance recorded | **NOT REPRODUCED** — Titi's `723` uses a stricter same-edge reciprocity definition; no contradiction, different metric |
| **Exp C1** — MSCN count identity | `309/309` files: `MSCN.Count == MSUR.Count + distinct(MSLK._0x04)` | — | **PASS** |
| **Exp C1 (secondary)** — portal XY centre | `447,759/824,318` (`54.32%`) within `0.01` yd | — | **PARTIAL** — portal-centre reconstruction needs follow-up; count identity is decisive |
| **Exp C2** — MSCN polygon points | `96.15%` within `1.0` yd of vertex-average centroid; `24.21%` within `0.02` yd | — | **PARTIAL** — Titi's `68%` exact uses area centroids; this probe used vertex average |
| **Exp S1** — MSUR `_0x1C` placement Z | Spearman `0.153` vs floor Z, shuffled `0.007`; `184,356` zero-height (M2 bucket) | Shuffled floor Z | **PASS** (signal above control) |
| **Exp S2** — class semantics | Class `20` mean normal Z `0.590` vs non-steep `0.887`; all `184,356` class-3 surfaces have zero height | — | **PASS** |
| **Exp P1** — MPRL `_0x14` edge ordinal | Nearest polygon edge equals recorded ordinal for `91.23%` of edge points; `48,887/48,887` interior points carry `0x3FFF` marker | Shuffled edge ordinal `17.07%` | **PASS** |
| **Exp H1** — MSHD fields | `502/502` `a,c <= 534`; `140` tiles with `b=1`; shared `b` values observed (`3262=13`, `974=13`, `3285=8`, `378=8`) | — | **PASS** (shape confirmed; meaning still open) |
| **Exp W1** — WL\* `Data[0..63]` weld slots | `29,598` valid links; `0` out-of-range neighbors; `0` out-of-range subIndices; `0` non-zero `Data[64..79]`; slots `12..15` map cleanly to `S/E/N/W` edges at `99.89–100%` geometric agreement; overall best-slot hit rate `57.64%` | Shuffled neighbour: `0.57%` overall, `<=0.83%` per slot | **PARTIAL** — strong signal (100× control) and clean edge slots, but the spec's `>=99%` overall threshold is **not met**; slots `0..11` need a corner/edge-slot model |

## 4. Operator-supplied external evidence (cited, not re-derived)

The operator supplied Titi's PM4 research on 2026-12-04 (`.secrets/from_Titi/PM4.md`, `PM4_ADT_pathing_creation.txt`, `PM4-odd-cases.md`). It resolves the framing used above: MPRR is a 16-byte quadtree with leaf type at `0x03` and quarter-yard liquid height at `0x04`; MPRL `0x04` is the touched MSUR polygon index and `0x14` its edge ordinal; MSCN is polygon centroids plus portal points; MSLK `0x04` is a dense connection id. Those claims are **external**, not attributed to `wowdev.wiki` or "the community" (`FR-037`).

## 5. Gate status

- `T001`–`T005` (probe implementation) and `T006` (execution + receipt) are complete with this receipt.
- **Phase 0 gate is PARTIALLY met.** M1, M2 range partition, L1, P1, C1 count identity, S1/S2, H1 and W1's edge slots are confirmed on real data. W1's `>=99%` overall threshold and the M2 containment frame are not yet satisfied.
- **Phase 1 (writer/editor code) remains blocked** pending operator review of the two partial criteria (`AGENTS.md §9.1`, `tasks.md` governance rules). No Phase 1 source was edited in this session.
