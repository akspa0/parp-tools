# Documentation Reality Audit — 2026-12-06

**Scope:** audit of `wow-viewer` documentation against current code, specs and §9.2 receipts.
**Audit phase:** read-only; no audited file was modified. **Remediation phase:** on operator request (2026-12-06), the `docs/wowdev-wiki/` findings were fixed in place; see [Remediation pass](#remediation-pass-operator-request-2026-12-06).

## Authority used

- [`specs/STATUS.md`](../specs/STATUS.md) — reconciled 2026-12-05; active registry and release line.
- [`memory-bank/activeContext.md`](../memory-bank/activeContext.md) and [`memory-bank/progress.md`](../memory-bank/progress.md) — current handoff and newest-first ledger.
- Spec 279 T022 receipt [`phase-2d-mprr-adaptive-quadtree-2026-12-05.md`](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md) and Spec 304 receipts (Phase 0/1/2/3/4D/4E) for PM4/WL* claims.
- Generated [`docs/WoWViewer/UI-REFERENCE.md`](../WoWViewer/UI-REFERENCE.md) for the UI-control count.
- Filesystem existence checks for referenced source paths.

## Method and exact commands

Document reads and searches used the `read_file` and `search_files` tools. Key search patterns:

- `512x512|512 x 512|flat grid|flat 512|uniform grid|1x1 grid` over `wow-viewer/**/*.md` — 21 hits.
- `MPRR` over `wow-viewer/**/*.md` — 249 hits.
- `\b(194|198)\b.*control|control.*\b(194|198)\b|registry entries` — 40 hits.
- `Phase 1|Phase 2|Phase 3|gated on|not yet implemented|still assigns|Known viewer gaps` over `wow-viewer/docs/**/*.md` — 58 hits.
- `^\*\*Status\*\*:.*(Planned|Specified|proposed|Proposed|No implementation|task generation next|draft|Draft)` over `wow-viewer/specs/**/spec.md` — 184 hits (active specs filtered against `STATUS.md`).

Shell commands (Windows `cmd.exe`, run from `i:/parp/parp-tools`):

| Command | Exit | Result |
|---|---:|---|
| `git status --short` | 0 | Baseline captured (9 pre-existing dirty/untracked paths; see Verification). |
| `findstr /R /C:"^| " wow-viewer\docs\WoWViewer\UI-REFERENCE.md \| find /C /V ""` | 0 | `236` table rows. |
| `for %F in ("wow-viewer\src\core\WowViewer.Core.IO\Liquids\WlFile.cs") do @if exist %F (echo EXISTS %F) else (echo MISSING %F)` | 0 | `MISSING` — deleted file still cited by two wiki docs. |
| `for %F in ("wow-viewer\specs\archived\237-adt-v26-terrain\evidence") do @if exist %F (echo EXISTS %F) else (echo MISSING %F)` | 0 | `EXISTS` — `dat-v26.wiki` provenance link is valid. |
| `for %F in (...) do @if exist ...` (multi-path form) | 1 | Failed: `cmd.exe` rejected the parenthesised list. Superseded by the chained `if exist ... &` form below. |
| `if exist "wow-viewer\src\core\WowViewer.Core.IO\Maps\WlFileReader.cs" (echo EXISTS ...) else (...) & if exist ...` | 0 | `WlFileReader.cs` exists; terminal streamed only the first result. Deletion is independently proven by the Spec 304 Phase 1 receipt. |

## Coverage

- **36 documents read in full:** 2 root (`README.md`, `CHANGELOG.md`), 3 `docs/` root (`README.md`, `CLI-TOOLS.md`, `DOCUMENTATION-STATUS.md`), 4 `docs/WoWViewer/`, 9 `docs/wowdev-wiki/`, 1 `docs/research/`, 16 active `memory-bank/` files (excluding `archive/`), plus `specs/STATUS.md`.
- **19 active spec `spec.md` headers** regex-scanned; Specs 279 and 286 read in detail.
- **Findings: 25 total — 14 High, 9 Med, 2 Low.**
- Clean (no actionable drift found): `docs/CLI-TOOLS.md`, `docs/DOCUMENTATION-STATUS.md`, `docs/wowdev-wiki/adt-v18-followups.md`, `alpha-draft.md`, `dat-draft.md`, `dat-v26.wiki`, `lit-draft.md`, all active `memory-bank/workstream-*.md` pointers, `pm4-restoration-epic.md`, `projectbrief.md`, `data-paths.md`, `coding_standards.md`.

## MPRR flat-grid claim — disposition

The known drift (MPRR described as a flat/uniform 512×512 classification grid) is **already corrected** in the audited sets: [`docs/research/pm4-format-reference.md:275-290`](../research/pm4-format-reference.md:275) (Addendum A), [`memory-bank/activeContext.md:11`](../memory-bank/activeContext.md:11) and [`memory-bank/progress.md:9`](../memory-bank/progress.md:9). A search for `flat grid|uniform grid|1x1 grid|flat 512` found no surviving flat-grid assertion in the audited docs — the only `uniform grid` hit is the refuted alternative A1 inside the receipt itself ([`phase-2d...md:16`](../../specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md:16)).

Residual MPRR drift is of a different kind and is registered below: the **refuted 4-byte `0xFFFF`-run framing** still presented as canonical in F-12/F-16, and the **refuted "0.6% extra-steep cells"** claim in F-17/F-18.

## Stale-claim register

| Doc path | Line(s) | Claim | Why stale/wrong | Authority | Severity | Recommended action |
|---|---|---|---|---|---|---|
| [README.md](../README.md:120) | 120 | UI reference has "194 controls" | Generated reference now reports **198**; Spec 304 added PM4 layer controls after v0.7.0. | `docs/WoWViewer/UI-REFERENCE.md:6`; `specs/304-pm4-wl-lit-forensic-decode-and-rendering/evidence/phase4e-independent-terrain-receipt.md:29` | High | fix |
| [docs/README.md](README.md:14) | 14 | "all 194 documented controls" | Same count drift; current generated count is 198. | `docs/WoWViewer/UI-REFERENCE.md:6`; `specs/304-.../evidence/phase4e-pm4-layer-toggles-receipt.md:40` (198 registry entries) | High | fix |
| [docs/WoWViewer/README.md](WoWViewer/README.md:21) | 21 | "lists all 194 controls" | Same count drift. | `docs/WoWViewer/UI-REFERENCE.md:6`; `specs/304-.../evidence/phase4e-scene-maintenance-receipt.md:24` | High | fix |
| [docs/WoWViewer/USERGUIDE.md](WoWViewer/USERGUIDE.md:118) | 118 | "all 194 documented controls" | Same count drift. | `docs/WoWViewer/UI-REFERENCE.md:6`; `specs/304-.../evidence/phase4e-independent-terrain-receipt.md:29` | High | fix |
| [docs/wowdev-wiki/README.md](wowdev-wiki/README.md:35) | 35 | Canonical WL* reader list includes `WowViewer.Core.IO/Liquids/WlFile.cs` | File was **deleted** in Spec 304 Phase 1; filesystem check returns MISSING. | `specs/304-.../evidence/phase1-core-receipt.md:17`; `memory-bank/progress.md:29` | High | fix |
| [docs/wowdev-wiki/wl-draft.md](wowdev-wiki/wl-draft.md:192) | 192 | "A duplicate IO model and converter ... still assigns one chunk via `Vertices[0]` and lacks round-trip tests — Spec 304 Phase 1 consolidates these" | Phase 1 landed 2026-12-05: duplicate deleted, `WlFileWriter` round-trips **70/70** byte-exactly. Describes removed code and pending work as open. | `specs/304-.../evidence/phase1-core-receipt.md:17,19,28`; `memory-bank/progress.md:29` | High | fix |
| [docs/wowdev-wiki/wl-draft.md](wowdev-wiki/wl-draft.md:196) | 196 | "Weld/Unweld editing (`WlEditService` + `WlOverlayWorkbench`) is Spec 304 Phase 3, gated on Phase 1 core consolidation" | Phase 1 **and** Phase 3 landed; weld/unweld editor shipped. | `specs/STATUS.md:47`; `memory-bank/progress.md:29` | High | fix |
| [docs/wowdev-wiki/wl-draft.md](wowdev-wiki/wl-draft.md:206) | 206 | "Interactive Weld/Unweld UI and binary write-back (Spec 304 Phase 3)" listed under Open questions | Shipped in Phase 3; no longer open. | `specs/STATUS.md:47`; `memory-bank/progress.md:29` | High | fix |
| [docs/wowdev-wiki/pm4-pd4-draft.md](wowdev-wiki/pm4-pd4-draft.md:247) | 247 | "Known viewer gaps: loose `.pd4` routing, wall-buffer separation, world-space centroid pins, and complete VBO fingerprint hashing are tracked by Spec 304 Phase 2" | Phase 2 landed; these were the fixes it delivered. | `specs/STATUS.md:47`; `memory-bank/progress.md:29` | High | fix |
| [docs/wowdev-wiki/pm4-data-relationships.md](wowdev-wiki/pm4-data-relationships.md:202) | 202 | "`0x04` Too steep — class 20 mean normal Z `0.590` vs `0.887` non-steep" | Refuted 2026-12-05: `0x04` is a **WMO liquid floor**; steepness is an MPRR cell classification. The same doc's line 135 already carries the correction. | `docs/wowdev-wiki/pm4-pd4-draft.md:59,69`; `memory-bank/progress.md:29` | High | fix |
| [docs/wowdev-wiki/pm4-data-relationships.md](wowdev-wiki/pm4-data-relationships.md:205) | 205 | "`0x14` = steep/roof, `0x15` = steep exterior" | Same refutation: classes 20/21 are unplaced WMO / WMO liquid floors. | `docs/wowdev-wiki/pm4-pd4-draft.md:59,69` | High | fix |
| [docs/architecture/pm4-chunk-semantics.md](../architecture/pm4-chunk-semantics.md:22) | 22 | MPRR is a "Spatial quadtree index (`4B` pairs)", "`4k+3` sentinel-delimited (`0xFFFF`)", "`(0, 768)` terminator in `43%` of runs" | Refuted framing: `0xFFFF` sits at word pair `[1]` of a 16-byte block; splitting on it fuses blocks. Real structure is 16-byte quadtree blocks with variable-size leaves. | `specs/304-.../spec.md:19`; `specs/304-.../research.md:30-41`; `specs/304-.../evidence/phase0-forensic-receipt.md:34` | High | fix |
| [specs/286-view-controls-userguide/spec.md](../../specs/286-view-controls-userguide/spec.md:7) | 7 | "Status: Planned (2026-10-22); task generation next. **No implementation or new screenshots claimed.**" | U0–U5 source, tests and prose landed; receipts exist. Header directly contradicts receipts. | `specs/STATUS.md:45`; `specs/286-.../evidence/u3-u4-u5-v070-receipt.md:34,48` | High | fix |
| [specs/304-pm4-wl-lit-forensic-decode-and-rendering/spec.md](../../specs/304-pm4-wl-lit-forensic-decode-and-rendering/spec.md:7) | 7 | "Status: Draft (Awaiting Operator Approval)" | Phases 0–3, 4D and 4E source work landed with receipts; only visual/LIT/UI gates remain. | `specs/STATUS.md:47`; `memory-bank/progress.md:27-29` | High | fix |
| [CHANGELOG.md](../CHANGELOG.md:31) | 31 | "Integrated help and an image guide follow in v0.6.1" | v0.6.1 never shipped; release line went v0.6.0 → v0.6.0.1 → v0.7.0 → v0.7.1. Unfulfilled forward promise. | `specs/STATUS.md:59`; `CHANGELOG.md:6-18` | Med | fix |
| [docs/research/pm4-format-reference.md](../research/pm4-format-reference.md:50) | 50, 260 | Chunk inventory and §3.12 present MPRR as "4 bytes / Quadtree index over `MPRL`" with no inline warning | Addendum A (lines 275-290) corrects this but says it "does not revise the 4-byte run claims above"; Spec 304 showed that framing is an artifact of splitting 16-byte blocks. A reader stopping at the table gets the refuted model. | `specs/304-.../research.md:30-41`; `specs/304-.../evidence/phase0-forensic-receipt.md:34` | Med | fix |
| [docs/wowdev-wiki/pm4-data-relationships.md](wowdev-wiki/pm4-data-relationships.md:284) | 284 | "MPRR types `0x19` / `0x29`; 0.6% extra-steep cells near cliffs" | The extra-steep list is now empty under the per-quadrant 53° rule. | `docs/wowdev-wiki/pm4-pd4-draft.md:168` | Med | fix |
| [docs/wowdev-wiki/pm4-pd4-draft.md](wowdev-wiki/pm4-pd4-draft.md:280) | 280 | "the 0.6% extra-steep cells" listed under Open questions | Same: resolved by the 2026-12-05 per-quadrant rule. | `docs/wowdev-wiki/pm4-pd4-draft.md:168` | Med | fix |
| [specs/275-asset-streaming-mpq-casc/spec.md](../../specs/275-asset-streaming-mpq-casc/spec.md:5) | 5 | "Status: Specified; awaiting phase implementation" | Phases 0/1/3/4/5 + CASC-2 landed. | `specs/STATUS.md:38` | Med | fix |
| [specs/273-client-ground-truth-renderer-performance/spec.md](../../specs/273-client-ground-truth-renderer-performance/spec.md:7) | 7 | "Status: Specified; awaiting phase implementation" | Partially shipped; lights/streaming committed, WMO culling quarantined. | `specs/STATUS.md:37` | Med | fix |
| [specs/283-v070-ui-presets-and-explore/spec.md](../../specs/283-v070-ui-presets-and-explore/spec.md:7) | 7 | "Status: Draft (operator-originated)" | v7 dual-dock shell landed; standalone Explore preset and visual proof remain. | `specs/STATUS.md:42` | Med | fix |
| [specs/279-decode-pm4-format/spec.md](../../specs/279-decode-pm4-format/spec.md:7) | 7 | "Status: Specified; first documentation/research phase authorized" | Phases 0–1 + 2A validated and T022 closed by receipt. | `specs/STATUS.md:40`; `specs/279-.../tasks.md:58-62`; `specs/279-.../evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md:1` | Med | fix |
| [specs/259-ground-effects-and-wmo-detail-doodads/spec.md](../../specs/259-ground-effects-and-wmo-detail-doodads/spec.md:5) | 5 | "Status: Proposed / Authoring" | G0/G1 landed; tint reverted; only evidence gates and AC-009 remain. | `specs/STATUS.md:32` | Med | fix |
| [memory-bank/systemPatterns.md](../memory-bank/systemPatterns.md:3) | 3 | "Last verified against code: 2026-09-23" | Verification date predates the 2026-12-05 reconciliation and the PM4/WL* changes; PM4 cache section not re-attested. | `specs/STATUS.md:3`; `memory-bank/progress.md:7-29` | Low | fix |
| [memory-bank/techContext.md](../memory-bank/techContext.md:3) | 3 | "Last verified ... 2026-09-23" | Same stale attestation date. | `specs/STATUS.md:3`; `memory-bank/progress.md:7-29` | Low | fix |

## Notes on excluded claims

- `CHANGELOG.md:14` and `docs/releases/v0.7.0.md:19` also say "194 controls". These are **historical release snapshots** and were correct at v0.7.0; they are not listed as drift.
- `docs/wowdev-wiki/README.md:27` cites `specs/archived/237-adt-v26-terrain/evidence/`; the path exists (verified), so it is not drift.
- Spec status headers marked "Draft" in archived specs are history, not authority, and were excluded.

## Remediation pass (operator request 2026-12-06)

The operator asked to update `docs/wowdev-wiki/` against the latest PM4 findings. The following register rows were fixed in place; all other rows remain open recommendations.

| Register row | File | Change |
|---|---|---|
| `docs/wowdev-wiki/README.md:35` | `wowdev-wiki/README.md` | Replaced deleted `Liquids/WlFile.cs` with canonical `WowViewer.Core/Maps/WlFile.cs` plus `Maps/WlFileWriter.cs`. |
| `docs/wowdev-wiki/wl-draft.md:192` | `wowdev-wiki/wl-draft.md` | Rewrote to state Phase 1 landed, duplicate deleted, 70/70 byte-exact round-trip. |
| `docs/wowdev-wiki/wl-draft.md:196` | `wowdev-wiki/wl-draft.md` | Weld/Unweld editing recorded as shipped in Phase 3. |
| `docs/wowdev-wiki/wl-draft.md:206` | `wowdev-wiki/wl-draft.md` | Removed from Open questions; replaced with operator visual proof gate T042. |
| `docs/wowdev-wiki/pm4-pd4-draft.md:247` | `wowdev-wiki/pm4-pd4-draft.md` | Viewer-gaps paragraph rewritten to reflect Phases 0–3/4D/4E landed and remaining gates. |
| `docs/wowdev-wiki/pm4-data-relationships.md:202` | `wowdev-wiki/pm4-data-relationships.md` | `0x04` corrected from "too steep" to WMO liquid floor. |
| `docs/wowdev-wiki/pm4-data-relationships.md:205` | `wowdev-wiki/pm4-data-relationships.md` | `0x14`/`0x15` corrected to unplaced WMO / WMO liquid floor. |
| `docs/wowdev-wiki/pm4-data-relationships.md:284` | `wowdev-wiki/pm4-data-relationships.md` | Extra-steep claim marked resolved by the 53° per-quadrant rule. |
| `docs/wowdev-wiki/pm4-pd4-draft.md:280` | `wowdev-wiki/pm4-pd4-draft.md` | Same resolution recorded in Open questions. |
| MPRR adaptive leaves | `wowdev-wiki/pm4-pd4-draft.md:3,§3.6` | Added Spec 279 T022 adaptive-leaf paragraph with receipt link; status line updated. |
| MPRR adaptive leaves | `wowdev-wiki/pm4-data-relationships.md:28,97,138,230,284` | Adaptive quadtree leaf sizes added; steepness threshold corrected to 0.6018 (53°). |
| MPRR adaptive leaves | `wowdev-wiki/wl-draft.md:134` | Added cross-reference to adaptive MPRR leaves. |

No other doc set was edited. No code, spec, task or memory-bank file was changed; nothing was staged.

## Verification

- `git status --short` **before** this slice showed 9 pre-existing paths: modified `docs/research/pm4-format-reference.md`, `imgui.ini`, `memory-bank/activeContext.md`, `memory-bank/progress.md`, `specs/279-decode-pm4-format/tasks.md`, `tools/inspect/WowViewer.Tool.Inspect/Program.cs`; untracked `specs/279-decode-pm4-format/evidence/mprr-leaf-shape-raw-2026-12-05.txt`, `specs/279-decode-pm4-format/evidence/phase-2d-mprr-adaptive-quadtree-2026-12-05.md`, `tools/inspect/WowViewer.Tool.Inspect/Pm4MprrLeafShapeSupport.cs`.
- `git status --short` **after** this slice shows those same 9 paths unchanged, plus 4 intentionally modified `docs/wowdev-wiki/` files (`README.md`, `pm4-data-relationships.md`, `pm4-pd4-draft.md`, `wl-draft.md`) and 1 new file (this report).
- No code, spec, task or memory-bank file was changed; nothing was staged.
