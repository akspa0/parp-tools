# Active Context — wow-viewer

**Updated 2026-12-17.** Registry: [`specs/STATUS.md`](../specs/STATUS.md). Release `v0.7.3` (prepared 2026-12-17, awaiting tag/push). Full pre-compression detail: [`archive/2026-12-17-pre-compression-active-context.md`](archive/2026-12-17-pre-compression-active-context.md).

## Live state

- **Spec 324 PM4 Slack, Window and MPRR-Z Audit — read-only probes landed 2026-12-17, corrected for the split-ADT companions.** Five new probes (`pm4 slack-field-audit`, `chunk-coverage`, `mprr-z`, `msur-window`, `mprr-terrain-signal`) + 19 focused tests over the authentic `test_data/original_development` corpus (616 PM4, 466 root ADTs, 333 `_tex0.adt`, 426 `_obj0.adt`). **Correction:** the development map is Cataclysm split-format — the root ADT carries MCVT/MCNR only; MCLY/MCAL live in `_tex0.adt` and MDDF/MODF in `_obj0.adt`; the probes now read the companions (72 `_tex0`, 297 `_obj0` parsed). **MPRR:** no terrain Z beyond the leaf liquid height (leaf-type correlations `0x19` 0.0049, `0x29` 0.0002, `0x20` 0 records; liquid height 0.0158); leaf types are classification only; MPRL Z − ADT terrain Z `medianAbs=24.7246` yd (reproduces Q20), MSUR placement Z − terrain `15.7929`, MODF placement Z − terrain `49.1558` (255 samples), MPRL Z − placement Z `3.1397`; MPRR steep vs MCNR `r=-0.0290`, vs terrain mesh `r=-0.0240`, vs minimap gradient `r=0.1771` (shuffled 0.0001, wrong-tile 0.0159); MPRR walkable vs `_tex0` MCAL/MCLY `r=-0.0133` (shuffled 0.0008, wrong-tile -0.0100, 6,340,608 samples); MPRR covered vs `_obj0` object placements `frac=0.0342` (shuffled 0.0473, wrong-tile 0.0236, 58,338 samples); MPRR steep 10.02% vs WDL steep 11.90% (delta −1.88 pp; MPRR higher on 176 tiles, WDL higher on 246). **Slack/window:** every constant field is constant; `uncovered=0` of 177,290,071 bytes; MSVI/MSLK windows back-to-back `517,783/517,783`, MSVT first-use `309/309`; MSHD shared rectangle holds `620/657` exact. [MPRR-Z receipt](../specs/324-pm4-slack-window-audit/evidence/mprr-z-2026-12-17.md) · [MPRR terrain-signal receipt](../specs/324-pm4-slack-window-audit/evidence/mprr-terrain-signal-2026-12-17.md) · [claim reconciliation](../specs/324-pm4-slack-window-audit/evidence/claim-reconciliation-2026-12-17.md)
- **Restoration target is `development`.** Use `test_data/original_development` as the base and C# reads from the original 3.0.1 Northrend MPQs for matched donor tiles. The 736-tile direct-remix export planned every donor back onto its own coordinates and repacked alpha incorrectly. Tile `40_16` passed validation while 150 of 284 overlays changed. The direct-remix output is historical diagnostic evidence. [Scope correction and proof](../specs/321-epic-native-client-signal-path/evidence/development-target-correction-2026-12-17.md)
- **Epic 321 T013 landed 2026-12-17.** `AlphaToLkConverter` now reads the native 1024×1024 alpha pack and `[cx, cy]` layer/hole indexing; new `inspect development-alpha-donor-transfer` staged 0.5.3.3368 Azeroth `29_52` → development `62_2` (SHA-256 `ae4b5633…9886`, `adt validate` 1/1, PAINT1 readback 0 layer/texture/mask diffs across 895 layers, 256 MCNK on target, 663 MDDF + 10 MODF rebased, base files unchanged). [T013 receipt](../specs/321-epic-native-client-signal-path/evidence/t013-alpha-transfer-2026-12-17.md)
- **Data tooling receipts.** Epic 320 consolidated the MPQ reader and passed T011 byte-equality 1/1. Epic 321 native paint dumps succeeded for 736 Northrend, 1,872 Alpha, and 466 development tiles. Epic 322 byte-preserving writer passed T012 6/6 and T013 structural validation 1,225/1,225. Epic 323 D316→zarr T006 wrote 1,555 frames with `ok:true`.
- **Automation scripts:** [`scripts/verify-all.ps1`](../scripts/verify-all.ps1) (agent gates: build, focused C#, pytest, ruff) and [`scripts/run-operator-runs.ps1`](../scripts/run-operator-runs.ps1) (operator MPQ reads, writes receipts). Receipt: [`specs/323-.../evidence/verify-all-2026-12-17.md`](../specs/323-epic-harvest-path-consolidation/evidence/verify-all-2026-12-17.md).
- **Spec 319 A6 paint-region matcher:** same-coordinate preference added (dev `2_0` → Azeroth `2_0`, not `31_49`); 98 pytest, ruff clean. Evidence: [`specs/321-.../evidence/native-match.md`](../specs/321-epic-native-client-signal-path/evidence/native-match.md).
- **Disk:** ~137 GB freed 2026-12-17; only `output/zarr/donor-archive/` kept as zarr store; `output/exports/development-rebuild/` kept.
- **PM4 deep dive (Spec 324):** Titi's PM4.md upstream delta 2026-12-17 recorded (1,504 insertions, 215 deletions; 330 → 1,619 lines). The doc now states terrain heights are not stored in PM4 (they are the ADT's), verifies the chunk order on 502/502 files and the MSVI/MSLK window layout on 309 files, and adds a large *Ruled out* register plus an 11-item *What is left* list. Spec 324 (slack/window/MPRR-Z audit) authored; plan/tasks queued. [Delta](../specs/279-decode-pm4-format/evidence/titi-upstream-delta-2026-12-17.md)

## Next bounded action

**Operator policy 2026-12-17:** donor replacement only for tiles the Spec 317 rebuild does not
cover. The rebuild output has 1,337 tiles; 159 WDT-indexed slots are uncovered, of which 135 have
neither an original root ADT nor a rebuild tile. `62_2` is covered by the rebuild, so the T013
staged tile is a diagnostic control only and must not be integrated. `development-alpha-donor-transfer`
now requires `--rebuild-root` and refuses covered targets. Next: pick a target from the 135 truly
missing tiles, qualify a donor, stage it with `--rebuild-root`, then T014 viewer acceptance.
[Coverage policy](../specs/321-epic-native-client-signal-path/evidence/rebuild-coverage-policy-2026-12-17.md) ·
[T013 receipt](../specs/321-epic-native-client-signal-path/evidence/t013-alpha-transfer-2026-12-17.md)

## Proof owner

Operator owns all live viewer smoke, screenshots, FPS/audio, release ZIP/tag pushes, training/GPU, broad harvests, long captures, real-client proof. Builds and unit tests are not runtime proof (§9.2).

## Gaps

- No live visual confirmation for PM4 Terrain, WL* weld editing, v0.7.0 UI refactor, or the 320–322 viewer smoke.
- Release ZIP must contain `data/population/{0.5.3,3.3.5a}/dialogue_flavor.json`.
- Pre-alpha Northrend paint (dev `15_34`/`16_34`/`17_34`/`48_24`/`53_41`) has no distinctive donor yet.

## Constraints

Preserve working format readers and `AlphaWdtWriter`; Spec Kit first; `[x]` needs a §9.2 receipt; no new `WorldScene`/`ViewerApp` members; no file above ~2,000 lines; data tooling is C# (Python only for ML under `data-harvester/`); client roots are runtime config, never hardcoded; never route work to Terra; default sub-agent model `deepseek/deepseek-v4.1-flash-1017` via OpenRouter; Titi's PM4 doc is the naming authority. Worktree: `imgui.ini` is a pre-existing dirty change — leave it.
