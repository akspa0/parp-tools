# Active Context — wow-viewer

**Updated 2026-12-17.** Registry: [`specs/STATUS.md`](../specs/STATUS.md). Release `v0.7.1` (`v0.7.2` prepared, awaiting tag/push). Full pre-compression detail: [`archive/2026-12-17-pre-compression-active-context.md`](archive/2026-12-17-pre-compression-active-context.md).

## Live state

- **Data-harvesting cleanup Epics 320–323 — all agent work + operator runs PASSED.** 320: one MPQ reader (`MpqArchiveCatalog`/`IArchiveCatalog`), T011 byte-equality 1/1. 321: whole-map native paint dump, native-vs-native matcher, all dumps passed (3.0.1 Northrend 736/0, 0.5.3 all maps 1872/0, dev 466/0); T006 parse verify 736/736 + 1872/1872; T011 same-coordinate preference (dev `2_0` → Azeroth `2_0`); T012 `inspect development-direct-remix` (client MPQ + native PAINT1, no zarr fine read); **full 736-tile Northrend map built** at `output/exports/northrend-direct/` (736 ADTs, WDT 736 tiles, WDL, manifest 189,152 rows, `adt validate` 736/736, two-run byte-identical). 322: `LkAdtWriter` byte-preserving mode, T012 6/6, T013 `adt validate` 1225/1225. 323: single D316→zarr path, T006 end-to-end passed (1555 written, verify `ok:true`). Guard: `MpqReaderConsolidationTests` 3/3.
- **Automation scripts:** [`scripts/verify-all.ps1`](../scripts/verify-all.ps1) (agent gates: build, focused C#, pytest, ruff) and [`scripts/run-operator-runs.ps1`](../scripts/run-operator-runs.ps1) (operator MPQ reads, writes receipts). Receipt: [`specs/323-.../evidence/verify-all-2026-12-17.md`](../specs/323-epic-harvest-path-consolidation/evidence/verify-all-2026-12-17.md).
- **Spec 319 A6 paint-region matcher:** same-coordinate preference added (dev `2_0` → Azeroth `2_0`, not `31_49`); 98 pytest, ruff clean. Evidence: [`specs/321-.../evidence/native-match.md`](../specs/321-epic-native-client-signal-path/evidence/native-match.md).
- **Disk:** ~137 GB freed 2026-12-17; only `output/zarr/donor-archive/` kept as zarr store; `output/exports/development-rebuild/` kept.

## Next bounded action

Epic 321 T013 (bounded real-client direct-remix run + `adt validate`) and T014 (viewer smoke) are operator-owned. Viewer smoke for Epic 320 T013 and 322 T014 also remains.

## Proof owner

Operator owns all live viewer smoke, screenshots, FPS/audio, release ZIP/tag pushes, training/GPU, broad harvests, long captures, real-client proof. Builds and unit tests are not runtime proof (§9.2).

## Gaps

- No live visual confirmation for PM4 Terrain, WL* weld editing, v0.7.0 UI refactor, or the 320–322 viewer smoke.
- Release ZIP must contain `data/population/{0.5.3,3.3.5a}/dialogue_flavor.json`.
- Pre-alpha Northrend paint (dev `15_34`/`16_34`/`17_34`/`48_24`/`53_41`) has no distinctive donor yet.

## Constraints

Preserve working format readers and `AlphaWdtWriter`; Spec Kit first; `[x]` needs a §9.2 receipt; no new `WorldScene`/`ViewerApp` members; no file above ~2,000 lines; data tooling is C# (Python only for ML under `data-harvester/`); client roots are runtime config, never hardcoded; never route work to Terra; default sub-agent model `deepseek/deepseek-v4.1-flash-1017` via OpenRouter; Titi's PM4 doc is the naming authority. Worktree: `imgui.ini` is a pre-existing dirty change — leave it.
