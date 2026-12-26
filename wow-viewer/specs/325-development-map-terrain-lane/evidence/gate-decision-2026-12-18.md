# Gate Decision Receipt (Spec 325 T009 / T011 / T012 / T013)

Measured 2026-12-26 (receipt filename retains the Spec 325 task date).

> **Reopened 2026-12-26 (operator directive):** the original `fail_no_training` below used the
> hand-crafted `MinimapShadowStripper` (held-out r = 0.3259). The trained Stage 2 decomposer
> (`stage2-real-v1/best.pt`) reaches held-out r = **0.4804** (median 0.5539, 26.6% ≥ 0.7) zero-shot
> on the same 218 held-out tiles, and synthetic controls recover the known baked hillshade at
> r = 0.8828 (with DXT1). Target-domain fine-tuning is now justified; training is operator-owned.
> See [synthesis-backwards-2026-12-26.md](synthesis-backwards-2026-12-26.md).

## Gate (FR-005 / US3)

- Gate: held-out r ≥ 0.7 on the alpha-decoupled shadow signal vs true hillshade (or height), raw or high-pass.
- Measured held-out best: **`shadow_vs_shade_raw` r = 0.3259** (218 held-out tiles; calibration 55 tiles; best light az 225° / el 45°).
- Controls: shuffled `−0.0090`, wrong-tile `+0.0091`.
- **Decision: FAIL — no training.** `gate_decision` from `output/tmp/v325-ceiling-2026-12-26.json`: `{"gate": 0.7, "best_metric": "shadow_vs_shade_raw", "held_out_r": 0.32590886617838827, "passed": false, "decision": "fail_no_training"}`.
- Per US3 AC2 / T011: the development map's terrain is the **Museum base + the 1,337-tile Spec 317 rebuild**; the 1,144 WDT-indexed slots without an original root ADT are not recoverable from the minimap. T010 is not executed (gated on pass).

## Client data from MPQs, never a datastore (US4 / T012 / T013)

- [`ExtractMinimapTilesCommand.cs`](../../../tools/converter/WowViewer.Tool.Converter/ExtractMinimapTilesCommand.cs:29) constructs `MpqArchiveCatalog`, loads the client root, and calls `Md5TranslateResolver.TryLoad` (line 51) before resolving `Textures/Minimap/.../*.blp` through the catalog; it writes only PNGs to `--output-dir`.
- [`Md5TranslateResolver.cs`](../../../src/core/WowViewer.Core.IO/Files/Md5TranslateResolver.cs:108) indexes `md5translate.txt` / `md5translate.trs` across MPQ layers; [`LayeredMd5Translate.cs`](../../../tools/minimap-lab/WowViewer.Tool.MinimapLab/LayeredMd5Translate.cs:171) covers the minimap TRS paths.
- Existing 2026-12-18 operator run on 3.0.1.8303 Northrend: `md5translate.trs` 60,074 entries, **736/736** minimap tiles extracted (recorded in [`progress.md`](../../../memory-bank/progress.md:9)). No new MPQ harvest was run in this slice.
- No zarr/v60 store was created by this lane: the measurement reads only loose `original_development` files and writes one JSON result under `wow-viewer/output/tmp/`.

## Criterion → evidence

| Criterion | Evidence | Result |
|---|---|---|
| SC-002 / FR-005 gate recorded with measured held-out r | `0.3259 < 0.7`, `fail_no_training` above | PASS |
| SC-004 / T011 fail recorded, no training run | this file; no checkpoint or training command executed | PASS |
| SC-003 / FR-002 / FR-003 no datastore, MPQ path confirmed | code citations + 736/736 2026-12-18 run; no zarr/v60 write | PASS |
