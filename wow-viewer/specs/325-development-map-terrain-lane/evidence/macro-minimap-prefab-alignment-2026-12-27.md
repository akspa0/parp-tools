# Macro Minimap Alignment — Development vs 3.0.1 Northrend (2026-12-27)

**Question:** where does the 3.0.1 Northrend minimap obviously fit into the development minimap at macro (multi-tile, non-tile-aligned) scale?

**Data:** 2,252 `development_*.png` from `test_data/original_development/World/Textures/Minimap`; 736 `Northrend_*.png` extracted from the 3.0.1.8303 client MPQs via `converter extract-minimap-tiles` (`md5translate.trs` 60,074 entries, 736/736, swapped-name fallback 0) into `output/tmp/minimaps-301-northrend`.

**Method:** 64×64 tile mosaics at 24 px/tile (`output/tmp/mosaic-development-2026-12-27.png`, `mosaic-northrend_301-2026-12-27.png`), then masked pixel-level normalized cross-correlation (8 px/tile, FFT) of Northrend sub-windows over the development mosaic at arbitrary sub-tile offsets. Blank/flat tiles excluded; correlation computed only over jointly valid pixels.

## Top macro peaks (non-tile-aligned offsets)

| Window | r | Offset (dx, dy) tiles | Valid px | Overlay |
|---|---:|---|---:|---|
| 12×12 tiles | **0.540** | **(+2.38, +16.0)** | 2,682 | [`macro-peak-W96_dx2.38_dy16.0-2026-12-27.png`](../../../output/tmp/macro-peak-W96_dx2.38_dy16.0-2026-12-27.png) |
| 8×8 tiles | 0.664 | (+17.5, −20.0) | 1,277 | [`macro-peak-W64_dx17.5_dy-20.0-2026-12-27.png`](../../../output/tmp/macro-peak-W64_dx17.5_dy-20.0-2026-12-27.png) |
| 8×8 tiles | 0.665 | (−22.12, −12.12) | 612 | — |
| 6×6 tiles | 0.781 | (+12.75, −17.38) | 753 | — |
| 4×4 tiles | 0.847 | (+17.62, −20.12) | 352 | — |

**Visual confirmation:** at (+2.38, +16.0) the Northrend central snowy mountain range and southern green/brown zones visibly overlay the development snowy band around x=24..48, y=24..40 (including the developer-labeled "Lake Wintergrasp / Dragonblight" area). At (+17.5, −20.0) Northrend's southern snowy ridge overlays the development northern snowy band around x=32..48, y=8..16.

**Tile-level check:** 219 development tiles match a 3.0.1 Northrend tile at r ≥ 0.8, but **0 clusters of ≥3 adjacent development tiles share the same integer offset** — confirming the alignments are macro-scale and not aligned to tile boundaries (`output/tmp/macro-prefab-match-2026-12-27.json`).

**Proof boundary:** read-only minimap correlation and visual overlay. No ADT, WDL, or donor data was written; no matching criteria or regeneration procedure is fixed by this note.
