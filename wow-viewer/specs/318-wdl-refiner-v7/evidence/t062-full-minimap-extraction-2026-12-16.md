# T062 — Full 3.3.5 minimap extraction + expanded donor match (2026-12-16)

**Task**: extract the full 3.3.5 minimap set for **all** maps from the client MPQs
(`extract-minimap-tiles`), re-run the tile-level matcher, re-render the atlas + lineage report.

## What was done

1. **Full extraction** — `WowViewer.Tool.Converter extract-minimap-tiles` run for all 106 maps
   discovered by `dataset-list-maps` in the 3.3.5 client
   (`H:\CLIENTS\WoW335\3.X_Retail_Windows_enUS_3.3.5.12340\World of Warcraft`). Output:
   `output/tmp/v318/minimaps-335-full/<Map>/<Map>_<x>_<y>.png` (256×256 PNGs, per-map
   `extract-summary.txt` log). **57 maps produced PNGs, 5,286 tiles total** (Azeroth 687,
   Northrend 1,131, Kalimdor 988, Expansion01 800, plus 53 dungeon/PVP/test maps). Swapped-name
   fallbacks: EmeraldDream 34, IcecrownCitadel 8, Ulduar80 9, Sunwell5ManFix 5, NorthrendBG 1,
   UlduarRaid 1 (counted on the summary line, per the command's tile-order rule).
2. **Re-match** — `scripts/v318_minimap_donor_match.py` with all 57 donor dirs + the 0.5.3 zarr
   `minimap_rgb` donors (rev `01M9Q6PN7KG4SZ52Q2EQY2XEXE`), 32×32 RGB normalised correlation,
   full-resolution degenerate filter, `--min-corr 0.8 --top 3`.
3. **Atlas + report** — `v318_match_atlas.py` → `output/tmp/v318/atlas-full/` (development atlas +
   31 per-donor used atlases); `v318_match_report.py` →
   [`minimap-donor-full-report-2026-12-16.md`](minimap-donor-full-report-2026-12-16.md).

## Headline (vs the partial-coverage first pass)

| Metric | First pass (3 PNG maps + 6 zarr maps) | Full 3.3.5 coverage (57 maps + zarr) |
|---|---|---|
| Donor minimaps usable | 1,564 (+1,189 zarr) | 4,080 (+ zarr) |
| Strong matches (corr ≥ 0.8) | 170 | **326** (up to 0.999) |
| Matched BLANK tiles | 85 | **112** |
| Copied regions (≥2 tiles, constant offset) | 5 | 14 |

## New copied regions found (constant offset, corr ≥ 0.8)

| Donor | Offset (dev − donor) | Tiles | Blank/real | Corr | Members |
|---|---|---|---|---|---|
| PVPLordaeron | (+16, +21) | 3 | 0/3 | 0.986–0.993 | 43_50, 43_51, 44_52 |
| PVPLordaeron | (+24, +13) | 2 | **2/0** | 0.986–0.990 | 51_43, 52_44 |
| Azjol_LowerCity | (−6, −10) | 2 | 0/2 | 0.969 | 24_22, 24_23 |
| ChamberofAspectsRed | (−6, −10) | 2 | 0/2 | 0.956–0.958 | 24_14, 26_15 |
| DeathKnightStart | (+7, +1) | 2 | 0/2 | 0.917–0.936 | 49_29, 49_30 |
| PVPLordaeron | (+7, +7) | 2 | 0/2 | 0.922–0.930 | 35_38, 36_38 |
| Azjol_LowerCity | (−13, −9) | 2 | **2/0** | 0.907–0.928 | 17_23, 18_24 |
| ChamberofAspectsRed | (−5, −4) | 2 | 0/2 | 0.852–0.895 | 27_21, 27_23 |
| HallsOfReflection | (+7, +19) | 2 | 0/2 | 0.807–0.816 | 34_43, 35_43 |

The prior regions (Northrend +7,+19 ×7 all blank; Azeroth@0.5.3 +33,−50 ×5; Azeroth +33,−50 ×3;
Azeroth +7,+1; Azeroth@0.5.3 −7,−29 ×2) are confirmed unchanged. The earlier "Azeroth +7,+1 ×4
all blank" region now splits: 49_27/49_28 → Azeroth (+7,+1), 49_29/49_30 → **DeathKnightStart**
(+7,+1) — the same offset from a different donor map, which is why the region clustering split it.

Beyond the regions, the full match list contains many single/double blank-tile matches at
scattered offsets (e.g. 57_15/57_16/57_17 → DrakTheronKeep 34_31 at corr 0.978–0.979 — three dev
tiles all matching the SAME donor tile, i.e. the donor tile was stamped three times). The full
326-row table is in the lineage report.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `dotnet build WowViewer.Tool.Converter.csproj -c Debug` | 0 | 0 errors |
| `dataset-list-maps --client-root <3.3.5 root>` | 0 | 106 maps |
| `extract-minimap-tiles --map <M>` × 106 | 0 | 57 maps with PNGs, 5,286 tiles; summary log `output/tmp/v318/minimaps-335-full/extract-summary.txt` |
| `v318_minimap_donor_match.py --donor-dirs <57 dirs> --zarr-archive ... --zarr-rev-ids 01M9Q6PN7KG4SZ52Q2EQY2XEXE --out ../output/tmp/v318/minimap-donor-full --min-corr 0.8` | 0 | 1,284 dev / 4,080 donor usable; **326 strong matches**; 14 regions |
| `v318_match_atlas.py --matches ... --regions ... --pairing ... --out ../output/tmp/v318/atlas-full` | 0 | development atlas + 31 donor atlases |
| `v318_match_report.py ... --out ../specs/318-wdl-refiner-v7/evidence/minimap-donor-full-report-2026-12-16.md` | 0 | lineage report written |

## Honest limits

- The blank/real split comes from the pairing ledger (`pairing-fixed/pairing.parquet`); the
  112 blank tiles are the transfer set for T061.
- Many blank matches are single tiles at scattered offsets — region clustering (≥2 tiles) does
  not capture them; T061 should treat each matched (dev tile → donor tile) pair individually,
  not only the clustered regions.
- Donor **terrain** transfer is still not run or validated (T061): donor ADTs must be read from
  the 3.3.5 client MPQs (C# owns ADT parsing), then `adt validate` + two-run determinism.
- No training, no depth regeneration, no ADT written, no viewer proof.
