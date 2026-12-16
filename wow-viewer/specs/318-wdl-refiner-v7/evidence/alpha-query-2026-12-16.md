# Alpha-mask atlas query — receipt (2026-12-16)

**Purpose**: record T057 — query the cross-era alpha-mask paste atlas for the development
map's tiles: match each target chunk's alpha-mask signature to donor patterns, rank donors,
and find the macro scene pieces. Plan: [`alpha-paste-atlas-plan-2026-12-16.md`](alpha-paste-atlas-plan-2026-12-16.md).

## What changed

| File | Change |
|---|---|
| `tools/inspect/WowViewer.Tool.Inspect/AdtAlphaDumpSupport.cs` | New `inspect adt alpha-dump --input <adt|_tex0.adt> --output <alpha.bin>` and `--input-dir <map-dir> --output-dir <out-dir>`: reads the `_tex0` ADT via `AdtTextureReader` (Cataclysm400 profile), downsamples each chunk's 64×64 MCAL overlay layer 4× into the 256×256×4 float32 grid (layer 0 = 0, layers 1–3 = overlay alpha), writes raw little-endian float32. |
| `tools/inspect/WowViewer.Tool.Inspect/Program.cs` | Registered the `alpha-dump` dispatch case. |
| `data-harvester/scripts/v318_alpha_query.py` | Loads the alpha atlas (`patterns.parquet`, `instances.parquet`), computes `alpha_key_grid` per development tile, ranks donor tiles by distinct matched target chunks (rarity-weighted), grows target macro blocks and matches them to atlas blocks; writes `alpha-query.parquet`, `alpha-blocks.parquet`, `alpha-query-summary.json`. |
| `data-harvester/scripts/v318_alpha_match_contact.py` | Renders a target tile's alpha mask beside its matched donor tile's alpha mask. |

## Verification

| Command | Exit | Result |
|---|---:|---|
| `dotnet build wow-viewer/tools/inspect/WowViewer.Tool.Inspect/WowViewer.Tool.Inspect.csproj -c Debug` | 0 | 0 errors |
| `inspect adt alpha-dump --input-dir .../World/Maps/development --output-dir output/tmp/v318/dev-alpha` | 0 | written=57 skipped=276 (no MCAL overlay alpha) |
| `uv run python scripts/v318_alpha_query.py --alpha-dir ../output/tmp/v318/dev-alpha --atlas ../output/zarr/donor-archive/pastes-alpha --out ../output/tmp/v318/alpha-query --pairing ../output/tmp/v317-real/pairing-fixed/pairing.parquet --top 5` | 0 | 57 tiles, 32 with matches, 6,885 painted chunks, 4,399 matched, 160 donor rows, 45 block rows, 24 distinct donor tiles |
| `uv run python scripts/v318_alpha_match_contact.py --target-alpha .../development_49_25_tex0_alpha.bin --rev-id 01M9QRGXMW9T126DWCSXC910ZB --map Northrend --tile-x 22 --tile-y 17 --out output/tmp/v318/alpha_match_49_25_vs_northrend_22_17.png` | 0 | wrote the comparison image |
| `uv run ruff check scripts/v318_alpha_query.py scripts/v318_alpha_match_contact.py scripts/v318_alpha_macro_contact.py` | 0 | All checks passed |

## Query results

- **57 development tiles** carry an MCAL overlay alpha mask (all 57 are real-terrain tiles in the
  pairing ledger; the 1,144 blank tiles have no `_tex0` alpha).
- **32 of 57** tiles have at least one matching donor pattern; **4,399 of 6,885** painted chunks
  matched (63.9%).
- **24 distinct donor tiles** across 0.5.3 Azeroth and 3.0.1 Northrend.

### Best coverage (common patterns)

| Target | Donor | Matched / painted | Coverage | Rarity |
|---|---|---:|---:|---:|
| 15_34 | 3.0.1 Northrend 27_29 | 241 / 256 | 0.94 | 0.07 |
| 16_34 | 3.0.1 Northrend 27_29 | 239 / 253 | 0.94 | 0.09 |
| 15_34 | 3.0.1 Northrend 15_25 | 238 / 256 | 0.93 | 0.01 |
| 17_34 | 0.5.3 Azeroth 24_53 | 232 / 250 | 0.93 | 0.00 |

These are dominated by the common default alpha pattern `4808d265` (76,204 atlas instances,
685 tiles), so high coverage here is not a distinctive match.

### Distinctive macro scene piece

Pattern `cc0eb189` (39 atlas instances across 4 tiles) appears in the development map on a
contiguous 3×2 region of tiles — **47_24, 47_25, 48_24, 48_25, 49_24, 49_25** — with blocks up to
**87 chunks (10×16)** on 49_25, 66 chunks (16×7) on 48_24, 63 chunks (10×12) on 47_25. The donor
is **3.0.1 Northrend 22_17** (and 23_17), at 40–54% coverage with rarity 0.54–3.46. This is the
"macro thing built from many chunks" the operator described: one painted scene piece repeated
across a 3×2 tile region.

Comparison image: `output/tmp/v318/alpha_match_49_25_vs_northrend_22_17.png` (target 49_25 left,
donor Northrend 22_17 right). The target's large green paint region matches the donor's green
region; the donor carries extra detail the target does not.

## Honest limits

- Only 57 of the 271 real-terrain tiles have an overlay alpha mask; the 1,144 blank tiles have no
  `_tex0` alpha, so the alpha-mask guidance covers 57 tiles. The blanks need the minimap/WDL route.
- The top pattern `4808d265` is the default alpha (layer 1 = 1.0), not a scene piece.
- The query is a ledger only: no donor transfer applied, no ADT written, no viewer proof.
- No training, no depth regeneration.

## Next bounded step

T058: apply the donor transfer on the matched tiles — for each target chunk whose alpha signature
matches a donor pattern, take the donor chunk's height/normals (Z-fit to the target's WDL anchors)
and write the 257×257 field; then the normal refiner for the 271 real-terrain tiles (missing chunks
only). Operator owns the viewer verdict (T059).
