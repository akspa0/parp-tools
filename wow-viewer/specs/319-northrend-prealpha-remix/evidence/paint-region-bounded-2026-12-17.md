# Amendment A6 bounded run — paint-region matching (2026-12-17)

**Operator**: "go for it" (approval of the A6 proposal).

This is the first bounded implementation of the fresh method: painted-region
discovery, masked descriptor, whole-corpus coarse index, offset consensus, masked
verification, and a contact sheet. No map, ADT or C# writer was touched.

## Files changed

- `data-harvester/src/harvester/v319/paint_regions.py` (new) — `chunk_paint_field`
  (max alpha over layers 1.., layer 0 is the base), `chunk_is_painted` (graded
  alpha, excludes the generic all-0/all-255 blanket), `discover_paint_regions`
  (4-connected painted chunks, native field + mask + density), `normalize_descriptor`
  (masked, z-scored, L2-normalized, 8×8), `chunk_descriptor_from_paint`,
  `chunk_descriptor_from_alpha256`, `build_donor_coarse_index` (whole-corpus zarr
  `alpha_256`), `query_coarse_index`, `masked_similarity` (masked MAE, masked
  correlation, mask IoU, density ratio over the union of painted pixels),
  `donor_region_field`, `match_region` (per-chunk coarse query → offset votes →
  masked verification).
- `data-harvester/scripts/v319_paint_region_match.py` (new) — ledger + summary CLI.
- `data-harvester/scripts/v319_paint_region_contact.py` (new) — dev-vs-donor
  masked-field contact sheet.
- `data-harvester/tests/v319/test_paint_regions.py` (new) — 11 tests, including
  the A5 shared-zeros regression and a synthetic constant-offset match.

## Verification (exit codes)

| Command | Exit | Result |
|---|---|---|
| `cd wow-viewer/data-harvester && uv run pytest tests/v319 -q` | 0 | **96 passed** |
| `cd wow-viewer/data-harvester && uv run ruff check src/harvester/v319 tests/v319 scripts/v319_paint_region_match.py scripts/v319_paint_region_contact.py` | 0 | **All checks passed** |
| `uv run python scripts/v319_paint_region_match.py --dev-paint-dir ../output/tmp/v319/dev-native-paint --archive ../output/zarr/donor-archive --builds 3_0_1_8303,0_5_3_3368 --maps Northrend,Azeroth,Kalimdor,Kalidar,PVPZone01,PVPZone02,Shadowfang,DeadminesInstance,RazorfenKraulInstance --out ../output/tmp/v319/paint-region-ledger` | 0 | 466 dev tiles, 153 regions, 18 matched, 113 rows |
| `uv run python scripts/v319_paint_region_contact.py --ledger ../output/tmp/v319/paint-region-ledger/paint-region-ledger.parquet --dev-paint-dir ../output/tmp/v319/dev-native-paint --archive ../output/zarr/donor-archive --out ../output/tmp/v319/paint-region-contact.png --top 12` | 0 | 12 rows |

## Bounded real run (466 dev tiles vs 3.0.1 Northrend + 0.5.3 all maps)

| Metric | Value |
|---|---|
| Coarse index rows (painted donor chunks) | 561,097 |
| Dev tiles read | 466 |
| Painted regions discovered | 153 |
| Regions with candidates | 18 |
| Distinctive regions (1 donor tile) | 2 |
| Ambiguous regions (>1 donor tile) | 16 |
| Candidate rows | 113 |

### Real large-region matches (contact sheet visually confirmed)

| Dev tile | Region | Chunks | Donor | Offset | Consensus | Masked MAE | Masked corr | Mask IoU | Density ratio | Score |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|
| `1_0` | (4,0) 12×4 | 38 | 0.5.3 Azeroth `1_0` | (0,0) | 36 | 0.110 | 0.819 | 0.886 | 1.13 | 0.858 |
| `0_1` | (2,0) 14×16 | 201 | 0.5.3 Azeroth `0_0` / `0_1` | (0,0) | 198 | 0.162 | 0.810 | 0.755 | 1.32 | 0.786 |
| `0_0` | (2,0) 14×16 | 201 | 0.5.3 Azeroth `0_0` / `0_1` | (0,0) | 188 | 0.170 | 0.785 | 0.755 | 1.30 | 0.777 |
| `2_0` | (0,0) 16×16 | 253 | 0.5.3 Azeroth `2_0` / `31_49`; 3.0.1 Azeroth `31_49` | (0,0) | 242–252 | 0.171–0.181 | 0.706–0.738 | 0.828–0.836 | 1.19–1.20 | 0.774–0.792 |

The contact sheet (`output/tmp/v319/paint-region-contact.png`) shows the dev and
donor fields are the **same terrain paint** (roads, rivers, fields) at the same
relative positions. The donor field is blocky because it is upsampled from the
16×16 `alpha_256`; the shapes align. The `2_0` paint match agrees with the Spec 318
minimap match (dev `2_0` → Azeroth `31_49`, corr 0.921).

### Distinctive small-region match

| Dev tile | Region | Chunks | Donor | Offset | Consensus | Masked MAE | Masked corr | Mask IoU | Score |
|---|---|---|---:|---|---|---:|---:|---:|---:|
| `15_35` | (0,2) 1×6 | 6 | 3.0.1 Kalimdor `42_36` | (0,3) | 2 | 0.202 | 0.757 | 0.680 | 0.757 |

### Ambiguous small-region matches (generic 2-chunk brush patterns)

16 regions of 2 chunks (dev `15_34`, `16_34`, `17_34`) match 4–8 distinct Northrend
tiles with the same score (0.973–0.983). These are generic brush stamps, not
distinctive placements; the ledger flags them `distinctive=false` and
`donor_count=4..8`.

## Criterion → evidence

| Criterion | Evidence |
|---|---|
| Painted region = 4-connected painted chunks | `test_discover_paint_regions_components`; 153 regions over 466 dev tiles |
| Generic blanket excluded | `test_chunk_is_painted_rejects_blanket_accepts_graded`; `test_match_region_rejects_blanket` |
| Masked score ignores shared zeros | `test_masked_similarity_shared_zeros_do_not_dominate`; `test_masked_similarity_ignores_unpainted_zeros` |
| Constant-offset match | `test_match_region_finds_constant_offset` (offset −3,−3) |
| Whole-corpus coarse index | 561,097 rows from 3.0.1 Northrend + 0.5.3 all maps |
| Real large-region matches | Contact sheet rows 1, 3–9: dev `1_0`/`0_1`/`0_0`/`2_0` vs 0.5.3 Azeroth at offset (0,0), 188–252 consensus chunks |
| Ambiguity flagged | `distinctive` / `donor_count` columns; 16 ambiguous regions |

## Residual uncertainty / next bounded step

- The donor field is upsampled from the 16×16 `alpha_256`; the native 64×64 paint
  is only dumped for 20 3.0.1 tiles. A whole-corpus native-paint dump (C# MPQ read,
  operator-owned) would sharpen the fine verification and the contact sheet.
- The 2-chunk generic matches are ambiguous; a rarity-weighted score (descriptor
  frequency in the coarse index) would rank distinctive patterns above generic ones.
- The 0.5.3 Azeroth matches are the dev map's copied regions (the dev map is a
  collage of shipping tiles). The pre-alpha Northrend paint (dev `15_34`/`16_34`/
  `17_34`/`48_24`/`53_41`) is not yet matched to a distinctive donor; the next
  step is to widen the donor corpus (2.0.0 + 3.0.1 all maps) and add the
  rarity-weighted score.
- No map, ADT, C# writer, training, GPU or viewer proof in this slice.
