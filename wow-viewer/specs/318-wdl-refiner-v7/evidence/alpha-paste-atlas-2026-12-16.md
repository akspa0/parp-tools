# Alpha-mask paste atlas — receipt (2026-12-16)

**Purpose**: record the operator-directed alpha-mask paste route: key the paste atlas on the
per-chunk alpha mask (the guidance), grow macro scene pieces, and render the top blocks. Plan:
[`alpha-paste-atlas-plan-2026-12-16.md`](alpha-paste-atlas-plan-2026-12-16.md).

## What changed

| File | Change |
|---|---|
| `data-harvester/src/harvester/v316/pastes.py` | `chunk_alpha_signature` / `alpha_key_grid` (16×16×4 `alpha_256` sub-block, quantise 0.25, empty chunk `max < 0.05` → `""`); `signal="mcvt"\|"alpha"` on `build_paste_atlas`; `signal` + `alpha_sha256` columns; `blocks.parquet` (one row per grown block); `macro_blocks` (≥4 chunks) + `largest_block_chunks` in the summary; `merge_paste_atlases(..., atlas_dirs=...)` merges explicit per-revision atlas folders and `blocks.parquet`. |
| `data-harvester/scripts/v316_dataset.py` | `pastes --signal mcvt\|alpha`; `pastes-merge --atlas-dirs` (comma-separated explicit atlas dirs; `--rev-ids` now optional). |
| `data-harvester/tests/v316/test_pastes.py` | `test_chunk_alpha_signature_is_stable_and_skips_empty`, `test_build_alpha_paste_atlas_groups_repeated_tiles` (6 tests total). |
| `data-harvester/scripts/v318_alpha_macro_contact.py` | Renders the top non-full-tile macro blocks as alpha-mask crops. |

## Verification

| Command | Exit | Result |
|---|---:|---|
| `uv run pytest tests/v316/test_pastes.py -q` | 0 | 6 passed |
| `uv run ruff check src/harvester/v316/pastes.py scripts/v316_dataset.py tests/v316/test_pastes.py` | 0 | All checks passed |
| `uv run python scripts/v316_dataset.py pastes --archive ../output/zarr/donor-archive --rev-id 01M9Q6PN7KG4SZ52Q2EQY2XEXE --maps Azeroth --signal alpha --out ../output/zarr/donor-archive/pastes-alpha-0_5_3 --apply` | 0 | 685 tiles, 6,915 patterns, 17,934 instances, 821 blocks, 659 macro, largest 256 |
| `uv run python scripts/v316_dataset.py pastes --archive ../output/zarr/donor-archive --rev-id 01M9QRGXMW9T126DWCSXC910ZB --maps Northrend --signal alpha --out ../output/zarr/donor-archive/pastes-alpha-3_0_1 --apply` | 0 | 736 tiles, 4,634 patterns, 97,128 instances, 4,931 blocks, 2,760 macro, largest 240 |
| `uv run python scripts/v316_dataset.py pastes-merge --archive ../output/zarr/donor-archive --atlas-dirs ../output/zarr/donor-archive/pastes-alpha-0_5_3,../output/zarr/donor-archive/pastes-alpha-3_0_1 --out ../output/zarr/donor-archive/pastes-alpha --apply` | 0 | 11,514 patterns, 115,062 instances, 5,752 blocks, 3,419 macro, largest 256 |
| `uv run python scripts/v318_alpha_macro_contact.py --top 16` | 0 | 2,799 non-full-tile blocks in range; wrote `output/tmp/v318/alpha_macro_contact.png` |

## Alpha atlas results

| Atlas | Tiles | Patterns | Instances | Blocks | Macro (≥4) | Largest |
|---|---:|---:|---:|---:|---:|---:|
| 0.5.3 Azeroth (`pastes-alpha-0_5_3/`) | 685 | 6,915 | 17,934 | 821 | 659 | 256 |
| 3.0.1 Northrend (`pastes-alpha-3_0_1/`) | 736 | 4,634 | 97,128 | 4,931 | 2,760 | 240 |
| **Cross-era alpha rosetta** (`pastes-alpha/`) | — | **11,514** | **115,062** | **5,752** | **3,419** | **256** |

## Top repeated alpha patterns (donors that build up every other chunk)

| Pattern | Chunks | Tiles | Note |
|---|---:|---:|---|
| `4808d26550831f86` | 76,204 | 685 | default alpha (layer 0 = 1.0) present in every 0.5.3 Azeroth tile |
| `29be544d987695d7` | 1,162 | 271 | repeated paint |
| `5f70bf18a0860070` | 676 | 310 | repeated paint |
| `f43008c35e34f142` | 153 | 58 | repeated paint |
| `4bcc43fbb3c06f1c` | 114 | 61 | repeated paint |

## Top macro scene pieces (non-full-tile blocks)

| Block | Chunks | Rect | Build | Map | Tile |
|---|---:|---|---|---|---|
| `328a6d48c43fd0b6` | 230 | 16×15 | 0_5_3_3368 | Azeroth | 36_56 |
| `61d7bee7aeebca2a` | 208 | 13×16 | 3_0_1_8303 | Northrend | 36_29 |
| `9dc4904e100917b7` | 198 | 14×16 | 0_5_3_3368 | Azeroth | 40_44 |
| `866736a7aac24d68` | 195 | 14×16 | 0_5_3_3368 | Azeroth | 26_55 |
| `0949e5ddec6f5ec5` | 194 | 15×16 | 3_0_1_8303 | Northrend | 44_30 |
| `f125b03bd1ac395b` | 194 | 16×13 | 3_0_1_8303 | Northrend | 39_32 |
| `1067e386601e7e10` | 192 | 15×16 | 0_5_3_3368 | Azeroth | 28_46 |
| `5b4a522aa02a28ae` | 186 | 13×16 | 0_5_3_3368 | Azeroth | 40_39 |
| `3171919d6516496e` | 184 | 15×16 | 3_0_1_8303 | Northrend | 41_18 |
| `e5b9bd5f15b73b68` | 184 | 16×14 | 3_0_1_8303 | Northrend | 18_22 |
| `fb788ee1bd3f3289` | 184 | 14×16 | 0_5_3_3368 | Azeroth | 26_28 |
| `08a50c8af107b51a` | 184 | 15×14 | 0_5_3_3368 | Azeroth | 24_53 |

Contact sheet: `output/tmp/v318/alpha_macro_contact.png` (top 16 non-full-tile blocks). The sheet
shows both large uniform paint regions (solid green/blue) and detailed scene pieces (e.g.
`4808d265` 184ch 16×14 Northrend 18_22, `30_39` 182ch 14×16 Azeroth, `32_58` 180ch 15×16 Azeroth).

## Honest limits

- The top pattern `4808d26550831f86` is the default alpha (layer 0 = 1.0) present in every 0.5.3
  Azeroth tile; it is the base, not a scene piece.
- The atlas is built; the development-map query (T057) is not yet run. No donor transfer, no
  normal refiner, no ADT written, no viewer proof.
- No training, no depth regeneration.

## Next bounded step

T057: query the alpha atlas for the development map's blank tiles — match each target chunk's
alpha-mask signature to donor patterns, rank donors, then apply donor residual transfer (non-flat
WDL) / donor full height (flat WDL) and the normal refiner (271 real-terrain tiles, missing chunks
only).
