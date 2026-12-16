# Receipt — Fresh route: existing zarr data audit + corpus/input fixes (2026-12-16)

**Status**: fresh analysis of the existing zarr data on hand; two concrete bugs fixed. The old
route (deterministic inversion, clean light variant, bounded residual refiner) is dropped. The
route the data actually supports is the **learned universal converter on the 0.5.3 paired
supervision** (minimap + WDL → height), applied to the development map's minimaps + WDL
(`original_development/World/Textures/Minimap` + `original_development/World/Maps/development/development.wdl`).
No training was run; no new harvests; no depth regeneration. **Source policy corrected
2026-12-16** — see `source-policy-correction-2026-12-16.md`: the development map is the target
(it does not exist in any game build); `335-dev` and the Museum are not sources.

## What the existing zarr data actually contains

| Revision | Tiles | Minimap | Height | Normals | MCCV | Notes |
|---|---:|---|---|---|---|---|
| `0_5_3_3368` | 1,872 | **1,758 present** | **1,808 present** | yes | **no** | the only paired supervision (minimap + height) |
| `3_0_1_8303` / `8334` | 4,745 each | no | `mcvt`/`base_height` | yes | only `ExteriorTest`/`Northrend` | no minimap, no `height_257` |
| `2_0_0_5610` | 3,384 | no | `mcvt`/`base_height` | yes | no | no minimap, no `height_257` |
| `3_3_5` | 1 | no | `mcvt`/`base_height` | yes | no | one tile |

- The 0.5.3 revision is the **only** paired supervision: minimap + height + normals + WDL +
  alpha + mcly + mddf/modf. It has **no `mccv_rgb`**, so the "clean light variant" is not
  computable for the paired supervision.
- The 3.0.1 revision has real terrain (`base_height`/`mcvt`/`mcnr`/`normal_xyz`/`wdl_*`) for
  non-blank tiles, but **no minimap** and **no `height_257`**. It cannot be paired supervision.
- The 3.0.1 `development_nonweighted` map is 9 tiles (56–58, 59–61); 6 overlap the 3.3.5
  development map, but the 3.0.1 tiles are blank (`base_height`/`mcvt`/`wdl` all zero).
- The development map is the **target** (it does not exist in any game build). Its inputs on hand
  are `original_development/World/Textures/Minimap` (2,252 minimaps) + `original_development/World/Maps/development/development.wdl`
  (1,496 tiles). `335-dev` and the Museum are **not** sources (see `source-policy-correction-2026-12-16.md`).

## Bugs found and fixed

1. **The corpus builder accepted blank tiles with all-zero minimaps.** The archive stores
   all-zero arrays for absent signals; the `present_*` flags are the authoritative presence
   record. The earlier smoke run wrote 4 tiles (`0_5_3_3368/Azeroth/0_0, 0_1, 0_2, 1_0`) whose
   `present_minimap_rgb` is 0 and whose `minimap_rgb` is all zeros. Fixed: `build_corpus` now
   checks `present_minimap_rgb` and `present_height_257` and rejects absent tiles with
   `absent_signal:minimap_rgb` / `absent_signal:height_257`. Real-archive check (`--max-tiles 20`):
   9 written, 10 rejected `absent_signal:minimap_rgb`, 1 rejected `missing_signal:height_257`.
2. **Train/inference normal mismatch.** `build_input` fed `signal_normal_xyz` (real 0.5.3
   normals at training) while `build_dev_sample` fed a flat `(0,0,1)` normal at inference (the
   3.3.5 development base has no normals). Fixed: the model input is now 8 channels
   (`wdl_outer`, `wdl_inner`, minimap RGB(3), depth, object, liquid); the normal channels are
   dropped. The minimap already encodes the shading.

## Files changed

- `data-harvester/src/harvester/v318/corpus.py` — `_present_flag`, absent-signal rejection.
- `data-harvester/src/harvester/v318/model.py` — `IN_CHANNELS = 8`, `build_input` drops normals.
- `data-harvester/tests/v318/test_corpus.py` — `present_*` flags in the fixture + absent-minimap test.
- `data-harvester/tests/v318/test_onnx.py` — uses `IN_CHANNELS` instead of hardcoded 11.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `uv run pytest tests/v318 -q` | 0 | 22 passed |
| `uv run ruff check src/harvester/v318 tests/v318 scripts/v318_build_corpus.py scripts/v318_invert.py` | 0 | All checks passed |
| `uv run python scripts/v318_build_corpus.py --archive ../output/zarr/donor-archive --out ../output/tmp/v318/corpus-check --max-tiles 20 --apply` | 0 | 9 written, 10 `absent_signal:minimap_rgb`, 1 `missing_signal:height_257` |

## Corrected route

The universal converter: **minimap + WDL → 257×257 height**, trained on the 0.5.3 paired
supervision (1,758 tiles with minimap + height), applied to the development map's minimaps + WDL
(`original_development/World/Textures/Minimap` + `original_development/World/Maps/development/development.wdl`).
The 3.0.1 tiles are a donor-residual source (height + normals), not paired supervision. The
evaluation reference is the 271 real-terrain tiles in `original_development` and the WDL anchors —
**not** the Museum. `335-dev` and the Museum are not sources.

Operator-owned next step (not run by the agent):

```powershell
cd I:/parp/parp-tools/wow-viewer/data-harvester
uv run python scripts/v318_build_corpus.py --archive ../output/zarr/donor-archive --out ../output/tmp/v318/corpus --apply
uv run python scripts/v318_train.py --corpus ../output/tmp/v318/corpus --out ../models/v318 --epochs 500 --batch-size 4 --device auto --onnx-out ../models/v318/model.onnx
```

## Honest limits

- No training was run; no real model was retrained; no inference/rebuild/validate proof; no
  viewer verdict.
- The `clean_light_variant` / lighting columns remain in the corpus manifest but are not consumed
  by the model; they are optional and recorded as `absent` for the 0.5.3 paired tiles.
- The object mask is still zeros in `build_input`; the v316 MDDF/MODF masks are not wired yet.
- No depth maps were regenerated.
